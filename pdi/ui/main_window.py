"""Janela principal do PDI Studio.

Disposição (segue o esboço do enunciado do projeto):

* barra superior: opções de arquivo e de edição;
* coluna esquerda: seleção de processos;
* centro: imagem de entrada e imagem(ns) de saída, lado a lado;
* abaixo das imagens: parâmetros do processo selecionado;
* faixa inferior: dados e imagens acessórias (histogramas, métricas...).
"""

from __future__ import annotations

import html
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
from PySide6.QtCore import QSettings, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QBrush, QColor, QFont, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSplitter,
    QStackedWidget,
    QTextBrowser,
    QToolBar,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .. import APP_NAME, APP_SUBTITLE, __version__
from ..core import color as color_ops
from ..core import metrics, pngio
from ..processes import BY_KEY, Process, by_group, clamp_values, fmt, image_mode
from . import icons, theme
from .accessory_panel import AccessoryPanel, AccessoryState
from .image_view import ImageView, ViewGrid, ViewLinker, ViewPanel, array_to_qimage, rich_tip
from .params_panel import ParamsPanel
from .worker import Job, Outcome, Runner

EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "exemplos"
OPEN_FILTER = "Imagens PNG (*.png);;Outros formatos de imagem (*.jpg *.jpeg *.bmp *.tif *.tiff);;Todos os arquivos (*)"
SAVE_FILTER = "Imagem PNG (*.png)"
MAX_STEPS = 60


@dataclass
class Step:
    """Uma etapa do encadeamento de processos (a primeira é a imagem original)."""

    label: str
    image: np.ndarray


def elapsed_text(seconds: float) -> str:
    if seconds < 1.0:
        return f"{max(1, round(seconds * 1000))} ms"
    return fmt(seconds, 2) + " s"


def psnr_text(value: float) -> str:
    return "∞ (imagens idênticas)" if math.isinf(value) else fmt(value, 2) + " dB"


def pixel_text(array: np.ndarray, x: int, y: int) -> str:
    value = array[y, x]
    if array.ndim == 2:
        return str(int(value))
    return "(" + ", ".join(str(int(v)) for v in value) + ")"


# --------------------------------------------------------------------------- #
# Lista de processos
# --------------------------------------------------------------------------- #

class ProcessList(QTreeWidget):
    """Lista dos processos, agrupados, com os não aplicáveis desabilitados."""

    processChosen = Signal(str)
    KEY_ROLE = Qt.ItemDataRole.UserRole

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("ProcessList")
        self.setHeaderHidden(True)
        self.setRootIsDecorated(False)
        self.setIndentation(12)
        self.setItemsExpandable(False)
        self.setExpandsOnDoubleClick(False)
        self.setUniformRowHeights(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setTextElideMode(Qt.TextElideMode.ElideRight)
        self._items = {}
        self._groups: List[QTreeWidgetItem] = []

        bold = QFont(self.font())
        bold.setBold(True)
        for group, processes in by_group():
            header = QTreeWidgetItem([group])
            # Título do grupo: habilitado (desabilitá-lo desabilitaria os filhos),
            # mas não selecionável.
            header.setFlags(Qt.ItemFlag.ItemIsEnabled)
            header.setFont(0, bold)
            self.addTopLevelItem(header)
            self._groups.append(header)
            for process in processes:
                item = QTreeWidgetItem([process.name])
                item.setData(0, self.KEY_ROLE, process.key)
                header.addChild(item)
                self._items[process.key] = item
        self.expandAll()
        self.set_mode(None)
        self.currentItemChanged.connect(self._on_current_changed)
        theme.notifier().changed.connect(self._apply_theme)
        self._apply_theme()

    def _apply_theme(self) -> None:
        brush = QBrush(QColor(theme.current().text_secondary))
        for header in self._groups:
            header.setForeground(0, brush)

    def _on_current_changed(self, current, _previous) -> None:
        if current is None:
            self.processChosen.emit("")
            return
        key = current.data(0, self.KEY_ROLE)
        if key:      # títulos de grupo não têm chave e são ignorados
            self.processChosen.emit(key)

    def keyPressEvent(self, event) -> None:        # noqa: N802
        """Ao navegar com as setas, pula os títulos de grupo e os itens desabilitados."""
        super().keyPressEvent(event)
        item = self.currentItem()
        if item is None or item.data(0, self.KEY_ROLE):
            return
        upward = event.key() in (Qt.Key.Key_Up, Qt.Key.Key_PageUp, Qt.Key.Key_Home)
        step = self.itemAbove if upward else self.itemBelow
        target = step(item)
        while target is not None and (not target.data(0, self.KEY_ROLE) or target.isDisabled()):
            target = step(target)
        if target is not None:
            self.setCurrentItem(target)

    def set_mode(self, mode: Optional[str]) -> None:
        """Habilita apenas os processos aplicáveis ao tipo da imagem (``None`` = sem imagem)."""
        for key, item in self._items.items():
            process = BY_KEY[key]
            if mode is None:
                enabled, reason = False, "Abra uma imagem para usar este processo."
            else:
                enabled, reason = process.accepts(mode), process.unavailable_reason(mode)
            item.setDisabled(not enabled)
            tip = f"{process.name}\n{process.effect}"
            item.setToolTip(0, rich_tip(reason if reason else tip))

    def is_enabled(self, key: str) -> bool:
        return not self._items[key].isDisabled()

    def current_key(self) -> str:
        item = self.currentItem()
        return (item.data(0, self.KEY_ROLE) or "") if item is not None else ""

    def select(self, key: Optional[str]) -> None:
        """Seleciona um processo (ou nenhum) sem emitir ``processChosen``."""
        self.blockSignals(True)
        try:
            if key and key in self._items:
                self.setCurrentItem(self._items[key])
            else:
                self.setCurrentItem(None)
                self.clearSelection()
        finally:
            self.blockSignals(False)


# --------------------------------------------------------------------------- #
# Páginas e diálogos auxiliares
# --------------------------------------------------------------------------- #

class WelcomePage(QFrame):
    """Tela inicial, exibida enquanto nenhuma imagem foi aberta."""

    openRequested = Signal()
    exampleRequested = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("Panel")
        title = QLabel(APP_NAME)
        title.setObjectName("WelcomeTitle")
        font = QFont(title.font())
        font.setPointSizeF(font.pointSizeF() * 1.9)
        title.setFont(font)
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)

        text = QLabel(
            "Abra uma imagem PNG em escala de cinza (8 bits) ou colorida (RGB, 24 bits) para começar.\n"
            "Você também pode arrastar o arquivo para esta janela."
        )
        text.setObjectName("WelcomeText")
        text.setAlignment(Qt.AlignmentFlag.AlignCenter)
        text.setWordWrap(True)

        open_button = QPushButton("Abrir imagem…")
        open_button.setObjectName("Primary")
        open_button.setMinimumHeight(32)
        open_button.clicked.connect(self.openRequested)

        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        buttons.addStretch(1)
        buttons.addWidget(open_button)
        for path in example_files()[:3]:
            button = QPushButton("Exemplo: " + example_title(path))
            button.setMinimumHeight(32)
            button.clicked.connect(lambda _checked=False, p=str(path): self.exampleRequested.emit(p))
            buttons.addWidget(button)
        buttons.addStretch(1)

        hint = QLabel("Atalhos: Ctrl+O abre uma imagem · Ctrl+S salva o resultado · F1 explica o processo selecionado")
        hint.setObjectName("Hint")
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)

        layout = QVBoxLayout(self)
        layout.setSpacing(14)
        layout.addStretch(3)
        layout.addWidget(title)
        layout.addWidget(text)
        layout.addSpacing(4)
        layout.addLayout(buttons)
        layout.addStretch(2)
        layout.addWidget(hint)
        layout.addStretch(2)


def example_files() -> List[Path]:
    if not EXAMPLES_DIR.is_dir():
        return []
    return sorted(EXAMPLES_DIR.glob("*.png"))


def example_title(path: Path) -> str:
    return path.stem.replace("_", " ")


class HelpDialog(QDialog):
    """Explicação do processo selecionado: natureza, parâmetros e resultado esperado."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Sobre o processo")
        self.resize(560, 600)
        self.browser = QTextBrowser()
        self.browser.setOpenExternalLinks(False)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.close)
        buttons.accepted.connect(self.close)
        layout = QVBoxLayout(self)
        layout.addWidget(self.browser, 1)
        layout.addWidget(buttons)

    def show_process(self, process: Process) -> None:
        parts = [f"<h2>{html.escape(process.name)}</h2>"]
        parts.append(f"<p><b>Fórmula:</b> {html.escape(process.formula)}</p>")
        applies = {
            frozenset({"gray"}): "apenas imagens em escala de cinza",
            frozenset({"color"}): "apenas imagens coloridas (RGB)",
        }.get(process.modes, "imagens em escala de cinza e coloridas (nas coloridas, canal a canal)")
        parts.append(f"<p><b>Aplica-se a:</b> {applies}.</p>")
        parts.append(process.help_html)
        described = [param for param in process.params if param.tip]
        if described:
            parts.append("<h3>Parâmetros neste software</h3><ul>")
            for param in described:
                parts.append(f"<li><b>{html.escape(param.label)}:</b> {html.escape(param.tip)}</li>")
            parts.append("</ul>")
        self.setWindowTitle(f"Sobre o processo: {process.name}")
        self.browser.setHtml("".join(parts))


class ImageDialog(QDialog):
    """Janela para examinar uma imagem acessória em tamanho maior."""

    def __init__(self, title: str, array: np.ndarray, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self._array = array
        self._title = title
        self.view = ImageView()
        self.view.setAcceptDrops(False)
        self.view.set_image(array)

        height, width = array.shape[:2]
        info = QLabel(f"{width} × {height} pixels · roda do mouse: zoom · arrastar: mover · duplo clique: 100%")
        info.setObjectName("Hint")
        copy_button = QPushButton("Copiar")
        save_button = QPushButton("Salvar como PNG…")
        close_button = QPushButton("Fechar")
        copy_button.clicked.connect(lambda: QApplication.clipboard().setImage(array_to_qimage(self._array)))
        save_button.clicked.connect(self._save)
        close_button.clicked.connect(self.close)

        row = QHBoxLayout()
        row.addWidget(info, 1)
        row.addWidget(copy_button)
        row.addWidget(save_button)
        row.addWidget(close_button)
        layout = QVBoxLayout(self)
        layout.addWidget(self.view, 1)
        layout.addLayout(row)
        self.resize(min(900, max(520, width + 60)), min(720, max(420, height + 110)))

    def _save(self) -> None:
        window = self.parent()
        directory = window.last_directory() if isinstance(window, MainWindow) else ""
        suggested = str(Path(directory) / (slugify(self._title) + ".png"))
        path, _ = QFileDialog.getSaveFileName(self, "Salvar imagem acessória", suggested, SAVE_FILTER)
        if path:
            try:
                pngio.save_png(path, self._array)
            except Exception as error:      # noqa: BLE001
                QMessageBox.critical(self, "Erro ao salvar", str(error))


def slugify(text: str) -> str:
    """Texto simples para nomes de arquivo: minúsculas, sem acentos nem símbolos."""
    import unicodedata

    plain = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    cleaned = "".join(ch if ch.isalnum() else "_" for ch in plain.lower())
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return cleaned.strip("_") or "imagem"


# --------------------------------------------------------------------------- #
# Janela principal
# --------------------------------------------------------------------------- #

class MainWindow(QMainWindow):
    def __init__(self, persist: Optional[bool] = None):
        super().__init__()
        if persist is None:
            persist = os.environ.get("PDI_NO_SETTINGS") != "1"
        self._settings = QSettings("UFPB", "PDIStudio") if persist else None

        # Estado
        self._loaded: Optional[pngio.LoadedImage] = None
        self._steps: List[Step] = []
        self._input: Optional[np.ndarray] = None
        self._input_version = 0
        self._input_report: Optional[metrics.ImageReport] = None
        self._input_vs_original = None
        self._process: Optional[Process] = None
        self._outcome: Optional[Outcome] = None
        self._active_output = 0
        self._last_dir = self._setting("last_dir", "") or str(Path.home())
        self._help_dialog: Optional[HelpDialog] = None
        self.start_maximized = False

        self.setWindowTitle(APP_NAME)
        self.setAcceptDrops(True)
        self.setMinimumSize(900, 600)

        self._build_widgets()
        self._build_actions()
        self._build_menus()
        self._build_toolbar()
        self._build_status_bar()
        self._connect()

        self.runner = Runner(self)
        self.runner.finished.connect(self._on_job_finished)
        self.runner.busyChanged.connect(self._on_busy_changed)

        self._run_timer = QTimer(self)
        self._run_timer.setSingleShot(True)
        self._run_timer.timeout.connect(self._start_run)
        self._busy_timer = QTimer(self)
        self._busy_timer.setSingleShot(True)
        self._busy_timer.setInterval(180)
        self._busy_timer.timeout.connect(self._show_busy)

        theme.notifier().changed.connect(self._refresh_icons)
        self._refresh_icons()
        self._restore_settings()
        self._refresh_everything()

    # ------------------------------------------------------------ preferências
    def _setting(self, key: str, default):
        if self._settings is None:
            return default
        return self._settings.value(key, default)

    def _store(self, key: str, value) -> None:
        if self._settings is not None:
            self._settings.setValue(key, value)

    def last_directory(self) -> str:
        return self._last_dir

    def _restore_settings(self) -> None:
        geometry = self._setting("geometry", None)
        if geometry is not None:
            self.restoreGeometry(geometry)
        else:
            # Primeira execução: a janela abre maximizada.
            self.start_maximized = True
            self.resize(1280, 760)

        def flag(key: str, default: bool) -> bool:
            return str(self._setting(key, default)).lower() in ("true", "1")

        self.act_link.setChecked(flag("link_views", True))
        self.act_show_original.setChecked(flag("show_original", True))
        self.act_accessory.setChecked(flag("show_accessory", True))
        self.params.auto_check.setChecked(flag("auto_apply", True))
        self.linker.enabled = self.act_link.isChecked()
        self.accessory.setVisible(self.act_accessory.isChecked())
        self.act_dark.blockSignals(True)
        self.act_dark.setChecked(theme.current().name == "dark")
        self.act_dark.blockSignals(False)

    def _save_settings(self) -> None:
        self._store("geometry", self.saveGeometry())
        self._store("last_dir", self._last_dir)
        self._store("link_views", self.act_link.isChecked())
        self._store("show_original", self.act_show_original.isChecked())
        self._store("show_accessory", self.act_accessory.isChecked())
        self._store("auto_apply", self.params.auto_check.isChecked())
        self._store("theme", theme.current().name)

    # -------------------------------------------------------------- construção
    def _build_widgets(self) -> None:
        # Coluna esquerda: seleção de processos.
        self.process_list = ProcessList()
        caption = QLabel("PROCESSOS")
        caption.setObjectName("SectionCaption")
        left = QFrame()
        left.setObjectName("Panel")
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(6, 8, 6, 6)
        left_layout.setSpacing(4)
        caption_row = QHBoxLayout()
        caption_row.setContentsMargins(6, 0, 0, 0)
        caption_row.addWidget(caption)
        left_layout.addLayout(caption_row)
        left_layout.addWidget(self.process_list, 1)
        left.setMinimumWidth(200)

        # Centro: imagens.
        self.grid = ViewGrid()
        self.linker = ViewLinker(self)
        self.panel_original = self._new_panel()
        self.panel_input = self._new_panel()
        self.panel_hint = self._new_panel()
        self.output_panels: List[ViewPanel] = []
        self.welcome = WelcomePage()
        self.stack = QStackedWidget()
        self.stack.addWidget(self.welcome)
        self.stack.addWidget(self.grid)

        # Parâmetros e dados acessórios.
        self.params = ParamsPanel()
        self.params.setMinimumHeight(112)
        self.accessory = AccessoryPanel()

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(6)
        right_layout.addWidget(self.stack, 1)
        right_layout.addWidget(self.params)
        right_layout.addWidget(self.accessory)

        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.addWidget(left)
        self.splitter.addWidget(right)
        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setCollapsible(0, False)
        self.splitter.setCollapsible(1, False)
        self.splitter.setSizes([238, 1042])

        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.addWidget(self.splitter)
        self.setCentralWidget(central)

    def _new_panel(self) -> ViewPanel:
        panel = ViewPanel(self.grid)
        panel.view.setAcceptDrops(False)
        panel.hide()
        self.linker.add(panel.view)
        panel.view.hovered.connect(lambda x, y, p=panel: self._on_hover(p, x, y))
        panel.view.viewChanged.connect(self._update_zoom_label)
        panel.activated.connect(self._on_panel_activated)
        panel.saveRequested.connect(lambda p: self.save_output(p.index))
        panel.useRequested.connect(lambda p: self.commit_output(p.index))
        panel.copyRequested.connect(self._copy_panel)
        return panel

    def _output_panel(self, index: int) -> ViewPanel:
        while len(self.output_panels) <= index:
            self.output_panels.append(self._new_panel())
        return self.output_panels[index]

    def _all_panels(self) -> List[ViewPanel]:
        return [self.panel_original, self.panel_input, self.panel_hint] + self.output_panels

    def _action(self, text: str, slot, shortcut=None, tip: str = "", checkable: bool = False) -> QAction:
        action = QAction(text, self)
        if shortcut is not None:
            if isinstance(shortcut, (list, tuple)):
                action.setShortcuts([QKeySequence(s) for s in shortcut])
            else:
                action.setShortcut(QKeySequence(shortcut))
        if tip:
            hint = action.shortcut().toString(QKeySequence.SequenceFormat.NativeText)
            action.setToolTip(f"{tip} ({hint})" if hint else tip)
            action.setStatusTip(tip)
        action.setCheckable(checkable)
        if checkable:
            action.toggled.connect(slot)
        else:
            action.triggered.connect(lambda _checked=False: slot())
        return action

    def _build_actions(self) -> None:
        self.act_open = self._action("Abrir…", self.open_dialog, "Ctrl+O", "Abrir uma imagem")
        self.act_save = self._action(
            "Salvar resultado…", self.save_output, "Ctrl+S", "Salvar a imagem de saída em um novo arquivo PNG"
        )
        self.act_save_all = self._action(
            "Salvar todas as saídas…", self.save_all_outputs, "Ctrl+Shift+S",
            "Salvar todas as imagens de saída, cada uma em um arquivo PNG",
        )
        self.act_quit = self._action("Sair", self.close, "Ctrl+Q")

        self.act_commit = self._action(
            "Usar saída como entrada", self.commit_output, ["Ctrl+Return", "Ctrl+Enter"],
            "Encadear processos: a saída passa a ser a entrada do próximo processo",
        )
        self.act_undo = self._action(
            "Desfazer etapa", self.undo_step, "Ctrl+Z", "Voltar à entrada anterior do encadeamento"
        )
        self.act_restore = self._action(
            "Voltar ao original", self.restore_original, "Ctrl+R", "Descartar as etapas e voltar à imagem aberta"
        )
        self.act_gray = self._action(
            "Converter para cinza", self.convert_to_gray, "Ctrl+G",
            "Converter a entrada colorida para escala de cinza (luminância)",
        )
        self.act_copy = self._action(
            "Copiar imagem de saída", self.copy_output, "Ctrl+Shift+C",
            "Copiar a imagem de saída para a área de transferência",
        )

        self.act_fit = self._action("Ajustar à janela", self.zoom_fit, "Ctrl+0", "Mostrar as imagens inteiras")
        self.act_actual = self._action(
            "Tamanho real (100%)", self.zoom_actual, "Ctrl+1", "Um pixel da imagem por pixel da tela"
        )
        self.act_zoom_in = self._action("Ampliar", lambda: self.zoom_by(1.25), ["Ctrl++", "Ctrl+="], "Ampliar as imagens")
        self.act_zoom_out = self._action("Reduzir", lambda: self.zoom_by(0.8), "Ctrl+-", "Reduzir as imagens")
        self.act_link = self._action(
            "Sincronizar zoom das imagens", self._on_link_toggled, None,
            "Aplicar o mesmo zoom e a mesma posição a todas as imagens", checkable=True,
        )
        self.act_show_original = self._action(
            "Mostrar a imagem original ao encadear", self._on_show_original_toggled, None,
            "Manter a imagem original visível quando a entrada é o resultado de outro processo", checkable=True,
        )
        self.act_accessory = self._action(
            "Painel de dados acessórios", self._on_accessory_toggled, "F9",
            "Mostrar ou ocultar histogramas e métricas", checkable=True,
        )
        self.act_dark = self._action(
            "Tema escuro", self._on_dark_toggled, "Ctrl+T", "Alternar entre tema claro e escuro", checkable=True
        )

        self.act_apply = self._action(
            "Aplicar processo", lambda: self._request_run(True), "F5", "Aplicar o processo com os parâmetros atuais"
        )
        self.act_defaults = self._action("Restaurar parâmetros padrão", lambda: self.params.reset_defaults())
        self.act_help = self._action(
            "Sobre o processo selecionado", self.show_process_help, "F1", "Explicar o processo selecionado"
        )
        self.act_shortcuts = self._action("Atalhos e dicas de uso", self.show_shortcuts)
        self.act_about = self._action(f"Sobre o {APP_NAME}", self.show_about)

        self.act_link.setChecked(True)
        self.act_show_original.setChecked(True)
        self.act_accessory.setChecked(True)

    def _build_menus(self) -> None:
        bar = self.menuBar()
        file_menu = bar.addMenu("&Arquivo")
        file_menu.addAction(self.act_open)
        self.examples_menu = file_menu.addMenu("Abrir exemplo")
        for path in example_files():
            action = self.examples_menu.addAction(example_title(path))
            action.triggered.connect(lambda _checked=False, p=str(path): self.open_image(p))
        self.examples_menu.setEnabled(bool(example_files()))
        file_menu.addSeparator()
        file_menu.addAction(self.act_save)
        file_menu.addAction(self.act_save_all)
        file_menu.addSeparator()
        file_menu.addAction(self.act_quit)

        edit_menu = bar.addMenu("&Editar")
        edit_menu.addAction(self.act_commit)
        edit_menu.addAction(self.act_undo)
        edit_menu.addAction(self.act_restore)
        edit_menu.addSeparator()
        edit_menu.addAction(self.act_gray)
        edit_menu.addSeparator()
        edit_menu.addAction(self.act_copy)

        view_menu = bar.addMenu("E&xibir")
        view_menu.addAction(self.act_fit)
        view_menu.addAction(self.act_actual)
        view_menu.addAction(self.act_zoom_in)
        view_menu.addAction(self.act_zoom_out)
        view_menu.addSeparator()
        view_menu.addAction(self.act_link)
        view_menu.addAction(self.act_show_original)
        view_menu.addAction(self.act_accessory)
        view_menu.addSeparator()
        view_menu.addAction(self.act_dark)

        process_menu = bar.addMenu("&Processo")
        process_menu.addAction(self.act_apply)
        process_menu.addAction(self.act_defaults)
        process_menu.addSeparator()
        process_menu.addAction(self.act_help)

        help_menu = bar.addMenu("A&juda")
        help_menu.addAction(self.act_help)
        help_menu.addAction(self.act_shortcuts)
        help_menu.addSeparator()
        help_menu.addAction(self.act_about)

    def _build_toolbar(self) -> None:
        toolbar = QToolBar("Opções de arquivo")
        toolbar.setObjectName("MainToolbar")
        toolbar.setMovable(False)
        toolbar.setIconSize(QSize(18, 18))
        toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        toolbar.setContextMenuPolicy(Qt.ContextMenuPolicy.PreventContextMenu)
        self.addToolBar(toolbar)
        self.toolbar = toolbar

        for action in (self.act_open, self.act_save):
            toolbar.addAction(action)
        toolbar.addSeparator()
        for action in (self.act_commit, self.act_undo, self.act_restore):
            toolbar.addAction(action)
        toolbar.addSeparator()
        toolbar.addAction(self.act_gray)
        toolbar.addSeparator()
        # Quando os rótulos não cabem, estes botões passam a mostrar só o ícone,
        # um grupo de cada vez, nesta ordem (ver _adapt_toolbar).
        self._compact_groups = [
            [self.act_undo, self.act_restore],
            [self.act_gray, self.act_save],
            [self.act_open, self.act_commit],
        ]
        icon_only = (self.act_fit, self.act_actual, self.act_zoom_in, self.act_zoom_out,
                     self.act_link, self.act_show_original, self.act_accessory, self.act_dark)
        for action in icon_only:
            toolbar.addAction(action)
            button = toolbar.widgetForAction(action)
            if button is not None:
                button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
            if action is self.act_zoom_out or action is self.act_accessory:
                toolbar.addSeparator()

    def _adapt_toolbar(self) -> None:
        """Esconde rótulos da barra de ferramentas até que todos os botões caibam.

        A largura necessária é medida (e não estimada), pois depende da fonte e
        da escala de texto do sistema. Sem isso, botões que não cabem ficam
        escondidos no menu de extensão da barra.
        """
        available = self.width()

        def set_style(actions, style) -> None:
            for action in actions:
                button = self.toolbar.widgetForAction(action)
                if button is not None:
                    button.setToolButtonStyle(style)

        def fits() -> bool:
            self.toolbar.layout().invalidate()
            return self.toolbar.sizeHint().width() <= available

        for group in self._compact_groups:
            set_style(group, Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        for group in self._compact_groups:
            if fits():
                break
            set_style(group, Qt.ToolButtonStyle.ToolButtonIconOnly)

    def _refresh_icons(self) -> None:
        names = {
            self.act_open: "open", self.act_save: "save", self.act_save_all: "save_all",
            self.act_commit: "use", self.act_undo: "undo", self.act_restore: "original",
            self.act_gray: "gray", self.act_copy: "copy", self.act_fit: "fit", self.act_actual: "actual",
            self.act_zoom_in: "zoom_in", self.act_zoom_out: "zoom_out", self.act_link: "link",
            self.act_show_original: "picture", self.act_accessory: "panel", self.act_dark: "theme",
            self.act_apply: "apply", self.act_defaults: "reset", self.act_help: "info",
        }
        for action, name in names.items():
            action.setIcon(icons.icon(name))

    def _build_status_bar(self) -> None:
        bar = self.statusBar()
        bar.setSizeGripEnabled(False)
        self.busy_bar = QProgressBar()
        self.busy_bar.setRange(0, 0)
        self.busy_bar.setTextVisible(False)
        self.busy_bar.setFixedSize(90, 10)
        self.busy_bar.hide()
        self.pixel_label = QLabel("")
        self.zoom_label = QLabel("")
        self.info_label = QLabel("Nenhuma imagem aberta")
        bar.addPermanentWidget(self.busy_bar)
        bar.addPermanentWidget(self.pixel_label)
        bar.addPermanentWidget(self.zoom_label)
        bar.addPermanentWidget(self.info_label)

    def _connect(self) -> None:
        self.process_list.processChosen.connect(self._on_process_chosen)
        self.params.valuesChanged.connect(self._on_values_changed)
        self.params.applyRequested.connect(lambda: self._request_run(True))
        self.params.helpRequested.connect(self.show_process_help)
        self.accessory.imageRequested.connect(self._open_image_dialog)
        self.welcome.openRequested.connect(self.open_dialog)
        self.welcome.exampleRequested.connect(self.open_image)

    # ------------------------------------------------------------------ estado
    def has_image(self) -> bool:
        return self._input is not None

    def is_chained(self) -> bool:
        return len(self._steps) > 1

    def current_outputs(self):
        if self._outcome is None or self._outcome.result is None:
            return []
        return self._outcome.result.outputs

    def _token(self):
        return self._input_version, (self._process.key if self._process is not None else "")

    # ------------------------------------------------------------- abrir imagem
    def open_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Abrir imagem", self._last_dir, OPEN_FILTER)
        if path:
            self.open_image(path)

    def open_image(self, path: str) -> bool:
        try:
            loaded = pngio.load_image(path)
        except Exception as error:      # noqa: BLE001
            QMessageBox.critical(
                self, "Não foi possível abrir a imagem",
                f"O arquivo não pôde ser lido como imagem:\n{path}\n\n{error}",
            )
            return False
        loaded.data.flags.writeable = False
        self._loaded = loaded
        if EXAMPLES_DIR not in Path(path).resolve().parents:
            self._last_dir = str(Path(path).resolve().parent)
        self._steps = [Step("Original", loaded.data)]
        self._set_current_input(clear_process=False)
        self.setWindowTitle(f"{loaded.name} - {APP_NAME}")
        kind = "colorida (RGB, 24 bits)" if loaded.is_color else "em escala de cinza (8 bits)"
        message = f"Imagem {kind} aberta: {loaded.name}"
        if loaded.notes:
            message += " · " + "; ".join(loaded.notes)
        self.statusBar().showMessage(message, 12000)
        return True

    def _set_current_input(self, clear_process: bool) -> None:
        """Atualiza tudo o que depende da imagem de entrada atual."""
        self._input = self._steps[-1].image
        self._input_version += 1
        self._input_report = metrics.describe(self._input)
        self._input_vs_original = (
            metrics.compare(self._input, self._steps[0].image) if self.is_chained() else None
        )
        self._outcome = None
        self._active_output = 0
        self.runner.cancel_pending()

        mode = image_mode(self._input)
        self.process_list.set_mode(mode)
        if self._process is not None and (clear_process or not self._process.accepts(mode)):
            self._process = None
            self.process_list.select(None)
            self.params.set_process(None, self._input.shape)
        self.params.set_image_shape(self._input.shape)
        self.params.set_error("")
        self._refresh_everything()
        if self._process is not None:
            self._request_run(True)

    # ----------------------------------------------------------------- processo
    def _is_available(self, key: str) -> bool:
        return key in BY_KEY and self._input is not None and self.process_list.is_enabled(key)

    def select_process(self, key: Optional[str]) -> bool:
        """Seleciona um processo pela chave (``None`` desfaz a seleção).

        Um processo que não se aplica à imagem atual não é selecionado: a
        seleção anterior é mantida e o motivo aparece na barra de status.
        """
        if key and not self._is_available(key):
            process = BY_KEY.get(key)
            if process is not None and self._input is not None:
                self.statusBar().showMessage(process.unavailable_reason(image_mode(self._input)), 8000)
            return False
        self.process_list.select(key)
        self._on_process_chosen(key or "")
        return True

    def _on_process_chosen(self, key: str) -> None:
        if key and not self._is_available(key):
            # Item desabilitado: restaura a seleção que estava em vigor.
            self.process_list.select(self._process.key if self._process is not None else None)
            return
        process = BY_KEY.get(key)
        if process is self._process:
            return
        self._process = process
        self._outcome = None
        self._active_output = 0
        self.runner.cancel_pending()
        shape = self._input.shape if self._input is not None else (1, 1)
        self.params.set_process(process, shape)
        self.params.set_idle_message(self._input is not None)
        if self._help_dialog is not None and self._help_dialog.isVisible() and process is not None:
            self._help_dialog.show_process(process)
        self._refresh_everything()
        if process is not None:
            self._request_run(True)

    def _on_values_changed(self) -> None:
        if self.params.auto_apply():
            self._request_run(False)
        else:
            self.statusBar().showMessage("Parâmetros alterados. Pressione F5 ou clique em Aplicar.", 6000)

    def _request_run(self, immediate: bool) -> None:
        if self._process is None or self._input is None:
            return
        self._run_timer.start(0 if immediate else 35)

    def _start_run(self) -> None:
        if self._process is None or self._input is None:
            return
        values = clamp_values(self._process, self.params.values(), self._input.shape)
        job = Job(
            token=self._token(),
            process=self._process,
            image=self._input,
            values=values,
            original=self._steps[0].image if self.is_chained() else None,
        )
        self.runner.submit(job)

    def _on_busy_changed(self, busy: bool) -> None:
        if busy:
            self._busy_timer.start()
        else:
            self._busy_timer.stop()
            self.busy_bar.hide()

    def _show_busy(self) -> None:
        if self.runner.is_busy():
            self.busy_bar.show()

    def _on_job_finished(self, outcome: Outcome) -> None:
        if outcome.job.token != self._token():
            return      # resultado de uma entrada ou de um processo que já não está selecionado
        if outcome.error or outcome.result is None:
            self.params.set_error(f"O processo falhou: {outcome.error}")
            self.statusBar().showMessage("O processo não pôde ser aplicado com estes parâmetros.", 8000)
            return
        self.params.set_error("")
        self._outcome = outcome
        self._active_output = min(self._active_output, len(outcome.result.outputs) - 1)
        self._refresh_everything()
        description = outcome.job.process.describe(outcome.job.values)
        self.statusBar().showMessage(f"{description} · aplicado em {elapsed_text(outcome.elapsed)}", 10000)

    # ----------------------------------------------------------- encadeamento
    def commit_output(self, index: Optional[int] = None) -> None:
        outputs = self.current_outputs()
        if not outputs:
            return
        index = self._active_output if index is None else index
        index = min(max(index, 0), len(outputs) - 1)
        output = outputs[index]
        label = self._outcome.job.process.describe(self._outcome.job.values)
        if len(outputs) > 1:
            label += f": {output.title}"
        image = output.image
        image.flags.writeable = False
        self._steps.append(Step(label, image))
        if len(self._steps) > MAX_STEPS:
            del self._steps[1]
        self._set_current_input(clear_process=True)
        self.statusBar().showMessage(
            "A saída passou a ser a entrada. Selecione o próximo processo na lista.", 9000
        )

    def undo_step(self) -> None:
        if not self.is_chained():
            return
        removed = self._steps.pop()
        self._set_current_input(clear_process=False)
        self.statusBar().showMessage(f"Etapa desfeita: {removed.label}", 7000)

    def restore_original(self) -> None:
        if not self.is_chained():
            return
        del self._steps[1:]
        self._set_current_input(clear_process=False)
        self.statusBar().showMessage("Entrada restaurada para a imagem original.", 7000)

    def convert_to_gray(self) -> None:
        if self._input is None or self._input.ndim != 3:
            return
        gray = color_ops.to_gray(self._input)
        gray.flags.writeable = False
        self._steps.append(Step("Conversão para escala de cinza", gray))
        self._set_current_input(clear_process=False)
        self.statusBar().showMessage(
            "Entrada convertida para escala de cinza (luminância: 0,299 R + 0,587 G + 0,114 B).", 9000
        )

    # ------------------------------------------------------------------ salvar
    def _suggested_name(self, index: int) -> str:
        stem = Path(self._loaded.path).stem if self._loaded is not None else "imagem"
        outputs = self.current_outputs()
        process = self._outcome.job.process
        name = f"{stem}_{process.slug}"
        if len(outputs) > 1 and outputs[index].suffix:
            name += f"_{outputs[index].suffix}"
        return name + ".png"

    def save_output(self, index: Optional[int] = None) -> Optional[str]:
        outputs = self.current_outputs()
        if not outputs:
            return None
        index = self._active_output if index is None else index
        index = min(max(index, 0), len(outputs) - 1)
        suggested = str(Path(self._last_dir) / self._suggested_name(index))
        path, _ = QFileDialog.getSaveFileName(self, "Salvar resultado como PNG", suggested, SAVE_FILTER)
        if not path:
            return None
        return self._write(path, outputs[index].image)

    def _write(self, path: str, image: np.ndarray) -> Optional[str]:
        try:
            final = pngio.save_png(path, image)
        except Exception as error:      # noqa: BLE001
            QMessageBox.critical(self, "Erro ao salvar", f"Não foi possível salvar o arquivo:\n{path}\n\n{error}")
            return None
        self._last_dir = str(Path(final).resolve().parent)
        self.statusBar().showMessage(f"Imagem salva em {final}", 10000)
        return final

    def save_all_outputs(self) -> List[str]:
        outputs = self.current_outputs()
        if not outputs:
            return []
        if len(outputs) == 1:
            saved = self.save_output(0)
            return [saved] if saved else []
        process = self._outcome.job.process
        stem = Path(self._loaded.path).stem if self._loaded is not None else "imagem"
        suggested = str(Path(self._last_dir) / f"{stem}_{process.slug}.png")
        base, _ = QFileDialog.getSaveFileName(
            self, "Salvar todas as saídas (cada imagem recebe um sufixo no nome)", suggested, SAVE_FILTER
        )
        if not base:
            return []
        return self.write_all_outputs(base)

    def write_all_outputs(self, base: str, confirm: bool = True) -> List[str]:
        """Grava cada saída em ``<base>_<sufixo>.png``."""
        outputs = self.current_outputs()
        base_path = Path(base)
        if base_path.suffix.lower() == ".png":
            base_path = base_path.with_suffix("")
        targets = [
            base_path.with_name(f"{base_path.name}_{output.suffix or index + 1}.png")
            for index, output in enumerate(outputs)
        ]
        existing = [t.name for t in targets if t.exists()]
        if existing and confirm:
            answer = QMessageBox.question(
                self, "Substituir arquivos?",
                "Os arquivos abaixo já existem e serão substituídos:\n\n" + "\n".join(existing),
            )
            if answer != QMessageBox.StandardButton.Yes:
                return []
        saved = []
        for target, output in zip(targets, outputs):
            final = self._write(str(target), output.image)
            if final is None:
                break
            saved.append(final)
        if saved:
            self.statusBar().showMessage(f"{len(saved)} imagens salvas em {Path(saved[0]).parent}", 10000)
        return saved

    def copy_output(self) -> None:
        outputs = self.current_outputs()
        if outputs:
            index = min(self._active_output, len(outputs) - 1)
            QApplication.clipboard().setImage(array_to_qimage(outputs[index].image))
            self.statusBar().showMessage("Imagem de saída copiada para a área de transferência.", 6000)

    def _copy_panel(self, panel: ViewPanel) -> None:
        array = panel.view.array()
        if array is not None:
            QApplication.clipboard().setImage(array_to_qimage(array))
            self.statusBar().showMessage(f"Imagem copiada: {panel.title.full_text()}", 6000)

    # --------------------------------------------------------------- exibição
    def zoom_fit(self) -> None:
        self.linker.apply_to_all(lambda view: view.fit())
        self._update_zoom_label()

    def zoom_actual(self) -> None:
        self._zoom_all(lambda view: 1.0)

    def zoom_by(self, factor: float) -> None:
        self._zoom_all(lambda view: view.zoom() * factor)

    def _zoom_all(self, scale_for) -> None:
        reference = self.panel_input.view
        if not reference.has_image():
            return
        center = reference.mapToScene(reference.viewport().rect().center())
        scale = scale_for(reference)
        if self.linker.enabled:
            self.linker.apply_to_all(lambda view: view.set_zoom(scale, center))
        else:
            reference.set_zoom(scale, center)
        self._update_zoom_label()

    def _on_link_toggled(self, checked: bool) -> None:
        self.linker.enabled = checked
        if checked:
            self.linker.propagate(self.panel_input.view)

    def _on_show_original_toggled(self, _checked: bool) -> None:
        self._refresh_views()

    def _on_accessory_toggled(self, checked: bool) -> None:
        self.accessory.setVisible(checked)

    def _on_dark_toggled(self, checked: bool) -> None:
        theme.apply("dark" if checked else "light")

    def _on_panel_activated(self, panel: ViewPanel) -> None:
        if panel.role == "output" and panel.index != self._active_output and panel.index < len(self.current_outputs()):
            self._active_output = panel.index
            for other in self.output_panels:
                other.set_active(
                    other.isVisible() and len(self.current_outputs()) > 1 and other.index == self._active_output
                )
            self._refresh_accessory()

    def _on_hover(self, panel: ViewPanel, x: int, y: int) -> None:
        if x < 0:
            self.pixel_label.setText("")
            return
        size = panel.view.image_size()
        parts = [f"x = {x}, y = {y}"]
        for other in self._all_panels():
            array = other.view.array()
            if other.isVisible() and array is not None and other.view.image_size() == size:
                parts.append(f"{other.title.full_text()}: {pixel_text(array, x, y)}")
        self.pixel_label.setText("   ".join(parts))

    def _update_zoom_label(self) -> None:
        view = self.panel_input.view
        if not view.has_image():
            self.zoom_label.setText("")
            return
        text = f"Zoom {round(view.zoom() * 100)} %"
        if view.is_fit():
            text += " (ajustado)"
        self.zoom_label.setText(text)

    def _input_subtitle(self) -> str:
        name = self._loaded.name if self._loaded is not None else ""
        if not self.is_chained():
            return name
        return " › ".join(step.label for step in self._steps[1:])

    def _refresh_everything(self) -> None:
        self._refresh_views()
        self._refresh_accessory()
        self._refresh_actions()
        self._refresh_info()

    def _refresh_views(self) -> None:
        if self._input is None:
            self.stack.setCurrentWidget(self.welcome)
            return
        self.stack.setCurrentWidget(self.grid)

        panels: List[ViewPanel] = []
        if self.is_chained() and self.act_show_original.isChecked():
            self.panel_original.configure("original", 0, "Original", self._loaded.name, self._steps[0].image)
            panels.append(self.panel_original)

        self.panel_input.configure("input", 0, "Entrada", self._input_subtitle(), self._input)
        panels.append(self.panel_input)

        outputs = self.current_outputs()
        if outputs:
            description = self._outcome.job.process.describe(self._outcome.job.values)
            for index, output in enumerate(outputs):
                panel = self._output_panel(index)
                if len(outputs) == 1:
                    panel.configure("output", index, "Saída", description, output.image)
                else:
                    panel.configure("output", index, output.title, "", output.image)
                panel.set_active(len(outputs) > 1 and index == self._active_output)
                panels.append(panel)
        else:
            if self._process is None:
                self.panel_hint.view.placeholder = (
                    "Selecione um processo na lista à esquerda.\nO resultado aparece aqui."
                )
            else:
                self.panel_hint.view.placeholder = "Processando…"
            self.panel_hint.configure("hint", 0, "Saída", "", None)
            self.panel_hint.view.viewport().update()
            panels.append(self.panel_hint)

        for panel in self._all_panels():
            panel.setVisible(panel in panels)
        height, width = self._input.shape[:2]
        self.grid.set_panels(panels, width / height)
        QTimer.singleShot(0, self._sync_views)

    def _sync_views(self) -> None:
        if self.linker.enabled and self.panel_input.view.has_image() and not self.panel_input.view.is_fit():
            self.linker.propagate(self.panel_input.view)
        self._update_zoom_label()

    def _input_rows(self):
        """Dados da imagem de entrada, exibidos enquanto não há resultado."""
        report = self._input_report
        rows = [
            ("Arquivo", self._loaded.name if self._loaded is not None else ""),
            ("Largura × altura", f"{report.size_text} pixels"),
            ("Tipo", report.kind),
            ("Mínimo / máximo", f"{report.minimum} / {report.maximum}"),
            ("Média", fmt(report.mean, 2)),
            ("Desvio padrão", fmt(report.std, 2)),
            ("Entropia", fmt(report.entropy, 3) + " bits"),
        ]
        if self.is_chained():
            rows.append(("Etapas aplicadas", str(len(self._steps) - 1)))
            if self._input_vs_original is not None:
                rows.append(("PSNR (entrada × original)", psnr_text(self._input_vs_original[1])))
        return rows

    def _refresh_accessory(self) -> None:
        if self._input is None:
            self.accessory.set_state(AccessoryState())
            return
        state = AccessoryState(input_report=self._input_report)
        outcome = self._outcome
        outputs = self.current_outputs()
        if not outputs:
            state.rows_title = "Dados da entrada"
            state.rows = self._input_rows()
        else:
            index = min(self._active_output, len(outputs) - 1)
            result = outcome.result
            report = outcome.reports[index]
            state.output_report = report
            if len(outputs) > 1:
                state.output_title = f"Histograma: {outputs[index].title}"
            state.extras = result.extras
            state.extras_first = outcome.job.process.extras_first
            state.marks = result.marks
            state.band = result.band
            rows = [("Tempo de processamento", elapsed_text(outcome.elapsed))]
            rows.extend(result.metrics)
            if self.is_chained():
                # Ao encadear (ruído seguido de filtro, por exemplo), o que
                # interessa é o quanto a saída se aproxima da imagem original.
                if self._input_vs_original is not None:
                    rows.append(("PSNR (entrada × original)", psnr_text(self._input_vs_original[1])))
                versus_original = outcome.versus_original[index]
                if versus_original is not None:
                    rows.append(("PSNR (saída × original)", psnr_text(versus_original[1])))
            versus_input = outcome.versus_input[index]
            if versus_input is not None:
                rows.append(("MSE (saída × entrada)", fmt(versus_input[0], 2)))
                rows.append(("PSNR (saída × entrada)", psnr_text(versus_input[1])))
            rows.append((
                "Entropia (entrada → saída)",
                f"{fmt(self._input_report.entropy, 2)} → {fmt(report.entropy, 2)} bits",
            ))
            state.rows_title = "Dados do processo"
            state.rows = rows
        self.accessory.set_state(state)

    def _refresh_actions(self) -> None:
        has_image = self._input is not None
        outputs = self.current_outputs()
        has_output = bool(outputs)
        self.act_save.setEnabled(has_output)
        self.act_save_all.setEnabled(len(outputs) > 1)
        self.act_copy.setEnabled(has_output)
        self.act_commit.setEnabled(has_output)
        self.act_undo.setEnabled(self.is_chained())
        self.act_restore.setEnabled(self.is_chained())
        self.act_gray.setEnabled(has_image and self._input.ndim == 3)
        for action in (self.act_fit, self.act_actual, self.act_zoom_in, self.act_zoom_out):
            action.setEnabled(has_image)
        self.act_apply.setEnabled(has_image and self._process is not None)
        self.act_defaults.setEnabled(self._process is not None and bool(self._process.params))
        self.act_help.setEnabled(self._process is not None)
        self.params.set_idle_message(has_image)

    def _refresh_info(self) -> None:
        if self._input_report is None:
            self.info_label.setText("Nenhuma imagem aberta")
            return
        report = self._input_report
        self.info_label.setText(f"Entrada: {report.size_text} · {report.kind}")

    # ------------------------------------------------------------------ ajuda
    def show_process_help(self) -> None:
        if self._process is None:
            self.statusBar().showMessage("Selecione um processo para ver a explicação.", 5000)
            return
        if self._help_dialog is None:
            self._help_dialog = HelpDialog(self)
        self._help_dialog.show_process(self._process)
        self._help_dialog.show()
        self._help_dialog.raise_()
        self._help_dialog.activateWindow()

    def _open_image_dialog(self, title: str, array: np.ndarray) -> None:
        dialog = ImageDialog(title, array, self)
        dialog.show()

    def show_shortcuts(self) -> None:
        rows = [
            ("Ctrl+O", "Abrir imagem (ou arraste o arquivo para a janela)"),
            ("Ctrl+S", "Salvar a imagem de saída em um novo PNG"),
            ("Ctrl+Shift+S", "Salvar todas as saídas (decomposições, Laplaciano)"),
            ("Ctrl+Enter", "Usar a saída como entrada do próximo processo"),
            ("Ctrl+Z / Ctrl+R", "Desfazer a última etapa / voltar ao original"),
            ("Ctrl+G", "Converter a entrada colorida para escala de cinza"),
            ("F5", "Aplicar o processo com os parâmetros atuais"),
            ("F1", "Explicação do processo selecionado"),
            ("Ctrl+0 / Ctrl+1", "Ajustar à janela / tamanho real (100%)"),
            ("Roda do mouse", "Zoom na imagem em torno do cursor"),
            ("Arrastar", "Mover a imagem ampliada"),
            ("Duplo clique", "Alternar entre ajustar e 100%"),
            ("F9 / Ctrl+T", "Ocultar o painel de dados / alternar o tema"),
        ]
        body = "".join(f"<tr><td><b>{keys}</b>&nbsp;&nbsp;&nbsp;</td><td>{text}</td></tr>" for keys, text in rows)
        tips = (
            "<p><b>Encadear processos:</b> aplique um ruído, clique em <i>Usar saída como entrada</i> e escolha "
            "um filtro. A imagem original continua visível e o painel de dados mostra o PSNR em relação a ela.</p>"
            "<p><b>Leitura de valores:</b> passe o mouse sobre uma imagem para ver a intensidade do pixel em "
            "todas as imagens, e sobre um histograma para ver a contagem de cada nível.</p>"
        )
        QMessageBox.information(self, "Atalhos e dicas de uso", f"<table>{body}</table>{tips}")

    def show_about(self) -> None:
        QMessageBox.about(
            self, f"Sobre o {APP_NAME}",
            f"<h3>{APP_NAME} {__version__}</h3>"
            f"<p>{APP_SUBTITLE}.</p>"
            "<p>Projeto da 3ª unidade da disciplina Introdução ao Processamento Digital de Imagens "
            "(UFPB, CI, DSC).</p>"
            "<p>Os algoritmos são implementados em NumPy e seguem a notação de Gonzalez &amp; Woods, "
            "<i>Processamento Digital de Imagens</i>. A interface usa Qt (PySide6).</p>",
        )

    # ---------------------------------------------------------------- eventos
    def dragEnterEvent(self, event) -> None:       # noqa: N802
        if event.mimeData().hasUrls() and any(url.isLocalFile() for url in event.mimeData().urls()):
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:            # noqa: N802
        for url in event.mimeData().urls():
            if url.isLocalFile():
                self.open_image(url.toLocalFile())
                event.acceptProposedAction()
                return

    def resizeEvent(self, event) -> None:          # noqa: N802
        super().resizeEvent(event)
        self._adapt_toolbar()
        QTimer.singleShot(0, self._update_zoom_label)

    def closeEvent(self, event) -> None:           # noqa: N802
        self._save_settings()
        self._run_timer.stop()
        self.runner.shutdown()
        super().closeEvent(event)
