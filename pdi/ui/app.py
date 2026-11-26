"""Inicialização da aplicação Qt."""

from __future__ import annotations

import os
import sys
import traceback
from typing import List, Optional

from PySide6.QtCore import QByteArray, QLibraryInfo, QLocale, QRectF, QSettings, Qt, QTimer, QTranslator
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QApplication, QMessageBox

from .. import APP_NAME
from . import theme
from .main_window import MainWindow, example_files

_APP_ICON = (
    b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
    b'<rect width="64" height="64" rx="14" fill="#2a78d6"/>'
    b'<path fill="#ffffff" d="M12 48V36h8v12zM23 48V22h8v26zM34 48V30h8v18zM45 48V14h8v34z"/>'
    b'</svg>'
)


def app_icon() -> QIcon:
    icon = QIcon()
    renderer = QSvgRenderer(QByteArray(_APP_ICON))
    for side in (16, 24, 32, 48, 64, 128, 256):
        pixmap = QPixmap(side, side)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        renderer.render(painter, QRectF(0, 0, side, side))
        painter.end()
        icon.addPixmap(pixmap)
    return icon


def _excepthook(kind, value, trace) -> None:
    """Mostra erros inesperados em uma caixa de diálogo em vez de fechar o programa em silêncio."""
    details = "".join(traceback.format_exception(kind, value, trace))
    if sys.stderr is not None:
        sys.stderr.write(details)
    if QApplication.instance() is not None:
        box = QMessageBox(QMessageBox.Icon.Critical, "Erro inesperado", f"Ocorreu um erro inesperado:\n{value}")
        box.setDetailedText(details)
        box.exec()


def _preferred_theme() -> str:
    if os.environ.get("PDI_NO_SETTINGS") != "1":
        stored = QSettings("UFPB", "PDIStudio").value("theme", "")
        if stored in theme.THEMES:
            return stored
    return theme.system_theme_name()


def create_application(argv: Optional[List[str]] = None) -> QApplication:
    """Cria (ou reutiliza) a ``QApplication`` com idioma, tema e ícone configurados."""
    app = QApplication.instance()
    if app is None:
        app = QApplication(list(argv) if argv is not None else sys.argv)
    app.setApplicationName(APP_NAME)
    app.setOrganizationName("UFPB")

    # Números com vírgula decimal e botões padrão em português.
    QLocale.setDefault(QLocale(QLocale.Language.Portuguese, QLocale.Country.Brazil))
    translator = QTranslator(app)
    translations = QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)
    for name in ("qtbase_pt_BR", "qtbase_pt"):
        if translator.load(name, translations):
            app.installTranslator(translator)
            break
    app._translator = translator      # mantém a referência viva

    if sys.platform == "win32":
        try:    # faz a barra de tarefas do Windows usar o ícone do programa
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("ufpb.pdi.studio")
        except Exception:       # noqa: BLE001
            pass

    app.setWindowIcon(app_icon())
    theme.apply(_preferred_theme())
    return app


def _self_test(app: QApplication, window: MainWindow, screenshot: str) -> None:
    """Abre um exemplo, aplica um processo, salva uma captura da janela e encerra.

    Usado para verificar a instalação: ``python main.py --selftest captura.png``.
    """
    state = {"ticks": 0}

    def finish(code: int) -> None:
        if screenshot:
            window.grab().save(screenshot)
        window.close()
        app.exit(code)

    def poll() -> None:
        state["ticks"] += 1
        if window.current_outputs():
            QTimer.singleShot(250, lambda: finish(0))
        elif state["ticks"] > 200:
            finish(1)
        else:
            QTimer.singleShot(50, poll)

    def start() -> None:
        examples = example_files()
        if not examples or not window.open_image(str(examples[0])):
            finish(1)
            return
        window.select_process("median")
        poll()

    QTimer.singleShot(200, start)


def run(argv: List[str]) -> int:
    arguments = list(argv[1:])
    if "--reset" in arguments:
        # Restaura as preferências (tema, tamanho da janela, última pasta).
        arguments.remove("--reset")
        QSettings("UFPB", "PDIStudio").clear()

    app = create_application(argv)
    sys.excepthook = _excepthook

    screenshot = None
    if "--selftest" in arguments:
        position = arguments.index("--selftest")
        screenshot = arguments[position + 1] if position + 1 < len(arguments) else ""
        del arguments[position:position + 2]
        os.environ["PDI_NO_SETTINGS"] = "1"

    window = MainWindow()
    if screenshot is not None:
        window.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        window.resize(1280, 752)
        window.show()
    elif window.start_maximized:
        window.showMaximized()
    else:
        window.show()

    if screenshot is not None:
        _self_test(app, window, screenshot)
    else:
        files = [argument for argument in arguments if not argument.startswith("-")]
        if files:
            QTimer.singleShot(0, lambda: window.open_image(files[0]))
    return app.exec()
