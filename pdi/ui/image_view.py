"""Visualização de imagens: zoom, arrasto, leitura de pixel e vistas sincronizadas."""

from __future__ import annotations

import html
import math
from typing import List, Optional, Tuple

import numpy as np
from PySide6.QtCore import QObject, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFontMetrics, QImage, QPainter, QPen, QPixmap, QTransform
from PySide6.QtWidgets import (
    QFrame,
    QGraphicsPixmapItem,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QMenu,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from . import icons, theme

MIN_ZOOM = 0.02
MAX_ZOOM = 64.0
ZOOM_STEP = 1.25


def rich_tip(text: str) -> str:
    """Dica de ferramenta com quebra automática de linha.

    O Qt só quebra as linhas de dicas em texto formatado. O texto é escapado
    para que sinais como ``<`` e ``>`` das fórmulas não sejam lidos como HTML.
    """
    if not text:
        return ""
    return "<qt>" + html.escape(text).replace("\n", "<br>") + "</qt>"


def array_to_qimage(array: np.ndarray) -> QImage:
    """Converte uma imagem NumPy (cinza ou RGB, 8 bits) em ``QImage``."""
    array = np.ascontiguousarray(array)
    height, width = array.shape[:2]
    if array.ndim == 2:
        image = QImage(array.data, width, height, width, QImage.Format.Format_Grayscale8)
    else:
        image = QImage(array.data, width, height, 3 * width, QImage.Format.Format_RGB888)
    return image.copy()     # a cópia desvincula a QImage da memória do NumPy


class ElidedLabel(QLabel):
    """Rótulo de uma linha que abrevia o texto com reticências quando falta espaço."""

    def __init__(self, text: str = "", mode: Qt.TextElideMode = Qt.TextElideMode.ElideRight, parent=None):
        super().__init__(parent)
        self._full_text = ""
        self._mode = mode
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.setMinimumWidth(10)
        self.setText(text)

    def setText(self, text: str) -> None:      # noqa: N802 (nome definido pelo Qt)
        self._full_text = text
        self.setToolTip(rich_tip(text))
        self._refresh()

    def full_text(self) -> str:
        return self._full_text

    def resizeEvent(self, event) -> None:      # noqa: N802
        super().resizeEvent(event)
        self._refresh()

    def _refresh(self) -> None:
        metrics = QFontMetrics(self.font())
        super().setText(metrics.elidedText(self._full_text, self._mode, max(0, self.width() - 2)))

    def sizeHint(self) -> QSize:               # noqa: N802
        metrics = QFontMetrics(self.font())
        return QSize(metrics.horizontalAdvance(self._full_text) + 4, metrics.height() + 2)


class ImageView(QGraphicsView):
    """Área de exibição de uma imagem.

    * roda do mouse: zoom em torno do cursor;
    * arrastar: desloca a imagem;
    * duplo clique: alterna entre "ajustar à janela" e 100%.

    Em reduções fortes a imagem é exibida a partir de versões previamente
    reduzidas com média de área, o que evita o serrilhado (aliasing) que
    falsearia a aparência de ruídos e texturas.
    """

    hovered = Signal(int, int)       # coordenadas do pixel sob o cursor, ou (-1, -1)
    viewChanged = Signal()           # zoom ou posição alterados pelo usuário
    pressed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)

        self._item = QGraphicsPixmapItem()
        self._item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self._scene.addItem(self._item)
        self._outline = QGraphicsRectItem()
        self._outline.setZValue(1)
        self._scene.addItem(self._outline)

        self._array: Optional[np.ndarray] = None
        self._levels: List[QImage] = []
        self._pixmaps = {}
        self._level = 0
        self._fit = True
        self._silent = 0
        self.placeholder = ""

        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        self.setMouseTracking(True)
        self.setMinimumSize(60, 60)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self.horizontalScrollBar().valueChanged.connect(self._on_scrolled)
        self.verticalScrollBar().valueChanged.connect(self._on_scrolled)
        theme.notifier().changed.connect(self._apply_theme)
        self._apply_theme()

    # ------------------------------------------------------------------ dados
    def has_image(self) -> bool:
        return self._array is not None

    def array(self) -> Optional[np.ndarray]:
        return self._array

    def image_size(self) -> Tuple[int, int]:
        """``(largura, altura)`` da imagem exibida, ou ``(0, 0)``."""
        if self._array is None:
            return 0, 0
        return int(self._array.shape[1]), int(self._array.shape[0])

    def set_image(self, array: Optional[np.ndarray]) -> None:
        if array is self._array:
            return      # mesma imagem (as matrizes não são alteradas depois de criadas)
        previous_size = self.image_size()
        self._array = array
        self._levels = []
        self._pixmaps = {}
        self._level = 0

        if array is None:
            self._item.setPixmap(QPixmap())
            self._item.setTransform(QTransform())
            self._outline.setRect(QRectF())
            self._scene.setSceneRect(QRectF())
            self.viewport().update()
            return

        image = array_to_qimage(array)
        self._levels = [image]
        width, height = self.image_size()
        rect = QRectF(0, 0, width, height)
        self._silent += 1
        try:
            self._scene.setSceneRect(rect)
            self._outline.setRect(rect)
            if self._fit or previous_size != (width, height):
                self._fit = True
                self._apply_fit()
            # A imagem mudou: o pixmap precisa ser recriado mesmo que o zoom
            # (e portanto o nível da pirâmide) continue o mesmo.
            self._refresh_level(force=True)
        finally:
            self._silent -= 1
        self.viewport().update()

    # ------------------------------------------------------------- pirâmide
    def _pixmap_for_level(self, level: int) -> QPixmap:
        while len(self._levels) <= level:
            previous = self._levels[-1]
            reduced = previous.scaled(
                max(1, previous.width() // 2),
                max(1, previous.height() // 2),
                Qt.AspectRatioMode.IgnoreAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            self._levels.append(reduced)
        if level not in self._pixmaps:
            self._pixmaps[level] = QPixmap.fromImage(self._levels[level])
        return self._pixmaps[level]

    def _refresh_level(self, force: bool = False) -> None:
        if self._array is None:
            return
        scale = self.zoom()
        width, height = self.image_size()
        level = 0
        if scale < 0.5:
            level = int(math.floor(math.log2(1.0 / max(scale, 1e-6))))
            level = max(0, min(level, int(math.log2(max(1, min(width, height))))))
        if force or level != self._level or self._item.pixmap().isNull():
            pixmap = self._pixmap_for_level(level)
            self._level = level
            self._item.setPixmap(pixmap)
            self._item.setTransform(
                QTransform.fromScale(width / pixmap.width(), height / pixmap.height())
            )
        # Ampliações usam vizinho mais próximo para mostrar os pixels como são.
        smooth = scale < 1.0
        self._item.setTransformationMode(
            Qt.TransformationMode.SmoothTransformation if smooth else Qt.TransformationMode.FastTransformation
        )

    # ----------------------------------------------------------------- zoom
    def zoom(self) -> float:
        return float(self.transform().m11())

    def is_fit(self) -> bool:
        return self._fit

    def _fit_scale(self) -> float:
        width, height = self.image_size()
        if width == 0 or height == 0:
            return 1.0
        margin = 10
        available_w = max(8, self.viewport().width() - margin)
        available_h = max(8, self.viewport().height() - margin)
        scale = min(available_w / width, available_h / height)
        if scale >= 1.0:
            # Ao ampliar, usa apenas fatores inteiros (1x, 2x, 3x...): cada pixel
            # vira um bloco exato, sem interpolação que altere a aparência.
            scale = float(math.floor(scale))
        return max(MIN_ZOOM / 4, scale)

    def _apply_fit(self) -> None:
        if self._array is None:
            return
        width, height = self.image_size()
        self._silent += 1
        try:
            scale = self._fit_scale()
            self.setTransform(QTransform.fromScale(scale, scale))
            self._refresh_level()
            self.centerOn(QPointF(width / 2.0, height / 2.0))
        finally:
            self._silent -= 1

    def fit(self) -> None:
        """Ajusta a imagem inteira à área disponível."""
        self._fit = True
        self._apply_fit()

    def set_zoom(self, scale: float, center: Optional[QPointF] = None) -> None:
        """Define o fator de zoom (1.0 = 100%), opcionalmente centrando em um ponto da imagem."""
        if self._array is None:
            return
        scale = min(MAX_ZOOM, max(min(MIN_ZOOM, self._fit_scale()), scale))
        self._fit = False
        self._silent += 1
        try:
            anchor = self.transformationAnchor()
            if center is not None:
                self.setTransformationAnchor(QGraphicsView.ViewportAnchor.NoAnchor)
            self.setTransform(QTransform.fromScale(scale, scale))
            self._refresh_level()
            if center is not None:
                self.centerOn(center)
                self.setTransformationAnchor(anchor)
        finally:
            self._silent -= 1

    def zoom_by(self, factor: float) -> None:
        if self._array is None:
            return
        center = self.mapToScene(self.viewport().rect().center())
        self.set_zoom(self.zoom() * factor, center)
        self.viewChanged.emit()

    def view_state(self):
        """Estado de visualização ``(ajustado, zoom, centro)`` para sincronizar outras vistas."""
        center = self.mapToScene(self.viewport().rect().center())
        return self._fit, self.zoom(), center

    def apply_view_state(self, state) -> None:
        fitted, scale, center = state
        if fitted:
            self.fit()
        else:
            self.set_zoom(scale, center)

    # ---------------------------------------------------------------- eventos
    def _on_scrolled(self) -> None:
        if not self._silent:
            self.viewChanged.emit()

    def wheelEvent(self, event) -> None:       # noqa: N802
        if self._array is None:
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = ZOOM_STEP ** (delta / 120.0)
        scale = min(MAX_ZOOM, max(min(MIN_ZOOM, self._fit_scale()), self.zoom() * factor))
        self._fit = False
        self._silent += 1
        try:
            self.setTransform(QTransform.fromScale(scale, scale))
            self._refresh_level()
        finally:
            self._silent -= 1
        self.viewChanged.emit()
        event.accept()

    def mouseDoubleClickEvent(self, event) -> None:     # noqa: N802
        if self._array is None:
            return
        if self._fit:
            self.set_zoom(1.0, self.mapToScene(event.position().toPoint()))
        else:
            self.fit()
        self.viewChanged.emit()
        event.accept()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        self.pressed.emit()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:   # noqa: N802
        super().mouseMoveEvent(event)
        if self._array is None:
            return
        point = self.mapToScene(event.position().toPoint())
        x, y = int(math.floor(point.x())), int(math.floor(point.y()))
        width, height = self.image_size()
        if 0 <= x < width and 0 <= y < height:
            self.hovered.emit(x, y)
        else:
            self.hovered.emit(-1, -1)

    def leaveEvent(self, event) -> None:       # noqa: N802
        super().leaveEvent(event)
        self.hovered.emit(-1, -1)

    def resizeEvent(self, event) -> None:      # noqa: N802
        super().resizeEvent(event)
        if self._fit:
            self._apply_fit()

    def drawForeground(self, painter: QPainter, rect: QRectF) -> None:   # noqa: N802
        if self._array is not None or not self.placeholder:
            return
        painter.save()
        painter.resetTransform()
        painter.setPen(QColor(theme.current().text_muted))
        painter.drawText(
            self.viewport().rect().adjusted(12, 12, -12, -12),
            Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
            self.placeholder,
        )
        painter.restore()

    def _apply_theme(self) -> None:
        current = theme.current()
        self.setBackgroundBrush(QColor(current.canvas))
        pen = QPen(QColor(current.border_strong))
        pen.setCosmetic(True)
        self._outline.setPen(pen)
        self.viewport().update()


class ViewLinker(QObject):
    """Mantém o mesmo zoom e a mesma posição em todas as vistas de imagens de mesmo tamanho."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._views: List[ImageView] = []
        self._busy = False
        self.enabled = True

    def add(self, view: ImageView) -> None:
        self._views.append(view)
        view.viewChanged.connect(lambda source=view: self.propagate(source))

    def propagate(self, source: ImageView) -> None:
        if self._busy or not self.enabled or not source.has_image():
            return
        self._busy = True
        try:
            state = source.view_state()
            for view in self._views:
                if view is source or not view.has_image() or not view.isVisible():
                    continue
                if view.image_size() == source.image_size():
                    view.apply_view_state(state)
        finally:
            self._busy = False

    def apply_to_all(self, action) -> None:
        """Executa ``action(vista)`` em todas as vistas visíveis, sem propagação cruzada."""
        self._busy = True
        try:
            for view in self._views:
                if view.has_image() and view.isVisible():
                    action(view)
        finally:
            self._busy = False


class ViewPanel(QFrame):
    """Moldura com título, legenda e botões em torno de uma ``ImageView``."""

    activated = Signal(object)
    saveRequested = Signal(object)
    useRequested = Signal(object)
    copyRequested = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("ViewPanel")
        self.setProperty("active", False)
        self.role = "input"
        self.index = 0

        # O título ocupa a largura de que precisa; a legenda fica com o restante.
        self.title = ElidedLabel()
        self.title.setObjectName("ViewTitle")
        self.title.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        self.subtitle = ElidedLabel(mode=Qt.TextElideMode.ElideMiddle)
        self.subtitle.setObjectName("ViewSubtitle")

        self.use_button = self._tool_button("Usar esta imagem como nova entrada")
        self.save_button = self._tool_button("Salvar esta imagem em um arquivo PNG")
        self.use_button.clicked.connect(lambda: self.useRequested.emit(self))
        self.save_button.clicked.connect(lambda: self.saveRequested.emit(self))

        # Altura fixa: as imagens ficam alinhadas entre painéis com e sem botões.
        self.header = QWidget()
        self.header.setObjectName("Transparent")
        self.header.setFixedHeight(ViewGrid.HEADER)
        header = QHBoxLayout(self.header)
        header.setContentsMargins(9, 0, 4, 0)
        header.setSpacing(6)
        header.addWidget(self.title)
        header.addWidget(self.subtitle, 1)
        header.addWidget(self.save_button)
        header.addWidget(self.use_button)

        self.view = ImageView()
        self.view.pressed.connect(lambda: self.activated.emit(self))
        self.view.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.view.customContextMenuRequested.connect(self._open_menu)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(1, 1, 1, 1)
        layout.setSpacing(0)
        layout.addWidget(self.header)
        layout.addWidget(self.view, 1)

        theme.notifier().changed.connect(self._refresh_icons)
        self._refresh_icons()

    @staticmethod
    def _tool_button(tip: str) -> QToolButton:
        button = QToolButton()
        button.setToolTip(tip)
        button.setAutoRaise(True)
        button.setIconSize(QSize(16, 16))
        button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        return button

    def _refresh_icons(self) -> None:
        self.use_button.setIcon(icons.icon("use", 16))
        self.save_button.setIcon(icons.icon("save", 16))

    def _open_menu(self, position) -> None:
        """Menu de contexto da imagem (botão direito)."""
        if not self.view.has_image():
            return
        menu = QMenu(self)
        copy_action = menu.addAction(icons.icon("copy", 16), "Copiar imagem")
        save_action = use_action = None
        if self.role == "output":
            save_action = menu.addAction(icons.icon("save", 16), "Salvar esta imagem como PNG…")
            use_action = menu.addAction(icons.icon("use", 16), "Usar como nova entrada")
        menu.addSeparator()
        fit_action = menu.addAction(icons.icon("fit", 16), "Ajustar à janela")
        actual_action = menu.addAction(icons.icon("actual", 16), "Tamanho real (100%)")
        chosen = menu.exec(self.view.mapToGlobal(position))
        if chosen is None:
            return
        if chosen is copy_action:
            self.copyRequested.emit(self)
        elif chosen is save_action:
            self.saveRequested.emit(self)
        elif chosen is use_action:
            self.useRequested.emit(self)
        elif chosen is fit_action:
            self.view.fit()
            self.view.viewChanged.emit()
        elif chosen is actual_action:
            self.view.set_zoom(1.0, self.view.mapToScene(position))
            self.view.viewChanged.emit()

    def configure(self, role: str, index: int, title: str, subtitle: str, array: Optional[np.ndarray]) -> None:
        self.role = role
        self.index = index
        self.title.setText(title)
        self.subtitle.setText(subtitle)
        is_output = role == "output"
        self.use_button.setVisible(is_output)
        self.save_button.setVisible(is_output)
        self.view.set_image(array)

    def set_active(self, active: bool) -> None:
        if bool(self.property("active")) != active:
            self.setProperty("active", active)
            self.style().unpolish(self)
            self.style().polish(self)
            self.update()


class ViewGrid(QWidget):
    """Organiza os painéis de imagem em uma grade que maximiza o tamanho das imagens."""

    GAP = 6
    HEADER = 28

    def __init__(self, parent=None):
        super().__init__(parent)
        self._panels: List[ViewPanel] = []
        self._aspect = 1.0
        self.setMinimumSize(200, 140)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_panels(self, panels: List[ViewPanel], aspect: float) -> None:
        """Define os painéis visíveis e a razão largura/altura das imagens exibidas."""
        self._panels = list(panels)
        self._aspect = aspect if aspect > 0 else 1.0
        self.relayout()

    def best_grid(self, count: int) -> Tuple[int, int]:
        """Número de ``(linhas, colunas)`` que resulta nas maiores imagens possíveis."""
        best = (1, max(1, count))
        best_scale = -1.0
        for rows in range(1, count + 1):
            cols = int(math.ceil(count / rows))
            cell_w = (self.width() - self.GAP * (cols - 1)) / cols
            cell_h = (self.height() - self.GAP * (rows - 1)) / rows - self.HEADER
            if cell_w <= 0 or cell_h <= 0:
                continue
            scale = min(cell_w / self._aspect, cell_h)
            if scale > best_scale + 1e-6:
                best_scale = scale
                best = (rows, cols)
        return best

    def relayout(self) -> None:
        count = len(self._panels)
        if count == 0:
            return
        rows, cols = self.best_grid(count)
        cell_w = (self.width() - self.GAP * (cols - 1)) / cols
        cell_h = (self.height() - self.GAP * (rows - 1)) / rows
        for position, panel in enumerate(self._panels):
            row, col = divmod(position, cols)
            x = round(col * (cell_w + self.GAP))
            y = round(row * (cell_h + self.GAP))
            right = round(col * (cell_w + self.GAP) + cell_w)
            bottom = round(row * (cell_h + self.GAP) + cell_h)
            panel.setGeometry(x, y, max(1, right - x), max(1, bottom - y))

    def resizeEvent(self, event) -> None:      # noqa: N802
        super().resizeEvent(event)
        self.relayout()
