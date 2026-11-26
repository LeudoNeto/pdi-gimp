"""Painel de dados e imagens acessórias.

Mostra, em uma faixa de cartões, os histogramas da entrada e da saída, os
dados auxiliares do processo (curva de transformação, máscara, espectro...) e
as métricas extraídas das imagens.
"""

from __future__ import annotations

import html
from dataclasses import dataclass, field
from typing import Any, List, Optional, Tuple

import numpy as np
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ..core.metrics import ImageReport
from ..processes import CurveExtra, ImageExtra, KernelExtra, fmt
from . import theme
from .charts import CurveChart, HistogramChart, KernelView
from .image_view import ElidedLabel, array_to_qimage

Row = Tuple[str, str]


@dataclass
class AccessoryState:
    """Tudo o que o painel precisa para se desenhar."""

    input_report: Optional[ImageReport] = None
    input_title: str = "Histograma da entrada"
    output_report: Optional[ImageReport] = None
    output_title: str = "Histograma da saída"
    extras: List[Any] = field(default_factory=list)
    extras_first: bool = False
    marks: List[Tuple[float, str]] = field(default_factory=list)
    band: Optional[Tuple[int, int]] = None
    rows_title: str = "Dados do processo"
    rows: List[Row] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Cartões
# --------------------------------------------------------------------------- #

class Card(QFrame):
    """Cartão com título, conteúdo e uma nota opcional no rodapé."""

    def __init__(self, title: str, content: QWidget, note: str = "", parent=None):
        super().__init__(parent)
        self.setObjectName("Card")
        self.content = content
        self.title_label = ElidedLabel(title)
        self.title_label.setObjectName("CardTitle")
        self.note_label = ElidedLabel(note)
        self.note_label.setObjectName("CardNote")
        self._note = note

        layout = QVBoxLayout(self)
        layout.setContentsMargins(9, 6, 9, 7)
        layout.setSpacing(3)
        layout.addWidget(self.title_label)
        layout.addWidget(content, 1)
        layout.addWidget(self.note_label)
        self.note_label.setVisible(bool(note))

    def set_title(self, title: str) -> None:
        self.title_label.setText(title)

    def set_note(self, note: str) -> None:
        self._note = note
        self.note_label.setText(note)
        self.note_label.setVisible(bool(note))

    def show_temporary_note(self, text: str) -> None:
        """Mostra ``text`` no rodapé; com texto vazio, volta à nota permanente."""
        self.note_label.setText(text or self._note)
        self.note_label.setVisible(bool(text or self._note))


class Thumbnail(QWidget):
    """Miniatura clicável de uma imagem acessória."""

    clicked = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._image: Optional[QImage] = None
        self._cache: Optional[QPixmap] = None
        self._cache_key = None
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("Clique para ampliar")
        self.setMinimumSize(90, 70)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        theme.notifier().changed.connect(self.update)

    def set_array(self, array: np.ndarray) -> None:
        self._image = array_to_qimage(array)
        self._cache = None
        self.update()

    def aspect(self) -> float:
        if self._image is None or self._image.height() == 0:
            return 1.0
        return self._image.width() / self._image.height()

    def paintEvent(self, event) -> None:           # noqa: N802
        painter = QPainter(self)
        current = theme.current()
        painter.fillRect(self.rect(), QColor(current.canvas))
        if self._image is None:
            return
        ratio = self.devicePixelRatioF()
        scale = min(self.width() / self._image.width(), self.height() / self._image.height())
        width = max(1, round(self._image.width() * scale))
        height = max(1, round(self._image.height() * scale))
        key = (width, height, ratio)
        if self._cache is None or self._cache_key != key:
            mode = Qt.TransformationMode.SmoothTransformation if scale < 1 else Qt.TransformationMode.FastTransformation
            scaled = self._image.scaled(
                max(1, round(width * ratio)), max(1, round(height * ratio)),
                Qt.AspectRatioMode.IgnoreAspectRatio, mode,
            )
            self._cache = QPixmap.fromImage(scaled)
            self._cache.setDevicePixelRatio(ratio)
            self._cache_key = key
        x = (self.width() - width) // 2
        y = (self.height() - height) // 2
        painter.drawPixmap(x, y, self._cache)
        painter.setPen(QColor(current.border_strong))
        painter.drawRect(QRectF(x - 0.5, y - 0.5, width, height))

    def mouseReleaseEvent(self, event) -> None:    # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            self.clicked.emit()


class TableLabel(QScrollArea):
    """Tabela de métricas em texto formatado, com rolagem vertical se necessário."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.label = QLabel()
        self.label.setObjectName("Transparent")
        self.label.setTextFormat(Qt.TextFormat.RichText)
        self.label.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.label.setWordWrap(True)
        self.setWidget(self.label)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.viewport().setAutoFillBackground(False)
        self.label.setAutoFillBackground(False)

    def set_html(self, html: str) -> None:
        self.label.setText(html)


def _small(points: float) -> str:
    return f"font-size:{max(7.0, points - 1.0):.1f}pt;"


def stats_note(report: ImageReport) -> str:
    """Resumo estatístico em uma linha, exibido abaixo do histograma."""
    return (
        f"Média {fmt(report.mean, 1)} · Desvio {fmt(report.std, 1)} · "
        f"Mín. {report.minimum} · Máx. {report.maximum}"
    )


def rows_html(rows: List[Row], points: float) -> str:
    """Tabela de pares (rótulo, valor)."""
    current = theme.current()
    name = f'style="color:{current.text_secondary}; {_small(points)}"'
    cell = f'style="color:{current.text}; {_small(points)}"'
    body = "".join(
        f'<tr><td {name}>{html.escape(label)}</td>'
        f'<td align="right" {cell}>&nbsp;&nbsp;{html.escape(value)}</td></tr>'
        for label, value in rows
    )
    return f'<table cellspacing="0" cellpadding="1" width="100%">{body}</table>'


# --------------------------------------------------------------------------- #
# Faixa de cartões
# --------------------------------------------------------------------------- #

class _Strip(QScrollArea):
    """Área de rolagem horizontal (a roda do mouse rola na horizontal)."""

    def wheelEvent(self, event) -> None:           # noqa: N802
        bar = self.horizontalScrollBar()
        if bar.maximum() > 0:
            delta = event.angleDelta().y() or event.angleDelta().x()
            bar.setValue(bar.value() - delta)
            event.accept()
        else:
            event.ignore()


class AccessoryPanel(QWidget):
    """Faixa inferior com histogramas, dados auxiliares e métricas."""

    imageRequested = Signal(str, object)

    HEIGHT = 174
    EMPTY = "Histogramas, métricas e imagens auxiliares do processo aparecem aqui."

    def __init__(self, parent=None):
        super().__init__(parent)
        self._state = AccessoryState()
        self._signature: List[Tuple[str, str]] = []
        self._cards: List[Card] = []

        self._host = QWidget()
        self._host.setObjectName("CardStrip")
        self._row = QHBoxLayout(self._host)
        self._row.setContentsMargins(0, 0, 0, 0)
        self._row.setSpacing(6)

        self._hint = QLabel(self.EMPTY)
        self._hint.setObjectName("Hint")
        self._hint.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self._scroll = _Strip()
        self._scroll.setWidget(self._host)
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._scroll.viewport().setAutoFillBackground(False)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._hint)
        layout.addWidget(self._scroll)
        self.setFixedHeight(self.HEIGHT)
        self._scroll.hide()
        theme.notifier().changed.connect(lambda: self.set_state(self._state, force=True))

    # ---------------------------------------------------------------- estado
    def state(self) -> AccessoryState:
        return self._state

    def cards(self) -> List[Card]:
        return list(self._cards)

    def set_state(self, state: AccessoryState, force: bool = False) -> None:
        self._state = state
        if state.input_report is None:
            self._clear()
            self._signature = []
            self._scroll.hide()
            self._hint.show()
            return
        self._hint.hide()
        self._scroll.show()

        plan = self._plan(state)
        signature = [(kind, key) for kind, key, _ in plan]
        if force or signature != self._signature:
            self._clear()
            for kind, _, payload in plan:
                card = self._build(kind)
                self._cards.append(card)
                self._row.addWidget(card, 1 if kind == "hist" else 0)
            self._row.addStretch(0)
            self._signature = signature
        for card, (kind, _, payload) in zip(self._cards, plan):
            self._fill(card, kind, payload)

    def _plan(self, state: AccessoryState) -> List[Tuple[str, str, Any]]:
        histograms: List[Tuple[str, str, Any]] = [
            ("hist", "in", (state.input_title, state.input_report, state.marks, state.band))
        ]
        if state.output_report is not None:
            histograms.append(("hist", "out", (state.output_title, state.output_report, (), None)))

        extras: List[Tuple[str, str, Any]] = []
        for extra in state.extras:
            if isinstance(extra, ImageExtra):
                extras.append(("image", extra.title, extra))
            elif isinstance(extra, CurveExtra):
                extras.append(("curve", extra.title, extra))
            elif isinstance(extra, KernelExtra):
                extras.append(("kernel", f"{extra.title}:{extra.kernel.shape[0]}", extra))

        plan = extras + histograms if state.extras_first else histograms + extras
        if state.rows:
            plan.append(("rows", "rows", (state.rows_title, state.rows)))
        return plan

    def _clear(self) -> None:
        while self._row.count():
            item = self._row.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()
        self._cards = []

    # ------------------------------------------------------------- construção
    def _build(self, kind: str) -> Card:
        if kind == "hist":
            card = Card("", HistogramChart(), " ")
            card.setMinimumWidth(255)
            card.setMaximumWidth(440)
        elif kind == "curve":
            card = Card("", CurveChart())
            card.setFixedWidth(212)
        elif kind == "kernel":
            view = KernelView()
            card = Card("", view)
            view.hoverText.connect(card.show_temporary_note)
        elif kind == "image":
            thumbnail = Thumbnail()
            card = Card("", thumbnail)
            thumbnail.clicked.connect(lambda c=card: self._request_image(c))
        else:
            card = Card("", TableLabel())
            card.setFixedWidth(282)
        card.setSizePolicy(card.sizePolicy().horizontalPolicy(), QSizePolicy.Policy.Expanding)
        return card

    def _request_image(self, card: Card) -> None:
        extra = getattr(card, "extra", None)
        if extra is not None:
            self.imageRequested.emit(extra.title, extra.image)

    def _fill(self, card: Card, kind: str, payload: Any) -> None:
        points = self.font().pointSizeF()
        if kind == "hist":
            title, report, marks, band = payload
            card.set_title(title)
            card.set_note(stats_note(report))
            card.content.set_data(report.hist, marks, band)
        elif kind == "curve":
            extra: CurveExtra = payload
            card.set_title(extra.title)
            card.content.set_data(
                extra.x, extra.y, extra.x_range, extra.y_range,
                extra.x_label, extra.y_label, extra.identity, extra.markers,
            )
        elif kind == "kernel":
            extra = payload
            card.set_title(extra.title)
            card.set_note(extra.note)
            card.content.set_kernel(extra.kernel)
            card.setFixedWidth(card.content.sizeHint().width() + 20)
        elif kind == "image":
            extra = payload
            card.extra = extra
            card.set_title(extra.title)
            card.set_note(extra.note)
            card.content.set_array(extra.image)
            card.setFixedWidth(int(min(250, max(150, 132 * card.content.aspect() + 20))))
        elif kind == "rows":
            title, rows = payload
            card.set_title(title)
            card.content.set_html(rows_html(rows, points))
