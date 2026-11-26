"""Gráficos desenhados com QPainter: histograma, curva e máscara (kernel).

Regras visuais adotadas: marcas finas, grade e eixos discretos em linha
contínua, texto sempre em cor de texto (nunca na cor da série), legenda quando
há mais de uma série e leitura do valor exato ao passar o mouse.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QApplication, QMenu, QSizePolicy, QWidget

from ..processes import fmt, fmt_compact, fmt_int
from . import theme


# --------------------------------------------------------------------------- #
# Auxiliares
# --------------------------------------------------------------------------- #

def nice_ceiling(value: float) -> float:
    """Menor valor "redondo" maior ou igual a ``value``, com metade inteira."""
    if value <= 10:
        return float(max(2, 2 * math.ceil(value / 2.0)))
    magnitude = 10.0 ** math.floor(math.log10(value))
    for multiple in (1, 1.2, 1.6, 2, 3, 4, 5, 6, 8, 10):
        if multiple * magnitude >= value:
            return multiple * magnitude
    return 10 * magnitude


def compact_count(value: float, compact: bool) -> str:
    """Contagem para rótulo de eixo: por extenso até 10 mil, abreviada acima disso."""
    if value == 0:
        return "0"
    if not compact:
        return fmt_int(round(value))
    if value >= 1_000_000:
        return fmt_compact(value / 1_000_000, 1) + " mi"
    return fmt_compact(value / 1_000, 1) + " mil"


def mix(first: str, second: str, amount: float) -> QColor:
    """Interpola linearmente entre duas cores (``amount`` de 0 a 1)."""
    a, b = QColor(first), QColor(second)
    amount = min(1.0, max(0.0, amount))
    return QColor(
        round(a.red() + (b.red() - a.red()) * amount),
        round(a.green() + (b.green() - a.green()) * amount),
        round(a.blue() + (b.blue() - a.blue()) * amount),
    )


def readable_on(background: QColor) -> QColor:
    """Preto ou branco, o que tiver mais contraste sobre ``background``."""
    def channel(value: int) -> float:
        value = value / 255.0
        return value / 12.92 if value <= 0.03928 else ((value + 0.055) / 1.055) ** 2.4

    red, green, blue = channel(background.red()), channel(background.green()), channel(background.blue())
    luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
    return QColor("#0b0b0b") if luminance > 0.36 else QColor("#ffffff")


class Chart(QWidget):
    """Base dos gráficos: fontes, cores do tema e área de plotagem."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        theme.notifier().changed.connect(self.update)

    def small_font(self) -> QFont:
        font = QFont(self.font())
        size = font.pointSizeF()
        if size > 0:
            font.setPointSizeF(max(6.5, size - 1.0))
        return font

    @staticmethod
    def hairline(color: str) -> QPen:
        pen = QPen(QColor(color))
        pen.setWidthF(1.0)
        pen.setCosmetic(True)
        return pen

    def draw_empty(self, painter: QPainter, message: str) -> None:
        painter.setPen(QColor(theme.current().text_muted))
        painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, message)


# --------------------------------------------------------------------------- #
# Histograma
# --------------------------------------------------------------------------- #

class HistogramChart(Chart):
    """Histograma de intensidades (256 níveis) de uma imagem cinza ou RGB."""

    CHANNEL_NAMES = ("R", "G", "B")

    def __init__(self, parent=None):
        super().__init__(parent)
        self._hist: Optional[np.ndarray] = None
        self._marks: List[Tuple[float, str]] = []
        self._band: Optional[Tuple[int, int]] = None
        self._hover = -1
        self._plot = QRectF()
        self._origin = 0.0
        self._bin_width = 0.0
        self.setMinimumSize(190, 90)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._open_menu)

    def set_data(self, hist: Optional[np.ndarray], marks: Sequence[Tuple[float, str]] = (), band=None) -> None:
        self._hist = None if hist is None else np.asarray(hist)
        self._marks = list(marks)
        self._band = band
        self.update()

    def sizeHint(self) -> QSize:       # noqa: N802
        return QSize(260, 140)

    # ----------------------------------------------------------------- dados
    def _series(self) -> List[np.ndarray]:
        if self._hist is None:
            return []
        return [self._hist] if self._hist.ndim == 1 else [self._hist[c] for c in range(self._hist.shape[0])]

    def as_text(self) -> str:
        """Tabela do histograma separada por tabulações (para colar em uma planilha)."""
        series = self._series()
        if not series:
            return ""
        header = ["nivel", "contagem"] if len(series) == 1 else ["nivel", "R", "G", "B"]
        lines = ["\t".join(header)]
        for level in range(256):
            lines.append("\t".join([str(level)] + [str(int(values[level])) for values in series]))
        return "\n".join(lines)

    def _open_menu(self, position) -> None:
        if self._hist is None:
            return
        menu = QMenu(self)
        action = menu.addAction("Copiar dados do histograma")
        if menu.exec(self.mapToGlobal(position)) is action:
            QApplication.clipboard().setText(self.as_text())

    # --------------------------------------------------------------- eventos
    def mouseMoveEvent(self, event) -> None:       # noqa: N802
        hover = -1
        if self._hist is not None and self._bin_width > 0:
            x = event.position().x()
            if self._plot.left() <= x <= self._plot.right():
                hover = min(255, max(0, int((x - self._origin) / self._bin_width)))
        if hover != self._hover:
            self._hover = hover
            self.update()

    def leaveEvent(self, event) -> None:           # noqa: N802
        if self._hover != -1:
            self._hover = -1
            self.update()

    # --------------------------------------------------------------- desenho
    @staticmethod
    def _widened(values: np.ndarray, bin_width: float) -> np.ndarray:
        """Alarga as barras para no mínimo ~2 pixels, para que picos isolados fiquem visíveis.

        Quando cada nível ocupa menos de 2 pixels, a altura de cada barra é
        propagada aos níveis vizinhos (máximo local). Isso só afeta o desenho;
        a leitura sob o cursor usa sempre as contagens reais.
        """
        reach = max(0, int(math.ceil((2.0 / bin_width - 1.0) / 2.0))) if bin_width < 2.0 else 0
        display = values.astype(np.float64).copy()
        for shift in range(1, reach + 1):
            display[shift:] = np.maximum(display[shift:], values[:-shift])
            display[:-shift] = np.maximum(display[:-shift], values[shift:])
        return display

    def paintEvent(self, event) -> None:           # noqa: N802
        painter = QPainter(self)
        current = theme.current()
        series = self._series()
        if not series:
            self.draw_empty(painter, "Sem dados")
            return

        font = self.small_font()
        painter.setFont(font)
        metrics = QFontMetricsF(font)
        line_height = metrics.height()

        peak = float(max(int(values.max()) for values in series))
        top_value = nice_ceiling(max(peak, 1.0))
        compact = top_value >= 10_000
        y_labels = [(fraction, compact_count(top_value * fraction, compact)) for fraction in (0.0, 0.5, 1.0)]
        left = max(metrics.horizontalAdvance(text) for _, text in y_labels) + 8.0
        plot = QRectF(left, line_height + 5.0, self.width() - left - 9.0, self.height() - 2.0 * line_height - 11.0)
        self._plot = plot
        if plot.width() < 20 or plot.height() < 20:
            self._bin_width = 0.0
            return
        # Pequena folga lateral para que as barras dos níveis 0 e 255 não
        # fiquem coladas (e escondidas) nas bordas do gráfico.
        inset = 3.0
        origin = plot.left() + inset
        bin_width = (plot.width() - 2.0 * inset) / 256.0
        self._origin, self._bin_width = origin, bin_width

        # Faixa de interesse (fatiamento).
        if self._band is not None:
            low, high = self._band
            wash = QColor(current.accent)
            wash.setAlpha(46)
            painter.fillRect(
                QRectF(origin + low * bin_width, plot.top(), (high - low + 1) * bin_width, plot.height()), wash
            )

        # Grade horizontal e rótulos do eixo y.
        for fraction, text in y_labels:
            y = plot.bottom() - fraction * plot.height()
            painter.setPen(self.hairline(current.axis if fraction == 0 else current.grid))
            painter.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            painter.setPen(QColor(current.text_muted))
            painter.drawText(
                QRectF(0, y - line_height / 2, left - 5, line_height),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, text,
            )

        # Rótulos do eixo x.
        for level in (0, 64, 128, 192, 255):
            x = origin + (level + 0.5) * bin_width
            text = str(level)
            width = metrics.horizontalAdvance(text)
            x_text = min(max(x - width / 2, 0), self.width() - width - 1)
            painter.drawText(QPointF(x_text, plot.bottom() + line_height), text)

        # Barras.
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        colors = (
            [QColor(current.series_neutral)]
            if len(series) == 1
            else [QColor(current.channel_r), QColor(current.channel_g), QColor(current.channel_b)]
        )
        paths = []
        for values in series:
            display = self._widened(values, bin_width)
            path = QPainterPath()
            path.moveTo(origin, plot.bottom())
            for level in range(256):
                count = float(display[level])
                height = 0.0 if count <= 0 else max(1.5, count / top_value * plot.height())
                x0 = origin + level * bin_width
                y = plot.bottom() - height
                path.lineTo(x0, y)
                path.lineTo(x0 + bin_width, y)
            path.lineTo(origin + 256 * bin_width, plot.bottom())
            path.closeSubpath()
            paths.append(path)

        painter.setPen(Qt.PenStyle.NoPen)
        if len(series) == 1:
            painter.fillPath(paths[0], colors[0])
        else:
            for path, color in zip(paths, colors):
                wash = QColor(color)
                wash.setAlpha(58)
                painter.fillPath(path, wash)
            for path, color in zip(paths, colors):
                pen = QPen(color)
                pen.setWidthF(1.2)
                pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
                painter.strokePath(path, pen)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)

        # Marcadores verticais (limiar, limites da faixa).
        for position, (level, label) in enumerate(self._marks):
            x = origin + (level + 0.5) * bin_width
            painter.setPen(self.hairline(current.text))
            painter.drawLine(QPointF(x, plot.top()), QPointF(x, plot.bottom()))
            width = metrics.horizontalAdvance(label) + 6.0
            to_left = (len(self._marks) == 2 and position == 0) or x + width + 2 > plot.right()
            if to_left and x - width - 2 < plot.left():
                to_left = False
            box = QRectF(x - width - 2 if to_left else x + 2, plot.top() + 1, width, line_height)
            background = QColor(current.surface)
            background.setAlpha(225)
            painter.fillRect(box, background)
            painter.setPen(QColor(current.text))
            painter.drawText(box, Qt.AlignmentFlag.AlignCenter, label)

        # Legenda (apenas quando há mais de uma série).
        header = QRectF(plot.left(), 0, plot.width(), line_height + 3)
        if len(series) > 1 and self._hover < 0:
            x = header.right()
            for name, color in reversed(list(zip(self.CHANNEL_NAMES, colors))):
                width = metrics.horizontalAdvance(name)
                x -= width
                painter.setPen(QColor(current.text_secondary))
                painter.drawText(QPointF(x, header.bottom() - metrics.descent() - 1), name)
                x -= 15
                swatch = QPen(color)
                swatch.setWidthF(3.0)
                swatch.setCapStyle(Qt.PenCapStyle.RoundCap)
                painter.setPen(swatch)
                middle = header.center().y()
                painter.drawLine(QPointF(x + 2, middle), QPointF(x + 10, middle))
                x -= 9

        # Leitura do nível sob o cursor.
        if self._hover >= 0:
            level = self._hover
            x = origin + (level + 0.5) * bin_width
            painter.setPen(self.hairline(current.text_muted))
            painter.drawLine(QPointF(x, plot.top()), QPointF(x, plot.bottom()))
            total = float(series[0].sum()) or 1.0
            if len(series) == 1:
                count = int(series[0][level])
                text = f"Nível {level}: {fmt_int(count)} px ({fmt(100.0 * count / total, 2)} %)"
            else:
                parts = [f"{name} {fmt_int(int(values[level]))}" for name, values in zip(self.CHANNEL_NAMES, series)]
                text = f"Nível {level}: " + " · ".join(parts)
            painter.setPen(QColor(current.text))
            painter.drawText(
                header, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                metrics.elidedText(text, Qt.TextElideMode.ElideRight, header.width()),
            )


# --------------------------------------------------------------------------- #
# Curva (função de transformação, perfil do filtro)
# --------------------------------------------------------------------------- #

def _axis_ticks(low: float, high: float) -> List[float]:
    if (low, high) == (0.0, 255.0):
        return [0.0, 64.0, 128.0, 192.0, 255.0]
    span = high - low
    if span <= 0:
        return [low]
    return [low + span * fraction for fraction in (0.0, 0.25, 0.5, 0.75, 1.0)]


def _tick_text(value: float, span: float) -> str:
    if span <= 2.0:
        return fmt_compact(value, 2)
    if span < 20.0:
        return fmt_compact(value, 1)
    return fmt_int(round(value))


class CurveChart(Chart):
    """Gráfico de uma curva ``y = f(x)`` com reta de identidade e marcadores opcionais."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._x: Optional[np.ndarray] = None
        self._y: Optional[np.ndarray] = None
        self._x_range = (0.0, 255.0)
        self._y_range = (0.0, 255.0)
        self._x_label = ""
        self._y_label = ""
        self._identity = False
        self._markers: Tuple[Tuple[float, str], ...] = ()
        self._hover = -1
        self._plot = QRectF()
        self.setMinimumSize(170, 100)

    def set_data(self, x, y, x_range, y_range, x_label="", y_label="", identity=False, markers=()) -> None:
        self._x = np.asarray(x, dtype=np.float64)
        self._y = np.asarray(y, dtype=np.float64)
        self._x_range = (float(x_range[0]), float(x_range[1]))
        self._y_range = (float(y_range[0]), float(y_range[1]))
        self._x_label, self._y_label = x_label, y_label
        self._identity = identity
        self._markers = tuple(markers)
        self._hover = -1
        self.update()

    def sizeHint(self) -> QSize:       # noqa: N802
        return QSize(210, 140)

    def _to_point(self, x: float, y: float) -> QPointF:
        x0, x1 = self._x_range
        y0, y1 = self._y_range
        px = self._plot.left() + (x - x0) / ((x1 - x0) or 1.0) * self._plot.width()
        py = self._plot.bottom() - (y - y0) / ((y1 - y0) or 1.0) * self._plot.height()
        return QPointF(px, py)

    def mouseMoveEvent(self, event) -> None:       # noqa: N802
        hover = -1
        if self._x is not None and self._plot.width() > 0:
            x = event.position().x()
            if self._plot.left() - 2 <= x <= self._plot.right() + 2:
                x0, x1 = self._x_range
                value = x0 + (x - self._plot.left()) / self._plot.width() * (x1 - x0)
                hover = int(np.argmin(np.abs(self._x - value)))
        if hover != self._hover:
            self._hover = hover
            self.update()

    def leaveEvent(self, event) -> None:           # noqa: N802
        if self._hover != -1:
            self._hover = -1
            self.update()

    def paintEvent(self, event) -> None:           # noqa: N802
        painter = QPainter(self)
        current = theme.current()
        if self._x is None or len(self._x) < 2:
            self.draw_empty(painter, "Sem dados")
            return

        font = self.small_font()
        painter.setFont(font)
        metrics = QFontMetricsF(font)
        line_height = metrics.height()

        x_span = self._x_range[1] - self._x_range[0]
        y_span = self._y_range[1] - self._y_range[0]
        x_ticks = _axis_ticks(*self._x_range)
        y_ticks = _axis_ticks(*self._y_range)
        y_texts = [_tick_text(value, y_span) for value in y_ticks]
        left = max(metrics.horizontalAdvance(text) for text in y_texts) + 8.0
        bottom_band = line_height * (2.0 if self._x_label else 1.0) + 6.0
        plot = QRectF(left, line_height + 5.0, self.width() - left - 10.0, self.height() - line_height - 5.0 - bottom_band)
        self._plot = plot
        if plot.width() < 20 or plot.height() < 20:
            return

        # Grade e rótulos.
        for value, text in zip(y_ticks, y_texts):
            y = self._to_point(self._x_range[0], value).y()
            painter.setPen(self.hairline(current.axis if value == self._y_range[0] else current.grid))
            painter.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            painter.setPen(QColor(current.text_muted))
            painter.drawText(
                QRectF(0, y - line_height / 2, left - 5, line_height),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, text,
            )
        for value in x_ticks:
            x = self._to_point(value, self._y_range[0]).x()
            painter.setPen(self.hairline(current.axis if value == self._x_range[0] else current.grid))
            painter.drawLine(QPointF(x, plot.top()), QPointF(x, plot.bottom()))
            text = _tick_text(value, x_span)
            width = metrics.horizontalAdvance(text)
            x_text = min(max(x - width / 2, 0), self.width() - width - 1)
            painter.setPen(QColor(current.text_muted))
            painter.drawText(QPointF(x_text, plot.bottom() + line_height), text)
        if self._x_label:
            painter.setPen(QColor(current.text_muted))
            painter.drawText(
                QRectF(plot.left(), plot.bottom() + line_height + 3, plot.width(), line_height),
                Qt.AlignmentFlag.AlignCenter, self._x_label,
            )

        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setClipRect(plot.adjusted(-1, -2, 1, 2))

        # Reta de identidade (s = r), como referência.
        if self._identity:
            painter.setPen(self.hairline(current.border_strong))
            painter.drawLine(
                self._to_point(self._x_range[0], self._y_range[0]),
                self._to_point(self._x_range[1], self._y_range[1]),
            )

        # Marcadores verticais.
        for value, _ in self._markers:
            if self._x_range[0] <= value <= self._x_range[1]:
                x = self._to_point(value, 0).x()
                painter.setPen(self.hairline(current.text_muted))
                painter.drawLine(QPointF(x, plot.top()), QPointF(x, plot.bottom()))

        # Curva.
        polygon = QPolygonF([self._to_point(float(x), float(y)) for x, y in zip(self._x, self._y)])
        pen = QPen(QColor(current.series))
        pen.setWidthF(2.0)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.drawPolyline(polygon)
        painter.setClipping(False)

        # Rótulos dos marcadores.
        for value, label in self._markers:
            if not (self._x_range[0] <= value <= self._x_range[1]):
                continue
            x = self._to_point(value, 0).x()
            width = metrics.horizontalAdvance(label) + 6.0
            box_x = x + 3 if x + width + 3 <= plot.right() else x - width - 3
            box = QRectF(box_x, plot.bottom() - line_height - 3, width, line_height)
            background = QColor(current.surface)
            background.setAlpha(225)
            painter.fillRect(box, background)
            painter.setPen(QColor(current.text))
            painter.drawText(box, Qt.AlignmentFlag.AlignCenter, label)

        # Cabeçalho: nome do eixo y ou leitura do ponto sob o cursor.
        header = QRectF(plot.left(), 0, plot.width(), line_height + 3)
        if self._hover >= 0:
            x_value, y_value = float(self._x[self._hover]), float(self._y[self._hover])
            point = self._to_point(x_value, min(max(y_value, self._y_range[0]), self._y_range[1]))
            painter.setPen(QPen(QColor(current.surface), 2.0))
            painter.setBrush(QColor(current.series))
            painter.drawEllipse(point, 4.5, 4.5)
            x_name = self._x_label.split(" ")[0] if self._x_label else "x"
            y_name = self._y_label.split(" ")[0] if self._y_label else "y"
            y_text = _tick_text(y_value, y_span) if y_span > 2 else fmt(y_value, 3)
            text = f"{x_name} = {_tick_text(x_value, x_span)}  →  {y_name} = {y_text}"
            painter.setPen(QColor(current.text))
        else:
            text = self._y_label
            painter.setPen(QColor(current.text_muted))
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        painter.drawText(
            header, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            metrics.elidedText(text, Qt.TextElideMode.ElideRight, header.width()),
        )


# --------------------------------------------------------------------------- #
# Máscara (kernel)
# --------------------------------------------------------------------------- #

def format_weight(value: float, decimals: int) -> str:
    if abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    return fmt(value, decimals)


class KernelView(Chart):
    """Mostra os coeficientes de uma máscara como uma grade colorida.

    Máscaras com coeficientes negativos usam uma escala divergente (uma cor
    para valores positivos, outra para negativos e cinza neutro no zero); as
    demais usam uma escala sequencial de um único matiz.
    """

    hoverText = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._kernel: Optional[np.ndarray] = None
        self._grid = QRectF()
        self._cell = (0.0, 0.0)
        self._hover = (-1, -1)
        self.setMinimumSize(110, 90)

    def set_kernel(self, kernel: Optional[np.ndarray]) -> None:
        self._kernel = None if kernel is None else np.asarray(kernel, dtype=np.float64)
        self._hover = (-1, -1)
        self.updateGeometry()
        self.update()

    def sizeHint(self) -> QSize:       # noqa: N802
        size = 3 if self._kernel is None else self._kernel.shape[1]
        if size <= 3:
            width = 156
        elif size <= 5:
            width = 214
        elif size <= 7:
            width = 286
        else:
            width = 156
        return QSize(width, 140)

    def _cell_color(self, value: float, low: float, high: float) -> QColor:
        current = theme.current()
        if low < 0:
            limit = max(abs(low), abs(high)) or 1.0
            if value >= 0:
                return mix(current.diverging_neutral, current.diverging_positive, value / limit)
            return mix(current.diverging_neutral, current.diverging_negative, -value / limit)
        span = high - low
        return mix(current.ramp_low, current.ramp_high, 1.0 if span <= 0 else (value - low) / span)

    def _layout(self) -> bool:
        """Calcula a posição da grade; as células podem ser mais largas que altas."""
        rows, cols = self._kernel.shape
        cell_h = self.height() / rows
        cell_w = min(self.width() / cols, 2.4 * cell_h)
        cell_h = min(cell_h, 1.25 * cell_w)
        if cell_w < 1.0 or cell_h < 1.0:
            return False
        self._cell = (cell_w, cell_h)
        self._grid = QRectF(
            (self.width() - cell_w * cols) / 2.0, (self.height() - cell_h * rows) / 2.0,
            cell_w * cols, cell_h * rows,
        )
        return True

    def paintEvent(self, event) -> None:           # noqa: N802
        painter = QPainter(self)
        if self._kernel is None:
            self.draw_empty(painter, "Sem dados")
            return
        if not self._layout():
            return
        kernel = self._kernel
        rows, cols = kernel.shape
        cell_w, cell_h = self._cell
        grid = self._grid
        low, high = float(kernel.min()), float(kernel.max())
        gap = 1.0 if min(cell_w, cell_h) >= 6 else 0.0

        # Usa o maior número de casas decimais que couber nas células.
        font = self.small_font()
        metrics = QFontMetricsF(font)
        decimals = None
        if metrics.height() + 1 <= cell_h:
            for candidate in (4, 3, 2):
                widest = max(metrics.horizontalAdvance(format_weight(float(v), candidate)) for v in kernel.ravel())
                if widest + 6 <= cell_w:
                    decimals = candidate
                    break
        painter.setFont(font)

        for row in range(rows):
            for col in range(cols):
                value = float(kernel[row, col])
                color = self._cell_color(value, low, high)
                box = QRectF(grid.left() + col * cell_w, grid.top() + row * cell_h, cell_w - gap, cell_h - gap)
                painter.fillRect(box, color)
                if decimals is not None:
                    painter.setPen(readable_on(color))
                    painter.drawText(box, Qt.AlignmentFlag.AlignCenter, format_weight(value, decimals))

        row, col = self._hover
        if 0 <= row < rows and 0 <= col < cols:
            painter.setPen(QPen(QColor(theme.current().text), 1.5))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(
                QRectF(grid.left() + col * cell_w, grid.top() + row * cell_h, cell_w - gap, cell_h - gap)
            )

    def mouseMoveEvent(self, event) -> None:       # noqa: N802
        hover = (-1, -1)
        text = ""
        cell_w, cell_h = self._cell
        if self._kernel is not None and cell_w > 0 and self._grid.contains(event.position()):
            rows, cols = self._kernel.shape
            col = min(cols - 1, int((event.position().x() - self._grid.left()) / cell_w))
            row = min(rows - 1, int((event.position().y() - self._grid.top()) / cell_h))
            hover = (row, col)
            value = float(self._kernel[row, col])
            text = f"w({row - rows // 2}, {col - cols // 2}) = {format_weight(value, 5)}"
        if hover != self._hover:
            self._hover = hover
            self.hoverText.emit(text)
            self.update()

    def leaveEvent(self, event) -> None:           # noqa: N802
        if self._hover != (-1, -1):
            self._hover = (-1, -1)
            self.hoverText.emit("")
            self.update()
