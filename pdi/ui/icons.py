"""Ícones vetoriais da interface.

Os ícones são desenhos simples em SVG, definidos aqui e coloridos de acordo
com o tema, o que dispensa arquivos de imagem e mantém a nitidez em telas de
alta densidade.
"""

from __future__ import annotations

from PySide6.QtCore import QByteArray, QRectF, QSize, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

from . import theme

_STROKE = 'fill="none" stroke="{color}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"'

_SHAPES = {
    "open": (
        '<path {s} d="M3 7a1.5 1.5 0 0 1 1.5-1.5H9.4l2.1 2.4h8A1.5 1.5 0 0 1 21 9.4v8.1'
        'a1.5 1.5 0 0 1-1.5 1.5h-15A1.5 1.5 0 0 1 3 17.5z"/>'
    ),
    "save": (
        '<path {s} d="M5 4h10.5L20 8.5V19a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V5a1 1 0 0 1 1-1z"/>'
        '<path {s} d="M8 4v4.5h6.5V4"/><path {s} d="M7.5 20v-6h9v6"/>'
    ),
    "save_all": (
        '<path {s} d="M8 7h8.5L20 10.5V19a1 1 0 0 1-1 1H8a1 1 0 0 1-1-1V8a1 1 0 0 1 1-1z"/>'
        '<path {s} d="M10.5 20v-4.5h6V20"/><path {s} d="M4 16V5a1 1 0 0 1 1-1h9"/>'
    ),
    "use": (
        '<path {s} d="M20 12H8.5"/><path {s} d="M12.5 7.5L8 12l4.5 4.5"/><path {s} d="M4 5.5v13"/>'
    ),
    "undo": (
        '<path {s} d="M8.5 5.5L4.5 9.5l4 4"/><path {s} d="M4.5 9.5h9.75a4.75 4.75 0 0 1 0 9.5H10"/>'
    ),
    "original": (
        '<path {s} d="M5 5.5v13"/><path {s} d="M19 6l-9.5 6 9.5 6z"/>'
    ),
    "gray": (
        '<circle {s} cx="12" cy="12" r="8"/><path d="M12 4a8 8 0 0 0 0 16z" fill="{color}"/>'
    ),
    "fit": (
        '<path {s} d="M4 9V4.5h4.5"/><path {s} d="M20 9V4.5h-4.5"/>'
        '<path {s} d="M4 15v4.5h4.5"/><path {s} d="M20 15v4.5h-4.5"/>'
        '<rect {s} x="8.5" y="9" width="7" height="6" rx="1"/>'
    ),
    "actual": (
        '<path {s} d="M5.5 9L8 7v10"/><path {s} d="M15.5 9L18 7v10"/>'
        '<circle cx="12" cy="10" r="1.2" fill="{color}"/><circle cx="12" cy="15" r="1.2" fill="{color}"/>'
    ),
    "zoom_in": (
        '<circle {s} cx="10.5" cy="10.5" r="6"/><path {s} d="M15 15l5 5"/>'
        '<path {s} d="M10.5 8v5"/><path {s} d="M8 10.5h5"/>'
    ),
    "zoom_out": (
        '<circle {s} cx="10.5" cy="10.5" r="6"/><path {s} d="M15 15l5 5"/><path {s} d="M8 10.5h5"/>'
    ),
    "link": (
        '<path {s} d="M4 8.5h14"/><path {s} d="M14.5 5l3.5 3.5-3.5 3.5"/>'
        '<path {s} d="M20 15.5H6"/><path {s} d="M9.5 12L6 15.5 9.5 19"/>'
    ),
    "picture": (
        '<rect {s} x="3.5" y="5" width="17" height="14" rx="2"/>'
        '<path {s} d="M3.5 16l4.5-4.5 4 4 3-3 5.5 5.5"/>'
        '<circle cx="9" cy="9.5" r="1.4" fill="{color}"/>'
    ),
    "theme": (
        '<path {s} d="M19.5 14.2A7.8 7.8 0 1 1 9.8 4.5a6.2 6.2 0 0 0 9.7 9.7z"/>'
    ),
    "apply": (
        '<path {s} d="M8 5.5l10.5 6.5L8 18.5z"/>'
    ),
    "dice": (
        '<rect {s} x="4.5" y="4.5" width="15" height="15" rx="3"/>'
        '<circle cx="9" cy="9" r="1.3" fill="{color}"/><circle cx="12" cy="12" r="1.3" fill="{color}"/>'
        '<circle cx="15" cy="15" r="1.3" fill="{color}"/>'
    ),
    "info": (
        '<circle {s} cx="12" cy="12" r="8.5"/><path {s} d="M12 11v5.5"/>'
        '<circle cx="12" cy="7.8" r="1.1" fill="{color}"/>'
    ),
    "reset": (
        '<path {s} d="M19.5 12a7.5 7.5 0 1 1-2.2-5.3"/><path {s} d="M19.5 4.5v4.5H15"/>'
    ),
    "copy": (
        '<rect {s} x="8.5" y="8.5" width="11" height="11" rx="1.5"/>'
        '<path {s} d="M15.5 8.5V6A1.5 1.5 0 0 0 14 4.5H6A1.5 1.5 0 0 0 4.5 6v8A1.5 1.5 0 0 0 6 15.5h2.5"/>'
    ),
    "panel": (
        '<rect {s} x="3.5" y="4.5" width="17" height="15" rx="2"/><path {s} d="M3.5 14.5h17"/>'
    ),
}


def _svg(name: str, color: str) -> bytes:
    body = _SHAPES[name].format(s=_STROKE.format(color=color), color=color)
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">{body}</svg>'.encode("utf-8")


def _pixmap(name: str, color: str, size: int, ratio: float) -> QPixmap:
    side = max(1, round(size * ratio))
    pixmap = QPixmap(side, side)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    QSvgRenderer(QByteArray(_svg(name, color))).render(painter, QRectF(0, 0, side, side))
    painter.end()
    pixmap.setDevicePixelRatio(ratio)
    return pixmap


def icon(name: str, size: int = 18, color: str = "") -> QIcon:
    """Ícone ``name`` nas cores do tema atual (com variante para o estado desabilitado)."""
    current = theme.current()
    normal = color or current.text_secondary
    result = QIcon()
    for ratio in (1.0, 2.0, 3.0):
        result.addPixmap(_pixmap(name, normal, size, ratio), QIcon.Mode.Normal, QIcon.State.Off)
        result.addPixmap(_pixmap(name, current.border_strong, size, ratio), QIcon.Mode.Disabled, QIcon.State.Off)
        # Botões de alternância ligados mostram o ícone na cor de destaque.
        result.addPixmap(_pixmap(name, color or current.accent, size, ratio), QIcon.Mode.Normal, QIcon.State.On)
        result.addPixmap(_pixmap(name, current.border_strong, size, ratio), QIcon.Mode.Disabled, QIcon.State.On)
    return result


ICON_SIZE = QSize(18, 18)
