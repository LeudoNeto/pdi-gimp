"""Temas claro e escuro da interface.

As cores ficam concentradas aqui: os componentes desenhados à mão (gráficos,
visualizador de imagens) consultam ``current()`` e os componentes padrão do Qt
recebem a paleta e a folha de estilos geradas a partir do mesmo tema.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QColor, QGuiApplication, QPalette
from PySide6.QtWidgets import QApplication


@dataclass(frozen=True)
class Theme:
    name: str
    # Superfícies
    window: str          # fundo geral da janela e das barras
    surface: str         # painéis, listas, cartões e fundo dos gráficos
    canvas: str          # fundo neutro atrás das imagens
    field: str           # campos de entrada
    border: str
    border_strong: str
    hover: str
    # Texto
    text: str
    text_secondary: str
    text_muted: str
    # Destaque
    accent: str
    accent_text: str
    accent_soft: str     # fundo suave de itens ativos
    danger: str
    # Gráficos
    grid: str
    axis: str
    series: str          # série única (curvas)
    series_neutral: str  # histograma de intensidades (acromático)
    channel_r: str
    channel_g: str
    channel_b: str
    # Rampas para as máscaras (kernels)
    ramp_low: str
    ramp_high: str
    diverging_negative: str
    diverging_neutral: str
    diverging_positive: str


LIGHT = Theme(
    name="light",
    window="#f1f1ee",
    surface="#fcfcfb",
    canvas="#e2e1dc",
    field="#ffffff",
    border="#dddcd5",
    border_strong="#c3c2b7",
    hover="#e9e8e3",
    text="#0b0b0b",
    text_secondary="#52514e",
    text_muted="#7d7b75",
    accent="#2a78d6",
    accent_text="#ffffff",
    accent_soft="#dcebfb",
    danger="#d03b3b",
    grid="#e1e0d9",
    axis="#c3c2b7",
    series="#2a78d6",
    series_neutral="#52514e",
    channel_r="#e34948",
    channel_g="#008300",
    channel_b="#2a78d6",
    ramp_low="#cde2fb",
    ramp_high="#1c5cab",
    diverging_negative="#e34948",
    diverging_neutral="#f0efec",
    diverging_positive="#2a78d6",
)

DARK = Theme(
    name="dark",
    window="#141413",
    surface="#1a1a19",
    canvas="#0d0d0d",
    field="#232322",
    border="#2e2e2c",
    border_strong="#45453f",
    hover="#2a2a28",
    text="#f0efec",
    text_secondary="#c3c2b7",
    text_muted="#8f8d86",
    accent="#3987e5",
    accent_text="#ffffff",
    accent_soft="#17324f",
    danger="#e66767",
    grid="#2c2c2a",
    axis="#45453f",
    series="#3987e5",
    series_neutral="#c3c2b7",
    channel_r="#e66767",
    channel_g="#0ca30c",
    channel_b="#3987e5",
    ramp_low="#0d366b",
    ramp_high="#86b6ef",
    diverging_negative="#e66767",
    diverging_neutral="#383835",
    diverging_positive="#3987e5",
)

THEMES = {"light": LIGHT, "dark": DARK}


class _Notifier(QObject):
    changed = Signal()


_notifier = None
_current = LIGHT


def notifier() -> _Notifier:
    """Objeto cujo sinal ``changed`` é emitido sempre que o tema muda."""
    global _notifier
    if _notifier is None:
        _notifier = _Notifier()
    return _notifier


def current() -> Theme:
    return _current


def system_theme_name() -> str:
    """``"dark"`` se o sistema operacional estiver no modo escuro; senão ``"light"``."""
    try:
        scheme = QGuiApplication.styleHints().colorScheme()
        if scheme == Qt.ColorScheme.Dark:
            return "dark"
    except AttributeError:      # Qt anterior à versão 6.5
        pass
    return "light"


def _palette(theme: Theme) -> QPalette:
    palette = QPalette()
    roles = {
        QPalette.ColorRole.Window: theme.window,
        QPalette.ColorRole.WindowText: theme.text,
        QPalette.ColorRole.Base: theme.field,
        QPalette.ColorRole.AlternateBase: theme.surface,
        QPalette.ColorRole.Text: theme.text,
        QPalette.ColorRole.Button: theme.surface,
        QPalette.ColorRole.ButtonText: theme.text,
        QPalette.ColorRole.BrightText: theme.accent_text,
        QPalette.ColorRole.Highlight: theme.accent,
        QPalette.ColorRole.HighlightedText: theme.accent_text,
        QPalette.ColorRole.ToolTipBase: theme.surface,
        QPalette.ColorRole.ToolTipText: theme.text,
        QPalette.ColorRole.PlaceholderText: theme.text_muted,
        QPalette.ColorRole.Link: theme.accent,
        QPalette.ColorRole.Light: theme.surface,
        QPalette.ColorRole.Midlight: theme.border,
        QPalette.ColorRole.Mid: theme.border_strong,
        QPalette.ColorRole.Dark: theme.border_strong,
        QPalette.ColorRole.Shadow: theme.border_strong,
    }
    for role, value in roles.items():
        palette.setColor(role, QColor(value))
    disabled = QColor(theme.text_muted)
    for role in (QPalette.ColorRole.WindowText, QPalette.ColorRole.Text, QPalette.ColorRole.ButtonText):
        palette.setColor(QPalette.ColorGroup.Disabled, role, disabled)
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Highlight, QColor(theme.border_strong))
    return palette


def _stylesheet(t: Theme) -> str:
    assets = Path(__file__).resolve().parent / "assets"
    check_on_accent = (assets / "check_light.svg").as_posix()
    check_on_surface = (assets / ("check_light.svg" if t.name == "dark" else "check_dark.svg")).as_posix()
    return f"""
    QCheckBox {{ spacing: 7px; }}
    QCheckBox::indicator {{
        width: 14px; height: 14px; border: 1px solid {t.border_strong};
        border-radius: 3px; background: {t.field};
    }}
    QCheckBox::indicator:hover {{ border-color: {t.accent}; }}
    QCheckBox::indicator:checked {{
        background: {t.accent}; border-color: {t.accent}; image: url("{check_on_accent}");
    }}
    QCheckBox::indicator:disabled {{ background: {t.window}; border-color: {t.border}; }}
    QCheckBox::indicator:checked:disabled {{ background: {t.border_strong}; border-color: {t.border_strong}; }}
    QMenu::indicator {{ width: 14px; height: 14px; margin-left: 6px; }}

    QSlider::groove:horizontal {{ height: 4px; background: {t.border_strong}; border-radius: 2px; }}
    QSlider::sub-page:horizontal {{ background: {t.accent}; border-radius: 2px; }}
    QSlider::handle:horizontal {{
        width: 12px; height: 12px; margin: -6px 0; border-radius: 8px;
        background: {t.field}; border: 2px solid {t.accent};
    }}
    QSlider::handle:horizontal:hover {{ background: {t.accent_soft}; }}
    QSlider::handle:horizontal:pressed {{ background: {t.accent}; }}
    QSlider::sub-page:horizontal:disabled {{ background: {t.border_strong}; }}
    QSlider::handle:horizontal:disabled {{ border-color: {t.border_strong}; background: {t.window}; }}
    QMenu::indicator:checked {{ image: url("{check_on_surface}"); }}
    QMenu::indicator:checked:selected {{ image: url("{check_on_accent}"); }}

    QMainWindow, QDialog {{ background: {t.window}; }}
    QToolTip {{
        background: {t.surface}; color: {t.text};
        border: 1px solid {t.border_strong}; padding: 4px 6px;
    }}
    QMenuBar {{ background: {t.window}; border-bottom: 1px solid {t.border}; }}
    QMenuBar::item {{ padding: 4px 9px; background: transparent; border-radius: 4px; }}
    QMenuBar::item:selected {{ background: {t.hover}; }}
    QMenu {{ background: {t.surface}; border: 1px solid {t.border_strong}; padding: 4px; }}
    QMenu::item {{ padding: 5px 22px 5px 10px; border-radius: 4px; }}
    QMenu::item:selected {{ background: {t.accent}; color: {t.accent_text}; }}
    QMenu::item:disabled {{ color: {t.text_muted}; }}
    QMenu::separator {{ height: 1px; background: {t.border}; margin: 4px 6px; }}
    QMenu::icon {{ padding-left: 6px; }}

    QToolBar {{
        background: {t.window}; border: none; border-bottom: 1px solid {t.border};
        padding: 3px 6px; spacing: 2px;
    }}
    QToolBar::separator {{ width: 1px; background: {t.border}; margin: 4px 6px; }}
    QToolButton {{
        color: {t.text}; background: transparent; border: 1px solid transparent;
        border-radius: 5px; padding: 4px 7px;
    }}
    QToolButton:hover {{ background: {t.hover}; }}
    QToolButton:pressed {{ background: {t.border}; }}
    QToolButton:checked {{ background: {t.accent_soft}; }}
    QToolButton:checked:hover {{ border-color: {t.accent}; }}
    QToolButton:disabled {{ color: {t.text_muted}; }}

    QStatusBar {{ background: {t.window}; border-top: 1px solid {t.border}; }}
    QStatusBar::item {{ border: none; }}
    QStatusBar QLabel {{ color: {t.text_secondary}; padding: 0 6px; }}

    QSplitter::handle {{ background: {t.window}; }}
    QSplitter::handle:horizontal {{ width: 6px; }}
    QSplitter::handle:vertical {{ height: 6px; }}
    QSplitter::handle:hover {{ background: {t.border}; }}

    QFrame#Panel {{ background: {t.surface}; border: 1px solid {t.border}; border-radius: 6px; }}
    QFrame#ViewPanel {{ background: {t.surface}; border: 1px solid {t.border}; border-radius: 6px; }}
    QFrame#ViewPanel[active="true"] {{ border: 1px solid {t.accent}; }}
    QFrame#Card {{ background: {t.surface}; border: 1px solid {t.border}; border-radius: 6px; }}
    QWidget#CardStrip, QWidget#Transparent {{ background: transparent; }}

    QLabel#PanelTitle {{ color: {t.text}; font-weight: 600; }}
    QLabel#SectionCaption {{ color: {t.text_muted}; font-weight: 600; }}
    QLabel#ViewTitle {{ color: {t.text}; font-weight: 600; }}
    QLabel#ViewSubtitle {{ color: {t.text_muted}; }}
    QLabel#CardTitle {{ color: {t.text_secondary}; font-weight: 600; }}
    QLabel#CardNote {{ color: {t.text_muted}; }}
    QLabel#Formula {{ color: {t.text}; }}
    QLabel#Effect {{ color: {t.text_secondary}; }}
    QLabel#Hint {{ color: {t.text_muted}; }}
    QLabel#Error {{ color: {t.danger}; }}
    QLabel#ParamLabel {{ color: {t.text_secondary}; }}
    QLabel#ParamLabel:disabled {{ color: {t.text_muted}; }}
    QLabel#WelcomeTitle {{ color: {t.text}; font-weight: 600; }}
    QLabel#WelcomeText {{ color: {t.text_secondary}; }}

    QTreeWidget#ProcessList {{
        background: {t.surface}; border: none; outline: none; padding: 2px;
    }}
    QTreeWidget#ProcessList::item {{ padding: 3px 4px; border-radius: 4px; }}
    QTreeWidget#ProcessList::item:hover {{ background: {t.hover}; }}
    QTreeWidget#ProcessList::item:selected {{ background: {t.accent}; color: {t.accent_text}; }}
    QTreeWidget#ProcessList::item:disabled {{ color: {t.text_muted}; background: transparent; }}
    QTreeWidget#ProcessList::branch {{ background: transparent; border: none; image: none; }}

    QScrollArea {{ background: transparent; border: none; }}
    QGraphicsView {{ border: none; }}

    QPushButton {{
        background: {t.surface}; color: {t.text}; border: 1px solid {t.border_strong};
        border-radius: 5px; padding: 4px 12px;
    }}
    QPushButton:hover {{ background: {t.hover}; }}
    QPushButton:pressed {{ background: {t.border}; }}
    QPushButton:disabled {{ color: {t.text_muted}; border-color: {t.border}; }}
    QPushButton#Primary {{ background: {t.accent}; color: {t.accent_text}; border-color: {t.accent}; font-weight: 600; }}
    QPushButton#Primary:hover {{ background: {t.accent}; border-color: {t.text}; }}
    QPushButton#Primary:disabled {{ background: {t.border}; color: {t.text_muted}; border-color: {t.border}; }}

    QTextBrowser {{ background: {t.surface}; border: 1px solid {t.border}; border-radius: 6px; padding: 6px; }}
    """


def apply(name: str) -> Theme:
    """Aplica o tema ``"light"`` ou ``"dark"`` à aplicação inteira."""
    global _current
    _current = THEMES.get(name, LIGHT)
    app = QApplication.instance()
    if app is not None:
        app.setStyle("Fusion")
        app.setPalette(_palette(_current))
        app.setStyleSheet(_stylesheet(_current))
    notifier().changed.emit()
    return _current
