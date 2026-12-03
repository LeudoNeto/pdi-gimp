"""Painel de parâmetros do processo selecionado.

Os controles são criados automaticamente a partir da descrição declarativa de
cada parâmetro (``pdi.processes.Param``).
"""

from __future__ import annotations

import math
import random
import re
from typing import Any, Dict, List, Optional, Tuple

from PySide6.QtCore import QSignalBlocker, QSize, Qt, Signal
from PySide6.QtGui import QValidator
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..processes import Param, Process, resolve_limits
from . import icons, theme
from .image_view import ElidedLabel, rich_tip

LOG_SLIDER_STEPS = 1000
CELL_MIN_WIDTH = 184
CELL_MAX_WIDTH = 380


# --------------------------------------------------------------------------- #
# Caixas numéricas
# --------------------------------------------------------------------------- #

class FloatSpinBox(QDoubleSpinBox):
    """Caixa numérica que aceita vírgula ou ponto como separador decimal."""

    def _normalize(self, text: str) -> str:
        point = self.locale().decimalPoint()
        return text.replace(",", point).replace(".", point)

    def validate(self, text: str, position: int):      # noqa: D102
        return super().validate(self._normalize(text), position)

    def valueFromText(self, text: str) -> float:        # noqa: N802
        return super().valueFromText(self._normalize(text))


class OddSpinBox(QSpinBox):
    """Caixa para o tamanho da janela: só valores ímpares, exibidos como ``n × n``.

    Aceita o que o usuário costuma digitar: ``7``, ``7x7``, ``7X7``, ``7*7`` ou
    ``7 × 7``. Vale o primeiro número; um valor par sobe para o ímpar seguinte.
    """

    _PATTERN = re.compile(r"\s*(\d+)")
    _ALLOWED = re.compile(r"\s*\d*\s*([x×*]\s*\d*)?\s*", re.IGNORECASE)

    def textFromValue(self, value: int) -> str:         # noqa: N802
        return f"{value} × {value}"

    def valueFromText(self, text: str) -> int:          # noqa: N802
        match = self._PATTERN.match(text)
        if not match:
            return self.minimum()
        value = int(match.group(1))
        return value if value % 2 == 1 else value + 1

    def validate(self, text: str, position: int):       # noqa: D102
        if self._ALLOWED.fullmatch(text):
            state = QValidator.State.Acceptable if self._PATTERN.match(text) else QValidator.State.Intermediate
        else:
            state = QValidator.State.Invalid
        return state, text, position


# --------------------------------------------------------------------------- #
# Editores
# --------------------------------------------------------------------------- #

class ParamEditor(QWidget):
    """Interface comum dos controles de parâmetro."""

    changed = Signal()

    def __init__(self, param: Param, parent=None):
        super().__init__(parent)
        self.param = param
        self.row = QHBoxLayout(self)
        self.row.setContentsMargins(0, 0, 0, 0)
        self.row.setSpacing(6)

    def value(self) -> Any:
        raise NotImplementedError

    def set_value(self, value: Any) -> None:
        """Define o valor sem emitir ``changed``."""
        raise NotImplementedError

    def set_limits(self, minimum: float, maximum: float, step: float) -> None:
        pass

    @staticmethod
    def _slider() -> QSlider:
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setMinimumWidth(70)
        slider.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        return slider


class IntEditor(ParamEditor):
    def __init__(self, param: Param, parent=None):
        super().__init__(param, parent)
        self.slider = self._slider()
        self.spin = QSpinBox()
        self.spin.setKeyboardTracking(False)
        self.spin.setMinimumWidth(64)
        self.row.addWidget(self.slider, 1)
        self.row.addWidget(self.spin)
        self.set_limits(param.minimum, param.maximum, param.step)
        self.set_value(param.default)
        self.slider.valueChanged.connect(self._from_slider)
        self.spin.valueChanged.connect(self._from_spin)

    def value(self) -> int:
        return int(self.spin.value())

    def set_value(self, value) -> None:
        with QSignalBlocker(self.slider), QSignalBlocker(self.spin):
            self.spin.setValue(int(value))
            self.slider.setValue(self.spin.value())

    def set_limits(self, minimum, maximum, step) -> None:
        with QSignalBlocker(self.slider), QSignalBlocker(self.spin):
            self.spin.setRange(int(minimum), int(maximum))
            self.spin.setSingleStep(max(1, int(step)))
            self.slider.setRange(int(minimum), int(maximum))
            self.slider.setSingleStep(max(1, int(step)))
            self.slider.setPageStep(max(1, int((maximum - minimum) / 10)))
            self.slider.setValue(self.spin.value())

    def _from_slider(self, value: int) -> None:
        with QSignalBlocker(self.spin):
            self.spin.setValue(value)
        self.changed.emit()

    def _from_spin(self, value: int) -> None:
        with QSignalBlocker(self.slider):
            self.slider.setValue(value)
        self.changed.emit()


class OddEditor(ParamEditor):
    """Tamanho de janela: o controle deslizante percorre 3, 5, 7, ..."""

    def __init__(self, param: Param, parent=None):
        super().__init__(param, parent)
        self.slider = self._slider()
        self.spin = OddSpinBox()
        self.spin.setKeyboardTracking(False)
        self.spin.setSingleStep(2)
        self.spin.setMinimumWidth(74)
        self.row.addWidget(self.slider, 1)
        self.row.addWidget(self.spin)
        self.set_limits(param.minimum, param.maximum, param.step)
        self.set_value(param.default)
        self.slider.valueChanged.connect(self._from_slider)
        self.spin.valueChanged.connect(self._from_spin)

    def value(self) -> int:
        value = int(self.spin.value())
        return value if value % 2 == 1 else value + 1

    def set_value(self, value) -> None:
        value = int(value)
        if value % 2 == 0:
            value += 1
        with QSignalBlocker(self.slider), QSignalBlocker(self.spin):
            self.spin.setValue(value)
            self.slider.setValue((self.spin.value() - self.spin.minimum()) // 2)

    def set_limits(self, minimum, maximum, step) -> None:
        with QSignalBlocker(self.slider), QSignalBlocker(self.spin):
            self.spin.setRange(int(minimum), int(maximum))
            self.slider.setRange(0, (int(maximum) - int(minimum)) // 2)
            self.slider.setPageStep(2)
            self.slider.setValue((self.spin.value() - self.spin.minimum()) // 2)

    def _from_slider(self, position: int) -> None:
        with QSignalBlocker(self.spin):
            self.spin.setValue(self.spin.minimum() + 2 * position)
        self.changed.emit()

    def _from_spin(self, value: int) -> None:
        if value % 2 == 0:
            with QSignalBlocker(self.spin):
                self.spin.setValue(value + 1 if value + 1 <= self.spin.maximum() else value - 1)
        with QSignalBlocker(self.slider):
            self.slider.setValue((self.spin.value() - self.spin.minimum()) // 2)
        self.changed.emit()


class FloatEditor(ParamEditor):
    """Valor real. O controle deslizante é linear (em passos) ou logarítmico."""

    def __init__(self, param: Param, parent=None):
        super().__init__(param, parent)
        self._log = param.log_scale
        self._minimum, self._maximum, self._step = param.minimum, param.maximum, param.step
        self.slider = self._slider()
        self.spin = FloatSpinBox()
        self.spin.setDecimals(param.decimals)
        self.spin.setKeyboardTracking(False)
        self.spin.setMinimumWidth(72)
        self.row.addWidget(self.slider, 1)
        self.row.addWidget(self.spin)
        self.set_limits(param.minimum, param.maximum, param.step)
        self.set_value(param.default)
        self.slider.valueChanged.connect(self._from_slider)
        self.spin.valueChanged.connect(self._from_spin)

    def value(self) -> float:
        return float(self.spin.value())

    def _position(self, value: float) -> int:
        if self._log:
            low, high = max(self._minimum, 1e-9), max(self._maximum, 2e-9)
            ratio = math.log(max(value, low) / low) / math.log(high / low)
            return int(round(ratio * LOG_SLIDER_STEPS))
        return int(round((value - self._minimum) / self._step))

    def _value_at(self, position: int) -> float:
        if self._log:
            low, high = max(self._minimum, 1e-9), max(self._maximum, 2e-9)
            return low * (high / low) ** (position / LOG_SLIDER_STEPS)
        return self._minimum + position * self._step

    def set_value(self, value) -> None:
        with QSignalBlocker(self.slider), QSignalBlocker(self.spin):
            self.spin.setValue(float(value))
            self.slider.setValue(self._position(self.spin.value()))

    def set_limits(self, minimum, maximum, step) -> None:
        self._minimum, self._maximum, self._step = float(minimum), float(maximum), float(step)
        with QSignalBlocker(self.slider), QSignalBlocker(self.spin):
            self.spin.setRange(self._minimum, self._maximum)
            self.spin.setSingleStep(self._step)
            if self._log:
                self.slider.setRange(0, LOG_SLIDER_STEPS)
                self.slider.setPageStep(LOG_SLIDER_STEPS // 10)
            else:
                count = max(1, int(round((self._maximum - self._minimum) / self._step)))
                self.slider.setRange(0, count)
                self.slider.setPageStep(max(1, count // 10))
            self.slider.setValue(self._position(self.spin.value()))

    def _from_slider(self, position: int) -> None:
        with QSignalBlocker(self.spin):
            self.spin.setValue(self._value_at(position))
        self.changed.emit()

    def _from_spin(self, value: float) -> None:
        with QSignalBlocker(self.slider):
            self.slider.setValue(self._position(value))
        self.changed.emit()


class ChoiceEditor(ParamEditor):
    def __init__(self, param: Param, parent=None):
        super().__init__(param, parent)
        self.combo = QComboBox()
        for value, label in param.choices:
            self.combo.addItem(label, value)
        self.combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.combo.setMinimumContentsLength(8)
        self.combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.row.addWidget(self.combo, 1)
        self.set_value(param.default)
        self.combo.currentIndexChanged.connect(lambda _index: self.changed.emit())

    def value(self) -> Any:
        return self.combo.currentData()

    def set_value(self, value) -> None:
        index = self.combo.findData(value)
        if index >= 0:
            with QSignalBlocker(self.combo):
                self.combo.setCurrentIndex(index)


class BoolEditor(ParamEditor):
    def __init__(self, param: Param, parent=None):
        super().__init__(param, parent)
        self.check = QCheckBox(param.label)
        self.row.addWidget(self.check, 1)
        self.set_value(param.default)
        self.check.toggled.connect(lambda _checked: self.changed.emit())

    def value(self) -> bool:
        return self.check.isChecked()

    def set_value(self, value) -> None:
        with QSignalBlocker(self.check):
            self.check.setChecked(bool(value))


class SeedEditor(ParamEditor):
    """Semente do gerador aleatório, com botão para sortear uma nova."""

    def __init__(self, param: Param, parent=None):
        super().__init__(param, parent)
        self.spin = QSpinBox()
        self.spin.setRange(int(param.minimum), int(param.maximum))
        self.spin.setKeyboardTracking(False)
        self.spin.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.button = QToolButton()
        self.button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.button.setText("Sortear")
        self.button.setToolTip("Sorteia uma nova semente (gera outra amostra do ruído)")
        self.button.setIconSize(QSize(16, 16))
        self.row.addWidget(self.spin, 1)
        self.row.addWidget(self.button)
        self.set_value(param.default)
        self.spin.valueChanged.connect(lambda _value: self.changed.emit())
        self.button.clicked.connect(self._randomize)
        theme.notifier().changed.connect(self._refresh_icon)
        self._refresh_icon()

    def _refresh_icon(self) -> None:
        self.button.setIcon(icons.icon("dice", 16))

    def _randomize(self) -> None:
        self.spin.setValue(random.randint(self.spin.minimum(), self.spin.maximum()))

    def value(self) -> int:
        return int(self.spin.value())

    def set_value(self, value) -> None:
        with QSignalBlocker(self.spin):
            self.spin.setValue(int(value))


EDITORS = {
    "int": IntEditor,
    "float": FloatEditor,
    "odd": OddEditor,
    "choice": ChoiceEditor,
    "bool": BoolEditor,
    "seed": SeedEditor,
}


class ParamCell(QWidget):
    """Rótulo acima do controle de um parâmetro."""

    def __init__(self, param: Param, editor: ParamEditor, parent=None):
        super().__init__(parent)
        self.editor = editor
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        self.label = QLabel("" if param.kind == "bool" else param.label)
        self.label.setObjectName("ParamLabel")
        layout.addWidget(self.label)
        layout.addWidget(editor)
        if param.tip:
            self.setToolTip(rich_tip(param.tip))
        self.setFixedWidth(CELL_MIN_WIDTH)


# --------------------------------------------------------------------------- #
# Painel
# --------------------------------------------------------------------------- #

class ParamsPanel(QFrame):
    """Faixa com os parâmetros, a fórmula e o efeito esperado do processo selecionado."""

    valuesChanged = Signal()
    applyRequested = Signal()
    helpRequested = Signal()

    NO_PROCESS = "Selecione um processo na lista à esquerda. Os parâmetros dele aparecem aqui."
    NO_IMAGE = "Abra uma imagem para começar."

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("Panel")
        self.process: Optional[Process] = None
        self._shape: Tuple[int, ...] = (1, 1)
        self._cells: List[Tuple[Param, ParamCell]] = []
        self._editors: Dict[str, ParamEditor] = {}
        self._memory: Dict[str, Dict[str, Any]] = {}
        self._columns = 0

        self.title = QLabel("Parâmetros")
        self.title.setObjectName("PanelTitle")
        self.formula = ElidedLabel()
        self.formula.setObjectName("Formula")
        self.formula.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        self.help_button = QToolButton()
        self.help_button.setText("Sobre o processo")
        self.help_button.setToolTip("Explica o processo, os parâmetros e o resultado esperado (F1)")
        self.reset_button = QToolButton()
        self.reset_button.setText("Padrões")
        self.reset_button.setToolTip("Restaura os valores padrão dos parâmetros")
        for button in (self.help_button, self.reset_button):
            button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            button.setIconSize(QSize(16, 16))
        self.auto_check = QCheckBox("Aplicar automaticamente")
        self.auto_check.setChecked(True)
        self.auto_check.setToolTip("Reaplica o processo sempre que um parâmetro é alterado")
        self.apply_button = QPushButton("Aplicar")
        self.apply_button.setObjectName("Primary")
        self.apply_button.setToolTip("Aplica o processo com os parâmetros atuais (F5)")

        header = QHBoxLayout()
        header.setSpacing(10)
        header.addWidget(self.title)
        header.addWidget(self.formula, 1)
        header.addWidget(self.help_button)
        header.addWidget(self.reset_button)
        header.addWidget(self.auto_check)
        header.addWidget(self.apply_button)

        self.effect = QLabel()
        self.effect.setObjectName("Effect")
        self.effect.setTextFormat(Qt.TextFormat.PlainText)
        self.effect.setWordWrap(True)
        self.effect.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        self.error = QLabel()
        self.error.setObjectName("Error")
        self.error.setTextFormat(Qt.TextFormat.PlainText)
        self.error.setWordWrap(True)
        self.error.hide()

        self._grid_host = QWidget()
        self._grid_host.setObjectName("Transparent")
        self._grid = QGridLayout(self._grid_host)
        self._grid.setContentsMargins(0, 2, 0, 0)
        self._grid.setHorizontalSpacing(18)
        self._grid.setVerticalSpacing(6)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(11, 8, 11, 9)
        layout.setSpacing(5)
        layout.addLayout(header)
        layout.addWidget(self.effect)
        layout.addWidget(self.error)
        layout.addWidget(self._grid_host)
        layout.addStretch(1)

        self.help_button.clicked.connect(self.helpRequested)
        self.reset_button.clicked.connect(self.reset_defaults)
        self.apply_button.clicked.connect(self.applyRequested)
        self.auto_check.toggled.connect(self._on_auto_toggled)
        theme.notifier().changed.connect(self._refresh_icons)
        self._refresh_icons()
        self.set_process(None, (1, 1))

    # ------------------------------------------------------------------ estado
    def _refresh_icons(self) -> None:
        self.help_button.setIcon(icons.icon("info", 16))
        self.reset_button.setIcon(icons.icon("reset", 16))

    def auto_apply(self) -> bool:
        return self.auto_check.isChecked()

    def _on_auto_toggled(self, checked: bool) -> None:
        if checked and self.process is not None:
            self.applyRequested.emit()

    def set_error(self, message: str) -> None:
        self.error.setText(message)
        self.error.setVisible(bool(message))

    def set_idle_message(self, has_image: bool) -> None:
        if self.process is None:
            self.effect.setText(self.NO_PROCESS if has_image else self.NO_IMAGE)

    def set_image_shape(self, shape) -> None:
        """Informa o formato da imagem de entrada (alguns limites dependem dele)."""
        self._shape = tuple(shape)
        if self.process is not None:
            self._refresh_dependencies(self.values())

    def set_process(self, process: Optional[Process], shape) -> None:
        if self.process is not None:
            self._memory[self.process.key] = self.values()
        self.process = process
        self._shape = tuple(shape)
        self.set_error("")

        while self._grid.count():
            item = self._grid.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()
        self._cells, self._editors = [], {}
        self._columns = 0

        has_process = process is not None
        for widget in (self.help_button, self.reset_button, self.auto_check, self.apply_button):
            widget.setEnabled(has_process)
        if not has_process:
            self.title.setText("Parâmetros")
            self.formula.setText("")
            self.effect.setText(self.NO_PROCESS)
            self._grid_host.hide()
            return

        self.title.setText(process.name)
        self.formula.setText(process.formula)
        self.effect.setText(process.effect)
        self.reset_button.setEnabled(bool(process.params))

        for param in process.params:
            editor = EDITORS[param.kind](param)
            cell = ParamCell(param, editor)
            editor.changed.connect(lambda key=param.key: self._on_editor_changed(key))
            self._cells.append((param, cell))
            self._editors[param.key] = editor
        self._grid_host.setVisible(bool(process.params))

        values = dict(process.defaults())
        values.update(self._memory.get(process.key, {}))
        self._refresh_dependencies(values)
        for key, value in values.items():
            if key in self._editors:
                self._editors[key].set_value(value)
        self._arrange(force=True)

    def values(self) -> Dict[str, Any]:
        return {key: editor.value() for key, editor in self._editors.items()}

    def set_values(self, values: Dict[str, Any]) -> None:
        """Define valores sem emitir sinais (usado por testes e automações)."""
        merged = self.values()
        merged.update(values)
        self._refresh_dependencies(merged)
        for key, value in values.items():
            if key in self._editors:
                self._editors[key].set_value(value)

    def reset_defaults(self) -> None:
        if self.process is None:
            return
        defaults = self.process.defaults()
        self._refresh_dependencies(defaults)
        for key, value in defaults.items():
            self._editors[key].set_value(value)
        self.valuesChanged.emit()

    # --------------------------------------------------------------- reações
    def _refresh_dependencies(self, values: Dict[str, Any]) -> None:
        """Atualiza limites dinâmicos e habilitação dos controles conforme os valores."""
        if self.process is None:
            return
        for param, cell in self._cells:
            if param.dynamic is not None:
                self._editors[param.key].set_limits(*resolve_limits(param, values, self._shape))
            if param.enabled_if is not None:
                cell.setEnabled(bool(param.enabled_if(values)))

    def _on_editor_changed(self, key: str) -> None:
        if self.process is None:
            return
        values = self.values()
        updates = self.process.adjust(values, key) if self.process.adjust else {}
        values.update(updates)
        self._refresh_dependencies(values)
        for other, value in updates.items():
            self._editors[other].set_value(value)
        self.valuesChanged.emit()

    # ---------------------------------------------------------------- leiaute
    def _arrange(self, force: bool = False) -> None:
        """Distribui os controles em colunas de acordo com a largura disponível."""
        count = len(self._cells)
        if count == 0:
            return
        spacing = self._grid.horizontalSpacing()
        available = max(1, self.width() - 24)
        columns = max(1, min(count, (available + spacing) // (CELL_MIN_WIDTH + spacing)))
        if columns == self._columns and not force:
            self._fit_cells()
            return
        self._columns = columns
        for _, cell in self._cells:
            self._grid.removeWidget(cell)
        for index, (_, cell) in enumerate(self._cells):
            self._grid.addWidget(cell, index // columns, index % columns)
        # As colunas dividem a largura por igual, até um máximo por controle;
        # o espaço que sobrar fica à direita.
        for column in range(self._grid.columnCount()):
            self._grid.setColumnStretch(column, 0)
        self._grid.setColumnStretch(columns, 1)
        self._fit_cells()

    def _fit_cells(self) -> None:
        if not self._cells or self._columns <= 0:
            return
        spacing = self._grid.horizontalSpacing()
        available = max(1, self.width() - 24)
        width = (available - spacing * (self._columns - 1)) // self._columns
        width = int(min(CELL_MAX_WIDTH, max(CELL_MIN_WIDTH, width)))
        for _, cell in self._cells:
            cell.setFixedWidth(width)

    def resizeEvent(self, event) -> None:      # noqa: N802
        super().resizeEvent(event)
        self._arrange()
