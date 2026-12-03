"""Testes da interface gráfica. Rodam sem abrir janelas (plataforma offscreen do Qt)."""

import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PIL import Image  # noqa: E402
from PySide6.QtCore import QEventLoop, Qt, QTimer  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QFileDialog, QMessageBox  # noqa: E402

from pdi import processes as P  # noqa: E402
from pdi.core import intensity, noise, pngio, spatial  # noqa: E402
from pdi.ui import theme  # noqa: E402
from pdi.ui.app import create_application  # noqa: E402
from pdi.ui.charts import CurveChart, HistogramChart, KernelView, nice_ceiling  # noqa: E402
from pdi.ui.image_view import ImageView, ViewGrid  # noqa: E402
from pdi.ui.main_window import MainWindow, slugify  # noqa: E402
from pdi.ui.params_panel import FloatSpinBox, OddSpinBox, ParamsPanel  # noqa: E402

EXAMPLES = Path(__file__).resolve().parents[1] / "exemplos"
GRAY = str(EXAMPLES / "cena_cinza.png")
COLOR = str(EXAMPLES / "cena_colorida.png")


def pump(milliseconds: int = 20) -> None:
    loop = QEventLoop()
    QTimer.singleShot(milliseconds, loop.quit)
    loop.exec()


def settle(window: MainWindow, need_output: bool = True, timeout: float = 60.0) -> None:
    """Espera o processamento em segundo plano terminar."""
    start = time.time()
    while time.time() - start < timeout:
        pump(15)
        busy = window.runner.is_busy() or window._run_timer.isActive()
        if not busy and (not need_output or window.current_outputs()):
            pump(30)
            return
    raise AssertionError("o processamento não terminou a tempo")


@pytest.fixture(scope="session")
def app():
    application = create_application(["teste"])
    theme.apply("light")
    return application


@pytest.fixture
def window(app):
    main = MainWindow(persist=False)
    main.resize(1280, 752)
    main.show()
    pump(40)
    yield main
    main.close()
    pump(10)


def visible_panels(window: MainWindow):
    return [panel for panel in window._all_panels() if panel.isVisible()]


# --------------------------------------------------------------------------- #
# Componentes
# --------------------------------------------------------------------------- #

def test_image_view_replaces_the_displayed_image(app):
    """Regressão: trocar a imagem com o mesmo zoom deve atualizar o que é desenhado."""
    view = ImageView()
    view.resize(200, 200)
    view.show()
    pump()
    view.set_image(np.zeros((50, 50), dtype=np.uint8))
    pump()
    assert view.grab().toImage().pixelColor(100, 100).lightness() < 20
    view.set_image(np.full((50, 50), 255, dtype=np.uint8))
    pump()
    assert view.grab().toImage().pixelColor(100, 100).lightness() > 235
    view.set_image(np.dstack([np.full((50, 50), 255, np.uint8), np.zeros((50, 50), np.uint8), np.zeros((50, 50), np.uint8)]))
    pump()
    color = view.grab().toImage().pixelColor(100, 100)
    assert (color.red(), color.green(), color.blue()) == (255, 0, 0)
    view.close()


def test_image_view_fit_and_zoom(app):
    view = ImageView()
    view.resize(410, 310)
    view.show()
    pump()
    view.set_image(np.zeros((100, 100), dtype=np.uint8))
    assert view.is_fit() and view.zoom() == 3.0           # ampliação apenas por fatores inteiros
    view.set_image(np.zeros((1000, 2000), dtype=np.uint8))
    assert view.is_fit() and view.zoom() == pytest.approx(0.2, abs=0.01)
    view.set_zoom(1.0)
    assert not view.is_fit() and view.zoom() == 1.0
    fitted, scale, center = view.view_state()
    other = ImageView()
    other.resize(410, 310)
    other.show()
    other.set_image(np.zeros((1000, 2000), dtype=np.uint8))
    other.apply_view_state((fitted, scale, center))
    assert other.zoom() == 1.0 and not other.is_fit()
    view.fit()
    assert view.is_fit()
    view.set_image(None)
    assert not view.has_image() and view.image_size() == (0, 0)
    view.close()
    other.close()


def test_image_view_pyramid_for_strong_reductions(app):
    view = ImageView()
    view.resize(120, 120)
    view.show()
    pump()
    view.set_image(np.random.default_rng(0).integers(0, 256, (1600, 1600), dtype=np.uint8))
    assert view.zoom() < 0.1
    assert view._level >= 3                 # usa uma versão já reduzida com média de área
    view.set_zoom(1.0)
    assert view._level == 0
    view.close()


def test_view_grid_chooses_the_layout_with_largest_images(app):
    grid = ViewGrid()
    grid.resize(1000, 330)
    grid._aspect = 1.0
    assert grid.best_grid(2) == (1, 2)
    assert grid.best_grid(4) == (1, 4)
    grid.resize(700, 700)
    assert grid.best_grid(4) == (2, 2)
    grid.resize(300, 900)
    assert grid.best_grid(3) == (3, 1)


def test_float_spin_box_accepts_dot_and_comma(app):
    box = FloatSpinBox()
    box.setRange(0, 100)
    box.setDecimals(2)
    box.show()
    for typed, expected in (("2.5", 2.5), ("0,75", 0.75), ("12", 12.0)):
        box.lineEdit().selectAll()
        QTest.keyClicks(box.lineEdit(), typed)
        QTest.keyClick(box.lineEdit(), Qt.Key.Key_Return)
        assert box.value() == pytest.approx(expected), typed
    box.close()


def test_odd_spin_box_only_yields_odd_sizes(app):
    box = OddSpinBox()
    box.setRange(3, 31)
    box.setSingleStep(2)
    box.setValue(5)
    box.show()
    assert box.text() == "5 × 5"
    for typed, expected in (("4", 5), ("9", 9), ("7 × 7", 7), ("30", 31)):
        box.lineEdit().selectAll()
        QTest.keyClicks(box.lineEdit(), typed)
        QTest.keyClick(box.lineEdit(), Qt.Key.Key_Return)
        assert box.value() == expected, typed
    box.stepUp()
    assert box.value() == 31
    box.setValue(3)
    box.stepUp()
    assert box.value() == 5
    box.close()


def test_charts_paint_without_errors(app):
    histogram = HistogramChart()
    histogram.resize(260, 140)
    histogram.set_data(np.arange(256), marks=[(100, "A"), (180, "B")], band=(100, 180))
    assert not histogram.grab().isNull()
    histogram.set_data(np.vstack([np.arange(256)] * 3))
    assert not histogram.grab().isNull()
    assert histogram.as_text().splitlines()[0] == "nivel\tR\tG\tB"
    assert len(histogram.as_text().splitlines()) == 257
    histogram.set_data(None)
    assert not histogram.grab().isNull()

    curve = CurveChart()
    curve.resize(220, 140)
    curve.set_data(np.arange(256), np.arange(256)[::-1], (0, 255), (0, 255), "r (entrada)", "s (saída)", True, ((127, "k"),))
    assert not curve.grab().isNull()

    for kernel in (spatial.laplacian_kernel(3), spatial.gaussian_kernel(7, 1.5), spatial.gaussian_kernel(15, 3.0)):
        view = KernelView()
        view.set_kernel(kernel)
        view.resize(view.sizeHint())
        assert not view.grab().isNull()


def test_histogram_bars_are_widened_only_for_drawing():
    values = np.zeros(256)
    values[100] = 50
    widened = HistogramChart._widened(values, 0.7)
    assert widened[99] == widened[100] == widened[101] == 50 and widened[98] == 0 and widened[102] == 0
    assert np.array_equal(HistogramChart._widened(values, 2.5), values)


def test_nice_ceiling():
    assert nice_ceiling(1) == 2 and nice_ceiling(7) == 8 and nice_ceiling(9.5) == 10
    assert nice_ceiling(11) == 12 and nice_ceiling(950) == 1000 and nice_ceiling(15213) == 16000
    for value in (3, 17, 480, 5123, 99999):
        top = nice_ceiling(value)
        assert top >= value and (top / 2) == int(top / 2)


def test_params_panel_builds_editors_from_the_catalog(app):
    panel = ParamsPanel()
    for process in P.PROCESSES:
        panel.set_process(process, (64, 80))
        assert set(panel.values()) == {param.key for param in process.params}
        assert panel.values() == P.clamp_values(process, process.defaults(), (64, 80))
    panel.set_process(None, (1, 1))
    assert panel.values() == {}


def test_params_panel_rules(app):
    panel = ParamsPanel()
    emitted = []
    panel.valuesChanged.connect(lambda: emitted.append(panel.values()))

    panel.set_process(P.BY_KEY["slicing"], (64, 64))
    panel._editors["a"].spin.setValue(220)          # A acima de B: B acompanha
    assert emitted[-1]["a"] == 220 and emitted[-1]["b"] == 220

    panel.set_process(P.BY_KEY["log"], (64, 64))
    panel._editors["scale"].combo.setCurrentIndex(1)    # escala normalizada
    assert emitted[-1]["scale"] == "unit" and emitted[-1]["c"] == pytest.approx(1.44)
    assert panel._editors["c"].spin.maximum() == 10.0
    panel._editors["scale"].combo.setCurrentIndex(0)    # de volta a [0, 255]: o ganho não pode ficar preso em 10
    assert emitted[-1]["c"] == pytest.approx(45.99)

    panel.set_process(P.BY_KEY["impulse_noise"], (64, 64))
    panel._editors["ps"].spin.setValue(0.8)
    panel._editors["pp"].spin.setValue(0.5)
    assert emitted[-1]["ps"] + emitted[-1]["pp"] <= 1.0 + 1e-9
    panel._editors["kind"].combo.setCurrentIndex(1)     # apenas sal
    assert not panel._cells[2][1].isEnabled() and panel._cells[1][1].isEnabled()

    panel.set_process(P.BY_KEY["gauss_lp"], (64, 64))
    padded_limit = panel._editors["d0"].spin.maximum()
    panel._editors["pad"].check.setChecked(False)
    assert panel._editors["d0"].spin.maximum() < padded_limit

    panel.set_process(P.BY_KEY["power"], (64, 64))
    gamma = panel._editors["gamma"]
    gamma.slider.setValue(gamma.slider.maximum() // 2)   # controle logarítmico: o meio é gama = 1
    assert emitted[-1]["gamma"] == pytest.approx(1.0, abs=0.01)


def test_params_panel_remembers_values_per_process(app):
    panel = ParamsPanel()
    panel.set_process(P.BY_KEY["threshold"], (64, 64))
    panel._editors["k"].spin.setValue(42)
    panel.set_process(P.BY_KEY["median"], (64, 64))
    panel.set_process(P.BY_KEY["threshold"], (64, 64))
    assert panel.values()["k"] == 42
    panel.reset_defaults()
    assert panel.values()["k"] == 127


def test_slugify():
    assert slugify("Máscara de nitidez") == "mascara_de_nitidez"
    assert slugify("Filtro H(u, v)") == "filtro_h_u_v"
    assert slugify("···") == "imagem"


# --------------------------------------------------------------------------- #
# Janela principal
# --------------------------------------------------------------------------- #

def test_initial_state(window):
    assert not window.has_image()
    assert window.stack.currentWidget() is window.welcome
    for process in P.PROCESSES:
        assert not window.process_list.is_enabled(process.key)
    for action in (window.act_save, window.act_commit, window.act_undo, window.act_gray, window.act_apply):
        assert not action.isEnabled()
    assert window.act_open.isEnabled()


def test_gray_image_disables_color_only_processes(window):
    assert window.open_image(GRAY)
    assert window.stack.currentWidget() is window.grid
    for process in P.PROCESSES:
        assert window.process_list.is_enabled(process.key) == process.accepts(P.GRAY), process.key
    assert not window.process_list.is_enabled("rgb") and not window.process_list.is_enabled("hsv")
    assert not window.act_gray.isEnabled()
    assert "cinza" in window.info_label.text()
    assert not window.select_process("rgb")     # tentativa de escolher um processo desabilitado
    assert window._process is None


def test_color_image_disables_gray_only_processes(window):
    assert window.open_image(COLOR)
    for process in P.PROCESSES:
        assert window.process_list.is_enabled(process.key) == process.accepts(P.COLOR), process.key
    for key in ("threshold", "equalize", "slicing"):
        assert not window.process_list.is_enabled(key)
        assert "escala de cinza" in window.process_list._items[key].toolTip(0)
    assert window.act_gray.isEnabled()
    assert "RGB" in window.info_label.text()


@pytest.mark.parametrize("path", [GRAY, COLOR], ids=["cinza", "colorida"])
def test_every_applicable_process_runs_from_the_interface(window, path):
    window.open_image(path)
    source = window._input
    mode = P.image_mode(source)
    for process in P.PROCESSES:
        if not process.accepts(mode):
            continue
        window.select_process(process.key)
        settle(window)
        outputs = window.current_outputs()
        expected = process.run(source, P.clamp_values(process, process.defaults(), source.shape)).outputs
        assert len(outputs) == len(expected), process.key
        for shown, reference in zip(outputs, expected):
            assert np.array_equal(shown.image, reference.image), process.key
        panels = visible_panels(window)
        assert len(panels) == 1 + len(outputs), process.key
        assert panels[0].view.array() is source
        for panel, shown in zip(panels[1:], outputs):
            assert panel.view.array() is shown.image
        assert window.params.error.isHidden()
        assert window.accessory.cards(), process.key
        assert window.act_save.isEnabled() and window.act_commit.isEnabled()
        assert window.act_save_all.isEnabled() == (len(outputs) > 1)


def test_original_and_result_are_always_visible(window):
    window.open_image(GRAY)
    assert [p.title.full_text() for p in visible_panels(window)] == ["Entrada", "Saída"]
    window.select_process("laplacian")
    settle(window)
    assert [p.title.full_text() for p in visible_panels(window)] == ["Entrada", "Imagem realçada", "Laplaciano ajustado"]
    window.open_image(COLOR)
    window.select_process("rgb")
    settle(window)
    titles = [p.title.full_text() for p in visible_panels(window)]
    assert titles == ["Entrada", "Canal R (vermelho)", "Canal G (verde)", "Canal B (azul)"]


def test_changing_a_parameter_reprocesses(window):
    window.open_image(GRAY)
    window.select_process("threshold")
    settle(window)
    window.params._editors["k"].spin.setValue(200)
    pump(60)
    settle(window)
    assert np.array_equal(window.current_outputs()[0].image, intensity.threshold(window._input, 200))
    assert "k = 200" in visible_panels(window)[1].subtitle.full_text()


def test_manual_apply_when_automatic_is_off(window):
    window.open_image(GRAY)
    window.select_process("threshold")
    settle(window)
    window.params.auto_check.setChecked(False)
    window.params._editors["k"].spin.setValue(30)
    pump(120)
    assert np.array_equal(window.current_outputs()[0].image, intensity.threshold(window._input, 127))
    window.act_apply.trigger()
    pump(40)
    settle(window)
    assert np.array_equal(window.current_outputs()[0].image, intensity.threshold(window._input, 30))


def test_chaining_noise_then_filter(window):
    window.open_image(GRAY)
    original = window._input
    window.select_process("impulse_noise")
    settle(window)
    noisy = window.current_outputs()[0].image
    assert np.array_equal(noisy, noise.impulse_noise(original, 0.05, 0.05, seed=1)[0])

    window.commit_output()
    pump(40)
    assert window._input is noisy and window.is_chained()
    assert window._process is None and window.process_list.current_key() == ""
    assert [p.title.full_text() for p in visible_panels(window)] == ["Original", "Entrada", "Saída"]
    assert visible_panels(window)[0].view.array() is original
    assert window.act_undo.isEnabled() and window.act_restore.isEnabled()

    window.select_process("median")
    settle(window)
    filtered = window.current_outputs()[0].image
    assert np.array_equal(filtered, spatial.median_filter(noisy, 3))
    rows = dict(window.accessory.state().rows)
    assert "PSNR (entrada × original)" in rows and "PSNR (saída × original)" in rows

    window.act_show_original.setChecked(False)
    assert [p.title.full_text() for p in visible_panels(window)] == ["Entrada", "Saída"]
    window.act_show_original.setChecked(True)

    window.undo_step()
    pump(40)
    settle(window)
    assert window._input is original and not window.is_chained()
    assert np.array_equal(window.current_outputs()[0].image, spatial.median_filter(original, 3))


def test_restore_original_after_several_steps(window):
    window.open_image(GRAY)
    original = window._input
    for key in ("gaussian_noise", "gaussian"):
        window.select_process(key)
        settle(window)
        window.commit_output()
        pump(30)
    assert len(window._steps) == 3
    assert window._input_subtitle().count("›") == 1
    window.restore_original()
    pump(30)
    assert window._input is original and len(window._steps) == 1


def test_commit_a_single_channel_changes_the_available_processes(window):
    window.open_image(COLOR)
    window.select_process("hsv")
    settle(window)
    value_channel = window.current_outputs()[2].image
    window.commit_output(2)
    pump(40)
    assert window._input is value_channel
    assert window.process_list.is_enabled("equalize") and not window.process_list.is_enabled("rgb")
    assert "Canal V" in window._steps[-1].label


def test_convert_to_gray_unlocks_gray_processes(window):
    window.open_image(COLOR)
    window.select_process("rgb")
    settle(window)
    window.convert_to_gray()
    pump(40)
    assert window._input.ndim == 2
    assert window._process is None                      # a decomposição RGB deixou de se aplicar
    assert window.process_list.is_enabled("threshold")
    window.select_process("equalize")
    settle(window)
    assert window.current_outputs()[0].image.ndim == 2


def test_selected_process_follows_a_new_image(window):
    window.open_image(GRAY)
    window.select_process("median")
    settle(window)
    window.open_image(COLOR)
    settle(window)
    assert window._process.key == "median"
    assert window.current_outputs()[0].image.shape == window._input.shape
    assert not window.select_process("threshold")       # indisponível para imagem colorida
    assert window._process.key == "median" and window.process_list.current_key() == "median"
    assert "escala de cinza" in window.statusBar().currentMessage()
    window.open_image(GRAY)
    window.select_process("threshold")
    settle(window)
    window.open_image(COLOR)                            # limiarização não se aplica: seleção é desfeita
    pump(40)
    assert window._process is None and not window.current_outputs()


def test_active_output_drives_histogram_and_metrics(window):
    window.open_image(COLOR)
    window.select_process("rgb")
    settle(window)
    assert window.accessory.state().output_title == "Histograma: Canal R (vermelho)"
    window._on_panel_activated(window.output_panels[2])
    assert window._active_output == 2
    assert window.accessory.state().output_title == "Histograma: Canal B (azul)"
    blue_histogram = np.bincount(window._input[..., 2].ravel(), minlength=256)
    assert np.array_equal(window.accessory.state().output_report.hist, blue_histogram)
    assert bool(window.output_panels[2].property("active"))


def test_accessory_cards_for_equalization(window):
    window.open_image(str(EXAMPLES / "baixo_contraste.png"))
    assert [card.title_label.full_text() for card in window.accessory.cards()] == [
        "Histograma da entrada", "Dados da entrada",
    ]
    window.select_process("equalize")
    settle(window)
    titles = [card.title_label.full_text() for card in window.accessory.cards()]
    assert titles == ["Histograma da entrada", "Histograma da saída", "Transformação (CDF × 255)", "Dados do processo"]
    labels = [label for label, _ in window.accessory.state().rows]
    assert labels[0] == "Tempo de processamento"
    assert "PSNR (saída × entrada)" in labels


def test_frequency_cards_come_before_histograms(window):
    window.open_image(GRAY)
    window.select_process("butter_hp")
    settle(window)
    titles = [card.title_label.full_text() for card in window.accessory.cards()]
    assert titles[:4] == ["Espectro da entrada", "Filtro H(u, v)", "Espectro da saída", "Perfil radial de H"]
    assert titles[4:6] == ["Histograma da entrada", "Histograma da saída"]


def test_save_result_as_png(window, tmp_path, monkeypatch):
    window.open_image(GRAY)
    window.select_process("threshold")
    settle(window)
    target = tmp_path / "saida"
    asked = {}

    def fake_dialog(parent, title, suggested, file_filter):
        asked["suggested"] = suggested
        return str(target), file_filter

    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(fake_dialog))
    saved = window.save_output()
    assert saved == str(target) + ".png"
    assert Path(asked["suggested"]).name == "cena_cinza_limiar.png"
    with Image.open(saved) as image:
        assert image.format == "PNG" and image.mode == "L"
    assert np.array_equal(pngio.load_image(saved).data, window.current_outputs()[0].image)

    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *args: ("", "")))
    assert window.save_output() is None                 # diálogo cancelado


def test_save_color_result_is_24_bit_png(window, tmp_path):
    window.open_image(COLOR)
    window.select_process("gaussian")
    settle(window)
    saved = window._write(str(tmp_path / "cor.png"), window.current_outputs()[0].image)
    with Image.open(saved) as image:
        assert image.mode == "RGB"


def test_save_all_outputs_adds_suffixes(window, tmp_path, monkeypatch):
    window.open_image(COLOR)
    window.select_process("rgb")
    settle(window)
    saved = window.write_all_outputs(str(tmp_path / "canais.png"))
    assert [Path(path).name for path in saved] == ["canais_R.png", "canais_G.png", "canais_B.png"]
    for path, output in zip(saved, window.current_outputs()):
        assert np.array_equal(pngio.load_image(path).data, output.image)

    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *args, **kwargs: QMessageBox.StandardButton.No))
    assert window.write_all_outputs(str(tmp_path / "canais.png")) == []     # recusou substituir
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *args, **kwargs: QMessageBox.StandardButton.Yes))
    assert len(window.write_all_outputs(str(tmp_path / "canais.png"))) == 3


def test_invalid_file_is_reported(window, tmp_path, monkeypatch):
    messages = []
    monkeypatch.setattr(QMessageBox, "critical", staticmethod(lambda *args, **kwargs: messages.append(args[1])))
    broken = tmp_path / "quebrado.png"
    broken.write_bytes(b"isto nao e uma imagem")
    assert not window.open_image(str(broken))
    assert not window.open_image(str(tmp_path / "inexistente.png"))
    assert len(messages) == 2 and not window.has_image()


def test_loading_notes_reach_the_status_bar(window, tmp_path):
    path = tmp_path / "cinza_em_rgb.png"
    gray = np.arange(64, dtype=np.uint8).reshape(8, 8)
    Image.fromarray(np.stack([gray] * 3, axis=-1)).save(path)
    assert window.open_image(str(path))
    assert window._input.ndim == 2
    assert "escala de cinza" in window.statusBar().currentMessage()
    assert window.process_list.is_enabled("equalize")


def test_tiny_and_non_square_images(window, tmp_path):
    for shape in ((1, 1), (2, 5), (7, 3), (30, 300)):
        path = tmp_path / f"pequena_{shape[0]}x{shape[1]}.png"
        Image.fromarray(np.random.default_rng(1).integers(0, 256, shape, dtype=np.uint8)).save(path)
        assert window.open_image(str(path))
        for key in ("median", "adaptive_median", "gauss_lp", "butter_hp", "sobel", "equalize", "unsharp"):
            window.select_process(key)
            settle(window)
            assert window.current_outputs()[0].image.shape == shape, (key, shape)
            assert window.params.error.isHidden(), (key, shape)


def test_process_failure_is_shown_without_crashing(window, monkeypatch):
    window.open_image(GRAY)
    broken = P.BY_KEY["median"]

    def explode(img, values):
        raise RuntimeError("falha simulada")

    monkeypatch.setattr(type(broken), "run", property(lambda self: explode), raising=False)
    window.select_process("median")
    start = time.time()
    while time.time() - start < 10 and window.params.error.isHidden():
        pump(20)
    assert "falha simulada" in window.params.error.text()
    assert not window.current_outputs()


def test_pixel_readout_and_zoom_label(window):
    window.open_image(GRAY)
    window.select_process("threshold")
    settle(window)
    panel = window.panel_input
    window._on_hover(panel, 10, 20)
    text = window.pixel_label.text()
    assert "x = 10, y = 20" in text
    assert f"Entrada: {int(window._input[20, 10])}" in text and "Saída:" in text
    window._on_hover(panel, -1, -1)
    assert window.pixel_label.text() == ""
    assert "Zoom" in window.zoom_label.text() and "ajustado" in window.zoom_label.text()
    window.zoom_actual()
    assert window.zoom_label.text() == "Zoom 100 %"
    assert all(p.view.zoom() == 1.0 for p in visible_panels(window))    # zoom sincronizado
    window.zoom_by(2.0)
    assert all(p.view.zoom() == 2.0 for p in visible_panels(window))
    window.zoom_fit()
    assert all(p.view.is_fit() for p in visible_panels(window))


def test_theme_switch_and_dialogs(window):
    window.open_image(COLOR)
    window.select_process("unsharp")
    settle(window)
    window.act_dark.setChecked(True)
    pump(40)
    assert theme.current().name == "dark"
    assert not window.grab().isNull()
    window.act_dark.setChecked(False)
    pump(40)
    assert theme.current().name == "light"

    window.show_process_help()
    assert window._help_dialog.isVisible()
    assert "high-boost" in window._help_dialog.browser.toPlainText()
    window.select_process("sobel")
    settle(window)
    assert "Sobel" in window._help_dialog.windowTitle()         # acompanha o processo selecionado
    window._help_dialog.close()

    extra = next(e for e in window._outcome.result.extras if isinstance(e, P.ImageExtra))
    window._open_image_dialog(extra.title, extra.image)
    pump(20)

    window.act_accessory.setChecked(False)
    assert window.accessory.isHidden()
    window.act_accessory.setChecked(True)
    assert not window.accessory.isHidden()


def test_copy_output_to_clipboard(window, app):
    window.open_image(GRAY)
    window.select_process("threshold")
    settle(window)
    window.copy_output()
    image = app.clipboard().image()
    assert (image.width(), image.height()) == (512, 512)


def test_toolbar_adapts_to_narrow_windows(window):
    """Os rótulos somem quando não cabem, e nenhum botão fica escondido na barra."""
    def hidden_buttons():
        return [action.text() for action in window.toolbar.actions()
                if window.toolbar.widgetForAction(action) is not None
                and not window.toolbar.widgetForAction(action).isVisible()]

    button = window.toolbar.widgetForAction(window.act_undo)
    window.resize(2600, 752)
    pump(30)
    assert button.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonTextBesideIcon
    assert hidden_buttons() == []
    for width in (1600, 1280, 1100, 1000):
        window.resize(width, 640)
        pump(30)
        assert hidden_buttons() == [], width
    assert button.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonIconOnly


def test_help_dialog_shows_formulas_with_comparison_signs(window):
    """Regressão: sinais < e > das fórmulas não podem ser interpretados como HTML."""
    from pdi.ui.main_window import HelpDialog

    dialog = HelpDialog(window)
    for process in P.PROCESSES:
        dialog.show_process(process)
        text = dialog.browser.toPlainText()
        assert process.name in text
        for fragment in process.formula.split("  "):
            assert fragment.strip() in text, (process.key, fragment)
    dialog.close()


def test_tooltips_are_escaped_and_wrapped():
    from pdi.ui.image_view import rich_tip

    assert rich_tip("") == ""
    assert rich_tip("a < b") == "<qt>a &lt; b</qt>"
    assert "<br>" in rich_tip("linha 1\nlinha 2")


def test_accessory_rows_are_escaped(app):
    from pdi.ui.accessory_panel import rows_html

    html_text = rows_html([("a < b", "1 > 0")], 9.0)
    assert "a &lt; b" in html_text and "1 &gt; 0" in html_text


def test_group_titles_do_not_change_the_selected_process(window):
    window.open_image(GRAY)
    window.select_process("median")
    settle(window)
    header = window.process_list.topLevelItem(2)
    assert header.data(0, window.process_list.KEY_ROLE) is None
    window.process_list.setCurrentItem(header)
    pump(30)
    assert window._process.key == "median" and window.current_outputs()
    QTest.keyClick(window.process_list, Qt.Key.Key_Down)
    pump(30)
    settle(window)
    assert window._process.key == "gaussian"      # do título, a seta vai ao primeiro item do grupo

    window.select_process("sobel")                # último item do grupo de filtragem espacial
    settle(window)
    QTest.keyClick(window.process_list, Qt.Key.Key_Down)
    pump(30)
    settle(window)
    assert window._process.key == "gauss_lp"
    QTest.keyClick(window.process_list, Qt.Key.Key_Up)
    pump(30)
    settle(window)
    assert window._process.key == "sobel"
