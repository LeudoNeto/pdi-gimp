import numpy as np
import pytest

from pdi import processes as P
from pdi.core import frequency

ALL = P.PROCESSES
IDS = [process.key for process in ALL]

EXPECTED_KEYS = [
    "rgb", "hsv",
    "threshold", "log", "power", "equalize", "slicing",
    "gaussian", "median", "minimum", "maximum", "unsharp", "laplacian", "sobel",
    "gauss_lp", "gauss_hp", "butter_lp", "butter_hp",
    "adaptive_median", "gaussian_noise", "impulse_noise",
]


def run(process, img, **overrides):
    values = process.defaults()
    values.update(overrides)
    values = P.clamp_values(process, values, img.shape)
    return process.run(img, values), values


def check_result(result, img):
    assert result.outputs, "o processo deve produzir ao menos uma imagem"
    for output in result.outputs:
        assert isinstance(output.title, str) and output.title
        assert output.image.dtype == np.uint8
        assert output.image.shape[:2] == img.shape[:2]
        assert output.image.ndim in (2, 3)
    for extra in result.extras:
        if isinstance(extra, P.ImageExtra):
            assert extra.image.dtype == np.uint8 and extra.image.ndim in (2, 3)
        elif isinstance(extra, P.CurveExtra):
            assert len(extra.x) == len(extra.y) > 1
            assert np.isfinite(extra.y).all()
        elif isinstance(extra, P.KernelExtra):
            assert extra.kernel.ndim == 2 and np.isfinite(extra.kernel).all()
        else:
            pytest.fail(f"tipo de dado acessório desconhecido: {type(extra)}")
    for label, value in result.metrics:
        assert isinstance(label, str) and isinstance(value, str)
        assert "nan" not in value.lower()


# --------------------------------------------------------------------------- #
# Estrutura do catálogo
# --------------------------------------------------------------------------- #

def test_catalog_lists_every_required_process_in_order():
    assert IDS == EXPECTED_KEYS
    assert len(set(IDS)) == len(IDS)
    assert [group for group, _ in P.by_group()] == P.GROUPS
    assert sum(len(items) for _, items in P.by_group()) == len(ALL)


def test_irrelevant_operations_are_disabled_per_image_type():
    only_color = {p.key for p in ALL if p.modes == P.ONLY_COLOR}
    only_gray = {p.key for p in ALL if p.modes == P.ONLY_GRAY}
    assert only_color == {"rgb", "hsv"}
    assert only_gray == {"threshold", "equalize", "slicing"}
    for process in ALL:
        for mode in (P.GRAY, P.COLOR):
            assert bool(process.unavailable_reason(mode)) == (not process.accepts(mode))


@pytest.mark.parametrize("process", ALL, ids=IDS)
def test_metadata_is_complete(process):
    assert process.name and process.group in P.GROUPS
    assert process.formula and process.effect and process.slug
    assert len(process.help_html) > 200
    keys = [param.key for param in process.params]
    assert len(set(keys)) == len(keys)
    for param in process.params:
        assert param.label and param.kind in {"int", "float", "odd", "choice", "bool", "seed"}
        if param.kind == "choice":
            assert param.default in [value for value, _ in param.choices]
        if param.kind in ("int", "float", "odd", "seed"):
            assert param.minimum <= param.default <= param.maximum
        if param.kind == "odd":
            assert param.default % 2 == 1 and param.minimum == 3


def test_parameters_required_by_the_specification():
    def keys(name):
        return {param.key for param in P.BY_KEY[name].params}

    assert "k" in keys("threshold")
    assert "c" in keys("log")
    assert {"c", "gamma"} <= keys("power")
    assert {"a", "b", "background"} <= keys("slicing")
    assert {"sigma", "size"} <= keys("gaussian")
    assert "gain" in keys("unsharp")
    assert "d0" in keys("gauss_lp") and "d0" in keys("gauss_hp")
    assert {"d0", "order"} <= keys("butter_lp") and {"d0", "order"} <= keys("butter_hp")
    assert "size" in keys("adaptive_median")
    assert {"sigma", "mean", "gain"} <= keys("gaussian_noise")
    assert {"kind", "ps", "pp"} <= keys("impulse_noise")


def test_every_spatial_filter_lets_the_window_size_change():
    spatial_keys = [p.key for p in ALL if p.group == P.GROUP_SPATIAL] + ["adaptive_median"]
    assert len(spatial_keys) == 8
    for key in spatial_keys:
        windows = [param for param in P.BY_KEY[key].params if param.kind == "odd"]
        assert len(windows) == 1, key
        assert windows[0].maximum >= 15


# --------------------------------------------------------------------------- #
# Execução
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("process", ALL, ids=IDS)
def test_runs_with_default_parameters(process, gray, color):
    ran = 0
    for img in (gray, color):
        if not process.accepts(P.image_mode(img)):
            continue
        result, values = run(process, img)
        check_result(result, img)
        assert process.describe(values).startswith(process.name)
        ran += 1
    assert ran >= 1


@pytest.mark.parametrize("process", ALL, ids=IDS)
def test_runs_at_parameter_limits_and_with_every_option(process, gray, color):
    for img in (gray, color):
        if not process.accepts(P.image_mode(img)):
            continue
        for param in process.params:
            if param.kind == "choice":
                candidates = [value for value, _ in param.choices]
            elif param.kind == "bool":
                candidates = [True, False]
            else:
                low, high, _ = P.resolve_limits(param, process.defaults(), img.shape)
                candidates = [low, high]
            for candidate in candidates:
                result, _ = run(process, img, **{param.key: candidate})
                check_result(result, img)


def test_output_count_and_kind(gray, color):
    assert len(run(P.BY_KEY["rgb"], color)[0].outputs) == 3
    assert len(run(P.BY_KEY["hsv"], color)[0].outputs) == 3
    assert len(run(P.BY_KEY["laplacian"], gray)[0].outputs) == 2
    for key in ("rgb", "hsv"):
        assert all(o.image.ndim == 2 for o in run(P.BY_KEY[key], color)[0].outputs)
    for process in ALL:
        if process.key in ("rgb", "hsv") or not process.accepts(P.COLOR):
            continue
        outputs = run(process, color)[0].outputs
        assert outputs[0].image.shape == color.shape, process.key


def test_decomposition_suffixes_are_unique(color):
    for key in ("rgb", "hsv", "laplacian"):
        suffixes = [o.suffix for o in run(P.BY_KEY[key], color)[0].outputs]
        assert all(suffixes) and len(set(suffixes)) == len(suffixes)


def test_laplacian_outputs(gray):
    result, _ = run(P.BY_KEY["laplacian"], gray)
    titles = [o.title for o in result.outputs]
    assert titles == ["Imagem realçada", "Laplaciano ajustado"]
    adjusted = result.outputs[1].image
    assert adjusted.min() == 0 and adjusted.max() == 255


def test_equalization_reports_transformation_curve(gray):
    result, _ = run(P.BY_KEY["equalize"], gray)
    curves = [e for e in result.extras if isinstance(e, P.CurveExtra)]
    assert len(curves) == 1 and curves[0].y[-1] == 255


def test_threshold_and_slicing_mark_the_input_histogram(gray):
    result, _ = run(P.BY_KEY["threshold"], gray, k=90)
    assert result.marks == [(90, "k")]
    result, _ = run(P.BY_KEY["slicing"], gray, a=60, b=140)
    assert result.band == (60, 140)


def test_frequency_extras(gray):
    result, _ = run(P.BY_KEY["butter_lp"], gray, d0=12.0, order=3)
    titles = [e.title for e in result.extras]
    assert titles == ["Espectro da entrada", "Filtro H(u, v)", "Espectro da saída", "Perfil radial de H"]
    profile = result.extras[3]
    assert profile.markers == ((12.0, "D0"),)
    assert profile.y[12] == pytest.approx(0.5)


def test_highpass_output_adjustment(gray):
    clipped, _ = run(P.BY_KEY["gauss_hp"], gray, output="clip")
    scaled, _ = run(P.BY_KEY["gauss_hp"], gray, output="rescale")
    assert clipped.outputs[0].image.min() == 0
    assert scaled.outputs[0].image.min() == 0 and scaled.outputs[0].image.max() == 255
    assert scaled.outputs[0].image.mean() > clipped.outputs[0].image.mean()


def test_noise_type_selects_salt_or_pepper(gray):
    process = P.BY_KEY["impulse_noise"]
    salted, _ = run(process, gray, kind="salt", ps=0.3, pp=0.3)
    peppered, _ = run(process, gray, kind="pepper", ps=0.3, pp=0.3)
    assert np.all(salted.outputs[0].image >= gray)
    assert np.all(peppered.outputs[0].image <= gray)
    assert dict(salted.metrics)["Pixels com pimenta (medido)"] == "0,00 %"
    assert dict(peppered.metrics)["Pixels com sal (medido)"] == "0,00 %"


def test_noise_is_stable_for_a_fixed_seed(gray):
    for key in ("gaussian_noise", "impulse_noise"):
        process = P.BY_KEY[key]
        first = run(process, gray, seed=10)[0].outputs[0].image
        assert np.array_equal(first, run(process, gray, seed=10)[0].outputs[0].image)
        assert not np.array_equal(first, run(process, gray, seed=11)[0].outputs[0].image)


# --------------------------------------------------------------------------- #
# Regras de ajuste e limites dinâmicos
# --------------------------------------------------------------------------- #

def test_slicing_keeps_limits_ordered():
    adjust = P.BY_KEY["slicing"].adjust
    assert adjust({"a": 200, "b": 180}, "a") == {"b": 200}
    assert adjust({"a": 200, "b": 150}, "b") == {"a": 150}
    assert adjust({"a": 10, "b": 20}, "a") == {}


def test_impulse_probabilities_never_exceed_one():
    adjust = P.BY_KEY["impulse_noise"].adjust
    assert adjust({"kind": "both", "ps": 0.7, "pp": 0.6}, "ps") == {"pp": 0.3}
    assert adjust({"kind": "both", "ps": 0.7, "pp": 0.6}, "pp") == {"ps": 0.4}
    assert adjust({"kind": "salt", "ps": 0.7, "pp": 0.6}, "ps") == {}
    assert adjust({"kind": "both", "ps": 0.4, "pp": 0.6}, "ps") == {}


def test_log_gain_follows_scale_and_base():
    process = P.BY_KEY["log"]
    assert process.adjust({"c": 1.0, "scale": "full", "base": "e"}, "scale") == {"c": 45.99}
    assert process.adjust({"c": 1.0, "scale": "unit", "base": "e"}, "scale") == {"c": 1.44}
    assert process.adjust({"c": 1.0, "scale": "unit", "base": "2"}, "base") == {"c": 1.0}
    assert process.adjust({"c": 9.0, "scale": "full", "base": "e"}, "c") == {}
    gain = next(param for param in process.params if param.key == "c")
    assert P.resolve_limits(gain, {"scale": "unit"}, (10, 10))[1] == 10.0
    assert P.resolve_limits(gain, {"scale": "full"}, (10, 10))[1] == 300.0


@pytest.mark.parametrize("scale", ["full", "unit"])
@pytest.mark.parametrize("base", ["e", "10", "2"])
def test_log_default_gain_uses_the_full_range(gray, scale, base):
    process = P.BY_KEY["log"]
    values = {"c": 1.0, "scale": scale, "base": base}
    values.update(process.adjust(values, "scale"))
    result = process.run(gray, values)
    curve = result.extras[0]
    assert curve.y[0] == 0 and curve.y[-1] == 255


def test_cutoff_limit_depends_on_image_and_padding():
    cutoff = next(param for param in P.BY_KEY["gauss_lp"].params if param.key == "d0")
    low, high, _ = P.resolve_limits(cutoff, {"pad": True}, (100, 200))
    assert low == 1.0 and high == int(frequency.max_cutoff((200, 400)))
    assert P.resolve_limits(cutoff, {"pad": False}, (100, 200))[1] == int(frequency.max_cutoff((100, 200)))


def test_clamp_values_fixes_out_of_range_and_even_windows():
    process = P.BY_KEY["gauss_lp"]
    values = P.clamp_values(process, {"d0": 5000.0, "pad": True}, (16, 16))
    assert values["d0"] == int(frequency.max_cutoff((32, 32)))
    median = P.BY_KEY["median"]
    assert P.clamp_values(median, {"size": 4, "border": "zero"}, (9, 9))["size"] == 5
    assert P.clamp_values(median, {"size": 99, "border": "zero"}, (9, 9))["size"] == 31
    assert P.clamp_values(median, {"size": 1, "border": "zero"}, (9, 9))["size"] == 3


def test_descriptions_mention_parameters():
    assert P.BY_KEY["median"].describe({"size": 5, "border": "zero"}) == "Filtro de mediana (5 × 5)"
    assert P.BY_KEY["threshold"].describe({"k": 90}) == "Limiarização (k = 90)"
    assert P.BY_KEY["equalize"].describe({"min_to_zero": False}) == "Equalização de histograma (fórmula do livro)"
    assert P.BY_KEY["equalize"].describe({"min_to_zero": True}) == "Equalização de histograma (menor nível → 0)"
    text = P.BY_KEY["butter_lp"].describe({"d0": 30.0, "order": 2, "pad": True})
    assert text == "Passa-baixa de Butterworth (D0 = 30, n = 2)"
    noise_text = P.BY_KEY["impulse_noise"].describe({"kind": "both", "ps": 0.05, "pp": 0.1, "seed": 1})
    assert noise_text == "Ruído sal, pimenta e sal e pimenta (Ps = 0,05; Pp = 0,1)"


def test_number_formatting():
    assert P.fmt(1.5) == "1,50"
    assert P.fmt_compact(30.0) == "30" and P.fmt_compact(1.25) == "1,25" and P.fmt_compact(0.5, 3) == "0,5"
    assert P.fmt_int(262144) == "262.144"
    assert P.pct(0.0512) == "5,12 %"
    assert P.window_text(7) == "7 × 7"
