import math

import numpy as np
import pytest

from pdi.core import intensity


# --------------------------------------------------------------------------- #
# Limiarização
# --------------------------------------------------------------------------- #

def test_threshold_is_binary_and_strict(gray):
    out = intensity.threshold(gray, 100)
    assert set(np.unique(out).tolist()) <= {0, 255}
    assert np.array_equal(out == 255, gray > 100)


def test_threshold_extremes(gray):
    assert not intensity.threshold(gray, 255).any()
    assert np.array_equal(intensity.threshold(gray, 0) == 255, gray > 0)


# --------------------------------------------------------------------------- #
# Logarítmica
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("base", ["e", "10", "2"])
@pytest.mark.parametrize("normalized", [False, True])
def test_log_full_scale_gain_maps_extremes(base, normalized):
    c = intensity.log_full_scale_gain(base, normalized)
    lut = intensity.log_lut(c, base, normalized)
    assert lut[0] == 0 and lut[255] == 255
    assert np.all(np.diff(lut.astype(int)) >= 0)


def test_log_full_scale_gain_values():
    assert intensity.log_full_scale_gain("e", False) == pytest.approx(255 / math.log(256))
    assert intensity.log_full_scale_gain("10", False) == pytest.approx(255 / math.log10(256))
    assert intensity.log_full_scale_gain("2", False) == pytest.approx(255 / 8)
    assert intensity.log_full_scale_gain("e", True) == pytest.approx(1 / math.log(2))
    assert intensity.log_full_scale_gain("2", True) == pytest.approx(1.0)


def test_log_lut_formula():
    lut = intensity.log_lut(30.0, "e", False)
    for r in (0, 1, 17, 128, 255):
        assert lut[r] == min(255, round(30.0 * math.log(1 + r)))
    lut10 = intensity.log_lut(100.0, "10", False)
    assert lut10[9] == 100 and lut10[99] == 200


def test_log_normalized_formula():
    lut = intensity.log_lut(1.0, "e", True)
    for r in (0, 64, 128, 255):
        assert lut[r] == round(math.log(1 + r / 255) * 255)
    assert lut[255] == 177  # ln(2) * 255


def test_log_brightens_dark_tones():
    lut = intensity.log_lut(intensity.log_full_scale_gain(), "e", False)
    levels = np.arange(256)
    assert np.all(lut[1:255] > levels[1:255])


def test_log_transform_applies_to_color(color):
    out = intensity.log_transform(color, 40.0)
    assert out.shape == color.shape and out.dtype == np.uint8
    assert np.array_equal(out[..., 1], intensity.log_transform(color[..., 1], 40.0))


# --------------------------------------------------------------------------- #
# Potência (gama)
# --------------------------------------------------------------------------- #

def test_power_identity():
    assert np.array_equal(intensity.power_lut(1.0, 1.0), np.arange(256))


@pytest.mark.parametrize("gamma", [0.04, 0.3, 0.5, 2.0, 5.0, 25.0])
def test_power_keeps_extremes_and_is_monotonic(gamma):
    lut = intensity.power_lut(1.0, gamma)
    assert lut[0] == 0 and lut[255] == 255
    assert np.all(np.diff(lut.astype(int)) >= 0)


def test_power_gamma_direction():
    levels = np.arange(256)
    assert np.all(intensity.power_lut(1.0, 0.5)[1:250] > levels[1:250])   # gama < 1 clareia
    assert np.all(intensity.power_lut(1.0, 2.0)[1:250] < levels[1:250])   # gama > 1 escurece


def test_power_formula_and_gain():
    lut = intensity.power_lut(1.0, 2.2)
    for r in (0, 30, 128, 200, 255):
        assert lut[r] == round(((r / 255) ** 2.2) * 255)
    half = intensity.power_lut(0.5, 1.0)
    assert half[255] == 128 and half[100] == 50
    assert intensity.power_lut(2.0, 1.0)[200] == 255  # satura


# --------------------------------------------------------------------------- #
# Equalização de histograma
# --------------------------------------------------------------------------- #

def test_equalization_lut_is_scaled_cdf(gray):
    hist = np.bincount(gray.ravel(), minlength=256)
    expected = np.rint(255 * np.cumsum(hist) / gray.size).astype(np.uint8)
    assert np.array_equal(intensity.equalization_lut(gray), expected)


def test_equalization_textbook_example():
    """Exemplo 3.5 de Gonzalez & Woods (imagem de 3 bits, 64 x 64) reescalado para 8 bits.

    Com L = 8, os níveis equalizados do livro são 1, 3, 5, 6, 6, 7, 7, 7. A mesma
    CDF aplicada a 8 bits deve produzir round(255 * cdf).
    """
    counts = [790, 1023, 850, 656, 329, 245, 122, 81]
    pixels = np.repeat(np.arange(8, dtype=np.uint8), counts)
    cdf = np.cumsum(counts) / 4096
    assert np.rint(7 * cdf).astype(int).tolist() == [1, 3, 5, 6, 6, 7, 7, 7]
    lut = intensity.equalization_lut(pixels.reshape(64, 64))
    assert lut[:8].tolist() == np.rint(255 * cdf).astype(int).tolist()


def test_equalize_spreads_low_contrast_image(rng):
    low_contrast = rng.integers(100, 140, size=(64, 64), dtype=np.uint8)
    out = intensity.equalize(low_contrast)
    assert out.max() == 255
    assert out.std() > 3 * low_contrast.std()
    assert int(out.max()) - int(out.min()) > 200


def test_equalize_preserves_order(gray):
    out = intensity.equalize(gray)
    order = np.argsort(gray.ravel(), kind="stable")
    assert np.all(np.diff(out.ravel()[order].astype(int)) >= 0)


def test_equalize_is_idempotent(gray):
    once = intensity.equalize(gray)
    assert np.array_equal(intensity.equalize(once), once)


def test_equalize_constant_image():
    img = np.full((8, 8), 77, dtype=np.uint8)
    assert np.all(intensity.equalize(img) == 255)
    assert np.all(intensity.equalize(img, min_to_zero=True) == 0)


def test_equalize_min_to_zero_keeps_a_dominant_black_background():
    img = np.zeros((40, 40), dtype=np.uint8)
    img[10:30, 10:30] = np.arange(100, 200, 0.25).astype(np.uint8).reshape(20, 20)   # objeto sobre fundo preto
    book = intensity.equalize(img)
    variant = intensity.equalize(img, min_to_zero=True)
    background = img == 0
    assert np.all(book[background] == round(255 * background.mean()))    # fundo vira cinza (fórmula do livro)
    assert np.all(variant[background] == 0)                               # fundo continua preto
    assert variant.max() == 255 and book.max() == 255


def test_equalize_min_to_zero_matches_opencv(gray, random_gray, rng):
    cv2 = pytest.importorskip("cv2")
    dark = np.clip(rng.normal(40, 15, size=(64, 64)), 0, 255).astype(np.uint8)
    for img in (gray, random_gray, dark, np.full((5, 5), 9, np.uint8)):
        expected = cv2.equalizeHist(np.ascontiguousarray(img))
        diff = np.abs(intensity.equalize(img, min_to_zero=True).astype(int) - expected.astype(int))
        if img.min() == img.max():
            continue                     # o OpenCV mantém a imagem constante; aqui ela vai a 0
        assert diff.max() <= 1 and np.mean(diff == 0) > 0.99


# --------------------------------------------------------------------------- #
# Fatiamento por intensidade
# --------------------------------------------------------------------------- #

def test_slicing_background_zero(gray):
    out = intensity.intensity_slice(gray, 90, 150, preserve_background=False)
    inside = (gray >= 90) & (gray <= 150)
    assert np.all(out[inside] == 255)
    assert np.all(out[~inside] == 0)


def test_slicing_background_preserved(gray):
    out = intensity.intensity_slice(gray, 90, 150, preserve_background=True)
    inside = (gray >= 90) & (gray <= 150)
    assert np.all(out[inside] == 255)
    assert np.array_equal(out[~inside], gray[~inside])


def test_slicing_custom_highlight_and_inclusive_limits():
    lut = intensity.slicing_lut(10, 20, preserve_background=True, highlight=200)
    assert lut[9] == 9 and lut[10] == 200 and lut[20] == 200 and lut[21] == 21


def test_slicing_swaps_inverted_limits():
    assert np.array_equal(
        intensity.slicing_lut(150, 90, False), intensity.slicing_lut(90, 150, False)
    )
