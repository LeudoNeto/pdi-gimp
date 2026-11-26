import math

import numpy as np
import pytest

from pdi.core import metrics, noise


# --------------------------------------------------------------------------- #
# Ruído gaussiano
# --------------------------------------------------------------------------- #

def test_gaussian_noise_is_reproducible(gray):
    first, _ = noise.gaussian_noise(gray, 0, 20, 1, seed=42)
    again, _ = noise.gaussian_noise(gray, 0, 20, 1, seed=42)
    other, _ = noise.gaussian_noise(gray, 0, 20, 1, seed=43)
    assert np.array_equal(first, again)
    assert not np.array_equal(first, other)


def test_gaussian_noise_statistics():
    img = np.full((300, 300), 128, dtype=np.uint8)
    noisy, sample = noise.gaussian_noise(img, mean=5.0, sigma=12.0, gain=1.0, seed=1)
    assert sample.mean() == pytest.approx(5.0, abs=0.2)
    assert sample.std() == pytest.approx(12.0, abs=0.2)
    difference = noisy.astype(float) - 128
    assert difference.mean() == pytest.approx(5.0, abs=0.2)
    assert difference.std() == pytest.approx(12.0, abs=0.2)


def test_gaussian_noise_gain_scales_noise():
    img = np.full((200, 200), 128, dtype=np.uint8)
    _, base = noise.gaussian_noise(img, 2.0, 10.0, 1.0, seed=9)
    _, doubled = noise.gaussian_noise(img, 2.0, 10.0, 2.0, seed=9)
    assert np.allclose(doubled, 2.0 * base)
    _, none = noise.gaussian_noise(img, 2.0, 10.0, 0.0, seed=9)
    assert not none.any()


def test_gaussian_noise_output_is_clipped_sum(gray):
    noisy, sample = noise.gaussian_noise(gray, 0, 60, 1, seed=4)
    expected = np.clip(np.rint(gray + sample), 0, 255).astype(np.uint8)
    assert noisy.dtype == np.uint8 and np.array_equal(noisy, expected)
    assert noisy.min() == 0 and noisy.max() == 255


def test_gaussian_noise_zero_sigma_is_identity(gray, color):
    assert np.array_equal(noise.gaussian_noise(gray, 0, 0, 1, seed=1)[0], gray)
    assert np.array_equal(noise.gaussian_noise(color, 0, 0, 1, seed=1)[0], color)


def test_gaussian_noise_color_channels_are_independent(color):
    _, sample = noise.gaussian_noise(color, 0, 20, 1, seed=8)
    assert sample.shape == color.shape
    assert not np.allclose(sample[..., 0], sample[..., 1])


# --------------------------------------------------------------------------- #
# Ruído impulsivo
# --------------------------------------------------------------------------- #

def test_impulse_noise_fractions():
    img = np.full((400, 400), 128, dtype=np.uint8)
    noisy, salt, pepper = noise.impulse_noise(img, 0.08, 0.03, seed=2)
    assert salt.mean() == pytest.approx(0.08, abs=0.004)
    assert pepper.mean() == pytest.approx(0.03, abs=0.004)
    assert not (salt & pepper).any()
    assert np.all(noisy[salt] == 255) and np.all(noisy[pepper] == 0)
    assert np.all(noisy[~(salt | pepper)] == 128)


def test_salt_only_and_pepper_only(gray):
    salted, salt, pepper = noise.impulse_noise(gray, 0.2, 0.0, seed=3)
    assert not pepper.any() and salt.any()
    assert np.all(salted >= gray)
    peppered, salt, pepper = noise.impulse_noise(gray, 0.0, 0.2, seed=3)
    assert not salt.any() and pepper.any()
    assert np.all(peppered <= gray)


def test_impulse_noise_extremes(gray):
    assert np.array_equal(noise.impulse_noise(gray, 0.0, 0.0, seed=1)[0], gray)
    assert np.all(noise.impulse_noise(gray, 1.0, 0.0, seed=1)[0] == 255)
    assert np.all(noise.impulse_noise(gray, 0.0, 1.0, seed=1)[0] == 0)


def test_impulse_noise_is_reproducible_and_keeps_input(gray):
    before = gray.copy()
    first = noise.impulse_noise(gray, 0.1, 0.1, seed=5)[0]
    assert np.array_equal(first, noise.impulse_noise(gray, 0.1, 0.1, seed=5)[0])
    assert not np.array_equal(first, noise.impulse_noise(gray, 0.1, 0.1, seed=6)[0])
    assert np.array_equal(gray, before)


def test_impulse_noise_color_hits_whole_pixel(color):
    noisy, salt, pepper = noise.impulse_noise(color, 0.1, 0.1, seed=7)
    assert salt.shape == color.shape[:2]
    assert np.all(noisy[salt] == 255) and np.all(noisy[pepper] == 0)
    clean = ~(salt | pepper)
    assert np.array_equal(noisy[clean], color[clean])


# --------------------------------------------------------------------------- #
# Métricas
# --------------------------------------------------------------------------- #

def test_histogram_gray(gray):
    hist = metrics.histogram(gray)
    assert hist.shape == (256,) and hist.sum() == gray.size
    for level in (0, 60, 128, 255):
        assert hist[level] == np.count_nonzero(gray == level)


def test_histogram_color(color):
    hist = metrics.histogram(color)
    assert hist.shape == (3, 256)
    assert hist.sum(axis=1).tolist() == [color.shape[0] * color.shape[1]] * 3
    assert hist[2, 100] == np.count_nonzero(color[..., 2] == 100)


def test_describe_matches_numpy(gray, color):
    for img in (gray, color):
        report = metrics.describe(img)
        assert (report.height, report.width) == img.shape[:2]
        assert report.is_color == (img.ndim == 3)
        assert report.minimum == img.min() and report.maximum == img.max()
        assert report.mean == pytest.approx(img.mean())
        assert report.std == pytest.approx(img.std())


def test_entropy_limits():
    uniform = np.repeat(np.arange(256, dtype=np.uint8), 4).reshape(32, 32)
    assert metrics.describe(uniform).entropy == pytest.approx(8.0)
    assert metrics.describe(np.full((8, 8), 9, dtype=np.uint8)).entropy == 0.0
    two_levels = np.array([[0, 255], [255, 0]], dtype=np.uint8)
    assert metrics.describe(two_levels).entropy == pytest.approx(1.0)


def test_mse_and_psnr():
    a = np.zeros((4, 4), dtype=np.uint8)
    b = np.full((4, 4), 10, dtype=np.uint8)
    assert metrics.mse(a, b) == pytest.approx(100.0)
    assert metrics.psnr(100.0) == pytest.approx(10 * math.log10(255 ** 2 / 100.0))
    assert metrics.psnr(0.0) == math.inf
    assert metrics.compare(a, a) == (0.0, math.inf)
    assert metrics.compare(a, np.zeros((4, 5), dtype=np.uint8)) is None
    # A subtração não pode sofrer estouro de uint8.
    assert metrics.mse(np.full((2, 2), 250, np.uint8), np.full((2, 2), 5, np.uint8)) == pytest.approx(245.0 ** 2)


def test_otsu_separates_two_modes(rng):
    dark = rng.normal(60, 10, size=5000)
    bright = rng.normal(180, 12, size=5000)
    img = np.clip(np.concatenate([dark, bright]), 0, 255).astype(np.uint8).reshape(100, 100)
    k = metrics.otsu_threshold(metrics.histogram(img))
    assert 100 <= k <= 140


def test_otsu_matches_opencv(gray, rng):
    cv2 = pytest.importorskip("cv2")
    samples = [gray, rng.integers(0, 256, size=(64, 64), dtype=np.uint8)]
    for img in samples:
        reference, _ = cv2.threshold(np.ascontiguousarray(img), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        assert abs(metrics.otsu_threshold(metrics.histogram(img)) - reference) <= 1


def test_otsu_degenerate_histogram():
    assert metrics.otsu_threshold(np.zeros(256, dtype=np.int64)) == 0
    constant = np.zeros(256, dtype=np.int64)
    constant[77] = 100
    assert metrics.otsu_threshold(constant) == 0
