import math

import numpy as np
import pytest

from pdi.core import frequency as freq


def all_pass(shape):
    return np.ones(shape)


# --------------------------------------------------------------------------- #
# Funções de transferência
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("shape", [(8, 8), (9, 7), (16, 10), (5, 12)])
def test_distance_grid_is_centered(shape):
    distance = freq.distance_grid(shape)
    center = (shape[0] // 2, shape[1] // 2)
    assert distance.shape == shape
    assert distance[center] == 0.0
    assert np.unravel_index(distance.argmin(), shape) == center
    assert distance[center[0], center[1] + 3] == pytest.approx(3.0)
    assert distance[center[0] - 2, center[1] - 2] == pytest.approx(math.sqrt(8))


def test_center_matches_dc_after_fftshift():
    """O centro usado para D(u, v) é onde o fftshift coloca a frequência zero."""
    for shape in [(8, 8), (9, 7), (6, 11)]:
        constant = np.ones(shape)
        spectrum = np.abs(np.fft.fftshift(np.fft.fft2(constant)))
        peak = np.unravel_index(spectrum.argmax(), shape)
        assert peak == (shape[0] // 2, shape[1] // 2)


def test_gaussian_lowpass_values():
    transfer = freq.gaussian_lowpass((64, 64), 10.0)
    assert transfer[32, 32] == 1.0
    assert transfer[32, 42] == pytest.approx(math.exp(-0.5))        # D = D0
    assert transfer[32, 52] == pytest.approx(math.exp(-2.0))        # D = 2 D0
    assert transfer.max() == 1.0 and transfer.min() > 0.0


@pytest.mark.parametrize("order", [1, 2, 5])
def test_butterworth_lowpass_values(order):
    transfer = freq.butterworth_lowpass((64, 64), 10.0, order)
    assert transfer[32, 32] == 1.0
    assert transfer[32, 42] == pytest.approx(0.5)                   # D = D0, qualquer ordem
    assert transfer[32, 52] == pytest.approx(1.0 / (1.0 + 2.0 ** (2 * order)))


def test_butterworth_order_controls_sharpness():
    low = freq.butterworth_lowpass((128, 128), 20.0, 1)
    high = freq.butterworth_lowpass((128, 128), 20.0, 8)
    assert high[64, 64 + 10] > low[64, 64 + 10]     # dentro da banda passante: mais plano
    assert high[64, 64 + 40] < low[64, 64 + 40]     # fora: atenua mais


def test_highpass_is_complement():
    shape = (40, 48)
    assert np.allclose(freq.gaussian_highpass(shape, 12.0), 1.0 - freq.gaussian_lowpass(shape, 12.0))
    assert np.allclose(
        freq.butterworth_highpass(shape, 12.0, 3), 1.0 - freq.butterworth_lowpass(shape, 12.0, 3)
    )
    assert freq.gaussian_highpass(shape, 12.0)[20, 24] == 0.0
    assert freq.butterworth_highpass(shape, 12.0, 3)[20, 24] == 0.0


def test_butterworth_highpass_closed_form():
    shape = (64, 64)
    distance = freq.distance_grid(shape)
    with np.errstate(divide="ignore"):
        expected = 1.0 / (1.0 + (15.0 / distance) ** 4)
    assert np.allclose(freq.butterworth_highpass(shape, 15.0, 2), expected)


def test_butterworth_extreme_parameters_are_finite():
    transfer = freq.butterworth_lowpass((512, 512), 1.0, 20)
    assert np.isfinite(transfer).all()
    assert transfer[256, 256] == 1.0 and transfer[0, 0] < 1e-50


def test_max_cutoff_and_padded_shape():
    assert freq.padded_shape((30, 40), True) == (60, 80)
    assert freq.padded_shape((30, 40, 3), False) == (30, 40)
    assert freq.max_cutoff((60, 80)) == pytest.approx(50.0)


# --------------------------------------------------------------------------- #
# Filtragem
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("pad", [True, False])
def test_all_pass_returns_original(gray, color, pad):
    for img in (gray, color):
        result = freq.filter_frequency(img, all_pass, pad)
        assert result.filtered.shape == img.shape
        assert np.allclose(result.filtered, img, atol=1e-8)
        assert result.power_kept == pytest.approx(1.0)


@pytest.mark.parametrize("pad", [True, False])
def test_lowpass_plus_highpass_is_original(gray, pad):
    low = freq.filter_frequency(gray, lambda s: freq.gaussian_lowpass(s, 9.0), pad)
    high = freq.filter_frequency(gray, lambda s: freq.gaussian_highpass(s, 9.0), pad)
    assert np.allclose(low.filtered + high.filtered, gray, atol=1e-8)
    assert low.power_kept + high.power_kept <= 1.0 + 1e-9


def test_lowpass_keeps_mean_and_highpass_removes_it(gray):
    low = freq.filter_frequency(gray, lambda s: freq.butterworth_lowpass(s, 8.0, 2), pad=False)
    high = freq.filter_frequency(gray, lambda s: freq.butterworth_highpass(s, 8.0, 2), pad=False)
    assert low.filtered.mean() == pytest.approx(gray.mean())
    assert high.filtered.mean() == pytest.approx(0.0, abs=1e-9)


def test_lowpass_smooths_and_cutoff_is_monotonic(gray):
    errors = []
    for cutoff in (4.0, 10.0, 25.0, 80.0):
        result = freq.filter_frequency(gray, lambda s, c=cutoff: freq.gaussian_lowpass(s, c), pad=False)
        assert result.filtered.var() < gray.astype(float).var()
        errors.append(np.mean((result.filtered - gray) ** 2))
    assert errors == sorted(errors, reverse=True)      # corte maior preserva mais a imagem


def test_power_kept_grows_with_cutoff(gray):
    kept = [
        freq.filter_frequency(gray, lambda s, c=cutoff: freq.butterworth_lowpass(s, c, 2)).power_kept
        for cutoff in (2.0, 8.0, 30.0, 200.0)
    ]
    assert kept == sorted(kept)
    assert 0.0 < kept[0] < kept[-1] <= 1.0


def test_gaussian_lowpass_matches_scipy_fourier_gaussian(rng):
    """Sem preenchimento, H gaussiana com D0 = N / (2 pi sigma) é a gaussiana espacial de desvio sigma."""
    ndimage = pytest.importorskip("scipy.ndimage")
    size, sigma = 64, 2.0
    img = rng.integers(0, 256, size=(size, size), dtype=np.uint8)
    cutoff = size / (2.0 * math.pi * sigma)
    ours = freq.filter_frequency(img, lambda s: freq.gaussian_lowpass(s, cutoff), pad=False).filtered
    reference = np.real(np.fft.ifft2(ndimage.fourier_gaussian(np.fft.fft2(img.astype(float)), sigma)))
    assert np.allclose(ours, reference, atol=1e-8)


def test_padding_avoids_wraparound():
    """Com preenchimento, o lado direito claro não vaza para a borda esquerda escura."""
    img = np.zeros((32, 32), dtype=np.uint8)
    img[:, 24:] = 255
    def lowpass(s):
        return freq.gaussian_lowpass(s, max(s) / 20.0)
    padded = freq.filter_frequency(img, lowpass, pad=True).filtered
    wrapped = freq.filter_frequency(img, lowpass, pad=False).filtered
    assert padded[16, 0] < 1.0
    assert wrapped[16, 0] > 20.0


def test_color_is_filtered_per_channel(color):
    def lowpass(s):
        return freq.gaussian_lowpass(s, 7.0)
    result = freq.filter_frequency(color, lowpass)
    assert result.spectrum_in.shape == (60, 72, 3) and result.spectrum_in.dtype == np.uint8
    for c in range(3):
        single = freq.filter_frequency(color[..., c], lowpass)
        assert np.allclose(result.filtered[..., c], single.filtered)


def test_auxiliary_images(gray):
    result = freq.filter_frequency(gray, lambda s: freq.gaussian_lowpass(s, 6.0))
    assert result.padded_shape == (80, 104)
    assert result.transfer.shape == (80, 104)
    assert result.spectrum_in.shape == (80, 104) and result.spectrum_in.dtype == np.uint8
    assert result.spectrum_in.max() == 255
    assert np.all(result.spectrum_out <= result.spectrum_in)        # |H| <= 1 só atenua
    image = freq.transfer_image(result.transfer)
    assert image[40, 52] == 255 and image[0, 0] == 0
    distance, profile = freq.radial_profile(result.transfer)
    assert profile[0] == 1.0 and distance[6] == 6.0
    assert profile[6] == pytest.approx(math.exp(-0.5))
    assert freq.spectrum_image(gray).shape == gray.shape
