import itertools

import numpy as np
import pytest
from numpy.lib.stride_tricks import sliding_window_view

from pdi.core import noise, spatial
from pdi.core.metrics import mse

BORDERS = ["replicate", "zero", "reflect"]
SCIPY_MODES = {"replicate": "nearest", "zero": "constant", "reflect": "reflect"}


def windows_of(img, size, border):
    """Todas as vizinhanças size x size de uma imagem 2D (referência por força bruta)."""
    pad = size // 2
    padded = np.pad(img, pad, mode=spatial.BORDER_MODES[border])
    view = sliding_window_view(padded, (size, size))
    return view.reshape(img.shape[0], img.shape[1], size * size)


# --------------------------------------------------------------------------- #
# Correlação
# --------------------------------------------------------------------------- #

def test_correlate_identity_kernel(gray):
    kernel = np.zeros((3, 3))
    kernel[1, 1] = 1.0
    assert np.array_equal(spatial.correlate(gray, kernel), gray.astype(float))


def test_correlate_is_correlation_not_convolution():
    img = np.zeros((5, 5), dtype=np.uint8)
    img[2, 2] = 1
    kernel = np.arange(9, dtype=float).reshape(3, 3)
    # A resposta a um impulso na correlação é a máscara rotacionada de 180 graus.
    assert np.array_equal(spatial.correlate(img, kernel)[1:4, 1:4], kernel[::-1, ::-1])


@pytest.mark.parametrize("border", BORDERS)
def test_correlate_matches_scipy(gray, rng, border):
    ndimage = pytest.importorskip("scipy.ndimage")
    kernel = rng.normal(size=(5, 3))
    expected = ndimage.correlate(gray.astype(float), kernel, mode=SCIPY_MODES[border], cval=0.0)
    assert np.allclose(spatial.correlate(gray, kernel, border), expected, atol=1e-9)


@pytest.mark.parametrize("border", BORDERS)
def test_separable_equals_full_kernel(gray, color, rng, border):
    column, row = rng.normal(size=5), rng.normal(size=7)
    for img in (gray, color):
        full = spatial.correlate(img, np.outer(column, row), border)
        assert np.allclose(spatial.correlate_separable(img, column, row, border), full, atol=1e-9)


# --------------------------------------------------------------------------- #
# Média gaussiana
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("size, sigma", [(3, 0.5), (5, 1.0), (9, 2.5), (15, 4.0)])
def test_gaussian_kernel_properties(size, sigma):
    kernel = spatial.gaussian_kernel(size, sigma)
    assert kernel.shape == (size, size)
    assert kernel.sum() == pytest.approx(1.0)
    assert np.allclose(kernel, kernel.T) and np.allclose(kernel, kernel[::-1, ::-1])
    assert kernel.argmax() == (size * size) // 2
    center = size // 2
    assert kernel[center, center + 1] / kernel[center, center] == pytest.approx(np.exp(-1 / (2 * sigma ** 2)))


def test_gaussian_filter_keeps_constant_image():
    img = np.full((12, 15), 93, dtype=np.uint8)
    assert np.allclose(spatial.gaussian_filter(img, 7, 2.0), 93.0)


def test_gaussian_filter_reduces_variance_and_keeps_mean(gray):
    out = spatial.gaussian_filter(gray, 5, 1.5, "reflect")
    assert out.var() < gray.astype(float).var()
    assert out.mean() == pytest.approx(gray.mean(), abs=1.0)


def test_larger_sigma_blurs_more(gray):
    weak = spatial.gaussian_filter(gray, 9, 0.8)
    strong = spatial.gaussian_filter(gray, 9, 3.0)
    assert strong.var() < weak.var()


@pytest.mark.parametrize("size, sigma", [(3, 0.8), (5, 1.0), (9, 2.0)])
def test_gaussian_filter_matches_opencv(gray, color, size, sigma):
    cv2 = pytest.importorskip("cv2")
    for img in (gray, color):
        expected = cv2.GaussianBlur(
            img.astype(np.float64), (size, size), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REPLICATE
        )
        assert np.allclose(spatial.gaussian_filter(img, size, sigma, "replicate"), expected, atol=1e-6)


def test_box_filter_is_window_mean(gray):
    expected = windows_of(gray, 5, "replicate").mean(axis=-1)
    assert np.allclose(spatial.box_filter(gray, 5), expected)
    assert spatial.box_kernel(5).sum() == pytest.approx(1.0)


@pytest.mark.parametrize("size", [0, 1, 2, 4, -3])
def test_invalid_window_size(gray, size):
    with pytest.raises(ValueError):
        spatial.median_filter(gray, size)


# --------------------------------------------------------------------------- #
# Mediana, mínimo e máximo
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("count", range(2, 13))
def test_batcher_network_sorts_every_binary_input(count):
    """Princípio 0-1: uma rede que ordena todas as entradas binárias ordena qualquer entrada."""
    comparators = list(spatial._batcher_comparators(count))
    for bits in itertools.product((0, 1), repeat=count):
        values = list(bits)
        for i, j in comparators:
            if values[i] > values[j]:
                values[i], values[j] = values[j], values[i]
        assert values == sorted(bits)


@pytest.mark.parametrize("border", BORDERS)
@pytest.mark.parametrize("size", [3, 5, 7, 9, 11])
def test_order_filters_match_brute_force(random_gray, size, border):
    windows = windows_of(random_gray, size, border)
    assert np.array_equal(spatial.median_filter(random_gray, size, border), np.median(windows, axis=-1))
    assert np.array_equal(spatial.min_filter(random_gray, size, border), windows.min(axis=-1))
    assert np.array_equal(spatial.max_filter(random_gray, size, border), windows.max(axis=-1))


@pytest.mark.parametrize("size", [13, 15, 21, 31])
def test_median_large_windows(rng, size):
    img = rng.integers(0, 256, size=(24, 20), dtype=np.uint8)
    expected = np.median(windows_of(img, size, "replicate"), axis=-1)
    assert np.array_equal(spatial.median_filter(img, size), expected)


def test_median_processed_in_strips(random_gray, monkeypatch):
    expected = np.median(windows_of(random_gray, 5, "reflect"), axis=-1)
    monkeypatch.setattr(spatial, "_STRIP_PIXELS", 3 * random_gray.shape[1])
    assert np.array_equal(spatial.median_filter(random_gray, 5, "reflect"), expected)


@pytest.mark.parametrize("border", BORDERS)
def test_order_filters_match_scipy(gray, border):
    ndimage = pytest.importorskip("scipy.ndimage")
    mode = SCIPY_MODES[border]
    for size in (3, 7):
        assert np.array_equal(
            spatial.median_filter(gray, size, border), ndimage.median_filter(gray, size=size, mode=mode, cval=0)
        )
        assert np.array_equal(
            spatial.min_filter(gray, size, border), ndimage.minimum_filter(gray, size=size, mode=mode, cval=0)
        )
        assert np.array_equal(
            spatial.max_filter(gray, size, border), ndimage.maximum_filter(gray, size=size, mode=mode, cval=0)
        )


def test_median_matches_opencv(gray, color):
    cv2 = pytest.importorskip("cv2")
    for img in (gray, color):
        for size in (3, 5, 9):
            expected = cv2.medianBlur(np.ascontiguousarray(img), size)
            assert np.array_equal(spatial.median_filter(img, size, "replicate"), expected)


def test_order_filters_on_color_are_per_channel(color):
    for func in (spatial.median_filter, spatial.min_filter, spatial.max_filter):
        out = func(color, 3)
        assert out.shape == color.shape and out.dtype == np.uint8
        for c in range(3):
            assert np.array_equal(out[..., c], func(color[..., c], 3))


def test_order_filters_do_not_modify_input(gray):
    before = gray.copy()
    spatial.median_filter(gray, 3)
    spatial.min_filter(gray, 3)
    spatial.max_filter(gray, 3)
    assert np.array_equal(gray, before)


def test_order_relation_between_filters(gray):
    low = spatial.min_filter(gray, 5)
    mid = spatial.median_filter(gray, 5)
    high = spatial.max_filter(gray, 5)
    assert np.all(low <= mid) and np.all(mid <= high)
    assert np.all(low <= gray) and np.all(gray <= high)


def test_median_removes_isolated_impulses():
    img = np.full((9, 9), 100, dtype=np.uint8)
    img[2, 2], img[6, 5] = 255, 0
    assert np.all(spatial.median_filter(img, 3) == 100)
    assert spatial.max_filter(img, 3)[6, 5] == 100   # máximo elimina pimenta
    assert spatial.min_filter(img, 3)[2, 2] == 100   # mínimo elimina sal


# --------------------------------------------------------------------------- #
# Mediana adaptativa
# --------------------------------------------------------------------------- #

def adaptive_median_reference(img, max_size, border):
    """Transcrição direta, pixel a pixel, do algoritmo do livro."""
    height, width = img.shape
    pad = max_size // 2
    padded = np.pad(img, pad, mode=spatial.BORDER_MODES[border])
    out = np.empty_like(img)
    used = np.empty_like(img)
    for y in range(height):
        for x in range(width):
            size = 3
            while True:
                r = size // 2
                window = padded[y + pad - r:y + pad + r + 1, x + pad - r:x + pad + r + 1]
                z_min, z_med, z_max = int(window.min()), int(np.median(window)), int(window.max())
                z_xy = int(img[y, x])
                if z_min < z_med < z_max:
                    out[y, x] = z_xy if z_min < z_xy < z_max else z_med
                    used[y, x] = size
                    break
                if size + 2 > max_size:
                    out[y, x] = z_med
                    used[y, x] = size
                    break
                size += 2
    return out, used


@pytest.mark.parametrize("border", BORDERS)
@pytest.mark.parametrize("density", [0.05, 0.3, 0.6])
@pytest.mark.parametrize("max_size", [3, 5, 9])
def test_adaptive_median_matches_reference(gray, max_size, density, border):
    noisy, _, _ = noise.impulse_noise(gray, density / 2, density / 2, seed=7)
    expected, expected_used = adaptive_median_reference(noisy, max_size, border)
    out, used = spatial.adaptive_median_filter(noisy, max_size, border)
    assert np.array_equal(out, expected)
    assert np.array_equal(used, expected_used)


def test_adaptive_median_flat_and_binary_regions():
    img = np.zeros((20, 24), dtype=np.uint8)
    img[5:15, 6:18] = 255
    img[9, 11] = 120
    expected, expected_used = adaptive_median_reference(img, 7, "replicate")
    out, used = spatial.adaptive_median_filter(img, 7, "replicate")
    assert np.array_equal(out, expected)
    assert np.array_equal(used, expected_used)


def test_adaptive_median_color_is_per_channel(color):
    noisy, _, _ = noise.impulse_noise(color, 0.1, 0.1, seed=3)
    out, used = spatial.adaptive_median_filter(noisy, 7)
    assert out.shape == color.shape and used.shape == color.shape[:2]
    for c in range(3):
        assert np.array_equal(out[..., c], spatial.adaptive_median_filter(noisy[..., c], 7)[0])


def test_adaptive_median_beats_plain_median_on_heavy_noise(gray):
    noisy, _, _ = noise.impulse_noise(gray, 0.2, 0.2, seed=11)
    adaptive, _ = spatial.adaptive_median_filter(noisy, 7)
    plain = spatial.median_filter(noisy, 7)
    assert mse(adaptive, gray) < mse(plain, gray)
    assert mse(adaptive, gray) < mse(noisy, gray)


def test_adaptive_median_preserves_more_clean_pixels_than_plain_median(gray):
    noisy, salt, pepper = noise.impulse_noise(gray, 0.05, 0.05, seed=5)
    clean = ~(salt | pepper)
    adaptive, _ = spatial.adaptive_median_filter(noisy, 7)
    plain = spatial.median_filter(noisy, 7)
    kept_adaptive = (adaptive[clean] == gray[clean]).mean()
    kept_plain = (plain[clean] == gray[clean]).mean()
    assert kept_adaptive > kept_plain
    assert kept_adaptive > 0.5


def test_adaptive_median_removes_every_isolated_impulse():
    img = np.tile(np.linspace(60, 190, 40).astype(np.uint8), (30, 1))
    noisy = img.copy()
    noisy[5, 7], noisy[12, 20], noisy[20, 33], noisy[25, 3] = 255, 0, 255, 0
    out, _ = spatial.adaptive_median_filter(noisy, 5)
    for y, x in [(5, 7), (12, 20), (20, 33), (25, 3)]:
        assert abs(int(out[y, x]) - int(img[y, x])) <= 4


# --------------------------------------------------------------------------- #
# Máscara de aguçamento
# --------------------------------------------------------------------------- #

def test_unsharp_mask_definition(gray):
    blurred = spatial.gaussian_filter(gray, 5, 1.2)
    sharp, mask = spatial.unsharp_mask(gray, 5, 1.2, 1.7)
    assert np.allclose(mask, gray - blurred)
    assert np.allclose(sharp, gray + 1.7 * (gray - blurred))


def test_unsharp_zero_gain_is_identity(gray):
    sharp, _ = spatial.unsharp_mask(gray, 5, 1.0, 0.0)
    assert np.allclose(sharp, gray)


def test_unsharp_box_blur(gray):
    sharp, mask = spatial.unsharp_mask(gray, 3, 1.0, 1.0, blur="box")
    assert np.allclose(mask, gray - spatial.box_filter(gray, 3))
    assert np.allclose(sharp, gray + mask)


def test_unsharp_increases_edge_contrast():
    img = np.zeros((9, 20), dtype=np.uint8)
    img[:, :10], img[:, 10:] = 80, 160
    sharp, _ = spatial.unsharp_mask(img, 5, 1.0, 1.0)
    assert sharp[4, 9] < 80 and sharp[4, 10] > 160     # sobressinal nos dois lados da borda
    assert sharp[4, 2] == pytest.approx(80) and sharp[4, 17] == pytest.approx(160)


# --------------------------------------------------------------------------- #
# Laplaciano
# --------------------------------------------------------------------------- #

def test_laplacian_classic_kernels():
    assert spatial.laplacian_kernel(3, False).tolist() == [[0, 1, 0], [1, -4, 1], [0, 1, 0]]
    assert spatial.laplacian_kernel(3, True).tolist() == [[1, 1, 1], [1, -8, 1], [1, 1, 1]]


@pytest.mark.parametrize("diagonals", [False, True])
@pytest.mark.parametrize("size", [3, 5, 7, 11])
def test_laplacian_kernel_sums_to_zero(size, diagonals):
    kernel = spatial.laplacian_kernel(size, diagonals)
    assert kernel.sum() == 0
    assert kernel[size // 2, size // 2] < 0


@pytest.mark.parametrize("border", BORDERS)
@pytest.mark.parametrize("diagonals", [False, True])
@pytest.mark.parametrize("size", [3, 5, 9])
def test_laplacian_equals_correlation_with_kernel(gray, color, size, diagonals, border):
    for img in (gray, color):
        expected = spatial.correlate(img, spatial.laplacian_kernel(size, diagonals), border)
        assert np.array_equal(spatial.laplacian(img, size, diagonals, border), expected)


def test_laplacian_matches_opencv(gray):
    cv2 = pytest.importorskip("cv2")
    expected = cv2.Laplacian(gray.astype(np.float64), cv2.CV_64F, ksize=1, borderType=cv2.BORDER_REPLICATE)
    assert np.allclose(spatial.laplacian(gray, 3, False, "replicate"), expected)


def test_laplacian_zero_on_constant_and_ramp():
    flat = np.full((10, 10), 50, dtype=np.uint8)
    assert not spatial.laplacian(flat, 3, True).any()
    ramp = np.tile(np.arange(0, 100, 5, dtype=np.uint8), (10, 1))
    assert not spatial.laplacian(ramp, 3, False)[:, 1:-1].any()   # segunda derivada de uma rampa é zero


def test_laplacian_sharpen_definition(gray):
    lap = spatial.laplacian(gray, 3, False)
    sharp, returned = spatial.laplacian_sharpen(gray, 3, False, 0.6)
    assert np.array_equal(returned, lap)
    assert np.allclose(sharp, gray - 0.6 * lap)


def test_laplacian_sharpen_equals_composite_mask(gray):
    composite = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=float)
    sharp, _ = spatial.laplacian_sharpen(gray, 3, False, 1.0)
    assert np.allclose(sharp, spatial.correlate(gray, composite))


# --------------------------------------------------------------------------- #
# Sobel
# --------------------------------------------------------------------------- #

def test_sobel_classic_kernels():
    vertical, horizontal = spatial.sobel_kernels(3)
    assert vertical.tolist() == [[-1, -2, -1], [0, 0, 0], [1, 2, 1]]
    assert horizontal.tolist() == [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]


def test_sobel_5x5_vectors():
    smooth, derivative = spatial.sobel_kernels_1d(5)
    assert smooth.tolist() == [1, 4, 6, 4, 1]
    assert derivative.tolist() == [-1, -2, 0, 2, 1]


@pytest.mark.parametrize("size", [3, 5, 7])
def test_sobel_matches_opencv(gray, size):
    cv2 = pytest.importorskip("cv2")
    source = gray.astype(np.float64)
    vertical, horizontal = spatial.sobel(gray, size, "replicate")
    assert np.allclose(vertical, cv2.Sobel(source, cv2.CV_64F, 0, 1, ksize=size, borderType=cv2.BORDER_REPLICATE))
    assert np.allclose(horizontal, cv2.Sobel(source, cv2.CV_64F, 1, 0, ksize=size, borderType=cv2.BORDER_REPLICATE))


@pytest.mark.parametrize("size", [3, 5, 9])
def test_sobel_equals_correlation_with_kernels(gray, size):
    k_vertical, k_horizontal = spatial.sobel_kernels(size)
    vertical, horizontal = spatial.sobel(gray, size, "reflect")
    assert np.allclose(vertical, spatial.correlate(gray, k_vertical, "reflect"))
    assert np.allclose(horizontal, spatial.correlate(gray, k_horizontal, "reflect"))


def test_sobel_responds_to_edge_direction():
    step = np.zeros((12, 12), dtype=np.uint8)
    step[:, 6:] = 100                      # borda vertical (variação na horizontal)
    vertical, horizontal = spatial.sobel(step)
    assert not vertical.any()
    assert horizontal[5, 5] == 400 and horizontal[5, 6] == 400
    assert not horizontal[:, :4].any() and not horizontal[:, 8:].any()

    vertical_t, horizontal_t = spatial.sobel(step.T.copy())
    assert not horizontal_t.any() and vertical_t[5, 5] == 400


def test_gradient_magnitude_modes():
    a = np.array([[3.0, -3.0]])
    b = np.array([[4.0, 4.0]])
    assert spatial.gradient_magnitude(a, b).tolist() == [[5.0, 5.0]]
    assert spatial.gradient_magnitude(a, b, "absolute").tolist() == [[7.0, 7.0]]


def test_sobel_zero_on_constant_image():
    flat = np.full((8, 8), 200, dtype=np.uint8)
    vertical, horizontal = spatial.sobel(flat, 5)
    assert not vertical.any() and not horizontal.any()
