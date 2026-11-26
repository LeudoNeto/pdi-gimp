import colorsys

import numpy as np
import pytest

from pdi.core import color as color_ops


def test_split_rgb(color):
    r, g, b = color_ops.split_rgb(color)
    assert r.shape == color.shape[:2] and r.dtype == np.uint8
    assert np.array_equal(r, color[..., 0])
    assert np.array_equal(g, color[..., 1])
    assert np.array_equal(b, color[..., 2])


def test_rgb_to_hsv_matches_colorsys(rng):
    img = rng.integers(0, 256, size=(12, 14, 3), dtype=np.uint8)
    h, s, v = color_ops.rgb_to_hsv(img)
    for y in range(img.shape[0]):
        for x in range(img.shape[1]):
            r, g, b = (img[y, x] / 255.0).tolist()
            eh, es, ev = colorsys.rgb_to_hsv(r, g, b)
            assert h[y, x] == pytest.approx(eh * 360.0, abs=1e-9)
            assert s[y, x] == pytest.approx(es, abs=1e-12)
            assert v[y, x] == pytest.approx(ev, abs=1e-12)


def test_hsv_ranges(rng):
    img = rng.integers(0, 256, size=(20, 20, 3), dtype=np.uint8)
    h, s, v = color_ops.rgb_to_hsv(img)
    assert h.min() >= 0.0 and h.max() < 360.0
    assert s.min() >= 0.0 and s.max() <= 1.0
    assert v.min() >= 0.0 and v.max() <= 1.0


def test_hsv_roundtrip(rng):
    img = rng.integers(0, 256, size=(25, 31, 3), dtype=np.uint8)
    restored = color_ops.hsv_to_rgb(*color_ops.rgb_to_hsv(img))
    assert np.array_equal(restored, img)


@pytest.mark.parametrize(
    "rgb, expected",
    [
        ((255, 0, 0), (0, 255, 255)),       # vermelho: H = 0 graus
        ((0, 255, 0), (85, 255, 255)),      # verde: H = 120 graus -> 85
        ((0, 0, 255), (170, 255, 255)),     # azul: H = 240 graus -> 170
        ((255, 255, 0), (42, 255, 255)),    # amarelo: H = 60 graus -> 42,5 -> 42
        ((128, 128, 128), (0, 0, 128)),     # cinza: sem matiz e sem saturação
        ((0, 0, 0), (0, 0, 0)),             # preto
        ((255, 255, 255), (0, 0, 255)),     # branco
        ((255, 128, 128), (0, 127, 255)),   # vermelho claro: S = 127/255
    ],
)
def test_split_hsv_known_colors(rgb, expected):
    img = np.array([[rgb]], dtype=np.uint8)
    h, s, v = color_ops.split_hsv(img)
    assert (int(h[0, 0]), int(s[0, 0]), int(v[0, 0])) == expected


def test_value_channel_is_channel_maximum(color):
    _, _, v = color_ops.split_hsv(color)
    assert np.array_equal(v, color.max(axis=-1))


def test_split_hsv_matches_opencv(rng):
    cv2 = pytest.importorskip("cv2")
    img = rng.integers(0, 256, size=(40, 40, 3), dtype=np.uint8)
    h, s, v = color_ops.split_hsv(img)
    reference = cv2.cvtColor(img, cv2.COLOR_RGB2HSV_FULL)
    # Na matiz a diferença é circular (0 e 255 são vizinhos).
    hue_diff = np.abs(h.astype(int) - reference[..., 0].astype(int))
    hue_diff = np.minimum(hue_diff, 256 - hue_diff)
    assert hue_diff.max() <= 2
    assert np.abs(s.astype(int) - reference[..., 1].astype(int)).max() <= 1
    assert np.array_equal(v, reference[..., 2])


def test_to_gray_uses_luminance_weights():
    img = np.array(
        [[[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 255], [10, 20, 30]]], dtype=np.uint8
    )
    assert color_ops.to_gray(img).tolist() == [[76, 150, 29, 255, 18]]


def test_to_gray_keeps_gray_image(gray):
    assert color_ops.to_gray(gray) is gray
