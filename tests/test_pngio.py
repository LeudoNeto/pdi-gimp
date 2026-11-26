import numpy as np
import pytest
from PIL import Image

from pdi.core import pngio


def test_roundtrip_gray_is_8_bit_png(tmp_path, gray):
    path = pngio.save_png(tmp_path / "cinza.png", gray)
    with Image.open(path) as im:
        assert im.format == "PNG" and im.mode == "L"
    loaded = pngio.load_image(path)
    assert not loaded.is_color and loaded.file_mode == "L" and loaded.notes == []
    assert loaded.data.dtype == np.uint8 and np.array_equal(loaded.data, gray)


def test_roundtrip_color_is_24_bit_png(tmp_path, color):
    path = pngio.save_png(tmp_path / "cor.png", color)
    with Image.open(path) as im:
        assert im.format == "PNG" and im.mode == "RGB"
    loaded = pngio.load_image(path)
    assert loaded.is_color and loaded.notes == []
    assert np.array_equal(loaded.data, color)


def test_save_appends_extension_and_accepts_accents(tmp_path, gray):
    path = pngio.save_png(tmp_path / "saída_com_acentuação", gray)
    assert path.endswith("saída_com_acentuação.png")
    assert np.array_equal(pngio.load_image(path).data, gray)
    kept = pngio.save_png(tmp_path / "Nome.PNG", gray)
    assert kept.endswith("Nome.PNG")


def test_save_rejects_invalid_arrays(tmp_path):
    with pytest.raises(TypeError):
        pngio.save_png(tmp_path / "a.png", np.zeros((4, 4), dtype=np.float64))
    with pytest.raises(ValueError):
        pngio.save_png(tmp_path / "b.png", np.zeros((4, 4, 4), dtype=np.uint8))


def test_rgb_file_with_equal_channels_is_gray(tmp_path, gray):
    path = tmp_path / "cinza_em_rgb.png"
    Image.fromarray(np.stack([gray] * 3, axis=-1)).save(path)
    loaded = pngio.load_image(path)
    assert loaded.file_mode == "RGB" and not loaded.is_color
    assert np.array_equal(loaded.data, gray)
    assert any("escala de cinza" in note for note in loaded.notes)


def test_rgba_is_flattened_over_white(tmp_path):
    rgba = np.zeros((2, 2, 4), dtype=np.uint8)
    rgba[0, 0] = (255, 0, 0, 255)       # vermelho opaco
    rgba[0, 1] = (255, 0, 0, 0)         # totalmente transparente -> branco
    rgba[1, 0] = (0, 0, 255, 255)       # azul opaco
    rgba[1, 1] = (0, 0, 0, 128)         # preto semitransparente -> cinza
    path = tmp_path / "alfa.png"
    Image.fromarray(rgba).save(path)
    loaded = pngio.load_image(path)
    assert loaded.is_color and loaded.file_mode == "RGBA"
    assert loaded.data[0, 0].tolist() == [255, 0, 0]
    assert loaded.data[0, 1].tolist() == [255, 255, 255]
    assert loaded.data[1, 0].tolist() == [0, 0, 255]
    assert abs(int(loaded.data[1, 1, 0]) - 127) <= 1
    assert any("transparência" in note for note in loaded.notes)


def test_palette_png_is_converted_to_rgb(tmp_path, color):
    path = tmp_path / "paleta.png"
    Image.fromarray(color).quantize(16).save(path)
    loaded = pngio.load_image(path)
    assert loaded.file_mode == "P" and loaded.is_color
    assert loaded.data.shape == color.shape
    assert any("paleta" in note for note in loaded.notes)


def test_16_bit_gray_is_reduced_to_8_bits(tmp_path):
    values = np.array([[0, 257], [32896, 65535]], dtype=np.uint16)
    path = tmp_path / "dezesseis.png"
    Image.fromarray(values).save(path)
    loaded = pngio.load_image(path)
    assert not loaded.is_color and loaded.data.dtype == np.uint8
    assert loaded.data.tolist() == [[0, 1], [128, 255]]
    assert any("8 bits" in note for note in loaded.notes)


def test_1_bit_png_becomes_0_and_255(tmp_path):
    bits = np.array([[0, 255], [255, 0]], dtype=np.uint8)
    path = tmp_path / "binaria.png"
    Image.fromarray(bits).convert("1").save(path)
    loaded = pngio.load_image(path)
    assert loaded.file_mode == "1" and np.array_equal(loaded.data, bits)


def test_gray_with_alpha(tmp_path):
    la = np.zeros((1, 2, 2), dtype=np.uint8)
    la[0, 0] = (40, 255)
    la[0, 1] = (40, 0)
    path = tmp_path / "cinza_alfa.png"
    Image.fromarray(la).save(path)
    loaded = pngio.load_image(path)
    assert not loaded.is_color
    assert loaded.data.tolist() == [[40, 255]]


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        pngio.load_image(tmp_path / "nao_existe.png")


def test_loaded_image_name(tmp_path, gray):
    path = pngio.save_png(tmp_path / "foto.png", gray)
    assert pngio.load_image(path).name == "foto.png"
