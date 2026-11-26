"""Modelos de cor: decomposição RGB, conversão RGB/HSV e escala de cinza."""

from __future__ import annotations

from typing import Tuple

import numpy as np

from .util import to_uint8


def to_gray(img: np.ndarray) -> np.ndarray:
    """Converte uma imagem RGB para escala de cinza pela luminância.

    Usa os pesos da recomendação ITU-R BT.601, que refletem a sensibilidade do
    olho humano a cada cor primária::

        Y = 0,299 R + 0,587 G + 0,114 B
    """
    if img.ndim == 2:
        return img
    weights = np.array([0.299, 0.587, 0.114])
    return to_uint8(img.astype(np.float64) @ weights)


def split_rgb(img: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Separa a imagem colorida em três imagens em escala de cinza (R, G e B).

    Em cada imagem resultante, quanto mais claro o pixel, maior a contribuição
    daquela cor primária naquele ponto da imagem original.
    """
    return img[..., 0].copy(), img[..., 1].copy(), img[..., 2].copy()


def rgb_to_hsv(img: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Converte RGB para HSV.

    Com R, G e B normalizados em [0, 1], ``max`` e ``min`` o maior e o menor
    dos três componentes e ``delta = max - min``::

        V = max
        S = delta / max              (S = 0 quando max = 0)
        H = 60 * ((G - B) / delta mod 6)      se max = R
        H = 60 * ((B - R) / delta + 2)        se max = G
        H = 60 * ((R - G) / delta + 4)        se max = B
        H = 0 quando delta = 0 (tons de cinza não possuem matiz)

    Retorna ``(H, S, V)`` em ponto flutuante, com H em graus no intervalo
    [0, 360) e S e V em [0, 1].
    """
    rgb = img.astype(np.float64) / 255.0
    red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]

    value = rgb.max(axis=-1)
    minimum = rgb.min(axis=-1)
    delta = value - minimum

    saturation = np.zeros_like(value)
    np.divide(delta, value, out=saturation, where=value > 0)

    chromatic = delta > 0
    red_is_max = chromatic & (value == red)
    green_is_max = chromatic & (value == green) & ~red_is_max
    blue_is_max = chromatic & ~red_is_max & ~green_is_max

    safe_delta = np.where(chromatic, delta, 1.0)
    hue = np.zeros_like(value)
    hue[red_is_max] = (((green - blue) / safe_delta) % 6.0)[red_is_max]
    hue[green_is_max] = ((blue - red) / safe_delta + 2.0)[green_is_max]
    hue[blue_is_max] = ((red - green) / safe_delta + 4.0)[blue_is_max]
    hue *= 60.0

    return hue, saturation, value


def hsv_to_rgb(hue: np.ndarray, saturation: np.ndarray, value: np.ndarray) -> np.ndarray:
    """Converte HSV (H em graus, S e V em [0, 1]) para uma imagem RGB de 8 bits."""
    hue = np.asarray(hue, dtype=np.float64) % 360.0
    saturation = np.asarray(saturation, dtype=np.float64)
    value = np.asarray(value, dtype=np.float64)

    chroma = value * saturation
    sector = hue / 60.0
    second = chroma * (1.0 - np.abs(sector % 2.0 - 1.0))
    offset = value - chroma
    zeros = np.zeros_like(chroma)

    index = np.floor(sector).astype(np.intp) % 6
    red = np.choose(index, [chroma, second, zeros, zeros, second, chroma])
    green = np.choose(index, [second, chroma, chroma, second, zeros, zeros])
    blue = np.choose(index, [zeros, zeros, second, chroma, chroma, second])

    rgb = np.stack([red + offset, green + offset, blue + offset], axis=-1)
    return to_uint8(rgb * 255.0)


def split_hsv(img: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Separa a imagem colorida em três imagens de 8 bits (H, S e V).

    Cada componente é mapeado linearmente para [0, 255]:

    * H (matiz): 0° a 360° vira 0 a 255. Vermelho fica próximo de 0, verde
      próximo de 85 e azul próximo de 170.
    * S (saturação): 0 (cinza, sem cor) a 255 (cor pura).
    * V (valor): brilho do pixel, igual ao maior entre R, G e B.
    """
    hue, saturation, value = rgb_to_hsv(img)
    return (
        to_uint8(hue * (255.0 / 360.0)),
        to_uint8(saturation * 255.0),
        to_uint8(value * 255.0),
    )
