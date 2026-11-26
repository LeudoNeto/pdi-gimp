"""Histogramas e métricas extraídas das imagens."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from .util import LEVELS, MAX_LEVEL


def histogram(img: np.ndarray) -> np.ndarray:
    """Histograma de intensidades.

    Para imagens em escala de cinza devolve um vetor com 256 contagens
    (``h[k]`` é o número de pixels com intensidade ``k``). Para imagens
    coloridas devolve uma matriz ``(3, 256)`` com um histograma por canal.
    """
    if img.ndim == 2:
        return np.bincount(img.ravel(), minlength=LEVELS)
    return np.stack(
        [np.bincount(img[..., c].ravel(), minlength=LEVELS) for c in range(img.shape[2])]
    )


def entropy(hist: np.ndarray) -> float:
    """Entropia de Shannon do histograma, em bits por pixel.

    ``H = -soma(p_k * log2(p_k))``. Mede a quantidade média de informação por
    pixel: vale 0 para uma imagem constante e no máximo 8 para uma imagem de
    8 bits com histograma uniforme.
    """
    total = float(hist.sum())
    if total <= 0:
        return 0.0
    probability = hist[hist > 0] / total
    return float(-(probability * np.log2(probability)).sum())


def otsu_threshold(hist: np.ndarray) -> int:
    """Limiar ótimo pelo método de Otsu.

    Escolhe o limiar ``k`` que maximiza a variância entre as duas classes
    (pixels com intensidade até ``k`` e acima de ``k``)::

        sigma_B²(k) = (m_G * P1(k) - m(k))² / (P1(k) * (1 - P1(k)))

    Se o máximo ocorrer em mais de um ``k``, usa-se a média deles.
    """
    total = float(hist.sum())
    if total <= 0:
        return 0
    probability = hist / total
    class_probability = np.cumsum(probability)
    cumulative_mean = np.cumsum(probability * np.arange(LEVELS))
    global_mean = cumulative_mean[-1]

    denominator = class_probability * (1.0 - class_probability)
    between = np.zeros(LEVELS)
    valid = denominator > 1e-12
    between[valid] = (global_mean * class_probability[valid] - cumulative_mean[valid]) ** 2 / denominator[valid]

    best = between.max()
    if best <= 0:
        return 0
    return int(round(float(np.mean(np.flatnonzero(between >= best * (1 - 1e-12))))))


@dataclass
class ImageReport:
    """Resumo estatístico de uma imagem."""

    height: int
    width: int
    is_color: bool
    minimum: int
    maximum: int
    mean: float
    std: float
    entropy: float
    hist: np.ndarray

    @property
    def kind(self) -> str:
        return "RGB, 24 bits" if self.is_color else "Escala de cinza, 8 bits"

    @property
    def short_kind(self) -> str:
        return "RGB 24 bits" if self.is_color else "cinza 8 bits"

    @property
    def size_text(self) -> str:
        return f"{self.width} × {self.height}"


def describe(img: np.ndarray) -> ImageReport:
    """Calcula histograma e estatísticas básicas da imagem.

    Em imagens coloridas, mínimo, máximo, média e desvio padrão consideram os
    valores dos três canais, e a entropia é a média das entropias dos canais.
    """
    hist = histogram(img)
    combined = hist if hist.ndim == 1 else hist.sum(axis=0)
    levels = np.arange(LEVELS, dtype=np.float64)
    count = float(combined.sum())

    present = np.flatnonzero(combined)
    mean = float((combined * levels).sum() / count)
    variance = float((combined * (levels - mean) ** 2).sum() / count)
    if hist.ndim == 1:
        image_entropy = entropy(hist)
    else:
        image_entropy = float(np.mean([entropy(channel) for channel in hist]))

    return ImageReport(
        height=int(img.shape[0]),
        width=int(img.shape[1]),
        is_color=img.ndim == 3,
        minimum=int(present[0]),
        maximum=int(present[-1]),
        mean=mean,
        std=math.sqrt(variance),
        entropy=image_entropy,
        hist=hist,
    )


def mse(a: np.ndarray, b: np.ndarray) -> float:
    """Erro quadrático médio entre duas imagens de mesmo formato."""
    difference = a.astype(np.float64) - b.astype(np.float64)
    return float(np.mean(difference * difference))


def psnr(mse_value: float) -> float:
    """Relação sinal-ruído de pico, em dB: ``PSNR = 10 * log10(255² / MSE)``.

    Quanto maior, mais parecidas são as imagens; é infinita quando elas são
    idênticas (MSE = 0).
    """
    if mse_value <= 0:
        return math.inf
    return 10.0 * math.log10((MAX_LEVEL * MAX_LEVEL) / mse_value)


def compare(a: np.ndarray, b: np.ndarray) -> Optional[Tuple[float, float]]:
    """``(MSE, PSNR)`` entre duas imagens, ou ``None`` se os formatos diferem."""
    if a.shape != b.shape:
        return None
    error = mse(a, b)
    return error, psnr(error)
