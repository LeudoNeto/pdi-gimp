"""Transformações de intensidade (operações ponto a ponto).

Uma transformação de intensidade calcula cada pixel de saída usando apenas o
pixel de entrada correspondente: ``s = T(r)``. Como ``r`` só pode assumir 256
valores, toda transformação é representada por uma tabela de consulta (LUT)
com 256 posições, em que ``lut[r]`` é a intensidade de saída ``s``. A mesma
tabela é o gráfico da função de transformação exibido na interface.
"""

from __future__ import annotations

import math

import numpy as np

from .util import LEVELS, MAX_LEVEL, to_uint8

LOG_BASES = {"e": math.e, "10": 10.0, "2": 2.0}


def apply_lut(img: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """Aplica a função de transformação ``lut`` a todos os pixels da imagem."""
    return lut[img]


# --------------------------------------------------------------------------- #
# Limiarização
# --------------------------------------------------------------------------- #

def threshold_lut(k: int) -> np.ndarray:
    """Limiarização: ``s = 255`` se ``r > k``; caso contrário ``s = 0``.

    O resultado é uma imagem binária que separa os pixels mais claros que o
    limiar ``k`` (objeto, em branco) dos demais (fundo, em preto).
    """
    levels = np.arange(LEVELS)
    return np.where(levels > k, MAX_LEVEL, 0).astype(np.uint8)


def threshold(img: np.ndarray, k: int) -> np.ndarray:
    return apply_lut(img, threshold_lut(k))


# --------------------------------------------------------------------------- #
# Transformação logarítmica
# --------------------------------------------------------------------------- #

def log_full_scale_gain(base: str = "e", normalized: bool = False) -> float:
    """Ganho ``c`` que leva a maior intensidade de entrada à maior de saída.

    Com intensidades em [0, 255]: ``c = 255 / log(256)``.
    Com intensidades normalizadas em [0, 1]: ``c = 1 / log(2)``.
    """
    log_base = math.log(LOG_BASES[base])
    if normalized:
        return 1.0 / (math.log(2.0) / log_base)
    return MAX_LEVEL / (math.log(LEVELS) / log_base)


def log_lut(c: float, base: str = "e", normalized: bool = False) -> np.ndarray:
    """Transformação logarítmica: ``s = c * log(1 + r)``.

    Expande a faixa das intensidades escuras e comprime a das claras, o que
    revela detalhes em regiões de sombra. ``normalized`` define a escala em que
    a fórmula é avaliada: intensidades em [0, 255] (padrão do livro) ou
    normalizadas em [0, 1]. O resultado é saturado em [0, 255].
    """
    levels = np.arange(LEVELS, dtype=np.float64)
    log_base = math.log(LOG_BASES[base])
    if normalized:
        out = c * (np.log1p(levels / MAX_LEVEL) / log_base) * MAX_LEVEL
    else:
        out = c * (np.log1p(levels) / log_base)
    return to_uint8(out)


def log_transform(img: np.ndarray, c: float, base: str = "e", normalized: bool = False) -> np.ndarray:
    return apply_lut(img, log_lut(c, base, normalized))


# --------------------------------------------------------------------------- #
# Transformação de potência (gama)
# --------------------------------------------------------------------------- #

def power_lut(c: float, gamma: float) -> np.ndarray:
    """Transformação de potência: ``s = c * r ** gamma``.

    ``r`` e ``s`` são tratados na escala normalizada [0, 1], de modo que
    ``c = 1`` mantém preto e branco nos extremos para qualquer gama.

    * ``gamma < 1``: clareia a imagem (expande os tons escuros);
    * ``gamma > 1``: escurece a imagem (expande os tons claros);
    * ``gamma = 1`` e ``c = 1``: identidade.
    """
    levels = np.arange(LEVELS, dtype=np.float64) / MAX_LEVEL
    return to_uint8(c * np.power(levels, gamma) * MAX_LEVEL)


def power_transform(img: np.ndarray, c: float, gamma: float) -> np.ndarray:
    return apply_lut(img, power_lut(c, gamma))


# --------------------------------------------------------------------------- #
# Equalização de histograma
# --------------------------------------------------------------------------- #

def equalization_lut(img: np.ndarray, min_to_zero: bool = False) -> np.ndarray:
    """Função de transformação da equalização de histograma.

    Para cada nível ``r_k``, com ``p_r`` o histograma normalizado da imagem::

        s_k = (L - 1) * soma(p_r(r_j), j = 0..k)

    ou seja, ``s_k`` é a função de distribuição acumulada (CDF) da imagem
    multiplicada pelo maior nível de intensidade e arredondada (fórmula do
    livro).

    Com ``min_to_zero`` usa-se a variante que desconta a CDF do menor nível
    presente, ``CDF_min`` (a mesma do OpenCV)::

        s_k = (L - 1) * (CDF(r_k) - CDF_min) / (1 - CDF_min)

    Ela leva o menor nível a 0. A diferença só é visível quando muitos pixels
    têm o menor nível (fundo preto extenso): pela fórmula do livro esse fundo
    vai para (L - 1) * p_r(r_min) e fica cinza.
    """
    histogram = np.bincount(img.ravel(), minlength=LEVELS)
    cdf = np.cumsum(histogram) / img.size
    if not min_to_zero:
        return to_uint8(MAX_LEVEL * cdf)
    cdf_min = cdf[np.flatnonzero(histogram)[0]]
    if cdf_min >= 1.0:          # imagem constante: o único nível é o menor
        return np.zeros(LEVELS, dtype=np.uint8)
    return to_uint8(MAX_LEVEL * np.clip(cdf - cdf_min, 0.0, None) / (1.0 - cdf_min))


def equalize(img: np.ndarray, min_to_zero: bool = False) -> np.ndarray:
    """Equaliza o histograma de uma imagem em escala de cinza.

    Espalha as intensidades de forma que o histograma resultante fique o mais
    uniforme possível, aumentando o contraste global da imagem.
    """
    return apply_lut(img, equalization_lut(img, min_to_zero))


# --------------------------------------------------------------------------- #
# Fatiamento por intensidade
# --------------------------------------------------------------------------- #

def slicing_lut(a: int, b: int, preserve_background: bool, highlight: int = MAX_LEVEL) -> np.ndarray:
    """Fatiamento por níveis de intensidade.

    Os pixels com intensidade na faixa de interesse ``[a, b]`` recebem o valor
    ``highlight``. Os demais (o fundo) são mantidos como estão, quando
    ``preserve_background`` é verdadeiro, ou definidos para zero, o que produz
    uma imagem binária.
    """
    low, high = (a, b) if a <= b else (b, a)
    levels = np.arange(LEVELS)
    inside = (levels >= low) & (levels <= high)
    background = levels if preserve_background else np.zeros(LEVELS, dtype=np.int64)
    return np.where(inside, highlight, background).astype(np.uint8)


def intensity_slice(
    img: np.ndarray, a: int, b: int, preserve_background: bool, highlight: int = MAX_LEVEL
) -> np.ndarray:
    return apply_lut(img, slicing_lut(a, b, preserve_background, highlight))
