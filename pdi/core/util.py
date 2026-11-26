"""Funções utilitárias compartilhadas pelos módulos de processamento."""

from __future__ import annotations

import numpy as np

LEVELS = 256
"""L: número de níveis de intensidade de uma imagem de 8 bits."""

MAX_LEVEL = LEVELS - 1
"""L - 1: maior nível de intensidade (255)."""


def is_color(img: np.ndarray) -> bool:
    """Indica se a imagem é colorida (três canais) ou em escala de cinza."""
    return img.ndim == 3


def to_uint8(values) -> np.ndarray:
    """Converte para 8 bits arredondando e saturando em [0, 255].

    Valores abaixo de 0 viram 0 e valores acima de 255 viram 255. É a conversão
    usada quando o resultado de um processo deve ser lido na mesma escala de
    intensidades da imagem de entrada.
    """
    return np.clip(np.rint(values), 0, MAX_LEVEL).astype(np.uint8)


def rescale(values) -> np.ndarray:
    """Ajuste de escala para exibição em [0, 255] (min-max).

    Implementa as equações 2.6-10 e 2.6-11 de Gonzalez & Woods::

        g_m = g - min(g)
        g_s = 255 * g_m / max(g_m)

    O menor valor da imagem passa a ser 0 e o maior passa a ser 255. É o ajuste
    usado para visualizar resultados que possuem valores negativos ou fora da
    faixa de 8 bits (Laplaciano, gradiente, espectro de Fourier). Em imagens
    coloridas o mínimo e o máximo são globais, para preservar a proporção
    entre os canais.
    """
    values = np.asarray(values, dtype=np.float64)
    low = float(values.min())
    high = float(values.max())
    if high - low < 1e-12:
        return np.zeros(values.shape, dtype=np.uint8)
    return to_uint8((values - low) * (MAX_LEVEL / (high - low)))


def per_channel(func, img: np.ndarray) -> np.ndarray:
    """Aplica ``func`` (definida para imagens 2D) a cada canal de ``img``."""
    if img.ndim == 2:
        return func(img)
    return np.stack([func(img[..., c]) for c in range(img.shape[2])], axis=-1)
