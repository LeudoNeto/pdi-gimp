"""Modelos de ruído: gaussiano aditivo e impulsivo (sal e pimenta).

Os geradores recebem uma semente (``seed``): com a mesma semente o ruído
gerado é sempre o mesmo, o que torna os resultados reprodutíveis.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from .util import MAX_LEVEL, to_uint8


def gaussian_noise(
    img: np.ndarray,
    mean: float = 0.0,
    sigma: float = 20.0,
    gain: float = 1.0,
    seed: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Ruído gaussiano aditivo: ``g = f + k * n``, com ``n ~ N(mean, sigma²)``.

    Cada pixel (e cada canal, em imagens coloridas) recebe uma amostra
    independente de uma distribuição normal de média ``mean`` e desvio padrão
    ``sigma``, em níveis de intensidade. ``gain`` (k) multiplica o ruído e
    controla a sua intensidade. O resultado é saturado em [0, 255].

    Retorna ``(imagem ruidosa, ruído somado)``.
    """
    generator = np.random.default_rng(seed)
    noise = gain * generator.normal(mean, sigma, size=img.shape)
    return to_uint8(img.astype(np.float64) + noise), noise


def impulse_noise(
    img: np.ndarray,
    salt_probability: float = 0.05,
    pepper_probability: float = 0.05,
    seed: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ruído impulsivo: sal, pimenta ou sal e pimenta.

    Cada pixel vira branco (sal, 255) com probabilidade ``salt_probability``,
    preto (pimenta, 0) com probabilidade ``pepper_probability`` e permanece
    inalterado com a probabilidade restante::

        p(z) = Ps            para z = 255 (sal)
        p(z) = Pp            para z = 0   (pimenta)
        p(z) = 1 - Ps - Pp   para z = valor original

    Com ``pepper_probability = 0`` tem-se apenas sal; com
    ``salt_probability = 0``, apenas pimenta. Em imagens coloridas o impulso
    atinge os três canais do pixel (pontos brancos ou pretos).

    Retorna ``(imagem ruidosa, máscara de sal, máscara de pimenta)``.
    """
    generator = np.random.default_rng(seed)
    sample = generator.random(img.shape[:2])

    pepper = sample < pepper_probability
    salt = sample >= 1.0 - salt_probability

    out = img.copy()
    out[pepper] = 0
    out[salt] = MAX_LEVEL
    return out, salt, pepper
