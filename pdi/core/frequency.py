"""Filtragem no domínio da frequência (transformada discreta de Fourier).

Procedimento (Gonzalez & Woods, seção 4.7.3), para uma imagem ``f`` de
tamanho ``M x N``:

1. define-se o tamanho com preenchimento ``P = 2M`` e ``Q = 2N`` e completa-se
   a imagem com zeros até ``P x Q``;
2. calcula-se a DFT e centraliza-se o espectro, de modo que a frequência zero
   (componente DC) fique no centro ``(P/2, Q/2)``;
3. constrói-se a função de transferência ``H(u, v)``, real e simétrica,
   também centrada;
4. multiplica-se ponto a ponto: ``G(u, v) = H(u, v) * F(u, v)``;
5. calcula-se a DFT inversa, toma-se a parte real e recorta-se a região
   ``M x N`` superior esquerda.

O preenchimento com zeros evita o erro de sobreposição (wraparound) causado
pela periodicidade implícita da DFT. ``D(u, v)`` é a distância do ponto
``(u, v)`` ao centro do retângulo de frequências e ``D0`` é a frequência de
corte, na mesma unidade.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Tuple

import numpy as np

from .util import rescale

Shape = Tuple[int, int]

# Maior tamanho de espectro (P * Q) para filtrar os três canais em paralelo.
_PARALLEL_LIMIT = 2048 * 2048


# --------------------------------------------------------------------------- #
# Funções de transferência
# --------------------------------------------------------------------------- #

def _centered_axes(shape: Shape) -> Tuple[np.ndarray, np.ndarray]:
    """Coordenadas ``u`` e ``v`` medidas a partir do centro ``(P // 2, Q // 2)``."""
    rows, cols = shape
    u = np.arange(rows, dtype=np.float64) - rows // 2
    v = np.arange(cols, dtype=np.float64) - cols // 2
    return u, v


def squared_distance_grid(shape: Shape) -> np.ndarray:
    """``D²(u, v) = u² + v²``, com ``u`` e ``v`` medidos a partir do centro."""
    u, v = _centered_axes(shape)
    return (u * u)[:, None] + (v * v)[None, :]


def distance_grid(shape: Shape) -> np.ndarray:
    """``D(u, v)``: distância de cada ponto ao centro do retângulo de frequências."""
    return np.sqrt(squared_distance_grid(shape))


def max_cutoff(shape: Shape) -> float:
    """Maior distância ao centro dentro do retângulo de frequências."""
    rows, cols = shape
    return math.hypot(rows // 2, cols // 2)


def gaussian_lowpass(shape: Shape, cutoff: float) -> np.ndarray:
    """Passa-baixa gaussiano: ``H = exp(-D² / (2 * D0²))``.

    Vale 1 no centro e cai suavemente com a distância; em ``D = D0`` o ganho é
    0,607. Por ser suave, não produz o efeito de ringing.

    Como ``D² = u² + v²``, a função é separável:
    ``H(u, v) = exp(-u² / (2 D0²)) * exp(-v² / (2 D0²))``, o que permite
    calculá-la como o produto externo de duas gaussianas de uma dimensão.
    """
    u, v = _centered_axes(shape)
    scale = 2.0 * cutoff * cutoff
    return np.outer(np.exp(-(u * u) / scale), np.exp(-(v * v) / scale))


def _integer_power(base: np.ndarray, exponent: int) -> np.ndarray:
    """``base ** exponent`` para expoente inteiro positivo, por quadrados sucessivos."""
    result = None
    factor = base
    while exponent:
        if exponent & 1:
            result = factor if result is None else result * factor
        exponent >>= 1
        if exponent:
            factor = factor * factor
    return np.ones_like(base) if result is None else result


def butterworth_lowpass(shape: Shape, cutoff: float, order: int) -> np.ndarray:
    """Passa-baixa de Butterworth de ordem ``n``: ``H = 1 / (1 + (D / D0)^(2n))``.

    Em ``D = D0`` o ganho é 0,5. Quanto maior a ordem, mais abrupta a
    transição em torno de ``D0`` (o filtro se aproxima do ideal) e maior a
    tendência a ringing.

    Calculado como ``1 / (1 + (D² / D0²)^n)``, que dispensa a raiz quadrada.
    """
    ratio = squared_distance_grid(shape) / (cutoff * cutoff)
    with np.errstate(over="ignore"):
        if float(order).is_integer() and order >= 1:
            powered = _integer_power(ratio, int(order))
        else:
            powered = np.power(ratio, order)
        return 1.0 / (1.0 + powered)


def highpass(lowpass: np.ndarray) -> np.ndarray:
    """Passa-alta obtido do passa-baixa correspondente: ``H_PA = 1 - H_PB``."""
    return 1.0 - lowpass


def gaussian_highpass(shape: Shape, cutoff: float) -> np.ndarray:
    """Passa-alta gaussiano: ``H = 1 - exp(-D² / (2 * D0²))``."""
    return highpass(gaussian_lowpass(shape, cutoff))


def butterworth_highpass(shape: Shape, cutoff: float, order: int) -> np.ndarray:
    """Passa-alta de Butterworth: ``H = 1 / (1 + (D0 / D)^(2n))``.

    Calculado como ``1 - H_PB``, que é a mesma função e evita a divisão por
    zero no centro (``D = 0``), onde o ganho é zero.
    """
    return highpass(butterworth_lowpass(shape, cutoff, order))


# --------------------------------------------------------------------------- #
# Filtragem
# --------------------------------------------------------------------------- #

@dataclass
class FrequencyResult:
    """Resultado da filtragem em frequência e imagens auxiliares para exibição."""

    filtered: np.ndarray        # imagem filtrada (float64, sem saturar)
    transfer: np.ndarray        # H(u, v) centrada, valores em [0, 1]
    spectrum_in: np.ndarray     # espectro da entrada, log(1 + |F|), em 8 bits
    spectrum_out: np.ndarray    # espectro da saída, na mesma escala do de entrada
    power_kept: float           # fração da potência espectral preservada, em [0, 1]
    padded_shape: Shape


def padded_shape(image_shape, pad: bool = True) -> Shape:
    """Tamanho ``(P, Q)`` do retângulo de frequências usado na filtragem."""
    rows, cols = image_shape[:2]
    return (2 * rows, 2 * cols) if pad else (rows, cols)


def _half_plane(transfer: np.ndarray) -> np.ndarray:
    """Metade não redundante de ``H`` no arranjo usado por ``rfft2``.

    ``rfft2`` devolve o espectro com a frequência zero no canto (sem
    centralizar) e apenas as colunas de 0 a ``Q // 2``.
    """
    cols = transfer.shape[1]
    return np.fft.ifftshift(transfer)[:, : cols // 2 + 1]


def _full_magnitude(half: np.ndarray, shape: Shape) -> np.ndarray:
    """Módulo do espectro completo e centralizado, a partir da metade dada por ``rfft2``.

    O espectro de uma imagem real tem simetria conjugada,
    ``F(-u, -v) = conj(F(u, v))``. Logo o módulo da metade que não foi
    calculada é o espelho da metade calculada.
    """
    cols = shape[1]
    kept = half.shape[1]
    missing = cols - kept
    full = np.empty(shape, dtype=np.float64)
    full[:, :kept] = half
    if missing > 0:
        mirrored = half[:, 1:missing + 1][::-1, ::-1]
        full[:, kept:] = np.roll(mirrored, 1, axis=0)
    return np.fft.fftshift(full)


def _filter_channel(channel: np.ndarray, shape: Shape, half_transfer: np.ndarray, gain: np.ndarray):
    """Filtra um canal.

    Como a imagem é real e ``H`` é real e simétrica em relação ao centro, basta
    calcular metade do espectro (``rfft2`` / ``irfft2``): o resultado é idêntico
    ao do procedimento com a DFT completa e custa metade do tempo.

    Devolve ``(g, log(1 + |F|), log(1 + |G|), potência de F, potência de G)``,
    com os espectros centralizados.
    """
    rows, cols = channel.shape
    spectrum = np.fft.rfft2(channel.astype(np.float64), s=shape)
    restored = np.fft.irfft2(half_transfer * spectrum, s=shape)[:rows, :cols]

    magnitude_in = _full_magnitude(np.abs(spectrum), shape)
    magnitude_out = gain * magnitude_in             # |G| = |H| * |F|
    power_in = float(np.vdot(magnitude_in, magnitude_in))
    power_out = float(np.vdot(magnitude_out, magnitude_out))
    np.log1p(magnitude_in, out=magnitude_in)
    np.log1p(magnitude_out, out=magnitude_out)
    return restored, magnitude_in, magnitude_out, power_in, power_out


def _display(layer: np.ndarray, scale: float) -> np.ndarray:
    """Converte valores não negativos para 8 bits (``layer * scale`` não passa de 255)."""
    scaled = layer * scale
    scaled += 0.5
    return scaled.astype(np.uint8)


def filter_frequency(
    img: np.ndarray, transfer_function: Callable[[Shape], np.ndarray], pad: bool = True
) -> FrequencyResult:
    """Filtra a imagem com a função de transferência dada.

    ``transfer_function(shape)`` deve devolver ``H(u, v)`` centrada para um
    retângulo de frequências de tamanho ``shape``, real e simétrica em relação
    ao centro (como todos os filtros deste módulo). Em imagens coloridas cada
    canal é filtrado separadamente com a mesma ``H`` (os três canais são
    processados em paralelo).
    """
    shape = padded_shape(img.shape, pad)
    transfer = transfer_function(shape)
    half_transfer = _half_plane(transfer)
    gain = np.abs(transfer)

    def work(channel: np.ndarray):
        return _filter_channel(channel, shape, half_transfer, gain)

    channels = [img] if img.ndim == 2 else [img[..., c] for c in range(img.shape[2])]
    if len(channels) > 1 and shape[0] * shape[1] <= _PARALLEL_LIMIT:
        with ThreadPoolExecutor(max_workers=len(channels)) as pool:
            parts = list(pool.map(work, channels))
    else:
        # Em imagens muito grandes os canais são filtrados um a um, para
        # limitar o uso de memória (cada canal ocupa várias vezes P x Q).
        parts = [work(channel) for channel in channels]

    # Os dois espectros são exibidos na mesma escala (a do espectro de
    # entrada), para que a atenuação causada pelo filtro seja visível.
    peak = max(float(part[1].max()) for part in parts)
    scale = 255.0 / peak if peak > 0 else 0.0
    power_in = sum(part[3] for part in parts)
    power_out = sum(part[4] for part in parts)

    def stack(layers):
        return layers[0] if img.ndim == 2 else np.stack(layers, axis=-1)

    return FrequencyResult(
        filtered=stack([part[0] for part in parts]),
        transfer=transfer,
        spectrum_in=stack([_display(part[1], scale) for part in parts]),
        spectrum_out=stack([_display(part[2], scale) for part in parts]),
        power_kept=(power_out / power_in) if power_in > 0 else 0.0,
        padded_shape=shape,
    )


def transfer_image(transfer: np.ndarray) -> np.ndarray:
    """Imagem de 8 bits da função de transferência (0 = preto, 1 = branco)."""
    return _display(np.clip(transfer, 0.0, 1.0), 255.0)


def radial_profile(transfer: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Perfil ``H`` em função de ``D`` ao longo do eixo horizontal, a partir do centro."""
    rows, cols = transfer.shape
    profile = transfer[rows // 2, cols // 2:]
    return np.arange(len(profile), dtype=np.float64), profile


def spectrum_image(img: np.ndarray, pad: bool = False) -> np.ndarray:
    """Espectro de Fourier centralizado, ``log(1 + |F|)``, ajustado para 8 bits."""
    shape = padded_shape(img.shape, pad)

    def one(channel):
        return np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(channel.astype(np.float64), s=shape))))

    if img.ndim == 2:
        return rescale(one(img))
    return rescale(np.stack([one(img[..., c]) for c in range(img.shape[2])], axis=-1))
