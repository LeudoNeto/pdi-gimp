"""Filtragem no domínio do espaço.

Todos os filtros deste módulo percorrem a imagem com uma janela (vizinhança)
quadrada de tamanho ímpar ``size x size`` centrada em cada pixel:

* filtros lineares (média gaussiana, Laplaciano, Sobel): o pixel de saída é a
  soma dos vizinhos ponderada pelos coeficientes de uma máscara (kernel);
* filtros de estatística de ordem (mediana, mínimo, máximo, mediana
  adaptativa): o pixel de saída é escolhido após ordenar os vizinhos.

Nas bordas a vizinhança ultrapassa os limites da imagem, então a imagem é
estendida antes da filtragem de acordo com ``border``:

* ``"replicate"``: repete o pixel da borda;
* ``"zero"``: preenche com zeros (como nos exemplos do livro);
* ``"reflect"``: espelha a imagem em relação à borda.

As funções aceitam imagens em escala de cinza ``(M, N)`` e coloridas
``(M, N, 3)``; nas coloridas cada canal é filtrado separadamente.
"""

from __future__ import annotations

from functools import lru_cache
from typing import List, Tuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

BORDER_MODES = {"replicate": "edge", "zero": "constant", "reflect": "symmetric"}

# Tamanho aproximado, em pixels, de cada faixa horizontal processada por vez
# nos filtros de mediana. Limita o uso de memória em imagens grandes.
_STRIP_PIXELS = 1 << 17


# --------------------------------------------------------------------------- #
# Infraestrutura: extensão de borda e correlação
# --------------------------------------------------------------------------- #

def check_window(size: int) -> int:
    """Valida o tamanho da janela (inteiro ímpar maior ou igual a 3)."""
    size = int(size)
    if size < 3 or size % 2 == 0:
        raise ValueError("o tamanho da janela deve ser um inteiro ímpar >= 3")
    return size


def pad2d(img: np.ndarray, pad_rows: int, pad_cols: int, border: str = "replicate") -> np.ndarray:
    """Estende a imagem nas duas dimensões espaciais conforme ``border``."""
    widths = ((pad_rows, pad_rows), (pad_cols, pad_cols)) + ((0, 0),) * (img.ndim - 2)
    return np.pad(img, widths, mode=BORDER_MODES[border])


def correlate(img: np.ndarray, kernel: np.ndarray, border: str = "replicate") -> np.ndarray:
    """Correlação espacial da imagem com uma máscara ``kernel``.

    Para cada pixel ``(x, y)``::

        g(x, y) = soma_s soma_t  w(s, t) * f(x + s, y + t)

    A implementação desloca a imagem uma vez para cada coeficiente da máscara
    e acumula as parcelas, o que equivale a deslizar a máscara sobre a imagem.
    Retorna ``float64`` sem saturar.
    """
    kernel = np.asarray(kernel, dtype=np.float64)
    rows, cols = kernel.shape
    height, width = img.shape[:2]
    padded = pad2d(img.astype(np.float64), rows // 2, cols // 2, border)

    out = np.zeros(img.shape, dtype=np.float64)
    for i in range(rows):
        for j in range(cols):
            weight = kernel[i, j]
            if weight != 0.0:
                out += weight * padded[i:i + height, j:j + width]
    return out


def correlate_separable(
    img: np.ndarray, column: np.ndarray, row: np.ndarray, border: str = "replicate"
) -> np.ndarray:
    """Correlação com uma máscara separável ``kernel = outer(column, row)``.

    Uma máscara separável pode ser aplicada em duas passadas de uma dimensão
    (primeiro na vertical, depois na horizontal), reduzindo o custo por pixel
    de ``n * n`` para ``2 * n`` operações. O resultado é igual ao de
    ``correlate`` com a máscara completa.
    """
    column = np.asarray(column, dtype=np.float64)
    row = np.asarray(row, dtype=np.float64)
    height, width = img.shape[:2]
    padded = pad2d(img.astype(np.float64), len(column) // 2, len(row) // 2, border)

    vertical = np.zeros((height,) + padded.shape[1:], dtype=np.float64)
    for i, weight in enumerate(column):
        if weight != 0.0:
            vertical += weight * padded[i:i + height]

    out = np.zeros(img.shape, dtype=np.float64)
    for j, weight in enumerate(row):
        if weight != 0.0:
            out += weight * vertical[:, j:j + width]
    return out


# --------------------------------------------------------------------------- #
# Suavização: média gaussiana e média simples
# --------------------------------------------------------------------------- #

def gaussian_kernel_1d(size: int, sigma: float) -> np.ndarray:
    """Amostras de uma gaussiana de desvio padrão ``sigma``, com soma 1."""
    size = check_window(size)
    position = np.arange(size, dtype=np.float64) - size // 2
    kernel = np.exp(-(position * position) / (2.0 * sigma * sigma))
    return kernel / kernel.sum()


def gaussian_kernel(size: int, sigma: float) -> np.ndarray:
    """Máscara gaussiana 2D ``size x size`` normalizada (soma 1).

    ``w(s, t) = K * exp(-(s² + t²) / (2 * sigma²))``, com ``K`` escolhido para
    que a soma dos coeficientes seja 1 (o filtro não altera o brilho médio).
    """
    kernel = gaussian_kernel_1d(size, sigma)
    return np.outer(kernel, kernel)


def gaussian_filter(img: np.ndarray, size: int, sigma: float, border: str = "replicate") -> np.ndarray:
    """Filtro de média gaussiana (passa-baixa espacial).

    Cada pixel passa a ser a média ponderada dos vizinhos, com pesos que
    diminuem com a distância ao centro. Suaviza a imagem e atenua ruído; quanto
    maior ``sigma`` (e a janela que o comporta), maior o borramento.
    """
    kernel = gaussian_kernel_1d(size, sigma)
    return correlate_separable(img, kernel, kernel, border)


def box_kernel(size: int) -> np.ndarray:
    """Máscara de média simples: todos os coeficientes iguais a ``1 / size²``."""
    size = check_window(size)
    return np.full((size, size), 1.0 / (size * size))


def box_filter(img: np.ndarray, size: int, border: str = "replicate") -> np.ndarray:
    """Filtro de média simples (caixa)."""
    size = check_window(size)
    kernel = np.full(size, 1.0 / size)
    return correlate_separable(img, kernel, kernel, border)


# --------------------------------------------------------------------------- #
# Filtros de estatística de ordem: mínimo, máximo e mediana
# --------------------------------------------------------------------------- #

def _extreme_filter(img: np.ndarray, size: int, border: str, func) -> np.ndarray:
    """Mínimo ou máximo da janela, calculado em duas passadas de uma dimensão."""
    size = check_window(size)
    pad = size // 2
    height, width = img.shape[:2]
    padded = pad2d(img, pad, pad, border)

    vertical = padded[0:height].copy()
    for i in range(1, size):
        func(vertical, padded[i:i + height], out=vertical)

    out = vertical[:, 0:width].copy()
    for j in range(1, size):
        func(out, vertical[:, j:j + width], out=out)
    return out


def min_filter(img: np.ndarray, size: int, border: str = "replicate") -> np.ndarray:
    """Filtro de mínimo: cada pixel recebe o menor valor da vizinhança.

    Escurece a imagem, encolhe regiões claras e elimina ruído do tipo sal
    (pontos brancos isolados).
    """
    return _extreme_filter(img, size, border, np.minimum)


def max_filter(img: np.ndarray, size: int, border: str = "replicate") -> np.ndarray:
    """Filtro de máximo: cada pixel recebe o maior valor da vizinhança.

    Clareia a imagem, expande regiões claras e elimina ruído do tipo pimenta
    (pontos pretos isolados).
    """
    return _extreme_filter(img, size, border, np.maximum)


def _batcher_comparators(count: int):
    """Comparadores ``(i, j)`` da rede de ordenação de Batcher para ``count`` valores.

    Aplicar em sequência "troque os valores das posições i e j se estiverem
    fora de ordem" para todos os pares gerados ordena qualquer lista de
    ``count`` elementos. Por não depender dos dados, a mesma sequência de
    comparações pode ser executada para todos os pixels ao mesmo tempo.
    """
    p = 1
    while p < count:
        k = p
        while k >= 1:
            for j in range(k % p, count - k, 2 * k):
                for i in range(min(k, count - j - k)):
                    if (i + j) // (2 * p) == (i + j + k) // (2 * p):
                        yield i + j, i + j + k
            k //= 2
        p *= 2


@lru_cache(maxsize=None)
def _selection_network(count: int, target: int) -> Tuple[Tuple[int, int, bool, bool], ...]:
    """Rede de Batcher reduzida ao necessário para obter o elemento de posto ``target``.

    A rede completa ordena todos os valores, mas a mediana precisa apenas do
    elemento central. Percorrendo os comparadores de trás para a frente,
    descartam-se os que não influenciam essa posição. Cada item devolvido é
    ``(i, j, usa_minimo, usa_maximo)``.
    """
    needed = {target}
    kept: List[Tuple[int, int, bool, bool]] = []
    for i, j in reversed(list(_batcher_comparators(count))):
        need_low, need_high = i in needed, j in needed
        if need_low or need_high:
            kept.append((i, j, need_low, need_high))
            needed.update((i, j))
    kept.reverse()
    return tuple(kept)


def _run_network(planes: List[np.ndarray], network) -> None:
    """Executa a rede: após cada comparador, ``planes[i] <= planes[j]`` em todo pixel."""
    spare = np.empty_like(planes[0])
    for i, j, need_low, need_high in network:
        low, high = planes[i], planes[j]
        if need_low and need_high:
            np.minimum(low, high, out=spare)
            np.maximum(low, high, out=high)
            planes[i], spare = spare, low
        elif need_low:
            np.minimum(low, high, out=low)
        else:
            np.maximum(low, high, out=high)


def _median_2d(channel: np.ndarray, size: int, border: str) -> np.ndarray:
    pad = size // 2
    height, width = channel.shape
    count = size * size
    middle = count // 2
    network = _selection_network(count, middle)
    padded = pad2d(channel, pad, pad, border)

    out = np.empty_like(channel)
    rows_per_strip = max(1, _STRIP_PIXELS // width)
    for top in range(0, height, rows_per_strip):
        bottom = min(height, top + rows_per_strip)
        # Um "plano" por posição da janela: planes[k] contém, para cada pixel
        # da faixa, o k-ésimo vizinho. Ordenar os planos entre si equivale a
        # ordenar a vizinhança de todos os pixels simultaneamente.
        planes = [
            padded[top + di:bottom + di, dj:dj + width].copy()
            for di in range(size)
            for dj in range(size)
        ]
        _run_network(planes, network)
        out[top:bottom] = planes[middle]
    return out


def median_filter(img: np.ndarray, size: int, border: str = "replicate") -> np.ndarray:
    """Filtro de mediana: cada pixel recebe a mediana da vizinhança.

    A mediana é o valor central dos vizinhos ordenados. Como valores extremos
    isolados nunca ficam no centro da ordenação, o filtro remove ruído
    impulsivo (sal e pimenta) preservando as bordas melhor do que um filtro de
    média de mesmo tamanho.
    """
    size = check_window(size)
    if img.ndim == 2:
        return _median_2d(img, size, border)
    return np.stack([_median_2d(img[..., c], size, border) for c in range(img.shape[2])], axis=-1)


# --------------------------------------------------------------------------- #
# Filtro adaptativo de mediana
# --------------------------------------------------------------------------- #

def _window_stats_at(padded: np.ndarray, rows: np.ndarray, cols: np.ndarray, size: int):
    """Mínimo, mediana e máximo das janelas centradas nos pixels ``(rows, cols)``."""
    count = size * size
    middle = count // 2
    windows = sliding_window_view(padded, (size, size))

    z_min = np.empty(len(rows), dtype=padded.dtype)
    z_med = np.empty(len(rows), dtype=padded.dtype)
    z_max = np.empty(len(rows), dtype=padded.dtype)
    step = max(1, (8 * _STRIP_PIXELS) // count)
    for start in range(0, len(rows), step):
        part = slice(start, start + step)
        values = windows[rows[part], cols[part]].reshape(-1, count)
        values.partition((0, middle, count - 1), axis=1)
        z_min[part] = values[:, 0]
        z_med[part] = values[:, middle]
        z_max[part] = values[:, count - 1]
    return z_min, z_med, z_max


def _adaptive_median_2d(channel: np.ndarray, max_size: int, border: str):
    height, width = channel.shape
    out = channel.copy()
    window_used = np.zeros(channel.shape, dtype=np.uint8)

    # Pixels ainda não resolvidos (no início, todos).
    rows, cols = np.divmod(np.arange(height * width), width)

    for size in range(3, max_size + 1, 2):
        if len(rows) > 0.2 * height * width:
            # Muitos pixels pendentes: é mais rápido filtrar a imagem inteira.
            z_min = min_filter(channel, size, border)[rows, cols]
            z_med = _median_2d(channel, size, border)[rows, cols]
            z_max = max_filter(channel, size, border)[rows, cols]
        else:
            # Poucos pixels pendentes: calcula apenas as janelas necessárias.
            pad = size // 2
            padded = pad2d(channel, pad, pad, border)
            z_min, z_med, z_max = _window_stats_at(padded, rows, cols, size)
        z_xy = channel[rows, cols]

        # Estágio A: a mediana da janela é um impulso (igual ao mínimo ou ao máximo)?
        #   A1 = z_med - z_min > 0  e  A2 = z_med - z_max < 0
        median_is_valid = (z_med > z_min) & (z_med < z_max)
        # Estágio B: o próprio pixel é um impulso?
        #   B1 = z_xy - z_min > 0  e  B2 = z_xy - z_max < 0
        pixel_is_valid = (z_xy > z_min) & (z_xy < z_max)

        last_stage = size + 2 > max_size
        resolved = median_is_valid | last_stage
        # Estágio B aprovado mantém o pixel original. Nos demais casos
        # (pixel é impulso, ou janela máxima atingida) a saída é a mediana.
        value = np.where(median_is_valid & pixel_is_valid, z_xy, z_med)

        out[rows[resolved], cols[resolved]] = value[resolved]
        window_used[rows[resolved], cols[resolved]] = size
        rows, cols = rows[~resolved], cols[~resolved]
        if len(rows) == 0:
            break
    return out, window_used


def adaptive_median_filter(img: np.ndarray, max_size: int, border: str = "replicate"):
    """Filtro adaptativo de mediana (Gonzalez & Woods, seção 5.3.3).

    Para cada pixel, a janela começa em 3 x 3 e cresce até ``max_size``.
    Com ``z_min``, ``z_med`` e ``z_max`` o mínimo, a mediana e o máximo da
    janela atual e ``z_xy`` o valor do pixel::

        Estágio A: se z_min < z_med < z_max, vá para o estágio B;
                   senão aumente a janela; se ela passar de max_size,
                   a saída é z_med.
        Estágio B: se z_min < z_xy < z_max, a saída é z_xy (pixel preservado);
                   senão a saída é z_med.

    Diferente da mediana comum, só altera os pixels identificados como
    impulsos, por isso remove ruído sal e pimenta mesmo em densidades altas
    preservando melhor os detalhes da imagem.

    Retorna ``(imagem filtrada, mapa)``, em que o mapa informa o tamanho da
    janela em que cada pixel foi resolvido.
    """
    max_size = check_window(max_size)
    if img.ndim == 2:
        return _adaptive_median_2d(img, max_size, border)
    results = [_adaptive_median_2d(img[..., c], max_size, border) for c in range(img.shape[2])]
    filtered = np.stack([r[0] for r in results], axis=-1)
    window_used = np.maximum.reduce([r[1] for r in results])
    return filtered, window_used


# --------------------------------------------------------------------------- #
# Aguçamento: máscara de nitidez, Laplaciano e gradiente de Sobel
# --------------------------------------------------------------------------- #

def unsharp_mask(
    img: np.ndarray,
    size: int,
    sigma: float,
    gain: float,
    border: str = "replicate",
    blur: str = "gaussian",
):
    """Máscara de aguçamento (unsharp masking) e filtragem high-boost.

    1. borra a imagem original: ``f_borrada``;
    2. subtrai a versão borrada da original: ``máscara = f - f_borrada``;
    3. soma a máscara ponderada à original: ``g = f + k * máscara``.

    A máscara contém as altas frequências (bordas e detalhes) removidas pelo
    borramento. Com ``k = 1`` tem-se a máscara de nitidez; com ``k > 1``, a
    filtragem high-boost. Retorna ``(g, máscara)`` em ``float64``.
    """
    original = img.astype(np.float64)
    if blur == "box":
        blurred = box_filter(img, size, border)
    else:
        blurred = gaussian_filter(img, size, sigma, border)
    mask = original - blurred
    return original + gain * mask, mask


def laplacian_kernel(size: int = 3, diagonals: bool = False) -> np.ndarray:
    """Máscara do Laplaciano com centro negativo e soma zero.

    Para ``size = 3`` são as máscaras clássicas::

        sem diagonais        com diagonais
         0   1   0            1   1   1
         1  -4   1            1  -8   1
         0   1   0            1   1   1

    Para janelas maiores a mesma ideia é estendida: coeficiente 1 nos vizinhos
    considerados (linha e coluna centrais, ou toda a janela) e, no centro, o
    negativo da quantidade de vizinhos, mantendo a soma igual a zero.
    """
    size = check_window(size)
    center = size // 2
    if diagonals:
        kernel = np.ones((size, size), dtype=np.float64)
        kernel[center, center] = -(size * size - 1)
    else:
        kernel = np.zeros((size, size), dtype=np.float64)
        kernel[center, :] = 1.0
        kernel[:, center] = 1.0
        kernel[center, center] = -2.0 * (size - 1)
    return kernel


def laplacian(img: np.ndarray, size: int = 3, diagonals: bool = False, border: str = "replicate") -> np.ndarray:
    """Laplaciano da imagem (derivada de segunda ordem), em ``float64``.

    Equivale a ``correlate(img, laplacian_kernel(size, diagonals))``, calculado
    com somas de uma dimensão para ser rápido em janelas grandes. O resultado
    é zero em regiões constantes e possui valores positivos e negativos em
    torno das bordas.
    """
    size = check_window(size)
    original = img.astype(np.float64)
    ones = np.ones(size)
    one = np.ones(1)
    if diagonals:
        window_sum = correlate_separable(img, ones, ones, border)
        return window_sum - (size * size) * original
    row_sum = correlate_separable(img, one, ones, border)
    column_sum = correlate_separable(img, ones, one, border)
    return row_sum + column_sum - (2.0 * size) * original


def laplacian_sharpen(
    img: np.ndarray, size: int = 3, diagonals: bool = False, gain: float = 1.0, border: str = "replicate"
):
    """Realce por Laplaciano: ``g = f - c * laplaciano(f)``.

    Como a máscara usada tem centro negativo, o Laplaciano é subtraído da
    imagem (equação 3.6-7 de Gonzalez & Woods com constante -1). Isso reforça
    as transições de intensidade, deixando bordas e detalhes mais nítidos.
    Retorna ``(g, laplaciano)`` em ``float64``.
    """
    lap = laplacian(img, size, diagonals, border)
    return img.astype(np.float64) - gain * lap, lap


def _binomial(order: int) -> np.ndarray:
    """Linha ``order`` do triângulo de Pascal (``order + 1`` coeficientes)."""
    row = np.ones(1, dtype=np.float64)
    for _ in range(order):
        row = np.convolve(row, [1.0, 1.0])
    return row


def sobel_kernels_1d(size: int = 3) -> Tuple[np.ndarray, np.ndarray]:
    """Vetores de suavização e de derivada que compõem as máscaras de Sobel.

    Para ``size = 3``: suavização ``[1, 2, 1]`` e derivada ``[-1, 0, 1]``.
    Para janelas maiores usa-se a generalização por coeficientes binomiais,
    por exemplo ``[1, 4, 6, 4, 1]`` e ``[-1, -2, 0, 2, 1]`` para ``size = 5``.
    """
    size = check_window(size)
    smooth = _binomial(size - 1)
    derivative = np.convolve(_binomial(size - 2), [-1.0, 1.0])
    return smooth, derivative


def sobel_kernels(size: int = 3) -> Tuple[np.ndarray, np.ndarray]:
    """Máscaras de Sobel 2D ``(vertical, horizontal)``.

    Para ``size = 3``::

        derivada vertical        derivada horizontal
         -1  -2  -1               -1   0   1
          0   0   0               -2   0   2
          1   2   1               -1   0   1

    A primeira responde a variações ao longo das linhas (bordas horizontais)
    e a segunda a variações ao longo das colunas (bordas verticais).
    """
    smooth, derivative = sobel_kernels_1d(size)
    return np.outer(derivative, smooth), np.outer(smooth, derivative)


def sobel(img: np.ndarray, size: int = 3, border: str = "replicate") -> Tuple[np.ndarray, np.ndarray]:
    """Componentes do gradiente de Sobel ``(vertical, horizontal)`` em ``float64``."""
    smooth, derivative = sobel_kernels_1d(size)
    vertical = correlate_separable(img, derivative, smooth, border)
    horizontal = correlate_separable(img, smooth, derivative, border)
    return vertical, horizontal


def gradient_magnitude(vertical: np.ndarray, horizontal: np.ndarray, mode: str = "euclidean") -> np.ndarray:
    """Magnitude do gradiente a partir dos dois componentes.

    * ``"euclidean"``: ``M = sqrt(gx² + gy²)``;
    * ``"absolute"``: ``M ~ |gx| + |gy|`` (aproximação mais barata).
    """
    if mode == "absolute":
        return np.abs(vertical) + np.abs(horizontal)
    return np.hypot(vertical, horizontal)
