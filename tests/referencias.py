"""Implementações de referência dos processos, independentes do pacote ``pdi``.

Servem para conferir o que a interface mostra. Cada função segue a definição
do livro (Gonzalez & Woods) da forma mais direta possível, sem nenhuma das
otimizações do programa:

* filtros espaciais calculados janela a janela, com a máscara completa;
* filtragem em frequência com a DFT complexa e a centralização por
  ``(-1)^(x+y)`` descrita no livro;
* HSV com frações exatas (sem erro de ponto flutuante);
* filtro adaptativo de mediana pixel a pixel, como no algoritmo do livro.

Este módulo não importa nada de ``pdi``: um erro no programa não pode se
repetir aqui por compartilhamento de código.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Callable, List, Optional, Tuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

# Nomes das opções de borda da interface e o modo equivalente de np.pad.
BORDAS = {"replicate": "edge", "zero": "constant", "reflect": "symmetric"}


# --------------------------------------------------------------------------- #
# Auxiliares
# --------------------------------------------------------------------------- #

def para_8_bits(valores) -> np.ndarray:
    """Arredonda para o inteiro mais próximo e satura em [0, 255]."""
    return np.clip(np.rint(np.asarray(valores, dtype=np.float64)), 0, 255).astype(np.uint8)


def ajuste_min_max(valores) -> np.ndarray:
    """Equações 2.6-10 e 2.6-11 do livro: menor valor vira 0 e maior vira 255."""
    v = np.asarray(valores, dtype=np.float64)
    menor, maior = float(v.min()), float(v.max())
    if maior == menor:
        return np.zeros(v.shape, dtype=np.uint8)
    return para_8_bits((v - menor) * 255.0 / (maior - menor))


def canal_a_canal(funcao: Callable[[np.ndarray], np.ndarray], img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return funcao(img)
    return np.stack([funcao(img[..., c]) for c in range(img.shape[2])], axis=-1)


def _por_tabela(img: np.ndarray, nivel: Callable[[int], float]) -> np.ndarray:
    tabela = para_8_bits([nivel(r) for r in range(256)])
    return tabela[img]


def cinza(img: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Luminância BT.601, 0,299 R + 0,587 G + 0,114 B, calculada com inteiros.

    Devolve ``(menor valor aceito, maior valor aceito)``: diferem só quando o
    valor exato termina em ,5 (empate, em que os dois vizinhos são corretos).
    """
    r, g, b = (img[..., c].astype(np.int64) for c in range(3))
    quociente, resto = np.divmod(299 * r + 587 * g + 114 * b, 1000)
    baixo = quociente + (resto > 500)
    alto = quociente + (resto >= 500)
    return baixo.astype(np.uint8), alto.astype(np.uint8)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    erro = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return math.inf if erro == 0 else 10.0 * math.log10(255.0 ** 2 / erro)


def otsu(img: np.ndarray) -> float:
    """Limiar de Otsu por busca exaustiva da maior variância entre classes."""
    p = np.bincount(img.ravel(), minlength=256) / img.size
    niveis = np.arange(256)
    melhores, maior = [], -1.0
    for k in range(255):
        w0, w1 = p[: k + 1].sum(), p[k + 1:].sum()
        if w0 == 0 or w1 == 0:
            continue
        m0 = (niveis[: k + 1] * p[: k + 1]).sum() / w0
        m1 = (niveis[k + 1:] * p[k + 1:]).sum() / w1
        variancia = w0 * w1 * (m0 - m1) ** 2
        if variancia > maior * (1 + 1e-12):
            melhores, maior = [k], variancia
        elif abs(variancia - maior) <= maior * 1e-12:
            melhores.append(k)
    return float(np.mean(melhores)) if melhores else 0.0


# --------------------------------------------------------------------------- #
# Cor
# --------------------------------------------------------------------------- #

def componentes_rgb(img: np.ndarray) -> List[np.ndarray]:
    return [img[..., 0].copy(), img[..., 1].copy(), img[..., 2].copy()]


def _arredondamentos(x: Fraction) -> Tuple[int, int]:
    """Inteiros corretos para ``x``: o mais próximo, ou os dois vizinhos se ``x`` termina em ,5."""
    base = math.floor(x)
    resto = x - base
    if resto == Fraction(1, 2):
        return base, base + 1
    valor = base + 1 if resto > Fraction(1, 2) else base
    return valor, valor


def componentes_hsv(img: np.ndarray) -> List[Tuple[np.ndarray, np.ndarray]]:
    """H, S e V em 8 bits calculados com frações exatas (H de 0 a 360 graus vira 0 a 255).

    Para cada canal devolve ``(menor valor aceito, maior valor aceito)``. Os dois
    só diferem nos empates exatos (por exemplo H = 60 graus, que vale 42,5 em
    8 bits), em que arredondar para cima ou para baixo é igualmente correto.
    """
    cores, inverso = np.unique(img.reshape(-1, 3), axis=0, return_inverse=True)
    inverso = np.asarray(inverso).reshape(-1)
    limites = np.zeros((len(cores), 3, 2), dtype=np.int64)
    for i, (r, g, b) in enumerate(cores.tolist()):
        maior, menor = max(r, g, b), min(r, g, b)
        delta = maior - menor
        if delta == 0:
            graus = Fraction(0)
        elif maior == r:
            graus = Fraction(60 * (g - b), delta) % 360
        elif maior == g:
            graus = Fraction(60 * (b - r), delta) + 120
        else:
            graus = Fraction(60 * (r - g), delta) + 240
        h = graus * Fraction(255, 360)
        s = Fraction(255 * delta, maior) if maior > 0 else Fraction(0)
        for canal, valor in enumerate((h, s, Fraction(maior))):
            limites[i, canal] = _arredondamentos(valor)
    forma = img.shape[:2]
    return [
        (limites[inverso, c, 0].reshape(forma).astype(np.uint8),
         limites[inverso, c, 1].reshape(forma).astype(np.uint8))
        for c in range(3)
    ]


# --------------------------------------------------------------------------- #
# Transformações de intensidade
# --------------------------------------------------------------------------- #

def limiarizacao(img: np.ndarray, k: int) -> np.ndarray:
    return np.where(img > k, 255, 0).astype(np.uint8)


def logaritmica(img: np.ndarray, c: float, escala: str = "full", base: str = "e") -> np.ndarray:
    b = {"e": math.e, "10": 10.0, "2": 2.0}[base]
    if escala == "full":
        return _por_tabela(img, lambda r: c * math.log(1 + r, b))
    return _por_tabela(img, lambda r: c * math.log(1 + r / 255.0, b) * 255.0)


def potencia(img: np.ndarray, c: float, gama: float) -> np.ndarray:
    return _por_tabela(img, lambda r: c * (r / 255.0) ** gama * 255.0)


def equalizacao(img: np.ndarray, menor_para_zero: bool = False) -> np.ndarray:
    """s_k = (L - 1) * soma de p_r(r_j) para j = 0..k (fórmula do livro).

    Com ``menor_para_zero``: s_k = (L - 1) (n_k - n_min) / (N - n_min), em que
    n_k é a contagem acumulada até r_k e n_min a do menor nível presente.
    """
    contagem = np.bincount(img.ravel(), minlength=256)
    total = img.size
    menor = int(np.flatnonzero(contagem)[0])
    n_min = int(contagem[menor])
    acumulado, tabela = 0, []
    for k in range(256):
        acumulado += int(contagem[k])
        if not menor_para_zero:
            tabela.append(255.0 * acumulado / total)
        elif total == n_min or k < menor:
            tabela.append(0.0)
        else:
            tabela.append(255.0 * (acumulado - n_min) / (total - n_min))
    return para_8_bits(tabela)[img]


def fatiamento(img: np.ndarray, a: int, b: int, preservar: bool, realce: int = 255) -> np.ndarray:
    a, b = min(a, b), max(a, b)
    saida = img.copy() if preservar else np.zeros_like(img)
    saida[(img >= a) & (img <= b)] = realce
    return saida


# --------------------------------------------------------------------------- #
# Filtragem espacial
# --------------------------------------------------------------------------- #

def janelas(canal: np.ndarray, n: int, borda: str) -> np.ndarray:
    """Todas as vizinhanças n x n do canal: formato (M, N, n, n)."""
    estendida = np.pad(canal, n // 2, mode=BORDAS[borda])
    return sliding_window_view(estendida, (n, n))


def correlacao(canal: np.ndarray, mascara: np.ndarray, borda: str) -> np.ndarray:
    """g(x, y) = soma de w(s, t) f(x + s, y + t), com a máscara inteira em cada pixel."""
    vizinhancas = janelas(canal.astype(np.float64), mascara.shape[0], borda)
    return np.einsum("ijkl,kl->ij", vizinhancas, mascara)


def mascara_gaussiana(n: int, sigma: float) -> np.ndarray:
    eixo = np.arange(n) - n // 2
    s, t = np.meshgrid(eixo, eixo, indexing="ij")
    w = np.exp(-(s ** 2 + t ** 2) / (2.0 * sigma ** 2))
    return w / w.sum()


def suavizacao_gaussiana(img: np.ndarray, n: int, sigma: float, borda: str = "replicate") -> np.ndarray:
    w = mascara_gaussiana(n, sigma)
    return canal_a_canal(lambda c: correlacao(c, w, borda), img)


def filtro_gaussiano(img: np.ndarray, n: int, sigma: float, borda: str = "replicate") -> np.ndarray:
    return para_8_bits(suavizacao_gaussiana(img, n, sigma, borda))


def _estatistica_de_ordem(img: np.ndarray, n: int, borda: str, estatistica) -> np.ndarray:
    def um(canal):
        valores = janelas(canal, n, borda).reshape(canal.shape[0], canal.shape[1], n * n)
        return estatistica(valores).astype(np.uint8)

    return canal_a_canal(um, img)


def mediana(img: np.ndarray, n: int, borda: str = "replicate") -> np.ndarray:
    return _estatistica_de_ordem(img, n, borda, lambda v: np.median(v, axis=-1))


def minimo(img: np.ndarray, n: int, borda: str = "replicate") -> np.ndarray:
    return _estatistica_de_ordem(img, n, borda, lambda v: v.min(axis=-1))


def maximo(img: np.ndarray, n: int, borda: str = "replicate") -> np.ndarray:
    return _estatistica_de_ordem(img, n, borda, lambda v: v.max(axis=-1))


def agucamento(img, k: float, n: int, sigma: float, borda="replicate", suavizacao="gaussian") -> np.ndarray:
    """g = f + k (f - f_borrada)."""
    f = img.astype(np.float64)
    if suavizacao == "gaussian":
        borrada = suavizacao_gaussiana(img, n, sigma, borda)
    else:
        media = np.full((n, n), 1.0 / (n * n))
        borrada = canal_a_canal(lambda c: correlacao(c, media, borda), img)
    return para_8_bits(f + k * (f - borrada))


def mascara_laplaciana(n: int, diagonais: bool) -> np.ndarray:
    if n == 3:
        if diagonais:
            return np.array([[1, 1, 1], [1, -8, 1], [1, 1, 1]], dtype=np.float64)
        return np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)
    # Extensão para janelas maiores (convenção do programa): soma zero.
    centro = n // 2
    if diagonais:
        w = np.ones((n, n))
        w[centro, centro] = -(n * n - 1)
    else:
        w = np.zeros((n, n))
        w[centro, :] = 1.0
        w[:, centro] = 1.0
        w[centro, centro] = -2.0 * (n - 1)
    return w


def realce_laplaciano(img, n: int, diagonais: bool, c: float, borda="replicate") -> List[np.ndarray]:
    """[imagem realçada g = f - c * laplaciano, Laplaciano ajustado para 0..255]."""
    w = mascara_laplaciana(n, diagonais)
    lap = canal_a_canal(lambda canal: correlacao(canal, w, borda), img)
    return [para_8_bits(img.astype(np.float64) - c * lap), ajuste_min_max(lap)]


def mascaras_sobel(n: int) -> Tuple[np.ndarray, np.ndarray]:
    """(derivada ao longo das linhas, derivada ao longo das colunas)."""
    def comb(a, b):
        return math.comb(a, b) if 0 <= b <= a else 0

    suave = np.array([comb(n - 1, i) for i in range(n)], dtype=np.float64)
    derivada = np.array([comb(n - 2, i - 1) - comb(n - 2, i) for i in range(n)], dtype=np.float64)
    return np.outer(derivada, suave), np.outer(suave, derivada)


def gradiente_sobel(img, n: int, magnitude="euclidean", ajuste="rescale", borda="replicate") -> np.ndarray:
    vertical, horizontal = mascaras_sobel(n)
    gx = canal_a_canal(lambda c: correlacao(c, vertical, borda), img)
    gy = canal_a_canal(lambda c: correlacao(c, horizontal, borda), img)
    m = np.hypot(gx, gy) if magnitude == "euclidean" else np.abs(gx) + np.abs(gy)
    return ajuste_min_max(m) if ajuste == "rescale" else para_8_bits(m)


# --------------------------------------------------------------------------- #
# Filtragem em frequência (procedimento da seção 4.7.3 do livro)
# --------------------------------------------------------------------------- #

def filtro_frequencia(
    img, tipo: str, d0: float, passa_alta: bool = False, ordem: int = 1,
    preencher: bool = True, ajuste: str = "clip",
) -> np.ndarray:
    def um(canal):
        m, n = canal.shape
        p, q = (2 * m, 2 * n) if preencher else (m, n)
        fp = np.zeros((p, q))
        fp[:m, :n] = canal
        u = np.arange(p)[:, None]
        v = np.arange(q)[None, :]
        d = np.sqrt((u - p // 2) ** 2 + (v - q // 2) ** 2)
        with np.errstate(divide="ignore", over="ignore"):
            if tipo == "gaussiano":
                h = 1.0 - np.exp(-d ** 2 / (2 * d0 ** 2)) if passa_alta else np.exp(-d ** 2 / (2 * d0 ** 2))
            elif passa_alta:
                h = 1.0 / (1.0 + (d0 / d) ** (2 * ordem))        # D = 0 resulta em H = 0
            else:
                h = 1.0 / (1.0 + (d / d0) ** (2 * ordem))
        if p % 2 == 0 and q % 2 == 0:
            sinal = (-1.0) ** (u + v)                            # centraliza o espectro
            g = np.real(np.fft.ifft2(h * np.fft.fft2(fp * sinal))) * sinal
        else:
            g = np.real(np.fft.ifft2(np.fft.ifftshift(h * np.fft.fftshift(np.fft.fft2(fp)))))
        return g[:m, :n]

    g = canal_a_canal(um, img)
    return ajuste_min_max(g) if ajuste == "rescale" else para_8_bits(g)


# --------------------------------------------------------------------------- #
# Restauração
# --------------------------------------------------------------------------- #

def mediana_adaptativa(
    img: np.ndarray, smax: int, borda: str = "replicate",
    regiao: Optional[Tuple[slice, slice]] = None,
) -> np.ndarray:
    """Algoritmo da seção 5.3.3, pixel a pixel.

    ``regiao`` limita o cálculo a um trecho (linhas, colunas) da imagem, para
    conferir imagens grandes sem esperar o cálculo de todos os pixels.
    """
    def um(canal):
        p = smax // 2
        estendida = np.pad(canal, p, mode=BORDAS[borda]).astype(np.int64)
        linhas, colunas = regiao if regiao is not None else (slice(None), slice(None))
        ys = range(canal.shape[0])[linhas]
        xs = range(canal.shape[1])[colunas]
        saida = np.empty((len(ys), len(xs)), dtype=np.uint8)
        for i, y in enumerate(ys):
            for j, x in enumerate(xs):
                zxy = int(canal[y, x])
                tamanho = 3
                while True:
                    r = tamanho // 2
                    janela = estendida[y + p - r:y + p + r + 1, x + p - r:x + p + r + 1]
                    zmin, zmax = int(janela.min()), int(janela.max())
                    zmed = int(np.median(janela))
                    if zmin < zmed < zmax:                       # estágio A
                        saida[i, j] = zxy if zmin < zxy < zmax else zmed   # estágio B
                        break
                    tamanho += 2
                    if tamanho > smax:
                        saida[i, j] = zmed
                        break
        return saida

    return canal_a_canal(um, img)
