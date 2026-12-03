"""Testes de ponta a ponta: o programa operado pela interface, como um usuário.

Cada caso abre uma imagem pelo botão Abrir, clica no processo na lista,
digita os parâmetros nos campos, clica em Aplicar e confere:

* a(s) imagem(ns) exibida(s) contra a implementação de referência
  (``referencias.py``, escrita sem usar o código do programa);
* o arquivo PNG salvo pelo botão da imagem de saída;
* os histogramas mostrados no painel de dados.

Rodam sem abrir janelas na tela (plataforma offscreen do Qt).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PIL import Image  # noqa: E402
from PySide6.QtCore import QMimeData, QPoint, QPointF, Qt, QTimer, QUrl  # noqa: E402
from PySide6.QtGui import QDragEnterEvent, QDropEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

import referencias as R  # noqa: E402
from interface_driver import UsuarioSimulado, processar_eventos, resposta_do_dialogo  # noqa: E402
from pdi import processes as P  # noqa: E402
from pdi.ui import theme  # noqa: E402
from pdi.ui.app import create_application  # noqa: E402
from pdi.ui.main_window import MainWindow  # noqa: E402

EXEMPLOS = Path(__file__).resolve().parents[1] / "exemplos"
PADDING = "Preencher com zeros (P = 2M, Q = 2N)"


# --------------------------------------------------------------------------- #
# Ambiente
# --------------------------------------------------------------------------- #

@pytest.fixture(scope="module")
def app():
    aplicacao = create_application(["teste"])
    theme.apply("light")
    return aplicacao


@pytest.fixture
def janela(app):
    principal = MainWindow(persist=False)
    principal.resize(1280, 752)
    principal.show()
    processar_eventos(30)
    yield principal
    principal.close()
    processar_eventos(10)


@pytest.fixture
def usuario(janela):
    return UsuarioSimulado(janela)


@pytest.fixture(scope="module")
def imagens(tmp_path_factory):
    """Imagens de teste: os exemplos do projeto e recortes de tamanho ímpar e com ruído."""
    pasta = tmp_path_factory.mktemp("imagens")
    cinza = np.array(Image.open(EXEMPLOS / "cena_cinza.png"))
    cor = np.array(Image.open(EXEMPLOS / "cena_colorida.png").convert("RGB"))
    caminhos = {
        "cinza": EXEMPLOS / "cena_cinza.png",
        "contraste": EXEMPLOS / "baixo_contraste.png",
        "cor": EXEMPLOS / "cena_colorida.png",
    }

    def salvar(nome, matriz):
        caminho = pasta / f"{nome}.png"
        Image.fromarray(matriz).save(caminho)
        caminhos[nome] = caminho

    salvar("cinza_impar", cinza[100:357, 60:361])        # 257 x 301
    salvar("cor_impar", cor[150:361, 200:373])           # 211 x 173
    gerador = np.random.default_rng(2024)
    pequena = cinza[40:152, 300:436].copy()              # 112 x 136, com 30 % de impulsos
    sorteio = gerador.random(pequena.shape)
    pequena[sorteio < 0.15] = 0
    pequena[sorteio > 0.85] = 255
    salvar("ruidosa", pequena)
    cor_pequena = cor[60:140, 40:140].copy()             # 80 x 100, com 20 % de impulsos
    sorteio = gerador.random(cor_pequena.shape[:2])
    cor_pequena[sorteio < 0.1] = 0
    cor_pequena[sorteio > 0.9] = 255
    salvar("cor_ruidosa", cor_pequena)
    return caminhos


def ler_png(caminho) -> np.ndarray:
    with Image.open(caminho) as imagem:
        if imagem.mode not in ("L", "RGB"):
            imagem = imagem.convert("RGB")
        return np.array(imagem)


# --------------------------------------------------------------------------- #
# Comparações e formatação
# --------------------------------------------------------------------------- #

def comparar(obtida: np.ndarray, esperada, tolerancia: int, contexto: str) -> None:
    """Exata, ou com no máximo ``tolerancia`` níveis em no máximo 0,1 % dos pixels.

    A tolerância de 1 nível cobre apenas o arredondamento de valores que caem
    a um fio de x,5 quando o cálculo em ponto flutuante é feito em outra ordem.
    ``esperada`` também pode ser um par (mínimo, máximo) aceito em cada pixel.
    """
    assert obtida.dtype == np.uint8, f"{contexto}: tipo {obtida.dtype}"
    if isinstance(esperada, tuple):
        baixo, alto = esperada
        assert obtida.shape == baixo.shape, f"{contexto}: formato {obtida.shape} != {baixo.shape}"
        fora = (obtida < baixo) | (obtida > alto)
        assert not fora.any(), f"{contexto}: {int(fora.sum())} pixels fora do valor exato"
        return
    assert obtida.shape == esperada.shape, f"{contexto}: formato {obtida.shape} != {esperada.shape}"
    diferenca = np.abs(obtida.astype(np.int16) - esperada.astype(np.int16))
    diferentes = int(np.count_nonzero(diferenca))
    resumo = f"{contexto}: {diferentes} pixels diferentes, diferença máxima {int(diferenca.max())}"
    assert int(diferenca.max()) <= tolerancia, resumo
    assert diferentes <= 0.001 * diferenca.size, resumo


def histograma(imagem: np.ndarray) -> np.ndarray:
    if imagem.ndim == 2:
        return np.bincount(imagem.ravel(), minlength=256)
    return np.stack([np.bincount(imagem[..., c].ravel(), minlength=256) for c in range(3)])


def numero(valor: float, casas: int) -> str:
    return f"{valor:.{casas}f}".replace(".", ",")


def porcentagem(fracao: float) -> str:
    return numero(100.0 * fracao, 2) + " %"


def decibeis(valor: float) -> str:
    return "∞ (imagens idênticas)" if math.isinf(valor) else numero(valor, 2) + " dB"


# --------------------------------------------------------------------------- #
# Casos: processo, parâmetros digitados e resultado esperado
# --------------------------------------------------------------------------- #

@dataclass
class Caso:
    nome: str
    imagem: str
    processo: str
    passos: Tuple[Tuple[str, object], ...]
    referencia: Callable[[np.ndarray], list]
    tolerancia: int = 0
    titulos: Optional[Tuple[str, ...]] = None
    marcas: list = field(default_factory=list)


def uma(funcao):
    """Adapta uma referência de saída única para a lista de saídas."""
    return lambda f: [funcao(f)]


TITULOS_RGB = ("Canal R (vermelho)", "Canal G (verde)", "Canal B (azul)")
TITULOS_HSV = ("Canal H (matiz)", "Canal S (saturação)", "Canal V (valor)")
TITULOS_LAPLACIANO = ("Imagem realçada", "Laplaciano ajustado")

CASOS = [
    # ------------------------------------------------------------------ cor
    Caso("RGB, colorida", "cor", "Decomposição RGB", (), R.componentes_rgb, titulos=TITULOS_RGB),
    Caso("RGB, colorida de tamanho ímpar", "cor_impar", "Decomposição RGB", (), R.componentes_rgb),
    Caso("HSV, colorida", "cor", "Decomposição HSV", (), R.componentes_hsv, titulos=TITULOS_HSV),
    Caso("HSV, colorida de tamanho ímpar", "cor_impar", "Decomposição HSV", (), R.componentes_hsv),
    # -------------------------------------------------------- limiarização
    Caso("limiar k=100", "cinza", "Limiarização", (("Limiar k", 100),), uma(lambda f: R.limiarizacao(f, 100))),
    Caso("limiar k=0", "cinza", "Limiarização", (("Limiar k", 0),), uma(lambda f: R.limiarizacao(f, 0))),
    Caso("limiar k=255", "cinza", "Limiarização", (("Limiar k", 255),), uma(lambda f: R.limiarizacao(f, 255))),
    Caso("limiar padrão, tamanho ímpar", "cinza_impar", "Limiarização", (), uma(lambda f: R.limiarizacao(f, 127))),
    # ------------------------------------------------------- logarítmica
    Caso("log c padrão", "cinza", "Transformação logarítmica", (), uma(lambda f: R.logaritmica(f, 45.99))),
    Caso("log c=30", "cinza", "Transformação logarítmica", (("Ganho c", 30),),
         uma(lambda f: R.logaritmica(f, 30))),
    Caso("log c=100 satura os claros", "cinza", "Transformação logarítmica", (("Ganho c", 100),),
         uma(lambda f: R.logaritmica(f, 100))),
    Caso("log escala [0, 1] com c=1", "cinza", "Transformação logarítmica",
         (("Escala de r", "Normalizada em [0, 1]"), ("Ganho c", 1)),
         uma(lambda f: R.logaritmica(f, 1, "unit"))),
    Caso("log base 10 com c reajustado", "cinza", "Transformação logarítmica",
         (("Base do logaritmo", "Base 10"),), uma(lambda f: R.logaritmica(f, 105.89, "full", "10"))),
    Caso("log c padrão, colorida", "cor", "Transformação logarítmica", (), uma(lambda f: R.logaritmica(f, 45.99))),
    # ---------------------------------------------------------- potência
    Caso("gama 0,4", "cinza", "Transformação de potência (gama)", (("Gama γ", 0.4),),
         uma(lambda f: R.potencia(f, 1, 0.4))),
    Caso("gama 2,5", "cinza", "Transformação de potência (gama)", (("Gama γ", 2.5),),
         uma(lambda f: R.potencia(f, 1, 2.5))),
    Caso("gama 1 e c 1 é a identidade", "cinza", "Transformação de potência (gama)", (("Gama γ", 1),),
         uma(lambda f: f.copy())),
    Caso("c 1,5 com gama 1 satura", "cinza", "Transformação de potência (gama)",
         (("Ganho c", 1.5), ("Gama γ", 1)), uma(lambda f: R.potencia(f, 1.5, 1))),
    Caso("gama mínimo 0,04", "cinza", "Transformação de potência (gama)", (("Gama γ", 0.04),),
         uma(lambda f: R.potencia(f, 1, 0.04))),
    Caso("gama máximo 25", "cinza", "Transformação de potência (gama)", (("Gama γ", 25),),
         uma(lambda f: R.potencia(f, 1, 25))),
    Caso("gama 0,6, colorida", "cor", "Transformação de potência (gama)", (("Gama γ", 0.6),),
         uma(lambda f: R.potencia(f, 1, 0.6))),
    # -------------------------------------------------------- equalização
    Caso("equalização, baixo contraste", "contraste", "Equalização de histograma", (), uma(R.equalizacao)),
    Caso("equalização, cena", "cinza", "Equalização de histograma", (), uma(R.equalizacao)),
    Caso("equalização, tamanho ímpar", "cinza_impar", "Equalização de histograma", (), uma(R.equalizacao)),
    Caso("equalização levando o menor nível a 0", "contraste", "Equalização de histograma",
         (("Levar o menor nível a 0", True),), uma(lambda f: R.equalizacao(f, menor_para_zero=True))),
    # --------------------------------------------------------- fatiamento
    Caso("fatiamento [100, 150] com fundo zero", "cinza", "Fatiamento por intensidade",
         (("Limite inferior A", 100), ("Limite superior B", 150)),
         uma(lambda f: R.fatiamento(f, 100, 150, False))),
    Caso("fatiamento [100, 150] com fundo preservado", "cinza", "Fatiamento por intensidade",
         (("Limite inferior A", 100), ("Limite superior B", 150), ("Fundo", "Preservar")),
         uma(lambda f: R.fatiamento(f, 100, 150, True))),
    Caso("fatiamento [50, 90] preservado com realce 0", "cinza", "Fatiamento por intensidade",
         (("Limite inferior A", 50), ("Limite superior B", 90), ("Fundo", "Preservar"), ("Valor de realce", 0)),
         uma(lambda f: R.fatiamento(f, 50, 90, True, 0))),
    Caso("fatiamento de um único nível", "cinza", "Fatiamento por intensidade",
         (("Limite inferior A", 128), ("Limite superior B", 128)),
         uma(lambda f: R.fatiamento(f, 128, 128, False))),
    # ---------------------------------------------------------- gaussiano
    Caso("gaussiano 5x5 σ=1 (padrão)", "cinza", "Filtro de média gaussiana", (),
         uma(lambda f: R.filtro_gaussiano(f, 5, 1.0)), 1),
    Caso("gaussiano 7x7 σ=2", "cinza", "Filtro de média gaussiana",
         (("Tamanho da janela", 7), ("Desvio padrão σ", 2)), uma(lambda f: R.filtro_gaussiano(f, 7, 2.0)), 1),
    Caso("gaussiano 3x3 σ=0,5", "cinza", "Filtro de média gaussiana",
         (("Tamanho da janela", 3), ("Desvio padrão σ", 0.5)), uma(lambda f: R.filtro_gaussiano(f, 3, 0.5)), 1),
    Caso("gaussiano 15x15 σ=3 com borda zero", "cinza", "Filtro de média gaussiana",
         (("Tamanho da janela", 15), ("Desvio padrão σ", 3), ("Tratamento de borda", "Preencher com zeros")),
         uma(lambda f: R.filtro_gaussiano(f, 15, 3.0, "zero")), 1),
    Caso("gaussiano 5x5 σ=1,5 espelhado, colorida", "cor", "Filtro de média gaussiana",
         (("Desvio padrão σ", 1.5), ("Tratamento de borda", "Espelhar a imagem")),
         uma(lambda f: R.filtro_gaussiano(f, 5, 1.5, "reflect")), 1),
    Caso("gaussiano 9x9 σ=1,8, tamanho ímpar", "cinza_impar", "Filtro de média gaussiana",
         (("Tamanho da janela", 9), ("Desvio padrão σ", 1.8)), uma(lambda f: R.filtro_gaussiano(f, 9, 1.8)), 1),
    # ------------------------------------------------- mediana, mín, máx
    Caso("mediana 3x3", "cinza", "Filtro de mediana", (), uma(lambda f: R.mediana(f, 3))),
    Caso("mediana 5x5", "cinza", "Filtro de mediana", (("Tamanho da janela", 5),), uma(lambda f: R.mediana(f, 5))),
    Caso("mediana 9x9", "cinza", "Filtro de mediana", (("Tamanho da janela", 9),), uma(lambda f: R.mediana(f, 9))),
    Caso("mediana 5x5, colorida", "cor", "Filtro de mediana", (("Tamanho da janela", 5),),
         uma(lambda f: R.mediana(f, 5))),
    Caso("mediana 3x3 com borda zero, tamanho ímpar", "cinza_impar", "Filtro de mediana",
         (("Tratamento de borda", "Preencher com zeros"),), uma(lambda f: R.mediana(f, 3, "zero"))),
    Caso("mediana 7x7 espelhada, colorida de tamanho ímpar", "cor_impar", "Filtro de mediana",
         (("Tamanho da janela", 7), ("Tratamento de borda", "Espelhar a imagem")),
         uma(lambda f: R.mediana(f, 7, "reflect"))),
    Caso("mediana 3x3 sobre sal e pimenta", "ruidosa", "Filtro de mediana", (), uma(lambda f: R.mediana(f, 3))),
    Caso("mínimo 3x3", "cinza", "Filtro de mínimo", (), uma(lambda f: R.minimo(f, 3))),
    Caso("mínimo 7x7, colorida", "cor", "Filtro de mínimo", (("Tamanho da janela", 7),),
         uma(lambda f: R.minimo(f, 7))),
    Caso("mínimo 5x5 com borda zero", "cinza", "Filtro de mínimo",
         (("Tamanho da janela", 5), ("Tratamento de borda", "Preencher com zeros")),
         uma(lambda f: R.minimo(f, 5, "zero"))),
    Caso("máximo 3x3", "cinza", "Filtro de máximo", (), uma(lambda f: R.maximo(f, 3))),
    Caso("máximo 7x7, colorida", "cor", "Filtro de máximo", (("Tamanho da janela", 7),),
         uma(lambda f: R.maximo(f, 7))),
    Caso("máximo 5x5 espelhado", "cinza", "Filtro de máximo",
         (("Tamanho da janela", 5), ("Tratamento de borda", "Espelhar a imagem")),
         uma(lambda f: R.maximo(f, 5, "reflect"))),
    # --------------------------------------------------------- aguçamento
    Caso("aguçamento k=1 5x5 σ=1 (padrão)", "cinza", "Máscara de aguçamento", (),
         uma(lambda f: R.agucamento(f, 1.0, 5, 1.0)), 1),
    Caso("high-boost k=3 σ=1,5", "cinza", "Máscara de aguçamento",
         (("Ganho k", 3), ("Desvio padrão σ", 1.5)), uma(lambda f: R.agucamento(f, 3.0, 5, 1.5)), 1),
    Caso("aguçamento com média simples 3x3", "cinza", "Máscara de aguçamento",
         (("Tamanho da janela", 3), ("Suavização", "Média simples")),
         uma(lambda f: R.agucamento(f, 1.0, 3, 1.0, suavizacao="box")), 1),
    Caso("aguçamento k=2, colorida", "cor", "Máscara de aguçamento", (("Ganho k", 2),),
         uma(lambda f: R.agucamento(f, 2.0, 5, 1.0)), 1),
    Caso("aguçamento k=0 não altera a imagem", "cinza", "Máscara de aguçamento", (("Ganho k", 0),),
         uma(lambda f: f.copy())),
    # --------------------------------------------------------- Laplaciano
    Caso("Laplaciano 3x3 com 4 vizinhos (padrão)", "cinza", "Realce por Laplaciano", (),
         lambda f: R.realce_laplaciano(f, 3, False, 1.0), 1, TITULOS_LAPLACIANO),
    Caso("Laplaciano 3x3 com 8 vizinhos", "cinza", "Realce por Laplaciano",
         (("Vizinhança", "8 vizinhos (com diagonais)"),), lambda f: R.realce_laplaciano(f, 3, True, 1.0), 1),
    Caso("Laplaciano 5x5 com c=0,5", "cinza", "Realce por Laplaciano",
         (("Tamanho da janela", 5), ("Ganho c", 0.5)), lambda f: R.realce_laplaciano(f, 5, False, 0.5), 1),
    Caso("Laplaciano com 8 vizinhos, colorida", "cor", "Realce por Laplaciano",
         (("Vizinhança", "8 vizinhos (com diagonais)"),), lambda f: R.realce_laplaciano(f, 3, True, 1.0), 1),
    Caso("Laplaciano com c=0 não altera a imagem", "cinza", "Realce por Laplaciano", (("Ganho c", 0),),
         lambda f: [f.copy(), R.realce_laplaciano(f, 3, False, 0.0)[1]], 1),
    # -------------------------------------------------------------- Sobel
    Caso("Sobel 3x3 saturado (padrão)", "cinza", "Gradiente de Sobel", (),
         uma(lambda f: R.gradiente_sobel(f, 3, ajuste="clip")), 1),
    Caso("Sobel 3x3 com ajuste min-max", "cinza", "Gradiente de Sobel",
         (("Ajuste da saída", "Ajustar a escala (min-max)"),), uma(lambda f: R.gradiente_sobel(f, 3)), 1),
    Caso("Sobel |gx|+|gy|", "cinza", "Gradiente de Sobel", (("Magnitude", "|gx| + |gy|"),),
         uma(lambda f: R.gradiente_sobel(f, 3, "absolute", "clip")), 1),
    Caso("Sobel 5x5 com ajuste min-max", "cinza", "Gradiente de Sobel",
         (("Tamanho da janela", 5), ("Ajuste da saída", "Ajustar a escala (min-max)")),
         uma(lambda f: R.gradiente_sobel(f, 5)), 1),
    Caso("Sobel 3x3, colorida", "cor", "Gradiente de Sobel", (),
         uma(lambda f: R.gradiente_sobel(f, 3, ajuste="clip")), 1),
    Caso("Sobel 7x7 com borda zero, tamanho ímpar", "cinza_impar", "Gradiente de Sobel",
         (("Tamanho da janela", 7), ("Tratamento de borda", "Preencher com zeros")),
         uma(lambda f: R.gradiente_sobel(f, 7, "euclidean", "clip", "zero")), 1),
    # ------------------------------------------------------- frequência
    Caso("PB gaussiano D0=30 (padrão)", "cinza", "Passa-baixa gaussiano", (),
         uma(lambda f: R.filtro_frequencia(f, "gaussiano", 30)), 1),
    Caso("PB gaussiano D0=10", "cinza", "Passa-baixa gaussiano", (("Frequência de corte D0", 10),),
         uma(lambda f: R.filtro_frequencia(f, "gaussiano", 10)), 1),
    Caso("PB gaussiano D0=60 sem preenchimento", "cinza", "Passa-baixa gaussiano",
         (("Frequência de corte D0", 60), (PADDING, False)),
         uma(lambda f: R.filtro_frequencia(f, "gaussiano", 60, preencher=False)), 1),
    Caso("PB gaussiano D0=20, tamanho ímpar", "cinza_impar", "Passa-baixa gaussiano",
         (("Frequência de corte D0", 20),), uma(lambda f: R.filtro_frequencia(f, "gaussiano", 20)), 1),
    Caso("PB gaussiano D0=20 sem preenchimento, tamanho ímpar", "cinza_impar", "Passa-baixa gaussiano",
         (("Frequência de corte D0", 20), (PADDING, False)),
         uma(lambda f: R.filtro_frequencia(f, "gaussiano", 20, preencher=False)), 1),
    Caso("PB gaussiano D0=40, colorida", "cor", "Passa-baixa gaussiano", (("Frequência de corte D0", 40),),
         uma(lambda f: R.filtro_frequencia(f, "gaussiano", 40)), 1),
    Caso("PA gaussiano D0=30 saturado (padrão)", "cinza", "Passa-alta gaussiano", (),
         uma(lambda f: R.filtro_frequencia(f, "gaussiano", 30, passa_alta=True)), 1),
    Caso("PA gaussiano D0=30 com ajuste min-max", "cinza", "Passa-alta gaussiano",
         (("Ajuste da saída", "Ajustar a escala (min-max)"),),
         uma(lambda f: R.filtro_frequencia(f, "gaussiano", 30, passa_alta=True, ajuste="rescale")), 1),
    Caso("PA gaussiano D0=15, colorida", "cor", "Passa-alta gaussiano", (("Frequência de corte D0", 15),),
         uma(lambda f: R.filtro_frequencia(f, "gaussiano", 15, passa_alta=True)), 1),
    Caso("PB Butterworth D0=30 n=2 (padrão)", "cinza", "Passa-baixa de Butterworth", (),
         uma(lambda f: R.filtro_frequencia(f, "butterworth", 30, ordem=2)), 1),
    Caso("PB Butterworth n=1", "cinza", "Passa-baixa de Butterworth", (("Ordem n", 1),),
         uma(lambda f: R.filtro_frequencia(f, "butterworth", 30, ordem=1)), 1),
    Caso("PB Butterworth n=5", "cinza", "Passa-baixa de Butterworth", (("Ordem n", 5),),
         uma(lambda f: R.filtro_frequencia(f, "butterworth", 30, ordem=5)), 1),
    Caso("PB Butterworth D0=20, tamanho ímpar", "cinza_impar", "Passa-baixa de Butterworth",
         (("Frequência de corte D0", 20),), uma(lambda f: R.filtro_frequencia(f, "butterworth", 20, ordem=2)), 1),
    Caso("PB Butterworth D0=50, colorida", "cor", "Passa-baixa de Butterworth", (("Frequência de corte D0", 50),),
         uma(lambda f: R.filtro_frequencia(f, "butterworth", 50, ordem=2)), 1),
    Caso("PA Butterworth D0=30 n=2 (padrão)", "cinza", "Passa-alta de Butterworth", (),
         uma(lambda f: R.filtro_frequencia(f, "butterworth", 30, passa_alta=True, ordem=2)), 1),
    Caso("PA Butterworth com ajuste min-max", "cinza", "Passa-alta de Butterworth",
         (("Ajuste da saída", "Ajustar a escala (min-max)"),),
         uma(lambda f: R.filtro_frequencia(f, "butterworth", 30, True, 2, ajuste="rescale")), 1),
    Caso("PA Butterworth n=4 sem preenchimento, tamanho ímpar", "cinza_impar", "Passa-alta de Butterworth",
         (("Ordem n", 4), (PADDING, False)),
         uma(lambda f: R.filtro_frequencia(f, "butterworth", 30, True, 4, preencher=False)), 1),
    # ------------------------------------------------ mediana adaptativa
    Caso("mediana adaptativa Smax=7 (padrão)", "ruidosa", "Filtro adaptativo de mediana", (),
         uma(lambda f: R.mediana_adaptativa(f, 7))),
    Caso("mediana adaptativa Smax=3", "ruidosa", "Filtro adaptativo de mediana",
         (("Tamanho máximo da janela", 3),), uma(lambda f: R.mediana_adaptativa(f, 3))),
    Caso("mediana adaptativa Smax=5 com borda zero", "ruidosa", "Filtro adaptativo de mediana",
         (("Tamanho máximo da janela", 5), ("Tratamento de borda", "Preencher com zeros")),
         uma(lambda f: R.mediana_adaptativa(f, 5, "zero"))),
    Caso("mediana adaptativa Smax=11 espelhada", "ruidosa", "Filtro adaptativo de mediana",
         (("Tamanho máximo da janela", 11), ("Tratamento de borda", "Espelhar a imagem")),
         uma(lambda f: R.mediana_adaptativa(f, 11, "reflect"))),
    Caso("mediana adaptativa Smax=5, colorida", "cor_ruidosa", "Filtro adaptativo de mediana",
         (("Tamanho máximo da janela", 5),), uma(lambda f: R.mediana_adaptativa(f, 5))),
]


def conferir_controle(usuario: UsuarioSimulado, rotulo: str, valor) -> None:
    """O controle mostra o valor que foi digitado ou escolhido."""
    atual = usuario.valor(rotulo)
    if isinstance(valor, (str, bool)):
        assert atual == valor, f"'{rotulo}' mostra {atual!r} em vez de {valor!r}"
    else:
        assert atual == pytest.approx(valor), f"'{rotulo}' mostra {atual!r} em vez de {valor!r}"


@pytest.mark.parametrize("caso", CASOS, ids=[caso.nome for caso in CASOS])
def test_processo_aplicado_pela_interface(usuario, imagens, caso, tmp_path):
    usuario.abrir(imagens[caso.imagem])
    entrada = usuario.entrada()
    assert np.array_equal(entrada, ler_png(imagens[caso.imagem])), "a imagem exibida não é a do arquivo"

    assert usuario.habilitado(caso.processo), f"'{caso.processo}' deveria estar habilitado"
    usuario.escolher(caso.processo)
    assert usuario.processo_atual() == caso.processo
    for rotulo, valor in caso.passos:
        usuario.ajustar(rotulo, valor)
        conferir_controle(usuario, rotulo, valor)
    usuario.aplicar()
    assert usuario.janela.params.error.isHidden(), usuario.janela.params.error.text()

    # A imagem (ou imagens) na tela é a esperada.
    esperadas = caso.referencia(entrada)
    saidas = usuario.saidas()
    assert len(saidas) == len(esperadas), [titulo for titulo, _ in saidas]
    if caso.titulos:
        assert tuple(titulo for titulo, _ in saidas) == caso.titulos
    for (titulo, obtida), esperada in zip(saidas, esperadas):
        comparar(obtida, esperada, caso.tolerancia, f"{caso.nome} / {titulo}")

    # A original continua visível ao lado do resultado.
    assert usuario.janela.panel_input.isVisible()
    assert usuario.legenda_da_saida().startswith(caso.processo) or len(saidas) > 1

    # Cada saída salva pelo botão gera um PNG idêntico ao que está na tela.
    for indice, (titulo, obtida) in enumerate(saidas):
        caminho = usuario.salvar_saida(indice, tmp_path / f"saida_{indice}")
        with Image.open(caminho) as arquivo:
            assert arquivo.format == "PNG"
            assert arquivo.mode == ("L" if obtida.ndim == 2 else "RGB"), (titulo, arquivo.mode)
            assert np.array_equal(np.array(arquivo), obtida), titulo

    # Os histogramas mostrados são os da entrada e da saída ativa.
    assert np.array_equal(usuario.histograma("Histograma da entrada"), histograma(entrada))
    titulo_saida = "Histograma da saída" if len(saidas) == 1 else f"Histograma: {saidas[0][0]}"
    assert np.array_equal(usuario.histograma(titulo_saida), histograma(saidas[0][1]))


def test_todos_os_processos_do_enunciado_tem_caso_testado():
    testados = {caso.processo for caso in CASOS} | {
        "Ruído gaussiano aditivo", "Ruído sal, pimenta e sal e pimenta",   # testes estatísticos abaixo
    }
    assert testados == {processo.name for processo in P.PROCESSES}


# --------------------------------------------------------------------------- #
# Habilitação dos processos pelo tipo de imagem
# --------------------------------------------------------------------------- #

def test_lista_habilita_somente_os_processos_aplicaveis(usuario, imagens):
    for chave, modo in (("cinza", P.GRAY), ("cor", P.COLOR)):
        usuario.abrir(imagens[chave])
        for processo in P.PROCESSES:
            assert usuario.habilitado(processo.name) == processo.accepts(modo), (chave, processo.name)
        bloqueado = "Decomposição RGB" if modo == P.GRAY else "Limiarização"
        anterior = usuario.processo_atual()
        usuario.escolher(bloqueado)                 # clicar num item desabilitado não faz nada
        assert usuario.processo_atual() == anterior
        dica = usuario.item(bloqueado).toolTip(0)
        assert ("coloridas" if modo == P.GRAY else "escala de cinza") in dica


# --------------------------------------------------------------------------- #
# Ruídos: conferidos pela estatística do que foi somado à imagem
# --------------------------------------------------------------------------- #

def fracao_dentro(desvios: np.ndarray, limite: float, sigma: float) -> Tuple[float, float]:
    """Fração observada e esperada de |round(n) - média| <= limite para n ~ N(média, sigma²)."""
    observada = float(np.mean(np.abs(desvios) <= limite))
    esperada = math.erf((limite + 0.5) / (sigma * math.sqrt(2.0)))
    return observada, esperada


def test_ruido_gaussiano_pela_interface(usuario, imagens):
    usuario.abrir(imagens["cinza"])
    usuario.escolher("Ruído gaussiano aditivo")
    usuario.ajustar("Desvio padrão σ", 15)
    usuario.ajustar("Média μ", 10)
    usuario.ajustar("Semente aleatória", 1234)
    usuario.aplicar()
    f = usuario.entrada().astype(np.int64)
    g = usuario.saidas()[0][1].astype(np.int64)

    seguros = (f >= 75) & (f <= 175)                # longe da saturação em 0 e 255
    d = (g - f)[seguros]
    assert d.size > 50_000
    assert d.mean() == pytest.approx(10.0, abs=0.25)
    assert d.std() == pytest.approx(math.sqrt(15.0 ** 2 + 1 / 12), abs=0.25)
    for limite in (15, 30):                         # ±1σ e ±2σ seguem a distribuição normal
        observada, esperada = fracao_dentro(d - 10, limite, 15.0)
        assert observada == pytest.approx(esperada, abs=0.01)
    medido = usuario.dados()
    assert float(medido["Média do ruído (medida)"].replace(",", ".")) == pytest.approx(10.0, abs=0.2)
    assert float(medido["Desvio padrão do ruído (medido)"].replace(",", ".")) == pytest.approx(15.0, abs=0.2)

    # Intensidade k = 2 com média 0: desvio dobra (30).
    usuario.ajustar("Média μ", 0)
    usuario.ajustar("Intensidade k", 2)
    usuario.aplicar()
    g2 = usuario.saidas()[0][1].astype(np.int64)
    seguros = (f >= 125) & (f <= 130)
    d2 = (g2 - f)[seguros]
    assert d2.size > 5_000
    assert d2.mean() == pytest.approx(0.0, abs=1.5)
    assert d2.std() == pytest.approx(30.0, abs=1.0)

    # Mesma semente, mesmo ruído; o botão Sortear gera outra amostra.
    referencia = usuario.saidas()[0][1].copy()
    semente = usuario.valor("Semente aleatória")
    _, celula = usuario.celula("Semente aleatória")
    usuario.clicar(celula.editor.button)
    usuario.esperar()
    assert usuario.valor("Semente aleatória") != semente
    assert not np.array_equal(usuario.saidas()[0][1], referencia)
    usuario.ajustar("Semente aleatória", semente)
    usuario.aplicar()
    assert np.array_equal(usuario.saidas()[0][1], referencia)


def test_sal_e_pimenta_pela_interface(usuario, imagens):
    usuario.abrir(imagens["cinza"])
    usuario.escolher("Ruído sal, pimenta e sal e pimenta")
    usuario.ajustar("Probabilidade de sal Ps", 0.1)
    usuario.ajustar("Probabilidade de pimenta Pp", 0.05)
    usuario.aplicar()
    f = usuario.entrada()
    g = usuario.saidas()[0][1]

    alterados = g != f
    assert set(np.unique(g[alterados]).tolist()) <= {0, 255}, "só pode haver pixels brancos ou pretos novos"
    meio = (f > 0) & (f < 255)
    n = int(meio.sum())
    for valor, p in ((255, 0.10), (0, 0.05)):
        observada = float(np.mean(g[meio] == valor))
        assert abs(observada - p) <= 5 * math.sqrt(p * (1 - p) / n), (valor, observada)
    assert float(np.mean(g[meio] == f[meio])) == pytest.approx(0.85, abs=0.005)

    # Só sal: nenhum pixel escurece; a probabilidade de pimenta fica desabilitada.
    usuario.ajustar("Tipo de ruído", "Apenas sal")
    usuario.aplicar()
    _, celula_pimenta = usuario.celula("Probabilidade de pimenta Pp")
    assert not celula_pimenta.isEnabled()
    g = usuario.saidas()[0][1]
    assert np.all(g >= f) and float(np.mean(g[meio] == 255)) == pytest.approx(0.10, abs=0.005)

    # Só pimenta: nenhum pixel clareia.
    usuario.ajustar("Tipo de ruído", "Apenas pimenta")
    usuario.aplicar()
    g = usuario.saidas()[0][1]
    assert np.all(g <= f) and float(np.mean(g[meio] == 0)) == pytest.approx(0.05, abs=0.005)

    # Ps + Pp nunca passa de 1.
    usuario.ajustar("Tipo de ruído", "Sal e pimenta")
    usuario.ajustar("Probabilidade de sal Ps", 0.7)
    usuario.ajustar("Probabilidade de pimenta Pp", 0.5)
    assert usuario.valor("Probabilidade de sal Ps") == pytest.approx(0.5)
    usuario.aplicar()

    # Na imagem colorida o impulso atinge o pixel inteiro (branco ou preto).
    usuario.ajustar("Probabilidade de sal Ps", 0.05)
    usuario.ajustar("Probabilidade de pimenta Pp", 0.05)
    usuario.abrir(imagens["cor"])
    assert usuario.processo_atual() == "Ruído sal, pimenta e sal e pimenta"
    f = usuario.entrada()
    g = usuario.saidas()[0][1]
    alterado = np.any(g != f, axis=2)
    assert np.all((g[alterado] == 0).all(axis=1) | (g[alterado] == 255).all(axis=1))
    assert float(alterado.mean()) == pytest.approx(0.10, abs=0.01)


# --------------------------------------------------------------------------- #
# Encadeamento: ruído seguido de filtro
# --------------------------------------------------------------------------- #

def test_cadeia_sal_e_pimenta_e_mediana(usuario, imagens):
    usuario.abrir(imagens["cinza"])
    original = usuario.entrada()
    usuario.escolher("Ruído sal, pimenta e sal e pimenta")
    usuario.ajustar("Probabilidade de sal Ps", 0.1)
    usuario.ajustar("Probabilidade de pimenta Pp", 0.1)
    usuario.aplicar()
    ruidosa = usuario.saidas()[0][1]

    usuario.clicar_na_barra(usuario.janela.act_commit)        # Usar saída como entrada
    assert np.array_equal(usuario.entrada(), ruidosa)
    assert np.array_equal(usuario.original(), original)       # a original continua visível
    assert usuario.processo_atual() == ""

    usuario.escolher("Filtro de mediana")
    usuario.aplicar()
    filtrada = usuario.saidas()[0][1]
    comparar(filtrada, R.mediana(ruidosa, 3), 0, "mediana da imagem ruidosa")
    dados = usuario.dados()
    assert dados["PSNR (entrada × original)"] == decibeis(R.psnr(ruidosa, original))
    assert dados["PSNR (saída × original)"] == decibeis(R.psnr(filtrada, original))

    # A mediana remove os impulsos: quase nenhum ponto branco ou preto isolado sobra.
    meio = (original > 5) & (original < 250)
    impulsos_antes = float(np.mean((ruidosa[meio] == 0) | (ruidosa[meio] == 255)))
    impulsos_depois = float(np.mean((filtrada[meio] == 0) | (filtrada[meio] == 255)))
    assert impulsos_antes > 0.18 and impulsos_depois < 0.005, (impulsos_antes, impulsos_depois)
    assert R.psnr(filtrada, original) > R.psnr(ruidosa, original) + 4


def test_cadeia_ruido_intenso_mediana_adaptativa_supera_a_mediana(usuario, imagens):
    usuario.abrir(imagens["cinza"])
    original = usuario.entrada()
    usuario.escolher("Ruído sal, pimenta e sal e pimenta")
    usuario.ajustar("Probabilidade de sal Ps", 0.25)
    usuario.ajustar("Probabilidade de pimenta Pp", 0.25)
    usuario.aplicar()
    ruidosa = usuario.saidas()[0][1]
    usuario.clicar_na_barra(usuario.janela.act_commit)

    usuario.escolher("Filtro adaptativo de mediana")
    usuario.aplicar()
    adaptativa = usuario.saidas()[0][1]
    for linhas, colunas in ((slice(200, 236), slice(100, 140)), (slice(0, 16), slice(0, 16)),
                            (slice(490, 512), slice(480, 512))):
        esperada = R.mediana_adaptativa(ruidosa, 7, regiao=(linhas, colunas))
        comparar(adaptativa[linhas, colunas], esperada, 0, f"mediana adaptativa em {linhas}, {colunas}")

    psnr_adaptativa = R.psnr(adaptativa, original)
    for janela in (3, 5):
        usuario.escolher("Filtro de mediana")
        usuario.ajustar("Tamanho da janela", janela)
        usuario.aplicar()
        assert psnr_adaptativa > R.psnr(usuario.saidas()[0][1], original) + 1, janela


def test_cadeia_ruido_gaussiano_e_filtro_gaussiano(usuario, imagens):
    usuario.abrir(imagens["cinza"])
    original = usuario.entrada()
    usuario.escolher("Ruído gaussiano aditivo")
    usuario.ajustar("Desvio padrão σ", 25)
    usuario.aplicar()
    ruidosa = usuario.saidas()[0][1]
    usuario.clicar_na_barra(usuario.janela.act_commit)
    usuario.escolher("Filtro de média gaussiana")
    usuario.aplicar()
    suavizada = usuario.saidas()[0][1]
    comparar(suavizada, R.filtro_gaussiano(ruidosa, 5, 1.0), 1, "gaussiano da imagem ruidosa")

    # Nas regiões lisas da original o desvio do ruído cai para cerca de 30 %
    # (fator sqrt(soma dos pesos²) da máscara 5x5 com σ = 1). Nas bordas e nos
    # padrões finos o borramento aumenta o erro: é a natureza do filtro, e por
    # isso o PSNR da imagem inteira não serve de critério nesta cena.
    vizinhancas = R.janelas(original, 7, "replicate")
    lisa = (vizinhancas.max(axis=(2, 3)).astype(int) - vizinhancas.min(axis=(2, 3))) <= 6
    lisa &= (original >= 80) & (original <= 175)        # longe da saturação do ruído em 0 e 255
    assert lisa.mean() > 0.2
    antes = float(np.std(ruidosa[lisa].astype(float) - original[lisa]))
    depois = float(np.std(suavizada[lisa].astype(float) - original[lisa]))
    fator = math.sqrt(float(np.sum(R.mascara_gaussiana(5, 1.0) ** 2)))
    assert antes == pytest.approx(25.0, abs=1.0)
    assert depois == pytest.approx(antes * fator, rel=0.2), (antes, depois, fator)


def test_converter_para_cinza_pela_barra(usuario, imagens):
    usuario.abrir(imagens["cor"])
    colorida = usuario.entrada()
    assert not usuario.habilitado("Equalização de histograma")
    usuario.clicar_na_barra(usuario.janela.act_gray)
    comparar(usuario.entrada(), R.cinza(colorida), 0, "conversão para cinza")
    assert usuario.habilitado("Equalização de histograma") and not usuario.habilitado("Decomposição RGB")
    usuario.escolher("Equalização de histograma")
    comparar(usuario.saidas()[0][1], R.equalizacao(usuario.entrada()), 0, "equalização após conversão")


def test_desfazer_e_voltar_ao_original_pela_barra(usuario, imagens):
    usuario.abrir(imagens["cinza"])
    original = usuario.entrada()
    usuario.escolher("Filtro de média gaussiana")
    suavizada = usuario.saidas()[0][1]
    usuario.clicar_na_barra(usuario.janela.act_commit)
    usuario.escolher("Filtro de mediana")
    usuario.clicar_na_barra(usuario.janela.act_commit)
    assert np.array_equal(usuario.entrada(), R.mediana(suavizada, 3))
    assert "›" in usuario.janela.panel_input.subtitle.full_text()

    usuario.clicar_na_barra(usuario.janela.act_undo)
    assert np.array_equal(usuario.entrada(), suavizada)
    usuario.clicar_na_barra(usuario.janela.act_restore)
    assert np.array_equal(usuario.entrada(), original)
    assert not usuario.janela.act_undo.isEnabled() and usuario.original() is None


# --------------------------------------------------------------------------- #
# O que aparece na tela, os dados e os controles
# --------------------------------------------------------------------------- #

def conferir_tela(usuario: UsuarioSimulado, painel, imagem: np.ndarray) -> None:
    """Cada pixel da tela mostra exatamente um pixel da imagem, sem interpolação.

    Onde o centro do pixel da tela cai a menos de 1/50 de pixel da fronteira
    entre dois pixels da imagem, qualquer um dos dois é aceito: é a escolha do
    vizinho mais próximo num empate, e depende do arredondamento do Qt.
    """
    cores, (linhas_a, linhas_b), (colunas_a, colunas_b) = usuario.pixels_na_tela(painel)
    validos = (linhas_a[:, None] >= 0) & (colunas_a[None, :] >= 0)
    assert validos.sum() > 10_000, "a imagem não aparece na tela"
    if imagem.ndim == 2:
        imagem = np.repeat(imagem[..., None], 3, axis=2)
    aceito = np.zeros(validos.shape, dtype=bool)
    for linhas in (linhas_a, linhas_b):
        for colunas in (colunas_a, colunas_b):
            esperado = imagem[np.maximum(linhas, 0)[:, None], np.maximum(colunas, 0)[None, :]]
            aceito |= np.all(cores == esperado, axis=2)
    errados = validos & ~aceito
    assert not errados.any(), f"{int(errados.sum())} pixels da tela não correspondem à imagem"


def test_a_tela_mostra_exatamente_a_saida(usuario, imagens):
    usuario.abrir(imagens["cinza"])
    usuario.escolher("Limiarização")
    usuario.ajustar("Limiar k", 90)
    usuario.aplicar()
    usuario.clicar_na_barra(usuario.janela.act_actual)          # zoom 1:1
    processar_eventos(60)
    saida = usuario.paineis_de_saida()[0]
    assert saida.view.zoom() == 1.0 and usuario.janela.panel_input.view.zoom() == 1.0
    conferir_tela(usuario, usuario.janela.panel_input, usuario.entrada())
    conferir_tela(usuario, saida, saida.view.array())
    usuario.clicar_na_barra(usuario.janela.act_zoom_in)         # ampliado: cada pixel vira um bloco
    usuario.clicar_na_barra(usuario.janela.act_zoom_in)
    processar_eventos(60)
    assert saida.view.zoom() > 1.5
    conferir_tela(usuario, saida, saida.view.array())

    usuario.abrir(imagens["cor"])
    usuario.escolher("Filtro de média gaussiana")
    usuario.clicar_na_barra(usuario.janela.act_actual)
    processar_eventos(60)
    saida = usuario.paineis_de_saida()[0]
    conferir_tela(usuario, saida, saida.view.array())


def test_dados_do_processo_conferem(usuario, imagens):
    usuario.abrir(imagens["cinza"])
    usuario.escolher("Limiarização")
    usuario.ajustar("Limiar k", 90)
    usuario.aplicar()
    f = usuario.entrada()
    g = usuario.saidas()[0][1]
    dados = usuario.dados()
    assert dados["Pixels acima do limiar (brancos)"] == porcentagem(float(np.mean(f > 90)))
    assert dados["Pixels até o limiar (pretos)"] == porcentagem(float(np.mean(f <= 90)))
    assert abs(int(dados["Limiar sugerido pelo método de Otsu"]) - R.otsu(f)) <= 1
    erro = float(np.mean((g.astype(float) - f) ** 2))
    assert dados["MSE (saída × entrada)"] == numero(erro, 2)
    assert dados["PSNR (saída × entrada)"] == decibeis(R.psnr(g, f))
    assert usuario.cartoes()["Histograma da entrada"].content._marks == [(90, "k")]

    usuario.escolher("Equalização de histograma")
    g = usuario.saidas()[0][1]
    dados = usuario.dados()
    assert dados["Níveis distintos na entrada"] == str(len(np.unique(f)))
    assert dados["Níveis distintos na saída"] == str(len(np.unique(g)))
    assert {"Histograma da entrada", "Histograma da saída"} <= set(usuario.cartoes())

    usuario.escolher("Fatiamento por intensidade")
    usuario.ajustar("Limite inferior A", 60)
    usuario.ajustar("Limite superior B", 140)
    usuario.aplicar()
    dados = usuario.dados()
    dentro = float(np.mean((f >= 60) & (f <= 140)))
    assert dados["Pixels na faixa [60, 140]"] == porcentagem(dentro)
    assert usuario.cartoes()["Histograma da entrada"].content._band == (60, 140)


def test_campos_aceitam_os_formatos_que_o_usuario_digita(usuario, imagens):
    usuario.abrir(imagens["cinza"])
    usuario.escolher("Filtro de média gaussiana")
    for digitado, esperado in (("1.5", 1.5), ("2,25", 2.25), ("3", 3.0)):
        usuario.ajustar("Desvio padrão σ", digitado)
        assert usuario.valor("Desvio padrão σ") == pytest.approx(esperado), digitado
    for digitado, esperado in (("7", 7), ("9 × 9", 9), ("7x7", 7), ("5X5", 5), ("6", 7), ("99", 31)):
        usuario.ajustar("Tamanho da janela", digitado)
        assert usuario.valor("Tamanho da janela") == esperado, digitado
    usuario.aplicar()
    comparar(usuario.saidas()[0][1], R.filtro_gaussiano(usuario.entrada(), 31, 3.0), 1, "gaussiano 31x31")

    usuario.escolher("Passa-baixa gaussiano")
    maximo = usuario.celula("Frequência de corte D0")[1].editor.spin.maximum()
    usuario.ajustar("Frequência de corte D0", "99999")
    assert 1.0 <= usuario.valor("Frequência de corte D0") <= maximo


def test_controle_arrastado_rapidamente_mostra_o_ultimo_valor(usuario, imagens):
    usuario.abrir(imagens["cinza"])
    usuario.escolher("Passa-baixa de Butterworth")              # processo de ~0,3 s
    controle = usuario.celula("Frequência de corte D0")[1].editor.slider
    controle.setFocus()
    for _ in range(15):                                          # sem esperar entre as teclas
        QTest.keyClick(controle, Qt.Key.Key_Right)
    usuario.esperar()
    assert usuario.valor("Frequência de corte D0") == pytest.approx(45.0)
    comparar(usuario.saidas()[0][1], R.filtro_frequencia(usuario.entrada(), "butterworth", 45, ordem=2), 1,
             "Butterworth após arrastar o controle")
    assert "D0 = 45" in usuario.legenda_da_saida()

    usuario.escolher("Limiarização")
    controle = usuario.celula("Limiar k")[1].editor.slider
    controle.setFocus()
    for _ in range(40):
        QTest.keyClick(controle, Qt.Key.Key_Right)
    usuario.esperar()
    assert usuario.valor("Limiar k") == 167
    comparar(usuario.saidas()[0][1], R.limiarizacao(usuario.entrada(), 167), 0, "limiar após arrastar")


def test_aplicacao_manual_e_botao_padroes(usuario, imagens):
    usuario.abrir(imagens["cinza"])
    usuario.escolher("Limiarização")
    usuario.aplicacao_automatica(False)
    usuario.ajustar("Limiar k", 30)
    processar_eventos(250)
    entrada = usuario.entrada()
    assert np.array_equal(usuario.saidas()[0][1], R.limiarizacao(entrada, 127)), "não deveria aplicar sozinho"
    usuario.aplicar()
    assert np.array_equal(usuario.saidas()[0][1], R.limiarizacao(entrada, 30))

    usuario.aplicacao_automatica(True)
    usuario.clicar(usuario.janela.params.reset_button)           # Padrões
    usuario.esperar()
    assert usuario.valor("Limiar k") == 127
    assert np.array_equal(usuario.saidas()[0][1], R.limiarizacao(entrada, 127))


def test_botao_sobre_o_processo_explica_cada_processo(usuario, imagens):
    for chave, modo in (("cinza", P.GRAY), ("cor", P.COLOR)):
        usuario.abrir(imagens[chave])
        for processo in P.PROCESSES:
            if not processo.accepts(modo):
                continue
            usuario.escolher(processo.name)
            usuario.clicar(usuario.janela.params.help_button)
            dialogo = usuario.janela._help_dialog
            assert dialogo.isVisible() and processo.name in dialogo.windowTitle()
            texto = dialogo.browser.toPlainText()
            assert processo.formula.split("  ")[0].strip() in texto
            assert "O que observar" in texto
            dialogo.close()


def test_atalhos_de_teclado(usuario, imagens, tmp_path):
    janela = usuario.janela
    janela.activateWindow()
    QTest.qWaitForWindowActive(janela)
    with resposta_do_dialogo("getOpenFileName", imagens["cinza"]):
        QTest.keyClick(janela, Qt.Key.Key_O, Qt.KeyboardModifier.ControlModifier)     # Ctrl+O
    usuario.esperar()
    assert usuario.entrada() is not None
    usuario.escolher("Limiarização")
    QTest.keyClick(janela, Qt.Key.Key_F5)                                             # F5
    usuario.esperar()
    destino = tmp_path / "atalho.png"
    with resposta_do_dialogo("getSaveFileName", destino):
        QTest.keyClick(janela, Qt.Key.Key_S, Qt.KeyboardModifier.ControlModifier)     # Ctrl+S
    assert np.array_equal(ler_png(destino), usuario.saidas()[0][1])
    saida = usuario.saidas()[0][1]
    QTest.keyClick(janela, Qt.Key.Key_Return, Qt.KeyboardModifier.ControlModifier)    # Ctrl+Enter
    processar_eventos(30)
    assert np.array_equal(usuario.entrada(), saida)
    QTest.keyClick(janela, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)         # Ctrl+Z
    processar_eventos(30)
    assert np.array_equal(usuario.entrada(), ler_png(imagens["cinza"]))
    usuario.escolher("Filtro de mediana")
    QTest.keyClick(janela, Qt.Key.Key_F1)                                             # F1
    assert janela._help_dialog is not None and janela._help_dialog.isVisible()
    janela._help_dialog.close()


def test_arrastar_um_arquivo_para_a_janela(usuario, imagens):
    """O arquivo arrastado do Explorador é aberto (entrar na janela e soltar)."""
    dados = QMimeData()
    dados.setUrls([QUrl.fromLocalFile(str(imagens["cor"]))])
    acao, botao, teclas = Qt.DropAction.CopyAction, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier
    entrada = QDragEnterEvent(QPoint(400, 300), acao, dados, botao, teclas)
    QApplication.sendEvent(usuario.janela, entrada)
    assert entrada.isAccepted(), "a janela recusou o arquivo arrastado"
    QApplication.sendEvent(usuario.janela, QDropEvent(QPointF(400, 300), acao, dados, botao, teclas))
    processar_eventos(30)
    assert np.array_equal(usuario.entrada(), ler_png(imagens["cor"]))
    assert usuario.habilitado("Decomposição HSV")


# --------------------------------------------------------------------------- #
# Desempenho e resposta da interface
# --------------------------------------------------------------------------- #

def test_interface_responde_durante_um_processamento_longo(usuario, imagens, tmp_path):
    grande = np.tile(ler_png(imagens["cinza"]), (3, 3))                 # 1536 x 1536
    caminho = tmp_path / "grande.png"
    Image.fromarray(grande).save(caminho)
    usuario.abrir(caminho)

    batidas = []
    relogio = QTimer()
    relogio.timeout.connect(lambda: batidas.append((time.perf_counter(), usuario.janela.busy_bar.isVisible())))
    relogio.start(20)
    inicio = time.perf_counter()
    usuario.escolher("Passa-baixa de Butterworth")
    duracao = time.perf_counter() - inicio
    relogio.stop()

    assert duracao > 0.3, "o processamento foi rápido demais para medir a resposta"
    instantes = [instante for instante, _ in batidas]
    maior_pausa = max(b - a for a, b in zip(instantes, instantes[1:]))
    assert maior_pausa < 0.5, f"a interface ficou {maior_pausa:.2f} s sem responder"
    assert any(ocupado for _, ocupado in batidas), "o indicador de processamento não apareceu"
    assert not usuario.janela.busy_bar.isVisible()
    comparar(usuario.saidas()[0][1][700:760, 700:760],
             R.filtro_frequencia(grande, "butterworth", 30, ordem=2)[700:760, 700:760], 1, "imagem grande")


def test_tempo_de_resposta_de_cada_processo(usuario, imagens, capsys):
    tempos = {}
    for chave, modo in (("cinza", P.GRAY), ("cor", P.COLOR)):
        usuario.abrir(imagens[chave])
        for processo in P.PROCESSES:
            if processo.accepts(modo):
                inicio = time.perf_counter()
                usuario.escolher(processo.name)
                tempos[f"{processo.name} ({chave}, 512 x 512)"] = time.perf_counter() - inicio
    with capsys.disabled():
        print("\n  Tempo entre o clique no processo e o resultado na tela:")
        for nome, segundos in sorted(tempos.items(), key=lambda item: -item[1]):
            print(f"    {segundos * 1000:7.0f} ms  {nome}")
    lentos = {nome: segundos for nome, segundos in tempos.items() if segundos > 3.0}
    assert not lentos, lentos
