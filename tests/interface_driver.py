"""Usuário simulado do PDI Studio.

Opera a janela principal como uma pessoa faria, com eventos de mouse e de
teclado (QTest): clica nos itens da lista de processos, digita os valores nos
campos, escolhe opções com as setas do teclado, clica em Aplicar e salva pelo
botão da própria imagem de saída. Só as caixas de diálogo de arquivo são
substituídas por respostas automáticas.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PySide6.QtCore import QEventLoop, QPoint, QPointF, Qt, QTimer
from PySide6.QtGui import QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QFileDialog

from pdi.processes import clamp_values

ESQUERDO = Qt.MouseButton.LeftButton
NENHUM = Qt.KeyboardModifier.NoModifier


def processar_eventos(ms: int = 15) -> None:
    """Deixa a interface trabalhar por ``ms`` milissegundos."""
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


@contextmanager
def resposta_do_dialogo(metodo: str, caminho):
    """Faz ``QFileDialog.<metodo>`` devolver ``caminho`` como se o usuário o escolhesse."""
    original = vars(QFileDialog).get(metodo)
    setattr(QFileDialog, metodo, staticmethod(lambda *args, **kwargs: (str(caminho), "")))
    try:
        yield
    finally:
        if original is None:
            delattr(QFileDialog, metodo)
        else:
            setattr(QFileDialog, metodo, original)


def texto_digitado(valor) -> str:
    """Valor como o usuário digitaria: números reais com vírgula decimal."""
    if isinstance(valor, str):
        return valor
    if isinstance(valor, float) and not valor.is_integer():
        return repr(valor).replace(".", ",")
    return str(int(valor))


class UsuarioSimulado:
    def __init__(self, janela):
        self.janela = janela

    # ------------------------------------------------------------------ espera
    def esperar(self, timeout: float = 120.0, exigir_parametros_atuais: bool = True) -> None:
        """Espera o processamento terminar e o resultado corresponder aos controles."""
        janela = self.janela
        inicio = time.time()
        while time.time() - inicio < timeout:
            processar_eventos(15)
            if janela.runner.is_busy() or janela._run_timer.isActive():
                continue
            if janela._process is None or not janela.params.error.isHidden():
                return
            desfecho = janela._outcome
            if desfecho is None:
                continue
            if exigir_parametros_atuais:
                atuais = clamp_values(janela._process, janela.params.values(), janela._input.shape)
                if desfecho.job.process is not janela._process or desfecho.job.values != atuais:
                    continue
            processar_eventos(25)
            return
        raise AssertionError("o processamento não terminou a tempo")

    # ------------------------------------------------------------------ cliques
    def clicar(self, widget, posicao: QPoint = None) -> None:
        if posicao is None:
            QTest.mouseClick(widget, ESQUERDO)
        else:
            QTest.mouseClick(widget, ESQUERDO, NENHUM, posicao)
        processar_eventos(10)

    def clicar_na_barra(self, acao) -> None:
        """Clica no botão da barra de ferramentas que corresponde à ação."""
        botao = self.janela.toolbar.widgetForAction(acao)
        assert botao is not None and botao.isVisible(), f"botão ausente: {acao.text()}"
        assert botao.isEnabled(), f"botão desabilitado: {acao.text()}"
        self.clicar(botao)

    # ------------------------------------------------------------------ arquivo
    def abrir(self, caminho) -> None:
        with resposta_do_dialogo("getOpenFileName", caminho):
            self.clicar_na_barra(self.janela.act_open)
        self.esperar()

    def salvar_saida(self, indice: int, caminho) -> Path:
        painel = self.paineis_de_saida()[indice]
        with resposta_do_dialogo("getSaveFileName", caminho):
            self.clicar(painel.save_button)
        texto = str(caminho)
        return Path(texto if texto.lower().endswith(".png") else texto + ".png")

    # ---------------------------------------------------------------- processos
    def item(self, nome: str):
        lista = self.janela.process_list
        itens = lista.findItems(nome, Qt.MatchFlag.MatchExactly | Qt.MatchFlag.MatchRecursive)
        assert itens, f"processo não encontrado na lista: {nome}"
        return itens[0]

    def habilitado(self, nome: str) -> bool:
        return not self.item(nome).isDisabled()

    def escolher(self, nome: str) -> None:
        """Clica no processo na lista da esquerda."""
        lista = self.janela.process_list
        item = self.item(nome)
        lista.scrollToItem(item)
        processar_eventos(5)
        self.clicar(lista.viewport(), lista.visualItemRect(item).center())
        if not item.isDisabled():
            self.esperar()

    def processo_atual(self) -> str:
        return self.janela._process.name if self.janela._process is not None else ""

    # --------------------------------------------------------------- parâmetros
    def celula(self, rotulo: str):
        for param, celula in self.janela.params._cells:
            if param.label == rotulo:
                return param, celula
        rotulos = [param.label for param, _ in self.janela.params._cells]
        raise AssertionError(f"parâmetro '{rotulo}' não encontrado (há: {rotulos})")

    def ajustar(self, rotulo: str, valor) -> None:
        """Muda um parâmetro pelo seu controle, como o usuário faria."""
        param, celula = self.celula(rotulo)
        assert celula.isEnabled(), f"o controle '{rotulo}' está desabilitado"
        editor = celula.editor
        if hasattr(editor, "combo"):
            self._escolher_opcao(editor.combo, valor)
        elif hasattr(editor, "check"):
            if editor.check.isChecked() != bool(valor):
                # Clique sobre a caixinha (à esquerda do texto).
                self.clicar(editor.check, QPoint(8, editor.check.height() // 2))
        else:
            self._digitar(editor.spin, texto_digitado(valor))
        processar_eventos(10)

    def valor(self, rotulo: str):
        _, celula = self.celula(rotulo)
        editor = celula.editor
        if hasattr(editor, "combo"):
            return editor.combo.currentText()
        return editor.value()

    def _digitar(self, caixa, texto: str) -> None:
        campo = caixa.lineEdit()
        caixa.setFocus()
        QTest.keyClick(campo, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
        QTest.keyClicks(campo, texto)
        QTest.keyClick(campo, Qt.Key.Key_Return)

    def _escolher_opcao(self, combo, texto: str) -> None:
        alvo = combo.findText(texto)
        opcoes = [combo.itemText(i) for i in range(combo.count())]
        assert alvo >= 0, f"opção '{texto}' inexistente (há: {opcoes})"
        combo.setFocus()
        tecla = Qt.Key.Key_Down if alvo > combo.currentIndex() else Qt.Key.Key_Up
        for _ in range(abs(alvo - combo.currentIndex())):
            QTest.keyClick(combo, tecla)
        assert combo.currentIndex() == alvo, f"não foi possível escolher '{texto}'"

    def aplicar(self) -> None:
        self.clicar(self.janela.params.apply_button)
        self.esperar()

    def aplicacao_automatica(self, ligada: bool) -> None:
        caixa = self.janela.params.auto_check
        if caixa.isChecked() != ligada:
            self.clicar(caixa, QPoint(8, caixa.height() // 2))

    # ------------------------------------------------------------------ leitura
    def paineis_de_saida(self):
        return [painel for painel in self.janela.output_panels if painel.isVisible()]

    def saidas(self) -> List[Tuple[str, np.ndarray]]:
        return [(p.title.full_text(), p.view.array()) for p in self.paineis_de_saida()]

    def entrada(self) -> np.ndarray:
        return self.janela.panel_input.view.array()

    def original(self) -> np.ndarray:
        painel = self.janela.panel_original
        return painel.view.array() if painel.isVisible() else None

    def legenda_da_saida(self) -> str:
        paineis = self.paineis_de_saida()
        return paineis[0].subtitle.full_text() if paineis else ""

    def dados(self) -> Dict[str, str]:
        return dict(self.janela.accessory.state().rows)

    def cartoes(self) -> Dict[str, object]:
        return {cartao.title_label.full_text(): cartao for cartao in self.janela.accessory.cards()}

    def histograma(self, titulo: str) -> np.ndarray:
        return np.asarray(self.cartoes()[titulo].content._hist)

    def pixels_na_tela(self, painel):
        """Pixels exibidos na área da imagem e o pixel da imagem que cada um deve mostrar.

        Devolve ``(cores RGB da tela, (linhas, linhas'), (colunas, colunas'))``.
        As duas versões de linhas e colunas só diferem quando o centro do pixel
        da tela fica a menos de 1/50 de pixel da fronteira entre dois pixels da
        imagem. Valem -1 onde a tela não mostra a imagem (fundo ou contorno).
        """
        vista = painel.view
        tela = vista.viewport().grab().toImage().convertToFormat(QImage.Format.Format_RGB888)
        largura, altura = tela.width(), tela.height()
        dados = np.frombuffer(tela.constBits(), dtype=np.uint8)
        dados = dados.reshape(altura, tela.bytesPerLine())[:, : 3 * largura].reshape(altura, largura, 3)

        inversa, _ = vista.viewportTransform().inverted()
        xs = np.arange(largura) + 0.5
        ys = np.arange(altura) + 0.5
        inicio = inversa.map(QPointF(0.0, 0.0))
        passo_x = inversa.map(QPointF(1.0, 0.0)).x() - inicio.x()
        passo_y = inversa.map(QPointF(0.0, 1.0)).y() - inicio.y()
        imagem_l, imagem_c = vista.array().shape[:2]
        margem = 2      # o contorno da imagem é desenhado sobre os pixels da borda

        def indices(posicoes, tamanho):
            pares = []
            for folga in (-0.02, 0.02):
                indice = np.floor(posicoes + folga).astype(int)
                pares.append(indice)
            fora = (pares[0] < margem) | (pares[1] >= tamanho - margem)
            for indice in pares:
                indice[fora] = -1
            return tuple(pares)

        colunas = indices(inicio.x() + xs * passo_x, imagem_c)
        linhas = indices(inicio.y() + ys * passo_y, imagem_l)
        return dados.copy(), linhas, colunas
