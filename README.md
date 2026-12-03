# PDI Studio

Software de processamento digital de imagens desenvolvido para o projeto da
3ª unidade da disciplina **Introdução ao Processamento Digital de Imagens**
(UFPB, CI, DSC).

Permite abrir imagens PNG em escala de cinza (8 bits) ou coloridas (RGB, 24
bits), aplicar 21 processos com parâmetros ajustáveis, comparar a imagem de
entrada com a de saída, consultar histogramas e métricas e salvar o resultado
em um novo arquivo PNG.

![Janela principal do PDI Studio](docs/tela.png)

## Como executar

### Windows

Dê dois cliques em **`run.bat`**.

Na primeira execução o script cria um ambiente virtual Python e instala as
dependências (é preciso estar conectado à internet; leva de um a dois
minutos). Nas execuções seguintes o programa abre direto.

O único pré-requisito é ter o **Python 3.9 ou mais recente** instalado
([python.org/downloads](https://www.python.org/downloads/), marcando a opção
*Add python.exe to PATH*, ou pela Microsoft Store).

### Linux e macOS

```sh
sh run.sh
```

No Ubuntu/Debian pode ser necessário instalar antes, uma única vez:
`sudo apt install python3-venv libxcb-cursor0`.

### Instalação manual (qualquer sistema)

```sh
python -m pip install -r requirements.txt
python main.py
```

Dependências: [PySide6](https://pypi.org/project/PySide6-Essentials/)
(interface Qt), [NumPy](https://numpy.org/) (algoritmos) e
[Pillow](https://python-pillow.org/) (leitura e gravação de PNG).

### Verificação rápida da instalação

```sh
python main.py --selftest
```

Abre o programa, carrega uma imagem de exemplo, aplica um filtro e encerra. O
código de saída 0 indica que tudo funcionou. Vale executar no computador que
será usado na apresentação.

## Como usar

1. **Abrir a imagem**: botão *Abrir* (Ctrl+O) ou arrastando o arquivo para a
   janela. O menu *Arquivo › Abrir exemplo* traz três imagens de teste.
2. **Escolher o processo** na lista à esquerda. Os processos que não se
   aplicam ao tipo da imagem aberta ficam desabilitados (passe o mouse sobre
   eles para ver o motivo).
3. **Ajustar os parâmetros** na faixa abaixo das imagens. O resultado é
   recalculado a cada alteração; para aplicar manualmente, desmarque *Aplicar
   automaticamente* e use o botão *Aplicar* (F5).
4. **Analisar os dados acessórios** na faixa inferior: histogramas da entrada
   e da saída, função de transformação, máscara do filtro, espectro de
   Fourier e métricas (tempo, MSE, PSNR, entropia e dados do processo).
5. **Salvar o resultado** em um novo PNG com *Salvar resultado* (Ctrl+S).
   Processos com mais de uma saída (decomposições, Laplaciano) têm um botão
   de salvar em cada imagem e a opção *Salvar todas as saídas* (Ctrl+Shift+S).
6. **Encadear processos**: *Usar saída como entrada* (Ctrl+Enter) transforma o
   resultado na entrada do próximo processo. Exemplo: aplicar ruído sal e
   pimenta, usar a saída como entrada e aplicar o filtro de mediana. A imagem
   original continua visível e o painel de dados mostra o PSNR em relação a
   ela. *Desfazer etapa* (Ctrl+Z) e *Voltar ao original* (Ctrl+R) retrocedem.

Outros recursos:

- **Zoom sincronizado**: a roda do mouse amplia todas as imagens no mesmo
  ponto; arrastar move; duplo clique alterna entre ajustar à janela e 100%.
- **Leitura de pixel**: a barra de status mostra a intensidade do pixel sob o
  cursor em todas as imagens. Nos histogramas, o cursor mostra a contagem de
  cada nível.
- **Explicação do processo** (F1): natureza do processo, efeito de cada
  parâmetro e resultado esperado.
- **Converter para cinza** (Ctrl+G): habilita os processos exclusivos de
  imagens em escala de cinza quando a imagem aberta é colorida.
- Botão direito sobre uma imagem: copiar, salvar e opções de zoom. Clique em
  uma imagem acessória (espectro, máscara de nitidez) para ampliá-la.
- Tema claro ou escuro (Ctrl+T) e ocultação do painel de dados (F9).

## Processos disponíveis

| Processo | Parâmetros ajustáveis | Imagens |
|---|---|---|
| Decomposição RGB | (nenhum) | coloridas |
| Decomposição HSV | (nenhum) | coloridas |
| Limiarização | limiar *k* | cinza |
| Transformação logarítmica | ganho *c*, escala de *r*, base do logaritmo | cinza e coloridas |
| Transformação de potência (gama) | ganho *c*, gama *γ* | cinza e coloridas |
| Equalização de histograma | opção de levar o menor nível a 0; mostra os histogramas antes e depois | cinza |
| Fatiamento por intensidade | faixa [*A*, *B*], fundo preservado ou zero, valor de realce | cinza |
| Filtro de média gaussiana | janela, desvio padrão *σ*, borda | cinza e coloridas |
| Filtros de mediana, mínimo e máximo | janela, borda | cinza e coloridas |
| Máscara de aguçamento | ganho *k*, janela, tipo de suavização, *σ*, borda | cinza e coloridas |
| Realce por Laplaciano | janela, vizinhança (4 ou 8), ganho *c*, borda; mostra a imagem realçada e o Laplaciano ajustado | cinza e coloridas |
| Gradiente de Sobel | janela, fórmula da magnitude, ajuste da saída, borda | cinza e coloridas |
| Passa-baixa e passa-alta gaussianos | frequência de corte *D0*, preenchimento com zeros | cinza e coloridas |
| Passa-baixa e passa-alta de Butterworth | frequência de corte *D0*, ordem *n*, preenchimento com zeros | cinza e coloridas |
| Filtro adaptativo de mediana | tamanho máximo da janela, borda | cinza e coloridas |
| Ruído gaussiano aditivo | desvio padrão *σ*, média *μ*, intensidade *k*, semente | cinza e coloridas |
| Ruído sal, pimenta e sal e pimenta | tipo, probabilidades *Ps* e *Pp*, semente | cinza e coloridas |

Todos os filtros definidos no espaço permitem alterar o tamanho da janela (de
3 × 3 a 31 × 31).

## Convenções adotadas

As definições seguem Gonzalez & Woods, *Processamento Digital de Imagens*.
Onde o livro admite mais de uma convenção, o software deixa a escolha visível
como parâmetro.

- **Tipos de imagem.** PNG com paleta, 16 bits ou transparência são
  convertidos na abertura (a conversão é informada na barra de status). Um
  arquivo RGB cujos três canais são idênticos não contém cor e é tratado como
  escala de cinza.
- **Imagens coloridas.** Transformações de intensidade, filtros e ruídos são
  aplicados a cada canal R, G e B separadamente. Limiarização, equalização e
  fatiamento são definidos sobre uma única intensidade e por isso ficam
  restritos a imagens em escala de cinza.
- **Limiarização.** `g = 255` se `f > k`; caso contrário `g = 0`.
- **Logarítmica.** `s = c · log(1 + r)`. Por padrão, `r` em [0, 255] com
  logaritmo natural e `c = 255 / ln 256 ≈ 45,99`, que leva 255 em 255. Também
  é possível usar `r` normalizado em [0, 1] e as bases 10 e 2; ao trocar, o
  ganho é reajustado para o valor de fundo de escala correspondente.
- **Potência.** `s = c · r^γ` com `r` e `s` normalizados em [0, 1].
- **Equalização.** `s_k = (L − 1) · Σ p_r(r_j)`, a CDF multiplicada por 255
  (fórmula do livro, também usada pelo MATLAB e pelo scikit-image). Numa imagem
  com fundo preto extenso esse fundo fica cinza; a opção *Levar o menor nível
  a 0* usa a variante do OpenCV, que desconta a CDF do menor nível.
- **HSV.** Cada componente é exibido em 8 bits: H de 0° a 360° vira 0 a 255;
  S e V de 0 a 1 viram 0 a 255.
- **Bordas dos filtros espaciais.** Replicação da borda (padrão), zeros ou
  espelhamento.
- **Laplaciano.** Máscara de centro negativo e `g = f − c · ∇²f`. O
  "Laplaciano ajustado" é o Laplaciano reescalado para [0, 255] pelo ajuste
  min-max (o menor valor vira 0 e o maior vira 255). Para janelas maiores que
  3 × 3 a máscara é estendida mantendo a soma zero.
- **Sobel.** Máscaras clássicas em 3 × 3 e generalização binomial para
  janelas maiores. A magnitude é saturada em 255 (padrão) ou reescalada para
  [0, 255].
- **Domínio da frequência.** Preenchimento com zeros para `P = 2M` e `Q = 2N`
  (pode ser desligado), espectro centralizado e `D0` medido em amostras do
  espectro usado. Passa-alta = 1 − passa-baixa; a saída do passa-alta é
  saturada em [0, 255] (padrão) ou reescalada.
- **Mediana adaptativa.** Algoritmo de dois estágios do livro (seção 5.3.3):
  quando a janela atinge o tamanho máximo, a saída é a mediana.
- **Ruído sal e pimenta.** Um pixel vira 255 com probabilidade `Ps` e 0 com
  probabilidade `Pp`. A semente fixa torna o ruído reprodutível.

## Estrutura do projeto

```
main.py                 ponto de entrada
run.bat / run.sh        inicializadores (criam o ambiente e abrem o programa)
testes.bat              roda todos os testes automatizados
requirements.txt        dependências
pdi/
  core/                 algoritmos em NumPy, sem interface
    color.py            RGB, HSV e escala de cinza
    intensity.py        limiarização, log, potência, equalização, fatiamento
    spatial.py          correlação, gaussiano, mediana/mín/máx, mediana
                        adaptativa, aguçamento, Laplaciano, Sobel
    frequency.py        filtros gaussianos e de Butterworth (FFT)
    noise.py            ruído gaussiano e impulsivo
    metrics.py          histograma, estatísticas, MSE, PSNR, Otsu
    pngio.py            leitura e gravação de PNG
  processes.py          catálogo dos processos e de seus parâmetros
  help_texts.py         explicação de cada processo (tecla F1)
  ui/                   interface gráfica (PySide6)
exemplos/               imagens de teste e o script que as gera
tests/                  testes automatizados
```

A interface é montada a partir do catálogo em `pdi/processes.py`: para
acrescentar um processo basta descrevê-lo ali (nome, parâmetros e função).

## Testes

No Windows, dê dois cliques em **`testes.bat`** (usa o mesmo ambiente do
`run.bat` e instala o pytest na primeira vez). Em qualquer sistema:

```sh
python -m pip install -r requirements-dev.txt
python -m pytest
```

São três camadas, todas sem abrir janelas na tela:

- **Algoritmos** (`tests/test_*.py` do núcleo): cada função conferida contra
  cálculo direto por força bruta e, quando instalados, SciPy e OpenCV.
- **Interface** (`tests/test_ui.py`): estados da janela, habilitação dos
  processos, salvar, encadear, zoom e temas.
- **Ponta a ponta** (`tests/test_interface_e2e.py`): um usuário simulado
  opera o programa com cliques e digitação (abre a imagem pelo botão, clica no
  processo, digita os parâmetros, clica em Aplicar e salva pelo botão da
  imagem). São mais de 80 casos, com todos os 21 processos e parâmetros
  variados, em imagens cinza e coloridas, quadradas e de tamanho ímpar. Cada
  imagem exibida e cada PNG salvo é comparado com `tests/referencias.py`,
  que reimplementa os processos direto das definições do livro, sem usar o
  código do programa. Os ruídos são conferidos pela estatística (média,
  desvio e proporções de sal e pimenta).

Para ver cada caso pelo nome: `python -m pytest tests/test_interface_e2e.py -v`.

## Solução de problemas

- **O `run.bat` informa que não encontrou o Python.** Instale o Python 3.9 ou
  mais recente e execute o `run.bat` de novo.
- **A instalação das dependências falhou.** Verifique a internet e execute
  novamente. Para recriar o ambiente do zero, apague a pasta
  `%USERPROFILE%\.virtualenvs\pdi-studio`.
- **Quero ver as mensagens de erro no terminal.** Execute `run.bat --console`.
- **Linux: erro ao carregar o plugin "xcb" do Qt.** Instale `libxcb-cursor0`.
- **Restaurar as preferências** (tema, tamanho da janela, última pasta):
  execute `run.bat --reset` (ou `python main.py --reset`).
