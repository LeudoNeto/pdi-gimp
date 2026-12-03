"""Textos explicativos de cada processo (exibidos na janela "Sobre o processo").

Cada entrada descreve a natureza do processo, como os parâmetros o afetam e o
que se espera observar no resultado. A referência é Gonzalez & Woods,
"Processamento Digital de Imagens".
"""

HELP = {
    "rgb": """
<p>No modelo RGB cada pixel é a soma de três cores primárias: vermelho (R),
verde (G) e azul (B), cada uma com 8 bits (0 a 255), totalizando 24 bits.</p>
<p>A decomposição separa a imagem em três imagens em escala de cinza. Em cada
uma, a intensidade do pixel é a quantidade daquela cor primária no ponto.</p>
<p><b>O que observar:</b> um objeto vermelho aparece claro no canal R e escuro
nos canais G e B. Regiões brancas aparecem claras nos três canais, regiões
pretas aparecem escuras nos três, e tons de cinza têm o mesmo valor nos três.
Amarelo (vermelho + verde) aparece claro em R e G e escuro em B.</p>
""",
    "hsv": """
<p>O modelo HSV descreve a cor de forma próxima à percepção humana, separando
a informação de cor da informação de brilho:</p>
<ul>
<li><b>H (matiz):</b> qual é a cor, medida como um ângulo de 0° a 360°
(vermelho = 0°, verde = 120°, azul = 240°).</li>
<li><b>S (saturação):</b> quão pura é a cor. S = 0 é cinza; S máximo é a cor
pura, sem mistura com branco.</li>
<li><b>V (valor):</b> o brilho, igual ao maior entre R, G e B.</li>
</ul>
<p>Com R, G e B em [0, 1]: V = max; S = (max − min) / max; H depende de qual
canal é o maior. Cada componente é exibido em 8 bits: H de 0° a 360° vira 0 a
255, e S e V de 0 a 1 viram 0 a 255.</p>
<p><b>O que observar:</b> o canal V se parece com uma versão em tons de cinza
da imagem. O canal S é claro em cores vivas e escuro em regiões brancas, cinzas
ou pretas. No canal H, regiões da mesma cor têm o mesmo tom de cinza, mesmo que
tenham brilhos diferentes. O vermelho fica perto de 0 (e também perto de 255,
pois a matiz é circular). Em regiões sem cor a matiz é indefinida e aparece
como 0.</p>
""",
    "threshold": """
<p>A limiarização transforma a imagem em escala de cinza em uma imagem binária,
comparando cada pixel com um limiar <i>k</i>:</p>
<p>g(x, y) = 255 se f(x, y) &gt; k; caso contrário g(x, y) = 0.</p>
<p>É a forma mais simples de segmentação: separa os objetos do fundo quando
eles têm intensidades diferentes.</p>
<p><b>Parâmetro:</b> aumentar <i>k</i> reduz a área branca, pois menos pixels
superam o limiar; diminuir <i>k</i> aumenta a área branca.</p>
<p><b>O que observar:</b> a imagem de saída tem apenas preto e branco, e o seu
histograma tem apenas duas barras (0 e 255). Um bom limiar fica no vale entre
os dois picos do histograma de entrada. O painel de dados mostra o limiar
sugerido pelo método de Otsu, que maximiza a variância entre as duas classes.</p>
""",
    "log": """
<p>Transformação de intensidade ponto a ponto: s = c · log(1 + r), em que
<i>r</i> é a intensidade de entrada, <i>s</i> a de saída e <i>c</i> o ganho.</p>
<p>A curva do logaritmo sobe rápido no início e devagar no final. Por isso uma
faixa estreita de tons escuros é mapeada em uma faixa larga de saída (os tons
escuros são expandidos) e os tons claros são comprimidos.</p>
<p><b>Parâmetros:</b> o ganho <i>c</i> multiplica o resultado. Para que a maior
entrada (255) corresponda à maior saída (255) usa-se c = 255 / log(256), cerca
de 45,99 com logaritmo natural. Valores maiores saturam os tons claros em
branco; valores menores escurecem a imagem. A escala de <i>r</i> pode ser
[0, 255], como nos gráficos do livro, ou normalizada [0, 1]. A base do
logaritmo só muda o fator de escala, compensado por <i>c</i>.</p>
<p><b>O que observar:</b> a imagem fica mais clara e detalhes em regiões de
sombra aparecem. O histograma se desloca para a direita. O uso clássico é
visualizar o espectro de Fourier, que tem faixa dinâmica muito grande.</p>
""",
    "power": """
<p>Transformação de intensidade ponto a ponto: s = c · r<sup>γ</sup>, com
<i>r</i> e <i>s</i> normalizados em [0, 1]. Também é chamada de correção
gama.</p>
<ul>
<li><b>γ &lt; 1:</b> a curva fica acima da diagonal. A imagem clareia e os tons
escuros são expandidos (efeito parecido com o do logaritmo).</li>
<li><b>γ &gt; 1:</b> a curva fica abaixo da diagonal. A imagem escurece e os
tons claros são expandidos.</li>
<li><b>γ = 1 e c = 1:</b> identidade, a imagem não muda.</li>
</ul>
<p><b>Parâmetros:</b> γ define a forma da curva e <i>c</i> multiplica o
resultado (c &gt; 1 pode saturar em branco; c &lt; 1 reduz o brilho máximo).</p>
<p><b>O que observar:</b> a vantagem sobre o logaritmo é a família de curvas:
variando γ ajusta-se o quanto a imagem clareia ou escurece. Imagens
"lavadas" (claras demais) melhoram com γ &gt; 1; imagens escuras, com
γ &lt; 1.</p>
""",
    "equalize": """
<p>A equalização usa o próprio histograma da imagem para construir a função de
transformação:</p>
<p>s<sub>k</sub> = (L − 1) · Σ<sub>j=0..k</sub> p<sub>r</sub>(r<sub>j</sub>)</p>
<p>em que p<sub>r</sub>(r<sub>j</sub>) é a fração de pixels com intensidade
r<sub>j</sub> e L = 256. Ou seja, cada nível é mapeado para a função de
distribuição acumulada (CDF) multiplicada por 255.</p>
<p>Níveis muito frequentes fazem a CDF subir rápido e por isso ficam mais
afastados entre si na saída; níveis raros são comprimidos.</p>
<p><b>O que observar:</b> o histograma de saída ocupa toda a faixa de 0 a 255 e
fica mais espalhado, o que aumenta o contraste global. Ele não fica
perfeitamente plano porque a imagem é discreta: a transformação só pode mover
ou juntar barras do histograma, nunca dividi-las (por isso aparecem lacunas).
O processo é automático. Aplicar a equalização uma segunda vez não altera a
imagem.</p>
<p><b>Fundo preto extenso:</b> se muitos pixels têm o menor nível (por exemplo,
56 % de fundo preto numa ressonância), a CDF já começa em 0,56 e esse nível vai
para 255 × 0,56 ≈ 143: o fundo fica cinza e o objeto é comprimido na metade de
cima da escala. É o resultado correto da fórmula do livro (o MATLAB e o
scikit-image fazem o mesmo). A opção <i>Levar o menor nível a 0</i> usa a
variante s<sub>k</sub> = (L − 1) · (CDF(r<sub>k</sub>) − CDF<sub>mín</sub>) /
(1 − CDF<sub>mín</sub>), a mesma do OpenCV, que mantém o fundo preto. Nas
imagens sem um nível dominante as duas fórmulas dão resultados quase
iguais.</p>
""",
    "slicing": """
<p>O fatiamento por níveis de intensidade destaca uma faixa de interesse
[A, B] da escala de cinza. Há duas variantes:</p>
<ul>
<li><b>Fundo definido para zero:</b> pixels na faixa recebem o valor de realce
(branco) e todos os outros viram preto. O resultado é uma imagem binária.</li>
<li><b>Fundo preservado:</b> pixels na faixa recebem o valor de realce e os
demais permanecem como estavam.</li>
</ul>
<p><b>Parâmetros:</b> A e B são os limites inferior e superior da faixa
(inclusive). O valor de realce é a intensidade atribuída aos pixels da faixa,
normalmente 255.</p>
<p><b>O que observar:</b> apenas as estruturas cuja intensidade está na faixa
escolhida são destacadas. Na curva de transformação, a variante com fundo zero
é um degrau retangular; com fundo preservado, é a diagonal com um degrau na
faixa. É diferente da limiarização porque seleciona uma faixa, e não tudo que
está acima de um valor.</p>
""",
    "gaussian": """
<p>Filtro linear de suavização (passa-baixa) no domínio do espaço. Cada pixel é
substituído pela média ponderada dos vizinhos dentro de uma janela n × n, com
pesos dados por uma gaussiana:</p>
<p>w(s, t) = K · exp(−(s² + t²) / (2σ²))</p>
<p>A constante K faz a soma dos pesos ser 1, o que preserva o brilho médio da
imagem.</p>
<p><b>Parâmetros:</b> σ (desvio padrão) controla a largura da gaussiana: quanto
maior, mais os vizinhos distantes pesam e maior o borramento. A janela precisa
comportar a gaussiana: valores além de 3σ do centro são desprezíveis, então a
regra prática é n ≈ 6σ (ímpar). Uma janela pequena para o σ escolhido trunca a
gaussiana e o filtro se aproxima de uma média simples.</p>
<p><b>O que observar:</b> a imagem fica borrada, as bordas perdem nitidez e o
ruído (principalmente o gaussiano) é atenuado. Diferente da média simples, os
pesos decrescem com a distância, o que dá uma suavização mais natural. Não é
eficaz contra ruído sal e pimenta: os impulsos são espalhados, não
removidos.</p>
""",
    "median": """
<p>Filtro não linear de estatística de ordem. Para cada pixel, os valores da
vizinhança n × n são ordenados e o pixel recebe o valor central (a
mediana).</p>
<p>Como um valor extremo isolado (um impulso) nunca fica no meio da ordenação,
ele é descartado em vez de ser misturado aos vizinhos, como aconteceria em um
filtro de média.</p>
<p><b>Parâmetro:</b> o tamanho da janela. Janelas maiores removem mais ruído,
mas apagam detalhes finos e arredondam cantos.</p>
<p><b>O que observar:</b> é o filtro indicado para ruído impulsivo (sal e
pimenta): os pontos brancos e pretos somem e as bordas continuam nítidas, com
muito menos borramento que um filtro de média do mesmo tamanho. Quando a
densidade de ruído é alta (mais da metade da janela corrompida) a mediana
também passa a ser um impulso e o filtro falha; nesse caso use uma janela
maior ou o filtro adaptativo de mediana.</p>
""",
    "minimum": """
<p>Filtro de estatística de ordem que substitui cada pixel pelo <b>menor</b>
valor da vizinhança n × n.</p>
<p><b>O que observar:</b> a imagem escurece. Regiões escuras crescem e regiões
claras encolhem (equivale à erosão em escala de cinza). Pontos claros isolados
desaparecem, por isso o filtro remove ruído do tipo <b>sal</b>. Em contrapartida
ele amplia o ruído pimenta: cada ponto preto vira um quadrado preto do tamanho
da janela.</p>
<p><b>Parâmetro:</b> quanto maior a janela, mais forte o efeito.</p>
""",
    "maximum": """
<p>Filtro de estatística de ordem que substitui cada pixel pelo <b>maior</b>
valor da vizinhança n × n.</p>
<p><b>O que observar:</b> a imagem clareia. Regiões claras crescem e regiões
escuras encolhem (equivale à dilatação em escala de cinza). Pontos escuros
isolados desaparecem, por isso o filtro remove ruído do tipo <b>pimenta</b>. Em
contrapartida ele amplia o ruído sal: cada ponto branco vira um quadrado branco
do tamanho da janela.</p>
<p><b>Parâmetro:</b> quanto maior a janela, mais forte o efeito.</p>
""",
    "unsharp": """
<p>A máscara de aguçamento (unsharp masking) realça a nitidez em três
passos:</p>
<ol>
<li>borra-se a imagem original, obtendo f<sub>borrada</sub>;</li>
<li>subtrai-se a versão borrada da original: máscara = f − f<sub>borrada</sub>;</li>
<li>soma-se a máscara ponderada à original: g = f + k · máscara.</li>
</ol>
<p>O borramento remove as altas frequências; a diferença entre a original e a
borrada contém justamente o que foi removido: bordas e detalhes. Somar essa
diferença de volta reforça as transições.</p>
<p><b>Parâmetros:</b> o ganho <i>k</i> controla a força do realce: k = 1 é a
máscara de nitidez clássica e k &gt; 1 é a filtragem <i>high-boost</i>. O
tamanho da janela e o σ definem o borramento usado e, portanto, a escala dos
detalhes realçados.</p>
<p><b>O que observar:</b> as bordas ficam mais marcadas, com um sobressinal
(halo claro de um lado e escuro do outro). Ganhos altos saturam pixels e
amplificam ruído. A imagem acessória mostra a máscara: cinza onde a imagem é
uniforme, clara e escura em torno das bordas.</p>
""",
    "laplacian": """
<p>O Laplaciano é um operador de derivada de segunda ordem:</p>
<p>∇²f = f(x+1, y) + f(x−1, y) + f(x, y+1) + f(x, y−1) − 4 f(x, y)</p>
<p>Ele vale zero em regiões de intensidade constante ou de variação linear
(rampas) e tem resposta forte, positiva de um lado e negativa do outro, em
transições abruptas, pontos e linhas finas. A máscara tem soma zero.</p>
<p>O realce é obtido combinando a imagem com o seu Laplaciano. Como a máscara
usada tem centro negativo, o Laplaciano é subtraído: g = f − c · ∇²f.</p>
<p><b>Parâmetros:</b> a vizinhança define a máscara: 4 vizinhos (sem
diagonais) ou 8 vizinhos (com diagonais, realce mais forte e igual em todas as
direções). O ganho <i>c</i> controla a força. Para janelas maiores que 3 × 3 a
máscara é estendida mantendo soma zero, e a resposta fica mais intensa.</p>
<p><b>O que observar:</b> a imagem realçada fica mais nítida, com bordas e
texturas evidentes (e o ruído também é amplificado, pois derivadas realçam
variações rápidas). O <b>Laplaciano ajustado</b> é o Laplaciano reescalado para
0 a 255: o valor zero aparece como cinza médio, as respostas positivas ficam
claras e as negativas escuras.</p>
""",
    "sobel": """
<p>O gradiente mede a taxa de variação da intensidade (derivada de primeira
ordem). O operador de Sobel estima as derivadas nas duas direções com um par
de máscaras que derivam em uma direção e suavizam na outra:</p>
<pre>-1 -2 -1        -1  0  1
 0  0  0        -2  0  2
 1  2  1        -1  0  1</pre>
<p>A primeira responde a bordas horizontais e a segunda a bordas verticais. A
magnitude do gradiente é M(x, y) = √(g<sub>x</sub>² + g<sub>y</sub>²), que pode
ser aproximada por |g<sub>x</sub>| + |g<sub>y</sub>|.</p>
<p><b>Parâmetros:</b> a janela maior usa a generalização binomial das máscaras,
que suaviza mais e produz bordas mais grossas e menos sensíveis a ruído. O
ajuste da saída define como a magnitude (que pode passar de 255) vira imagem:
saturando em 255 (padrão: as bordas fortes ficam brancas) ou reescalando de 0 a
255 (o maior valor vira 255; com poucas bordas muito fortes, as demais ficam
escuras).</p>
<p><b>O que observar:</b> a saída é escura nas regiões uniformes e clara nas
bordas, mais clara quanto mais abrupta a transição. Comparado ao Laplaciano, o
gradiente gera bordas mais grossas e é menos sensível a ruído. As imagens
acessórias mostram cada componente separadamente.</p>
""",
    "gauss_lp": """
<p>Filtragem no domínio da frequência: calcula-se a transformada de Fourier da
imagem, multiplica-se o espectro por uma função de transferência H(u, v) e
volta-se ao espaço com a transformada inversa.</p>
<p>H(u, v) = exp(−D²(u, v) / (2 D0²))</p>
<p>D(u, v) é a distância ao centro do espectro (a frequência zero). O filtro
mantém as baixas frequências (variações suaves) e atenua as altas (bordas,
detalhes, ruído). Em D = D0 o ganho é 0,607.</p>
<p><b>Parâmetro:</b> a frequência de corte D0. Quanto menor, mais frequências
são atenuadas e mais borrada fica a imagem.</p>
<p><b>O que observar:</b> a imagem fica suavizada. Como a transformada de uma
gaussiana também é uma gaussiana, a transição é suave e <b>não há ringing</b>
(ondulações em torno das bordas). No espectro de saída só resta a região
central. Com o preenchimento com zeros (P = 2M, Q = 2N) aparece um leve
escurecimento nas bordas da imagem, porque os zeros acrescentados entram na
média.</p>
""",
    "gauss_hp": """
<p>Filtro passa-alta no domínio da frequência, complemento do passa-baixa
gaussiano:</p>
<p>H(u, v) = 1 − exp(−D²(u, v) / (2 D0²))</p>
<p>O ganho é zero no centro do espectro (elimina a frequência zero, que é o
nível médio da imagem) e tende a 1 nas altas frequências.</p>
<p><b>Parâmetro:</b> a frequência de corte D0. Quanto maior, mais baixas
frequências são removidas e só os detalhes mais finos permanecem.</p>
<p><b>O que observar:</b> a imagem resultante tem média zero, por isso aparece
escura, com bordas e detalhes em destaque e as regiões uniformes em preto. Os
valores negativos são saturados em zero (ou, com o ajuste de escala min-max, o
zero vira cinza médio). No espectro de saída o centro fica escuro. Não há
ringing, pela mesma razão do passa-baixa gaussiano.</p>
""",
    "butter_lp": """
<p>Filtro passa-baixa de Butterworth de ordem <i>n</i>:</p>
<p>H(u, v) = 1 / (1 + (D(u, v) / D0)<sup>2n</sup>)</p>
<p>O ganho é 1 no centro, vale 0,5 em D = D0 e tende a zero nas altas
frequências.</p>
<p><b>Parâmetros:</b> D0 é a frequência de corte (menor D0, mais borramento). A
ordem <i>n</i> controla a inclinação da transição: com n = 1 a queda é suave,
parecida com a do filtro gaussiano; com ordens altas o filtro se aproxima do
passa-baixa ideal, que corta abruptamente em D0.</p>
<p><b>O que observar:</b> a imagem fica borrada. Com ordens baixas (1 ou 2) o
ringing é imperceptível; conforme a ordem aumenta surgem ondulações em torno
das bordas (ringing), efeito característico de cortes abruptos na frequência. O
perfil radial de H, no painel de dados, mostra a transição ficando mais
vertical com o aumento da ordem.</p>
""",
    "butter_hp": """
<p>Filtro passa-alta de Butterworth de ordem <i>n</i>:</p>
<p>H(u, v) = 1 / (1 + (D0 / D(u, v))<sup>2n</sup>)</p>
<p>É o complemento do passa-baixa de Butterworth (H<sub>PA</sub> = 1 −
H<sub>PB</sub>): ganho zero no centro, 0,5 em D = D0 e próximo de 1 nas altas
frequências.</p>
<p><b>Parâmetros:</b> D0 define quais frequências são removidas (maior D0,
restam só detalhes mais finos) e a ordem <i>n</i> define quão abrupta é a
transição.</p>
<p><b>O que observar:</b> restam as bordas e os detalhes sobre um fundo escuro,
pois o nível médio da imagem é eliminado. Com ordens altas as bordas ficam mais
definidas, mas aparece ringing. O comportamento fica entre o do passa-alta
gaussiano (suave) e o do ideal (abrupto).</p>
""",
    "adaptive_median": """
<p>Filtro de mediana em que o tamanho da janela se adapta a cada pixel. Sejam
z<sub>mín</sub>, z<sub>med</sub> e z<sub>máx</sub> o mínimo, a mediana e o
máximo da janela atual, z<sub>xy</sub> o valor do pixel e S<sub>máx</sub> o
tamanho máximo permitido. A janela começa em 3 × 3:</p>
<ul>
<li><b>Estágio A:</b> se z<sub>mín</sub> &lt; z<sub>med</sub> &lt;
z<sub>máx</sub>, a mediana não é um impulso: vá para o estágio B. Senão,
aumente a janela e repita. Se a janela passar de S<sub>máx</sub>, a saída é
z<sub>med</sub>.</li>
<li><b>Estágio B:</b> se z<sub>mín</sub> &lt; z<sub>xy</sub> &lt;
z<sub>máx</sub>, o pixel não é um impulso: a saída é o próprio z<sub>xy</sub>.
Senão, a saída é z<sub>med</sub>.</li>
</ul>
<p><b>Parâmetro:</b> o tamanho máximo da janela S<sub>máx</sub>. Quanto maior a
densidade do ruído, maior deve ser S<sub>máx</sub>.</p>
<p><b>O que observar:</b> o filtro tem três objetivos: remover ruído sal e
pimenta, suavizar outros ruídos e reduzir a distorção das bordas. Como só
substitui os pixels identificados como impulsos, preserva muito mais detalhes
que a mediana comum e funciona em densidades de ruído altas, em que a mediana
de janela fixa falha. A imagem acessória mostra o tamanho de janela usado em
cada pixel.</p>
""",
    "gaussian_noise": """
<p>Modelo de ruído aditivo: g(x, y) = f(x, y) + k · n(x, y), em que n é uma
variável aleatória com distribuição normal (gaussiana):</p>
<p>p(z) = 1 / (√(2π) σ) · exp(−(z − μ)² / (2σ²))</p>
<p>Cada pixel recebe uma amostra independente. Esse modelo representa, por
exemplo, o ruído eletrônico de sensores e circuitos.</p>
<p><b>Parâmetros:</b> a média μ desloca o brilho médio (μ = 0 não altera o
brilho). O desvio padrão σ define o espalhamento dos valores e, portanto, a
força do ruído: cerca de 68% das amostras ficam entre μ − σ e μ + σ. A
intensidade <i>k</i> multiplica o ruído antes da soma. A semente torna o
resultado reprodutível.</p>
<p><b>O que observar:</b> a imagem fica granulada em toda a sua extensão (todos
os pixels são afetados). No histograma, cada pico da imagem original é alargado
no formato de um sino. Para atenuar esse ruído usam-se filtros de média
(gaussiano); a mediana é menos eficaz nesse caso.</p>
""",
    "impulse_noise": """
<p>Ruído impulsivo: cada pixel é substituído por um valor extremo com uma certa
probabilidade.</p>
<ul>
<li><b>Sal:</b> pixels viram branco (255) com probabilidade P<sub>s</sub>.</li>
<li><b>Pimenta:</b> pixels viram preto (0) com probabilidade
P<sub>p</sub>.</li>
<li><b>Sal e pimenta:</b> os dois ao mesmo tempo. O pixel permanece inalterado
com probabilidade 1 − P<sub>s</sub> − P<sub>p</sub>.</li>
</ul>
<p>Representa falhas pontuais, como erros de transmissão e pixels defeituosos
do sensor.</p>
<p><b>Parâmetros:</b> P<sub>s</sub> e P<sub>p</sub> são as frações de pixels
afetadas por cada tipo. A soma é a densidade total do ruído e a proporção
entre elas define a distribuição entre sal e pimenta.</p>
<p><b>O que observar:</b> pontos brancos e pretos espalhados pela imagem, com o
restante dos pixels intacto. No histograma surgem picos em 0 e em 255. O filtro
indicado é o de mediana (ou o adaptativo de mediana em densidades altas). O
filtro de mínimo remove apenas o sal e o de máximo apenas a pimenta.</p>
""",
}
