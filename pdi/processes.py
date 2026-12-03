"""Catálogo dos processos disponíveis no software.

Cada processo é descrito de forma declarativa por um objeto ``Process``:
nome, grupo, tipos de imagem aceitos, parâmetros ajustáveis e a função que o
executa. A interface gráfica é montada a partir deste catálogo, de modo que
acrescentar um processo novo não exige alterar o código da interface.

A função ``run(img, valores)`` de cada processo devolve um ``Result`` com:

* ``outputs``: a(s) imagem(ns) resultante(s), sempre em 8 bits;
* ``extras``: dados acessórios (imagens auxiliares, curvas, máscaras);
* ``metrics``: métricas específicas do processo, como pares (rótulo, valor);
* ``marks`` / ``band``: marcações a desenhar no histograma da entrada.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Tuple

import numpy as np

from .core import color, frequency, intensity, metrics, noise, spatial
from .core.util import rescale, to_uint8
from .help_texts import HELP

GRAY = "gray"
COLOR = "color"
ONLY_GRAY: FrozenSet[str] = frozenset({GRAY})
ONLY_COLOR: FrozenSet[str] = frozenset({COLOR})
ANY_IMAGE: FrozenSet[str] = frozenset({GRAY, COLOR})

GROUP_COLOR = "Cor"
GROUP_INTENSITY = "Transformações de intensidade"
GROUP_SPATIAL = "Filtragem espacial"
GROUP_FREQUENCY = "Filtragem em frequência"
GROUP_RESTORATION = "Restauração e ruído"
GROUPS = [GROUP_COLOR, GROUP_INTENSITY, GROUP_SPATIAL, GROUP_FREQUENCY, GROUP_RESTORATION]

Values = Dict[str, Any]


def image_mode(img: np.ndarray) -> str:
    """``"color"`` para imagens RGB e ``"gray"`` para escala de cinza."""
    return COLOR if img.ndim == 3 else GRAY


# --------------------------------------------------------------------------- #
# Formatação de números no padrão brasileiro
# --------------------------------------------------------------------------- #

def fmt(value: float, decimals: int = 2) -> str:
    """Número com vírgula decimal: ``fmt(1.5) == "1,50"``."""
    return f"{value:.{decimals}f}".replace(".", ",")


def fmt_compact(value: float, decimals: int = 2) -> str:
    """Como ``fmt``, mas sem zeros desnecessários à direita: ``"1,5"``, ``"30"``."""
    text = f"{value:.{decimals}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text.replace(".", ",")


def fmt_int(value: int) -> str:
    """Inteiro com separador de milhar: ``fmt_int(262144) == "262.144"``."""
    return f"{int(value):,}".replace(",", ".")


def pct(fraction: float, decimals: int = 2) -> str:
    """Fração em [0, 1] como porcentagem: ``pct(0.0512) == "5,12 %"``."""
    return fmt(100.0 * fraction, decimals) + " %"


def window_text(size: int) -> str:
    return f"{int(size)} × {int(size)}"


# --------------------------------------------------------------------------- #
# Estruturas de dados
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Param:
    """Descrição de um parâmetro ajustável pelo usuário.

    ``kind`` define o controle usado na interface:

    * ``"int"`` / ``"float"``: controle deslizante com caixa numérica;
    * ``"odd"``: tamanho de janela (inteiro ímpar), exibido como ``n × n``;
    * ``"choice"``: lista de opções ``choices = ((valor, rótulo), ...)``;
    * ``"bool"``: caixa de seleção;
    * ``"seed"``: semente do gerador aleatório, com botão para sortear.

    ``enabled_if(valores)`` desabilita o controle quando ele não se aplica e
    ``dynamic(valores, formato_da_imagem)`` devolve limites que dependem do
    contexto (chaves ``minimum``, ``maximum`` e ``step``).
    """

    key: str
    label: str
    kind: str
    default: Any
    minimum: float = 0.0
    maximum: float = 100.0
    step: float = 1.0
    decimals: int = 2
    choices: Tuple[Tuple[Any, str], ...] = ()
    tip: str = ""
    log_scale: bool = False
    enabled_if: Optional[Callable[[Values], bool]] = None
    dynamic: Optional[Callable[[Values, Tuple[int, ...]], Dict[str, float]]] = None


@dataclass
class Output:
    """Imagem resultante de um processo."""

    title: str
    image: np.ndarray
    suffix: str = ""


@dataclass
class ImageExtra:
    """Imagem acessória (espectro, máscara, componente do gradiente...)."""

    title: str
    image: np.ndarray
    note: str = ""


@dataclass
class CurveExtra:
    """Curva acessória, como a função de transformação ``s = T(r)``."""

    title: str
    x: np.ndarray
    y: np.ndarray
    x_label: str = "r (entrada)"
    y_label: str = "s (saída)"
    x_range: Tuple[float, float] = (0.0, 255.0)
    y_range: Tuple[float, float] = (0.0, 255.0)
    identity: bool = False
    markers: Tuple[Tuple[float, str], ...] = ()


@dataclass
class KernelExtra:
    """Máscara (kernel) de um filtro espacial."""

    title: str
    kernel: np.ndarray
    note: str = ""


@dataclass
class Result:
    outputs: List[Output]
    extras: List[Any] = field(default_factory=list)
    metrics: List[Tuple[str, str]] = field(default_factory=list)
    marks: List[Tuple[float, str]] = field(default_factory=list)
    band: Optional[Tuple[int, int]] = None


@dataclass(frozen=True)
class Process:
    key: str
    name: str
    group: str
    modes: FrozenSet[str]
    run: Callable[[np.ndarray, Values], Result]
    params: Tuple[Param, ...] = ()
    formula: str = ""
    effect: str = ""
    slug: str = ""
    summary: Optional[Callable[[Values], str]] = None
    adjust: Optional[Callable[[Values, str], Values]] = None
    extras_first: bool = False

    def defaults(self) -> Values:
        return {param.key: param.default for param in self.params}

    def accepts(self, mode: str) -> bool:
        return mode in self.modes

    def describe(self, values: Values) -> str:
        """Nome do processo com os parâmetros usados, para histórico e legendas."""
        if self.summary is None:
            return self.name
        return f"{self.name} ({self.summary(values)})"

    @property
    def help_html(self) -> str:
        return HELP.get(self.key, "")

    def unavailable_reason(self, mode: str) -> str:
        if self.accepts(mode):
            return ""
        if mode == GRAY:
            return "Disponível apenas para imagens coloridas (RGB)."
        return (
            "Disponível apenas para imagens em escala de cinza. "
            "Use Editar › Converter para escala de cinza para habilitar."
        )


# --------------------------------------------------------------------------- #
# Auxiliares usados pelos processos
# --------------------------------------------------------------------------- #

def _transfer_curve(title: str, lut: np.ndarray, markers=()) -> CurveExtra:
    return CurveExtra(
        title=title,
        x=np.arange(256, dtype=np.float64),
        y=lut.astype(np.float64),
        identity=True,
        markers=tuple(markers),
    )


def _changed_fraction(before: np.ndarray, after: np.ndarray) -> float:
    """Fração de pixels cujo valor foi alterado."""
    different = before != after
    if different.ndim == 3:
        different = different.any(axis=-1)
    return float(different.mean())


def _clipped_fraction(values: np.ndarray) -> float:
    """Fração dos valores que ficam fora de [0, 255] e serão saturados."""
    return float(((values < -0.5) | (values > 255.5)).mean())


def _finish(values: np.ndarray, mode: str) -> np.ndarray:
    """Converte um resultado real para 8 bits por saturação ou por ajuste de escala."""
    return rescale(values) if mode == "rescale" else to_uint8(values)


# --------------------------------------------------------------------------- #
# Parâmetros reutilizados por vários processos
# --------------------------------------------------------------------------- #

BORDER_CHOICES = (
    ("replicate", "Replicar a borda"),
    ("zero", "Preencher com zeros"),
    ("reflect", "Espelhar a imagem"),
)
OUTPUT_CHOICES = (
    ("clip", "Saturar em [0, 255]"),
    ("rescale", "Ajustar a escala (min-max)"),
)


def _window(default: int = 3, label: str = "Tamanho da janela", maximum: int = 31, tip: str = "") -> Param:
    return Param(
        "size", label, "odd", default, minimum=3, maximum=maximum, step=2,
        tip=tip or "Lado da janela quadrada n × n (ímpar) que percorre a imagem.",
    )


def _border() -> Param:
    return Param(
        "border", "Tratamento de borda", "choice", "replicate", choices=BORDER_CHOICES,
        tip="Como a imagem é estendida para que a janela caiba nos pixels da borda.",
    )


def _seed() -> Param:
    return Param(
        "seed", "Semente aleatória", "seed", 1, minimum=0, maximum=999999,
        tip="A mesma semente gera sempre o mesmo ruído. Sorteie outra para obter uma nova amostra.",
    )


def _output_mode(default: str) -> Param:
    return Param(
        "output", "Ajuste da saída", "choice", default, choices=OUTPUT_CHOICES,
        tip=(
            "Saturar: valores abaixo de 0 viram 0 e acima de 255 viram 255. "
            "Ajustar a escala: o menor valor vira 0 e o maior vira 255."
        ),
    )


# --------------------------------------------------------------------------- #
# Cor
# --------------------------------------------------------------------------- #

def _run_rgb(img: np.ndarray, p: Values) -> Result:
    red, green, blue = color.split_rgb(img)
    return Result(
        outputs=[
            Output("Canal R (vermelho)", red, "R"),
            Output("Canal G (verde)", green, "G"),
            Output("Canal B (azul)", blue, "B"),
        ],
        metrics=[
            ("Média do canal R", fmt(float(red.mean()))),
            ("Média do canal G", fmt(float(green.mean()))),
            ("Média do canal B", fmt(float(blue.mean()))),
        ],
    )


def _run_hsv(img: np.ndarray, p: Values) -> Result:
    hue, saturation, value = color.split_hsv(img)
    return Result(
        outputs=[
            Output("Canal H (matiz)", hue, "H"),
            Output("Canal S (saturação)", saturation, "S"),
            Output("Canal V (valor)", value, "V"),
        ],
        metrics=[
            ("Saturação média", pct(float(saturation.mean()) / 255.0, 1)),
            ("Valor (brilho) médio", pct(float(value.mean()) / 255.0, 1)),
            ("Pixels sem cor (S = 0)", pct(float((saturation == 0).mean()), 1)),
        ],
    )


# --------------------------------------------------------------------------- #
# Transformações de intensidade
# --------------------------------------------------------------------------- #

def _run_threshold(img: np.ndarray, p: Values) -> Result:
    k = int(p["k"])
    lut = intensity.threshold_lut(k)
    out = intensity.apply_lut(img, lut)
    white = float((out == 255).mean())
    otsu = metrics.otsu_threshold(metrics.histogram(img))
    return Result(
        outputs=[Output("Imagem limiarizada", out)],
        extras=[_transfer_curve("Função de transformação", lut, [(k, f"k = {k}")])],
        metrics=[
            ("Pixels acima do limiar (brancos)", pct(white)),
            ("Pixels até o limiar (pretos)", pct(1.0 - white)),
            ("Limiar sugerido pelo método de Otsu", str(otsu)),
        ],
        marks=[(k, "k")],
    )


def _run_log(img: np.ndarray, p: Values) -> Result:
    normalized = p["scale"] == "unit"
    lut = intensity.log_lut(float(p["c"]), p["base"], normalized)
    out = intensity.apply_lut(img, lut)
    full_scale = intensity.log_full_scale_gain(p["base"], normalized)
    return Result(
        outputs=[Output("Transformação logarítmica", out)],
        extras=[_transfer_curve("Função de transformação", lut)],
        metrics=[
            ("Ganho de fundo de escala", fmt(full_scale, 4)),
            ("Pixels saturados em 255", pct(float((out == 255).mean()))),
        ],
    )


def _adjust_log(values: Values, changed: str) -> Values:
    # Ao trocar a escala ou a base, o ganho volta ao valor de fundo de escala
    # correspondente, para que a imagem não fique toda preta ou toda branca.
    if changed in ("scale", "base"):
        gain = intensity.log_full_scale_gain(values["base"], values["scale"] == "unit")
        return {"c": round(gain, 2)}
    return {}


def _log_gain_limits(values: Values, shape) -> Dict[str, float]:
    if values.get("scale") == "unit":
        return {"minimum": 0.0, "maximum": 10.0, "step": 0.05}
    return {"minimum": 0.0, "maximum": 300.0, "step": 1.0}


def _run_power(img: np.ndarray, p: Values) -> Result:
    lut = intensity.power_lut(float(p["c"]), float(p["gamma"]))
    out = intensity.apply_lut(img, lut)
    return Result(
        outputs=[Output("Transformação de potência", out)],
        extras=[_transfer_curve("Função de transformação", lut)],
        metrics=[
            ("Pixels saturados em 255", pct(float((out == 255).mean()))),
            ("Pixels em 0", pct(float((out == 0).mean()))),
        ],
    )


def _run_equalize(img: np.ndarray, p: Values) -> Result:
    min_to_zero = bool(p.get("min_to_zero", False))
    lut = intensity.equalization_lut(img, min_to_zero)
    out = intensity.apply_lut(img, lut)
    lowest = int(img.min())
    return Result(
        outputs=[Output("Imagem equalizada", out)],
        extras=[_transfer_curve("Transformação (CDF × 255)", lut)],
        metrics=[
            ("Níveis distintos na entrada", str(len(np.unique(img)))),
            ("Níveis distintos na saída", str(len(np.unique(out)))),
            (f"Pixels no menor nível ({lowest})", pct(float(np.mean(img == lowest)))),
            (f"Menor nível {lowest} vai para", str(int(lut[lowest]))),
        ],
    )


def _run_slicing(img: np.ndarray, p: Values) -> Result:
    low, high = sorted((int(p["a"]), int(p["b"])))
    preserve = p["background"] == "keep"
    lut = intensity.slicing_lut(low, high, preserve, int(p["highlight"]))
    out = intensity.apply_lut(img, lut)
    inside = float(((img >= low) & (img <= high)).mean())
    return Result(
        outputs=[Output("Fatiamento por intensidade", out)],
        extras=[_transfer_curve("Função de transformação", lut)],
        metrics=[
            (f"Pixels na faixa [{low}, {high}]", pct(inside)),
            ("Pixels fora da faixa (fundo)", pct(1.0 - inside)),
        ],
        marks=[(low, "A"), (high, "B")],
        band=(low, high),
    )


def _adjust_slicing(values: Values, changed: str) -> Values:
    a, b = values["a"], values["b"]
    if a > b:
        return {"b": a} if changed == "a" else {"a": b}
    return {}


# --------------------------------------------------------------------------- #
# Filtragem espacial
# --------------------------------------------------------------------------- #

def _run_gaussian(img: np.ndarray, p: Values) -> Result:
    size, sigma = int(p["size"]), float(p["sigma"])
    out = to_uint8(spatial.gaussian_filter(img, size, sigma, p["border"]))
    kernel = spatial.gaussian_kernel(size, sigma)
    recommended = int(2 * np.ceil(3.0 * sigma) + 1)
    return Result(
        outputs=[Output("Filtro de média gaussiana", out)],
        extras=[KernelExtra("Máscara gaussiana", kernel, f"{window_text(size)}, σ = {fmt_compact(sigma)}")],
        metrics=[
            ("Soma dos coeficientes da máscara", fmt(float(kernel.sum()), 4)),
            ("Alcance da janela", f"± {fmt((size // 2) / sigma, 2)} σ"),
            ("Janela que comporta ± 3σ", window_text(max(3, recommended))),
        ],
    )


def _order_filter(function, title: str):
    def run(img: np.ndarray, p: Values) -> Result:
        out = function(img, int(p["size"]), p["border"])
        return Result(
            outputs=[Output(title, out)],
            metrics=[("Pixels alterados pelo filtro", pct(_changed_fraction(img, out)))],
        )
    return run


def _run_unsharp(img: np.ndarray, p: Values) -> Result:
    size, sigma, gain = int(p["size"]), float(p["sigma"]), float(p["gain"])
    sharp, mask = spatial.unsharp_mask(img, size, sigma, gain, p["border"], p["blur"])
    if p["blur"] == "box":
        kernel, note = spatial.box_kernel(size), f"média simples {window_text(size)}"
    else:
        kernel, note = spatial.gaussian_kernel(size, sigma), f"{window_text(size)}, σ = {fmt_compact(sigma)}"
    return Result(
        outputs=[Output("Imagem aguçada", to_uint8(sharp))],
        extras=[
            ImageExtra("Máscara de nitidez", rescale(mask), "original − borrada, ajustada"),
            KernelExtra("Máscara de suavização", kernel, note),
        ],
        metrics=[
            ("Faixa da máscara", f"[{fmt(float(mask.min()), 1)}; {fmt(float(mask.max()), 1)}]"),
            ("Valores fora de [0, 255]", pct(_clipped_fraction(sharp))),
        ],
    )


def _run_laplacian(img: np.ndarray, p: Values) -> Result:
    size, diagonals, gain = int(p["size"]), p["neighbors"] == "8", float(p["gain"])
    sharp, lap = spatial.laplacian_sharpen(img, size, diagonals, gain, p["border"])
    kernel = spatial.laplacian_kernel(size, diagonals)
    return Result(
        outputs=[
            Output("Imagem realçada", to_uint8(sharp), "realce"),
            Output("Laplaciano ajustado", rescale(lap), "laplaciano"),
        ],
        extras=[KernelExtra("Máscara do Laplaciano", kernel, f"{window_text(size)}, soma zero")],
        metrics=[
            ("Faixa do Laplaciano", f"[{fmt(float(lap.min()), 0)}; {fmt(float(lap.max()), 0)}]"),
            ("Valores fora de [0, 255]", pct(_clipped_fraction(sharp))),
        ],
    )


def _run_sobel(img: np.ndarray, p: Values) -> Result:
    size = int(p["size"])
    vertical, horizontal = spatial.sobel(img, size, p["border"])
    magnitude = spatial.gradient_magnitude(vertical, horizontal, p["magnitude"])
    k_vertical, k_horizontal = spatial.sobel_kernels(size)
    return Result(
        outputs=[Output("Gradiente de Sobel (magnitude)", _finish(magnitude, p["output"]))],
        extras=[
            ImageExtra("Componente vertical", rescale(np.abs(vertical)), "realça bordas horizontais"),
            ImageExtra("Componente horizontal", rescale(np.abs(horizontal)), "realça bordas verticais"),
            KernelExtra("Máscara vertical", k_vertical, "derivada ao longo das linhas"),
            KernelExtra("Máscara horizontal", k_horizontal, "derivada ao longo das colunas"),
        ],
        metrics=[
            ("Magnitude máxima do gradiente", fmt(float(magnitude.max()), 1)),
            ("Magnitude média do gradiente", fmt(float(magnitude.mean()), 1)),
        ],
    )


# --------------------------------------------------------------------------- #
# Filtragem em frequência
# --------------------------------------------------------------------------- #

def _cutoff_limits(values: Values, shape) -> Dict[str, float]:
    spectrum_shape = frequency.padded_shape(shape, bool(values.get("pad", True)))
    return {"minimum": 1.0, "maximum": float(max(2, int(frequency.max_cutoff(spectrum_shape))))}


def _cutoff() -> Param:
    return Param(
        "d0", "Frequência de corte D0", "float", 30.0, minimum=1.0, maximum=2000.0, step=1.0, decimals=1,
        dynamic=_cutoff_limits,
        tip="Raio de corte, em amostras de frequência, medido a partir do centro do espectro.",
    )


def _order() -> Param:
    return Param(
        "order", "Ordem n", "int", 2, minimum=1, maximum=20, step=1,
        tip="Ordens maiores tornam a transição mais abrupta (mais próxima do filtro ideal).",
    )


def _padding() -> Param:
    return Param(
        "pad", "Preencher com zeros (P = 2M, Q = 2N)", "bool", True,
        tip=(
            "Dobra o tamanho da imagem com zeros antes da transformada, evitando o erro de "
            "sobreposição (wraparound). D0 é medido no espectro com o tamanho usado."
        ),
    )


def _frequency_filter(kind: str, is_highpass: bool, title: str):
    def run(img: np.ndarray, p: Values) -> Result:
        cutoff = float(p["d0"])

        def transfer(shape):
            if kind == "gaussian":
                lowpass = frequency.gaussian_lowpass(shape, cutoff)
            else:
                lowpass = frequency.butterworth_lowpass(shape, cutoff, int(p["order"]))
            return frequency.highpass(lowpass) if is_highpass else lowpass

        result = frequency.filter_frequency(img, transfer, bool(p["pad"]))
        out = _finish(result.filtered, p.get("output", "clip"))
        distance, profile = frequency.radial_profile(result.transfer)
        # O gráfico mostra a região em torno do corte, onde H varia.
        span = min(float(distance[-1]), max(16.0, 4.0 * cutoff))
        shown = distance <= span
        distance, profile = distance[shown], profile[shown]
        rows, cols = result.padded_shape
        return Result(
            outputs=[Output(title, out)],
            extras=[
                ImageExtra("Espectro da entrada", result.spectrum_in, "log(1 + |F(u, v)|)"),
                ImageExtra("Filtro H(u, v)", frequency.transfer_image(result.transfer), "branco = 1, preto = 0"),
                ImageExtra("Espectro da saída", result.spectrum_out, "log(1 + |H · F|)"),
                CurveExtra(
                    "Perfil radial de H", distance, profile,
                    x_label="D (distância ao centro)", y_label="H",
                    x_range=(0.0, span), y_range=(0.0, 1.0),
                    markers=((cutoff, "D0"),),
                ),
            ],
            metrics=[
                ("Tamanho do espectro (P × Q)", f"{rows} × {cols}"),
                ("Potência espectral preservada", pct(result.power_kept, 3)),
                ("Valores fora de [0, 255]", pct(_clipped_fraction(result.filtered))),
            ],
        )
    return run


# --------------------------------------------------------------------------- #
# Restauração e ruído
# --------------------------------------------------------------------------- #

def _run_adaptive_median(img: np.ndarray, p: Values) -> Result:
    max_size = int(p["size"])
    out, used = spatial.adaptive_median_filter(img, max_size, p["border"])
    sizes, counts = np.unique(used, return_counts=True)
    shares = [(int(size), count / used.size) for size, count in zip(sizes, counts)]
    # Uma linha resume em que tamanho de janela os pixels foram resolvidos.
    names = [f"{size}×{size}" for size, _ in shares[:3]]
    values = [fmt(100.0 * share, 1) for _, share in shares[:3]]
    if len(shares) > 3:
        names.append("maiores")
        values.append(fmt(100.0 * sum(share for _, share in shares[3:]), 1))
    return Result(
        outputs=[Output("Filtro adaptativo de mediana", out)],
        extras=[ImageExtra("Janela usada por pixel", rescale(used), "mais claro = janela maior")],
        metrics=[
            ("Pixels alterados pelo filtro", pct(_changed_fraction(img, out))),
            ("Resolvidos em " + " / ".join(names), " / ".join(values) + " %"),
        ],
    )


def _run_gaussian_noise(img: np.ndarray, p: Values) -> Result:
    noisy, sample = noise.gaussian_noise(
        img, float(p["mean"]), float(p["sigma"]), float(p["gain"]), int(p["seed"])
    )
    return Result(
        outputs=[Output("Imagem com ruído gaussiano", noisy)],
        extras=[ImageExtra("Ruído somado", to_uint8(128.0 + sample), "zero = cinza médio (128)")],
        metrics=[
            ("Média do ruído (medida)", fmt(float(sample.mean()), 2)),
            ("Desvio padrão do ruído (medido)", fmt(float(sample.std()), 2)),
            ("Valores fora de [0, 255]", pct(_clipped_fraction(img + sample))),
        ],
    )


def _impulse_probabilities(p: Values) -> Tuple[float, float]:
    salt = float(p["ps"]) if p["kind"] in ("both", "salt") else 0.0
    pepper = float(p["pp"]) if p["kind"] in ("both", "pepper") else 0.0
    return salt, pepper


def _run_impulse_noise(img: np.ndarray, p: Values) -> Result:
    salt_probability, pepper_probability = _impulse_probabilities(p)
    noisy, salt, pepper = noise.impulse_noise(img, salt_probability, pepper_probability, int(p["seed"]))
    noise_map = np.full(img.shape[:2], 128, dtype=np.uint8)
    noise_map[salt] = 255
    noise_map[pepper] = 0
    titles = {"both": "Imagem com ruído sal e pimenta", "salt": "Imagem com ruído sal", "pepper": "Imagem com ruído pimenta"}
    return Result(
        outputs=[Output(titles[p["kind"]], noisy)],
        extras=[ImageExtra("Mapa do ruído", noise_map, "branco = sal, preto = pimenta")],
        metrics=[
            ("Pixels com sal (medido)", pct(float(salt.mean()))),
            ("Pixels com pimenta (medido)", pct(float(pepper.mean()))),
            ("Total de pixels corrompidos", pct(float((salt | pepper).mean()))),
        ],
    )


def _adjust_impulse(values: Values, changed: str) -> Values:
    salt, pepper = values["ps"], values["pp"]
    if values["kind"] == "both" and salt + pepper > 1.0:
        if changed == "ps":
            return {"pp": round(1.0 - salt, 3)}
        return {"ps": round(1.0 - pepper, 3)}
    return {}


def _impulse_summary(values: Values) -> str:
    salt, pepper = _impulse_probabilities(values)
    if values["kind"] == "salt":
        return f"sal, Ps = {fmt_compact(salt, 3)}"
    if values["kind"] == "pepper":
        return f"pimenta, Pp = {fmt_compact(pepper, 3)}"
    return f"Ps = {fmt_compact(salt, 3)}; Pp = {fmt_compact(pepper, 3)}"


# --------------------------------------------------------------------------- #
# Catálogo
# --------------------------------------------------------------------------- #

def _frequency_process(key, name, kind, is_highpass, formula, effect, slug) -> Process:
    params = [_cutoff()]
    if kind == "butterworth":
        params.append(_order())
    params.append(_padding())
    if is_highpass:
        params.append(_output_mode("clip"))

    def summary(values: Values) -> str:
        text = f"D0 = {fmt_compact(values['d0'], 1)}"
        if kind == "butterworth":
            text += f", n = {values['order']}"
        return text

    return Process(
        key=key, name=name, group=GROUP_FREQUENCY, modes=ANY_IMAGE,
        run=_frequency_filter(kind, is_highpass, name), params=tuple(params),
        formula=formula, effect=effect, slug=slug, summary=summary, extras_first=True,
    )


PROCESSES: List[Process] = [
    # ------------------------------ Cor -------------------------------------
    Process(
        key="rgb", name="Decomposição RGB", group=GROUP_COLOR, modes=ONLY_COLOR, run=_run_rgb,
        formula="R(x, y), G(x, y) e B(x, y): cada canal vira uma imagem em escala de cinza",
        effect=(
            "Em cada canal, quanto mais claro o pixel, maior a quantidade daquela cor primária. "
            "Branco e cinza aparecem iguais nos três canais."
        ),
        slug="rgb",
    ),
    Process(
        key="hsv", name="Decomposição HSV", group=GROUP_COLOR, modes=ONLY_COLOR, run=_run_hsv,
        formula="V = max(R, G, B)  ·  S = (max − min) / max  ·  H = ângulo da cor (0° a 360°)",
        effect=(
            "Separa a cor (H, matiz), a pureza da cor (S, saturação) e o brilho (V, valor). "
            "Cada componente é exibido em 8 bits: H de 0° a 360° vira 0 a 255."
        ),
        slug="hsv",
    ),
    # --------------------- Transformações de intensidade ---------------------
    Process(
        key="threshold", name="Limiarização", group=GROUP_INTENSITY, modes=ONLY_GRAY, run=_run_threshold,
        params=(
            Param("k", "Limiar k", "int", 127, minimum=0, maximum=255, step=1,
                  tip="Pixels com intensidade maior que k ficam brancos; os demais ficam pretos."),
        ),
        formula="g(x, y) = 255 se f(x, y) > k;  caso contrário g(x, y) = 0",
        effect=(
            "Gera uma imagem binária: pixels mais claros que o limiar ficam brancos e os demais, pretos. "
            "Aumentar k reduz a área branca."
        ),
        slug="limiar", summary=lambda v: f"k = {v['k']}",
    ),
    Process(
        key="log", name="Transformação logarítmica", group=GROUP_INTENSITY, modes=ANY_IMAGE, run=_run_log,
        params=(
            Param("c", "Ganho c", "float", 45.99, minimum=0.0, maximum=300.0, step=1.0, decimals=2,
                  dynamic=_log_gain_limits,
                  tip="Multiplica o logaritmo. O valor de fundo de escala (255 → 255) é mostrado nos dados."),
            Param("scale", "Escala de r", "choice", "full",
                  choices=(("full", "Intensidades em [0, 255]"), ("unit", "Normalizada em [0, 1]")),
                  tip="Escala em que a fórmula é avaliada. O ganho c é reajustado ao trocar de escala."),
            Param("base", "Base do logaritmo", "choice", "e",
                  choices=(("e", "Natural (ln)"), ("10", "Base 10"), ("2", "Base 2")),
                  tip="A base só muda o fator de escala. O ganho c é reajustado ao trocar de base."),
        ),
        formula="s = c · log(1 + r)",
        effect=(
            "Expande os tons escuros e comprime os claros, revelando detalhes em regiões de sombra. "
            "Acima do ganho de fundo de escala os tons claros saturam em branco."
        ),
        slug="log", summary=lambda v: f"c = {fmt_compact(v['c'])}", adjust=_adjust_log,
    ),
    Process(
        key="power", name="Transformação de potência (gama)", group=GROUP_INTENSITY, modes=ANY_IMAGE,
        run=_run_power,
        params=(
            Param("c", "Ganho c", "float", 1.0, minimum=0.0, maximum=5.0, step=0.05, decimals=2,
                  tip="Multiplica o resultado. Com c = 1 o preto e o branco são mantidos."),
            Param("gamma", "Gama γ", "float", 0.5, minimum=0.04, maximum=25.0, step=0.05, decimals=2,
                  log_scale=True,
                  tip="γ < 1 clareia a imagem; γ > 1 escurece; γ = 1 não altera."),
        ),
        formula="s = c · r^γ   (r e s normalizados em [0, 1])",
        effect=(
            "γ < 1 clareia a imagem (expande os tons escuros); γ > 1 escurece (expande os tons claros); "
            "γ = 1 com c = 1 não altera a imagem."
        ),
        slug="gama", summary=lambda v: f"c = {fmt_compact(v['c'])}, γ = {fmt_compact(v['gamma'])}",
    ),
    Process(
        key="equalize", name="Equalização de histograma", group=GROUP_INTENSITY, modes=ONLY_GRAY,
        run=_run_equalize,
        params=(
            Param("min_to_zero", "Levar o menor nível a 0", "bool", False,
                  tip=(
                      "Desmarcado: fórmula do livro, s = 255 · CDF. Marcado: s = 255 · (CDF − CDFmín) / "
                      "(1 − CDFmín), como no OpenCV. Só faz diferença quando muitos pixels têm o menor "
                      "nível (fundo preto extenso), que pela fórmula do livro fica cinza."
                  )),
        ),
        formula="s_k = (L − 1) · Σ p_r(r_j), j = 0..k   (CDF da imagem × 255)",
        effect=(
            "Espalha as intensidades por toda a faixa de 0 a 255: o histograma fica mais uniforme e o "
            "contraste global aumenta. Compare os histogramas abaixo."
        ),
        slug="equalizada",
        summary=lambda v: "menor nível → 0" if v.get("min_to_zero") else "fórmula do livro",
    ),
    Process(
        key="slicing", name="Fatiamento por intensidade", group=GROUP_INTENSITY, modes=ONLY_GRAY,
        run=_run_slicing,
        params=(
            Param("a", "Limite inferior A", "int", 100, minimum=0, maximum=255, step=1,
                  tip="Início da faixa de interesse (inclusive)."),
            Param("b", "Limite superior B", "int", 180, minimum=0, maximum=255, step=1,
                  tip="Fim da faixa de interesse (inclusive)."),
            Param("background", "Fundo", "choice", "zero",
                  choices=(("zero", "Definir para zero"), ("keep", "Preservar")),
                  tip="O que acontece com os pixels fora da faixa [A, B]."),
            Param("highlight", "Valor de realce", "int", 255, minimum=0, maximum=255, step=1,
                  tip="Intensidade atribuída aos pixels dentro da faixa [A, B]."),
        ),
        formula="s = v se A ≤ r ≤ B;  fora da faixa: s = 0 (fundo zero) ou s = r (fundo preservado)",
        effect=(
            "Destaca apenas os pixels com intensidade na faixa [A, B]. Com fundo zero o resultado é "
            "binário; com fundo preservado o restante da imagem permanece igual."
        ),
        slug="fatiamento",
        summary=lambda v: (
            f"[{min(v['a'], v['b'])}, {max(v['a'], v['b'])}], "
            + ("fundo preservado" if v["background"] == "keep" else "fundo zero")
        ),
        adjust=_adjust_slicing,
    ),
    # --------------------------- Filtragem espacial --------------------------
    Process(
        key="gaussian", name="Filtro de média gaussiana", group=GROUP_SPATIAL, modes=ANY_IMAGE,
        run=_run_gaussian,
        params=(
            _window(5),
            Param("sigma", "Desvio padrão σ", "float", 1.0, minimum=0.1, maximum=20.0, step=0.1, decimals=2,
                  tip="Largura da gaussiana. Regra prática: janela com lado próximo de 6σ."),
            _border(),
        ),
        formula="w(s, t) = K · exp(−(s² + t²) / (2σ²)),  com Σ w = 1",
        effect=(
            "Suaviza a imagem e atenua ruído: cada pixel vira a média ponderada dos vizinhos, com mais "
            "peso para os mais próximos. Quanto maiores σ e a janela, maior o borramento."
        ),
        slug="gaussiano",
        summary=lambda v: f"{window_text(v['size'])}, σ = {fmt_compact(v['sigma'])}",
    ),
    Process(
        key="median", name="Filtro de mediana", group=GROUP_SPATIAL, modes=ANY_IMAGE,
        run=_order_filter(spatial.median_filter, "Filtro de mediana"),
        params=(_window(3), _border()),
        formula="g(x, y) = mediana{ f(s, t) },  (s, t) na janela n × n",
        effect=(
            "Remove ruído impulsivo (sal e pimenta) preservando as bordas melhor que um filtro de média. "
            "Janelas maiores removem mais ruído, mas apagam detalhes finos."
        ),
        slug="mediana", summary=lambda v: window_text(v["size"]),
    ),
    Process(
        key="minimum", name="Filtro de mínimo", group=GROUP_SPATIAL, modes=ANY_IMAGE,
        run=_order_filter(spatial.min_filter, "Filtro de mínimo"),
        params=(_window(3), _border()),
        formula="g(x, y) = mín{ f(s, t) },  (s, t) na janela n × n",
        effect=(
            "Escurece a imagem: regiões escuras crescem e pontos claros isolados (ruído sal) desaparecem. "
            "Em compensação, o ruído pimenta é ampliado."
        ),
        slug="minimo", summary=lambda v: window_text(v["size"]),
    ),
    Process(
        key="maximum", name="Filtro de máximo", group=GROUP_SPATIAL, modes=ANY_IMAGE,
        run=_order_filter(spatial.max_filter, "Filtro de máximo"),
        params=(_window(3), _border()),
        formula="g(x, y) = máx{ f(s, t) },  (s, t) na janela n × n",
        effect=(
            "Clareia a imagem: regiões claras crescem e pontos escuros isolados (ruído pimenta) "
            "desaparecem. Em compensação, o ruído sal é ampliado."
        ),
        slug="maximo", summary=lambda v: window_text(v["size"]),
    ),
    Process(
        key="unsharp", name="Máscara de aguçamento", group=GROUP_SPATIAL, modes=ANY_IMAGE, run=_run_unsharp,
        params=(
            Param("gain", "Ganho k", "float", 1.0, minimum=0.0, maximum=10.0, step=0.1, decimals=2,
                  tip="k = 1: máscara de nitidez. k > 1: filtragem high-boost (realce mais forte)."),
            _window(5),
            Param("blur", "Suavização", "choice", "gaussian",
                  choices=(("gaussian", "Gaussiana"), ("box", "Média simples")),
                  tip="Filtro usado para borrar a imagem antes da subtração."),
            Param("sigma", "Desvio padrão σ", "float", 1.0, minimum=0.1, maximum=20.0, step=0.1, decimals=2,
                  enabled_if=lambda v: v.get("blur") == "gaussian",
                  tip="Largura da gaussiana usada no borramento."),
            _border(),
        ),
        formula="g = f + k · (f − f_borrada)",
        effect=(
            "Realça bordas e detalhes somando à imagem a diferença entre ela e sua versão borrada. "
            "k = 1 é a máscara de nitidez; k > 1 é a filtragem high-boost."
        ),
        slug="agucamento",
        summary=lambda v: f"k = {fmt_compact(v['gain'])}, {window_text(v['size'])}",
    ),
    Process(
        key="laplacian", name="Realce por Laplaciano", group=GROUP_SPATIAL, modes=ANY_IMAGE,
        run=_run_laplacian,
        params=(
            _window(3),
            Param("neighbors", "Vizinhança", "choice", "4",
                  choices=(("4", "4 vizinhos (sem diagonais)"), ("8", "8 vizinhos (com diagonais)")),
                  tip="Define a máscara: com diagonais o realce é mais forte e igual em todas as direções."),
            Param("gain", "Ganho c", "float", 1.0, minimum=0.0, maximum=5.0, step=0.05, decimals=2,
                  tip="Peso do Laplaciano subtraído da imagem."),
            _border(),
        ),
        formula="∇²f = f(x+1, y) + f(x−1, y) + f(x, y+1) + f(x, y−1) − 4 f(x, y)   ·   g = f − c · ∇²f",
        effect=(
            "O Laplaciano (derivada segunda) responde às transições de intensidade. Subtraí-lo da imagem "
            "deixa bordas e detalhes mais nítidos."
        ),
        slug="laplaciano",
        summary=lambda v: f"{window_text(v['size'])}, {v['neighbors']} vizinhos, c = {fmt_compact(v['gain'])}",
    ),
    Process(
        key="sobel", name="Gradiente de Sobel", group=GROUP_SPATIAL, modes=ANY_IMAGE, run=_run_sobel,
        params=(
            _window(3, tip="3 × 3 é a máscara clássica; janelas maiores usam a generalização binomial."),
            Param("magnitude", "Magnitude", "choice", "euclidean",
                  choices=(("euclidean", "√(gx² + gy²)"), ("absolute", "|gx| + |gy|")),
                  tip="Forma de combinar os dois componentes do gradiente."),
            _output_mode("clip"),
            _border(),
        ),
        formula="M(x, y) = √(gx² + gy²),  com gx e gy obtidos pelas máscaras de Sobel",
        effect=(
            "Mostra a magnitude do gradiente (derivada primeira): as bordas aparecem claras, tanto mais "
            "quanto mais abrupta a transição, e as regiões uniformes ficam escuras."
        ),
        slug="sobel", summary=lambda v: window_text(v["size"]),
    ),
    # ------------------------- Filtragem em frequência -----------------------
    _frequency_process(
        "gauss_lp", "Passa-baixa gaussiano", "gaussian", False,
        "H(u, v) = exp(−D²(u, v) / (2 D0²))",
        "Atenua as altas frequências: a imagem fica borrada, sem ringing. Quanto menor D0, maior o borramento.",
        "pb_gaussiano",
    ),
    _frequency_process(
        "gauss_hp", "Passa-alta gaussiano", "gaussian", True,
        "H(u, v) = 1 − exp(−D²(u, v) / (2 D0²))",
        "Remove as baixas frequências, inclusive o nível médio: restam bordas e detalhes sobre fundo "
        "escuro. Quanto maior D0, mais finos os detalhes que restam.",
        "pa_gaussiano",
    ),
    _frequency_process(
        "butter_lp", "Passa-baixa de Butterworth", "butterworth", False,
        "H(u, v) = 1 / (1 + (D(u, v) / D0)^(2n))",
        "Borra a imagem com transição controlada pela ordem n: ordens baixas lembram o gaussiano; "
        "ordens altas se aproximam do filtro ideal e produzem ringing.",
        "pb_butterworth",
    ),
    _frequency_process(
        "butter_hp", "Passa-alta de Butterworth", "butterworth", True,
        "H(u, v) = 1 / (1 + (D0 / D(u, v))^(2n))",
        "Preserva bordas e detalhes e elimina as variações suaves. Ordens maiores tornam o corte mais "
        "abrupto e podem produzir ringing.",
        "pa_butterworth",
    ),
    # --------------------------- Restauração e ruído -------------------------
    Process(
        key="adaptive_median", name="Filtro adaptativo de mediana", group=GROUP_RESTORATION,
        modes=ANY_IMAGE, run=_run_adaptive_median,
        params=(
            _window(7, label="Tamanho máximo da janela",
                    tip="A janela começa em 3 × 3 e cresce, pixel a pixel, até este tamanho (S_máx)."),
            _border(),
        ),
        formula=(
            "A: z_mín < z_med < z_máx? senão aumenta a janela (até S_máx)   ·   "
            "B: z_mín < z_xy < z_máx? mantém z_xy; senão usa z_med"
        ),
        effect=(
            "Remove ruído sal e pimenta mesmo em densidades altas e preserva mais detalhes que a mediana "
            "comum, pois só substitui os pixels identificados como impulsos."
        ),
        slug="mediana_adaptativa", summary=lambda v: f"S_máx = {window_text(v['size'])}",
    ),
    Process(
        key="gaussian_noise", name="Ruído gaussiano aditivo", group=GROUP_RESTORATION, modes=ANY_IMAGE,
        run=_run_gaussian_noise,
        params=(
            Param("sigma", "Desvio padrão σ", "float", 20.0, minimum=0.0, maximum=128.0, step=1.0, decimals=1,
                  tip="Espalhamento da distribuição, em níveis de intensidade. Quanto maior, mais forte o ruído."),
            Param("mean", "Média μ", "float", 0.0, minimum=-128.0, maximum=128.0, step=1.0, decimals=1,
                  tip="Centro da distribuição. Valores diferentes de zero clareiam ou escurecem a imagem."),
            Param("gain", "Intensidade k", "float", 1.0, minimum=0.0, maximum=5.0, step=0.05, decimals=2,
                  tip="Fator que multiplica o ruído antes de somá-lo à imagem."),
            _seed(),
        ),
        formula="g(x, y) = f(x, y) + k · n(x, y),   n ~ N(μ, σ²)",
        effect=(
            "Soma a cada pixel um valor aleatório de distribuição normal: a imagem fica granulada por "
            "inteiro. σ define a força do ruído e μ desloca o brilho médio."
        ),
        slug="ruido_gaussiano",
        summary=lambda v: (
            f"μ = {fmt_compact(v['mean'], 1)}, σ = {fmt_compact(v['sigma'], 1)}"
            + ("" if v["gain"] == 1 else f", k = {fmt_compact(v['gain'])}")
        ),
    ),
    Process(
        key="impulse_noise", name="Ruído sal, pimenta e sal e pimenta", group=GROUP_RESTORATION,
        modes=ANY_IMAGE, run=_run_impulse_noise,
        params=(
            Param("kind", "Tipo de ruído", "choice", "both",
                  choices=(("both", "Sal e pimenta"), ("salt", "Apenas sal"), ("pepper", "Apenas pimenta"))),
            Param("ps", "Probabilidade de sal Ps", "float", 0.05, minimum=0.0, maximum=1.0, step=0.01, decimals=3,
                  enabled_if=lambda v: v.get("kind") in ("both", "salt"),
                  tip="Fração dos pixels que vira branco (255)."),
            Param("pp", "Probabilidade de pimenta Pp", "float", 0.05, minimum=0.0, maximum=1.0, step=0.01,
                  decimals=3, enabled_if=lambda v: v.get("kind") in ("both", "pepper"),
                  tip="Fração dos pixels que vira preto (0)."),
            _seed(),
        ),
        formula="P(g = 255) = Ps (sal)   ·   P(g = 0) = Pp (pimenta)   ·   P(g = f) = 1 − Ps − Pp",
        effect=(
            "Troca pixels aleatórios por branco (sal) e/ou preto (pimenta), mantendo os demais intactos. "
            "Ps e Pp definem a fração de pixels afetada por cada tipo."
        ),
        slug="sal_pimenta", summary=_impulse_summary, adjust=_adjust_impulse,
    ),
]

BY_KEY: Dict[str, Process] = {process.key: process for process in PROCESSES}


def by_group() -> List[Tuple[str, List[Process]]]:
    """Processos agrupados, na ordem em que aparecem na interface."""
    return [(group, [p for p in PROCESSES if p.group == group]) for group in GROUPS]


def resolve_limits(param: Param, values: Values, shape: Sequence[int]) -> Tuple[float, float, float]:
    """Limites ``(mínimo, máximo, passo)`` do parâmetro para a imagem e os valores atuais."""
    minimum, maximum, step = param.minimum, param.maximum, param.step
    if param.dynamic is not None:
        dynamic = param.dynamic(values, tuple(shape))
        minimum = dynamic.get("minimum", minimum)
        maximum = dynamic.get("maximum", maximum)
        step = dynamic.get("step", step)
    return minimum, maximum, step


def clamp_values(process: Process, values: Values, shape: Sequence[int]) -> Values:
    """Garante que os valores numéricos respeitem os limites válidos para a imagem."""
    fixed = dict(values)
    for param in process.params:
        if param.kind in ("int", "float", "odd", "seed"):
            minimum, maximum, _ = resolve_limits(param, fixed, shape)
            value = min(max(fixed[param.key], minimum), maximum)
            if param.kind == "odd":
                value = int(value)
                if value % 2 == 0:
                    value = value + 1 if value + 1 <= maximum else value - 1
            elif param.kind in ("int", "seed"):
                value = int(round(value))
            fixed[param.key] = value
    return fixed
