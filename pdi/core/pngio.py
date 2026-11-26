"""Leitura e gravação de imagens.

O software trabalha internamente com dois tipos de imagem:

* escala de cinza de 8 bits: matriz ``(M, N)`` do tipo ``uint8``;
* colorida RGB de 24 bits: matriz ``(M, N, 3)`` do tipo ``uint8``.

Arquivos PNG em outros formatos (paleta, 16 bits, com canal alfa) são
convertidos para um desses dois tipos na leitura, e cada conversão feita é
registrada em ``LoadedImage.notes`` para ser mostrada ao usuário.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Union

import numpy as np
from PIL import Image, ImageOps

PathLike = Union[str, Path]

_ALPHA_MODES = {"LA", "La", "PA", "RGBA", "RGBa"}
_GRAY_MODES = {"1", "L", "LA", "La", "I", "I;16", "I;16L", "I;16B", "I;16N", "F"}
_HIGH_DEPTH_MODES = {"I", "I;16", "I;16L", "I;16B", "I;16N", "F"}


@dataclass
class LoadedImage:
    """Imagem lida do disco, já convertida para um dos tipos internos."""

    data: np.ndarray
    path: str
    file_mode: str
    notes: List[str] = field(default_factory=list)

    @property
    def is_color(self) -> bool:
        return self.data.ndim == 3

    @property
    def name(self) -> str:
        return Path(self.path).name


def _flatten_alpha(im: Image.Image) -> Image.Image:
    """Remove a transparência compondo a imagem sobre um fundo branco."""
    rgba = im.convert("RGBA")
    background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    background.alpha_composite(rgba)
    return background.convert("RGB")


def _high_depth_to_8bit(im: Image.Image) -> np.ndarray:
    """Reduz imagens de 16 bits (ou ponto flutuante) para 8 bits."""
    values = np.array(im, dtype=np.float64)
    peak = float(values.max()) if values.size else 0.0
    if peak > 255.0:
        full_scale = 65535.0 if peak <= 65535.0 else peak
        values = values * (255.0 / full_scale)
    return np.clip(np.rint(values), 0, 255).astype(np.uint8)


def load_image(path: PathLike) -> LoadedImage:
    """Lê um arquivo de imagem e devolve os pixels em 8 bits (cinza ou RGB).

    Uma imagem cujo arquivo é RGB mas possui os três canais idênticos em todos
    os pixels não carrega informação de cor, por isso é tratada como escala de
    cinza (o que habilita os processos próprios desse tipo de imagem).
    """
    path = str(path)
    notes: List[str] = []

    with Image.open(path) as opened:
        opened.load()
        file_mode = opened.mode
        im = ImageOps.exif_transpose(opened) or opened
        has_alpha = im.mode in _ALPHA_MODES or "transparency" in im.info

        if im.mode in _HIGH_DEPTH_MODES:
            pixels = _high_depth_to_8bit(im)
            notes.append("profundidade reduzida para 8 bits")
        elif has_alpha:
            pixels = np.array(_flatten_alpha(im), dtype=np.uint8)
            notes.append("transparência removida (composição sobre fundo branco)")
        elif im.mode == "L":
            pixels = np.array(im, dtype=np.uint8)
        elif im.mode == "1":
            pixels = np.array(im.convert("L"), dtype=np.uint8)
            notes.append("imagem binária de 1 bit convertida para 8 bits")
        else:
            pixels = np.array(im.convert("RGB"), dtype=np.uint8)
            if im.mode == "P":
                notes.append("paleta de cores convertida para RGB")
            elif im.mode != "RGB":
                notes.append(f"modo {im.mode} convertido para RGB")

    if pixels.ndim == 3:
        red, green, blue = pixels[..., 0], pixels[..., 1], pixels[..., 2]
        if np.array_equal(red, green) and np.array_equal(green, blue):
            pixels = red
            if file_mode not in _GRAY_MODES:
                notes.append("canais R, G e B idênticos: tratada como escala de cinza")

    return LoadedImage(
        data=np.ascontiguousarray(pixels),
        path=path,
        file_mode=file_mode,
        notes=notes,
    )


def save_png(path: PathLike, img: np.ndarray) -> str:
    """Grava a imagem em PNG e devolve o caminho final do arquivo.

    Imagens ``(M, N)`` são gravadas em escala de cinza de 8 bits e imagens
    ``(M, N, 3)`` em RGB de 24 bits. A extensão ``.png`` é acrescentada se
    estiver ausente.
    """
    target = Path(path)
    if target.suffix.lower() != ".png":
        target = target.with_name(target.name + ".png")

    pixels = np.ascontiguousarray(img)
    if pixels.dtype != np.uint8:
        raise TypeError("a imagem a ser gravada deve ser do tipo uint8")
    if not (pixels.ndim == 2 or (pixels.ndim == 3 and pixels.shape[2] == 3)):
        raise ValueError("formato de imagem não suportado: %r" % (pixels.shape,))

    Image.fromarray(pixels).save(str(target), format="PNG")
    return str(target)
