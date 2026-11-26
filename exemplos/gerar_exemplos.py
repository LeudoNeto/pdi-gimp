"""Gera as imagens de exemplo da pasta ``exemplos``.

As imagens são sintéticas (desenhadas por este script), para que o projeto
não dependa de fotografias de terceiros. Cada elemento da cena foi escolhido
para evidenciar um grupo de processos:

* esferas sombreadas e fundo em degradê: tons suaves, bons para avaliar ruído
  e suavização;
* tabuleiro, barras e linhas finas: bordas abruptas, para filtros de
  aguçamento, Sobel e Laplaciano;
* placa de zonas (anéis cada vez mais finos): mostra quais frequências um
  filtro passa-baixa ou passa-alta preserva;
* escala de cinzas em degraus: referência para as transformações de
  intensidade, limiarização e fatiamento;
* barras e roda de cores: para as decomposições RGB e HSV.

Uso:  python exemplos/gerar_exemplos.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from pdi.core.color import hsv_to_rgb  # noqa: E402

SIZE = 512
LIGHT = np.array([-0.45, -0.60, 0.66])
LIGHT = LIGHT / np.linalg.norm(LIGHT)


def grid(size: int = SIZE):
    y, x = np.mgrid[0:size, 0:size].astype(np.float64)
    return x, y


def smooth_step(edge0: float, edge1: float, value: np.ndarray) -> np.ndarray:
    t = np.clip((value - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def sphere(x, y, cx: float, cy: float, radius: float):
    """Esfera iluminada: devolve (cobertura, luz difusa, brilho especular)."""
    dx, dy = (x - cx) / radius, (y - cy) / radius
    r2 = dx * dx + dy * dy
    nz = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))
    diffuse = np.clip(dx * LIGHT[0] + dy * LIGHT[1] + nz * LIGHT[2], 0.0, 1.0)
    half = LIGHT + np.array([0.0, 0.0, 1.0])
    half = half / np.linalg.norm(half)
    specular = np.clip(dx * half[0] + dy * half[1] + nz * half[2], 0.0, 1.0) ** 60
    coverage = 1.0 - smooth_step(radius - 1.0, radius + 1.0, np.sqrt(r2) * radius)
    return coverage, diffuse, specular


def shadow(x, y, cx: float, cy: float, radius: float) -> np.ndarray:
    """Sombra suave projetada abaixo e à direita da esfera."""
    dx, dy = (x - cx - 0.35 * radius) / (1.15 * radius), (y - cy - 0.95 * radius) / (0.34 * radius)
    return 0.42 * np.exp(-(dx * dx + dy * dy) * 1.6)


def paste(canvas: np.ndarray, patch: np.ndarray, top: int, left: int) -> None:
    height, width = patch.shape[:2]
    canvas[top:top + height, left:left + width] = patch


def zone_plate(size: int) -> np.ndarray:
    """Anéis concêntricos cuja frequência cresce do centro para a borda."""
    x, y = grid(size)
    r2 = (x - size / 2) ** 2 + (y - size / 2) ** 2
    return 0.5 + 0.5 * np.cos(np.pi * r2 / size)


def checkerboard(size: int, square: int, low: float, high: float) -> np.ndarray:
    x, y = grid(size)
    cells = ((x // square) + (y // square)) % 2
    return np.where(cells == 0, low, high)


def line_pattern(height: int, width: int) -> np.ndarray:
    """Grupos de linhas verticais com espessuras de 1 a 4 pixels."""
    patch = np.full((height, width), 0.86)
    position = 6
    for thickness in (1, 2, 3, 4):
        for _ in range(4):
            if position + thickness >= width - 4:
                break
            patch[6:height - 6, position:position + thickness] = 0.10
            position += 2 * thickness
        position += 8
    return patch


def step_wedge(height: int, width: int, steps: int = 8) -> np.ndarray:
    x = np.arange(width)
    levels = np.floor(x / (width / steps)) / (steps - 1)
    return np.tile(np.clip(levels, 0, 1), (height, 1))


def draw_text(img: np.ndarray, text: str, position, value, size: int = 30) -> np.ndarray:
    image = Image.fromarray(img)
    try:
        font = ImageFont.load_default(size=size)
    except TypeError:       # versões antigas do Pillow
        font = ImageFont.load_default()
    ImageDraw.Draw(image).text(position, text, fill=value, font=font)
    return np.array(image)


def to_bytes(values: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(values * 255.0), 0, 255).astype(np.uint8)


def gray_scene() -> np.ndarray:
    x, y = grid()
    scene = 0.30 + 0.38 * (0.55 * x + 0.45 * y) / SIZE

    spheres = [(150, 170, 92, 0.88), (318, 262, 62, 0.55), (118, 352, 46, 0.72)]
    for cx, cy, radius, _ in spheres:
        scene = scene * (1.0 - shadow(x, y, cx, cy, radius))
    for cx, cy, radius, albedo in spheres:
        coverage, diffuse, specular = sphere(x, y, cx, cy, radius)
        shaded = albedo * (0.16 + 0.84 * diffuse) + 0.55 * specular
        scene = scene * (1.0 - coverage) + shaded * coverage

    paste(scene, zone_plate(150), 20, 342)
    paste(scene, checkerboard(112, 14, 0.14, 0.84), 316, 380)
    paste(scene, line_pattern(70, 150), 200, 342)
    paste(scene, step_wedge(40, SIZE - 40), 452, 20)

    img = to_bytes(scene)
    return draw_text(img, "UFPB · PDI", (30, 404), 236, 30)


def low_contrast(scene: np.ndarray) -> np.ndarray:
    """Comprime as intensidades em uma faixa estreita e escura (para a equalização)."""
    values = scene.astype(np.float64) / 255.0
    return to_bytes(0.30 + 0.24 * values ** 1.25)


def hue_wheel(size: int, background: np.ndarray) -> np.ndarray:
    x, y = grid(size)
    dx, dy = x - size / 2, y - size / 2
    radius = np.sqrt(dx * dx + dy * dy) / (size / 2)
    hue = (np.degrees(np.arctan2(-dy, dx)) + 360.0) % 360.0
    wheel = hsv_to_rgb(hue, np.clip(radius, 0, 1), np.ones_like(hue)).astype(np.float64) / 255.0
    inside = (1.0 - smooth_step(0.97, 1.0, radius))[..., None]
    return wheel * inside + background * (1.0 - inside)


def color_scene() -> np.ndarray:
    x, y = grid()
    t = (y / SIZE)[..., None]
    top, bottom = np.array([0.36, 0.55, 0.80]), np.array([0.86, 0.84, 0.76])
    scene = top * (1.0 - t) + bottom * t

    spheres = [
        (140, 170, 88, (0.90, 0.16, 0.14)),
        (306, 250, 64, (0.16, 0.62, 0.22)),
        (108, 346, 48, (0.16, 0.30, 0.88)),
        (246, 372, 40, (0.95, 0.80, 0.12)),
    ]
    for cx, cy, radius, _ in spheres:
        scene = scene * (1.0 - shadow(x, y, cx, cy, radius))[..., None]
    for cx, cy, radius, albedo in spheres:
        coverage, diffuse, specular = sphere(x, y, cx, cy, radius)
        shaded = np.array(albedo) * (0.18 + 0.82 * diffuse)[..., None] + 0.6 * specular[..., None]
        scene = scene * (1.0 - coverage[..., None]) + shaded * coverage[..., None]

    paste(scene, hue_wheel(150, scene[20:170, 342:492]), 20, 342)

    bars = [(1, 1, 1), (1, 1, 0), (0, 1, 1), (0, 1, 0), (1, 0, 1), (1, 0, 0), (0, 0, 1), (0, 0, 0)]
    width = (SIZE - 40) // len(bars)
    for index, bar in enumerate(bars):
        scene[430:468, 20 + index * width:20 + (index + 1) * width] = bar
    paste(scene, np.repeat(step_wedge(20, len(bars) * width)[..., None], 3, axis=2), 472, 20)

    img = to_bytes(scene)
    return draw_text(img, "UFPB · PDI", (348, 190), (255, 255, 255), 26)


def main() -> None:
    gray = gray_scene()
    images = {
        "cena_cinza.png": gray,
        "baixo_contraste.png": low_contrast(gray),
        "cena_colorida.png": color_scene(),
    }
    for name, img in images.items():
        Image.fromarray(img).save(ROOT / name)
        kind = "RGB 24 bits" if img.ndim == 3 else "cinza 8 bits"
        print(f"{name}: {img.shape[1]} x {img.shape[0]}, {kind}")


if __name__ == "__main__":
    main()
