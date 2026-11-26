"""Configuração comum dos testes."""

import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Os testes de interface rodam sem abrir janelas e sem gravar preferências.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("PDI_NO_SETTINGS", "1")


def _structured(rng, shape):
    """Imagem com rampa, bloco claro e ruído: tem bordas, regiões planas e textura."""
    rows, cols = shape[:2]
    y, x = np.mgrid[0:rows, 0:cols]
    base = 40 + 120 * x / max(cols - 1, 1) + 30 * np.sin(y / 3.0)
    base[rows // 4: rows // 2, cols // 3: 2 * cols // 3] += 70
    if len(shape) == 3:
        base = base[..., None] * np.array([1.0, 0.8, 0.6])
    noisy = base + rng.normal(0, 12, size=shape)
    return np.clip(np.rint(noisy), 0, 255).astype(np.uint8)


@pytest.fixture
def rng():
    return np.random.default_rng(12345)


@pytest.fixture
def gray(rng):
    img = _structured(rng, (40, 52))
    img.flags.writeable = False
    return img


@pytest.fixture
def color(rng):
    img = _structured(rng, (30, 36, 3))
    img.flags.writeable = False
    return img


@pytest.fixture
def random_gray(rng):
    img = rng.integers(0, 256, size=(37, 45), dtype=np.uint8)
    img.flags.writeable = False
    return img
