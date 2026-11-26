#!/usr/bin/env sh
# -----------------------------------------------------------------------------
#  PDI Studio - inicializador para Linux e macOS.
#
#  Na primeira execução cria um ambiente virtual Python e instala as
#  dependências (requirements.txt). Nas seguintes, apenas abre o programa.
#
#  Uso:  sh run.sh [imagem.png]
#
#  O ambiente fica em ~/.virtualenvs/pdi-studio (mude com a variável PDI_VENV).
#  No Ubuntu/Debian podem ser necessários, uma única vez:
#      sudo apt install python3-venv libxcb-cursor0
# -----------------------------------------------------------------------------
set -e

DIR="$(cd "$(dirname "$0")" && pwd)"
VENV="${PDI_VENV:-$HOME/.virtualenvs/pdi-studio}"
PY="$VENV/bin/python"

if [ ! -x "$PY" ]; then
    echo "[PDI Studio] Preparando o ambiente Python (apenas na primeira execução)..."
    if ! command -v python3 >/dev/null 2>&1; then
        echo "[ERRO] python3 não encontrado. Instale o Python 3.9 ou mais recente." >&2
        exit 1
    fi
    python3 -m venv "$VENV"
fi

if ! "$PY" -c "import PySide6.QtWidgets, PySide6.QtSvg, numpy, PIL" >/dev/null 2>&1; then
    echo "[PDI Studio] Instalando dependências (PySide6, NumPy e Pillow)..."
    "$PY" -m pip install --disable-pip-version-check -r "$DIR/requirements.txt"
fi

exec "$PY" "$DIR/main.py" "$@"
