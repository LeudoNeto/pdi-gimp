"""PDI Studio: software de processamento digital de imagens.

Uso:
    python main.py                 abre o programa
    python main.py imagem.png      abre o programa já com uma imagem
    python main.py --selftest      verifica a instalação e encerra
    python main.py --reset         restaura as preferências e abre o programa

Dependências: ver requirements.txt (ou execute run.bat / run.sh, que preparam
o ambiente automaticamente).
"""

import os
import sys

MIN_PYTHON = (3, 9)


def _fail(message: str) -> None:
    """Mostra o erro mesmo quando não há terminal (execução por duplo clique)."""
    if sys.stderr is not None:
        sys.stderr.write(message + "\n")
    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.user32.MessageBoxW(None, message, "PDI Studio", 0x10)
        except Exception:       # noqa: BLE001
            pass
    sys.exit(1)


def main() -> None:
    # Com pythonw.exe (sem console) as saídas padrão não existem.
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w")

    if sys.version_info < MIN_PYTHON:
        _fail("O PDI Studio requer Python %d.%d ou mais recente." % MIN_PYTHON)

    missing = []
    for module, package in (("numpy", "numpy"), ("PIL", "Pillow"), ("PySide6", "PySide6-Essentials")):
        try:
            __import__(module)
        except ImportError:
            missing.append(package)
    if missing:
        _fail(
            "Dependências ausentes: " + ", ".join(missing) + ".\n\n"
            "Instale com:\n    python -m pip install -r requirements.txt\n\n"
            "ou execute run.bat (Windows) / run.sh (Linux e macOS), que preparam o ambiente."
        )

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    try:
        from pdi.ui.app import run

        code = run(sys.argv)
    except Exception:       # noqa: BLE001 (qualquer falha de inicialização deve ser mostrada)
        import traceback

        _fail("Erro ao iniciar o PDI Studio:\n\n" + traceback.format_exc())
    sys.exit(code)


if __name__ == "__main__":
    main()
