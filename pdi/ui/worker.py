"""Execução dos processos em segundo plano.

Os processos rodam em uma thread separada para que a interface continue
respondendo. Enquanto um processo está em execução, apenas o pedido mais
recente fica aguardando: se o usuário arrasta um controle, os valores
intermediários são descartados e só o último é calculado.
"""

from __future__ import annotations

import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal

from ..core import metrics
from ..processes import Process, Result


@dataclass
class Job:
    """Pedido de execução de um processo."""

    token: Tuple[int, str]             # (versão da entrada, chave do processo)
    process: Process
    image: np.ndarray
    values: Dict[str, Any]
    original: Optional[np.ndarray] = None


@dataclass
class Outcome:
    """Resultado de um ``Job``, com as métricas já calculadas."""

    job: Job
    result: Optional[Result] = None
    error: str = ""
    elapsed: float = 0.0
    reports: List[metrics.ImageReport] = field(default_factory=list)
    versus_input: List[Optional[Tuple[float, float]]] = field(default_factory=list)
    versus_original: List[Optional[Tuple[float, float]]] = field(default_factory=list)


def execute(job: Job) -> Outcome:
    """Executa o processo e calcula histogramas e métricas das saídas."""
    outcome = Outcome(job=job)
    try:
        start = time.perf_counter()
        result = job.process.run(job.image, job.values)
        outcome.elapsed = time.perf_counter() - start
        outcome.result = result
        for output in result.outputs:
            outcome.reports.append(metrics.describe(output.image))
            outcome.versus_input.append(metrics.compare(output.image, job.image))
            outcome.versus_original.append(
                None if job.original is None else metrics.compare(output.image, job.original)
            )
    except Exception as error:      # noqa: BLE001 (o erro é exibido ao usuário)
        traceback.print_exc()
        outcome.result = None
        outcome.error = f"{type(error).__name__}: {error}"
    return outcome


class _Signals(QObject):
    done = Signal(object)


class _Task(QRunnable):
    def __init__(self, job: Job, signals: _Signals):
        super().__init__()
        self._job = job
        self._signals = signals

    def run(self) -> None:
        self._signals.done.emit(execute(self._job))


class Runner(QObject):
    """Fila de um único lugar: executa um pedido por vez e guarda só o mais recente."""

    finished = Signal(object)        # Outcome
    busyChanged = Signal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(1)
        self._signals = _Signals(self)
        self._signals.done.connect(self._on_done)
        self._running = False
        self._pending: Optional[Job] = None

    def is_busy(self) -> bool:
        return self._running

    def submit(self, job: Job) -> None:
        if self._running:
            self._pending = job
            return
        self._start(job)

    def cancel_pending(self) -> None:
        self._pending = None

    def _start(self, job: Job) -> None:
        self._running = True
        self.busyChanged.emit(True)
        self._pool.start(_Task(job, self._signals))

    def _on_done(self, outcome: Outcome) -> None:
        self._running = False
        pending, self._pending = self._pending, None
        self.finished.emit(outcome)
        if pending is not None:
            self._start(pending)
        else:
            self.busyChanged.emit(False)

    def shutdown(self) -> None:
        self._pending = None
        self._pool.waitForDone(5000)
