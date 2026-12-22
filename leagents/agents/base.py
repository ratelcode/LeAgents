"""Shared subprocess runner for agents that wrap LeRobot CLIs.

Runners are injectable so tests (and --dry-run) exercise the full loop
without lerobot installed or a GPU present.
"""

from __future__ import annotations

import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence


@dataclass
class RunResult:
    cmd: list[str]
    exit_code: int
    duration_s: float
    log_path: Path | None = None


Runner = Callable[[Sequence[str], Path], RunResult]


def _job_timeout_s() -> float | None:
    raw = os.environ.get("LEAGENTS_JOB_TIMEOUT_S", "172800")
    if raw.strip() in {"", "0", "none", "None"}:
        return None
    return float(raw)


def subprocess_runner(cmd: Sequence[str], log_path: Path) -> RunResult:
    """Run a command, teeing stdout+stderr to a log file.

    Training jobs stream output for hours — never buffer it in memory.
    ``LEAGENTS_JOB_TIMEOUT_S`` (default 48 h) kills a hung child; set 0 to disable.
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    timeout = _job_timeout_s()
    with log_path.open("w") as log:
        try:
            proc = subprocess.run(
                list(cmd), stdout=log, stderr=subprocess.STDOUT, timeout=timeout
            )
            code = proc.returncode
        except subprocess.TimeoutExpired:
            log.write(f"\nTIMEOUT after {timeout}s\n")
            code = 124
    return RunResult(list(cmd), code, time.monotonic() - start, log_path)


def dry_runner(cmd: Sequence[str], log_path: Path) -> RunResult:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("DRY RUN: " + " ".join(cmd) + "\n")
    return RunResult(list(cmd), 0, 0.0, log_path)
