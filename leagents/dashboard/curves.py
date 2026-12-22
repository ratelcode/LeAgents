"""Parse artifacts the loop already writes into dashboard chart series.

lerobot-train logs MetricsTracker lines such as
``step:2K smpl:64K ep:2K epch:2.13 loss:0.083 ...``. Dry-run logs have no
metrics, so the parser returns an empty series rather than failing.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

_STEP = re.compile(r"\bstep:\s*([0-9]*\.?[0-9]+)\s*([KMB]?)", re.IGNORECASE)
_LOSS = re.compile(r"\bloss:\s*([0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)", re.IGNORECASE)
_REMOTE = re.compile(r"https://(?:[\w.-]+\.)?(?:wandb\.ai|trackio\.ai)/\S+")
_SUFFIX = {"": 1.0, "K": 1_000.0, "M": 1_000_000.0, "B": 1_000_000_000.0}


def parse_train_log(text: str) -> list[dict[str, float]]:
    points: list[dict[str, float]] = []
    for line in text.splitlines():
        step_m = _STEP.search(line)
        loss_m = _LOSS.search(line)
        if not step_m or not loss_m:
            continue
        step = float(step_m.group(1)) * _SUFFIX[step_m.group(2).upper()]
        points.append({"step": step, "loss": float(loss_m.group(1))})
    return points


def collect_run_curves(run_dir: Path) -> list[dict[str, Any]]:
    series = []
    if not run_dir.exists():
        return series
    for log_path in sorted(run_dir.glob("cycle_*/train.log")):
        try:
            cycle = int(log_path.parent.name.split("_", 1)[1])
        except (IndexError, ValueError):
            continue
        points = parse_train_log(log_path.read_text(errors="replace"))
        series.append({"cycle": cycle, "points": points})
    return series


def collect_remote_runs(run_dir: Path) -> list[str]:
    """WandB and Trackio URLs printed by lerobot-train, if any."""
    found: list[str] = []
    if not run_dir.exists():
        return found
    for log_path in sorted(run_dir.glob("cycle_*/train.log")):
        for match in _REMOTE.findall(log_path.read_text(errors="replace")):
            url = match.rstrip(").,;\"'")
            if url not in found:
                found.append(url)
    return found


def collect_recordings(run_dir: Path) -> list[str]:
    """Rerun ``.rrd`` files under the run, paths relative to the run directory."""
    if not run_dir.exists():
        return []
    return [str(path.relative_to(run_dir)) for path in sorted(run_dir.rglob("*.rrd"))]


def per_task_rows(eval_data: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not eval_data:
        return []
    parsed = eval_data.get("per_task") or {}
    if isinstance(parsed, dict) and parsed:
        return [{"task": str(k), "success_rate": float(v)} for k, v in parsed.items()]
    rows = []
    raw = eval_data.get("raw") or {}
    for item in raw.get("per_task") or []:
        if not isinstance(item, dict):
            continue
        metrics = item.get("metrics") if isinstance(item.get("metrics"), dict) else item
        score = None
        if isinstance(metrics, dict):
            if "pc_success" in metrics:
                score = float(metrics["pc_success"]) / 100.0
            elif isinstance(metrics.get("successes"), list) and metrics["successes"]:
                successes = metrics["successes"]
                score = sum(1.0 for s in successes if s) / len(successes)
        if score is None:
            continue
        key = item.get("task_id", item.get("task", item.get("task_group")))
        if key is None:
            continue
        rows.append({"task": str(key), "success_rate": score})
    return rows
