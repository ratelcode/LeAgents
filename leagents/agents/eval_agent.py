"""Eval Agent — `lerobot-eval` LIBERO gate (DESIGN.md §3.4)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from leagents.agents.base import Runner, subprocess_runner
from leagents.config import EvalConfig
from leagents.contracts import CheckpointRecord, EvalReport
from leagents.events import Event, EventBus
from leagents.orchestrator.constitution import Constitution, ConstitutionError


class EvalError(Exception):
    pass


class EvalAgent:
    def __init__(
        self,
        cfg: EvalConfig,
        constitution: Constitution,
        bus: EventBus,
        runner: Runner = subprocess_runner,
    ):
        self.cfg = cfg
        self.constitution = constitution
        self.bus = bus
        self.runner = runner

    def build_command(
        self,
        checkpoint: CheckpointRecord,
        output_dir: Path,
        *,
        task_suite: str | None = None,
        n_episodes: int | None = None,
    ) -> list[str]:
        suite = task_suite or self.cfg.task_suite
        episodes = n_episodes or self.cfg.n_episodes
        return [
            "lerobot-eval",
            f"--policy.path={checkpoint.path}",
            f"--env.type={self.cfg.env_type}",
            f"--env.task={suite}",
            f"--eval.n_episodes={episodes}",
            # lerobot-eval rejects batch_size > n_episodes (default batch is 50)
            f"--eval.batch_size={min(self.cfg.batch_size, episodes)}",
            f"--output_dir={output_dir}",
            *self.cfg.extra_args,
        ]

    def run(
        self,
        *,
        run_id: str,
        cycle: int,
        checkpoint: CheckpointRecord,
        workdir: Path,
        task_suite: str | None = None,
        n_episodes: int | None = None,
        stage: str = "eval",
    ) -> EvalReport:
        suite = task_suite or self.cfg.task_suite
        episodes = n_episodes or self.cfg.n_episodes
        output_dir = workdir / f"cycle_{cycle}" / stage
        cmd = self.build_command(
            checkpoint, output_dir, task_suite=suite, n_episodes=episodes
        )

        for verdict in (self.constitution.check_eval(self.cfg.env_type, episodes),
                        self.constitution.check_command(cmd)):
            if not verdict.allowed:
                self.bus.emit(Event(run_id, "eval", "constitution_denied", cycle,
                                    {"rule": verdict.rule, "reason": verdict.reason}))
                raise ConstitutionError(verdict)

        self.bus.emit(Event(run_id, "eval", "job_started", cycle, {"cmd": cmd, "stage": stage}))
        # log lives outside output_dir: lerobot CLIs refuse a pre-existing output_dir
        result = self.runner(cmd, output_dir.parent / f"{stage}.log")
        self.bus.emit(Event(run_id, "eval", "job_finished", cycle,
                            {"exit_code": result.exit_code, "duration_s": result.duration_s,
                             "log": str(result.log_path)}))
        if result.exit_code != 0:
            raise EvalError(f"lerobot-eval exited {result.exit_code}, see {result.log_path}")

        success_rate, per_task, raw = self._parse_eval_info(output_dir / "eval_info.json")
        report = EvalReport(
            checkpoint=checkpoint.path,
            env_type=self.cfg.env_type,
            task_suite=suite,
            n_episodes=episodes,
            success_rate=success_rate,
            per_task=per_task,
            raw=raw,
        )
        self.bus.emit(Event(run_id, "eval", "report", cycle,
                            {"success_rate": success_rate, "task_suite": suite, "stage": stage}))
        return report

    @staticmethod
    def _parse_eval_info(path: Path) -> tuple[float, dict[str, float], dict[str, Any]]:
        """Parse lerobot-eval's eval_info.json.

        lerobot schema: {"overall": {"pc_success": <0-100>, ...},
        "per_group": {<group>: {"pc_success": ...}}, "per_task": [...]}.
        Returns (success fraction, per-task success fractions, raw data).
        Prefers the per-task list (task_id keys) so residual-RL targeting and
        failing-task notes see individual LIBERO tasks, not the suite group.
        """
        if not path.exists():
            raise EvalError(f"eval output missing: {path}")
        data: dict[str, Any] = json.loads(path.read_text())
        aggregate = data.get("overall") or data.get("aggregated") or data
        if "pc_success" in aggregate:  # percentage 0-100 by definition
            success = float(aggregate["pc_success"]) / 100.0
        elif "success_rate" in aggregate:  # fraction 0-1
            success = float(aggregate["success_rate"])
        else:
            raise EvalError(f"no success metric found in {path}")
        per_task = _per_task_scores(data)
        return success, per_task, data


def _metric_fraction(metrics: dict[str, Any]) -> float | None:
    if "pc_success" in metrics:
        return float(metrics["pc_success"]) / 100.0
    if "success_rate" in metrics:
        value = float(metrics["success_rate"])
        return value / 100.0 if value > 1.0 else value
    successes = metrics.get("successes")
    if isinstance(successes, list) and successes:
        return sum(1.0 for s in successes if s) / len(successes)
    return None


def _per_task_scores(data: dict[str, Any]) -> dict[str, float]:
    per_task: dict[str, float] = {}
    raw_tasks = data.get("per_task")
    if isinstance(raw_tasks, list):
        for item in raw_tasks:
            if not isinstance(item, dict):
                continue
            metrics = item.get("metrics") if isinstance(item.get("metrics"), dict) else item
            score = _metric_fraction(metrics) if isinstance(metrics, dict) else None
            if score is None:
                continue
            if "task_id" in item:
                key = str(item["task_id"])
            elif item.get("task"):
                key = str(item["task"])
            else:
                continue
            per_task[key] = score
    if per_task:
        return per_task
    return {
        group: float(metrics["pc_success"]) / 100.0
        for group, metrics in (data.get("per_group") or {}).items()
        if isinstance(metrics, dict) and "pc_success" in metrics
    }
