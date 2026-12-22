"""Improvement Agent — DexFlyWheel steps 2–5 (M1, DESIGN.md §3.5).

On promotion: optionally train a residual on stuck tasks (Phase 2), harvest
success-filtered rollouts (composed policy when the inner gate passes), and
accumulate them into a seed-compatible mix. The next cycle co-trains on
seed ∪ mix — never a separate fine-tune of the just-trained checkpoint.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from leagents.agents.base import Runner, subprocess_runner
from leagents.agents.data_agent import _local_dataset_root
from leagents.config import EvalConfig, ImproveConfig
from leagents.contracts import CheckpointRecord, DatasetRef, EvalReport
from leagents.events import Event, EventBus
from leagents.orchestrator.constitution import Constitution, ConstitutionError


class ImproveError(Exception):
    pass


def per_task_int_scores(report: EvalReport | None) -> dict[int, float]:
    if report is None:
        return {}
    scores: dict[int, float] = {}
    for key, value in report.per_task.items():
        try:
            scores[int(key)] = float(value)
        except (TypeError, ValueError):
            continue
    return scores


class ImproveAgent:
    def __init__(
        self,
        cfg: ImproveConfig,
        eval_cfg: EvalConfig,
        constitution: Constitution,
        bus: EventBus,
        runner: Runner = subprocess_runner,
        seed_dataset: str | None = None,
    ):
        self.cfg = cfg
        self.eval_cfg = eval_cfg
        self.constitution = constitution
        self.bus = bus
        self.runner = runner
        self.seed_dataset = seed_dataset

    def build_command(
        self,
        checkpoint: CheckpointRecord,
        out_dir: Path,
        repo_id: str,
        *,
        residual_path: str | None = None,
        task_id: int | None = None,
    ) -> list[str]:
        cmd = [
            sys.executable, "-m", "leagents.scripts.collect_rollouts",
            f"--policy-path={checkpoint.path}",
            f"--env-type={self.eval_cfg.env_type}",
            f"--task={self.eval_cfg.task_suite}",
            f"--episodes={self.cfg.episodes}",
            f"--out={out_dir}",
            f"--repo-id={repo_id}",
            f"--device={self.cfg.device}",
        ]
        if self.seed_dataset:
            cmd.append(f"--match-dataset={self.seed_dataset}")
        if residual_path:
            cmd.append(f"--residual-path={residual_path}")
        if task_id is not None:
            cmd.append(f"--task-id={task_id}")
        cmd.extend(self.cfg.extra_args)
        if self.cfg.task_text:
            cmd.append(f"--task-text={self.cfg.task_text}")
        return cmd

    def run(
        self, *, run_id: str, cycle: int, checkpoint: CheckpointRecord, workdir: Path,
        prev_mix: DatasetRef | None = None,
        report: EvalReport | None = None,
    ) -> tuple[DatasetRef, dict]:
        residual_path = None
        task_id = None
        if self.cfg.residual_rl.enabled:
            residual_path, task_id = self._maybe_train_residual(
                run_id, cycle, checkpoint, workdir, report
            )

        out_dir = workdir / f"cycle_{cycle}" / "rollouts"
        repo_id = f"local/{run_id}-cycle{cycle}-rollouts"
        cmd = self.build_command(
            checkpoint, out_dir, repo_id, residual_path=residual_path, task_id=task_id
        )

        for verdict in (self.constitution.check_eval(self.eval_cfg.env_type, self.cfg.episodes),
                        self.constitution.check_command(cmd)):
            if not verdict.allowed:
                self.bus.emit(Event(run_id, "improve", "constitution_denied", cycle,
                                    {"rule": verdict.rule, "reason": verdict.reason}))
                raise ConstitutionError(verdict)

        self.bus.emit(Event(run_id, "improve", "job_started", cycle, {"cmd": cmd}))
        result = self.runner(cmd, out_dir.parent / "rollouts.log")
        self.bus.emit(Event(run_id, "improve", "job_finished", cycle,
                            {"exit_code": result.exit_code, "duration_s": result.duration_s,
                             "log": str(result.log_path)}))
        if result.exit_code != 0:
            raise ImproveError(f"rollout collection exited {result.exit_code}, "
                               f"see {result.log_path}")

        summary = self._parse_summary(result.log_path)
        self.bus.emit(Event(run_id, "improve", "rollouts_collected", cycle, summary))
        ref = DatasetRef(
            repo_id=repo_id,
            root=str(out_dir),
            num_episodes=summary.get("kept"),
            notes=f"success-filtered rollouts from cycle {cycle} blessed checkpoint",
        )
        if summary.get("kept", 0) == 0:
            return (prev_mix if prev_mix else ref), summary
        if prev_mix is None:
            return ref, summary
        return self._merge(run_id, cycle, workdir, prev_mix, ref), summary

    def blend(
        self, run_id: str, cycle: int, workdir: Path, seed: DatasetRef, mix: DatasetRef
    ) -> DatasetRef:
        """Co-train dataset: seed ∪ harvested mix. Requires local roots."""
        if not self.cfg.cotrain:
            return seed
        if not mix.root:
            self.bus.emit(Event(run_id, "improve", "cotrain_skipped", cycle,
                                {"reason": "mix has no local root"}))
            return seed
        seed_root = seed.root or _local_dataset_root(seed.repo_id)
        if not seed_root:
            # Hub seed without a local root cannot be merged offline; keep seed
            # training and record why the mix was not blended this cycle.
            self.bus.emit(Event(run_id, "improve", "cotrain_skipped", cycle,
                                {"reason": "seed has no local root",
                                 "mix": mix.repo_id}))
            return seed
        if seed.root != seed_root:
            seed = seed.model_copy(update={"root": seed_root})
        return self._merge(run_id, cycle, workdir, seed, mix, stage="cotrain")

    def _maybe_train_residual(
        self,
        run_id: str,
        cycle: int,
        checkpoint: CheckpointRecord,
        workdir: Path,
        report: EvalReport | None,
    ) -> tuple[str | None, int | None]:
        scores = per_task_int_scores(report)
        targets = self.cfg.residual_rl.resolve_target_tasks(scores)
        if not targets:
            self.bus.emit(Event(run_id, "improve", "residual_skipped", cycle,
                                {"reason": "no target tasks", "scores": scores}))
            return None, None
        task_id = targets[0]
        out_dir = workdir / f"cycle_{cycle}" / f"residual_task{task_id}"
        cmd = [
            sys.executable, "-m", "leagents.scripts.train_residual",
            f"--policy-path={checkpoint.path}",
            f"--suite={self.eval_cfg.task_suite}",
            f"--task-id={task_id}",
            f"--device={self.cfg.device}",
            f"--out={out_dir}",
            f"--env-steps={self.cfg.residual_rl.env_steps}",
            f"--alpha={self.cfg.residual_rl.alpha}",
        ]
        self.bus.emit(Event(run_id, "improve", "job_started", cycle,
                            {"cmd": cmd, "stage": "residual_rl", "task_id": task_id}))
        result = self.runner(cmd, out_dir.parent / f"residual_task{task_id}.log")
        self.bus.emit(Event(run_id, "improve", "job_finished", cycle,
                            {"exit_code": result.exit_code, "duration_s": result.duration_s,
                             "log": str(result.log_path), "stage": "residual_rl"}))
        if result.exit_code != 0:
            self.bus.emit(Event(run_id, "improve", "residual_failed", cycle,
                                {"task_id": task_id, "exit_code": result.exit_code}))
            return None, None
        summary = self._parse_summary(result.log_path)
        self.bus.emit(Event(run_id, "improve", "residual_trained", cycle, summary))
        if not summary.get("gate_passed"):
            self.bus.emit(Event(run_id, "improve", "residual_gate_skipped", cycle, summary))
            return None, None
        return str(out_dir), task_id

    def _merge(
        self, run_id: str, cycle: int, workdir: Path, a: DatasetRef, b: DatasetRef,
        stage: str = "merge",
    ) -> DatasetRef:
        """Accumulate datasets: mix_{n} = a ∪ b via lerobot-edit-dataset merge."""
        mix_repo_id = f"local/{run_id}-rollouts-mix-c{cycle}" if stage == "merge" else (
            f"local/{run_id}-cotrain-c{cycle}"
        )
        mix_root = workdir / f"cycle_{cycle}" / ("rollouts_mix" if stage == "merge" else "cotrain")
        cmd = [
            "lerobot-edit-dataset",
            "--operation.type=merge",
            f"--operation.repo_ids=[{a.repo_id}, {b.repo_id}]",
            f"--operation.roots=[{a.root}, {b.root}]",
            f"--new_repo_id={mix_repo_id}",
            f"--new_root={mix_root}",
            "--push_to_hub=false",
        ]
        self.bus.emit(Event(run_id, "improve", "job_started", cycle,
                            {"cmd": cmd, "stage": stage}))
        result = self.runner(cmd, mix_root.parent / f"{stage}.log")
        self.bus.emit(Event(run_id, "improve", "job_finished", cycle,
                            {"exit_code": result.exit_code, "duration_s": result.duration_s,
                             "log": str(result.log_path)}))
        if result.exit_code != 0:
            raise ImproveError(f"dataset {stage} exited {result.exit_code}, see {result.log_path}")
        total = (a.num_episodes or 0) + (b.num_episodes or 0)
        merged = DatasetRef(repo_id=mix_repo_id, root=str(mix_root),
                            num_episodes=total or None,
                            notes=f"{stage} through cycle {cycle}")
        kind = "rollouts_merged" if stage == "merge" else "cotrain_blended"
        self.bus.emit(Event(run_id, "improve", kind, cycle,
                            {"repo_id": mix_repo_id, "episodes": total}))
        return merged

    @staticmethod
    def _parse_summary(log_path: Path | None) -> dict:
        """The collector prints a JSON summary as its LAST stdout line."""
        if log_path is None or not Path(log_path).exists():
            raise ImproveError(f"rollout log missing: {log_path}")
        for line in reversed(Path(log_path).read_text().splitlines()):
            line = line.strip()
            if line.startswith("{"):
                try:
                    return json.loads(line)
                except json.JSONDecodeError:
                    continue
        raise ImproveError(f"no JSON summary found in {log_path}")
