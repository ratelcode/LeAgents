"""Deterministic cycle controller: COLLECT → TRAIN → EVAL → DECIDE.

Control flow is plain Python state persisted to SQLite — never an LLM
and never framework-checkpoint magic (DESIGN.md §4). Agents are injected
so the full loop runs under tests and --dry-run with fake runners.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from leagents.config import LoopConfig
from leagents.contracts import CheckpointRecord, DatasetRef, EvalReport
from leagents.events import Event, EventBus
from leagents.orchestrator.decision import Decision, decide
from leagents.orchestrator.proposer import Proposer
from leagents.store import JobStore

if TYPE_CHECKING:  # runtime import would be circular: agents depend on orchestrator
    from leagents.agents.data_agent import DataAgent
    from leagents.agents.eval_agent import EvalAgent
    from leagents.agents.improve_agent import ImproveAgent
    from leagents.agents.knowledge_agent import KnowledgeAgent
    from leagents.agents.train_agent import TrainAgent


@dataclass
class RunSummary:
    run_id: str
    cycles_run: int = 0
    decisions: list[str] = field(default_factory=list)
    final_policy: str | None = None
    baseline_success_rate: float | None = None
    stop_reason: str = "budget: max_cycles"

    def to_dict(self) -> dict:
        return asdict(self)


class LoopController:
    def __init__(
        self,
        cfg: LoopConfig,
        store: JobStore,
        bus: EventBus,
        data_agent: DataAgent,
        train_agent: TrainAgent,
        eval_agent: EvalAgent,
        proposer: Proposer,
        knowledge_agent: KnowledgeAgent | None = None,
        improve_agent: ImproveAgent | None = None,
    ):
        self.cfg = cfg
        self.store = store
        self.bus = bus
        self.data_agent = data_agent
        self.train_agent = train_agent
        self.eval_agent = eval_agent
        self.proposer = proposer
        self.knowledge_agent = knowledge_agent
        self.improve_agent = improve_agent
        self._job_seconds = 0.0
        bus.subscribe(self._track_budget)

    def _track_budget(self, event: Event) -> None:
        if event.kind == "job_finished":
            self._job_seconds += float(event.payload.get("duration_s", 0.0))

    def _state_path(self, workdir: Path) -> Path:
        return workdir / "loop_state.json"

    def _save_state(self, workdir: Path, state: dict) -> None:
        self._state_path(workdir).write_text(json.dumps(state, indent=2))

    def _load_state(self, workdir: Path) -> dict:
        path = self._state_path(workdir)
        if not path.exists():
            return {}
        return json.loads(path.read_text())

    def run(self, run_id: str, workdir: Path, *, resume: bool = False) -> RunSummary:
        resume_status = None
        if resume:
            existing = self.store.get_run(run_id)
            if existing is None:
                raise ValueError(f"cannot resume unknown run {run_id!r}")
            if existing.get("pending_checkpoint_id"):
                summary = RunSummary(run_id=run_id, stop_reason="awaiting_approval")
                saved = self._load_state(workdir)
                summary.baseline_success_rate = saved.get("baseline")
                summary.cycles_run = int(saved.get("next_cycle", 0))
                return summary
            resume_status = existing.get("status")
            self.store.finish_run(run_id, "running", None)
        else:
            self.store.create_run(run_id, self.cfg.model_dump_json())

        summary = RunSummary(run_id=run_id)
        ladder = self.cfg.policy_ladder
        saved = self._load_state(workdir) if resume else {}
        rung_idx = int(saved.get("rung_idx", 0))
        baseline: float | None = saved.get("baseline")
        history: list[float] = list(saved.get("history") or [])
        last_report = (
            EvalReport.model_validate(saved["last_report"]) if saved.get("last_report") else None
        )
        last_coverage: dict[str, int] = dict(saved.get("last_coverage") or {})
        mix_raw = saved.get("rollout_mix")
        rollout_mix = DatasetRef.model_validate(mix_raw) if mix_raw else None
        start_cycle = int(saved.get("next_cycle", 0))
        if resume:
            finished = [c for c in self.store.cycles_for(run_id) if c.get("decision")]
            summary.decisions = [c["decision"] for c in finished]
            summary.cycles_run = len(finished)
            if start_cycle == 0 and finished:
                start_cycle = finished[-1]["idx"] + 1
            if saved.get("pending_promote") and last_report is not None:
                rejected = resume_status == "rejected"
                if not rejected and self.store.blessed_checkpoint(run_id):
                    baseline = last_report.success_rate
                    history = []
                    if self.improve_agent and last_report.success_rate > 0:
                        from leagents.agents.improve_agent import ImproveError

                        checkpoint = CheckpointRecord(
                            policy_type=ladder[rung_idx].name,
                            path=last_report.checkpoint,
                            cycle=max(start_cycle - 1, 0),
                        )
                        try:
                            rollout_mix, _ = self.improve_agent.run(
                                run_id=run_id, cycle=checkpoint.cycle,
                                checkpoint=checkpoint, workdir=workdir,
                                prev_mix=rollout_mix, report=last_report,
                            )
                        except ImproveError as exc:
                            self.bus.emit(Event(run_id, "improve", "improve_failed",
                                                checkpoint.cycle, {"error": str(exc)}))
                self._save_state(workdir, {
                    "rung_idx": rung_idx, "baseline": baseline, "history": history,
                    "next_cycle": start_cycle,
                    "last_report": last_report.model_dump(),
                    "last_coverage": last_coverage,
                    "rollout_mix": rollout_mix.model_dump() if rollout_mix else None,
                })

        try:
            for cycle in range(start_cycle, self.cfg.budgets.max_cycles):
                if self._job_seconds / 3600.0 >= self.cfg.budgets.max_gpu_hours:
                    summary.stop_reason = "budget: max_gpu_hours"
                    break

                rung = ladder[rung_idx]
                self.store.start_cycle(run_id, cycle)
                self.bus.emit(Event(run_id, "orchestrator", "cycle_started", cycle,
                                    {"policy": rung.name}))

                proposal = self.proposer.propose(cycle, last_report, last_coverage)
                dataset = self.data_agent.run(
                    run_id=run_id, cycle=cycle, proposal=proposal, workdir=workdir
                )
                if dataset.per_task_counts:
                    last_coverage = dict(dataset.per_task_counts)
                if (
                    rollout_mix is not None
                    and self.improve_agent is not None
                    and self.cfg.improve.cotrain
                ):
                    try:
                        dataset = self.improve_agent.blend(
                            run_id, cycle, workdir, dataset, rollout_mix
                        )
                    except Exception as exc:  # co-training augments; seed train still runs
                        from leagents.agents.improve_agent import ImproveError

                        if not isinstance(exc, ImproveError):
                            raise
                        self.bus.emit(Event(run_id, "improve", "cotrain_failed",
                                            cycle, {"error": str(exc)}))

                init_override = None
                blessed = self.store.blessed_checkpoint(run_id)
                if (
                    self.cfg.train.continue_from_blessed
                    and blessed
                    and blessed["policy_type"] == rung.name
                ):
                    init_override = blessed["path"]
                self.store.set_stage(run_id, cycle, "train")
                checkpoint = self.train_agent.run(
                    run_id=run_id, cycle=cycle, rung=rung, dataset=dataset, workdir=workdir,
                    init_override=init_override,
                )
                checkpoint_id = self.store.add_checkpoint(
                    run_id, cycle, checkpoint.policy_type, checkpoint.path
                )

                self.store.set_stage(run_id, cycle, "eval")
                report = self.eval_agent.run(
                    run_id=run_id, cycle=cycle, checkpoint=checkpoint, workdir=workdir
                )
                held_out = self.cfg.eval.held_out_suite
                if held_out and held_out != self.cfg.eval.task_suite:
                    held_report = self.eval_agent.run(
                        run_id=run_id, cycle=cycle, checkpoint=checkpoint, workdir=workdir,
                        task_suite=held_out,
                        n_episodes=self.cfg.eval.held_out_n_episodes or self.cfg.eval.n_episodes,
                        stage="eval_held_out",
                    )
                    report.held_out_suite = held_out
                    report.held_out_success_rate = held_report.success_rate
                    report.held_out_per_task = held_report.per_task
                    self.bus.emit(Event(run_id, "eval", "held_out_report", cycle, {
                        "task_suite": held_out,
                        "success_rate": held_report.success_rate,
                    }))
                self.store.attach_eval(checkpoint_id, report.model_dump())

                decision = decide(
                    report.success_rate, baseline, history, self.cfg.thresholds,
                    n_episodes=report.n_episodes,
                )
                self.bus.emit(Event(run_id, "decide", "decision", cycle,
                                    {"decision": decision.value,
                                     "success_rate": report.success_rate,
                                     "baseline": baseline}))
                self.store.finish_cycle(run_id, cycle, decision.value)
                summary.decisions.append(decision.value)
                summary.cycles_run = cycle + 1

                if self.knowledge_agent:
                    self.knowledge_agent.ingest(
                        run_id=run_id, cycle=cycle, policy=rung.name,
                        report=report, decision=decision.value,
                    )

                if decision is Decision.PROMOTE:
                    if self.cfg.approval.promote and baseline is not None:
                        self.store.set_pending_checkpoint(run_id, checkpoint_id)
                        self.store.finish_run(run_id, "awaiting_approval", "human approval")
                        self.bus.emit(Event(run_id, "orchestrator", "approval_required", cycle,
                                            {"checkpoint_id": checkpoint_id,
                                             "success_rate": report.success_rate}))
                        summary.stop_reason = "awaiting_approval"
                        summary.final_policy = ladder[rung_idx].name
                        summary.baseline_success_rate = baseline
                        self._save_state(workdir, {
                            "rung_idx": rung_idx, "baseline": baseline, "history": history,
                            "next_cycle": cycle + 1, "last_report": report.model_dump(),
                            "last_coverage": last_coverage,
                            "rollout_mix": rollout_mix.model_dump() if rollout_mix else None,
                            "pending_promote": True,
                        })
                        return summary
                    baseline = report.success_rate
                    history = []
                    self.store.bless(run_id, checkpoint_id)
                    if self.improve_agent and report.success_rate > 0:
                        from leagents.agents.improve_agent import ImproveError

                        try:
                            rollout_mix, _ = self.improve_agent.run(
                                run_id=run_id, cycle=cycle,
                                checkpoint=checkpoint, workdir=workdir,
                                prev_mix=rollout_mix,
                                report=report,
                            )
                        except ImproveError as exc:
                            self.bus.emit(Event(run_id, "improve", "improve_failed",
                                                cycle, {"error": str(exc)}))
                elif decision is Decision.ESCALATE:
                    history = []
                    if rung_idx + 1 < len(ladder):
                        rung_idx += 1
                        self.bus.emit(Event(run_id, "orchestrator", "policy_escalated", cycle,
                                            {"to": ladder[rung_idx].name}))
                    else:
                        summary.stop_reason = "policy ladder exhausted"
                        last_report = report
                        break
                else:
                    history.append(report.success_rate)

                last_report = report
                self._save_state(workdir, {
                    "rung_idx": rung_idx, "baseline": baseline, "history": history,
                    "next_cycle": cycle + 1,
                    "last_report": last_report.model_dump() if last_report else None,
                    "last_coverage": last_coverage,
                    "rollout_mix": rollout_mix.model_dump() if rollout_mix else None,
                })

            summary.final_policy = ladder[rung_idx].name
            summary.baseline_success_rate = baseline
            if self.knowledge_agent:
                findings = self.knowledge_agent.lint(run_id=run_id)
                if findings:
                    self.bus.emit(Event(run_id, "knowledge", "lint_findings",
                                        payload={"count": len(findings)}))
            self.store.finish_run(run_id, "finished", summary.stop_reason)
            self.bus.emit(Event(run_id, "orchestrator", "run_finished",
                                payload=summary.to_dict()))
            return summary
        except Exception as exc:
            self.store.finish_run(run_id, "failed", repr(exc))
            self.bus.emit(Event(run_id, "orchestrator", "run_failed", payload={"error": repr(exc)}))
            raise
