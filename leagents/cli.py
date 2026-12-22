"""leagents CLI — M0 surface: `leagents run`, `leagents status`."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from leagents.agents import (
    DataAgent,
    EvalAgent,
    ImproveAgent,
    KnowledgeAgent,
    TrainAgent,
    dry_runner,
    subprocess_runner,
)
from leagents.config import LoopConfig
from leagents.events import Event, EventBus
from leagents.llm import make_llm
from leagents.orchestrator import (
    Constitution,
    CuratedProposer,
    DeterministicProposer,
    LLMProposer,
    LoopController,
)
from leagents.store import JobStore


def _print_event(event: Event) -> None:
    cycle = f"cycle {event.cycle}" if event.cycle is not None else "-"
    print(f"[{cycle}] {event.stage}/{event.kind} {json.dumps(event.payload, default=str)[:160]}")


def _dry_runner_with_synthetic_eval(cmd, log_path):
    """Dry runner that also fakes the outputs downstream agents parse, so a
    --dry-run exercises the full loop (decision logic, task-filtered selection)
    without a GPU or the real datasets."""
    result = dry_runner(cmd, log_path)
    if cmd and cmd[0] == "lerobot-train":
        out = next((a.split("=", 1)[1] for a in cmd if a.startswith("--output_dir=")), None)
        if out:
            (Path(out) / "checkpoints" / "last" / "pretrained_model").mkdir(
                parents=True, exist_ok=True
            )
    elif cmd and cmd[0] == "lerobot-eval":
        out = next((a.split("=", 1)[1] for a in cmd if a.startswith("--output_dir=")), None)
        if out:
            Path(out).mkdir(parents=True, exist_ok=True)
            (Path(out) / "eval_info.json").write_text(
                json.dumps({
                    "overall": {"pc_success": 50.0},
                    "per_task": [
                        {"task_id": i, "metrics": {"pc_success": 40.0 if i == 5 else 60.0}}
                        for i in range(10)
                    ],
                    "dry_run": True,
                })
            )
    elif any("leagents.scripts.train_residual" in a for a in cmd):
        out = next((a.split("=", 1)[1] for a in cmd if a.startswith("--out=")), None)
        task_id = next((int(a.split("=", 1)[1]) for a in cmd if a.startswith("--task-id=")), 0)
        summary = {
            "task_id": task_id, "gate_passed": False, "composed_gain": 0.0,
            "dry_run": True,
        }
        if out:
            Path(out).mkdir(parents=True, exist_ok=True)
            (Path(out) / "summary.json").write_text(json.dumps(summary))
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(json.dumps(summary) + "\n")
    elif any("leagents.scripts.collect_rollouts" in a for a in cmd):
        out = next((a.split("=", 1)[1] for a in cmd if a.startswith("--out=")), None)
        repo = next((a.split("=", 1)[1] for a in cmd if a.startswith("--repo-id=")), "local/dry")
        if out:
            Path(out).mkdir(parents=True, exist_ok=True)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(json.dumps({
            "kept": 1, "attempts": 1, "success_rate": 1.0,
            "repo_id": repo, "root": out, "dry_run": True,
        }) + "\n")
    elif cmd and cmd[0] == "lerobot-edit-dataset":
        root = next((a.split("=", 1)[1] for a in cmd if a.startswith("--new_root=")), None)
        if root:
            Path(root).mkdir(parents=True, exist_ok=True)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("DRY RUN merge\n")
    elif any("leagents.scripts.select_episodes" in a for a in cmd):
        # the Data Agent parses a JSON summary as the log's last line; without
        # one, a task-filtered dry run dies in _parse_summary (DataError)
        limit = next((int(a.split("=", 1)[1]) for a in cmd if a.startswith("--limit=")), 0)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(json.dumps({
            "episodes": list(range(limit)), "selected": limit,
            "suite_tasks": 10, "tasks_covered": 10, "shards_fetched": 0,
            "shards_needed": 0, "per_task": {str(i): max(1, limit // 10) for i in range(10)},
            "dry_run": True,
        }) + "\n")
    return result


def cmd_run(args: argparse.Namespace) -> int:
    # lerobot-train/-eval live next to this interpreter (same venv); make sure
    # subprocesses resolve them even when the venv is not activated.
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")
    cfg = LoopConfig.from_yaml(args.config)
    if getattr(args, "resume", False) and not args.run_id:
        print("resume requires --run-id")
        return 1
    run_id = args.run_id or f"{time.strftime('%Y%m%d-%H%M%S')}-{cfg.run_name}"
    workdir = cfg.workdir / run_id
    workdir.mkdir(parents=True, exist_ok=True)

    bus = EventBus(workdir / "events.jsonl")
    bus.subscribe(_print_event)
    otel_endpoint = os.environ.get("LEAGENTS_OTEL_ENDPOINT")
    if otel_endpoint:
        from leagents.events.otel import make_otel_subscriber

        bus.subscribe(make_otel_subscriber(otel_endpoint))
    store = JobStore(cfg.workdir / "leagents.db")
    constitution = Constitution.from_yaml(cfg.constitution)
    if cfg.budgets.job_timeout_s:
        os.environ["LEAGENTS_JOB_TIMEOUT_S"] = str(cfg.budgets.job_timeout_s)
    else:
        os.environ["LEAGENTS_JOB_TIMEOUT_S"] = "0"
    runner = _dry_runner_with_synthetic_eval if args.dry_run else subprocess_runner

    llm = make_llm(cfg.llm)
    fallback = DeterministicProposer(
        cfg.seed_dataset,
        initial_episodes=cfg.data.initial_episodes,
        growth=cfg.data.growth,
        max_episodes=cfg.data.max_episodes,
    )
    # never let a --dry-run write synthetic observations into the real
    # knowledge base (the eval scores are fake pc_success=50)
    knowledge_agent = (
        KnowledgeAgent(cfg.knowledge.root, bus, llm)
        if cfg.knowledge.enabled and not args.dry_run else None
    )
    if cfg.curation.enabled:
        proposer = CuratedProposer(
            llm, cfg.knowledge.root, fallback, cfg.data,
            candidates=cfg.curation.candidates, bus=bus,
            max_tokens=cfg.curation.max_tokens,
        )
    else:
        proposer = LLMProposer(llm, cfg.knowledge.root, fallback)
    controller = LoopController(
        cfg=cfg,
        store=store,
        bus=bus,
        data_agent=DataAgent(bus, runner, task_filter=cfg.data.task_filter),
        train_agent=TrainAgent(cfg.train, constitution, bus, runner),
        eval_agent=EvalAgent(cfg.eval, constitution, bus, runner),
        proposer=proposer,
        knowledge_agent=knowledge_agent,
        improve_agent=(
            ImproveAgent(cfg.improve, cfg.eval, constitution, bus, runner,
                         seed_dataset=cfg.seed_dataset)
            if cfg.improve.enabled else None
        ),
    )
    if args.dry_run:
        print(f"DRY RUN — commands are logged to {workdir}, nothing is executed.")
        print("note: eval scores are synthetic (pc_success=50) to exercise the decision logic.")
    summary = controller.run(run_id, workdir, resume=getattr(args, "resume", False))
    print(json.dumps(summary.to_dict(), indent=2))
    store.close()
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    db = Path(args.workdir) / "leagents.db"
    if not db.exists():
        print(f"no runs found (missing {db})")
        return 1
    store = JobStore(db)
    for run in store.list_runs():
        blessed = store.blessed_checkpoint(run["id"])
        print(f"run {run['id']}  status={run['status']}  stop={run['stop_reason'] or '-'}")
        for cycle in store.cycles_for(run["id"]):
            print(f"  cycle {cycle['idx']}: stage={cycle['stage']} decision={cycle['decision']}")
        if blessed:
            print(f"  blessed: {blessed['policy_type']} @ {blessed['path']}")
        pending = run.get("pending_checkpoint_id")
        if pending:
            print(f"  pending approval: checkpoint {pending}")
    store.close()
    return 0


def cmd_dash(args: argparse.Namespace) -> int:
    try:
        import uvicorn

        from leagents.dashboard.server import create_app
    except ImportError:
        print("the dashboard needs extra dependencies: pip install 'leagents[dash]'")
        return 1
    token = args.token or os.environ.get("LEAGENTS_DASH_TOKEN")
    app = create_app(Path(args.workdir), Path(args.knowledge), token=token)
    print(f"LeAgents dashboard → http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    from leagents.demo import install_demo

    run_id, installed = install_demo(Path(args.workdir), Path(args.knowledge))
    verb = "installed" if installed else "already present"
    print(f"demo run {run_id} {verb} in {args.workdir}/")
    print("this is the 2026-07-04 0% failure run; the 63% → 72% success is in the README")
    print("view it:  leagents status   |   leagents dash  →  http://127.0.0.1:8321")
    return 0


def cmd_approve(args: argparse.Namespace) -> int:
    store = JobStore(Path(args.workdir) / "leagents.db")
    run = store.get_run(args.run_id)
    if run is None:
        print(f"unknown run {args.run_id}")
        store.close()
        return 1
    pending = run.get("pending_checkpoint_id")
    if not pending:
        print(f"run {args.run_id} has no pending promotion")
        store.close()
        return 1
    store.bless(args.run_id, int(pending))
    store.set_pending_checkpoint(args.run_id, None)
    store.finish_run(args.run_id, "approved", "human approved promotion")
    print(f"blessed checkpoint {pending} for {args.run_id}; resume with:")
    print(f"  leagents resume -c <config> --run-id {args.run_id}")
    store.close()
    return 0


def cmd_reject(args: argparse.Namespace) -> int:
    store = JobStore(Path(args.workdir) / "leagents.db")
    run = store.get_run(args.run_id)
    if run is None:
        print(f"unknown run {args.run_id}")
        store.close()
        return 1
    store.set_pending_checkpoint(args.run_id, None)
    store.finish_run(args.run_id, "rejected", "human rejected promotion")
    print(f"rejected pending promotion for {args.run_id}; blessed checkpoint stands")
    store.close()
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    from leagents.doctor import run_doctor

    return run_doctor()


def cmd_setup(args: argparse.Namespace) -> int:
    from leagents.doctor import run_setup

    return run_setup(install_lerobot=args.install_lerobot)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="leagents")
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="run the collect→train→eval→decide loop")
    run_p.add_argument("-c", "--config", required=True, help="path to a LoopConfig YAML")
    run_p.add_argument("--run-id", default=None)
    run_p.add_argument("--dry-run", action="store_true", help="log commands without executing")
    run_p.add_argument("--resume", action="store_true", help="continue an existing --run-id")
    run_p.set_defaults(fn=cmd_run, resume=False)

    resume_p = sub.add_parser("resume", help="continue a stopped or crashed run")
    resume_p.add_argument("-c", "--config", required=True, help="path to a LoopConfig YAML")
    resume_p.add_argument("--run-id", required=True)
    resume_p.add_argument("--dry-run", action="store_true")
    resume_p.set_defaults(fn=cmd_run, resume=True)

    approve_p = sub.add_parser("approve", help="bless a checkpoint waiting on human approval")
    approve_p.add_argument("--run-id", required=True)
    approve_p.add_argument("-w", "--workdir", default="runs")
    approve_p.set_defaults(fn=cmd_approve)

    reject_p = sub.add_parser("reject", help="reject a pending promotion; blessed checkpoint stands")
    reject_p.add_argument("--run-id", required=True)
    reject_p.add_argument("-w", "--workdir", default="runs")
    reject_p.set_defaults(fn=cmd_reject)

    status_p = sub.add_parser("status", help="show runs, cycles, and blessed checkpoints")
    status_p.add_argument("-w", "--workdir", default="runs")
    status_p.set_defaults(fn=cmd_status)

    doctor_p = sub.add_parser("doctor", help="diagnose the environment; print exact fixes")
    doctor_p.set_defaults(fn=cmd_doctor)

    setup_p = sub.add_parser("setup", help="apply safe environment fixes (libero init, .env)")
    setup_p.add_argument("--install-lerobot", action="store_true",
                         help="also install leagents[lerobot] with the CMake compat env")
    setup_p.set_defaults(fn=cmd_setup)

    demo_p = sub.add_parser("demo", help="install the bundled 2026-07-04 0% failure run")
    demo_p.add_argument("-w", "--workdir", default="runs")
    demo_p.add_argument("-k", "--knowledge", default="knowledge")
    demo_p.set_defaults(fn=cmd_demo)

    dash_p = sub.add_parser("dash", help="serve the flow dashboard (needs 'leagents[dash]')")
    dash_p.add_argument("-w", "--workdir", default="runs")
    dash_p.add_argument("-k", "--knowledge", default="knowledge")
    dash_p.add_argument("--host", default="127.0.0.1")
    dash_p.add_argument("--port", type=int, default=8321)
    dash_p.add_argument("--token", default=None, help="optional bearer token (or LEAGENTS_DASH_TOKEN)")
    dash_p.set_defaults(fn=cmd_dash)

    args = parser.parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
