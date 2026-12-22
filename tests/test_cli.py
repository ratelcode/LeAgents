import json
import sys

from leagents.cli import _dry_runner_with_synthetic_eval


def test_dry_runner_fakes_eval_info(tmp_path):
    out = tmp_path / "eval"
    cmd = ["lerobot-eval", f"--output_dir={out}"]
    _dry_runner_with_synthetic_eval(cmd, tmp_path / "eval.log")
    info = json.loads((out / "eval_info.json").read_text())
    assert info["overall"]["pc_success"] == 50.0 and info["dry_run"]


def test_dry_runner_creates_train_checkpoint(tmp_path):
    out = tmp_path / "train"
    cmd = ["lerobot-train", f"--output_dir={out}"]
    _dry_runner_with_synthetic_eval(cmd, tmp_path / "train.log")
    assert (out / "checkpoints" / "last" / "pretrained_model").is_dir()


def test_m0_libero_dry_run(tmp_path, monkeypatch):
    from pathlib import Path

    from leagents.cli import main

    repo = Path(__file__).resolve().parents[1]
    cfg = (repo / "configs" / "m0_libero.yaml").read_text()
    cfg = cfg.replace("workdir: runs", f"workdir: {tmp_path / 'runs'}")
    cfg = cfg.replace(
        "constitution: configs/constitution.yaml",
        f"constitution: {repo / 'configs' / 'constitution.yaml'}",
    )
    cfg_path = tmp_path / "m0.yaml"
    cfg_path.write_text(cfg)
    monkeypatch.chdir(tmp_path)
    assert main(["run", "-c", str(cfg_path), "--dry-run", "--run-id", "dry-m0"]) == 0
    events = (tmp_path / "runs" / "dry-m0" / "events.jsonl").read_text()
    assert "select_episodes" in events
    assert "cycle_started" in events
    cycle1 = (tmp_path / "runs" / "dry-m0" / "cycle_1" / "select_episodes.log")
    # the dry runner records the command it was given via the data agent log
    events_text = events
    assert "--focus-tasks=5" in events_text
    assert cycle1.exists()


def test_dry_runner_fakes_select_summary(tmp_path):
    # a task-filtered --dry-run needs a JSON selection summary or the Data
    # Agent's _parse_summary raises DataError
    log = tmp_path / "cycle_0" / "select_episodes.log"
    cmd = [sys.executable, "-m", "leagents.scripts.select_episodes",
           "--repo-id=org/data", "--suite=libero_spatial", "--limit=4"]
    _dry_runner_with_synthetic_eval(cmd, log)
    summary = json.loads(log.read_text().splitlines()[-1])
    assert summary["episodes"] == [0, 1, 2, 3]
    assert summary["selected"] == 4 and summary["dry_run"]
