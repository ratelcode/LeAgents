from leagents.dashboard.curves import collect_run_curves, parse_train_log, per_task_rows


def test_parse_train_log_reads_metrics_tracker_lines():
    text = """
INFO step:100 smpl:800 ep:12 epch:0.50 loss:0.420 grdn:1.2 lr:1.0e-04
INFO step:2K smpl:16K loss:0.083 grdn:1.204
DRY RUN: lerobot-train --steps=20000
"""
    points = parse_train_log(text)
    assert points == [{"step": 100.0, "loss": 0.420}, {"step": 2000.0, "loss": 0.083}]


def test_collect_run_curves_reads_cycle_logs(tmp_path):
    log = tmp_path / "cycle_1" / "train.log"
    log.parent.mkdir()
    log.write_text("step:200 loss:0.15\n")
    series = collect_run_curves(tmp_path)
    assert series == [{"cycle": 1, "points": [{"step": 200.0, "loss": 0.15}]}]


def test_collect_remote_runs_and_recordings(tmp_path):
    from leagents.dashboard.curves import collect_recordings, collect_remote_runs

    log = tmp_path / "cycle_0" / "train.log"
    log.parent.mkdir()
    log.write_text("view at https://wandb.ai/org/proj/runs/abc123).\n")
    (tmp_path / "cycle_0" / "rollout.rrd").write_bytes(b"rrd")
    assert collect_remote_runs(tmp_path) == ["https://wandb.ai/org/proj/runs/abc123"]
    assert collect_recordings(tmp_path) == ["cycle_0/rollout.rrd"]


def test_per_task_rows_prefers_parsed_dict():
    rows = per_task_rows({"per_task": {"5": 0.2, "0": 0.9}})
    assert {r["task"]: r["success_rate"] for r in rows} == {"5": 0.2, "0": 0.9}


def test_per_task_rows_falls_back_to_raw_successes():
    rows = per_task_rows({
        "raw": {"per_task": [{"task_id": 4, "metrics": {"successes": [True, False, True]}}]}
    })
    assert rows == [{"task": "4", "success_rate": 2 / 3}]
