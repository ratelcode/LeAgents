import json

import pytest

fastapi = pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from leagents.dashboard.server import create_app  # noqa: E402
from leagents.store import JobStore  # noqa: E402


@pytest.fixture
def client(tmp_path):
    workdir = tmp_path / "runs"
    store = JobStore(workdir / "leagents.db")
    video_rel = "runs/run1/cycle_0/eval/videos/ep0.mp4"
    video_file = tmp_path / video_rel
    video_file.parent.mkdir(parents=True)
    video_file.write_bytes(b"\x00fake-mp4")

    store.create_run("run1", json.dumps({"budgets": {"max_cycles": 3}}))
    store.start_cycle("run1", 0)
    ckpt = store.add_checkpoint("run1", 0, "smolvla", "/ckpt/a")
    store.attach_eval(
        ckpt,
        {"success_rate": 0.42, "per_task": {"0": 0.4, "5": 0.2},
         "raw": {"overall": {"video_paths": [video_rel]}}},
    )
    store.bless("run1", ckpt)
    store.finish_cycle("run1", 0, "promote")
    store.finish_run("run1", "finished", "budget: max_cycles")

    events_dir = workdir / "run1"
    events_dir.mkdir(parents=True, exist_ok=True)
    (events_dir / "cycle_0").mkdir(parents=True, exist_ok=True)
    (events_dir / "cycle_0" / "train.log").write_text(
        "step:100 loss:0.42\nstep:200 loss:0.21\n"
    )
    (events_dir / "events.jsonl").write_text(
        json.dumps({"run_id": "run1", "stage": "train", "kind": "job_finished",
                    "cycle": 0, "payload": {"duration_s": 3600.0}, "ts": 1.0}) + "\n"
        + json.dumps({"run_id": "run1", "stage": "decide", "kind": "decision",
                      "cycle": 0, "payload": {"decision": "promote"}, "ts": 2.0}) + "\n"
    )

    knowledge = tmp_path / "knowledge"
    (knowledge / "policies").mkdir(parents=True)
    (knowledge / "policies" / "smolvla.md").write_text("---\nname: smolvla\n---\n\n# Policy\n")

    return TestClient(create_app(workdir, knowledge))


def test_index_serves_page(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "LeAgents" in response.text


def test_runs_endpoint(client):
    runs = client.get("/api/runs").json()
    assert len(runs) == 1
    assert runs[0]["id"] == "run1"
    assert runs[0]["blessed"]["path"] == "/ckpt/a"
    assert runs[0]["cycles"][0]["decision"] == "promote"


def test_run_detail_parses_eval_and_gpu_seconds(client):
    detail = client.get("/api/runs/run1").json()
    assert detail["checkpoints"][0]["success_rate"] == 0.42
    assert detail["checkpoints"][0]["per_task"] == [
        {"task": "0", "success_rate": 0.4}, {"task": "5", "success_rate": 0.2}
    ]
    assert detail["gpu_seconds"] == 3600.0
    assert detail["config"]["budgets"]["max_cycles"] == 3
    assert detail["demo_note"] is None
    assert client.get("/api/runs/nope").status_code == 404


def test_run_detail_includes_demo_note(client, tmp_path):
    (tmp_path / "runs" / "run1" / "demo_note.txt").write_text(
        "Bundled 2026-07-04 failure run: flat 0%.\n"
    )
    detail = client.get("/api/runs/run1").json()
    assert "0%" in detail["demo_note"]


def test_events_cursor_pagination(client):
    first = client.get("/api/runs/run1/events?after=0").json()
    assert len(first["events"]) == 2 and first["next"] == 2
    second = client.get(f"/api/runs/run1/events?after={first['next']}").json()
    assert second["events"] == [] and second["next"] == 2


def test_observe_lists_wandb_and_rrd(client, tmp_path):
    run_dir = tmp_path / "runs" / "run1"
    (run_dir / "cycle_0" / "train.log").write_text(
        "logged https://wandb.ai/org/proj/runs/abc\n"
    )
    (run_dir / "cycle_0" / "view.rrd").write_bytes(b"rrd")
    body = client.get("/api/runs/run1/observe").json()
    assert body["remote_runs"] == ["https://wandb.ai/org/proj/runs/abc"]
    assert body["recordings"] == ["cycle_0/view.rrd"]
    served = client.get("/api/recording", params={"run_id": "run1", "path": "cycle_0/view.rrd"})
    assert served.status_code == 200
    assert client.get("/api/recording", params={"run_id": "run1", "path": "../leagents.db"}).status_code == 404


def test_train_curves_parsed_from_log(client):
    series = client.get("/api/runs/run1/curves").json()
    assert series == [{"cycle": 0, "points": [
        {"step": 100.0, "loss": 0.42}, {"step": 200.0, "loss": 0.21}
    ]}]
    assert "Train loss" in client.get("/").text
    assert "Per-task success" in client.get("/").text


def test_videos_listed_and_served(client):
    groups = client.get("/api/runs/run1/videos").json()
    assert groups == [{"cycle": 0, "videos": ["runs/run1/cycle_0/eval/videos/ep0.mp4"]}]
    served = client.get("/api/video", params={"path": groups[0]["videos"][0]})
    assert served.status_code == 200
    assert served.headers["content-type"] == "video/mp4"
    # workdir-relative paths also resolve when the workdir is not named "runs"
    nested = client.get("/api/video", params={"path": "run1/cycle_0/eval/videos/ep0.mp4"})
    assert nested.status_code == 200


def test_video_path_traversal_refused(client):
    assert client.get("/api/video", params={"path": "runs/../../../etc/passwd"}).status_code == 404
    assert client.get("/api/video", params={"path": "/etc/passwd"}).status_code == 404
    assert client.get("/api/video", params={"path": "runs/run1/nope.mp4"}).status_code == 404


def test_knowledge_pages_listed(client):
    pages = client.get("/api/knowledge").json()
    assert [p["path"] for p in pages] == ["policies/smolvla.md"]
    assert "smolvla" in pages[0]["content"]


def test_token_protects_api(tmp_path):
    workdir = tmp_path / "runs"
    store = JobStore(workdir / "leagents.db")
    store.create_run("run1", "{}")
    store.close()
    client = TestClient(create_app(workdir, tmp_path / "knowledge", token="secret"))
    assert client.get("/").status_code == 200
    assert client.get("/api/runs").status_code == 401
    assert client.get("/api/runs", params={"token": "secret"}).status_code == 200
    assert client.get("/api/runs", headers={"Authorization": "Bearer secret"}).status_code == 200


def test_approve_blesses_pending_checkpoint(tmp_path):
    workdir = tmp_path / "runs"
    store = JobStore(workdir / "leagents.db")
    store.create_run("run1", "{}")
    ckpt = store.add_checkpoint("run1", 1, "smolvla", "/ckpt/b")
    store.set_pending_checkpoint("run1", ckpt)
    store.finish_run("run1", "awaiting_approval", "human approval")
    store.close()

    client = TestClient(create_app(workdir, tmp_path / "knowledge"))
    detail = client.get("/api/runs/run1").json()
    assert detail["pending_checkpoint_id"] == ckpt
    approved = client.post("/api/runs/run1/approve")
    assert approved.status_code == 200
    detail = client.get("/api/runs/run1").json()
    assert detail["pending_checkpoint_id"] is None
    assert detail["blessed"]["path"] == "/ckpt/b"
    assert "Approve promotion" in client.get("/").text
