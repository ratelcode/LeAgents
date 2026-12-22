"""Flow dashboard v1 (M2, DESIGN.md §5).

FastAPI + one static page, no build step. Reads exactly the artifacts the
loop already writes — the SQLite job store, per-run events.jsonl, and the
knowledge pages — and renders runs → cycles → decisions live via polling.
A React shell can replace the page if it outgrows this; the API stays.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from leagents.dashboard.curves import (
    collect_recordings,
    collect_remote_runs,
    collect_run_curves,
    per_task_rows,
)
from leagents.store import JobStore

_STATIC = Path(__file__).parent / "static" / "index.html"


def _demo_note(run_dir: Path) -> str | None:
    path = run_dir / "demo_note.txt"
    if not path.exists():
        return None
    note = path.read_text().strip()
    return note or None


def _gpu_seconds(events_path: Path) -> float:
    total = 0.0
    if events_path.exists():
        for line in events_path.read_text().splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("kind") == "job_finished":
                total += float(event.get("payload", {}).get("duration_s", 0.0))
    return total


def create_app(workdir: Path, knowledge_root: Path, token: str | None = None):
    from contextlib import contextmanager

    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import HTMLResponse, JSONResponse

    workdir = Path(workdir)
    knowledge_root = Path(knowledge_root)
    db_path = workdir / "leagents.db"
    app = FastAPI(title="LeAgents dashboard")

    @app.middleware("http")
    async def _auth(request: Request, call_next):
        if token and request.url.path != "/":
            header = request.headers.get("authorization", "")
            query = request.query_params.get("token")
            bearer = header[7:] if header.lower().startswith("bearer ") else ""
            if token not in {bearer, query}:
                return JSONResponse({"detail": "unauthorized"}, status_code=401)
        return await call_next(request)

    @contextmanager
    def store():
        # one short-lived connection per request: sqlite connections are not
        # shareable across FastAPI's worker threads
        s = JobStore(db_path)
        try:
            yield s
        finally:
            s.close()

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return _STATIC.read_text()

    @app.get("/api/runs")
    def runs() -> list[dict[str, Any]]:
        if not db_path.exists():
            return []
        with store() as s:
            return [
                {
                    **run,
                    "cycles": s.cycles_for(run["id"]),
                    "blessed": s.blessed_checkpoint(run["id"]),
                }
                for run in s.list_runs()
            ]

    @app.get("/api/runs/{run_id}")
    def run_detail(run_id: str) -> dict[str, Any]:
        with store() as s:
            run = next((r for r in s.list_runs() if r["id"] == run_id), None)
            if run is None:
                raise HTTPException(404, f"unknown run {run_id!r}")
            checkpoints = []
            for ckpt in s.checkpoints_for(run_id):
                eval_data = json.loads(ckpt["eval_json"]) if ckpt.get("eval_json") else None
                checkpoints.append(
                    {
                        **{k: v for k, v in ckpt.items() if k != "eval_json"},
                        "success_rate": eval_data.get("success_rate") if eval_data else None,
                        "per_task": per_task_rows(eval_data),
                        "held_out_suite": eval_data.get("held_out_suite") if eval_data else None,
                        "held_out_success_rate": (
                            eval_data.get("held_out_success_rate") if eval_data else None
                        ),
                    }
                )
            return {
                **run,
                "config": json.loads(run["config_json"]),
                "cycles": s.cycles_for(run_id),
                "checkpoints": checkpoints,
                "blessed": s.blessed_checkpoint(run_id),
                "gpu_seconds": _gpu_seconds(workdir / run_id / "events.jsonl"),
                "demo_note": _demo_note(workdir / run_id),
            }

    @app.get("/api/runs/{run_id}/curves")
    def run_curves(run_id: str) -> list[dict[str, Any]]:
        return collect_run_curves(workdir / run_id)

    @app.get("/api/runs/{run_id}/observe")
    def run_observe(run_id: str) -> dict[str, Any]:
        run_dir = workdir / run_id
        return {
            "remote_runs": collect_remote_runs(run_dir),
            "recordings": collect_recordings(run_dir),
        }

    @app.get("/api/recording")
    def recording(run_id: str, path: str):
        from fastapi.responses import FileResponse

        base = (workdir / run_id).resolve()
        candidate = (base / path).resolve()
        if base not in candidate.parents or candidate.suffix != ".rrd" or not candidate.exists():
            raise HTTPException(404, "recording not found")
        return FileResponse(candidate, media_type="application/octet-stream")

    @app.get("/api/runs/{run_id}/videos")
    def run_videos(run_id: str) -> list[dict[str, Any]]:
        """Eval rollout videos per cycle, from eval_info.json's video_paths."""
        with store() as s:
            groups = []
            for ckpt in s.checkpoints_for(run_id):
                if not ckpt.get("eval_json"):
                    continue
                raw = json.loads(ckpt["eval_json"]).get("raw") or {}
                paths = list((raw.get("overall") or {}).get("video_paths") or [])
                for task in raw.get("per_task") or []:
                    paths.extend((task.get("metrics") or {}).get("video_paths") or [])
                unique = list(dict.fromkeys(paths))
                groups.append({"cycle": ckpt["cycle_idx"], "videos": unique})
            return groups

    @app.get("/api/video")
    def video(path: str):
        """Serve one rollout mp4. Paths in eval_info.json are relative to the
        loop's cwd (the workdir's parent); anything outside workdir is refused."""
        from fastapi.responses import FileResponse

        base = workdir.resolve()
        raw = Path(path)
        guesses = [raw] if raw.is_absolute() else [
            base.parent / raw,
            base / raw,
            base / Path(*raw.parts[1:]) if raw.parts[:1] == ("runs",) else base / raw,
        ]
        candidate = None
        for guess in guesses:
            resolved = guess.resolve()
            if base in resolved.parents and resolved.suffix == ".mp4" and resolved.exists():
                candidate = resolved
                break
        if candidate is None:
            raise HTTPException(404, "video not found")
        return FileResponse(candidate, media_type="video/mp4")

    @app.get("/api/runs/{run_id}/events")
    def run_events(run_id: str, after: int = 0, limit: int = 200) -> dict[str, Any]:
        path = workdir / run_id / "events.jsonl"
        if not path.exists():
            return {"events": [], "next": after}
        lines = path.read_text().splitlines()
        window = lines[after : after + limit]
        events = []
        for line in window:
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return {"events": events, "next": after + len(window)}

    @app.get("/api/knowledge")
    def knowledge() -> list[dict[str, str]]:
        if not knowledge_root.exists():
            return []
        return [
            {"path": str(page.relative_to(knowledge_root)), "content": page.read_text()}
            for page in sorted(knowledge_root.rglob("*.md"))
        ]

    @app.post("/api/runs/{run_id}/approve")
    def approve(run_id: str) -> dict[str, Any]:
        with store() as s:
            run = s.get_run(run_id)
            if run is None:
                raise HTTPException(404, f"unknown run {run_id!r}")
            pending = run.get("pending_checkpoint_id")
            if not pending:
                raise HTTPException(409, "no pending promotion")
            s.bless(run_id, int(pending))
            s.set_pending_checkpoint(run_id, None)
            s.finish_run(run_id, "approved", "human approved promotion")
            return {"run_id": run_id, "blessed": int(pending)}

    @app.post("/api/runs/{run_id}/reject")
    def reject(run_id: str) -> dict[str, Any]:
        with store() as s:
            run = s.get_run(run_id)
            if run is None:
                raise HTTPException(404, f"unknown run {run_id!r}")
            s.set_pending_checkpoint(run_id, None)
            s.finish_run(run_id, "rejected", "human rejected promotion")
            return {"run_id": run_id, "rejected": True}

    return app
