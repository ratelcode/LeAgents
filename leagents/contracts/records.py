"""Typed records exchanged between agents.

Datasets themselves live on the HF Hub in LeRobotDataset v3.0 format —
these records only carry references and results across stage boundaries.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class Proposal(BaseModel):
    """A task/data proposal from the proposer — advisory input to the Data
    Agent, never a control-flow decision (DESIGN.md §4)."""

    action: str  # "reuse_seed" | "recollect_failing"
    dataset: str
    num_episodes: int | None = None  # None -> full dataset
    notes: str = ""
    # Eval task ids or language strings that should receive extra seed episodes.
    focus_tasks: list[str] = Field(default_factory=list)


class DatasetRef(BaseModel):
    repo_id: str
    revision: str | None = None
    root: str | None = None  # local dataset directory (e.g. harvested rollouts)
    # Explicit episode indices (task-filtered selection). Takes precedence
    # over num_episodes — a bare count means a [0..n) prefix, which silently
    # picks the wrong tasks on suite-ordered datasets.
    episodes: list[int] | None = None
    num_episodes: int | None = None
    notes: str = ""
    per_task_counts: dict[str, int] = Field(default_factory=dict)


class CheckpointRecord(BaseModel):
    policy_type: str
    path: str
    cycle: int
    blessed: bool = False


class EvalReport(BaseModel):
    checkpoint: str
    env_type: str
    task_suite: str
    n_episodes: int
    success_rate: float  # fraction in [0, 1]
    per_task: dict[str, float] = Field(default_factory=dict)
    raw: dict[str, Any] = Field(default_factory=dict)
    held_out_suite: str | None = None
    held_out_success_rate: float | None = None
    held_out_per_task: dict[str, float] = Field(default_factory=dict)
