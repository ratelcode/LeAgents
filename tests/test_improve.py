import json
import sys
from pathlib import Path

import pytest

from leagents.agents import ImproveAgent, ImproveError
from leagents.agents.base import RunResult
from leagents.config import EvalConfig, ImproveConfig
from leagents.contracts import CheckpointRecord, DatasetRef
from leagents.orchestrator.constitution import ConstitutionError


def make_rollout_runner(summary: dict, chatter: str = "attempt 1: suite/0 success=True\n"):
    """Fake collect_rollouts subprocess: writes chatter + JSON summary line."""

    def runner(cmd, log_path: Path) -> RunResult:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(chatter + json.dumps(summary) + "\n")
        return RunResult(list(cmd), 0, 120.0, log_path)

    return runner


def _ckpt() -> CheckpointRecord:
    return CheckpointRecord(policy_type="smolvla", path="/ckpt/blessed", cycle=0)


def _agent(constitution, bus, runner, improve_cfg=None, eval_cfg=None):
    return ImproveAgent(
        improve_cfg or ImproveConfig(enabled=True, episodes=5, device="cpu"),
        eval_cfg or EvalConfig(env_type="pusht", task_suite="PushT-v0", n_episodes=4),
        constitution, bus, runner,
    )


def test_command_shape(constitution, bus, tmp_path):
    agent = _agent(constitution, bus, make_rollout_runner({"kept": 3, "attempts": 5}))
    cmd = agent.build_command(_ckpt(), tmp_path / "rollouts", "local/r-c0-rollouts")
    assert cmd[:3] == [sys.executable, "-m", "leagents.scripts.collect_rollouts"]
    assert "--policy-path=/ckpt/blessed" in cmd
    assert "--env-type=pusht" in cmd and "--task=PushT-v0" in cmd
    assert "--episodes=5" in cmd and "--device=cpu" in cmd
    assert not any(a.startswith("--match-dataset") for a in cmd)  # none unless seed given


def test_command_passes_seed_as_match_dataset(constitution, bus, tmp_path):
    agent = ImproveAgent(
        ImproveConfig(enabled=True, episodes=5, device="cpu"),
        EvalConfig(env_type="libero", task_suite="libero_spatial", n_episodes=4),
        constitution, bus, make_rollout_runner({"kept": 3, "attempts": 5}),
        seed_dataset="HuggingFaceVLA/libero",
    )
    cmd = agent.build_command(_ckpt(), tmp_path / "rollouts", "local/r-c0-rollouts")
    # the harvest copies the seed's fps + robot_type so its mix merges with it
    assert "--match-dataset=HuggingFaceVLA/libero" in cmd


def test_run_returns_dataset_ref_and_summary(constitution, bus, tmp_path):
    agent = _agent(constitution, bus,
                   make_rollout_runner({"kept": 3, "attempts": 7, "success_rate": 0.43}))
    ref, summary = agent.run(run_id="r1", cycle=2, checkpoint=_ckpt(), workdir=tmp_path)
    assert ref.repo_id == "local/r1-cycle2-rollouts"
    assert ref.num_episodes == 3
    assert summary["attempts"] == 7


def test_missing_summary_raises(constitution, bus, tmp_path):
    agent = _agent(constitution, bus, make_rollout_runner({}, chatter="no json here\n"))

    def bad_runner(cmd, log_path):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("no json here\n")
        return RunResult(list(cmd), 0, 1.0, log_path)

    agent.runner = bad_runner
    with pytest.raises(ImproveError, match="no JSON summary"):
        agent.run(run_id="r1", cycle=0, checkpoint=_ckpt(), workdir=tmp_path)


def test_denied_env_refused(constitution, bus, tmp_path):
    agent = _agent(constitution, bus, make_rollout_runner({"kept": 1, "attempts": 1}),
                   eval_cfg=EvalConfig(env_type="aloha_real", task_suite="x", n_episodes=1))
    with pytest.raises(ConstitutionError):
        agent.run(run_id="r1", cycle=0, checkpoint=_ckpt(), workdir=tmp_path)


def test_collector_helpers():
    torch = pytest.importorskip("torch")
    from leagents.scripts.collect_rollouts import (
        chw_float_to_hwc_uint8,
        features_from_rollout,
        first_done_index,
    )

    done = torch.tensor([False, False, True, True])
    assert first_done_index(done) == 2
    assert first_done_index(torch.tensor([False, False])) == 1

    img = torch.zeros(3, 4, 5)
    img[0] = 1.0
    hwc = chw_float_to_hwc_uint8(img)
    assert hwc.shape == (4, 5, 3) and hwc[0, 0, 0] == 255 and hwc[0, 0, 1] == 0

    obs = {"observation.image": torch.zeros(1, 6, 3, 8, 9),
           "observation.state": torch.zeros(1, 6, 2)}
    action = torch.zeros(1, 5, 7)
    features = features_from_rollout(obs, action)
    assert features["observation.image"] == {
        "dtype": "image", "shape": (8, 9, 3), "names": ["height", "width", "channels"]
    }  # image, not video — must match the seed for the merge to validate
    assert features["observation.state"]["shape"] == (2,)
    assert features["action"]["shape"] == (7,)


def test_merge_accumulates_rollout_mix(constitution, bus, tmp_path):
    agent = _agent(constitution, bus,
                   make_rollout_runner({"kept": 4, "attempts": 6}))
    prev = DatasetRef(repo_id="local/r1-cycle0-rollouts",
                      root=str(tmp_path / "cycle_0" / "rollouts"), num_episodes=3)
    mix, _ = agent.run(run_id="r1", cycle=2, checkpoint=_ckpt(), workdir=tmp_path,
                       prev_mix=prev)
    assert mix.repo_id == "local/r1-rollouts-mix-c2"
    assert mix.num_episodes == 7  # 3 + 4
    assert mix.root.endswith("cycle_2/rollouts_mix")


def test_merge_command_shape(constitution, bus, tmp_path):
    seen = []

    def spy_runner(cmd, log_path):
        seen.append(list(cmd))
        return make_rollout_runner({"kept": 2, "attempts": 2})(cmd, log_path)

    agent = _agent(constitution, bus, spy_runner)
    prev = DatasetRef(repo_id="local/prev-mix", root="/roots/prev", num_episodes=1)
    agent.run(run_id="r1", cycle=1, checkpoint=_ckpt(), workdir=tmp_path, prev_mix=prev)
    merge_cmd = seen[-1]
    assert merge_cmd[0] == "lerobot-edit-dataset"
    assert "--operation.type=merge" in merge_cmd
    assert "--operation.repo_ids=[local/prev-mix, local/r1-cycle1-rollouts]" in merge_cmd
    assert any(a.startswith("--operation.roots=[/roots/prev, ") for a in merge_cmd)


def test_zero_kept_keeps_previous_mix(constitution, bus, tmp_path):
    agent = _agent(constitution, bus, make_rollout_runner({"kept": 0, "attempts": 5}))
    prev = DatasetRef(repo_id="local/prev-mix", root="/roots/prev", num_episodes=3)
    mix, summary = agent.run(run_id="r1", cycle=1, checkpoint=_ckpt(),
                             workdir=tmp_path, prev_mix=prev)
    assert mix is prev  # nothing new to merge
    assert summary["kept"] == 0


def test_loop_dispatches_improve_on_promote(loop_config, constitution, tmp_path):
    from leagents.agents import DataAgent, EvalAgent, TrainAgent
    from leagents.events import EventBus
    from leagents.orchestrator import DeterministicProposer, LoopController
    from leagents.store import JobStore
    from tests.conftest import make_eval_runner, make_train_runner

    bus = EventBus(tmp_path / "events.jsonl")
    calls = []

    class SpyImprove:
        def run(self, **kwargs):
            calls.append(kwargs)
            return DatasetRef(repo_id="local/mix", root="/mix", num_episodes=2), {}

    controller = LoopController(
        cfg=loop_config,
        store=JobStore(tmp_path / "leagents.db"),
        bus=bus,
        data_agent=DataAgent(bus),
        train_agent=TrainAgent(loop_config.train, constitution, bus, make_train_runner()),
        eval_agent=EvalAgent(loop_config.eval, constitution, bus,
                             make_eval_runner([0.0, 0.5])),  # cycle0 0% -> no harvest
        proposer=DeterministicProposer(loop_config.seed_dataset),
        improve_agent=SpyImprove(),
    )
    loop_config.budgets.max_cycles = 2
    controller.run("run-improve-hook", tmp_path / "wd")

    # cycle 0 promotes at 0% (baseline) -> skipped; cycle 1 promotes at 50% -> harvested
    assert len(calls) == 1
    assert calls[0]["cycle"] == 1


def test_failed_harvest_does_not_kill_the_run(loop_config, constitution, tmp_path):
    from leagents.agents import DataAgent, EvalAgent, TrainAgent
    from leagents.agents.improve_agent import ImproveError
    from leagents.events import EventBus
    from leagents.orchestrator import DeterministicProposer, LoopController
    from leagents.store import JobStore
    from tests.conftest import make_eval_runner, make_train_runner

    bus = EventBus(tmp_path / "events.jsonl")

    class BrokenImprove:
        def run(self, **kwargs):
            raise ImproveError("rollout collection exited 1")

    controller = LoopController(
        cfg=loop_config,
        store=JobStore(tmp_path / "leagents.db"),
        bus=bus,
        data_agent=DataAgent(bus),
        train_agent=TrainAgent(loop_config.train, constitution, bus, make_train_runner()),
        eval_agent=EvalAgent(loop_config.eval, constitution, bus,
                             make_eval_runner([0.5, 0.6])),
        proposer=DeterministicProposer(loop_config.seed_dataset),
        improve_agent=BrokenImprove(),
    )
    loop_config.budgets.max_cycles = 2
    summary = controller.run("run-improve-crash", tmp_path / "wd")

    # both cycles complete despite the harvest failing on every promotion
    assert summary.cycles_run == 2
    events = (tmp_path / "events.jsonl").read_text()
    assert '"improve_failed"' in events
    assert '"run_failed"' not in events


def test_loop_has_no_rollout_adaptation_stage(loop_config, constitution, tmp_path):
    """Adapting on the tiny rollout mix alone overfit and regressed a run
    63% -> 20%, so there is exactly ONE train per cycle (the main train) even
    when a rollout mix is accumulating."""
    from leagents.agents import DataAgent, EvalAgent, TrainAgent
    from leagents.events import EventBus
    from leagents.orchestrator import DeterministicProposer, LoopController
    from leagents.store import JobStore
    from tests.conftest import make_eval_runner, make_train_runner

    bus = EventBus(tmp_path / "events.jsonl")
    cmds: list = []

    class SpyImprove:
        def run(self, **kwargs):
            return DatasetRef(repo_id="local/mix", root="/roots/mix", num_episodes=5), {}

        def blend(self, run_id, cycle, workdir, seed, mix):
            return seed

    loop_config.budgets.max_cycles = 2
    controller = LoopController(
        cfg=loop_config,
        store=JobStore(tmp_path / "leagents.db"),
        bus=bus,
        data_agent=DataAgent(bus),
        train_agent=TrainAgent(loop_config.train, constitution, bus,
                               make_train_runner(seen_cmds=cmds)),
        eval_agent=EvalAgent(loop_config.eval, constitution, bus,
                             make_eval_runner([0.5, 0.6])),  # both cycles promote + harvest
        proposer=DeterministicProposer(loop_config.seed_dataset),
        improve_agent=SpyImprove(),
    )
    controller.run("run-noadapt", tmp_path / "wd")

    # one train per cycle, never a second (adapt) train on the mix
    assert len(cmds) == 2
    assert not any("train_adapt" in a for cmd in cmds for a in cmd)
    assert not any("--dataset.root=/roots/mix" in a for cmd in cmds for a in cmd)


def test_blend_skips_without_local_roots(constitution, bus, tmp_path):
    agent = _agent(constitution, bus, make_rollout_runner({"kept": 1, "attempts": 1}))
    seed = DatasetRef(repo_id="org/seed", num_episodes=4)
    mix = DatasetRef(repo_id="local/mix", root=str(tmp_path / "mix"), num_episodes=2)
    assert agent.blend("r1", 1, tmp_path, seed, mix) is seed


def test_blend_merges_when_both_roots_exist(constitution, bus, tmp_path):
    seen = []

    def spy_runner(cmd, log_path):
        seen.append(list(cmd))
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("merge\n")
        return RunResult(list(cmd), 0, 1.0, log_path)

    agent = _agent(constitution, bus, spy_runner)
    seed = DatasetRef(repo_id="org/seed", root=str(tmp_path / "seed"), num_episodes=4)
    mix = DatasetRef(repo_id="local/mix", root=str(tmp_path / "mix"), num_episodes=2)
    blended = agent.blend("r1", 1, tmp_path, seed, mix)
    assert blended.repo_id == "local/r1-cotrain-c1"
    assert blended.num_episodes == 6
    assert seen and seen[0][0] == "lerobot-edit-dataset"


def test_residual_command_includes_path_and_task(constitution, bus, tmp_path):
    agent = _agent(constitution, bus, make_rollout_runner({"kept": 1, "attempts": 1}))
    cmd = agent.build_command(
        _ckpt(), tmp_path / "rollouts", "local/r",
        residual_path="/tmp/residual_task4", task_id=4,
    )
    assert "--residual-path=/tmp/residual_task4" in cmd
    assert "--task-id=4" in cmd
