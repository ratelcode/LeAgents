import pytest

from leagents.agents import EvalAgent, TrainAgent
from leagents.config import EvalConfig, PolicyRung, TrainConfig
from leagents.contracts import CheckpointRecord, DatasetRef
from leagents.orchestrator.constitution import ConstitutionError
from tests.conftest import make_eval_runner, make_train_runner


def test_train_command_finetunes_from_init(constitution, bus, tmp_path):
    agent = TrainAgent(TrainConfig(steps=100, batch_size=8), constitution, bus,
                       make_train_runner())
    cmd = agent.build_command(
        PolicyRung(name="smolvla", init="lerobot/smolvla_base"),
        DatasetRef(repo_id="org/data"),
        tmp_path / "out",
    )
    assert cmd[0] == "lerobot-train"
    assert "--policy.path=lerobot/smolvla_base" in cmd
    assert "--policy.push_to_hub=false" in cmd  # lerobot >= 0.5 refuses otherwise
    assert "--trackio.push_to_hub=false" in cmd
    assert "--dataset.repo_id=org/data" in cmd
    assert "--steps=100" in cmd


def test_train_command_from_scratch_uses_type(constitution, bus, tmp_path):
    agent = TrainAgent(TrainConfig(), constitution, bus, make_train_runner())
    cmd = agent.build_command(PolicyRung(name="act"), DatasetRef(repo_id="org/data"),
                              tmp_path / "out")
    assert "--policy.type=act" in cmd


def test_train_command_init_override_beats_ladder_init(constitution, bus, tmp_path):
    agent = TrainAgent(TrainConfig(), constitution, bus, make_train_runner())
    cmd = agent.build_command(
        PolicyRung(name="smolvla", init="lerobot/smolvla_base"),
        DatasetRef(repo_id="org/data"),
        tmp_path / "out",
        init_override="/runs/prev/checkpoints/last/pretrained_model",
    )
    assert "--policy.path=/runs/prev/checkpoints/last/pretrained_model" in cmd
    assert "--policy.path=lerobot/smolvla_base" not in cmd


def test_train_command_episode_subset(constitution, bus, tmp_path):
    agent = TrainAgent(TrainConfig(), constitution, bus, make_train_runner())
    cmd = agent.build_command(
        PolicyRung(name="smolvla", init="lerobot/smolvla_base"),
        DatasetRef(repo_id="org/data", num_episodes=3),
        tmp_path / "out",
    )
    assert "--dataset.episodes=[0, 1, 2]" in cmd


def test_train_command_explicit_episode_indices_win(constitution, bus, tmp_path):
    agent = TrainAgent(TrainConfig(), constitution, bus, make_train_runner())
    cmd = agent.build_command(
        PolicyRung(name="smolvla", init="lerobot/smolvla_base"),
        DatasetRef(repo_id="org/data", episodes=[1261, 1262, 1300], num_episodes=3),
        tmp_path / "out",
    )
    assert "--dataset.episodes=[1261, 1262, 1300]" in cmd
    assert "--dataset.episodes=[0, 1, 2]" not in cmd


def test_train_missing_checkpoint_raises(constitution, bus, tmp_path):
    from leagents.agents.base import RunResult
    from leagents.agents.train_agent import TrainError

    def runner(cmd, log_path):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("no checkpoint\n")
        return RunResult(list(cmd), 0, 1.0, log_path)

    agent = TrainAgent(TrainConfig(steps=100), constitution, bus, runner)
    with pytest.raises(TrainError, match="checkpoint missing"):
        agent.run(
            run_id="r", cycle=0,
            rung=PolicyRung(name="smolvla", init="lerobot/smolvla_base"),
            dataset=DatasetRef(repo_id="org/data"), workdir=tmp_path,
        )


def test_subprocess_timeout_returns_124(tmp_path, monkeypatch):
    import sys

    from leagents.agents.base import subprocess_runner

    monkeypatch.setenv("LEAGENTS_JOB_TIMEOUT_S", "0.2")
    result = subprocess_runner(
        [sys.executable, "-c", "import time; time.sleep(5)"],
        tmp_path / "hang.log",
    )
    assert result.exit_code == 124
    assert "TIMEOUT" in (tmp_path / "hang.log").read_text()


def test_train_run_returns_checkpoint(constitution, bus, tmp_path):
    agent = TrainAgent(TrainConfig(steps=100), constitution, bus, make_train_runner())
    record = agent.run(
        run_id="r", cycle=0,
        rung=PolicyRung(name="smolvla", init="lerobot/smolvla_base"),
        dataset=DatasetRef(repo_id="org/data"), workdir=tmp_path,
    )
    assert record.policy_type == "smolvla"
    assert record.path.endswith("checkpoints/last/pretrained_model")


def test_train_denied_by_constitution(constitution, bus, tmp_path):
    agent = TrainAgent(TrainConfig(steps=1_000_000), constitution, bus, make_train_runner())
    with pytest.raises(ConstitutionError):
        agent.run(
            run_id="r", cycle=0, rung=PolicyRung(name="smolvla"),
            dataset=DatasetRef(repo_id="org/data"), workdir=tmp_path,
        )


def test_eval_parses_success_rate(constitution, bus, tmp_path):
    agent = EvalAgent(EvalConfig(n_episodes=5), constitution, bus,
                      make_eval_runner(scores=[0.65]))
    report = agent.run(
        run_id="r", cycle=0,
        checkpoint=CheckpointRecord(policy_type="smolvla", path="/ckpt", cycle=0),
        workdir=tmp_path,
    )
    assert report.success_rate == pytest.approx(0.65)
    assert report.per_task == {"0": pytest.approx(0.65)}
    assert report.task_suite == "libero_spatial"


def test_eval_falls_back_to_per_group(constitution, bus, tmp_path):
    def runner(cmd, log_path):
        from pathlib import Path

        from leagents.agents.base import RunResult

        output_dir = Path(next(a.split("=", 1)[1] for a in cmd if a.startswith("--output_dir=")))
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "eval_info.json").write_text(
            '{"overall": {"pc_success": 40.0}, "per_group": {"suite_a": {"pc_success": 40.0}}}'
        )
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("fake eval\n")
        return RunResult(list(cmd), 0, 1.0, log_path)

    agent = EvalAgent(EvalConfig(n_episodes=5), constitution, bus, runner)
    report = agent.run(
        run_id="r", cycle=0,
        checkpoint=CheckpointRecord(policy_type="smolvla", path="/ckpt", cycle=0),
        workdir=tmp_path,
    )
    assert report.per_task == {"suite_a": pytest.approx(0.40)}


def test_eval_held_out_command_uses_override_suite(constitution, bus, tmp_path):
    agent = EvalAgent(EvalConfig(task_suite="libero_spatial", n_episodes=4),
                      constitution, bus, make_eval_runner([0.5]))
    cmd = agent.build_command(
        CheckpointRecord(policy_type="smolvla", path="/ckpt", cycle=0),
        tmp_path / "held",
        task_suite="libero_object",
        n_episodes=6,
    )
    assert "--env.task=libero_object" in cmd
    assert "--eval.n_episodes=6" in cmd


def test_eval_denied_env(constitution, bus, tmp_path):
    agent = EvalAgent(EvalConfig(env_type="aloha_real"), constitution, bus,
                      make_eval_runner(scores=[0.5]))
    with pytest.raises(ConstitutionError):
        agent.run(
            run_id="r", cycle=0,
            checkpoint=CheckpointRecord(policy_type="smolvla", path="/ckpt", cycle=0),
            workdir=tmp_path,
        )
