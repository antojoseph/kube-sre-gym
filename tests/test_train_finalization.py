import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from train import (
    MasteryEarlyStopCallback,
    build_trainer_callbacks,
    finalize_training_artifacts,
    parse_args,
    resolve_final_checkpoint_dir,
    validate_fsdp2_finalization_config,
)


class FakeTrainer:
    def __init__(self, *, is_fsdp2: bool, global_step: int = 0):
        self.accelerator = SimpleNamespace(is_fsdp2=is_fsdp2)
        self.state = SimpleNamespace(global_step=global_step)
        self.save_model_calls = []
        self.push_to_hub_calls = 0

    def save_model(self, output_dir: str):
        self.save_model_calls.append(output_dir)

    def push_to_hub(self):
        self.push_to_hub_calls += 1


def test_resolve_final_checkpoint_dir_prefers_exact_global_step(tmp_path):
    checkpoint_10 = tmp_path / "checkpoint-10"
    checkpoint_20 = tmp_path / "checkpoint-20"
    checkpoint_10.mkdir()
    checkpoint_20.mkdir()

    resolved = resolve_final_checkpoint_dir(tmp_path, 10)

    assert resolved == checkpoint_10


def test_resolve_final_checkpoint_dir_falls_back_to_latest_checkpoint(tmp_path):
    checkpoint_10 = tmp_path / "checkpoint-10"
    checkpoint_20 = tmp_path / "checkpoint-20"
    checkpoint_10.mkdir()
    checkpoint_20.mkdir()

    resolved = resolve_final_checkpoint_dir(tmp_path, 15)

    assert resolved == checkpoint_20


def test_resolve_final_checkpoint_dir_returns_none_without_checkpoints(tmp_path):
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "checkpoint-final").mkdir()

    resolved = resolve_final_checkpoint_dir(tmp_path, 200)

    assert resolved is None


def test_validate_fsdp2_finalization_config_rejects_push_to_hub():
    args = SimpleNamespace(push_to_hub=True, save_steps=10, max_steps=200)

    with pytest.raises(ValueError, match="--push-to-hub"):
        validate_fsdp2_finalization_config(args, is_fsdp2=True)


def test_validate_fsdp2_finalization_config_rejects_missing_checkpoint_window():
    args = SimpleNamespace(push_to_hub=False, save_steps=250, max_steps=200)

    with pytest.raises(ValueError, match="save_steps=250 > max_steps=200"):
        validate_fsdp2_finalization_config(args, is_fsdp2=True)


def test_parse_args_defaults_max_prompt_tokens_to_7680(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train.py"])

    args = parse_args()

    assert args.max_prompt_tokens == 7680


def test_parse_args_defaults_max_steps_to_8000(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train.py"])

    args = parse_args()

    assert args.max_steps == 8000


def test_parse_args_defaults_max_turns_to_env_control(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train.py"])

    args = parse_args()

    assert args.max_turns == 0


def test_parse_args_disables_early_stop_by_default(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train.py"])

    args = parse_args()

    assert args.enable_early_stop is False


def test_parse_args_enable_early_stop_flag(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train.py", "--enable-early-stop"])

    args = parse_args()

    assert args.enable_early_stop is True


def test_build_trainer_callbacks_skips_mastery_early_stop_by_default():
    args = SimpleNamespace(
        enable_early_stop=False,
        early_stop_threshold=0.75,
        early_stop_window=50,
    )

    callbacks = build_trainer_callbacks(args, all_rewards=[])

    assert not any(isinstance(callback, MasteryEarlyStopCallback) for callback in callbacks)


def test_build_trainer_callbacks_adds_mastery_early_stop_when_enabled():
    args = SimpleNamespace(
        enable_early_stop=True,
        early_stop_threshold=0.75,
        early_stop_window=50,
    )

    callbacks = build_trainer_callbacks(args, all_rewards=[])

    assert any(isinstance(callback, MasteryEarlyStopCallback) for callback in callbacks)


def test_finalize_training_artifacts_fsdp2_uses_checkpoint_only(tmp_path):
    checkpoint_20 = tmp_path / "checkpoint-20"
    checkpoint_20.mkdir()
    trainer = FakeTrainer(is_fsdp2=True, global_step=20)

    final_artifact = finalize_training_artifacts(
        trainer,
        tmp_path,
        tmp_path / "reward_log.csv",
        is_main_process=True,
        push_to_hub=False,
        hub_repo=None,
    )

    assert final_artifact == checkpoint_20
    assert trainer.save_model_calls == []
    assert trainer.push_to_hub_calls == 0


def test_finalize_training_artifacts_non_fsdp2_saves_root_output(tmp_path):
    trainer = FakeTrainer(is_fsdp2=False, global_step=20)

    final_artifact = finalize_training_artifacts(
        trainer,
        tmp_path,
        tmp_path / "reward_log.csv",
        is_main_process=True,
        push_to_hub=True,
        hub_repo="example/kube-sre-gym",
    )

    assert final_artifact == tmp_path
    assert trainer.save_model_calls == [str(tmp_path)]
    assert trainer.push_to_hub_calls == 1
