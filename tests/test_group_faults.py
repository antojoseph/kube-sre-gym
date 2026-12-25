"""Every attempt in a GRPO group must face the same incident, whichever worker runs it."""

from __future__ import annotations

import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import server.kube_sre_gym_environment as env_module
from server.constants import INJECTION_RETRY_AFTER
from server.adversarial_designer import WARMUP_SCENARIOS, AdversarialDesigner
from server.curriculum import FAULT_TIERS, CurriculumController, GroupFaultPlanner
from server.scenario_generator import ScenarioGenerator


def episode(reason="resolved", reward=3.0):
    return {"termination_reason": reason, "total_reward": reward, "num_steps": 5}


def make_env(monkeypatch):
    monkeypatch.setattr(env_module.time, "sleep", lambda *_: None)
    env = env_module.KubeSreGymEnvironment.__new__(env_module.KubeSreGymEnvironment)
    env.backend = SimpleNamespace(
        reset=lambda mode: SimpleNamespace(success=True, mode=mode, poll_count=1),
        inject_failure=lambda *_: "",
        execute=lambda _: "ok",
        check_health_detailed=lambda: {},
        app_namespaces=[],
    )
    env.curriculum = CurriculumController()
    env.designer = AdversarialDesigner(None, env.backend)
    env.generator = ScenarioGenerator()
    env.mode, env.scenario, env._step_count, env.history, env._base_max_steps = "standard", None, 0, [], 15
    env._standard_judge, env._adversarial_judge = "standard", "adversarial"
    monkeypatch.setattr(env, "_wait_for_fault_visible", lambda: True)
    return env


@pytest.mark.parametrize("fault_type", list(FAULT_TIERS))
def test_workers_with_different_histories_build_the_same_incident(monkeypatch, fault_type):
    fresh, experienced = make_env(monkeypatch), make_env(monkeypatch)
    for _ in range(12):
        experienced.curriculum.record("oom_kill", True, 3, 4.0)

    for seed in range(10):
        observations = []
        for env in (fresh, experienced):
            random.seed()
            observations.append(env.reset(seed=seed, fault_type=fault_type, difficulty=0.85))
        assert fresh.scenario == experienced.scenario
        assert fresh.scenario.failure_type == fault_type
        assert (fresh.judge, fresh._persona, fresh.max_steps) == (
            experienced.judge, experienced._persona, experienced.max_steps
        )
        assert observations[0] == observations[1]


def test_judge_goes_back_to_standard_after_an_adversarial_episode(monkeypatch):
    env = make_env(monkeypatch)
    env.reset(seed=1, fault_type="adversarial", difficulty=0.7)
    assert env.judge == "adversarial"
    env.reset(seed=1, fault_type="oom_kill", difficulty=0.7)
    assert env.judge == "standard"


def test_reset_rejects_partial_arguments(monkeypatch):
    with pytest.raises(ValueError):
        make_env(monkeypatch).reset(seed=1)


def test_reset_without_arguments_still_uses_the_workers_own_curriculum(monkeypatch):
    env = make_env(monkeypatch)
    env.reset()
    assert env.scenario.failure_type in {"oom_kill", "crashloop", "image_pull"}


def test_seeded_compound_incidents_never_break_one_namespace_twice():
    designer = AdversarialDesigner(None, None)
    counts = set()
    for seed in range(100):
        scenario = designer.design_seeded(seed, 0.9)
        namespaces = [s["namespace"] for s in WARMUP_SCENARIOS if s["name"] in scenario.name.split("+")]
        assert len(namespaces) == len(set(namespaces)) == len(scenario.steps)
        counts.add(len(namespaces))
    assert counts == {1, 3}


def test_every_process_plans_the_same_faults():
    planners = [GroupFaultPlanner(seed=42) for _ in range(6)]
    results = random.Random(0)
    seen = set()
    for _ in range(60):
        plans = [planner.plan(2) for planner in planners]
        assert all(plan == plans[0] for plan in plans)
        seen.update(plan["fault_type"] for plan in plans[0])
        episodes = [episode() if results.random() < 0.8 else episode("timeout", -2.0) for _ in range(16)]
        for planner in planners:
            planner.record(plans[0], episodes, group_size=8)
    assert len(seen) > 5


def test_a_group_counts_once_so_one_good_group_cannot_skip_tiers():
    planner = GroupFaultPlanner(seed=0)
    planner.record(planner.plan(1), [episode()] * 24, group_size=24)
    assert planner.curriculum.episode_count == 1
    assert planner.curriculum.get_tier_name() == "warmup"


def test_attempts_that_never_started_are_not_counted_as_failures():
    planner = GroupFaultPlanner(seed=0)
    plans = [{"seed": 1, "fault_type": "oom_kill", "difficulty": 0.15},
             {"seed": 2, "fault_type": "crashloop", "difficulty": 0.15}]
    broken = [episode("reset_failed", -2.0)] * 2
    planner.record(plans, [episode(), episode("timeout", -1.0)] + broken + broken + broken, group_size=4)
    assert planner.curriculum.get_skill_profile() == {"oom_kill": 0.5}


def test_a_fault_that_never_appears_is_skipped_instead_of_stalling_training():
    planner = GroupFaultPlanner(seed=0)
    planner.curriculum._tier_index = 1  # unlocks bad_config
    outcomes = []
    for _ in range(100):
        plans = planner.plan(1)
        reason = "injection_failed" if plans[0]["fault_type"] in ("bad_config", "oom_kill") else "timeout"
        outcomes.append(reason)
        planner.record(plans, [episode(reason, -1.0)] * 4, group_size=4)
    assert outcomes.count("injection_failed") <= 2 * (100 // INJECTION_RETRY_AFTER + 1)
    assert not {"bad_config", "oom_kill"} & set(planner.curriculum.get_skill_profile())


def test_a_refused_injection_is_reported_and_the_fault_skipped(monkeypatch):
    env = make_env(monkeypatch)

    def refuse(*_):
        raise RuntimeError("must be less than or equal to memory limit")

    env.backend.inject_failure = refuse
    with pytest.raises(env_module.InjectionFailedError, match="INJECTION_FAILED: .*less than or equal"):
        env.reset(seed=1, fault_type="oom_kill", difficulty=0.2)
    assert "oom_kill" not in {env.curriculum.pick_fault_type() for _ in range(INJECTION_RETRY_AFTER - 1)}
