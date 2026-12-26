"""step() must end the episode and pay the bonus when a fix really works, and only then."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import server.kube_sre_gym_environment as env_module
from server.constants import HEALTHY_STATE

PAYMENTS, FRONTEND = list(HEALTHY_STATE)[:2]
FAULTS = [
    SimpleNamespace(action=f"kubectl scale deployment/payment-gateway -n {PAYMENTS} --replicas=0"),
    SimpleNamespace(action=f"kubectl scale deployment/web-app -n {FRONTEND} --replicas=0"),
]
FIX = f"kubectl set resources deployment/payment-gateway -n {PAYMENTS} --limits=memory=256Mi"


@pytest.fixture
def make_env(monkeypatch, tmp_path):
    monkeypatch.setattr(env_module.time, "sleep", lambda *_: None)
    monkeypatch.setenv("EPISODE_LOG", str(tmp_path / "episodes.jsonl"))

    def make(*, unhealthy_checks=0, judge=True, output="deployment updated", failure_type="oom_kill", steps=(),
             problem=None, crashing=False):
        env = env_module.KubeSreGymEnvironment.__new__(env_module.KubeSreGymEnvironment)
        checks = iter(range(10_000))

        def health():
            pods = {
                ns: {
                    f"{name}-{i}": {"status": "Running", "restarts": 0, "ready": True}
                    for name, deployment in deployments.items()
                    for i in range(deployment["replicas"])
                }
                for ns, deployments in HEALTHY_STATE.items()
            }
            check = next(checks)
            if check < unhealthy_checks:
                pods[PAYMENTS]["payment-gateway-0"]["status"] = "ContainerCreating"
            if crashing:
                pods[PAYMENTS]["payment-gateway-0"]["restarts"] = check // 2
            return pods

        env.backend = SimpleNamespace(
            execute=lambda _: output, check_health_detailed=health, app_namespaces=list(HEALTHY_STATE),
            deployment_problem=lambda *_: problem,
        )
        env.scenario = SimpleNamespace(
            failure_type=failure_type, namespace=PAYMENTS, deployment="payment-gateway", steps=list(steps), name="",
            alert_message="alert", root_cause="cause", correct_fix_description="fix", difficulty=0.2,
        )
        env.recorded = []
        env.curriculum = SimpleNamespace(
            get_difficulty=lambda: 0.2, get_tier_name=lambda: "warmup",
            record=lambda **kwargs: env.recorded.append(kwargs["success"]), episode_count=1,
        )
        env.judge = SimpleNamespace(evaluate=lambda *_: (0.5, "ok"), verify_resolution=lambda *_: (judge, "reason"))
        env._step_count, env.max_steps, env.history, env._fault_visible = 0, 15, [], True
        env._difficulty, env._persona = 0.2, "senior"
        env._start_health = {(PAYMENTS, "payment-gateway"): 0.5}
        env._state = SimpleNamespace(step_count=0, curriculum_stats={}, incident_type=failure_type)
        return env

    return make


def step(env, command=FIX):
    return env.step(env_module.KubeSreGymAction(command=command))


@pytest.mark.parametrize("unhealthy_checks", [0, 1, 4, 30])
def test_working_fix_resolves_the_incident(make_env, unhealthy_checks):
    env = make_env(unhealthy_checks=unhealthy_checks)
    result = step(env)
    assert (result.done, result.termination_reason) == (True, "resolved")
    assert result.reward > 3
    assert env.recorded == [True]


def test_fix_that_never_recovers_does_not_resolve_or_crash(make_env):
    result = step(make_env(unhealthy_checks=1000))
    assert not result.done
    assert result.reward == 0.5


@pytest.mark.parametrize("still_broken", [{"problem": "memory limit too low"}, {"crashing": True}])
def test_healthy_looking_pods_do_not_count_while_the_fault_is_still_there(make_env, still_broken):
    assert not step(make_env(**still_broken)).done


def test_recovery_that_finishes_after_the_fix_step_still_counts(make_env):
    env = make_env(unhealthy_checks=env_module.RECOVERY_MAX_POLLS + 1)
    assert not step(env).done
    assert step(env, f"kubectl get pods -n {PAYMENTS}").termination_reason == "resolved"


def test_judge_rules_once_per_fix(make_env):
    env, look = make_env(), f"kubectl get pods -n {PAYMENTS}"
    rulings = []
    env.judge.verify_resolution = lambda *_: rulings.append(1) or (False, "reason")
    for command in (look, FIX, look, look):
        step(env, command)
    assert len(rulings) == 1


def test_no_bonus_when_the_judge_rejects_the_fix(make_env):
    result = step(make_env(judge=False))
    assert not result.done
    assert result.reward == 0.5


def test_fix_in_the_wrong_namespace_does_not_resolve(make_env):
    assert not step(make_env(), FIX.replace(PAYMENTS, FRONTEND)).done


def test_multi_fault_incident_can_end_in_another_namespace(make_env):
    env = make_env(failure_type="adversarial", steps=FAULTS)
    assert step(env, FIX.replace(PAYMENTS, FRONTEND)).termination_reason == "resolved"


def test_removing_a_node_taint_resolves(make_env):
    env = make_env(failure_type="node_taint", output="node/n1 untainted")
    assert step(env, "kubectl taint node n1 sre-gym/fault:NoSchedule-").termination_reason == "resolved"


def test_taint_command_does_not_resolve_an_unrelated_fault(make_env):
    env = make_env(output="node/n1 untainted")
    assert not step(env, "kubectl taint node n1 sre-gym/fault:NoSchedule-").done


def test_fix_on_the_last_step_is_not_a_timeout(make_env):
    env = make_env()
    env.max_steps = 1
    result = step(env)
    assert result.termination_reason == "resolved"
    assert result.reward > 0


def run_to_timeout(env, *commands):
    env.max_steps = len(commands)
    for command in commands:
        result = step(env, command)
    assert result.termination_reason == "timeout"
    assert env.recorded == [False]
    return sum(entry["reward"] for entry in env.history)


def test_timeout_score_rises_with_progress_but_stays_below_any_fix(make_env):
    look = f"kubectl describe pod payment-gateway -n {PAYMENTS}"
    elsewhere = f"kubectl get pods -n {FRONTEND}"

    nothing = run_to_timeout(make_env(judge=False, unhealthy_checks=1000), elsewhere, elsewhere)
    looked = run_to_timeout(make_env(judge=False, unhealthy_checks=1000), look, elsewhere)
    changed = run_to_timeout(make_env(judge=False, unhealthy_checks=1000), look, FIX)
    recovered = run_to_timeout(make_env(judge=False), look, FIX)

    assert nothing == pytest.approx(-2.0)
    assert nothing < looked < changed < recovered
    assert recovered == pytest.approx(-0.5)


def test_judge_sees_the_whole_attempt(make_env):
    env, seen = make_env(output="start" + "." * 3000 + "Events: secret not found"), []
    env.judge.verify_resolution = lambda *arguments: seen.append(arguments) or (True, "")
    step(env)
    assert seen[0][1][0]["output"].endswith("Events: secret not found")


def test_recovery_without_a_fix_earns_nothing(make_env):
    assert run_to_timeout(make_env(), f"kubectl get pods -n {PAYMENTS}") == pytest.approx(-2.0)


def test_fixing_one_of_two_faults_earns_half(make_env):
    env = make_env(judge=False, failure_type="adversarial", steps=FAULTS)
    env._start_health = {target: 0.0 for target in env._fault_targets()}
    assert run_to_timeout(env, FIX) == pytest.approx(-2.0 + 1.5 * (0.2 + 0.6) / 2)


def test_a_slow_rolling_update_is_not_abandoned_while_pods_are_still_turning_ready(make_env):
    env = make_env()
    slow = env_module.RECOVERY_IDLE_POLLS - 2
    healthy, polls = env.backend.check_health_detailed, iter(range(1000))

    def health():
        # Two replicas are replaced one after the other, each taking nearly as long as the idle limit to turn ready.
        pods, poll = healthy(), next(polls)
        for i in range(2):
            pods[PAYMENTS][f"payment-gateway-{i}"]["ready"] = poll >= slow * (i + 1)
        return pods

    env.backend.check_health_detailed = health
    assert step(env).termination_reason == "resolved"


@pytest.mark.parametrize("pod, change, visible", [
    ({"status": "Running", "ready": False, "restarts": 0}, "--limits=memory=4Mi", False),  # only starting up
    ({"status": "ContainerCreating", "ready": False, "restarts": 0}, "--limits=memory=4Mi", False),
    ({"status": "Running", "ready": False, "restarts": 1}, "--limits=memory=4Mi", True),
    ({"status": "CrashLoopBackOff", "ready": False, "restarts": 0}, "--limits=memory=4Mi", True),
    ({"status": "Running", "ready": False, "restarts": 0}, "-p '{\"readinessProbe\": {}}'", True),
])
def test_a_starting_pod_does_not_count_as_a_designed_fault(make_env, pod, change, visible):
    step = SimpleNamespace(action=f"kubectl set deployment/payment-gateway -n {PAYMENTS} {change}")
    env = make_env(failure_type="adversarial", steps=[step])
    health = env.backend.check_health_detailed()
    health[PAYMENTS]["payment-gateway-0"] = pod
    assert env._fault_is_visible(health) is visible
