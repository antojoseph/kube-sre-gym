import sys
import types
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace


def _load_judge_module():
    repo_root = Path(__file__).resolve().parents[1]
    server_dir = repo_root / "server"
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    models_module = types.ModuleType("models")
    models_module.ScenarioSpec = type("ScenarioSpec", (), {})
    models_module.AdversarialScenarioSpec = type("AdversarialScenarioSpec", (), {})
    sys.modules["models"] = models_module
    package = types.ModuleType("server")
    package.__path__ = [str(server_dir)]
    sys.modules["server"] = package

    judge_path = server_dir / "judge.py"
    spec = spec_from_file_location("server.judge", judge_path)
    module = module_from_spec(spec)
    assert spec.loader is not None
    sys.modules["server.judge"] = module
    spec.loader.exec_module(module)
    return module


class RaisingLLM:
    def chat_json(self, *args, **kwargs):
        raise RuntimeError("boom")


def test_verify_resolution_fails_closed_on_judge_error():
    judge_module = _load_judge_module()
    judge = judge_module.LLMJudge(RaisingLLM())
    scenario = SimpleNamespace(
        alert_message="payments down",
        root_cause="bad image",
        correct_fix_description="restore deployment image",
    )
    history = [{"step": 1, "command": "kubectl get pods -A", "output": "broken pods"}]

    resolved, reason = judge.verify_resolution(
        scenario=scenario,
        history=history,
        cluster_snapshot="payments pod Running 0",
    )

    assert resolved is False
    assert "Verification error" in reason
    assert "defaulting to unresolved" in reason


def test_verify_prompt_budget_trims_history_and_snapshot():
    judge_module = _load_judge_module()
    judge = judge_module.LLMJudge(RaisingLLM())
    scenario = SimpleNamespace(
        alert_message="payments down",
        root_cause="bad image in deployment",
        correct_fix_description="restore the correct image and restart rollout",
        fix_steps=[f"fix-step-{idx} " * 20 for idx in range(12)],
    )
    history = [
        {
            "step": idx + 1,
            "command": f"kubectl describe pod pod-{idx} -n payments",
            "output": f"very long output {idx} " * 40,
            "reward": 0.0,
        }
        for idx in range(10)
    ]
    cluster_snapshot = "payments-pod Running 0\n" * 400

    prompt, stats = judge._build_verify_prompt(scenario, history, cluster_snapshot)

    assert stats["prompt_chars"] <= judge_module._VERIFY_MAX_PROMPT_CHARS
    assert stats["history_entries"] < len(history)
    assert stats["snapshot_chars"] < len(cluster_snapshot)
    assert stats["fix_step_count"] == judge_module._VERIFY_MAX_FIX_STEPS
    assert "kubectl describe pod pod-9" in prompt
    assert "kubectl describe pod pod-0" not in prompt


if __name__ == "__main__":
    test_verify_resolution_fails_closed_on_judge_error()
    test_verify_prompt_budget_trims_history_and_snapshot()
