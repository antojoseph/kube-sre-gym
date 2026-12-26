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


def test_the_judge_is_shown_everything():
    judge = _load_judge_module().LLMJudge(RaisingLLM())
    long = lambda name: f"{name} starts " + "x" * 50_000 + f" {name} ends"
    scenario = SimpleNamespace(
        alert_message="payments down", root_cause="bad image", correct_fix_description="restore the image", difficulty=0.5,
        fix_steps=[long(f"fix{i}") for i in range(12)],
    )
    history = [{"step": i, "command": long(f"command{i}"), "output": long(f"output{i}"), "reward": 0.0} for i in range(40)]
    verdict = judge._build_verify_prompt(scenario, history, long("pods"))
    names = ["pods"] + [f"fix{i}" for i in range(12)] + [f"{what}{i}" for what in ("command", "output") for i in range(40)]
    assert all(long(name) in verdict for name in names)
    score = judge._build_evaluate_prompt(long("now"), long("result"), scenario, history)
    assert all(long(name) in score for name in ["now", "result"] + [f"command{i}" for i in range(40)])


if __name__ == "__main__":
    test_verify_resolution_fails_closed_on_judge_error()
    test_the_judge_is_shown_everything()
