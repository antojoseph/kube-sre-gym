"""No credentials, hosted VMs or model requests are needed for these tests."""
import io
import json
import tarfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from modal_eval import daytona_backend as backend, episodes


def test_daytona_credentials(monkeypatch):
    monkeypatch.delenv("DAYTONA_API_KEY", raising=False)
    monkeypatch.delenv("DYTONA_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="DAYTONA_API_KEY"):
        backend.client()
    sdk = pytest.importorskip("daytona")
    constructor = Mock()
    monkeypatch.setattr(sdk, "Daytona", constructor)
    monkeypatch.setenv("DYTONA_API_KEY", "alias")
    assert backend.client() is constructor.return_value.v2
    assert constructor.call_args.args[0].api_key == "alias"
    monkeypatch.setenv("DAYTONA_API_KEY", "preferred")
    backend.client()
    assert constructor.call_args.args[0].api_key == "preferred"


def test_daytona_image_and_upload_scope():
    api = Mock()
    api.images.get.return_value = SimpleNamespace(status="ready", id="img_test")
    assert backend.prepare_image(api, "img_test") == "img_test"
    api.images.build_from_context.assert_not_called()

    def build(context, **kwargs):
        assert sorted(p.name for p in Path(context).iterdir()) == ["Daytona.Dockerfile", "install.sh"]
        return SimpleNamespace(id="img_test")

    api.images.build_from_context.side_effect = build
    assert backend.prepare_image(api) == "img_test"
    with tarfile.open(fileobj=io.BytesIO(backend.code_archive())) as tar:
        names = tar.getnames()
        assert {"modal_eval/episodes.py", "incidents/server.py", "incidents/faults/releases.py"} <= set(names)
        assert all(n.startswith(("modal_eval/", "incidents/")) and n.endswith((".yaml", ".py", ".sh")) for n in names)


@pytest.mark.parametrize("failure", [None, "upload", "process", "result"])
def test_daytona_vm_cleanup_and_isolation(failure, capsys):
    pytest.importorskip("daytona.v2")
    api = Mock()
    box = api.create.return_value
    proc = box.process.start.return_value
    proc.wait.return_value = SimpleNamespace(exit_code=0)
    proc.stream_logs.return_value = [SimpleNamespace(type="log", frame=SimpleNamespace(channel="stdout", data=s))
                                     for s in ["line one\nline ", "two\n"]]
    name = "test:scale_zero:0"
    box.fs.read_bytes.return_value = json.dumps({"incident": name}).encode()
    if failure == "upload":
        box.fs.write_bytes.side_effect = RuntimeError("upload")
    elif failure == "process":
        proc.stream_logs.side_effect = RuntimeError("process")
    elif failure == "result":
        box.fs.read_bytes.return_value = b"{}"
    env = {"AGENT_API_KEY": "inference", "ANTHROPIC_API_KEY": "judge", "DAYTONA_API_KEY": "launcher"}
    if failure:
        with pytest.raises((RuntimeError, KeyError)):
            backend.run_vm(api, "img_test", name, "pi", env, 17, 90)
    else:
        result = backend.run_vm(api, "img_test", name, "pi", env, 17, 90)
        assert result["incident"] == name
        assert f"[{name}] line two" in capsys.readouterr().out
        assert json.loads(box.fs.write_bytes.call_args.args[1]) == {"AGENT_API_KEY": "inference"}
        assert "inference" not in str(box.process.start.call_args)
        assert box.process.start.call_args.kwargs["env"] == {"CLUSTER_AGE_DAYS": "17", "SRE_SANDBOX": "daytona"}
    assert api.create.call_args.kwargs["lifecycle_policy"] == {"on_timeout": "delete", "timeout_seconds": 5400}
    box.delete.assert_called_once()


def test_daytona_grade_respects_temporary_writes():
    result = {"health": [], "steps": [], "agent_writes": [{"verb": "create"}], "final_message": "Healthy"}
    llm = Mock(tokens={}, answered_by="test")
    llm.chat_json.return_value = dict(reason="healthy", cause_removed=True, broke_something=False, says="nothing_broken")
    episodes.grade(llm, episodes.build("test:false_alarm:0"), result)
    assert result["solved"] is False and "error" not in result


@pytest.mark.parametrize("provider", ["tinker", "vllm", "known-fix"])
def test_daytona_routes_provider_and_grades_after_vm(monkeypatch, provider):
    pytest.importorskip("modal")
    from modal_eval import app

    name = "test:scale_zero:0"
    env = {"LLM_MODEL": "judge-model"}
    server = None
    if provider == "tinker":
        env.update(AGENT_PROVIDER="tinker", AGENT_MODEL="Inkling", AGENT_API_KEY="inference")
    elif provider == "vllm":
        server = Mock()
        server.environment.return_value = {"AGENT_MODEL": "Qwen", "AGENT_API_KEY": "session"}
    runner = Mock(return_value={"incident": name, "seconds": 10.0})
    judge = Mock()
    judge.remote.side_effect = lambda r, model: r | {"solved": True}
    monkeypatch.setattr(app, "grade_daytona", judge)
    monkeypatch.setattr(app, "run_vm", Mock(side_effect=AssertionError("unexpected Modal VM")))
    saved = []
    app.run_incident(name, server, env, "judge-secret", saved.append, runner)
    assert runner.call_args.args[:2] == (name, "known-fix" if provider == "known-fix" else "pi")
    assert "judge-secret" not in str(runner.call_args)
    assert judge.remote.call_args.args[1] == "judge-model"
    assert saved[0]["solved"] and saved[0].get("provider", "known-fix") == provider


def test_daytona_failure_does_not_call_judge(monkeypatch):
    pytest.importorskip("modal")
    from modal_eval import app

    judge = Mock()
    monkeypatch.setattr(app, "grade_daytona", judge)
    saved = []
    failed = {"incident": "test:scale_zero:0", "error": "setup failed"}
    app.run_incident(failed["incident"], None, {}, "judge", saved.append, Mock(return_value=failed))
    judge.remote.assert_not_called()
    assert saved == [failed]
