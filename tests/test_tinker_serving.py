"""Exercise the Tinker path without paid requests, credentials, or a running cluster."""

import json
from unittest.mock import Mock

import httpx
import pytest

from modal_eval import episodes
from modal_eval.tinker_serving import CHAT_URL, INKLING, tinker_endpoint


def test_pi_settings_do_not_send_the_qwen_template_to_inkling():
    config = episodes.pi_provider("http://localhost/v1", INKLING, tinker=True)
    assert config["api"] == "openai-completions"
    assert config["compat"]["supportsReasoningEffort"]
    assert "thinkingFormat" not in config["compat"]
    assert config["models"][0]["id"] == INKLING
    qwen = episodes.pi_provider("http://localhost/v1", "Qwen/Qwen3.5-9B", tinker=False)
    assert not qwen["compat"]["supportsReasoningEffort"]
    assert qwen["compat"]["thinkingFormat"] == "qwen-chat-template"


def test_pi_can_stream_tool_calls_without_receiving_the_key(monkeypatch):
    monkeypatch.setenv("AGENT_PROVIDER", "tinker")
    monkeypatch.setenv("AGENT_MODEL", INKLING)
    monkeypatch.setenv("AGENT_API_KEY", "test-credential")
    requests = []
    event = b'data: {"choices":[{"delta":{"tool_calls":[]}}]}\n\ndata: [DONE]\n\n'

    def upstream(request):
        requests.append(request)
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=event)

    client = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kw: client(transport=httpx.MockTransport(upstream), **kw))
    payload = {"model": INKLING, "messages": [], "stream": True, "reasoning_effort": "medium"}

    def run(task, url, key, *, tinker):
        assert key == "local" and tinker
        with client(base_url=url, trust_env=False) as pi:
            assert pi.post("chat/completions", json={"model": "different"}).status_code == 400
            assert pi.post("other", json=payload).status_code == 404
            reply = pi.post("chat/completions", json=payload, headers={"Authorization": "Bearer local"})
            assert reply.content == event
            assert reply.headers["content-type"] == "text/event-stream"

    monkeypatch.setattr(episodes, "pi_session", run)
    episodes.run_pi("check", [])
    request, = requests
    assert str(request.url) == CHAT_URL
    assert request.headers["authorization"] == "Bearer test-credential"
    assert json.loads(request.content) == payload


def test_tinker_does_not_start_a_gpu_or_run_known_fix(monkeypatch):
    pytest.importorskip("modal")
    from modal_eval import app

    for name in ("TM", "TINKER_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(SystemExit, match="TM"):
        app.tinker_environment("")
    monkeypatch.setenv("TINKER_API_KEY", "fallback")
    assert app.tinker_environment("")["AGENT_API_KEY"] == "fallback"
    monkeypatch.setenv("TM", "preferred")
    env = app.tinker_environment("")
    assert env["AGENT_API_KEY"] == "preferred"
    stub = Mock(return_value={"solved": True})
    monkeypatch.setattr(app, "run_vm", stub)
    monkeypatch.setattr(app.modal.Secret, "from_dict", lambda _: "ephemeral")
    saved = []
    app.run_incident("test:scale_zero:0", None, env, "judge", saved.append)
    stub.assert_called_once_with("test:scale_zero:0", "pi", ["ephemeral", "judge"])
    assert saved == [{"agent_model": INKLING, "provider": "tinker", "solved": True}]
    app.run_incident("test:scale_zero:0", None, {}, "judge", saved.append)
    assert stub.call_args.args[1] == "known-fix"
