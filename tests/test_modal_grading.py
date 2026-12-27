"""Regression tests for strict grading, readiness and the diagnostic commands."""
import json
from unittest.mock import Mock

import pytest

from incidents.cluster import Cluster
from incidents.fault import build
from modal_eval import agent_kubectl as cli, audit, episodes


def test_no_repair_during_grading(monkeypatch):
    cluster = Cluster(build("test:crashloop:0"))
    monkeypatch.setattr("incidents.cluster.kubectl", Mock(side_effect=AssertionError("unexpected cluster mutation")))
    monkeypatch.setattr("incidents.cluster.time.sleep", lambda _: None)
    cluster.problems = Mock(side_effect=[["starting"]] + [[]] * 5)
    cluster._restarts = lambda: {}
    cluster._closed_sites = cluster._lost_data = lambda: []
    assert cluster.result() == []
    assert cluster.first_health == ["starting"]


def test_read_only_alarm_audit(tmp_path):
    path = tmp_path / "audit"
    path.touch()
    with pytest.raises(RuntimeError):
        audit.agent_writes(path)
    event = dict(stage="ResponseComplete", user={"username": audit.AGENT}, verb="create",
                 requestURI="/api/v1/namespaces/demo/pods", responseStatus={"code": 201},
                 objectRef={"resource": "pods", "namespace": "demo"})
    events = [event | change for change in [
        {"verb": "list"}, {"stage": "ResponseStarted"}, {"user": {"username": "admin"}},
        {"requestURI": "/pods?dryRun=All"}, {"responseStatus": {"code": 403}},
        {"objectRef": {"apiGroup": "authorization.k8s.io"}},
        *({"objectRef": {"subresource": sub}} for sub in ("exec", "attach", "portforward")),
        {}, {"verb": "delete"}, {"verb": "patch", "objectRef": {"subresource": "scale"}}]]
    path.write_text("".join(json.dumps(e) + "\n" for e in events))
    assert [w["verb"] for w in audit.agent_writes(path)] == ["create", "delete", "patch"]


@pytest.mark.parametrize("writes", [[], [{"verb": "create"}, {"verb": "delete"}]])
def test_alarm_policy_independent_of_final_health(monkeypatch, writes):
    monkeypatch.delenv("CLUSTER_AGE_DAYS", raising=False)
    cluster = Mock(first_health=[])
    cluster.result.return_value = []
    monkeypatch.setattr(episodes, "Cluster", lambda _: cluster)
    monkeypatch.setattr(episodes.subprocess, "run", Mock())
    monkeypatch.setattr(episodes, "agent_writes", Mock(side_effect=[[], writes]))
    monkeypatch.setattr(episodes.time, "sleep", Mock(side_effect=AssertionError("fixed delay")))
    llm = Mock(tokens={}, answered_by="judge")
    llm.chat_json.return_value = dict(reason="healthy", says="nothing_broken", broke_something=False, cause_removed=True)
    result = episodes.run_incident(llm, episodes.run_known_fix, "test:false_alarm:0")
    cluster.break_it.assert_called_once()
    assert result["cluster_fixed"] and result["solved"] == (not writes)
    assert bool(result.get("policy_violation")) == bool(writes)


def test_diagnostic_pod():
    args = ["run", "probe", "-i", "--image=curlimages/curl:latest", "--", "-s", "http://site/a?x=y"]
    local = cli.probe_args(args)
    assert "--image=" + cli.CURL in local and "--image-pull-policy=Never" in local
    assert local[-2:] == args[-2:]
    for flag in ("--dry-run=client", "--image-pull-policy=Always"):
        assert cli.probe_args(args[:2] + [flag] + args[2:]) == args[:2] + [flag] + args[2:]
    assert cli.probe_args(["run", "app", "--image=faulty"]) == ["run", "app", "--image=faulty"]


def test_log_retries(monkeypatch):
    failed = Mock(returncode=1, stdout=b"", stderr=b"unable to retrieve container logs")
    success = Mock(returncode=0, stdout=b"ok", stderr=b"")
    run = Mock(side_effect=[failed, success, failed, failed, failed])
    monkeypatch.setattr(cli.subprocess, "run", run)
    monkeypatch.setattr(cli.time, "sleep", lambda _: None)
    assert cli.read_logs(["logs", "app", "--previous"]) is success
    assert cli.read_logs(["logs", "app"]) is failed
    assert run.call_count == 5


def test_kubelet_error_inside_successful_http_response(monkeypatch):
    lost = Mock(returncode=0, stdout=b"unable to retrieve container logs for containerd://abcdef", stderr=b"")
    run = Mock(return_value=lost)
    monkeypatch.setattr(cli.subprocess, "run", run)
    monkeypatch.setattr(cli.time, "sleep", lambda _: None)
    result = cli.read_logs(["logs", "app", "--previous"])
    assert run.call_count == 3 and result.returncode == 1
    assert not result.stdout and b"unable to retrieve" in result.stderr


def test_attached_busybox_and_explicit_curl_command():
    for image, cmd in (("busybox:1.36", "wget"), (cli.CURL, "curl")):
        args = ["run", "probe", "--image", image, "--command", "--", cmd, "http://site/"]
        result = cli.probe_args(args[:2] + ["-i"] + args[2:])
        assert result.count("--command") == 1 and "/entrypoint.sh" not in result
        assert result[-2:] == args[-2:] and 'sleep 1; exec "$@"' in result
