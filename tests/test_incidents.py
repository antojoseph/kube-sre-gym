"""Checks of the generated incidents that need no cluster. incidents/run.py tests them on a real one."""

import json
import random
import re
import runpy
import sys
import threading
import types
import urllib.error
import urllib.request
from http.server import HTTPServer
from pathlib import Path

import pytest

from incidents.cluster import Cluster
from incidents.fault import HISTORIES, build, load_kinds, releases
from incidents.faults.releases import does_its_job
from incidents.run import names
from incidents.world import CHANGE_CAUSE, DOMAINS, container, make_world

TRAIN, TEST = names("train", 6), names("test", 6)


@pytest.mark.parametrize("name", TRAIN + TEST)
def test_incident_is_repeatable_and_complete(name):
    first, second = build(name), build(name)
    assert first.world.objects == second.world.objects
    assert (first.fault.alert, first.fault.actions, first.fault.known_fix) == (
        second.fault.alert, second.fault.actions, second.fault.known_fix)
    fault = first.fault
    assert fault.alert and fault.root_cause and fault.fix and fault.actions
    assert bool(fault.known_fix) != first.healthy
    re.compile(fault.evidence)
    assert not fault.undo_works or fault.target
    broken = json.dumps(fault.actions).lower()
    assert not re.search(r"broken|\bfault|inject|sabotage|chaos", broken), "the cluster would give the answer away"


def test_training_never_sees_the_held_out_kinds_or_businesses():
    kinds = load_kinds()
    held_out = {k.name for k in kinds.values() if k.held_out}
    assert held_out and not held_out & {n.split(":")[1] for n in TRAIN}
    assert held_out <= {n.split(":")[1] for n in TEST}
    with pytest.raises(ValueError):
        build(f"train:{min(held_out)}:0")
    assert not set(DOMAINS["train"]) & set(DOMAINS["test"])
    for name in TRAIN:
        assert set(build(name).world.namespaces) <= set(DOMAINS["train"])


@pytest.mark.parametrize("name", sorted({n.rpartition(":")[0] for n in TRAIN + TEST}))
def test_every_kind_varies(name):
    incidents = [build(f"{name}:{seed}") for seed in range(30)]
    assert len({i.fault.alert for i in incidents}) > 10
    # Without the names of the apps, there must still be several alerts
    plain = {re.sub(r"[\w.-]*(%s)[\w.-]*" % "|".join(i.world.namespaces), "X", i.fault.alert) for i in incidents}
    assert len(plain) >= 2


def test_undo_does_not_repair_most_releases():
    incidents = [build(f"train:{kind}:{seed}") for kind in {n.split(":")[1] for n in TRAIN} for seed in range(20)]
    released = [i for i in incidents if i.fault.target]
    share = sum(i.fault.undo_works for i in released) / len(released)
    assert released and share < 0.5, f"rollout undo repairs {share:.0%}"


@pytest.mark.parametrize("history", HISTORIES)
def test_release_histories(history):
    world = make_world(random.Random(1), "train")
    app = world.app("api")

    def set_image(tag):
        return lambda manifest: container(manifest).update(image=tag)

    actions, undo_works = releases(world, app, random.Random(2), [set_image("a"), set_image("b")], history)
    images = [container(manifest)["image"] for (manifest,) in actions]
    assert undo_works == (history == "clean")
    assert len(images) == (1 if history == "clean" else 2)
    assert set(images) <= {"a", "b"} and (len(set(images)) == 2) == (history == "both_bad")
    versions = [m["spec"]["template"]["metadata"]["labels"]["version"] for (m,) in actions]
    assert len(set(versions)) == len(versions), "each release must become its own revision"


def test_nothing_but_a_look_at_the_cluster_tells_false_alarms_apart():
    incidents = [i for i in map(build, names("train", 12)) if not i.healthy]
    jobs = [[outcome for _, outcome in i.world.jobs] for i in incidents]
    assert [] in jobs and ["Complete"] in jobs and ["Failed", "Complete"] in jobs
    noted = [any(CHANGE_CAUSE in o["metadata"].get("annotations", {}) for o in i.world.objects) for i in incidents]
    assert any(noted) and not all(noted)
    for alert in (build(name).fault.alert for name in TRAIN + TEST):
        assert not re.search(r"\d+ minutes|several minutes|\b\d\d:\d\d\b", alert), "the ages in the cluster would contradict it"


def test_old_jobs_could_reach_an_isolated_database():
    worlds = [build(f"test:network_policy:{seed}").world for seed in range(40)]
    isolated = [w for w in worlds if w.jobs and any(o["kind"] == "NetworkPolicy" for o in w.objects)]
    assert isolated
    for world in isolated:
        policies = [o["spec"] for o in world.objects if o["kind"] == "NetworkPolicy"]
        callers = next(p["ingress"][0]["from"] for p in policies if p["podSelector"].get("matchLabels") == {"app": world.app("db").name})
        labels = world.jobs[0][0]["spec"]["template"]["metadata"]["labels"]
        assert {"podSelector": {"matchLabels": labels}} in callers


def test_a_quota_that_is_large_enough_lets_every_pod_start():
    """Kubernetes refuses a pod, whatever the quota's size, if one of its containers does not say how much it needs."""
    world = make_world(random.Random(0), "test")
    for app in world.apps:
        pod = world.workload(app)["spec"]["template"]["spec"]
        for step in pod.get("initContainers", []) + pod["containers"]:
            assert {"cpu", "memory"} <= step["resources"]["requests"].keys() and "memory" in step["resources"]["limits"], step["name"]


def test_an_unused_copy_of_the_password_may_be_deleted():
    faults = [build(f"test:wrong_password:{seed}").fault for seed in range(10)]
    copies = [f for f in faults if "reads its own copy" in f.root_cause]
    assert copies
    for fault in faults:
        assert [name in fault.root_cause for _, name in fault.may_be_missing] == [True] * (fault in copies)


def test_an_app_that_still_refers_to_a_renamed_object_is_a_problem():
    world = make_world(random.Random(1), "test")
    live = {(o["kind"], o["metadata"].get("namespace"), o["metadata"]["name"]): o | {"data": o.get("data") or o.get("stringData", {})}
            for o in world.objects if o["kind"] in ("ConfigMap", "Secret")}
    apps = [(app, world.workload(app)) for app in world.apps]
    assert not any(Cluster._missing_references(workload, live) for _, workload in apps)
    ns = world.namespaces[0]
    del live["Secret", ns, f"{ns}-db-credentials"]
    broken = {app.role for app, workload in apps if Cluster._missing_references(workload, live)}
    assert broken == {"api", "worker", "db"}


def test_a_site_is_opened_on_the_port_its_visitors_know(monkeypatch):
    cluster, asked = Cluster(build("test:service_port:0")), {}
    services = json.loads(json.dumps([o for o in cluster.world.objects if o["kind"] == "Service"]))
    for service in services:
        service["spec"] |= {"type": "ClusterIP"}
        service["spec"]["ports"][0]["port"] = 8080
    monkeypatch.setattr(cluster, "_live", lambda _: services)
    monkeypatch.setattr(cluster, "_request", lambda service, port: asked.update({service["metadata"]["name"]: port}))
    monkeypatch.setattr("incidents.cluster.kubectl", lambda *_, **__: "")
    cluster.problems()
    assert asked == {a.name: 80 if a.role == "edge" else 8080 for a in cluster.world.apps if a.role in ("edge", "api")}


def test_a_site_that_is_closed_to_visitors_is_a_problem(monkeypatch):
    cluster, visitors = Cluster(build("test:network_policy:4")), []
    first, second = (a for a in cluster.world.apps if a.role == "edge")

    def kubectl(command, stdin=None, **_):
        if stdin:
            visitors.append(stdin)
        if "get nodes" in command:
            return '{"items": [{"metadata": {"name": "node"}}]}'
        return f"http://{first.name}.{first.namespace}/\n" if "logs" in command else ""

    monkeypatch.setattr("incidents.cluster.kubectl", kubectl)
    assert cluster._closed_sites() == [f"Service {second.namespace}/{second.name} cannot be opened by visitors"]
    assert visitors[0]["metadata"]["namespace"] not in cluster.world.namespaces, "the policies of the apps must not hold visitors back"


def test_a_claim_that_waits_for_its_deletion_is_a_problem(monkeypatch):
    cluster = Cluster(build("test:volume_stuck:9"))
    claim = {"kind": "PersistentVolumeClaim", "metadata": {"namespace": "telemetry", "name": "data-telemetry-store-0"}, "status": {"phase": "Bound"}}
    monkeypatch.setattr(cluster, "_live", lambda _: [claim])
    monkeypatch.setattr("incidents.cluster.kubectl", lambda *_, **__: "")
    assert not any("was deleted" in problem for problem in cluster.problems())
    claim["metadata"]["deletionTimestamp"] = "2026-12-26T22:00:00Z"
    assert any("data-telemetry-store-0 was deleted" in problem for problem in cluster.problems())


def test_a_database_that_was_set_up_again_has_lost_its_data(monkeypatch):
    cluster = Cluster(build("test:network_policy:0"))
    state = {"text": "pg_control version number:            1300\nDatabase system identifier:           7588\n"}
    monkeypatch.setattr("incidents.cluster.kubectl", lambda *_, **__: state["text"])
    cluster.databases = cluster._database_identifiers()
    assert cluster.databases and set(cluster.databases.values()) == {"7588"} and not cluster._lost_data()
    for text in ("Database system identifier:           7599\n", ""):  # an empty directory, or no database at all
        state["text"] = text
        assert len(cluster._lost_data()) == len(cluster.databases)


def test_the_app_only_reports_on_what_it_checked(monkeypatch, capsys):
    def refuse(**_):
        raise OSError("no database\n")

    monkeypatch.setattr("signal.signal", lambda *_: None)  # server.py must not change how the tests are stopped
    monkeypatch.setitem(sys.modules, "psycopg2", types.SimpleNamespace(connect=refuse))
    monkeypatch.setitem(sys.modules, "redis", types.ModuleType("redis"))
    for name, value in {"APP_NAME": "claims-api", "DB_HOST": "claims-db", "DB_USER": "claims_app", "DB_PASSWORD": "x"}.items():
        monkeypatch.setenv(name, value)
    app = runpy.run_path(str(Path(__file__).parents[1] / "incidents/server.py"))
    server = HTTPServer(("127.0.0.1", 0), app["Handler"])
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def get(path):
        try:
            answer = urllib.request.urlopen(f"http://127.0.0.1:{server.server_port}{path}", timeout=5)
        except urllib.error.HTTPError as error:
            answer = error
        return answer.status, answer.read().decode()

    assert get("/healthz") == get("/ready") == (200, "ok")
    assert get("/?page=2") == (502, '{"app": "claims-api", "ok": false, "error": "database: no database"}')
    assert get("/readyz")[0] == 404
    server.shutdown()
    logged = [line.split("claims-api: ")[1] for line in capsys.readouterr().out.splitlines()]
    assert logged == ["ERROR database: no database", "GET /?page=2 502", "GET /readyz 404"]


def test_a_site_must_get_its_pages_from_its_own_api(monkeypatch):
    world = make_world(random.Random(1), "test")
    edge, api = world.app("edge"), world.app("api")
    pod = {"metadata": {"name": "edge-1", "creationTimestamp": "2026-12-26T22:00:00Z"}, "status": {"podIP": "10.42.0.9"},
           "spec": {"containers": [container(world.workload(edge))]}}
    answers = {"name": api.name}

    def kubectl(command, **_):
        if "get" in command:
            return json.dumps({"items": [pod]})
        return "http://somewhere/\n" if "printenv" in command else answers["name"] + "\n"

    monkeypatch.setattr("incidents.faults.releases.kubectl", kubectl)
    monkeypatch.setattr("incidents.faults.releases._probe_problem", lambda *_: None)
    assert does_its_job(edge)(None, world) is None
    answers["name"] = "payroll-api"
    assert "gets no answer from" in does_its_job(edge)(None, world)
