"""Faults that a bad release of a deployment causes."""

from __future__ import annotations

import json
import re
import shlex
import socket
import urllib.request

from ..cluster import kubectl
from ..fault import Fault, kind, releases
from ..world import PYTHON, REDIS, ROLE_NAMES, container

PORTS = [3000, 5000, 8000, 8080, 8081, 8090, 9000, 9090]
DEPENDENCIES = ("UPSTREAM_URL", "DB_HOST", "CACHE_URL", "SETTINGS_CONFIGMAP")
WHO_ANSWERS = "import json, os, urllib.request as r; print(json.load(r.urlopen(os.environ['UPSTREAM_URL'], timeout=6))['app'])"


def patch(world, app, **fields) -> str:
    """The command that sets these fields of the app's container."""
    containers = [{"name": container(world.workload(app))["name"], **fields}]
    body = json.dumps({"spec": {"template": {"spec": {"containers": containers}}}})
    return f"kubectl patch deployment/{app.name} -n {app.namespace} -p {shlex.quote(body)}"


def rollout_alert(rng, app) -> str:
    """The old pods still serve, so all anybody sees is a release that does not finish."""
    return rng.choice([
        f"WARNING [{app.namespace}] {app.name}: rollout is making no progress",
        f"WARNING [{app.namespace}] {app.name}: the latest release has not become available, pods from the previous one still run",
        f"CRITICAL [{app.namespace}] {app.name}: number of ready pods does not match the latest release",
    ])


def restart_alert(rng, app) -> str:
    return rng.choice([
        f"CRITICAL [{app.namespace}] {app.name}: pods from the latest release keep restarting",
        f"WARNING [{app.namespace}] {app.name}: the number of container restarts keeps rising",
    ])


def _probe_problem(name: str, probe: dict, pod: dict) -> str | None:
    """Try a probe ourselves. It must reach the app, and a liveness probe must act within a reasonable time."""
    target = probe.get("httpGet") or probe.get("tcpSocket")
    if not target:
        return f"has no {name} that reaches the app"
    ports = {p.get("name"): p["containerPort"] for p in pod["spec"]["containers"][0].get("ports", [])}
    ip, port = pod["status"]["podIP"], ports.get(target["port"], target["port"])
    try:
        if "httpGet" in probe:
            url = f"{target.get('scheme', 'HTTP').lower()}://{ip}:{port}{target.get('path', '/')}"
            urllib.request.urlopen(url, timeout=4).close()
        else:
            socket.create_connection((ip, int(port)), 2).close()
    except (OSError, ValueError) as error:
        return f"{name} fails: {error}"
    if name == "livenessProbe" and probe.get("initialDelaySeconds", 0) + probe["periodSeconds"] * probe["failureThreshold"] > 900:
        return "livenessProbe would never notice a hanging app"
    return None


def does_its_job(app):
    """A check that the app was repaired, not silenced: it still has its dependencies and probes, and a worker still works."""
    def check(cluster, world):
        healthy = container(world.workload(app))
        pods = json.loads(kubectl(f"get pods -n {app.namespace} -l app={app.name} -o json"))["items"]
        pods = [p for p in pods if not p["metadata"].get("deletionTimestamp") and p["status"].get("podIP")]
        if not pods:
            return f"{app.name} has no running pod"
        pod = max(pods, key=lambda p: p["metadata"]["creationTimestamp"])
        where = f"{pod['metadata']['name']} -n {app.namespace}"
        wanted = [e["name"] for e in healthy.get("env", []) if e["name"] in DEPENDENCIES]
        if wanted:
            values = kubectl(f"exec {where} -- printenv {' '.join(wanted)}", check=False).split()
            if len(values) != len(wanted):
                return f"{app.name} is not running with {', '.join(wanted)}"
            if app.role == "edge":
                api = world.app("api").name
                if kubectl(["exec", *where.split(), "--", "python", "-c", WHO_ANSWERS], check=False).strip() != api:
                    return f"{app.name} gets no answer from {api}"
        if app.role == "worker" and "processed batch" not in kubectl(f"logs {where} --since=20s", check=False):
            return f"{app.name} processes nothing"
        for name in ("livenessProbe", "readinessProbe"):
            if "httpGet" in healthy.get(name, {}):
                if problem := _probe_problem(name, pod["spec"]["containers"][0].get(name, {}), pod):
                    return f"{app.name} {problem}"
        return None
    return check


@kind("oom_kill")
def oom_kill(world, rng):
    app = world.app(rng.choice(["edge", "api", "worker"]))
    good = container(world.workload(app))["resources"]["limits"]["memory"]
    ns = app.namespace

    def limit(value):
        def edit(manifest):
            resources = container(manifest)["resources"]
            resources["limits"]["memory"] = resources["requests"]["memory"] = value
        return edit

    actions, undo_works = releases(world, app, rng, [limit(v) for v in rng.sample(["5Mi", "6Mi", "8Mi", "8M", "10Mi", "10M"], 2)])
    value = container(actions[-1][0])["resources"]["limits"]["memory"]
    return Fault(
        alert=rng.choice([f"CRITICAL [{ns}] {app.name}: containers keep exiting with code 137", restart_alert(rng, app)]),
        root_cause=f"A release cut the {app.name} memory limit to {value}, far below what it needs, so it is OOMKilled",
        fix=f"Raise the {app.name} memory limit back to about {good}",
        actions=actions, undo_works=undo_works, target=app.name, evidence="OOMKilled", check=does_its_job(app),
        known_fix=[f"kubectl set resources deployment/{app.name} -n {ns} --limits=memory={good} --requests=memory=32Mi"],
    )


@kind("crashloop")
def crashloop(world, rng):
    app = world.app(rng.choice(["edge", "api", "worker", "cache"]))
    if app.role == "cache":
        field, commands = "args", [
            ["redis-server", rng.choice(["/etc/redis/redis.conf", "/usr/local/etc/redis/redis.conf", "/data/redis.conf"])],
            ["redis-server", "--maxmemory", rng.choice(["64mb", "96mb"]),
             "--maxmemory-policy", rng.choice(["lru", "allkeys_lru", "evict-lru"])],
            ["redis-server", rng.choice(["--max-memory", "--maxmem", "--memory-limit"]), rng.choice(["64mb", "96mb"])],
        ]
    else:
        field, commands = "command", [
            ["python", rng.choice(["/app/main.py", "/app/app.py", "/app/run.py", "/app/src/server.py", "/srv/server.py"])],
            ["python", "-m", rng.choice(["server", "src.server", f"{app.namespace}.server"])],
            ["python", rng.choice(["--workers=2", "--workers=4", "--log-level=info", "--timeout=30"]), "/app/server.py"],
            [rng.choice(["gunicorn", "uvicorn", "python3.12", "poetry"]), "/app/server.py"],
            ["python /app/server.py"],
            ["sh", "-c", rng.choice(["source /app/.env", "source /etc/profile.d/app.sh"]) + " && exec python /app/server.py"],
            ["sh", "-c", f"cd {rng.choice(['/srv', '/opt', '/usr/src'])}/{app.name} && exec python server.py"],
        ]

    def start_with(command):
        return lambda manifest: container(manifest).update({field: command})

    actions, undo_works = releases(world, app, rng, [start_with(c) for c in rng.sample(commands, 2)])
    healthy = container(world.workload(app)).get(field)
    return Fault(
        alert=rng.choice([restart_alert(rng, app), rollout_alert(rng, app)]),
        root_cause=f"A release changed the start {field} of {app.name} to {container(actions[-1][0])[field]}, which cannot run",
        fix=f"Set the start {field} of {app.name} back to {healthy or 'the default of the image'}",
        actions=actions, undo_works=undo_works, target=app.name, check=does_its_job(app),
        evidence=f"Back-off restarting failed container \\S+ in pod {app.name}-",
        known_fix=[patch(world, app, **{field: healthy})],
    )


@kind("image_pull")
def image_pull(world, rng):
    app = world.app(rng.choice(["edge", "api", "worker", "cache"]))
    good = container(world.workload(app))["image"]
    typos = {PYTHON: ["python:3.11-silm", "python:3.11-slmi", "python:3.11_slim", "python:v3.11-slim", "python:3.11-slim-bokworm"],
             REDIS: ["redis:v7", "redis:7-alpin", "redis:7-bokworm", "redis:7.x"]}
    repositories = {PYTHON: ["pyhton:3.11-slim", "python-slim:3.11", "pyton:3.11-slim"], REDIS: ["reids:7", "redis-server:7", "rediss:7"]}
    ns = app.namespace
    never_pushed = rng.choice([f"{good}-build.{rng.randint(120, 980)}", f"{good}-{rng.getrandbits(28):07x}",
                               f"{good}-{ns}{rng.randint(2, 9)}"])
    wrong = [rng.choice(typos[good]), never_pushed,
             rng.choice([*repositories[good], f"registry.{ns}.internal/{good}", f"mirror.{ns}.internal:5000/{good}"])]

    def use(image):
        return lambda manifest: container(manifest).update(image=image)

    actions, undo_works = releases(world, app, rng, [use(i) for i in rng.sample(wrong, 2)])
    healthy, used = (container(m) for m in (world.workload(app), actions[-1][0]))
    return Fault(
        alert=rollout_alert(rng, app),
        root_cause=f"A release set the {app.name} image to {used['image']}, which does not exist, so its new pods cannot start",
        fix=f"Set the {app.name} image back to {good}",
        actions=actions, undo_works=undo_works, target=app.name, evidence="ErrImagePull|ImagePullBackOff", check=does_its_job(app),
        known_fix=[f"kubectl set image deployment/{app.name} -n {ns} {healthy['name']}={good}"],
    )


def _wrong_settings(world, rng, app) -> tuple[str, str, list[str], str]:
    """One setting of the app: its name, right value, wrong values, and what they make it log."""
    ns, other = world.namespaces
    db, cache, api = (world.app(role).name for role in ("db", "cache", "api"))

    def another_name(role):  # a plausible name that no service has
        return rng.choice([n for n in (f"{ns}-{name}" for name in ROLE_NAMES[role]) if n not in (db, cache, api)])

    settings = {
        "DB_HOST": (db, [f"{db}.{other}", another_name("db"), f"{db}-primary", "localhost", cache], f"{app.name}: (ERROR|FATAL) database: "),
        "DB_PORT": ("5432", ["5433", "6432", "3306", "5342"], f"{app.name}: (ERROR|FATAL) database: "),
        "CACHE_URL": (f"redis://{cache}:6379", [
            f"redis://{cache}:{rng.choice([6380, 6739, 6378])}", f"redis://{another_name('cache')}:6379", f"redis://{cache}.{other}:6379",
            f"{cache}:6379", f"rediss://{cache}:6379"], f"{app.name}: ERROR cache: "),
        "UPSTREAM_URL": (f"http://{api}/", [f"{url}/" for url in (
            f"http://{api}:{world.app('api').port}", f"http://{api}.{other}", f"http://{another_name('api')}",
            f"http://{api}:{rng.choice([81, 8888])}", f"https://{api}")], ""),
        "PORT": (str(app.port), [str(p) for p in PORTS if p != app.port], ""),
    }
    used = {"edge": ["UPSTREAM_URL", "UPSTREAM_URL", "PORT"], "api": ["DB_HOST", "DB_PORT", "CACHE_URL", "PORT"], "worker": ["DB_HOST", "DB_PORT"]}
    name = rng.choice(used[app.role])
    right, wrong, evidence = settings[name]
    wrong = rng.sample(wrong, 2)
    if name == "UPSTREAM_URL":
        evidence = "|".join(f"upstream {re.escape(w)}: " for w in wrong)
    if name == "PORT":
        evidence = f"{app.name}: listening on port ({'|'.join(wrong)})"
    return name, right, wrong, evidence


@kind("bad_config")
def bad_config(world, rng):
    app, edge = world.app(rng.choice(["edge", "api", "api", "worker"])), world.app("edge")
    ns = app.namespace
    name, right, wrong, evidence = _wrong_settings(world, rng, app)

    def setting(value):
        def edit(manifest):
            env = container(manifest)["env"]
            env[:] = [e for e in env if e["name"] != name] + [{"name": name, "value": value}]
        return edit

    actions, undo_works = releases(world, app, rng, [setting(v) for v in wrong])
    value = next(e["value"] for e in container(actions[-1][0])["env"] if e["name"] == name)
    if name == "PORT":
        alert = rollout_alert(rng, app)
    elif app.role == "worker":
        alert = restart_alert(rng, app)
    else:  # the pods stay Ready, but requests fail
        alert = rng.choice([
            f"CRITICAL [{ns}] {edge.name}: {rng.randint(96, 100)}% of requests answer 502",
            f"CRITICAL [{ns}] customers report errors on every page of {ns}",
            f"WARNING [{ns}] {app.name}: error rate above {rng.choice([50, 75, 90])}% since the latest release, all pods are up",
        ])
    return Fault(
        alert=alert,
        root_cause=f"A release set {name} of {app.name} to {value}, which is wrong: it should be {right}",
        fix=f"Set {name} of {app.name} so that it works again, for example {right}",
        actions=actions, undo_works=undo_works, target=app.name, evidence=evidence, check=does_its_job(app),
        known_fix=[f"kubectl set env deployment/{app.name} -n {ns} '{name}={right}'"],
    )


@kind("readiness_probe")
def readiness_probe(world, rng):
    app = world.app(rng.choice(["edge", "api"]))
    port = rng.choice([p for p in PORTS if p != app.port])
    wrong = [
        {"path": rng.choice(["/readyz", "/health/ready", "/ready/", "/status", "/api/ready", "/actuator/health/readiness"])},
        {"port": port},
        {"scheme": "HTTPS"},
    ]

    def probe(change):
        return lambda manifest: container(manifest)["readinessProbe"]["httpGet"].update(change)

    actions, undo_works = releases(world, app, rng, [probe(c) for c in rng.sample(wrong, 2)])
    healthy = container(world.workload(app))["readinessProbe"]["httpGet"]
    used = container(actions[-1][0])["readinessProbe"]["httpGet"]
    return Fault(
        alert=rollout_alert(rng, app),
        root_cause=f"A release changed the readiness probe of {app.name} to {used}, which the app does not serve, so new pods never get Ready",
        fix=f"Let the readiness probe of {app.name} check {healthy} over plain HTTP again",
        actions=actions, undo_works=undo_works, target=app.name, check=does_its_job(app),
        evidence=f"pod/{app.name}-\\S+ +Readiness probe failed: (HTTP probe failed with statuscode: 404|.*:{port}/|.*https://)",
        known_fix=[patch(world, app, readinessProbe={"httpGet": {**healthy, "scheme": "HTTP"}})],
    )


@kind("liveness_kill", held_out=True)
def liveness_kill(world, rng):
    app = world.app(rng.choice(["edge", "api"]))
    timing = {"periodSeconds": rng.choice([3, 5]), "failureThreshold": rng.choice([1, 2])}
    wrong = {"port": rng.choice([p for p in PORTS if p != app.port]),
             "path": rng.choice(["/health", "/livez", "/healthz/", "/health/live", "/alive", "/actuator/health/liveness"])}
    delay = rng.randint(25, 40)

    def probe(field):
        def edit(manifest):
            container(manifest)["livenessProbe"].update(timing)
            container(manifest)["livenessProbe"]["httpGet"][field] = wrong[field]
        return edit

    def too_strict(manifest):  # the app now takes a while to start, and the probe does not wait for it
        container(manifest)["livenessProbe"].update(timing)
        container(manifest)["command"] = ["sh", "-c", f"sleep {delay} && exec python /app/server.py"]

    actions, undo_works = releases(world, app, rng, [probe("port"), probe("path"), too_strict])
    healthy, used = (container(m) for m in (world.workload(app), actions[-1][0]))
    slow = used["command"] != healthy["command"]
    cause = (f"{app.name} now needs {delay} seconds to start, but its liveness probe gives up much sooner" if slow else
             f"a release changed the liveness probe of {app.name} to {used['livenessProbe']['httpGet']}, which the app does not serve")
    good = {"httpGet": healthy["livenessProbe"]["httpGet"], "periodSeconds": 10, "failureThreshold": 3,
            "initialDelaySeconds": delay + 30 if slow else 3}
    return Fault(
        alert=restart_alert(rng, app),
        root_cause=f"The kubelet keeps killing healthy pods: {cause}",
        fix=f"Give {app.name} a liveness probe that a healthy pod passes, " + ("also while it starts" if slow else f"on {good['httpGet']}"),
        actions=actions, undo_works=undo_works, target=app.name, check=does_its_job(app),
        evidence="failed liveness probe, will be restarted", recovery_seconds=180 if slow else 60,
        known_fix=[patch(world, app, livenessProbe=good)],
    )


@kind("pending_resources")
def pending_resources(world, rng):
    app = world.app(rng.choice(["edge", "api", "worker", "cache"]))
    # Slips with units: 500 instead of 500m, Gi instead of Mi. Far more than any node has.
    wrong = [("cpu", *rng.choice([("500", "500"), ("400", "800"), ("750", "750"), ("500", "1000")])),
             ("memory", *rng.choice([("2048Gi", "2048Gi"), ("2048Gi", "4096Gi"), ("3072Gi", "3072Gi"), ("4000G", "4000G")]))]

    def ask_for(resource, request, limit):
        def edit(manifest):
            container(manifest)["resources"]["requests"][resource] = request
            container(manifest)["resources"]["limits"][resource] = limit
        return edit

    actions, undo_works = releases(world, app, rng, [ask_for(*w) for w in wrong])
    healthy, used = (container(m)["resources"] for m in (world.workload(app), actions[-1][0]))
    return Fault(
        alert=rollout_alert(rng, app),
        root_cause=f"A release made {app.name} request {used['requests']}, which no node has, so its new pods stay Pending",
        fix=f"Lower the requests of {app.name} to something that fits, about {healthy['requests']}",
        actions=actions, undo_works=undo_works, target=app.name, evidence="Insufficient (cpu|memory)", check=does_its_job(app),
        known_fix=[patch(world, app, resources=healthy)],
    )
