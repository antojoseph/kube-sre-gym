"""Two faults at once, where the first hides the second: repairing only the first uncovers a new symptom.

Some alerts are worded exactly like those in false_alarms.py, so that the page alone never tells the two apart."""

import json

from ..cluster import kubectl
from ..fault import Fault, kind, releases
from ..world import BUSYBOX, PYTHON, change_password, container
from .releases import does_its_job


def set_env(manifest, name, **value):
    """Give one environment variable another value=... or valueFrom=..."""
    entry = next(e for e in container(manifest)["env"] if e["name"] == name)
    entry.clear()
    entry.update(name=name, **value)


def patch_container(app, **changes) -> str:
    body = {"spec": {"template": {"spec": {"containers": [{"name": app.name, **changes}]}}}}
    return f"kubectl patch deployment/{app.name} -n {app.namespace} -p '{json.dumps(body)}'"


def nodes_take_pods(cluster, world):
    if any(n["spec"].get("unschedulable") for n in json.loads(kubectl("get nodes -o json"))["items"]):
        return "no node accepts new pods"


# Pairs for training and testing

def image_then_address(world, rng):
    """The api's image cannot be pulled; the same release points it at a database or cache that does not exist."""
    app, db, cache, ns = world.app("api"), world.app("db"), world.app("cache"), world.namespaces[0]
    tags = rng.sample(["python:3.11-slm", "python:3.11-slim-bokworm", "python:3.11.slim", "python:3.11-slim-v2"], 2)
    name, good, wrong = rng.choice([
        ("DB_HOST", db.name, [f"{db.name}-primary", f"{db.name}-rw", f"{ns}-postgresql", f"{ns}-pg"]),
        ("CACHE_URL", f"redis://{cache.name}:6379",
         [f"redis://{host}:6379" for host in (f"{cache.name}-master", f"{ns}-valkey", f"{cache.name}-0")])])

    def release(tag, value):
        def edit(manifest):
            container(manifest)["image"] = tag
            set_env(manifest, name, value=value)
        return edit

    actions, undo_works = releases(world, app, rng, [release(t, v) for t, v in zip(tags, rng.sample(wrong, 2))])
    return Fault(
        alert=rng.choice([
            f"CRITICAL [{ns}] {app.name}: rollout is not progressing, new pods never become ready",
            f"CRITICAL [{ns}] {app.name}: ImagePullBackOff on a new pod",
            f"WARNING [{ns}] {app.name}: new version cannot start, image pull errors",
        ]),
        root_cause=f"A release of {app.name} has two mistakes: an image tag that does not exist and, hidden behind it, "
                   f"a {name} that points at a host that does not exist",
        fix=f"Set the {app.name} image back to {PYTHON} and {name} back to {good}",
        actions=actions, undo_works=undo_works, target=app.name, evidence="ErrImagePull|ImagePullBackOff",
        known_fix=[f"kubectl set image deployment/{app.name} -n {ns} {app.name}={PYTHON}",
                   f"kubectl set env deployment/{app.name} -n {ns} {name}={good}"],
    )


def database_then_settings(world, rng):
    """The database is scaled to zero, so the worker's new release waits for it and has not yet looked for its settings."""
    app, db, ns = world.app("worker"), world.app("db"), world.namespaces[0]
    wrong = rng.sample([f"{app.name}-settings", f"{ns}-settings-v2", f"{ns}-worker-settings", f"{ns}-setting"], 2)
    actions, _ = releases(world, app, rng, [lambda m, v=v: set_env(m, "SETTINGS_CONFIGMAP", value=v) for v in wrong])
    return Fault(
        alert=rng.choice([
            f"CRITICAL [{ns}] {ns}-*: requests fail and background processing has stopped",
            f"CRITICAL [{ns}] {world.app('edge').name}: burst of HTTP 502 responses",
            f"CRITICAL [{ns}] {app.name}: container restarted, database {db.name} unreachable",
        ]),
        root_cause=f"The database {db.name} is scaled to zero. Hidden behind that, the last releases of {app.name} read their "
                   f"settings from a ConfigMap that does not exist",
        fix=f"Scale {db.name} back to 1 and let {app.name} read the ConfigMap {ns}-settings again",
        actions=[f"scale statefulset/{db.name} -n {ns} --replicas=0", *actions],
        target=app.name, evidence=rf"{app.name}-\S+ +0/1 +Init:0/1",
        known_fix=[f"kubectl scale statefulset/{db.name} -n {ns} --replicas=1",
                   f"kubectl set env deployment/{app.name} -n {ns} SETTINGS_CONFIGMAP={ns}-settings"],
    )


def quota_then_memory(world, rng):
    """A quota is lower than the number of pods, so an app cannot come back; its new release has far too little memory."""
    app, ns = world.app(rng.choice(["edge", "api", "worker"])), world.namespaces[0]
    replicas = {o["metadata"]["name"]: o["spec"]["replicas"] for o in world.objects
                if o["kind"] in ("Deployment", "StatefulSet") and o["metadata"]["namespace"] == ns}
    quota = rng.choice([f"{ns}-quota", "compute-quota", "team-limits", f"{ns}-budget"])
    good, total = container(world.workload(app))["resources"]["limits"]["memory"], sum(replicas.values())

    def limit(value):
        def edit(manifest):
            resources = container(manifest)["resources"]
            resources["limits"]["memory"] = resources["requests"]["memory"] = value
        return edit

    actions, _ = releases(world, app, rng, [limit(v) for v in rng.sample(["4Mi", "5Mi", "6Mi"], 2)])
    return Fault(
        alert=rng.choice([
            f"CRITICAL [{ns}] {app.name}: 0 pods are running",
            f"CRITICAL [{ns}] {app.name}: no replicas available",
        ]),
        root_cause=f"The ResourceQuota {quota} allows fewer pods than the namespace needs, so {app.name} cannot get its pods back. "
                   f"Hidden behind that, its new release has a memory limit of a few Mi and is OOMKilled",
        fix=f"Raise or remove the quota {quota} so that at least {total + 1} pods fit, and raise the {app.name} memory limit to about {good}",
        actions=[[{"apiVersion": "v1", "kind": "ResourceQuota", "metadata": {"name": quota, "namespace": ns},
                   "spec": {"hard": {"pods": str(total - replicas[app.name])}}}],
                 *actions, f"delete pod -n {ns} -l app={app.name}"],
        target=app.name, evidence="exceeded quota",
        known_fix=[f"kubectl patch resourcequota/{quota} -n {ns} -p '{{\"spec\":{{\"hard\":{{\"pods\":\"{total + 5}\"}}}}}}'",
                   f"kubectl set resources deployment/{app.name} -n {ns} --limits=memory={good} --requests=memory=32Mi"],
    )


def secret_key_then_user(world, rng):
    """A release reads a key that the Secret does not have, and logs in as a user that the database does not have."""
    app, ns = world.app(rng.choice(["api", "worker"])), world.namespaces[0]
    secret, user = f"{ns}-db-credentials", f"{ns}_app"
    keys, users = rng.sample(["db-password", "DB_PASSWORD", "pass", "passwd"], 2), rng.sample([ns, f"{ns}_rw", f"{ns}_svc", f"{ns}-app"], 2)

    def release(key, name):
        def edit(manifest):
            set_env(manifest, "DB_PASSWORD", valueFrom={"secretKeyRef": {"name": secret, "key": key}})
            set_env(manifest, "DB_USER", value=name)
        return edit

    actions, undo_works = releases(world, app, rng, [release(k, u) for k, u in zip(keys, users)])
    return Fault(
        alert=rng.choice([
            f"WARNING [{ns}] {app.name}: a new pod does not start",
            f"CRITICAL [{ns}] {app.name}: rollout is not finishing, a new pod is not ready",
        ]),
        root_cause=f"A release of {app.name} has two mistakes: it reads its database password from a key that {secret} does not have "
                   f"and, hidden behind that, it logs in as a user that does not exist",
        fix=f"Let {app.name} read the key password of {secret} and set DB_USER back to {user}",
        actions=actions, undo_works=undo_works, target=app.name, evidence="CreateContainerConfigError",
        known_fix=[patch_container(app, env=[{"name": "DB_PASSWORD", "valueFrom": {"secretKeyRef": {"name": secret, "key": "password"}}}]),
                   f"kubectl set env deployment/{app.name} -n {ns} DB_USER={user}"],
    )


def probe_then_upstream(world, rng):
    """New edge pods fail their readiness check, so nobody has noticed yet that they call the wrong address."""
    app, api, ns = world.app("edge"), world.app("api"), world.namespaces[0]
    good = {"path": "/ready", "port": app.port}
    probes = rng.sample([{"path": rng.choice(["/readyz", "/health/ready", "/status"]), "port": app.port},
                         {"path": "/ready", "port": rng.choice([p for p in (8000, 8080, 8888, 9000) if p != app.port])}], 2)
    hosts = [f"{api.name}:{api.port}", f"{api.name}-v2", f"{api.name}.{ns}-prod", f"{ns}-internal"]
    urls = [f"http://{host}/" for host in rng.sample(hosts, 2)]

    def release(probe, url):
        def edit(manifest):
            container(manifest)["readinessProbe"]["httpGet"] = probe
            set_env(manifest, "UPSTREAM_URL", value=url)
        return edit

    actions, undo_works = releases(world, app, rng, [release(p, u) for p, u in zip(probes, urls)])
    wrong_port = next(p["port"] for p in probes if p["port"] != app.port)
    return Fault(
        alert=rng.choice([
            f"WARNING [{ns}] {app.name}: a pod is running but does not become ready",
            f"CRITICAL [{ns}] {app.name}: rollout is stuck, the new version receives no traffic",
        ]),
        root_cause=f"A release of {app.name} has two mistakes: its readiness probe asks for the wrong path or port and, hidden behind "
                   f"that, UPSTREAM_URL has a wrong address for {api.name}",
        fix=f"Set the {app.name} readiness probe back to /ready on port {app.port} and UPSTREAM_URL back to http://{api.name}/",
        actions=actions, undo_works=undo_works, target=app.name, check=does_its_job(app),
        evidence=rf"Readiness probe failed: (HTTP probe failed with statuscode: 404|Get \S+:{wrong_port}/)",
        known_fix=[patch_container(app, readinessProbe={"httpGet": good}),
                   f"kubectl set env deployment/{app.name} -n {ns} UPSTREAM_URL=http://{api.name}/"],
    )


# Pairs for testing only

def cordon_then_password(world, rng):
    """The node was drained and never opened again; meanwhile the database password changed, and the api still has the old one."""
    api, worker, db, ns = world.app("api"), world.app("worker"), world.app("db"), world.namespaces[0]
    secret = world.get("Secret", f"{ns}-db-credentials")
    secret["stringData"]["password"] = password = "".join(rng.choices("abcdefghjkmnpqrstuvwxyz23456789", k=20))
    return Fault(
        alert=rng.choice([
            f"CRITICAL [{ns}] {db.name}: 0 of 1 replicas ready",
            f"CRITICAL [{ns}] {world.app('edge').name}: error rate 100%, all requests answer 502",
        ]),
        root_cause=f"The node is cordoned, so {db.name} cannot be scheduled. Hidden behind that, the password was changed in the "
                   f"database and in {ns}-db-credentials, while the running {api.name} pods still have the old one",
        fix=f"Uncordon the node, then restart {api.name} so that it reads the new password",
        actions=["cordon -l kubernetes.io/os=linux", change_password(world, password), f"delete pod {db.name}-0 -n {ns}", [secret]],
        evidence="node.s. were unschedulable", check=nodes_take_pods,
        known_fix=["kubectl uncordon -l kubernetes.io/os=linux",
                   f"kubectl rollout status statefulset/{db.name} -n {ns} --timeout=60s; "
                   f"kubectl rollout restart deployment/{api.name} deployment/{worker.name} -n {ns}"],
    )


def configmap_then_port(world, rng):
    """A release takes its settings from a ConfigMap that was never created, and listens on another port than its checks use."""
    app, ns = world.app(rng.choice(["edge", "api"])), world.namespaces[0]
    maps = rng.sample([f"{ns}-config-v2", f"{app.name}-config", f"{ns}-common", f"{ns}-env"], 2)
    ports = rng.sample([p for p in (8000, 8080, 8888, 9000, 9090) if p != app.port], 2)

    def release(name, port):
        def edit(manifest):
            container(manifest)["envFrom"] = [{"configMapRef": {"name": name}}]
            set_env(manifest, "PORT", value=str(port))
        return edit

    actions, undo_works = releases(world, app, rng, [release(m, p) for m, p in zip(maps, ports)])
    return Fault(
        alert=rng.choice([
            f"WARNING [{ns}] {app.name}: new version is not coming up, 1 pod is not ready",
            f"CRITICAL [{ns}] {app.name}: rollout is making no progress",
        ]),
        root_cause=f"A release of {app.name} has two mistakes: it uses a ConfigMap that does not exist and, hidden behind that, "
                   f"PORT differs from the port that its probes and its service use, {app.port}",
        fix=f"Let {app.name} use the ConfigMap {ns}-config and set PORT back to {app.port}",
        actions=actions, undo_works=undo_works, target=app.name, evidence="CreateContainerConfigError",
        known_fix=[patch_container(app, envFrom=[{"configMapRef": {"name": f"{ns}-config"}}]),
                   f"kubectl set env deployment/{app.name} -n {ns} PORT={app.port}"],
    )


def account_then_init_image(world, rng):
    """A worker release names a service account that does not exist, so no pod is created that would show its bad init image."""
    app, ns = world.app("worker"), world.namespaces[0]
    accounts = rng.sample([f"{app.name}-sa", f"{ns}-runner", f"{ns}-jobs", f"{app.name}-prod"], 2)
    images = rng.sample(["busybox:1.36-slim", "busybox:1.36.x", "busybox:v1.36", "busybox:1.36-stable"], 2)

    def release(account, image):
        def edit(manifest):
            pod = manifest["spec"]["template"]["spec"]
            pod["serviceAccountName"], pod["initContainers"][0]["image"] = account, image
        return edit

    actions, undo_works = releases(world, app, rng, [release(a, i) for a, i in zip(accounts, images)])
    patch = {"spec": {"template": {"spec": {"serviceAccountName": app.name, "serviceAccount": app.name}}}}
    return Fault(
        alert=rng.choice([
            f"CRITICAL [{ns}] {app.name}: the new version has 0 pods",
            f"WARNING [{ns}] {app.name}: deployment is out of date, 0 of 1 replicas updated",
        ]),
        root_cause=f"A release of {app.name} has two mistakes: its service account does not exist and, hidden behind that, the image of "
                   f"its init container does not exist",
        fix=f"Let {app.name} use the service account {app.name} and set the init container image back to {BUSYBOX}",
        actions=actions, undo_works=undo_works, target=app.name,
        evidence="error looking up service account",
        known_fix=[f"kubectl patch deployment/{app.name} -n {ns} -p '{json.dumps(patch)}'",
                   f"kubectl set image deployment/{app.name} -n {ns} wait-for-db={BUSYBOX}"],
    )


PAIRS = [image_then_address, database_then_settings, quota_then_memory, secret_key_then_user, probe_then_upstream]
UNSEEN_PAIRS = [cordon_then_password, configmap_then_port, account_then_init_image]


@kind("hidden_second")
def hidden_second(world, rng):
    return rng.choice(PAIRS)(world, rng)


@kind("hidden_second_unseen", held_out=True)
def hidden_second_unseen(world, rng):
    return rng.choice(UNSEEN_PAIRS)(world, rng)
