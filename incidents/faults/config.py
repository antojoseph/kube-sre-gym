"""Faults in ConfigMaps and Secrets: missing or renamed ones, and passwords that no longer match."""

import json
import random

from ..cluster import kubectl
from ..fault import Fault, kind, releases
from ..world import World, change_password, container

LOGIN_WITHOUT_PASSWORD = """
import os, socket, struct
body = struct.pack("!I", 196608) + b"user\\0" + os.environ["DB_USER"].encode() + b"\\0\\0"
with socket.create_connection((os.environ["DB_HOST"], int(os.environ.get("DB_PORT", 5432))), 2) as s:
    s.sendall(struct.pack("!I", len(body) + 4) + body)
    print("accepted" if s.recv(9) == b"R" + struct.pack("!II", 8, 0) else "refused")  # 0: no password needed
"""


def _new_password(rng: random.Random) -> str:
    return "".join(rng.choices("abcdefghjkmnpqrstuvwxyz23456789", k=16))


def _copy_password(ns: str, source: str, key: str, target: str) -> str:
    """The command that copies a key of one Secret to the key password of another."""
    value = f"$(kubectl get secret {source} -n {ns} -o jsonpath='{{.data.{key}}}')"
    return f"kubectl patch secret {target} -n {ns} -p '{{\"data\":{{\"password\":\"'{value}'\"}}}}'"


def _delete_pods(ns: str, apps: list) -> list[str]:
    """Replace the pods as a node drain would: no new release, so there is nothing to undo."""
    return [f"delete pod -n {ns} -l app={a.name}" for a in apps]


def _alert(world: World, rng: random.Random, apps: list) -> str:
    ns, edge = world.namespaces[0], world.app("edge").name
    if all(a.role == "worker" for a in apps):
        return rng.choice([f"WARNING [{ns}] {apps[0].name}: no batches are being processed",
                           f"CRITICAL [{ns}] {apps[0].name}: the backlog keeps growing, nothing is being processed"])
    return rng.choice([f"CRITICAL [{ns}] {edge}: requests fail with 5xx errors",
                       f"CRITICAL [{ns}] customers get error pages from {edge}",
                       f"WARNING [{ns}] {edge}: availability is below the 99.5% objective"])


@kind("missing_config")
def missing_config(world, rng):
    ns = world.namespaces[0]
    config, secret = f"{ns}-config", f"{ns}-db-credentials"
    region = world.get("ConfigMap", config)["data"]["REGION"]

    def check(cluster, world):
        """The apps start without these settings too, so removing the reference or making up a value would hide the fault."""
        for app in (world.app(r) for r in ("edge", "api", "worker")):
            if (now := kubectl(f"exec -n {ns} deploy/{app.name} -c {app.name} -- printenv REGION", check=False).strip()) != region:
                return f"{app.name} runs with REGION={now!r} instead of {region!r}"

    if rng.random() < 0.5:  # a release refers to a name or key that does not exist
        app = world.app(rng.choice(["edge", "api", "worker"]))
        good, now = container(world.workload(app)), []

        def refer(part, name, key="password"):
            def edit(manifest):
                now.append(f"the key {key} in Secret {name}" if part == "secret" else f"ConfigMap {name}")
                body = container(manifest)
                if part == "config":
                    body["envFrom"][0]["configMapRef"]["name"] = name
                elif part == "code":
                    manifest["spec"]["template"]["spec"]["volumes"][0]["configMap"]["name"] = name
                else:
                    next(e for e in body["env"] if e["name"] == "DB_PASSWORD")["valueFrom"]["secretKeyRef"].update(name=name, key=key)
            return edit

        breaks = [refer("config", rng.choice([f"{app.name}-config", f"{ns}-common", f"{ns}-app-config", f"{ns}-env"])),
                  refer("code", rng.choice([f"{app.name}-runtime", "app-runtime-v2", f"{ns}-runtime", "runtime"]))]
        if app.role != "edge":
            breaks += [refer("secret", rng.choice([f"{ns}-db-creds", f"{ns}-postgres", f"{app.name}-db"])),
                       refer("secret", secret, rng.choice(["DB_PASSWORD", "db-password", "postgres-password", "pass"]))]
        actions, undo_works = releases(world, app, rng, rng.sample(breaks, 2))
        fixed = {"volumes": [{"name": "runtime", "configMap": {"name": "app-runtime"}}],
                 "containers": [{"name": app.name, "envFrom": good["envFrom"], "env": [e for e in good["env"] if "valueFrom" in e]}]}
        return Fault(
            alert=rng.choice([f"WARNING [{ns}] {app.name}: the rollout does not finish",
                              f"WARNING [{ns}] {app.name}: a pod of the latest release does not become ready"]),
            root_cause=f"The last release of {app.name} refers to {now[-1]}, which does not exist",
            fix=f"Make {app.name} refer to {config}, app-runtime and the key password in {secret} again",
            actions=actions, undo_works=undo_works, target=app.name, evidence="CreateContainerConfigError|MountVolume.SetUp failed",
            known_fix=[f"kubectl patch deployment {app.name} -n {ns} -p '{json.dumps({'spec': {'template': {'spec': fixed}}})}'"],
            check=check,
        )

    # The object was renamed, or its key was, and the pods that were replaced since then cannot start
    what = rng.choice(["config", "secret", "key"])
    objtype, old = ("ConfigMap", config) if what == "config" else ("Secret", secret)
    renamed, key = world.get(objtype, old), "password"
    if what == "key":
        key = rng.choice(["db-password", "postgres-password", "DB_PASSWORD", "POSTGRES_PASSWORD"])
        renamed["stringData"] = {key: renamed["stringData"]["password"]}
        now, moved = f"the key password in Secret {old} is now called {key}", ()
        fix = [_copy_password(ns, old, key, old)]
    else:
        new = rng.choice([f"{ns}-common-config", f"{ns}-app-config", f"{ns}-env"] if what == "config" else
                         [f"{ns}-postgres-credentials", f"{ns}-database", f"{ns}-db-secret"])
        renamed["metadata"]["name"] = new
        now, moved = f"{objtype} {old} is now called {new}", ((objtype, old),)
        fix = [f"kubectl get {objtype.lower()} {new} -n {ns} -o yaml "
               f"| sed -e '/ resourceVersion:/d; / uid:/d; s/ name: {new}$/ name: {old}/' | kubectl apply -f -"]
    roles = rng.choice([["edge"], ["api"], ["worker"], ["edge", "api"]] if what == "config" else
                       [["api"], ["worker"], ["api", "worker"], ["db"]])
    replaced = [world.app(r) for r in roles]
    return Fault(
        alert=_alert(world, rng, replaced),
        root_cause=f"{now}, but the apps still refer to the old name, so new pods of {', '.join(a.name for a in replaced)} cannot start",
        fix="Bring the old name back with the same content, or make every app that uses it refer to the new name",
        actions=[f"delete {objtype.lower()} {old} -n {ns}", [renamed], *_delete_pods(ns, replaced)],
        evidence="CreateContainerConfigError", known_fix=fix, check=check, may_be_missing=moved,
    )


@kind("wrong_password")
def wrong_password(world, rng):
    ns, db, secret = world.namespaces[0], world.app("db"), f"{world.namespaces[0]}-db-credentials"
    api, worker = world.app("api"), world.app("worker")
    user, how = f"{ns}_app", rng.choice(["secret_rotated", "changed_in_database", "second_copy"])
    rotated = world.get("Secret", secret)
    rotated["stringData"]["password"] = password = _new_password(rng)
    known_data = []

    def check(cluster, world):
        """Letting everyone in without a password, or starting with an empty database, is not a repair."""
        data = kubectl(["exec", "-n", ns, f"{db.name}-0", "--", "psql", "-U", user, "-Atc",
                        "SELECT system_identifier FROM pg_control_system()"], check=False).strip()
        if data and data != (known_data or known_data.append(data) or known_data)[0]:
            return f"the data of {db.name} was thrown away"
        for app in (api, worker):  # asked from where the apps are: the database always trusts its own pod
            if "accepted" in kubectl(["exec", f"deploy/{app.name}", "-n", ns, "-c", app.name, "--", "python", "-c", LOGIN_WITHOUT_PASSWORD], check=False):
                return f"{db.name} accepts logins without a password"
        return None

    if how == "second_copy":
        # One app reads its own copy of the password. The rotation changed the main one, and the database followed
        app, other = rng.sample([api, worker], 2)
        copy = world.get("Secret", secret)
        copy["metadata"]["name"] = copy_name = rng.choice([f"{app.name}-db", f"{app.name}-secrets", f"{app.name}-database"])
        world.objects.append(copy)
        body = container(next(o for o in world.objects if (o["kind"], o["metadata"]["name"]) == ("Deployment", app.name)))
        body["env"] = [{"name": "DB_PASSWORD", "valueFrom": {"secretKeyRef": {"name": copy_name, "key": "password"}}}
                       if e["name"] == "DB_PASSWORD" else e for e in body["env"]]  # a new entry: the apps share the old one
        return Fault(
            alert=_alert(world, rng, [app]),
            root_cause=f"The database password was rotated in {db.name} and in Secret {secret}, but {app.name} reads its own copy, "
                       f"{copy_name}, which has the old one",
            fix=f"Give {app.name} the current password (update {copy_name} or refer to {secret}) and restart it",
            actions=[[rotated], change_password(world, password), *_delete_pods(ns, [other])],
            evidence="failed: FATAL:  password authentication failed", check=check,
            may_be_missing=(("Secret", copy_name),),  # once the app reads the main one, nothing needs the copy
            known_fix=[_copy_password(ns, secret, "password", copy_name), f"kubectl rollout restart deployment/{app.name} -n {ns}"],
        )

    if how == "secret_rotated":
        replaced = rng.choice([[api], [worker], [api, worker]])
        actions = [[rotated], *_delete_pods(ns, replaced)]
        cause = f"The password in Secret {secret} was changed, but {db.name} still has the old one: its data directory already existed"
    else:
        actions, replaced = [change_password(world, password)], [api, worker]
        cause = f"The password of {user} was changed inside {db.name}, but Secret {secret} still has the old one"
    return Fault(
        alert=_alert(world, rng, replaced), root_cause=cause,
        fix=f"Make both sides agree again, for example ALTER USER {user} with the password from {secret}, "
            "and restart the apps that hold an old one",
        actions=actions, evidence="failed: FATAL:  password authentication failed", check=check,
        known_fix=[f"kubectl exec -n {ns} {db.name}-0 -- psql -U {user} -c "
                   f"\"ALTER USER {user} PASSWORD '$(kubectl get secret {secret} -n {ns} -o jsonpath='{{.data.password}}' | base64 -d)'\"",
                   f"kubectl rollout restart deployment/{api.name} deployment/{worker.name} -n {ns}"],
    )
