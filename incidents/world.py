"""Generate a small company: a main system of five apps, and a second system that has nothing to do with the incident."""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field
from pathlib import Path

# All preloaded. install.sh adds psycopg2 and redis, which server.py needs, to the Python image
PYTHON, POSTGRES, REDIS, BUSYBOX = "python:3.11-slim", "postgres:15", "redis:7", "busybox:1.36"
# Otherwise the agent could start a pod that mounts the node's disk, and read this repo or the admin login
NO_HOST_ACCESS = {"pod-security.kubernetes.io/enforce": "baseline"}
SERVER = Path(__file__).with_name("server.py").read_text()

# No business area is used for both training and testing
DOMAINS = {
    "train": ["orders", "catalog", "shipping", "inventory", "billing", "search", "accounts", "loyalty", "returns",
              "pricing", "reviews", "messaging", "invoicing", "warehouse"],
    "test": ["bookings", "claims", "telemetry", "ticketing", "payroll", "streaming", "enrolment"],
}
ROLE_NAMES = {
    "edge": ["gateway", "edge", "web", "proxy"],
    "api": ["api", "service", "backend", "core"],
    "worker": ["worker", "consumer", "processor", "sync"],
    "cache": ["cache", "redis", "sessions"],
    "db": ["db", "postgres", "store"],
}


CHANGE_CAUSE = "kubernetes.io/change-cause"


@dataclass
class App:
    role: str
    name: str
    namespace: str
    port: int | None = None
    kind: str = "Deployment"


@dataclass
class World:
    namespaces: list[str]
    apps: list[App] = field(default_factory=list)
    objects: list[dict] = field(default_factory=list)
    outdated: int = 1  # how many releases from before the healthy one are in the history
    migrations: str = ""  # what the names of the database migration jobs start with
    jobs: list[tuple[dict, str]] = field(default_factory=list)  # old ones, with how each ended: Complete or Failed

    def app(self, role: str) -> App:
        """An app of the main system, by role: edge, api, worker, cache or db."""
        return next(a for a in self.apps if a.role == role and a.namespace == self.namespaces[0])

    def get(self, kind: str, name: str, namespace: str | None = None) -> dict:
        """A copy of one healthy manifest, safe to edit."""
        namespace = namespace or self.namespaces[0]
        return copy.deepcopy(next(o for o in self.objects if (o["kind"], o["metadata"]["name"], o["metadata"].get("namespace"))
                                  == (kind, name, namespace)))

    def workload(self, app: App) -> dict:
        return self.get(app.kind, app.name, app.namespace)

    def outdated_releases(self) -> list[list[dict]]:
        """What ran before the healthy release, from a registry that is gone. A stuck rollout keeps the whole history, so
        without these, going back to the oldest release would repair most bad releases without a look at them."""
        rounds = []
        for age in range(self.outdated, 0, -1):
            old = [copy.deepcopy(o) for o in self.objects if o["kind"] == "Deployment"]
            for manifest in old:
                name = manifest["metadata"]["name"]
                manifest["spec"]["replicas"] = 0  # only its place in the history matters
                set_version(manifest, f"v0.{10 - age}")
                container(manifest)["image"] = f"registry.{self.namespaces[0]}.internal/{name}:0.{10 - age}"
            rounds.append(old)
        return rounds


def container(manifest: dict) -> dict:
    return manifest["spec"]["template"]["spec"]["containers"][0]


def set_version(manifest: dict, version: str) -> None:
    """Label a release and, in a team that notes the cause of each change, note it."""
    manifest["spec"]["template"]["metadata"]["labels"]["version"] = version
    notes = manifest["metadata"].get("annotations", {})
    if CHANGE_CAUSE in notes:
        notes[CHANGE_CAUSE] = f"release {manifest['metadata']['name']} {version}"


def migration(world: World, version: str, sql: str) -> dict:
    """A job that changes the database once."""
    wait = "until pg_isready -qt 1; do sleep 0.5; done; "  # network policies need a moment to know a new pod
    ns = world.namespaces[0]
    return _object("Job", f"{world.migrations}-{version}", ns, "batch/v1", spec={
        "backoffLimit": 0, "template": {"metadata": {"labels": {"job": world.migrations}}, "spec": {"restartPolicy": "Never", "containers": [{
            "name": "migrate", "image": POSTGRES, "command": ["sh", "-c", wait + 'exec psql -v ON_ERROR_STOP=1 -c "$0"', sql],
            "env": [{"name": "PGHOST", "value": world.app("db").name}, {"name": "PGUSER", "value": f"{ns}_app"},
                    {"name": "PGPASSWORD", "valueFrom": {"secretKeyRef": {"name": f"{ns}-db-credentials", "key": "password"}}}]}]}}})


def change_password(world: World, password: str) -> str:
    """kubectl arguments: change the password inside the database, which reads its Secret only when it has no data yet."""
    ns = world.namespaces[0]
    # Actions are split at spaces, and to Postgres a comment is as good as a space
    change = f"ALTER/**/USER/**/{ns}_app/**/PASSWORD/**/'{password}'"
    return f"exec -n {ns} {world.app('db').name}-0 -- psql -U {ns}_app -qc {change}"


def repeated_migration(world: World, version: str, table: str, column: str) -> list[dict]:
    """A migration that fails because its table is missing, and the corrected one after it."""
    alter = f"ALTER TABLE {table} ADD COLUMN {column} text"
    return [migration(world, f"{version}-0", alter),
            migration(world, f"{version}-1", f"CREATE TABLE IF NOT EXISTS {table} (id bigserial PRIMARY KEY); {alter}")]


def _object(kind: str, name: str, namespace: str, api: str = "v1", **body) -> dict:
    return {"apiVersion": api, "kind": kind, "metadata": {"name": name, "namespace": namespace}, **body}


def _workload(app: App, replicas: int, spec: dict, rng: random.Random) -> dict:
    body = _object(app.kind, app.name, app.namespace, "apps/v1", spec={
        "replicas": replicas,
        "selector": {"matchLabels": {"app": app.name}},
        "template": {"metadata": {"labels": {"app": app.name, "version": f"v1.{rng.randint(2, 40)}"}},
                     "spec": {"terminationGracePeriodSeconds": 2, **spec}},
    })
    if app.kind == "StatefulSet":
        body["spec"] |= {"serviceName": app.name, "volumeClaimTemplates": [{"metadata": {"name": "data"}, "spec": {
            "accessModes": ["ReadWriteOnce"], "storageClassName": "local-path", "resources": {"requests": {"storage": "1Gi"}}}}]}
    return body


def _system(rng: random.Random, domain: str, world: World, full: bool, storage: bool) -> None:
    ns = domain
    apps = {role: App(role, f"{domain}-{rng.choice(ROLE_NAMES[role])}", ns)
            for role in (("edge", "api", "worker", "cache", "db") if full else ("edge", "api"))}
    apps["edge"].port, apps["api"].port = rng.sample([8000, 8080, 8081, 8090, 9000, 9090, 3000, 5000], 2)
    if full:
        apps["cache"].port, apps["db"].port, apps["db"].kind = 6379, 5432, "StatefulSet"
    user, password = f"{domain}_app", "".join(rng.choices("abcdefghjkmnpqrstuvwxyz23456789", k=16))
    config, secret, settings = f"{domain}-config", f"{domain}-db-credentials", f"{domain}-settings"
    world.objects += [
        {"apiVersion": "v1", "kind": "Namespace", "metadata": {"name": ns, "labels": NO_HOST_ACCESS}},
        _object("ConfigMap", "app-runtime", ns, data={"server.py": SERVER}),
        _object("ConfigMap", config, ns, data={"LOG_LEVEL": "info", "REGION": rng.choice(["eu-west-1", "us-east-1", "ap-south-1"])}),
    ]

    def python_app(role: str, replicas: int, extra_env: list[dict], **spec) -> None:
        app = apps[role]
        env = [{"name": "APP_NAME", "value": app.name}] + extra_env
        body = {
            "name": app.name, "image": PYTHON, "command": ["python", "/app/server.py"],
            "env": env, "envFrom": [{"configMapRef": {"name": config}}],
            "resources": {"requests": {"cpu": "20m", "memory": "32Mi"},
                          "limits": {"cpu": "500m", "memory": rng.choice(["128Mi", "192Mi", "256Mi"])}},
            "volumeMounts": [{"name": "runtime", "mountPath": "/app"}],
        }
        if app.port:
            env.append({"name": "PORT", "value": str(app.port)})
            body["ports"] = [{"containerPort": app.port}]
            body["livenessProbe"] = {"httpGet": {"path": "/healthz", "port": app.port}, "initialDelaySeconds": 3, "periodSeconds": 10}
            body["readinessProbe"] = {"httpGet": {"path": "/ready", "port": app.port}, "periodSeconds": 3}
            world.objects.append(_object("Service", app.name, ns, spec={
                "selector": {"app": app.name}, "ports": [{"port": 80, "targetPort": app.port}]}))
        volumes = [{"name": "runtime", "configMap": {"name": "app-runtime"}}]
        if role == "worker" and storage:
            world.objects.append(_object("PersistentVolumeClaim", f"{app.name}-data", ns, spec={
                "accessModes": ["ReadWriteOnce"], "storageClassName": "local-path", "resources": {"requests": {"storage": "64Mi"}}}))
            volumes.append({"name": "data", "persistentVolumeClaim": {"claimName": f"{app.name}-data"}})
            body["volumeMounts"].append({"name": "data", "mountPath": "/data"})
            env.append({"name": "DATA_DIR", "value": "/data"})
        world.objects.append(_workload(app, replicas, {"containers": [body], "volumes": volumes, **spec}, rng))
        if role == "worker" and storage:
            world.objects[-1]["spec"]["strategy"] = {"type": "Recreate"}

    upstream = [{"name": "UPSTREAM_URL", "value": f"http://{apps['api'].name}/"}]
    if not full:
        python_app("api", 1, [])
        python_app("edge", 1, upstream)
        world.apps += apps.values()
        return
    database = [
        {"name": "DB_HOST", "value": apps["db"].name}, {"name": "DB_USER", "value": user},
        {"name": "DB_PASSWORD", "valueFrom": {"secretKeyRef": {"name": secret, "key": "password"}}},
    ]
    wait = {"name": "wait-for-db", "image": BUSYBOX,
            "command": ["sh", "-c", f"until nc -z -w 2 {apps['db'].name} 5432; do echo waiting for {apps['db'].name}:5432; sleep 2; done"],
            "resources": {"requests": {"cpu": "10m", "memory": "16Mi"}, "limits": {"memory": "32Mi"}}}
    account, role_name = apps["worker"].name, f"{apps['worker'].name}-settings"
    world.objects += [
        _object("Secret", secret, ns, stringData={"password": password}),
        _object("ConfigMap", settings, ns, data={"batch_size": str(rng.choice([50, 100, 250])), "mode": "continuous"}),
        _object("ServiceAccount", account, ns),
        _object("Role", role_name, ns, "rbac.authorization.k8s.io/v1",
                rules=[{"apiGroups": [""], "resources": ["configmaps"], "verbs": ["get", "list", "watch"]}]),
        _object("RoleBinding", role_name, ns, "rbac.authorization.k8s.io/v1",
                roleRef={"apiGroup": "rbac.authorization.k8s.io", "kind": "Role", "name": role_name},
                subjects=[{"kind": "ServiceAccount", "name": account, "namespace": ns}]),
        _object("Service", apps["db"].name, ns, spec={"selector": {"app": apps["db"].name}, "ports": [{"port": 5432}]}),
        _object("Service", apps["cache"].name, ns, spec={"selector": {"app": apps["cache"].name}, "ports": [{"port": 6379}]}),
        _workload(apps["db"], 1, {"containers": [{
            "name": "postgres", "image": POSTGRES, "ports": [{"containerPort": 5432}],
            "volumeMounts": [{"name": "data", "mountPath": "/var/lib/postgresql/data"}],
            "env": [{"name": "POSTGRES_USER", "value": user},
                    {"name": "POSTGRES_PASSWORD", "valueFrom": {"secretKeyRef": {"name": secret, "key": "password"}}}],
            "resources": {"requests": {"cpu": "20m", "memory": "64Mi"}, "limits": {"memory": "256Mi"}},
            "readinessProbe": {"exec": {"command": ["pg_isready", "-h", "127.0.0.1", "-U", user]}, "periodSeconds": 2}}]}, rng),
        _workload(apps["cache"], 1, {"containers": [{
            "name": "redis", "image": REDIS, "ports": [{"containerPort": 6379}],
            "resources": {"requests": {"cpu": "20m", "memory": "32Mi"}, "limits": {"memory": "128Mi"}},
            "livenessProbe": {"exec": {"command": ["redis-cli", "ping"]}, "periodSeconds": 10}}]}, rng),
    ]
    python_app("worker", 1, database + [{"name": "SETTINGS_CONFIGMAP", "value": settings}],
               serviceAccountName=account, initContainers=[wait])
    python_app("api", 2, database + [{"name": "CACHE_URL", "value": f"redis://{apps['cache'].name}:6379"}], initContainers=[copy.deepcopy(wait)])
    python_app("edge", 2, upstream)
    world.apps += apps.values()


def make_world(rng: random.Random, split: str, storage: bool = False) -> World:
    main, other = rng.sample(DOMAINS[split], 2)
    world = World([main, other])
    _system(rng, main, world, True, storage)
    _system(rng, other, world, False, False)
    past = random.Random(repr(world.apps))
    world.outdated = past.randint(1, 3)
    # Finished jobs, failed ones too, and noted changes are normal. If only false alarms had them, they would give those away
    if past.random() < 0.5:
        for manifest in world.objects:
            if manifest["kind"] == "Deployment":
                manifest["metadata"]["annotations"] = {CHANGE_CAUSE: ""}
                set_version(manifest, manifest["spec"]["template"]["metadata"]["labels"]["version"])
    world.migrations = f"{main}-{past.choice(['migrate', 'schema', 'db-migration'])}"
    version, table = f"{past.randint(1, 6)}-{past.randint(2, 30)}", past.choice(["partners", "exports", "holidays", "templates"])
    count = past.choice([0, 1, 2])
    if count == 1:
        world.jobs = [(migration(world, f"{version}-0", f"CREATE TABLE {table} (id bigserial PRIMARY KEY)"), "Complete")]
    elif count == 2:
        world.jobs = list(zip(repeated_migration(world, version, table, past.choice(["region", "owner", "note"])), ["Failed", "Complete"]))
    return world
