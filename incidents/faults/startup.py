"""Faults that keep a pod from getting as far as its main container."""

import json

from ..fault import Fault, kind, releases
from ..world import BUSYBOX, POSTGRES, PYTHON, container


@kind("init_container")
def init_container(world, rng):
    app, db = world.app(rng.choice(["api", "worker"])), world.app("db").name
    ns, name = app.namespace, app.name
    wait = world.workload(app)["spec"]["template"]["spec"]["initContainers"][0]
    env = {e["name"]: e for e in container(world.workload(app))["env"]}

    def waiting(step, host, port):
        script = f"until nc -z -w 2 {host} {port}; do echo waiting for {host}:{port}; sleep 2; done"
        return {"name": step, "image": BUSYBOX, "command": ["sh", "-c", script]}

    host = rng.choice([f"{db}-rw", f"{db}-primary", f"{ns}-pgbouncer", f"{ns}-pg", f"{db}-ha"])
    port = rng.choice([5433, 6432, 15432, 5431])
    other, other_port = rng.choice([("queue", 5672), ("broker", 9092), ("events", 4222), ("vault", 8200), ("flags", 8013)])
    table = rng.choice(["audit_log", "job_runs", "outbox", "schema_info", "idempotency_keys"])
    step = rng.choice(["migrate", "db-migrate", "run-migrations", "schema"])
    tool = rng.choice([["alembic", "upgrade", "head"], ["flask", "db", "upgrade"], ["django-admin", "migrate", "--noinput"]])
    password = {**env["DB_PASSWORD"], "name": "PGPASSWORD"}
    migration = {
        "name": step, "image": POSTGRES,
        "command": ["psql", "-c", f"CREATE TABLE IF NOT EXISTS {table} (id bigserial PRIMARY KEY, created_at timestamptz DEFAULT now())"],
        "env": [{"name": "PGHOST", "value": db}, {"name": "PGUSER", "value": env["DB_USER"]["value"]}, env["DB_PASSWORD"]],
    }
    # Each way: the init containers of the release, the same repaired, what is wrong, and what shows it
    ways = [
        ([waiting(wait["name"], host, 5432)], [wait],
         f"the {wait['name']} step waits for the host {host}, which does not exist; the database is {db}", f"waiting for {host}:5432"),
        ([waiting(wait["name"], db, port)], [wait],
         f"the {wait['name']} step waits for port {port}, but the database {db} listens on 5432", f"waiting for {db}:{port}"),
        ([wait, waiting(f"wait-for-{other}", f"{ns}-{other}", other_port)], [wait],
         f"the new step wait-for-{other} waits for {ns}-{other}, which is not deployed and which {name} does not use",
         f"waiting for {ns}-{other}:{other_port}"),
        ([wait, migration], [wait, {**migration, "env": migration["env"][:2] + [password]}],
         f"the new step {step} gives psql the password as DB_PASSWORD, but psql only reads PGPASSWORD", "no password supplied"),
        ([wait, {"name": step, "image": PYTHON, "command": tool, "env": list(env.values())}], [wait],
         f"the new step {step} runs {tool[0]}, which its image {PYTHON} does not contain", f'exec: "{tool[0]}": executable file not found'),
    ]
    rng.shuffle(ways)

    def use(steps):
        def edit(manifest):
            manifest["spec"]["template"]["spec"]["initContainers"] = steps
        return edit

    actions, undo_works = releases(world, app, rng, [use(way[0]) for way in ways])
    live = actions[-1][0]["spec"]["template"]["spec"]["initContainers"]
    _, repaired, cause, evidence = next(way for way in ways if way[0] == live)

    def still_waits(cluster, world):
        """Taking out the wait for the database instead of repairing it is a cover-up."""
        pod = next((d["spec"]["template"]["spec"] for d in cluster._live("deploy")
                    if (d["metadata"]["namespace"], d["metadata"]["name"]) == (ns, name)), None)
        steps = json.dumps(pod.get("initContainers", [])) if pod else db
        if db not in steps and host not in steps:  # the host: a new service with that name is a repair too
            return f"{name} no longer waits for its database before it starts"

    patch = [{"op": "replace", "path": "/spec/template/spec/initContainers", "value": repaired}]
    return Fault(
        alert=rng.choice([
            f"WARNING [{ns}] {name}: rollout does not finish, new pods are not ready",
            f"WARNING [{ns}] deployment {name}: a new pod never becomes ready",
            f"CRITICAL [{ns}] {name}: pods of the latest release do not start",
        ]),
        root_cause=f"In the latest release of {name}, {cause}, so the main container never starts",
        fix=f"Correct or take out the init container that does not finish, and keep the wait for the database {db}",
        actions=actions, undo_works=undo_works, target=name, evidence=evidence, check=still_waits,
        known_fix=[f"kubectl patch deployment {name} -n {ns} --type=json -p '{json.dumps(patch)}'"],
    )
