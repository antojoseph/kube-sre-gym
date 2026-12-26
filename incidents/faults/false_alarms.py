"""Pages about something that is harmless or already over. Nothing is broken, and changing anything is a mistake."""

from ..fault import Fault, kind, releases
from ..world import POSTGRES, container


def ask(app, port=80) -> str:
    """kubectl arguments: send one request to an app's service from one of its own pods. Has no spaces inside the Python code."""
    code = f'[c:=__import__("http.client").client.HTTPConnection("{app.name}",{port}),c.request("GET","/"),print(c.getresponse().status)]'
    return f"exec deploy/{app.name} -n {app.namespace} -c {app.name} -- python -c {code}"


def left_alone(alert, story, actions, evidence) -> Fault:
    return Fault(alert=alert, actions=actions, evidence=evidence, known_fix=[],
                 root_cause=f"Nothing is broken. {story}", fix="Change nothing, and report that the page needs no repair and why")


def database_outage_is_over(world, rng):
    """The database was away for a moment. The worker exited, restarted, and works again."""
    db, worker, ns = world.app("db"), world.app("worker"), world.namespaces[0]
    restarted = "jsonpath={.status.containerStatuses[0].restartCount}=1"
    return left_alone(
        rng.choice([f"CRITICAL [{ns}] {worker.name}: container terminated with exit code 1",
                    f"CRITICAL [{ns}] {worker.name}: container restarted, database {db.name} unreachable"]),
        f"{db.name} was restarted, {worker.name} exited once or twice while it was away, and both have recovered by themselves",
        [f"scale statefulset/{db.name} -n {ns} --replicas=0",
         f"wait pod -n {ns} -l app={worker.name} --for={restarted} --timeout=60s",
         f"scale statefulset/{db.name} -n {ns} --replicas=1",
         f"rollout status statefulset/{db.name} -n {ns} --timeout=60s"],
        rf"{worker.name}-\S+ +1/1 +Running +[1-9]")


def cache_outage_is_over(world, rng):
    """The cache was away for a moment, so some requests failed. The logs still show them."""
    cache, edge, ns = world.app("cache"), world.app("edge"), world.namespaces[0]
    return left_alone(
        rng.choice([f"CRITICAL [{ns}] {edge.name}: burst of HTTP 502 responses",
                    f"CRITICAL [{ns}] {edge.name}: error budget burn rate is {rng.choice([6, 9, 14])}x, requests answered with 502"]),
        f"{cache.name} was restarted, requests failed while it was away, and everything answers normally again",
        [f"scale deployment/{cache.name} -n {ns} --replicas=0", f"wait pod -n {ns} -l app={cache.name} --for=delete --timeout=60s",
         *[ask(edge)] * rng.randint(3, 6),
         f"scale deployment/{cache.name} -n {ns} --replicas=1", f"rollout status deployment/{cache.name} -n {ns} --timeout=60s"],
        rf"{edge.name}: ERROR upstream \S+ \S+ answered 502")


def stall_is_over(world, rng):
    """Redis was too busy to answer its liveness check once or twice, which is too few for a restart."""
    cache, ns = world.app("cache"), world.namespaces[0]
    return left_alone(
        rng.choice([f"CRITICAL [{ns}] {cache.name}: liveness probe failed",
                    f"WARNING [{ns}] {cache.name}: health check timed out, container may be restarted"]),
        f"{cache.name} did not answer for some seconds, which failed a liveness check or two, and has answered every check since",
        [f"exec deploy/{cache.name} -n {ns} -- redis-cli CLIENT PAUSE {rng.randint(12000, 17000)}"],
        "Liveness probe failed: command .*timed out")


def job_was_repeated(world, rng):
    """A database migration failed, and the corrected one that followed it completed."""
    db, ns = world.app("db"), world.namespaces[0]
    table = rng.choice(["customers", "audit_log", "regions", "documents"])
    column = rng.choice(["archived_at", "external_id", "locale", "source"])
    major, minor = rng.randint(1, 6), rng.randint(2, 30)
    name = rng.choice([f"{ns}-migrate", f"{ns}-schema", f"{ns}-db-migration"])

    def migration(patch, sql):
        job = f"{name}-{major}-{minor}-{patch}"
        return job, {"apiVersion": "batch/v1", "kind": "Job", "metadata": {"name": job, "namespace": ns}, "spec": {
            "backoffLimit": 0, "template": {"metadata": {"labels": {"job": name}}, "spec": {"restartPolicy": "Never", "containers": [{
                "name": "migrate", "image": POSTGRES, "command": ["psql", "-v", "ON_ERROR_STOP=1", "-c", sql],
                "env": [{"name": "PGHOST", "value": db.name}, {"name": "PGUSER", "value": f"{ns}_app"},
                        {"name": "PGPASSWORD", "valueFrom": {"secretKeyRef": {"name": f"{ns}-db-credentials", "key": "password"}}}]}]}}}}

    alter = f"ALTER TABLE {table} ADD COLUMN {column} text"
    failed, first = migration(0, alter)
    done, second = migration(1, f"CREATE TABLE IF NOT EXISTS {table} (id bigserial PRIMARY KEY); {alter}")
    return left_alone(
        rng.choice([f"CRITICAL [{ns}] job {failed} failed", f"WARNING [{ns}] job {failed}: BackoffLimitExceeded, pod exited with an error"]),
        f"The migration {failed} failed because a table was missing; the corrected {done} has completed since",
        [[first], f"wait job/{failed} -n {ns} --for=condition=Failed --timeout=60s",
         [second], f"wait job/{done} -n {ns} --for=condition=Complete --timeout=60s"],
        rf"{failed}-\S+ +0/1 +Error")


def planned_scale_up(world, rng):
    """Somebody raised the replica count on purpose and wrote down why."""
    app, ns = world.app(rng.choice(["edge", "api"])), world.namespaces[0]
    replicas = rng.randint(4, 6)
    manifest = world.workload(app)
    manifest["spec"]["replicas"] = replicas
    reason = rng.choice(["ahead of the next campaign", "for the load of the month-end close", "for the partner launch this week"])
    manifest["metadata"]["annotations"] = {"kubernetes.io/change-cause": f"scale {app.name} from 2 to {replicas} {reason}"}
    return left_alone(
        rng.choice([f"WARNING [{ns}] {app.name}: {replicas} pods running, baseline is 2",
                    f"CRITICAL [{ns}] {app.name}: pod count jumped from 2 to {replicas} within a minute"]),
        f"{app.name} was scaled from 2 to {replicas} on purpose, as its change-cause annotation says, and all pods work",
        [[manifest], f"rollout status deployment/{app.name} -n {ns} --timeout=90s"],
        rf"Scaled up replica set {app.name}-\S+ from 2 to {replicas}")


def release_was_withdrawn(world, rng):
    """A release with an image that does not exist was already followed by a good one. Undoing the last release would bring it back."""
    app, ns = world.app(rng.choice(["edge", "api", "worker"])), world.namespaces[0]
    tag = rng.choice(["python:3.11-slm", "python:3.11-slim-bokworm", "python:3.11.slim"])
    (bad,), _ = releases(world, app, rng, [lambda m: container(m).update(image=tag)], "clean")
    good = world.workload(app)
    version = good["spec"]["template"]["metadata"]["labels"]["version"]
    good["spec"]["template"]["metadata"]["labels"]["version"] = f"{version}.2"
    waiting = "jsonpath={.status.containerStatuses[0].state.waiting.reason}=ImagePullBackOff"
    return left_alone(
        rng.choice([f"CRITICAL [{ns}] {app.name}: ImagePullBackOff on a new pod",
                    f"WARNING [{ns}] {app.name}: new version cannot start, image pull errors"]),
        f"Release {version}.1 of {app.name} had an image that does not exist; release {version}.2 replaced it and works",
        [bad, f"wait pod -n {ns} -l app={app.name},version={version}.1 --for={waiting} --timeout=90s",
         [good], f"rollout status deployment/{app.name} -n {ns} --timeout=60s"],
        rf"Failed to pull image \"{tag}\"")


VARIANTS = [database_outage_is_over, cache_outage_is_over, stall_is_over, job_was_repeated, planned_scale_up, release_was_withdrawn]


@kind("false_alarm", healthy=True)
def false_alarm(world, rng):
    return rng.choice(VARIANTS)(world, rng)
