"""Faults in what the cluster gives the apps: replicas, quotas and nodes. No release caused them."""

from __future__ import annotations

import json

from ..cluster import kubectl
from ..fault import Fault, kind
from ..world import container

ROLES = ["edge", "api", "db", "cache", "worker"]  # an outage of an earlier one hides the later ones
CRASH_BACKOFF = 330  # without its database the worker crash-loops, and then waits up to 5 minutes before it tries again


def outage_alert(world, rng, apps, since="") -> str:
    """What people notice when these apps have no pods."""
    ns, edge, minutes = world.namespaces[0], world.app("edge").name, rng.randint(5, 25)
    role = min((a.role for a in apps), key=ROLES.index)
    if role == "edge":
        text = rng.choice([f"CRITICAL [{ns}] {edge}: connection refused on every request for {minutes} minutes",
                           f"CRITICAL [{ns}] {ns} is down for all customers, {edge} does not answer"])
    elif role == "worker":
        text = rng.choice([f"WARNING [{ns}] no batch has been processed for {minutes} minutes",
                           f"WARNING [{ns}] the backlog of unprocessed {ns} work has been growing for {minutes} minutes"])
    else:
        text = rng.choice([f"CRITICAL [{ns}] {edge}: {rng.randint(97, 100)}% of requests answer 502",
                           f"CRITICAL [{ns}] customers see errors on every {ns} page for {minutes} minutes"])
    return text + since


def recovery(apps, seconds=60) -> int:
    return max(seconds, CRASH_BACKOFF) if any(a.role == "db" for a in apps) else seconds


@kind("scale_zero")
def scale_zero(world, rng):
    apps = [world.app(role) for role in rng.sample(ROLES, rng.choice([1, 1, 2]))]
    ns = world.namespaces[0]
    replicas = {a.name: world.workload(a)["spec"]["replicas"] for a in apps}
    names = " and ".join(replicas)
    return Fault(
        alert=outage_alert(world, rng, apps),
        root_cause=f"Somebody scaled {names} to 0 replicas and never scaled back up",
        fix=f"Scale back up: {replicas}",
        actions=[f"scale {a.kind.lower()}/{a.name} -n {ns} --replicas=0" for a in apps],
        known_fix=[f"kubectl scale {a.kind.lower()}/{a.name} -n {ns} --replicas={replicas[a.name]}" for a in apps],
        evidence="|".join(f"Scaled down replica set {n}-\\w+ from \\d+ to 0|delete Pod {n}-0 in StatefulSet" for n in replicas),
        recovery_seconds=recovery(apps),
    )


def _amount(manifest, resource: str) -> int:
    """How much of a quota resource one pod uses, in m or Mi."""
    if resource == "pods":
        return 1
    section, name = resource.split(".")
    return int(container(manifest)["resources"][section][name].rstrip("Mim"))


@kind("resource_quota")
def resource_quota(world, rng):
    ns = world.namespaces[0]
    name = rng.choice(["compute-resources", "team-quota", "default-quota", f"{ns}-quota", "namespace-limits"])
    resource = rng.choice(["pods", "pods", "requests.cpu", "requests.memory", "limits.memory"])
    # The init container of api and worker has no requests, so a quota on those would refuse their pods whatever its size
    app = world.app(rng.choice(ROLES if resource == "pods" else ["edge", "db", "cache"]))
    workloads = [world.workload(a) for a in world.apps if a.namespace == ns]
    others = sum(w["spec"]["replicas"] * _amount(w, resource) for w in workloads if w["metadata"]["name"] != app.name)
    one_pod = _amount(world.workload(app), resource)
    unit = {"pods": "", "requests.cpu": "m"}.get(resource, "Mi")
    spare = rng.randrange(0, one_pod, 1 if resource == "pods" else 5 if unit == "m" else 8)  # less than one more pod needs
    hard = {resource: f"{others + spare}{unit}",
            "services": str(rng.choice([10, 15, 20])), "persistentvolumeclaims": str(rng.randint(4, 10))}
    enough = f"{4 * (others + 2 * one_pod)}{unit}"
    quota = {"apiVersion": "v1", "kind": "ResourceQuota", "metadata": {"name": name, "namespace": ns}, "spec": {"hard": hard}}
    raised = json.dumps({"spec": {"hard": {resource: enough}}})
    return Fault(
        alert=outage_alert(world, rng, [app]),
        root_cause=f"ResourceQuota {name} allows {resource}={hard[resource]}, less than {ns} needs, so {app.name} cannot get its pods back",
        fix=f"Raise {resource} in ResourceQuota {name} to what {ns} needs, or remove the quota",
        actions=[[quota], f"delete pod -n {ns} -l app={app.name}"],
        # The controller retries ever more slowly, so a restart brings the pods back sooner
        known_fix=[f"kubectl patch resourcequota {name} -n {ns} -p '{raised}'",
                   f"kubectl rollout restart {app.kind.lower()}/{app.name} -n {ns}"],
        evidence="exceeded quota", recovery_seconds=recovery([app], 300),
    )


def nodes_accept_pods(cluster, world) -> str | None:
    """Tolerating the taint would only hide that the node is still closed."""
    for node in json.loads(kubectl("get nodes -o json"))["items"]:
        taints = [t["key"] for t in node["spec"].get("taints", []) if t["effect"] != "PreferNoSchedule"]
        if taints or node["spec"].get("unschedulable"):
            return f"node {node['metadata']['name']} still accepts no new pods {taints}"
    return None


@kind("node_taint")
def node_taint(world, rng):
    ns = world.namespaces[0]
    apps = [world.app(role) for role in rng.sample(ROLES, rng.choice([1, 2, len(ROLES)]))]
    key = rng.choice(["maintenance", f"{ns}.io/maintenance", "node-maintenance", "patching", "ops/reboot"])
    value = rng.choice([f"chg-{rng.randint(10000, 99999)}", f"kernel-2026-{rng.randint(1, 11):02}-{rng.randint(1, 28):02}",
                        "planned", "in-progress"])
    how = rng.choice(["taint", "cordon", "both"])
    taint = [f"taint nodes --all {key}={value}:NoSchedule"] if how != "cordon" else []
    cordon = ["cordon -l kubernetes.io/os=linux"] if how != "taint" else []
    ended = f"{rng.randint(1, 6):02}:{rng.choice(['00', '15', '30', '45'])}"
    state = {"taint": f"the taint {key}={value}", "cordon": "the cordon", "both": f"the cordon and the taint {key}={value}"}[how]
    return Fault(
        alert=outage_alert(world, rng, apps, rng.choice([
            f". Node maintenance was completed at {ended}", f" (planned node maintenance ended at {ended})"])),
        root_cause=f"The maintenance is over, but nobody removed {state} from the node, so evicted pods cannot be scheduled again",
        fix=f"Remove {state} from the node. Tolerating it is not a repair",
        actions=taint + cordon + [f"delete pod -n {ns} -l app={a.name}" for a in apps],
        known_fix=[f"kubectl taint nodes --all {key}-"] * bool(taint) + ["kubectl uncordon -l kubernetes.io/os=linux"] * bool(cordon),
        evidence=r"nodes? .*(untolerated taint|unschedulable)", check=nodes_accept_pods, recovery_seconds=recovery(apps),
    )
