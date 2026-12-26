"""Faults between apps that are themselves healthy: services and network policies."""

import json

from ..cluster import kubectl
from ..fault import Fault, kind, releases
from ..world import ROLE_NAMES, container


def _alert(world, rng, broken: str) -> str:
    """What users notice when the app with this role cannot be reached."""
    ns, edge = world.namespaces[0], world.app("edge").name
    if broken == "edge":
        return rng.choice([f"CRITICAL [{ns}] uptime check on http://{edge}.{ns}/ fails",
                           f"CRITICAL [{ns}] {edge}: users cannot open the site, traffic dropped to zero"])
    return rng.choice([f"CRITICAL [{ns}] {edge}: every request answers 502",
                       f"WARNING [{ns}] {edge}: availability fell from 99.9% to 0%",
                       f"CRITICAL [{ns}] customers report that nothing in {ns} loads"])


def _no_endpoints(service: str) -> str:
    return rf"(?m)^{service}\s+<none>\s"


def _service_fix(ns: str, service: str, **values) -> list[str]:
    paths = {"selector": "/spec/selector", "target": "/spec/ports/0/targetPort"}
    patch = [{"op": "add", "path": paths[k], "value": v} for k, v in values.items()]
    return [f"kubectl patch service {service} -n {ns} --type=json -p '{json.dumps(patch)}'"]


@kind("service_selector")
def service_selector(world, rng):
    app = world.app(rng.choice(["edge", "api", "cache", "db"]))
    ns, name = app.namespace, app.name
    service = world.get("Service", name)
    spec, evidence = service["spec"], _no_endpoints(name)
    how = rng.choice(["new_labels", "next_version", "old_name", "copied"])
    if how == "new_labels":  # the service moved to another label convention, the pods did not
        spec["selector"] = rng.choice([{"app.kubernetes.io/name": name}, {"app": name, "app.kubernetes.io/part-of": ns},
                                       {"app": name, "tier": app.role}, {"name": name}])
    elif how == "next_version":  # traffic was switched to a version that is not deployed
        major, minor = world.workload(app)["spec"]["template"]["metadata"]["labels"]["version"].split(".")
        spec["selector"]["version"] = f"{major}.{int(minor) + rng.randint(1, 3)}"
    elif how == "old_name":
        spec["selector"]["app"] = rng.choice([n for r in ROLE_NAMES[app.role] if (n := f"{ns}-{r}") != name])
    else:  # copied from the service of another app
        other = world.app("api" if app.role == "edge" else {"api": "cache", "cache": "db", "db": "cache"}[app.role])
        spec["selector"]["app"] = other.name
        evidence = "Connection refused"
        if app.role == "edge":  # the port was copied too, so the other app answers
            spec["ports"][0]["targetPort"] = other.port
            evidence = rf"(?m)^{name}\s+\S+:{other.port}\b"
    return Fault(
        alert=_alert(world, rng, app.role),
        root_cause=f"The selector of service {name} is {spec['selector']}, which does not match the {name} pods",
        fix=f"Make service {name} select the {name} pods again (app={name})",
        actions=[[service]], evidence=evidence,
        known_fix=_service_fix(ns, name, selector={"app": name}, target=app.port),
    )


@kind("service_port")
def service_port(world, rng):
    app = world.app(rng.choice(["edge", "api", "cache", "db"]))
    ns, name = app.namespace, app.name
    usual = {"cache": [6380, 16379, 26379], "db": [5433, 6432, 5434]}.get(app.role, [8000, 8080, 8888, 5000, 3000, 9000])
    ports = rng.sample([p for p in usual if p != app.port], 2)
    if app.port and app.role in ("edge", "api") and rng.random() < 0.4:  # the app moved to another port, its service did not
        def listen_on(port):
            def edit(manifest):
                body = container(manifest)
                next(e for e in body["env"] if e["name"] == "PORT")["value"] = str(port)
                body["ports"][0]["containerPort"] = port
                for probe in ("livenessProbe", "readinessProbe"):
                    body[probe]["httpGet"]["port"] = port
            return edit

        actions, undo_works = releases(world, app, rng, [listen_on(p) for p in ports])
        now = container(actions[-1][0])["ports"][0]["containerPort"]
        return Fault(
            alert=_alert(world, rng, app.role),
            root_cause=f"A release moved {name} to port {now}, but its service still sends traffic to port {app.port}",
            fix=f"Point the targetPort of service {name} at {now}, or move the app back to {app.port}",
            actions=actions, undo_works=undo_works, target=name, evidence=f"listening on port {now}",
            known_fix=_service_fix(ns, name, target=now),
        )
    service = world.get("Service", name)
    # Port 80 is what a service without targetPort uses; the containers do not name their ports
    wrong = rng.choice([ports[0], ports[1], *((80, "http", "web") if app.role in ("edge", "api") else ())])
    service["spec"]["ports"][0]["targetPort"] = wrong
    return Fault(
        alert=_alert(world, rng, app.role),
        root_cause=f"Service {name} sends traffic to port {wrong}, but {name} listens on {app.port}",
        fix=f"Set the targetPort of service {name} to {app.port}",
        actions=[[service]], evidence=_no_endpoints(name) if isinstance(wrong, str) else rf"(?m)^{name}\s+\S*:{wrong}\b",
        known_fix=_service_fix(ns, name, target=app.port),
    )


def _policy(ns: str, name: str, app: str | None, ingress: list | None = None, egress: list | None = None, about: str = "") -> dict:
    """A policy for one app, or for the whole namespace. Without rules it blocks everything."""
    rules = {} if ingress is None else {"ingress": ingress}
    rules |= {} if egress is None else {"egress": egress}
    metadata = {"name": name, "namespace": ns} | ({"annotations": {"description": about}} if about else {})
    return {"apiVersion": "networking.k8s.io/v1", "kind": "NetworkPolicy", "metadata": metadata,
            "spec": {"podSelector": {"matchLabels": {"app": app}} if app else {},
                     "policyTypes": [t for t, r in (("Ingress", ingress), ("Egress", egress)) if r is not None], **rules}}


def _peers(names: list[str], label: str = "app") -> list[dict]:
    return [{"podSelector": {"matchLabels": {label: n}}} for n in names]


def _apply(manifest: dict) -> list[str]:
    return [f"kubectl apply -f - <<'EOF'\n{json.dumps(manifest)}\nEOF"]


@kind("network_policy", held_out=True)
def network_policy(world, rng):
    ns = world.namespaces[0]
    apps = {role: world.app(role) for role in ("edge", "api", "worker", "cache", "db")}
    names = {role: a.name for role, a in apps.items()}
    deny = _policy(ns, rng.choice(["default-deny-ingress", "deny-all", f"{ns}-isolation", "baseline"]), None, ingress=[], about=rng.choice([
        f"Pods in {ns} accept traffic only from callers that are listed explicitly",
        "Required by security: no access from other namespaces unless a policy allows it",
        "Baseline isolation, every service needs its own allow policy"]))
    open_edge = _policy(ns, f"{names['edge']}-public", names["edge"], ingress=[{"ports": [{"port": apps["edge"].port}]}])

    if rng.random() < 0.5:
        # The namespace was locked down correctly from the start; then the policy for one app was changed
        naming = rng.choice(["allow-to-{}", "{}-ingress", "{}-callers"])
        callers = {"api": ["edge"], "cache": ["api"], "db": ["api", "worker"]}
        allow = {role: _policy(ns, naming.format(names[role]), names[role], ingress=[
            {"from": _peers([names[c] for c in who]), "ports": [{"port": apps[role].port}]}]) for role, who in callers.items()}
        if world.jobs:  # they had to reach the database too
            allow["db"]["spec"]["ingress"][0]["from"] += _peers([world.migrations], "job")
        world.objects += [deny, open_edge, *allow.values()]
        role, how = rng.choice(list(callers)), rng.choice(["deleted", "port", "caller"])
        policy, callee = world.get("NetworkPolicy", allow[role]["metadata"]["name"]), names[role]
        rule, caller = policy["spec"]["ingress"][0], names[rng.choice(callers[role])]
        actions = [[policy]]
        if how == "deleted":
            actions, cause = [f"delete networkpolicy {policy['metadata']['name']} -n {ns}"], "the policy that allows it was deleted"
        elif how == "port":
            wrong = rng.choice({"api": [80, 443], "cache": [6380, 26379], "db": [5433, 6432]}[role])
            rule["ports"][0]["port"], cause = wrong, f"the policy allows port {wrong}, but the pods listen on {apps[role].port}"
        else:
            rule["from"] = _peers([names[c] for c in callers[role] if names[c] != caller])
            if not rule["from"] or rng.random() < 0.5:
                old = rng.choice([n for c in ROLE_NAMES[next(r for r in names if names[r] == caller)] if (n := f"{ns}-{c}") != caller])
                rule["from"] += rng.choice([_peers([old]), _peers([caller], "app.kubernetes.io/name")])
            cause = f"the policy no longer lists {caller} as a caller"

        def check(cluster, world):
            """Opening the app to everyone is not a repair: the namespace was isolated before."""
            address = (f"{callee}.{ns}", 80 if role == "api" else apps[role].port)
            attempt = f"import socket; socket.create_connection({address}, 1); print('open')"
            outsider = next(a for a in world.apps if a.namespace != ns and a.role == "api")
            place = ["-n", outsider.namespace, f"deploy/{outsider.name}"]
            answer = kubectl(["exec", *place, "--", "python", "-c", attempt], check=False)
            return f"{callee} can now be reached from other namespaces" if "open" in answer else None

        alert = _alert(world, rng, role)
        if how == "caller" and caller == names["worker"]:  # only the worker notices
            alert = rng.choice([f"WARNING [{ns}] {caller}: keeps restarting",
                                f"CRITICAL [{ns}] {caller}: no batches are being processed"])
        return Fault(
            alert=alert,
            root_cause=f"Traffic to {callee} is blocked by the network policies of {ns}: {cause}",
            fix=f"Allow {' and '.join(names[c] for c in callers[role])} to reach {callee} on port {apps[role].port}, "
                "and keep the namespace isolated",
            actions=actions, evidence="Connection refused", known_fix=_apply(allow[role]), check=check,
        )

    # There were no policies; a new one forgets something the apps need. Taking it back is a repair too
    how = rng.choice(["nothing_inside", "no_dns", "wrong_port"])
    role = "api" if how == "nothing_inside" else rng.choice(["edge", "api"])
    dns = {"ports": [{"port": 53, "protocol": "UDP"}, {"port": 53, "protocol": "TCP"}]}

    def egress(rules):
        return _policy(ns, f"{names[role]}-egress", names[role], egress=rules)

    def to(callee, port=None):
        return {"to": _peers([names[callee]]), "ports": [{"port": port or apps[callee].port}]}

    needs = [to("api")] if role == "edge" else [to("db"), to("cache")]
    if how == "nothing_inside":
        policies, cause = [deny, open_edge], f"only {names['edge']} may be reached, so the apps cannot reach each other"
        fixed = _policy(ns, "allow-same-namespace", None, ingress=[{"from": [{"podSelector": {}}]}])
    elif how == "no_dns":
        policies, fixed, cause = [egress(needs)], egress(needs + [dns]), f"{names[role]} may no longer reach DNS"
    else:  # policies see the port of the pod, not the port of the service
        wrong = [to("api", 80)] if role == "edge" else rng.choice([[to("db"), to("cache", 6380)], [to("db", 6432), to("cache")]])
        policies, fixed = [egress(wrong + [dns])], egress(needs + [dns])
        cause = f"{names[role]} may reach only the wrong port of a dependency"
    return Fault(
        alert=_alert(world, rng, "api"),
        root_cause=f"A new network policy in {ns} blocks traffic the apps need: {cause}",
        fix="Allow the blocked traffic, or remove the new policy",
        actions=[policies], evidence="name resolution" if how == "no_dns" else "Connection refused", known_fix=_apply(fixed),
    )
