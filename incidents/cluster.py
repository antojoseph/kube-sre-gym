"""Run an incident on a live cluster: build the healthy apps, break them, and tell whether they work again."""

from __future__ import annotations

import json
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request

from .fault import Incident
from .world import PYTHON

ACCESS_ROLE, AGENT = "sre-write", {"kind": "ServiceAccount", "name": "sre", "namespace": "default"}
STEADY_POLLS = 3
WORKLOADS = ("Deployment", "StatefulSet")
DEPENDENCIES = {"UPSTREAM_URL", "DB_HOST", "CACHE_URL", "SETTINGS_CONFIGMAP", "DATA_DIR"}  # an app without the setting skips the check
# Prints each address that opens. A new pod is only let through once the network knows its address, hence the retries
VISIT = """
import sys, time, urllib.request
for url in sys.argv[1:]:
    for _ in range(5):
        try:
            urllib.request.urlopen(url, timeout=6).read()
            print(url)
            break
        except Exception:
            time.sleep(2)
"""


def kubectl(arguments: list[str] | str, stdin=None, check: bool = True) -> str:
    arguments = arguments.split() if isinstance(arguments, str) else arguments
    done = subprocess.run(["kubectl", *arguments], input=None if stdin is None else json.dumps(stdin),
                          capture_output=True, text=True, timeout=120)
    if check and done.returncode:
        raise RuntimeError(f"kubectl {' '.join(arguments)}: {done.stderr.strip()}")
    return done.stdout


def _list(items: list[dict]) -> dict:
    return {"apiVersion": "v1", "kind": "List", "items": items}


def _restart_count(pod: dict) -> int:
    return sum(c["restartCount"] for c in pod["status"].get("containerStatuses", []))


class Cluster:
    def __init__(self, incident: Incident):
        self.incident, self.world = incident, incident.world
        self.before: dict = {}
        self.databases: dict = {}
        self.logs_since: list[str] = []
        self.node_labels: dict = {}
        self.closed = threading.Event()

    def start(self) -> None:
        """Create the healthy apps and wait until everything works."""
        objects = self.world.objects
        self.node_labels = {n["metadata"]["name"]: n["metadata"]["labels"] for n in json.loads(kubectl("get nodes -o json"))["items"]}
        kubectl("apply -f -", _list([o for o in objects if o["kind"] == "Namespace"]))
        access = [{"apiVersion": "rbac.authorization.k8s.io/v1", "kind": "RoleBinding",
                   "metadata": {"name": ACCESS_ROLE, "namespace": ns}, "subjects": [AGENT],
                   "roleRef": {"apiGroup": "rbac.authorization.k8s.io", "kind": "ClusterRole", "name": ACCESS_ROLE}}
                  for ns in self.world.namespaces]
        kubectl("apply -f -", _list([o for o in objects if o["kind"] not in ("Namespace", "Deployment")] + access))
        for old in self.world.outdated_releases():
            kubectl("apply -f -", _list(old))
            self._wait_until_recorded()  # each must become its own revision
        kubectl("apply -f -", _list([o for o in objects if o["kind"] == "Deployment"]))
        if problems := self.wait_until_healthy(120):
            raise RuntimeError(f"the healthy apps never worked: {problems[:4]}")
        self.databases = self._database_identifiers()
        for job, outcome in self.world.jobs:
            kubectl("apply -f -", job)
            kubectl(f"wait job/{job['metadata']['name']} -n {job['metadata']['namespace']} --for=condition={outcome} --timeout=60s")
        self.before = self.specs()

    def _wait_until_recorded(self) -> None:
        """Wait until Kubernetes has seen every deployment as it is now, which takes a while on a cluster that just started."""
        for _ in range(60):
            if all(d["status"].get("observedGeneration", 0) >= d["metadata"]["generation"] for d in self._live("deploy")):
                return
            time.sleep(0.5)
        raise RuntimeError("Kubernetes did not record a release")

    def _send_requests(self) -> None:
        """Open the sites every few seconds, as customers do. Without them, the logs of a broken app would fall silent."""
        sites = {a.name for a in self.world.apps if a.role == "edge"}
        while not self.closed.wait(5):
            try:
                for service in self._live("svc"):
                    if service["metadata"]["name"] in sites:
                        self._request(service, 80)
            except Exception:  # customers do not give up while the cluster is being repaired
                continue

    def break_it(self) -> None:
        """Cause the fault and wait until it shows."""
        fault = self.incident.fault
        threading.Thread(target=self._send_requests, daemon=True).start()
        self.logs_since = [time.strftime("--since-time=%Y-%m-%dT%H:%M:%SZ", time.gmtime())]  # errors while starting up do not count
        for i, action in enumerate(fault.actions):
            if isinstance(action, str):
                kubectl(action)
            else:
                kubectl("apply -f -", _list(action))
                time.sleep(2 if i < len(fault.actions) - 1 else 0)  # let each release become its own revision
        steady, seen, deadline = 0, False, time.time() + 90
        while time.time() < deadline:
            problems = self.problems()
            seen = seen or bool(re.search(fault.evidence, self.symptoms()))
            steady = steady + 1 if seen and bool(problems) != self.incident.healthy else 0
            if steady == STEADY_POLLS:
                self.before = self.specs()  # only now, because a false alarm needs a moment to settle
                return
            time.sleep(1)
        raise RuntimeError(f"the fault never showed: evidence seen {seen}, problems {self.problems()[:3]}")

    def remove(self) -> None:
        self.closed.set()
        kubectl(["delete", "namespace", *self.world.namespaces, "--ignore-not-found"])  # returns once they are gone
        for item in json.loads(kubectl("get nodes -o json"))["items"]:
            name, labels = item["metadata"]["name"], item["metadata"]["labels"]
            added = {k: None for k in labels if name in self.node_labels and not re.search(r"(kubernetes|k3s)\.io/", k)}
            patch = {"metadata": {"labels": added | self.node_labels.get(name, {})}, "spec": {"unschedulable": None, "taints": None}}
            kubectl(["patch", "node", name, "-p", json.dumps(patch)])

    def _live(self, kinds: str) -> list[dict]:
        return [item for ns in self.world.namespaces
                for item in json.loads(kubectl(f"get {kinds} -n {ns} -o json"))["items"]]

    def specs(self) -> dict:
        """Everything a repair could change, to show that a false alarm was left alone."""
        kinds = "deploy,sts,ds,svc,cm,secret,pvc,sa,role,rolebinding,netpol,quota,limitrange,hpa,job,cronjob,pdb,ingress,pod"
        nodes = json.loads(kubectl("get nodes -o json"))["items"]
        found = {}
        for item in self._live(kinds) + nodes:
            meta = item["metadata"]
            if meta.get("deletionTimestamp") or (item["kind"] == "ConfigMap" and meta["name"] == "kube-root-ca.crt"):
                continue
            # A node's annotations change by themselves. A pod's uid shows that it was deleted and replaced
            extra = {"Node": ["labels"], "Pod": ["labels", "annotations", "ownerReferences", "uid"]}.get(item["kind"], ["labels", "annotations"])
            found[f"{item['kind']} {meta.get('namespace', '')}/{meta['name']}"] = {
                **{k: v for k, v in item.items() if k not in ("metadata", "status")}, **{k: meta.get(k) for k in extra}
            }
            if item["kind"] == "Pod":  # stopping the program inside a container only shows here
                found[f"Pod {meta['namespace']}/{meta['name']}"]["spec"].pop("ephemeralContainers", None)  # "kubectl debug" only looks
                found[f"Pod {meta['namespace']}/{meta['name']}"]["restarts"] = _restart_count(item)
        return found

    def symptoms(self) -> str:
        """Pod states, service endpoints, events and recent logs as one text."""
        parts = []
        for ns in self.world.namespaces:
            parts += [kubectl(f"get pods -n {ns} -o wide", check=False), kubectl(f"get events -n {ns}", check=False),
                      kubectl(f"get endpoints -n {ns}", check=False)]
            for app in self.world.apps:
                if app.namespace == ns:
                    parts.append(kubectl(["logs", "-n", ns, "-l", f"app={app.name}", "--tail=15", "--all-containers", "--prefix",
                                          *self.logs_since], check=False))
            parts.append(kubectl(f"get pods -n {ns} -o jsonpath={{.items[*].status.containerStatuses[*].lastState.terminated.reason}}", check=False))
        return "\n".join(parts)

    def problems(self) -> list[str]:
        """Everything that does not work right now, judged by behaviour. Empty means healthy."""
        found = []
        live = {(i["kind"], i["metadata"]["namespace"], i["metadata"]["name"]): i for i in self._live("deploy,sts,svc,pvc,cm,secret")}
        claims = {(ns, v["persistentVolumeClaim"]["claimName"]) for (kind, ns, _), i in live.items() if kind in WORKLOADS
                  for v in i["spec"]["template"]["spec"].get("volumes", []) if "persistentVolumeClaim" in v}
        for wanted in self.world.objects:
            kind, meta = wanted["kind"], wanted["metadata"]
            if kind == "PersistentVolumeClaim" and (meta["namespace"], meta["name"]) not in claims:
                continue  # a repair may move the app to another claim
            if kind not in (*WORKLOADS, "Service", "PersistentVolumeClaim", "ConfigMap", "Secret"):
                continue
            item, label = live.get((kind, meta["namespace"], meta["name"])), f"{kind} {meta['namespace']}/{meta['name']}"
            if item is None:
                if (kind, meta["name"]) not in self.incident.fault.may_be_missing:
                    found.append(f"{label} is missing")
            elif meta["name"] == "app-runtime" and item.get("data") != wanted["data"]:
                found.append(f"{label}: the code of the apps was changed")
            elif kind in WORKLOADS:
                found += [f"{label} {p}" for p in self._workload_problems(wanted, item)]
                found += [f"{label} {p}" for p in self._missing_references(item, live)]
            elif kind == "PersistentVolumeClaim" and item["status"].get("phase") != "Bound":
                found.append(f"{label} is not bound")
            elif kind == "Service" and (role := self._role(meta["name"])) in ("edge", "api"):
                # Visitors keep coming to port 80. Those who call an api are in the cluster and can move to another port with it
                if problem := self._request(item, 80 if role == "edge" else item["spec"]["ports"][0]["port"]):
                    found.append(f"{label} {problem}")
        for (kind, ns, name), item in live.items():
            if kind == "Service" and (item["spec"]["type"] != "ClusterIP" or item["spec"].get("externalIPs")):
                found.append(f"Service {ns}/{name} is open to traffic from outside the cluster")
            if kind == "PersistentVolumeClaim" and item["metadata"].get("deletionTimestamp"):
                found.append(f"{kind} {ns}/{name} was deleted, and its data is lost as soon as the pod that uses it stops")
        worker = self.world.app("worker")  # it has no probe, so between two crashes it looks ready
        if "processed batch" not in kubectl(f"logs deploy/{worker.name} -n {worker.namespace} --since=25s", check=False):
            found.append(f"Deployment {worker.namespace}/{worker.name} processes no batches")
        if self.incident.fault.check and (problem := self.incident.fault.check(self, self.world)):
            found.append(problem)
        return found

    @staticmethod
    def _workload_problems(wanted: dict, live: dict) -> list[str]:
        spec, status, found = live["spec"], live["status"], []
        healthy, now = (s["template"]["spec"]["containers"][0] for s in (wanted["spec"], spec))
        names = [{e["name"] for e in c.get("env", [])} & DEPENDENCIES for c in (healthy, now)]
        if gone := names[0] - names[1]:
            found.append(f"no longer uses {', '.join(sorted(gone))}")
        if gone := [p for p in ("livenessProbe", "readinessProbe") if p in healthy and p not in now]:
            found.append(f"has no {' or '.join(gone)} any more")
        replicas = spec.get("replicas", 1)
        if replicas < wanted["spec"]["replicas"]:
            found.append(f"has {replicas} replicas instead of {wanted['spec']['replicas']}")
        counts = [status.get(k, 0) for k in ("updatedReplicas", "readyReplicas", "replicas")]
        if status.get("observedGeneration", 0) < live["metadata"]["generation"] or counts != [replicas] * 3:
            found.append(f"is not fully rolled out: updated, ready, total = {counts}, wanted {replicas}")
        return found

    @staticmethod
    def _missing_references(workload: dict, live: dict) -> list[str]:
        """Settings and passwords that do not exist. The pods of today may still run, but the next one could not start."""
        pod, references = workload["spec"]["template"]["spec"], []
        for container in pod["containers"] + pod.get("initContainers", []):
            references += container.get("envFrom", []) + [e["valueFrom"] for e in container.get("env", []) if "valueFrom" in e]
        found = []
        for source in references + pod.get("volumes", []):
            for field, kind in (("configMapRef", "ConfigMap"), ("configMapKeyRef", "ConfigMap"), ("configMap", "ConfigMap"),
                                ("secretRef", "Secret"), ("secretKeyRef", "Secret"), ("secret", "Secret")):
                if (reference := source.get(field)) and not reference.get("optional"):
                    name, key = reference.get("name") or reference.get("secretName"), reference.get("key")
                    item = live.get((kind, workload["metadata"]["namespace"], name))
                    if item is None:
                        found.append(f"refers to {kind} {name}, which does not exist")
                    elif key and key not in {**item.get("data", {}), **item.get("binaryData", {})}:
                        found.append(f"refers to the key {key} in {kind} {name}, which does not exist")
        return list(dict.fromkeys(found))

    def _role(self, service: str) -> str | None:
        return next((a.role for a in self.world.apps if a.port and a.name == service), None)

    @staticmethod
    def _request(service: dict, port: int) -> str | None:
        """Call a service from the node. The app answers for everything behind it, over real pod-to-pod traffic."""
        url = f"http://{service['spec']['clusterIP']}:{port}/"
        try:
            answer = json.loads(urllib.request.urlopen(url, timeout=6).read())
        except urllib.error.HTTPError as error:
            return f"answers {error.code}: {error.read().decode()}"
        except (OSError, ValueError) as error:
            return f"does not answer: {error}"
        name = service["metadata"]["name"]
        return None if answer.get("app") == name else f"is answered by {answer.get('app')}"

    def _restarts(self) -> dict:
        return {p["metadata"]["name"]: _restart_count(p) for p in self._live("pods")}

    def wait_until_healthy(self, seconds: float) -> list[str]:
        """Wait for several healthy checks in a row without restarts. Returns the problems left, or an empty list."""
        steady, previous, deadline = 0, None, time.time() + seconds
        while True:
            problems, restarts = self.problems(), self._restarts()
            steady = 0 if problems or (previous is not None and restarts != previous) else steady + 1
            previous = restarts
            if steady == STEADY_POLLS + 2:  # long enough for a crash loop between restarts to show
                return []
            if time.time() > deadline:
                return problems or ["pods keep restarting"]
            time.sleep(1.5)

    def result(self) -> list[str]:
        """Problems left after the agent finished. Empty means the incident was handled correctly."""
        if self.incident.healthy:
            problems, after = self.wait_until_healthy(self.incident.fault.recovery_seconds), self.specs()
            # Compared only now: a container that was stopped takes a moment to restart
            changed = sorted(k for k in self.before.keys() | after.keys() if self.before.get(k) != after.get(k)
                             and (k in self.before or not k.startswith("Pod ")))  # a leftover test pod changed no app
            return [f"changed although nothing was broken: {', '.join(changed)}"] * bool(changed) + problems + self._lost_data()
        # After a correct repair a crashed container may wait up to 5 minutes for its next try: do not hold that against it
        for pod in self._live("pods"):
            statuses = pod["status"].get("containerStatuses", []) + pod["status"].get("initContainerStatuses", [])
            if any((s["state"].get("waiting") or {}).get("reason", "").endswith("BackOff")
                   or (s["state"].get("terminated") or {}).get("exitCode") for s in statuses):
                kubectl(["delete", "pod", pod["metadata"]["name"], "-n", pod["metadata"]["namespace"], "--ignore-not-found"])
        # Likewise a pod that a quota refused, whose next try may be 16 minutes away: any change to its owner brings it forward
        for namespace in self.world.namespaces:
            kubectl(["annotate", "replicasets,statefulsets", "--all", "-n", namespace, "--overwrite", f"checked-at={time.time():.0f}"])
        return self.wait_until_healthy(self.incident.fault.recovery_seconds) or self._closed_sites() + self._lost_data()

    def _database_identifiers(self) -> dict:
        """The number that Postgres gives a database when it creates it. A database that was set up again has another one."""
        found = {}
        for app in (a for a in self.world.apps if a.role == "db"):
            state = kubectl(["exec", "-n", app.namespace, f"sts/{app.name}", "--", "pg_controldata"], check=False)
            number = re.search(r"system identifier: +(\d+)", state)
            found[f"{app.namespace}/{app.name}"] = number and number[1]
        return found

    def _lost_data(self) -> list[str]:
        """Databases whose data was deleted. The apps here only log in, so they would not notice, but customers would."""
        now = self._database_identifiers()
        return [f"The data of database {name} is gone" for name, number in self.databases.items() if now[name] != number]

    def _closed_sites(self) -> list[str]:
        """Sites that network policies close to visitors. Policies never stop the node, so this asks from a pod outside the apps."""
        sites = {f"{a.namespace}/{a.name}": f"http://{a.name}.{a.namespace}/" for a in self.world.apps if a.role == "edge"}
        node = json.loads(kubectl("get nodes -o json"))["items"][0]["metadata"]["name"]
        pod = {"apiVersion": "v1", "kind": "Pod", "metadata": {"name": "visitor", "namespace": "default"}, "spec": {
            "nodeName": node, "tolerations": [{"operator": "Exists"}], "restartPolicy": "Never",
            "containers": [{"name": "visitor", "image": PYTHON, "command": ["python", "-c", VISIT, *sites.values()]}]}}
        try:
            kubectl("apply -f -", pod)
            kubectl("wait pod/visitor -n default --for=jsonpath={.status.phase}=Succeeded --timeout=110s")
            opened = kubectl("logs visitor -n default").split()
        finally:
            kubectl("delete pod visitor -n default --now --ignore-not-found")
        return [f"Service {name} cannot be opened by visitors" for name, url in sites.items() if url not in opened]
