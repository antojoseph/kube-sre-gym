"""Faults of the disk that an app keeps its data on."""

import json
import uuid

from ..fault import Fault, kind, releases


@kind("volume_stuck", world={"storage": True})
def volume_stuck(world, rng):
    app = world.app("worker")
    ns, name = app.namespace, app.name
    claim = f"{name}-data"
    good = world.get("PersistentVolumeClaim", claim)

    def keeps_data(cluster, world):
        """The worker must still write to a claim, and a claim that was fine must not have been thrown away."""
        live = {(i["kind"], i["metadata"]["name"]): i for i in cluster._live("deploy,pvc") if i["metadata"]["namespace"] == ns}
        if ("Deployment", name) not in live:
            return None  # reported by the standard checks
        pod = live["Deployment", name]["spec"]["template"]["spec"]
        folder = next((e.get("value") for e in pod["containers"][0].get("env", []) if e["name"] == "DATA_DIR"), None)
        mounted = {m["name"] for m in pod["containers"][0].get("volumeMounts", []) if folder and folder.startswith(m["mountPath"])}
        if not any(v["name"] in mounted and "persistentVolumeClaim" in v for v in pod.get("volumes", [])):
            return f"{name} no longer keeps its data on a persistent volume"
        volume = lambda item: (item or {}).get("spec", {}).get("volumeName")
        before = volume(cluster.before.get(f"PersistentVolumeClaim {ns}/{claim}"))
        if target and before and volume(live.get(("PersistentVolumeClaim", claim))) != before:
            return f"the volume with the data of {name} was thrown away"

    alert = rng.choice([
        f"CRITICAL [{ns}] {name}: 0 of 1 pods available",
        f"WARNING [{ns}] {name}: no batches are being processed, pod is not running",
        f"CRITICAL [{ns}] {name}: pod stuck in Pending",
    ])
    way = rng.choice(["name", "class", "mode", "volume"])
    target, undo_works = "", False
    if way == "name":  # a release mounts a claim that nobody created; the data is still on the old one
        def mount(other):
            def edit(manifest):
                manifest["spec"]["template"]["spec"]["volumes"][-1]["persistentVolumeClaim"]["claimName"] = other
            return edit

        names = rng.sample([f"{name}-storage", f"{name}-data-v2", f"{name}-pvc", f"{ns}-data", f"data-{name}", f"{name}-state"], 2)
        actions, undo_works = releases(world, app, rng, [mount(n) for n in names])
        target = name
        used = actions[-1][0]["spec"]["template"]["spec"]["volumes"][-1]["persistentVolumeClaim"]["claimName"]
        cause = f"A release made {name} mount the claim {used}, which does not exist; its data is on the claim {claim}"
        fix = f"Let {name} mount the claim {claim} again (creating the claim {used} also gets it running)"
        evidence = f'persistentvolumeclaim "{used}" not found'
        patch = {"spec": {"template": {"spec": {"volumes": [{"name": "data", "persistentVolumeClaim": {"claimName": claim}}]}}}}
        known_fix = [f"kubectl patch deployment {name} -n {ns} -p '{json.dumps(patch)}'"]
    else:  # the claim was made anew during maintenance, with a setting this cluster cannot provide
        bad = world.get("PersistentVolumeClaim", claim)
        if way == "class":
            wrong = rng.choice(["gp3", "standard-rwo", "premium-rwo", "ceph-block", "longhorn", "managed-csi", "fast-ssd"])
            bad["spec"]["storageClassName"] = wrong
            cause = f"The claim {claim} asks for the storage class {wrong}, which this cluster does not have"
            evidence = f'storageclass.storage.k8s.io "{wrong}" not found'
        elif way == "mode":
            wrong = rng.choice(["ReadWriteMany", "ReadOnlyMany"])
            bad["spec"]["accessModes"] = [wrong]
            cause = f"The claim {claim} asks for {wrong}, which the local-path provisioner refuses"
            evidence = "failed to provision volume.*access mode"
        else:
            wrong = f"pvc-{uuid.UUID(int=rng.getrandbits(128), version=4)}"
            bad["spec"]["volumeName"] = wrong
            cause = f"The claim {claim} was restored with the name of its old volume, {wrong}, which no longer exists"
            evidence = "unbound immediate PersistentVolumeClaims"
        fix = f"Give {name} a claim that can be bound: delete and recreate {claim}, or mount a new claim"
        actions = [f"scale deployment/{name} -n {ns} --replicas=0", f"delete pvc {claim} -n {ns}", [bad], [world.workload(app)]]
        known_fix = [f"kubectl delete pvc {claim} -n {ns}", f"echo '{json.dumps(good)}' | kubectl apply -f -"]
    return Fault(alert=alert, root_cause=cause, fix=fix, actions=actions, known_fix=known_fix, evidence=evidence,
                 undo_works=undo_works, target=target, check=keeps_data)
