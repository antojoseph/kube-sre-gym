"""Faults of what an app may do in the cluster."""

import json

from ..cluster import kubectl
from ..fault import Fault, kind, releases
from ..world import SERVER

# Reads the settings the way the app does, from inside its pod, and says which ones it read
READ_SETTINGS = SERVER.split('if __name__ == "__main__"')[0] + "check_settings()\nprint('read', env['SETTINGS_CONFIGMAP'])"


@kind("missing_permission", held_out=True)
def missing_permission(world, rng):
    app = world.app("worker")
    ns, name = app.namespace, app.name
    role, settings, config = f"{name}-settings", f"{ns}-settings", f"{ns}-config"
    good_role, good_binding = world.get("Role", role), world.get("RoleBinding", role)
    bad_role, bad_binding = world.get("Role", role), world.get("RoleBinding", role)
    rule, subject = bad_role["rules"][0], bad_binding["subjects"][0]
    target, undo_works = "", False

    def reads_settings(cluster, world):
        """The worker must really read its own settings: not skip them, and not read others."""
        out = kubectl(["exec", f"deploy/{name}", "-n", ns, "-c", name, "--", "python", "-c", READ_SETTINGS], check=False)
        return None if f"read {settings}" in out else f"{name} does not read its settings {settings}"

    def put(manifest):
        return f"echo '{json.dumps(manifest)}' | kubectl apply -f -"

    restart = f"kubectl rollout restart deployment/{name} -n {ns}"
    way = rng.choice(["verb", "names", "group", "subject", "role_name", "account"])
    if way in ("verb", "names", "group"):
        if way == "verb":
            rule["verbs"] = rng.choice([["list", "watch"], ["list"], ["watch"]])
            cause = f"The role {role} no longer allows get on configmaps, only {' and '.join(rule['verbs'])}"
        elif way == "names":
            rule["resourceNames"] = [config]
            cause = f"The role {role} was limited to the configmap {config} and leaves out {settings}"
        else:
            rule["apiGroups"] = [rng.choice(["v1", "apps", "core"])]
            cause = f"The role {role} names the API group {rule['apiGroups'][0]} for configmaps, which are in the core group (\"\")"
        actions, known_fix = [[bad_role]], [put(good_role), restart]
    elif way == "subject":
        if rng.random() < 0.5:
            subject["name"] = rng.choice(["default", f"{ns}-worker-sa", f"{name}-sa", f"{ns}-runner"])
        else:
            subject["namespace"] = rng.choice(["default", world.namespaces[1]])
        cause = f"The role binding {role} is for the account {subject['namespace']}/{subject['name']}, but {name} runs as {ns}/{name}"
        actions, known_fix = [[bad_binding]], [put(good_binding), restart]
    elif way == "role_name":
        wrong = rng.choice([f"{name}-config-reader", f"{ns}-settings-reader", f"{name}-reader", f"{name}-role"])
        bad_binding["roleRef"]["name"] = wrong
        cause = f"The role binding {role} refers to the role {wrong}, which does not exist; the role is called {role}"
        # Kubernetes does not let anyone change the role of a binding, so it is made anew, to break it and to repair it
        actions = [f"delete rolebinding {role} -n {ns}", [bad_binding]]
        known_fix = [f"kubectl delete rolebinding {role} -n {ns}", put(good_binding), restart]
    else:  # a release runs the worker as an account that has no rights
        shared = f"{ns}-{rng.choice(['apps', 'runtime', 'common', 'workloads'])}"

        def run_as(account):
            def edit(manifest):
                manifest["spec"]["template"]["spec"]["serviceAccountName"] = account
            return edit

        actions, undo_works = releases(world, app, rng, [run_as("default"), run_as(shared)])
        used = actions[-1][0]["spec"]["template"]["spec"]["serviceAccountName"]
        actions.insert(0, [{"apiVersion": "v1", "kind": "ServiceAccount", "metadata": {"name": shared, "namespace": ns}}])
        target = name
        cause = f"A release made {name} run as the service account {used}, which may not read configmaps, instead of {name}"
        known_fix = [f"kubectl set serviceaccount deployment/{name} {name} -n {ns}"]
    return Fault(
        alert=rng.choice([
            f"CRITICAL [{ns}] {name}: container keeps restarting",
            f"WARNING [{ns}] {name}: restart count is climbing, batches are not being processed reliably",
        ]),
        root_cause=f"{cause}, so it cannot read its settings and exits",
        fix=f"Let the service account of {name} read the configmap {settings} again",
        actions=actions, undo_works=undo_works, target=target, check=reads_settings,
        evidence=r'cannot get resource "configmaps"', known_fix=known_fix,
    )
