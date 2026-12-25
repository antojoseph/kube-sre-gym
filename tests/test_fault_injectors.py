"""Injected faults must reach the cluster intact and be recognised until they are repaired."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from kubernetes import client

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from server.adversarial_designer import WARMUP_SCENARIOS
from server.base_manifest_registry import BaseManifestRegistry
from server.constants import HEALTHY_STATE, INJECTABLE_FAILURES, OOM_MEMORY
from server.curriculum import FAULT_TIERS
from server.k8s_commands import CommandHandler
from server.k8s_injectors import FailureInjector, remaining_fault
from server.scenario_generator import SCENARIO_POOL
from server.worker_namespace import apply_worker_namespace_to_scenario

MANIFESTS = str(Path(__file__).resolve().parents[1] / "sample_app")


def strategic_merge(old, new):
    """Kubernetes' patch rules, as far as deployments need: null deletes, containers and env merge by name."""
    if isinstance(old, dict) and isinstance(new, dict):
        merged = {**old, **{k: strategic_merge(old.get(k), v) for k, v in new.items()}}
        return {k: v for k, v in merged.items() if v is not None}
    if isinstance(old, list) and new and isinstance(new[0], dict) and "name" in new[0]:
        items = {item["name"]: item for item in old}
        for item in new:
            items[item["name"]] = strategic_merge(items.get(item["name"], {}), item)
        return list(items.values())
    return new


class Cluster:
    """Holds deployments and applies replace and patch calls to them."""

    def __init__(self):
        registry = BaseManifestRegistry(MANIFESTS)
        self.bodies = {
            (ns, name): body for ns in HEALTHY_STATE for name, body in registry.namespace_resources(ns).deployments.items()
        }

    def read_namespaced_deployment(self, name, ns):
        # deserialize() itself takes different arguments in different client versions
        return client.ApiClient()._ApiClient__deserialize(self.bodies[ns, name], "V1Deployment")

    def replace_namespaced_deployment(self, name, ns, body):
        self.bodies[ns, name] = client.ApiClient().sanitize_for_serialization(body)

    def patch_namespaced_deployment(self, name, ns, body):
        if not isinstance(body, dict):
            body = client.ApiClient().sanitize_for_serialization(body)
        self.bodies[ns, name] = strategic_merge(self.bodies[ns, name], body)


def test_healthy_deployments_have_no_fault():
    cluster = Cluster()
    assert {key: remaining_fault(cluster.read_namespaced_deployment(key[1], key[0])) for key in cluster.bodies} == {
        key: None for key in cluster.bodies
    }


@pytest.mark.parametrize("scenario", SCENARIO_POOL, ids=lambda s: f"{s.failure_type}-{s.deployment}")
def test_injected_fault_is_recognised(scenario):
    if scenario.failure_type in ("node_taint", "resource_quota"):
        pytest.skip("not stored in the deployment")
    scenario = apply_worker_namespace_to_scenario(scenario)
    cluster = Cluster()
    commands = CommandHandler.__new__(CommandHandler)
    commands.apps_v1 = cluster
    FailureInjector(None, cluster, commands).inject(scenario.failure_type, scenario.params)
    assert remaining_fault(cluster.read_namespaced_deployment(scenario.deployment, scenario.namespace))


def test_lowering_the_memory_limit_also_drops_the_larger_request():
    cluster = Cluster()
    commands = CommandHandler.__new__(CommandHandler)
    commands.apps_v1 = cluster
    ns = next(iter(HEALTHY_STATE))
    commands.set_resources(["deployment/payment-api", f"--limits=memory={OOM_MEMORY}"], ns)
    resources = cluster.bodies[ns, "payment-api"]["spec"]["template"]["spec"]["containers"][0]["resources"]
    assert resources["limits"]["memory"] == OOM_MEMORY
    assert "memory" not in resources["requests"] and "cpu" in resources["requests"]


def revisions_client(cluster, ns, commands_by_revision):
    replica_sets = []
    for revision, command in commands_by_revision.items():
        template = cluster.read_namespaced_deployment("payment-api", ns).spec.template
        template.spec.containers[0].command = command
        replica_sets.append(SimpleNamespace(
            metadata=SimpleNamespace(
                annotations={"deployment.kubernetes.io/revision": str(revision)},
                owner_references=[SimpleNamespace(kind="Deployment", name="payment-api")],
            ),
            spec=SimpleNamespace(template=template),
        ))
    cluster.list_namespaced_replica_set = lambda _: SimpleNamespace(items=replica_sets)
    commands = CommandHandler.__new__(CommandHandler)
    commands.apps_v1 = cluster
    return commands


@pytest.mark.parametrize("flag, expected", [([], ["bad"]), (["--to-revision=9"], ["good"]), (["--to-revision", "9"], ["good"])])
def test_rollback_goes_to_the_requested_revision(flag, expected):
    cluster, ns = Cluster(), next(iter(HEALTHY_STATE))
    commands = revisions_client(cluster, ns, {11: ["bad"], 9: ["good"], 10: ["bad"]})
    commands._cmd_rollout(["undo", "deployment/payment-api", *flag], ns)
    assert cluster.read_namespaced_deployment("payment-api", ns).spec.template.spec.containers[0].command == expected


def test_rollback_to_an_unknown_revision_is_an_error():
    cluster, ns = Cluster(), next(iter(HEALTHY_STATE))
    commands = revisions_client(cluster, ns, {1: ["good"], 2: ["bad"]})
    for flag in ("--to-revision=7", "--to-revision=x"):
        assert commands._cmd_rollout(["undo", "deployment/payment-api", flag], ns).startswith("error:")


def test_every_fault_type_has_a_scenario_a_description_and_a_tier():
    types = {s.failure_type for s in SCENARIO_POOL}
    assert types == set(INJECTABLE_FAILURES) == set(FAULT_TIERS) - {"adversarial"}
    assert all(w["fix_steps"] and w["steps"] for w in WARMUP_SCENARIOS)
