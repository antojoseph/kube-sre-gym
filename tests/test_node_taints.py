"""A node_taint fault must only affect the worker it was injected for."""

from __future__ import annotations

import copy
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from kubernetes import client
from kubernetes.client.rest import ApiException

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import server.k8s_commands as commands_module
from server.base_manifest_registry import BaseManifestRegistry
from server.constants import INJECTED_TAINT_KEY, fault_taint_key
from server.node_taints import add_taint, remove_taint


class FakeNodeApi:
    """One node that rejects patches based on a stale resourceVersion, like the real API."""

    def __init__(self, *keys):
        self.taints = [client.V1Taint(key=k, value="injected", effect="NoSchedule") for k in keys]
        self.version = 0
        self.lock = threading.Lock()

    def read_node(self, name):
        with self.lock:
            return SimpleNamespace(
                metadata=SimpleNamespace(name=name, resource_version=str(self.version)),
                spec=SimpleNamespace(taints=copy.copy(self.taints) or None),
                status=SimpleNamespace(allocatable={}, capacity={}, conditions=[]),
            )

    def patch_node(self, _name, body):
        with self.lock:
            if body["metadata"]["resourceVersion"] != str(self.version):
                raise ApiException(status=409)
            self.taints = body["spec"]["taints"] or []
            self.version += 1

    @property
    def keys(self):
        return {t.key for t in self.taints}


def handler(api):
    commands = commands_module.CommandHandler.__new__(commands_module.CommandHandler)
    commands.v1 = api
    return commands


@pytest.mark.parametrize("suffix, worker_id", [("", 0), ("-7", 7)])
def test_pods_tolerate_every_workers_taint_except_their_own(suffix, worker_id):
    registry = BaseManifestRegistry(Path(__file__).resolve().parents[1] / "sample_app")
    for namespace in registry.base_namespaces:
        for deployment in registry.namespace_resources(namespace + suffix).deployments.values():
            tolerated = {t["key"] for t in deployment["spec"]["template"]["spec"]["tolerations"]}
            assert tolerated == {fault_taint_key(i) for i in range(64) if i != worker_id}


def test_concurrent_workers_do_not_lose_each_others_taints():
    api = FakeNodeApi("node-role.kubernetes.io/control-plane")

    def run(worker_id):
        key = fault_taint_key(worker_id)
        add_taint(api, "n1", client.V1Taint(key=key, effect="NoSchedule"))
        if worker_id % 2:
            remove_taint(api, "n1", key)

    threads = [threading.Thread(target=run, args=(i,)) for i in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert api.keys == {"node-role.kubernetes.io/control-plane"} | {fault_taint_key(i) for i in (0, 2, 4)}


def test_agent_sees_and_removes_only_its_own_fault():
    other = fault_taint_key(5)
    api = FakeNodeApi(INJECTED_TAINT_KEY, other)
    commands = handler(api)

    description = commands._describe_node("n1")
    assert f"{INJECTED_TAINT_KEY}=injected" in description
    assert other not in description

    assert commands._cmd_taint(["node", "n1", f"{other}:NoSchedule-"], None).startswith("error:")
    assert commands._cmd_taint(["node", "n1", f"{INJECTED_TAINT_KEY}:NoSchedule-"], None) == "node/n1 untainted"
    assert api.keys == {other}


def test_agent_cannot_add_taints_or_remove_cluster_ones():
    api = FakeNodeApi("node-role.kubernetes.io/control-plane")
    commands = handler(api)
    assert "Forbidden" in commands._cmd_taint(["node", "n1", "a=b:NoExecute"], None)
    assert "Forbidden" in commands._cmd_taint(
        ["node", "n1", "node-role.kubernetes.io/control-plane:NoSchedule-"], None
    )
    assert api.keys == {"node-role.kubernetes.io/control-plane"}
