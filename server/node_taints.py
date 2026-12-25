"""Node taint updates that are safe when several workers share one node."""

import random
import time
from typing import Callable

from kubernetes import client
from kubernetes.client.rest import ApiException

_MAX_ATTEMPTS = 10


def _update_taints(v1: client.CoreV1Api, node_name: str, transform: Callable[[list], list]) -> bool:
    """Apply transform to the node's taints. Returns False when nothing changed.

    A patch replaces the whole taint list, so it carries the resourceVersion it was
    based on: a concurrent change by another worker is retried, not overwritten.
    """
    for attempt in range(_MAX_ATTEMPTS):
        node = v1.read_node(node_name)
        current = list(node.spec.taints or [])
        updated = transform(current)
        if len(updated) == len(current):
            return False
        body = {
            "metadata": {"resourceVersion": node.metadata.resource_version},
            "spec": {"taints": updated or None},
        }
        try:
            v1.patch_node(node_name, body)
            return True
        except ApiException as exc:
            if exc.status != 409 or attempt == _MAX_ATTEMPTS - 1:
                raise
            time.sleep(random.uniform(0.05, 0.2) * (attempt + 1))
    return False


def add_taint(v1: client.CoreV1Api, node_name: str, taint: client.V1Taint) -> bool:
    def transform(taints: list) -> list:
        if any(t.key == taint.key and t.effect == taint.effect for t in taints):
            return taints
        return taints + [taint]

    return _update_taints(v1, node_name, transform)


def remove_taint(v1: client.CoreV1Api, node_name: str, key: str, effect: str = "") -> bool:
    return _update_taints(
        v1,
        node_name,
        lambda taints: [t for t in taints if not (t.key == key and (not effect or t.effect == effect))],
    )
