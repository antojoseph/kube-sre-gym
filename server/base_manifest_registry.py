from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .constants import other_workers_tolerations
from .worker_namespace import rewrite_worker_manifest_strings


MANAGED_BASE_NAMESPACES = ("payments", "frontend", "auth")


@dataclass(frozen=True)
class NamespaceResources:
    deployments: dict[str, dict]
    services: dict[str, dict]
    statefulsets: dict[str, dict] = field(default_factory=dict)


class BaseManifestRegistry:
    """Load canonical app resources from sample_app/base/."""

    def __init__(self, manifests_dir: str | Path):
        self._base_dir = Path(manifests_dir) / "base"
        self._resources = self._load()

    @property
    def base_namespaces(self) -> tuple[str, ...]:
        return tuple(self._resources.keys())

    def namespace_resources(self, namespace: str) -> NamespaceResources:
        base_namespace = self._resolve_base_namespace(namespace)
        ns_suffix = "" if namespace == base_namespace else namespace[len(base_namespace):]
        resources = self._resources[base_namespace]
        return NamespaceResources(
            deployments={
                name: self._render_resource(doc, namespace, ns_suffix)
                for name, doc in resources.deployments.items()
            },
            services={
                name: self._render_resource(doc, namespace, ns_suffix)
                for name, doc in resources.services.items()
            },
            statefulsets={
                name: self._render_resource(doc, namespace, ns_suffix)
                for name, doc in resources.statefulsets.items()
            },
        )

    def deployment_selector(self, namespace: str, deployment_name: str) -> dict[str, str]:
        base_namespace = self._resolve_base_namespace(namespace)
        manifest = self._resources[base_namespace].deployments[deployment_name]
        return copy.deepcopy(
            manifest.get("spec", {}).get("selector", {}).get("matchLabels", {})
        )

    def expected_ready_replicas(self, namespace: str) -> int:
        base_namespace = self._resolve_base_namespace(namespace)
        return sum(
            int(doc.get("spec", {}).get("replicas", 0) or 0)
            for doc in self._resources[base_namespace].deployments.values()
        )

    def _load(self) -> dict[str, NamespaceResources]:
        resources: dict[str, NamespaceResources] = {}
        for base_namespace in MANAGED_BASE_NAMESPACES:
            namespace_dir = self._base_dir / base_namespace
            deployments: dict[str, dict] = {}
            services: dict[str, dict] = {}
            statefulsets: dict[str, dict] = {}
            for manifest_path in sorted(namespace_dir.glob("*.yaml")):
                for doc in yaml.safe_load_all(manifest_path.read_text()):
                    if not isinstance(doc, dict):
                        continue
                    kind = doc.get("kind")
                    if kind not in {"Deployment", "Service", "StatefulSet"}:
                        continue
                    metadata = doc.get("metadata", {})
                    name = metadata.get("name")
                    if not name:
                        continue
                    if kind == "Deployment":
                        deployments[name] = doc
                    elif kind == "StatefulSet":
                        statefulsets[name] = doc
                    else:
                        services[name] = doc
            resources[base_namespace] = NamespaceResources(
                deployments=deployments,
                services=services,
                statefulsets=statefulsets,
            )
        return resources

    def _resolve_base_namespace(self, namespace: str) -> str:
        if namespace in self._resources:
            return namespace
        if "-" in namespace:
            candidate = namespace.rsplit("-", 1)[0]
            if candidate in self._resources:
                return candidate
        raise KeyError(f"Unknown managed namespace: {namespace}")

    @staticmethod
    def _render_resource(manifest: dict, namespace: str, ns_suffix: str) -> dict:
        body = rewrite_worker_manifest_strings(copy.deepcopy(manifest), ns_suffix)
        body.setdefault("metadata", {})["namespace"] = namespace
        if body.get("kind") in {"Deployment", "StatefulSet"}:
            worker_id = int(ns_suffix.lstrip("-") or 0)
            body["spec"]["template"]["spec"].setdefault("tolerations", []).extend(
                other_workers_tolerations(worker_id)
            )
        return body
