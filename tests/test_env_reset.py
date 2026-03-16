from __future__ import annotations

import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import server.k8s_backend as k8s_backend_module
from server.app import configure_logging
from server.base_manifest_registry import BaseManifestRegistry, NamespaceResources
from server.constants import HEALTHY_STATE
from server.k8s_backend import K8sBackend, ResetResult
from server.kube_sre_gym_environment import KubeSreGymEnvironment, ResetFailedError


def test_base_manifest_registry_rewrites_worker_namespace_and_keeps_single_container():
    registry = BaseManifestRegistry(Path(__file__).resolve().parents[1] / "sample_app")

    resources = registry.namespace_resources("payments-13")
    gateway = resources.deployments["payment-gateway"]
    payment_worker = resources.deployments["payment-worker"]

    assert gateway["metadata"]["namespace"] == "payments-13"
    assert [c["name"] for c in gateway["spec"]["template"]["spec"]["containers"]] == [
        "payment-gateway"
    ]
    worker_env = {
        entry["name"]: entry["value"]
        for entry in payment_worker["spec"]["template"]["spec"]["containers"][0]["env"]
    }
    assert worker_env["DATABASE_URL"] == (
        "postgres://payments_user:payments_pass@payment-db.payments-13.svc.cluster.local:5432/payments"
    )
    assert registry.expected_ready_replicas("payments-13") == 4


def test_base_manifests_match_healthy_state_for_managed_deployments():
    registry = BaseManifestRegistry(Path(__file__).resolve().parents[1] / "sample_app")

    def normalize_probe(probe):
        if probe is None:
            return None
        if "type" in probe:
            return probe
        return {"type": "http", "path": probe["path"], "port": probe["port"]}

    def manifest_probe(container, key):
        probe = container.get(key)
        if not probe:
            return None
        if "httpGet" in probe:
            return {
                "type": "http",
                "path": probe["httpGet"]["path"],
                "port": probe["httpGet"]["port"],
            }
        if "exec" in probe:
            return {
                "type": "exec",
                "command": probe["exec"]["command"],
            }
        return probe

    for namespace in registry.base_namespaces:
        resources = registry.namespace_resources(namespace)
        for deployment_name, deployment in resources.deployments.items():
            container = deployment["spec"]["template"]["spec"]["containers"][0]
            expected = HEALTHY_STATE[namespace][deployment_name]
            env = {
                entry["name"]: entry["value"]
                for entry in container.get("env", [])
            }
            assert deployment["spec"]["replicas"] == expected["replicas"]
            assert container["image"] == expected["image"]
            assert container["resources"]["requests"] == expected["requests"]
            assert container["resources"]["limits"]["memory"] == expected["memory_limit"]
            assert env == expected["env"]
            assert manifest_probe(container, "livenessProbe") == normalize_probe(expected["liveness_probe"])
            assert manifest_probe(container, "readinessProbe") == normalize_probe(expected["readiness_probe"])


def test_wait_for_reset_readiness_returns_structured_failure(monkeypatch):
    backend = K8sBackend.__new__(K8sBackend)
    readiness = {
        "payments": {
            "payment-gateway": {
                "exists": True,
                "selector": {"app": "payment-gateway"},
                "desired": 2,
                "updated": 1,
                "ready": 0,
                "available": 0,
                "generation": 7,
                "observed_generation": 6,
            },
        }
    }

    monkeypatch.setattr(backend, "_collect_reset_deployment_readiness", lambda namespaces: readiness)
    monkeypatch.setattr(
        backend,
        "_sample_deployment_pods",
        lambda namespace, selector, limit=3: ["payment-gateway-0=CrashLoopBackOff"],
    )
    monkeypatch.setattr(k8s_backend_module, "RESET_MAX_POLLS", 2)
    monkeypatch.setattr(k8s_backend_module.time, "sleep", lambda _: None)

    result = backend._wait_for_reset_readiness(["payments"], "in_place")

    assert result == ResetResult(
        success=False,
        blocking_resources=[
            "payments/payment-gateway=updated 1/2, ready 0/2, available 0/2, observed 6/7",
            "payments/payment-gateway pods: payment-gateway-0=CrashLoopBackOff",
        ],
        poll_count=2,
        mode="in_place",
    )


def test_wait_for_reset_readiness_uses_deployment_status_not_namespace_pods(monkeypatch):
    backend = K8sBackend.__new__(K8sBackend)
    readiness = {
        "payments": {
            "payment-gateway": {
                "exists": True,
                "selector": {"app": "payment-gateway"},
                "desired": 2,
                "updated": 2,
                "ready": 3,
                "available": 3,
                "generation": 7,
                "observed_generation": 7,
            },
        }
    }

    monkeypatch.setattr(backend, "_collect_reset_deployment_readiness", lambda namespaces: readiness)
    monkeypatch.setattr(
        backend,
        "_sample_deployment_pods",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("pod sampling should not run")),
    )
    monkeypatch.setattr(k8s_backend_module.time, "sleep", lambda _: None)

    result = backend._wait_for_reset_readiness(["payments"], "in_place")

    assert result == ResetResult(
        success=True,
        blocking_resources=[],
        poll_count=1,
        mode="in_place",
    )


def test_restore_namespace_resources_replaces_extra_containers_and_skips_rollout_restart():
    canonical_deployment = {
        "apiVersion": "apps/v1",
        "kind": "Deployment",
        "metadata": {"name": "payment-gateway", "namespace": "payments"},
        "spec": {
            "replicas": 2,
            "selector": {"matchLabels": {"app": "payment-gateway"}},
            "template": {
                "metadata": {"labels": {"app": "payment-gateway"}},
                "spec": {
                    "containers": [
                        {"name": "payment-gateway", "image": "nginx:1.25"},
                    ]
                },
            },
        },
    }

    class FakeAppsV1:
        def __init__(self):
            self.replaced = []

        def read_namespaced_deployment(self, name, namespace):
            return SimpleNamespace(metadata=SimpleNamespace(resource_version="7"))

        def replace_namespaced_deployment(self, name, namespace, body):
            self.replaced.append((name, namespace, body))

    backend = K8sBackend.__new__(K8sBackend)
    backend.base_registry = SimpleNamespace(
        namespace_resources=lambda namespace: NamespaceResources(
            deployments={"payment-gateway": canonical_deployment},
            services={},
        )
    )
    backend.apps_v1 = FakeAppsV1()
    backend.v1 = SimpleNamespace()
    backend.commands = SimpleNamespace(
        rollout_restart=lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("rollout_restart should not be called during reset")
        )
    )

    backend._restore_namespace_resources("payments")

    assert len(backend.apps_v1.replaced) == 1
    _, namespace, body = backend.apps_v1.replaced[0]
    assert namespace == "payments"
    assert body["metadata"]["resourceVersion"] == "7"
    assert [c["name"] for c in body["spec"]["template"]["spec"]["containers"]] == [
        "payment-gateway"
    ]


def test_replace_deployment_from_manifest_retries_on_conflict(monkeypatch):
    canonical_deployment = {
        "apiVersion": "apps/v1",
        "kind": "Deployment",
        "metadata": {"name": "payment-gateway", "namespace": "payments"},
        "spec": {
            "replicas": 2,
            "selector": {"matchLabels": {"app": "payment-gateway"}},
            "template": {
                "metadata": {"labels": {"app": "payment-gateway"}},
                "spec": {"containers": [{"name": "payment-gateway", "image": "nginx:1.25"}]},
            },
        },
    }

    class FakeAppsV1:
        def __init__(self):
            self.read_calls = 0
            self.replace_calls = 0

        def read_namespaced_deployment(self, name, namespace):
            self.read_calls += 1
            return SimpleNamespace(metadata=SimpleNamespace(resource_version=str(self.read_calls)))

        def create_namespaced_deployment(self, namespace, body):
            raise AssertionError("create should not be called for an existing deployment")

        def replace_namespaced_deployment(self, name, namespace, body):
            self.replace_calls += 1
            if self.replace_calls == 1:
                raise k8s_backend_module.ApiException(status=409, reason="Conflict")
            self.replaced = (name, namespace, body)

    backend = K8sBackend.__new__(K8sBackend)
    backend.apps_v1 = FakeAppsV1()
    monkeypatch.setattr(k8s_backend_module.time, "sleep", lambda _: None)

    backend._replace_deployment_from_manifest("payments", canonical_deployment)

    assert backend.apps_v1.read_calls == 2
    assert backend.apps_v1.replace_calls == 2
    assert backend.apps_v1.replaced[2]["metadata"]["resourceVersion"] == "2"


def test_replace_service_from_manifest_preserves_cluster_ip():
    canonical_service = {
        "apiVersion": "v1",
        "kind": "Service",
        "metadata": {"name": "payment-gateway", "namespace": "payments"},
        "spec": {
            "selector": {"app": "payment-gateway"},
            "ports": [{"port": 80, "targetPort": 80}],
            "type": "ClusterIP",
        },
    }

    class FakeCoreV1:
        def __init__(self):
            self.replaced = []

        def read_namespaced_service(self, name, namespace):
            return SimpleNamespace(
                metadata=SimpleNamespace(resource_version="11"),
                spec=SimpleNamespace(
                    cluster_ip="10.0.0.1",
                    cluster_ips=["10.0.0.1"],
                    ip_families=["IPv4"],
                    ip_family_policy="SingleStack",
                    session_affinity="None",
                    internal_traffic_policy="Cluster",
                    health_check_node_port=None,
                    ports=[],
                ),
            )

        def replace_namespaced_service(self, name, namespace, body):
            self.replaced.append((name, namespace, body))

    backend = K8sBackend.__new__(K8sBackend)
    backend.v1 = FakeCoreV1()

    backend._replace_service_from_manifest("payments", canonical_service)

    assert len(backend.v1.replaced) == 1
    _, namespace, body = backend.v1.replaced[0]
    assert namespace == "payments"
    assert body["metadata"]["resourceVersion"] == "11"
    assert body["spec"]["clusterIP"] == "10.0.0.1"
    assert body["spec"]["clusterIPs"] == ["10.0.0.1"]


def test_recreate_namespace_deployments_recycles_matching_pods():
    canonical_deployment = {
        "apiVersion": "apps/v1",
        "kind": "Deployment",
        "metadata": {"name": "payment-gateway", "namespace": "payments"},
        "spec": {
            "replicas": 2,
            "selector": {"matchLabels": {"app": "payment-gateway"}},
            "template": {
                "metadata": {"labels": {"app": "payment-gateway"}},
                "spec": {"containers": [{"name": "payment-gateway", "image": "nginx:1.25"}]},
            },
        },
    }

    class FakeCoreV1:
        def __init__(self):
            self.selectors = []
            self.deleted_pods = []

        def list_namespaced_pod(self, namespace, label_selector=None):
            self.selectors.append((namespace, label_selector))
            return SimpleNamespace(
                items=[
                    SimpleNamespace(metadata=SimpleNamespace(name="payment-gateway-old-0")),
                    SimpleNamespace(metadata=SimpleNamespace(name="payment-gateway-old-1")),
                ]
            )

        def delete_namespaced_pod(self, name, namespace, body=None, grace_period_seconds=None):
            self.deleted_pods.append(
                (
                    name,
                    namespace,
                    grace_period_seconds,
                    getattr(body, "grace_period_seconds", None),
                )
            )

    class FakeAppsV1:
        def __init__(self):
            self.replaced = []

        def read_namespaced_deployment(self, name, namespace):
            return SimpleNamespace(metadata=SimpleNamespace(resource_version="9"))

        def replace_namespaced_deployment(self, name, namespace, body):
            self.replaced.append((name, namespace, body))

    backend = K8sBackend.__new__(K8sBackend)
    backend.base_registry = SimpleNamespace(
        namespace_resources=lambda namespace: NamespaceResources(
            deployments={"payment-gateway": canonical_deployment},
            services={},
        )
    )
    backend.v1 = FakeCoreV1()
    backend.apps_v1 = FakeAppsV1()

    backend._recreate_namespace_deployments("payments")

    assert backend.apps_v1.replaced[0][1] == "payments"
    assert backend.v1.selectors == [("payments", "app=payment-gateway")]
    assert backend.v1.deleted_pods == [
        ("payment-gateway-old-0", "payments", 0, 0),
        ("payment-gateway-old-1", "payments", 0, 0),
    ]


def test_ensure_worker_namespaces_bootstraps_missing_services_and_deployments():
    canonical_service = {
        "apiVersion": "v1",
        "kind": "Service",
        "metadata": {"name": "payment-gateway", "namespace": "payments-13"},
        "spec": {
            "selector": {"app": "payment-gateway"},
            "ports": [{"port": 80, "targetPort": 80}],
            "type": "ClusterIP",
        },
    }
    canonical_deployment = {
        "apiVersion": "apps/v1",
        "kind": "Deployment",
        "metadata": {"name": "payment-gateway", "namespace": "payments-13"},
        "spec": {
            "replicas": 2,
            "selector": {"matchLabels": {"app": "payment-gateway"}},
            "template": {
                "metadata": {"labels": {"app": "payment-gateway"}},
                "spec": {"containers": [{"name": "payment-gateway", "image": "nginx:1.25"}]},
            },
        },
    }

    class FakeCoreV1:
        def __init__(self):
            self.created_namespaces = []
            self.created_services = []

        def read_namespace(self, namespace):
            raise k8s_backend_module.ApiException(status=404)

        def create_namespace(self, body):
            self.created_namespaces.append(body.metadata.name)

        def read_namespaced_service(self, name, namespace):
            raise k8s_backend_module.ApiException(status=404)

        def create_namespaced_service(self, namespace, body):
            self.created_services.append((namespace, body))

    class FakeAppsV1:
        def __init__(self):
            self.created_deployments = []

        def read_namespaced_deployment(self, name, namespace):
            raise k8s_backend_module.ApiException(status=404)

        def create_namespaced_deployment(self, namespace, body):
            self.created_deployments.append((namespace, body))

    backend = K8sBackend.__new__(K8sBackend)
    backend.app_namespaces = ["payments-13", "frontend-13", "auth-13", "hackathon-13"]
    backend.managed_namespaces = ["payments-13"]
    backend.base_registry = SimpleNamespace(
        namespace_resources=lambda namespace: NamespaceResources(
            deployments={"payment-gateway": canonical_deployment},
            services={"payment-gateway": canonical_service},
        )
    )
    backend.v1 = FakeCoreV1()
    backend.apps_v1 = FakeAppsV1()

    backend._ensure_worker_namespaces()

    assert backend.v1.created_services[0][0] == "payments-13"
    assert backend.apps_v1.created_deployments[0][0] == "payments-13"
    assert "payments-13" in backend.v1.created_namespaces


def test_reset_cluster_retries_once_before_succeeding():
    class StubBackend:
        def __init__(self):
            self.modes = []

        def reset(self, mode="in_place"):
            self.modes.append(mode)
            if len(self.modes) == 1:
                return ResetResult(
                    success=False,
                    blocking_resources=["payments/payment-gateway=Missing"],
                    poll_count=45,
                    mode=mode,
                )
            return ResetResult(
                success=True,
                blocking_resources=[],
                poll_count=3,
                mode=mode,
            )

    env = KubeSreGymEnvironment.__new__(KubeSreGymEnvironment)
    env.backend = StubBackend()

    result = env._reset_cluster()

    assert result.success is True
    assert env.backend.modes == ["in_place", "recreate"]


def test_reset_cluster_raises_after_second_failed_attempt():
    class StubBackend:
        def __init__(self):
            self.modes = []

        def reset(self, mode="in_place"):
            self.modes.append(mode)
            return ResetResult(
                success=False,
                blocking_resources=["payments/payment-gateway=Missing"],
                poll_count=45,
                mode=mode,
            )

    env = KubeSreGymEnvironment.__new__(KubeSreGymEnvironment)
    env.backend = StubBackend()

    with pytest.raises(ResetFailedError, match="Cluster reset failed after 2 attempts"):
        env._reset_cluster()

    assert env.backend.modes == ["in_place", "recreate"]


def test_configure_logging_preserves_existing_handlers():
    root_logger = logging.getLogger()
    original_handlers = list(root_logger.handlers)
    original_level = root_logger.level
    noisy_names = ("httpx", "httpcore", "websockets", "uvicorn.access")
    original_noisy_levels = {name: logging.getLogger(name).level for name in noisy_names}
    handler = logging.StreamHandler()

    try:
        root_logger.handlers[:] = [handler]
        root_logger.setLevel(logging.WARNING)

        configure_logging()

        assert handler in root_logger.handlers
        assert root_logger.level == logging.INFO
        assert logging.getLogger("uvicorn.access").level == logging.WARNING
        assert logging.getLogger("httpx").level == logging.WARNING
    finally:
        root_logger.handlers[:] = original_handlers
        root_logger.setLevel(original_level)
        for name, level in original_noisy_levels.items():
            logging.getLogger(name).setLevel(level)
