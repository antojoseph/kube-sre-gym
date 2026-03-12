from datetime import datetime, timezone
from types import SimpleNamespace

from server.k8s_commands import CommandHandler
from server.kube_sre_gym_environment import KubeSreGymEnvironment


def _pod(namespace: str, name: str):
    container_status = SimpleNamespace(ready=True, restart_count=0, state=None, last_state=None)
    return SimpleNamespace(
        metadata=SimpleNamespace(
            namespace=namespace,
            name=name,
            creation_timestamp=datetime.now(timezone.utc),
        ),
        spec=SimpleNamespace(containers=[SimpleNamespace(name="app")]),
        status=SimpleNamespace(
            phase="Running",
            container_statuses=[container_status],
        ),
    )


class FakeCoreV1:
    def __init__(self):
        self.pods_by_namespace = {
            "payments-1": [_pod("payments-1", "payment-api-a")],
            "auth-1": [_pod("auth-1", "auth-service-a")],
            "auth-2": [_pod("auth-2", "auth-service-b")],
        }

    def list_namespaced_pod(self, namespace):
        return SimpleNamespace(items=self.pods_by_namespace.get(namespace, []))

    def list_pod_for_all_namespaces(self):
        raise AssertionError("worker-local `-A` should not hit the cluster-wide pod listing")


class FakeAppsV1:
    pass


def test_get_pods_all_namespaces_is_scoped_to_worker_namespaces():
    handler = CommandHandler(
        FakeCoreV1(),
        FakeAppsV1(),
        app_namespaces=["payments-1", "auth-1"],
    )

    output = handler.dispatch("get", ["pods"], "__all__")

    assert "payments-1" in output
    assert "auth-1" in output
    assert "auth-2" not in output


class FakeBackend:
    def __init__(self):
        self.app_namespaces = ["payments-1", "frontend-1", "hackathon-1"]
        self.calls = []

    def execute(self, command: str) -> str:
        self.calls.append(command)
        responses = {
            "kubectl get pods -n payments-1": "payments pods",
            "kubectl get pods -n frontend-1": "No resources found.",
            "kubectl get pods -n hackathon-1": "No resources found.",
            "kubectl get events -n payments-1": "payments events",
        }
        return responses[command]


def test_cluster_summary_uses_worker_local_pods_and_affected_namespace_events():
    env = object.__new__(KubeSreGymEnvironment)
    env.backend = FakeBackend()
    env.scenario = SimpleNamespace(namespace="payments-1")

    summary = env._build_cluster_summary(include_events=True)

    assert "=== PAYMENTS-1 PODS ===" in summary
    assert "payments pods" in summary
    assert "payments events" in summary
    assert "frontend-1" not in summary
    assert env.backend.calls == [
        "kubectl get pods -n payments-1",
        "kubectl get pods -n frontend-1",
        "kubectl get pods -n hackathon-1",
        "kubectl get events -n payments-1",
    ]
