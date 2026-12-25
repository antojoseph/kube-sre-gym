"""
Failure injectors — injects real faults into a cluster for SRE training.

Each injector modifies a real K8s deployment to simulate a production incident, and raises if
Kubernetes refuses the change. The values come from constants.py.
"""

import logging

from kubernetes import client
from kubernetes.client.rest import ApiException

from .constants import (
    BAD_COMMANDS,
    BAD_CPU,
    BAD_DATABASE_HOST,
    BAD_LIVENESS_PORT,
    BAD_READINESS_PATH,
    BAD_TAG_SUFFIX,
    HEALTHY_STATE,
    INJECTED_TAINT_KEY,
    OOM_MEMORY,
    QUOTA_NAME,
)
from .node_taints import add_taint

logger = logging.getLogger(__name__)


def remaining_fault(deployment) -> str | None:
    """Name the injected value still present in a live deployment, if any."""
    container = deployment.spec.template.spec.containers[0]
    limits = (container.resources and container.resources.limits) or {}
    requests = (container.resources and container.resources.requests) or {}
    env = {e.name: e.value or "" for e in container.env or []}
    liveness = container.liveness_probe and container.liveness_probe.http_get
    readiness = container.readiness_probe and container.readiness_probe.http_get
    if not deployment.spec.replicas:
        return "scaled to zero"
    if limits.get("memory") == OOM_MEMORY:
        return "memory limit too low"
    if requests.get("cpu") == BAD_CPU:
        return "impossible CPU request"
    if container.image.endswith(BAD_TAG_SUFFIX):
        return "image tag does not exist"
    if container.command in BAD_COMMANDS.values():
        return "broken start command"
    if f"{BAD_DATABASE_HOST}." in env.get("DATABASE_URL", ""):
        return "wrong database host"
    ports = {p.container_port for p in container.ports or []} | {p.name for p in container.ports or []}
    if liveness and liveness.port not in ports:
        return "liveness probe on the wrong port"
    if readiness and readiness.path == BAD_READINESS_PATH:
        return "readiness probe on the wrong path"
    return None


class FailureInjector:
    """Injects failures into a running K8s cluster."""

    def __init__(self, v1: client.CoreV1Api, apps_v1: client.AppsV1Api, cmd_handler):
        self.v1 = v1
        self.apps_v1 = apps_v1
        self.cmd = cmd_handler  # CommandHandler instance for set_resources/set_env

    def inject(self, failure_type: str, params: dict) -> None:
        injectors = {
            "oom_kill": self._inject_oom,
            "crashloop": self._inject_crashloop,
            "image_pull": self._inject_bad_image,
            "bad_config": self._inject_bad_config,
            "resource_quota": self._inject_resource_quota,
            "scale_zero": self._inject_scale_zero,
            "readiness_probe": self._inject_readiness_probe,
            "liveness_kill": self._inject_liveness_kill,
            "pending_resources": self._inject_pending_resources,
            "stuck_rollout": self._inject_bad_image,
            "node_taint": self._inject_node_taint,
        }
        namespace, deployment = params["namespace"], params["deployment"]
        injectors[failure_type](namespace, deployment)
        logger.info("Injected %s on %s in %s", failure_type, deployment, namespace)

    def _edit_container(self, ns: str, deploy: str, edit) -> None:
        d = self.apps_v1.read_namespaced_deployment(deploy, ns)
        edit(d.spec.template.spec.containers[0])
        self.apps_v1.replace_namespaced_deployment(deploy, ns, d)

    @staticmethod
    def _require_success(output: str) -> None:
        if output.lower().startswith("error"):
            raise RuntimeError(output)

    def _delete_pods(self, ns: str, deploy: str) -> None:
        for pod in self.v1.list_namespaced_pod(ns, label_selector=f"app={deploy}").items:
            try:
                self.v1.delete_namespaced_pod(pod.metadata.name, ns)
            except ApiException as exc:
                if exc.status != 404:
                    raise

    def _inject_oom(self, ns: str, deploy: str) -> None:
        self._require_success(
            self.cmd.set_resources([f"deployment/{deploy}", f"--limits=memory={OOM_MEMORY}"], ns)
        )

    def _inject_crashloop(self, ns: str, deploy: str) -> None:
        image = HEALTHY_STATE[ns][deploy]["image"].split(":")[0]
        self._edit_container(ns, deploy, lambda c: setattr(c, "command", BAD_COMMANDS[image]))

    def _inject_bad_image(self, ns: str, deploy: str) -> None:
        image = HEALTHY_STATE[ns][deploy]["image"] + BAD_TAG_SUFFIX
        self._edit_container(ns, deploy, lambda c: setattr(c, "image", image))

    def _inject_bad_config(self, ns: str, deploy: str) -> None:
        url = HEALTHY_STATE[ns][deploy]["env"]["DATABASE_URL"].replace("payment-db.", f"{BAD_DATABASE_HOST}.")
        self._require_success(self.cmd.set_env([f"deployment/{deploy}", f"DATABASE_URL={url}"], ns))

    def _inject_resource_quota(self, ns: str, deploy: str) -> None:
        """Cap pods below current usage, then remove the deployment's pods so they cannot return."""
        allowed = sum(
            not pod.metadata.deletion_timestamp and (pod.metadata.labels or {}).get("app") != deploy
            for pod in self.v1.list_namespaced_pod(ns).items
        )
        quota = client.V1ResourceQuota(
            metadata=client.V1ObjectMeta(name=QUOTA_NAME, namespace=ns),
            spec=client.V1ResourceQuotaSpec(hard={"pods": str(allowed)}),
        )
        try:
            self.v1.create_namespaced_resource_quota(ns, quota)
        except ApiException as exc:
            if exc.status != 409:  # already there when an injection is retried
                raise
        self._delete_pods(ns, deploy)

    def _inject_scale_zero(self, ns: str, deploy: str) -> None:
        self.apps_v1.patch_namespaced_deployment(deploy, ns, {"spec": {"replicas": 0}})

    def _inject_readiness_probe(self, ns: str, deploy: str) -> None:
        def edit(container):
            container.readiness_probe = client.V1Probe(
                http_get=client.V1HTTPGetAction(
                    path=BAD_READINESS_PATH, port=container.ports[0].container_port
                ),
                initial_delay_seconds=1,
                period_seconds=2,
            )

        self._edit_container(ns, deploy, edit)

    def _inject_liveness_kill(self, ns: str, deploy: str) -> None:
        probe = client.V1Probe(
            http_get=client.V1HTTPGetAction(path="/", port=BAD_LIVENESS_PORT),
            initial_delay_seconds=2,
            period_seconds=3,
            failure_threshold=1,
        )
        self._edit_container(ns, deploy, lambda c: setattr(c, "liveness_probe", probe))

    def _inject_pending_resources(self, ns: str, deploy: str) -> None:
        self._require_success(
            self.cmd.set_resources(
                [f"deployment/{deploy}", f"--requests=cpu={BAD_CPU}", f"--limits=cpu={BAD_CPU}"], ns
            )
        )

    def _inject_node_taint(self, ns: str, deploy: str) -> None:
        """Taint the node, then remove the deployment's pods so they have to reschedule."""
        taint = client.V1Taint(key=INJECTED_TAINT_KEY, value="planned", effect="NoSchedule")
        for node in self.v1.list_node().items:
            add_taint(self.v1, node.metadata.name, taint)
        self._delete_pods(ns, deploy)
