"""
Failure injectors — injects real faults into a GKE cluster for SRE training.

Each injector modifies a real K8s deployment to simulate a production incident.
The CommandHandler's set_resources/set_image/set_env methods are reused where possible.

Container names are looked up from HEALTHY_STATE to match actual deployment specs.
"""

import logging
import time

from kubernetes import client
from kubernetes.client.rest import ApiException

from .constants import INJECT_WAIT_DEFAULT, HEALTHY_STATE, INJECTED_TAINT_KEY

logger = logging.getLogger(__name__)


def _get_container_name(ns: str, deploy: str) -> str:
    """Look up the container name from HEALTHY_STATE, falling back to deploy name."""
    ns_state = HEALTHY_STATE.get(ns, {})
    deploy_state = ns_state.get(deploy, {})
    return deploy_state.get("container_name", deploy)


class FailureInjector:
    """Injects failures into a running K8s cluster."""

    def __init__(self, v1: client.CoreV1Api, apps_v1: client.AppsV1Api, cmd_handler):
        self.v1 = v1
        self.apps_v1 = apps_v1
        self.cmd = cmd_handler  # CommandHandler instance for set_resources/set_env/etc.

    def inject(self, failure_type: str, params: dict) -> str:
        """Inject a failure by type. Returns a status message."""
        ns = params.get("namespace", "payments")
        deploy = params.get("deployment", "payment-api")

        injectors = {
            "oom_kill": self._inject_oom,
            "crashloop": self._inject_crashloop,
            "image_pull": self._inject_image_pull,
            "bad_config": self._inject_bad_config,
            "resource_quota": self._inject_resource_quota,
            "scale_zero": self._inject_scale_zero,
            "readiness_probe": self._inject_readiness_probe,
            "liveness_kill": self._inject_liveness_kill,
            "pending_resources": self._inject_pending_resources,
            "stuck_rollout": self._inject_stuck_rollout,
            "node_taint": self._inject_node_taint,
        }
        fn = injectors.get(failure_type)
        if not fn:
            return f"Unknown failure type: {failure_type}"
        return fn(ns, deploy)

    def _inject_oom(self, ns: str, deploy: str) -> str:
        container_name = _get_container_name(ns, deploy)
        self.cmd.set_resources(
            [f"deployment/{deploy}", "-c", container_name, "--limits=memory=4Mi"], ns)
        time.sleep(INJECT_WAIT_DEFAULT)
        return f"Injected OOMKill on {deploy} in {ns}"

    def _inject_crashloop(self, ns: str, deploy: str) -> str:
        try:
            d = self.apps_v1.read_namespaced_deployment(deploy, ns)
            d.spec.template.spec.containers[0].command = ["sh", "-c", "exit 1"]
            self.apps_v1.replace_namespaced_deployment(deploy, ns, d)
            time.sleep(10)
            return f"Injected CrashLoopBackOff on {deploy} in {ns}"
        except ApiException as e:
            return f"Error injecting crashloop: {e.reason}"

    def _inject_image_pull(self, ns: str, deploy: str) -> str:
        try:
            d = self.apps_v1.read_namespaced_deployment(deploy, ns)
            d.spec.template.spec.containers[0].image = "nginx:nonexistent-tag-99999"
            self.apps_v1.replace_namespaced_deployment(deploy, ns, d)
            time.sleep(5)
            return f"Injected ImagePullBackOff on {deploy} in {ns}"
        except ApiException as e:
            return f"Error: {e.reason}"

    def _inject_bad_config(self, ns: str, deploy: str) -> str:
        # payment-worker checks DATABASE_URL, not DB_HOST
        if deploy == "payment-worker":
            self.cmd.set_env([f"deployment/{deploy}",
                              "DATABASE_URL=postgres://wrong-host.invalid:5432/payments"], ns)
        else:
            self.cmd.set_env([f"deployment/{deploy}", "DB_HOST=wrong-host.invalid.local"], ns)
        time.sleep(INJECT_WAIT_DEFAULT)
        return f"Injected bad config on {deploy} in {ns}"

    def _inject_resource_quota(self, ns: str, _deploy: str) -> str:
        quota = client.V1ResourceQuota(
            metadata=client.V1ObjectMeta(name="tight-quota", namespace=ns),
            spec=client.V1ResourceQuotaSpec(hard={"pods": "1", "requests.memory": "32Mi"}),
        )
        try:
            self.v1.create_namespaced_resource_quota(ns, quota)
            return f"Injected tight ResourceQuota in {ns}"
        except ApiException as e:
            return f"Error: {e.reason}"

    def _inject_scale_zero(self, ns: str, deploy: str) -> str:
        try:
            d = self.apps_v1.read_namespaced_deployment(deploy, ns)
            d.spec.replicas = 0
            self.apps_v1.replace_namespaced_deployment(deploy, ns, d)
            time.sleep(5)
            return f"Injected scale-to-zero on {deploy} in {ns}"
        except ApiException as e:
            return f"Error: {e.reason}"

    def _inject_readiness_probe(self, ns: str, deploy: str) -> str:
        """Add a readiness probe on a nonexistent path — pods Running but 0/1 Ready."""
        try:
            d = self.apps_v1.read_namespaced_deployment(deploy, ns)
            d.spec.template.spec.containers[0].readiness_probe = client.V1Probe(
                http_get=client.V1HTTPGetAction(
                    path="/healthz/nonexistent",
                    port=d.spec.template.spec.containers[0].ports[0].container_port
                    if d.spec.template.spec.containers[0].ports
                    else 80,
                ),
                initial_delay_seconds=1,
                period_seconds=2,
                failure_threshold=1,
            )
            self.apps_v1.replace_namespaced_deployment(deploy, ns, d)
            time.sleep(INJECT_WAIT_DEFAULT)
            return f"Injected broken readiness probe on {deploy} in {ns}"
        except ApiException as e:
            return f"Error injecting readiness probe: {e.reason}"

    def _inject_liveness_kill(self, ns: str, deploy: str) -> str:
        """Add a liveness probe on a wrong port — kubelet kills healthy pods.

        The pod starts fine and logs show clean startup, but kubelet kills it
        because the liveness probe targets a port nothing listens on. Looks
        like CrashLoopBackOff but with a different root cause.
        """
        try:
            d = self.apps_v1.read_namespaced_deployment(deploy, ns)
            # Pick a port that no container listens on
            d.spec.template.spec.containers[0].liveness_probe = client.V1Probe(
                http_get=client.V1HTTPGetAction(path="/", port=9999),
                initial_delay_seconds=2,
                period_seconds=3,
                failure_threshold=1,
            )
            self.apps_v1.replace_namespaced_deployment(deploy, ns, d)
            time.sleep(12)  # wait for probe to kill pod at least once
            return f"Injected aggressive liveness probe on wrong port for {deploy} in {ns}"
        except ApiException as e:
            return f"Error injecting liveness kill: {e.reason}"

    def _inject_pending_resources(self, ns: str, deploy: str) -> str:
        """Set CPU/memory requests impossibly high — pod can't schedule."""
        try:
            d = self.apps_v1.read_namespaced_deployment(deploy, ns)
            for c in d.spec.template.spec.containers:
                if not c.resources:
                    c.resources = client.V1ResourceRequirements()
                c.resources.requests = {"cpu": "100", "memory": "512Gi"}
                # Limits must be >= requests
                c.resources.limits = {"cpu": "100", "memory": "512Gi"}
            self.apps_v1.replace_namespaced_deployment(deploy, ns, d)
            time.sleep(INJECT_WAIT_DEFAULT)
            return f"Injected impossible resource requests on {deploy} in {ns}"
        except ApiException as e:
            return f"Error injecting pending resources: {e.reason}"

    def _inject_stuck_rollout(self, ns: str, deploy: str) -> str:
        """Set maxUnavailable=0 + bad image — old pods keep serving, new pod stuck.

        The deployment strategy prevents old pods from being killed, so the
        service stays partially up. But the new pod can't pull its image,
        so the rollout is frozen. Agent sees mix of Running + ImagePullBackOff.
        """
        container_name = _get_container_name(ns, deploy)
        try:
            d = self.apps_v1.read_namespaced_deployment(deploy, ns)
            # Set strategy so old pods stay alive
            d.spec.strategy = client.V1DeploymentStrategy(
                type="RollingUpdate",
                rolling_update=client.V1RollingUpdateDeployment(
                    max_unavailable=0,
                    max_surge=1,
                ),
            )
            # Set a bad image to make the new pod fail
            for c in d.spec.template.spec.containers:
                if c.name == container_name:
                    c.image = f"{c.image.split(':')[0]}:v99.99.99-nonexistent"
            self.apps_v1.replace_namespaced_deployment(deploy, ns, d)
            time.sleep(10)
            return f"Injected stuck rollout on {deploy} in {ns}"
        except ApiException as e:
            return f"Error injecting stuck rollout: {e.reason}"

    def _inject_node_taint(self, ns: str, deploy: str) -> str:
        """Taint node with NoSchedule, then delete target pods.

        Existing pods are deleted so they need to reschedule. But the taint
        prevents new pods from scheduling → stuck Pending. Agent must find
        the taint via describe node and remove it.
        """
        try:
            nodes = self.v1.list_node()
            if not nodes.items:
                return "Error: no nodes found"
            node = nodes.items[0]
            node_name = node.metadata.name

            # Add taint via patch (safer than replace)
            taint = {"key": INJECTED_TAINT_KEY, "value": "injected", "effect": "NoSchedule"}
            existing_taints = []
            if node.spec.taints:
                existing_taints = [
                    {"key": t.key, "value": t.value, "effect": t.effect}
                    for t in node.spec.taints
                ]
            existing_taints.append(taint)
            self.v1.patch_node(node_name, {"spec": {"taints": existing_taints}})
            logger.info(f"Tainted node {node_name} with {INJECTED_TAINT_KEY}:NoSchedule")

            # Delete target deployment's pods so they must reschedule
            pods = self.v1.list_namespaced_pod(ns, label_selector=f"app={deploy}")
            for p in pods.items:
                try:
                    self.v1.delete_namespaced_pod(p.metadata.name, ns)
                except ApiException:
                    pass

            time.sleep(INJECT_WAIT_DEFAULT)
            return f"Injected node taint on {node_name}, deleted {deploy} pods in {ns}"
        except ApiException as e:
            return f"Error injecting node taint: {e.reason}"

