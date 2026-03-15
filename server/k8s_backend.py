"""
Kubernetes API backend — auth, command dispatch, cluster reset, and health checks.

Command execution is delegated to k8s_commands.CommandHandler.
Failure injection is delegated to k8s_injectors.FailureInjector.
"""

import os
import logging
import subprocess
import time
from dataclasses import dataclass

from kubernetes import client, config
from kubernetes.client.rest import ApiException

from .constants import APP_NAMESPACES, HEALTHY_STATE, RESET_POLL_INTERVAL, RESET_MAX_POLLS, INJECTED_TAINT_KEY, WORKER_ID
from .k8s_commands import CommandHandler, _pod_status
from .k8s_injectors import FailureInjector

logger = logging.getLogger(__name__)


@dataclass
class ResetResult:
    success: bool
    unhealthy_pods: list[str]
    poll_count: int


def _load_token_auth(endpoint: str, ca_cert_b64: str, token: str):
    """Authenticate to K8s with a bearer token + CA cert.

    Works anywhere — Docker, HF Spaces, Colab, H100. No GCP SDK needed.
    """
    import tempfile
    import base64
    import urllib3

    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

    configuration = client.Configuration()
    configuration.host = endpoint.strip()
    configuration.api_key = {"BearerToken": token.strip()}
    configuration.api_key_prefix = {"BearerToken": "Bearer"}

    # Try CA cert; fall back to insecure if it fails (HF Spaces may mangle the value)
    ca_cert_b64 = ca_cert_b64.strip()
    try:
        ca_cert = base64.b64decode(ca_cert_b64)
        ca_path = tempfile.NamedTemporaryFile(delete=False, suffix=".pem")
        ca_path.write(ca_cert)
        ca_path.close()
        configuration.ssl_ca_cert = ca_path.name
        logger.info(f"K8s CA cert loaded ({len(ca_cert)} bytes)")
    except Exception as e:
        logger.warning(f"Failed to decode K8S_CA_CERT ({e}), falling back to insecure TLS")
        configuration.verify_ssl = False

    client.Configuration.set_default(configuration)


class K8sBackend:
    """Gateway to a live Kubernetes cluster.

    Auth:  Token-based (GKE) or in-cluster (when running inside K8s).
    Commands:  Delegated to CommandHandler (k8s_commands.py).
    Injection: Delegated to FailureInjector (k8s_injectors.py).
    Reset:     Patches deployments back to HEALTHY_STATE.
    """

    def __init__(self):
        self.manifests_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "sample_app")
        self.app_namespaces = APP_NAMESPACES

        # Auth priority: kubeconfig > in-cluster > token-based
        # kubeconfig has full RBAC (dev/Jupyter), token may have limited permissions
        try:
            config.load_kube_config()
            logger.info("K8s auth: kubeconfig")
        except config.ConfigException:
            try:
                config.load_incluster_config()
                logger.info("K8s auth: in-cluster")
            except config.ConfigException:
                endpoint = os.environ.get("K8S_ENDPOINT")
                ca_cert_b64 = os.environ.get("K8S_CA_CERT")
                token = os.environ.get("K8S_TOKEN")
                if endpoint and ca_cert_b64 and token:
                    _load_token_auth(endpoint, ca_cert_b64, token)
                    logger.info(f"K8s auth: token-based ({endpoint})")
                else:
                    raise RuntimeError(
                        "No K8s auth available. Set kubeconfig, run in-cluster, "
                        "or set K8S_ENDPOINT + K8S_TOKEN + K8S_CA_CERT env vars."
                    )

        self.v1 = client.CoreV1Api()
        self.apps_v1 = client.AppsV1Api()

        # Ensure worker namespaces exist (for parallel training)
        if WORKER_ID > 0:
            self._ensure_worker_namespaces()

        self.commands = CommandHandler(self.v1, self.apps_v1, app_namespaces=self.app_namespaces)
        self.injector = FailureInjector(self.v1, self.apps_v1, self.commands)

    def _ensure_worker_namespaces(self):
        """Create worker-suffixed namespaces and deploy base manifests into them.

        Called only for WORKER_ID > 0. Worker 0 uses the original namespaces
        which are created by the deploy_all.sh script.
        """
        for ns in self.app_namespaces:
            try:
                self.v1.read_namespace(ns)
                logger.info(f"Worker {WORKER_ID}: namespace '{ns}' already exists")
            except ApiException:
                self.v1.create_namespace(
                    client.V1Namespace(metadata=client.V1ObjectMeta(name=ns))
                )
                logger.info(f"Worker {WORKER_ID}: created namespace '{ns}'")

        # Bootstrap deployments from HEALTHY_STATE into the new namespaces.
        # This creates the same deployments as sample_app/base/ but in
        # worker-suffixed namespaces.
        for ns, deployments in HEALTHY_STATE.items():
            for deploy_name, spec in deployments.items():
                try:
                    self.apps_v1.read_namespaced_deployment(deploy_name, ns)
                    continue  # already exists
                except ApiException:
                    pass

                container = client.V1Container(
                    name=spec["container_name"],
                    image=spec["image"],
                    resources=client.V1ResourceRequirements(
                        requests=dict(spec.get("requests", {"cpu": "50m", "memory": "64Mi"})),
                        limits={"memory": spec["memory_limit"]},
                    ),
                )
                if spec.get("command"):
                    container.command = spec["command"]
                if spec.get("args"):
                    container.args = spec["args"]
                if spec.get("env"):
                    container.env = [
                        client.V1EnvVar(name=k, value=v)
                        for k, v in spec["env"].items()
                    ]
                if spec.get("liveness_probe"):
                    p = spec["liveness_probe"]
                    container.liveness_probe = client.V1Probe(
                        http_get=client.V1HTTPGetAction(path=p["path"], port=p["port"]),
                        initial_delay_seconds=10, period_seconds=10,
                    )

                deploy = client.V1Deployment(
                    metadata=client.V1ObjectMeta(name=deploy_name, namespace=ns),
                    spec=client.V1DeploymentSpec(
                        replicas=spec["replicas"],
                        selector=client.V1LabelSelector(
                            match_labels={"app": deploy_name},
                        ),
                        template=client.V1PodTemplateSpec(
                            metadata=client.V1ObjectMeta(labels={"app": deploy_name}),
                            spec=client.V1PodSpec(containers=[container]),
                        ),
                    ),
                )
                self.apps_v1.create_namespaced_deployment(ns, deploy)
                logger.info(f"Worker {WORKER_ID}: created deployment '{deploy_name}' in '{ns}'")

    def execute(self, command: str) -> str:
        """Parse and execute a kubectl-style command on the real cluster."""
        cmd = command.strip()
        if cmd.startswith("kubectl "):
            cmd = cmd[8:]

        parts = cmd.split()
        if not parts:
            return "error: empty command"

        verb = parts[0]
        ns = self._parse_namespace(parts)

        # Strip namespace flags from parts before passing to handler
        cleaned = []
        skip = False
        for p in parts[1:]:
            if skip:
                skip = False
                continue
            if p == "-n":
                skip = True
                continue
            if p in ("--all-namespaces", "-A"):
                continue
            cleaned.append(p)

        try:
            return self.commands.dispatch(verb, cleaned, ns, raw_cmd=cmd)
        except ApiException as e:
            return f"Error from server ({e.reason}): {e.body}"
        except Exception as e:
            logger.error(f"Execute error: {e}", exc_info=True)
            return f"ERROR: {str(e)}"

    def inject_failure(self, failure_type: str, params: dict) -> str:
        """Inject a real failure into the GKE cluster."""
        return self.injector.inject(failure_type, params)

    def _collect_reset_health(self, reset_namespaces: list[str]) -> dict:
        health = {}
        for ns in reset_namespaces:
            try:
                pods = self.v1.list_namespaced_pod(ns)
            except ApiException:
                health[ns] = {}
                continue

            namespace_health = {}
            for pod in pods.items:
                ready = all(
                    cs.ready for cs in (pod.status.container_statuses or [])
                ) if pod.status.container_statuses else False
                namespace_health[pod.metadata.name] = {
                    "status": _pod_status(pod),
                    "ready": ready,
                }
            health[ns] = namespace_health
        return health

    def _find_reset_unhealthy_pods(self, reset_namespaces: list[str], health: dict) -> list[str]:
        unhealthy = []
        for ns in reset_namespaces:
            pods = health.get(ns, {})
            healthy_pod_count = 0
            for pod_name, info in pods.items():
                status = info["status"]
                ready = info["ready"]
                if status == "Completed":
                    healthy_pod_count += 1
                    continue
                if status == "Running" and ready:
                    healthy_pod_count += 1
                    continue
                if status == "Terminating":
                    continue
                detail = "Running/NotReady" if status == "Running" else status
                unhealthy.append(f"{ns}/{pod_name}={detail}")

            expected_pods = sum(spec["replicas"] for spec in HEALTHY_STATE.get(ns, {}).values())
            if healthy_pod_count < expected_pods:
                unhealthy.append(f"{ns}/<ready-pods>={healthy_pod_count}/{expected_pods}")
        return unhealthy

    def _wait_for_reset_readiness(self, reset_namespaces: list[str]) -> ResetResult:
        unhealthy: list[str] = []
        for poll in range(RESET_MAX_POLLS):
            health = self._collect_reset_health(reset_namespaces)
            unhealthy = self._find_reset_unhealthy_pods(reset_namespaces, health)
            if not unhealthy:
                logger.info("Cluster reset complete — all pods healthy (poll %s)", poll + 1)
                return ResetResult(success=True, unhealthy_pods=[], poll_count=poll + 1)
            if poll % 5 == 4:
                logger.info("Reset poll %s: waiting on %s", poll + 1, unhealthy[:3])
            time.sleep(RESET_POLL_INTERVAL)

        logger.warning("Cluster reset timed out — unhealthy: %s", unhealthy[:5])
        return ResetResult(success=False, unhealthy_pods=unhealthy, poll_count=RESET_MAX_POLLS)

    def reset(self) -> ResetResult:
        """Reset cluster to healthy state.

        Uses HEALTHY_STATE to patch deployments back to known-good config via K8s API.
        For hackathon namespace (not in HEALTHY_STATE), falls back to kubectl apply.
        Also clears injected resource quotas, node taints, and network policies.
        """
        # Step 0: Remove injected node taints BEFORE anything else.
        # If a taint is present, no new pods can schedule.
        try:
            nodes = self.v1.list_node()
            for node in nodes.items:
                if node.spec.taints:
                    cleaned = [t for t in node.spec.taints if t.key != INJECTED_TAINT_KEY]
                    if len(cleaned) != len(node.spec.taints):
                        body = {"spec": {"taints": cleaned if cleaned else None}}
                        self.v1.patch_node(node.metadata.name, body)
                        logger.info(f"Removed {INJECTED_TAINT_KEY} taint from {node.metadata.name}")
        except ApiException as e:
            logger.warning(f"Failed to clean node taints: {e.reason}")

        # Step 1: Reset core namespaces (payments, frontend, auth) via HEALTHY_STATE
        for ns, deployments in HEALTHY_STATE.items():
            try:
                self.v1.read_namespace(ns)
            except ApiException:
                logger.warning(f"Namespace '{ns}' not found — skipping reset for it")
                continue

            for deploy_name, spec in deployments.items():
                try:
                    deploy = self.apps_v1.read_namespaced_deployment(deploy_name, ns)
                except ApiException:
                    logger.warning(f"Deployment '{deploy_name}' not found in '{ns}' — skipping")
                    continue

                try:
                    liveness_spec = spec.get("liveness_probe")
                    readiness_spec = spec.get("readiness_probe")
                    req_spec = spec.get("requests", {"cpu": "50m", "memory": "64Mi"})
                    for c in deploy.spec.template.spec.containers:
                        c.image = spec["image"]
                        if not c.resources:
                            c.resources = client.V1ResourceRequirements()
                        c.resources.limits = {"memory": spec["memory_limit"]}
                        c.resources.requests = dict(req_spec)
                        c.env = [client.V1EnvVar(name=k, value=v)
                                 for k, v in spec["env"].items()]
                        c.command = spec.get("command")
                        c.args = spec.get("args")
                        # Restore liveness probe
                        if liveness_spec:
                            c.liveness_probe = client.V1Probe(
                                http_get=client.V1HTTPGetAction(
                                    path=liveness_spec["path"],
                                    port=liveness_spec["port"],
                                ),
                                initial_delay_seconds=10,
                                period_seconds=10,
                            )
                        elif c.liveness_probe:
                            c.liveness_probe = None
                        # Restore readiness probe
                        if readiness_spec:
                            c.readiness_probe = client.V1Probe(
                                http_get=client.V1HTTPGetAction(
                                    path=readiness_spec["path"],
                                    port=readiness_spec["port"],
                                ),
                                initial_delay_seconds=3,
                                period_seconds=5,
                            )
                        elif c.readiness_probe:
                            c.readiness_probe = None

                    deploy.spec.replicas = spec["replicas"]
                    # Restore default rolling update strategy
                    deploy.spec.strategy = client.V1DeploymentStrategy(
                        type="RollingUpdate",
                        rolling_update=client.V1RollingUpdateDeployment(
                            max_unavailable="25%",
                            max_surge="25%",
                        ),
                    )
                    self.apps_v1.replace_namespaced_deployment(deploy_name, ns, deploy)
                    logger.info(f"Reset {deploy_name} in {ns} to healthy state")
                except ApiException as e:
                    logger.error(f"Failed to reset {deploy_name} in {ns}: {e.reason}")

            # Trigger a rollout restart so the deployment controller gradually replaces
            # pods with the new (patched) spec. This avoids the pod count spike from
            # deleting all pods at once, which was causing "Too many pods" scheduling
            # failures with 8 parallel workers.
            for deploy_name_restart in deployments:
                try:
                    self.commands.rollout_restart(deploy_name_restart, ns)
                except Exception:
                    pass

            # Clean up injected resource quotas
            try:
                quotas = self.v1.list_namespaced_resource_quota(ns)
                for q in quotas.items:
                    self.v1.delete_namespaced_resource_quota(q.metadata.name, ns)
                    logger.info(f"Removed quota '{q.metadata.name}' from {ns}")
            except ApiException:
                pass

            # Clean up injected network policies
            try:
                net_v1 = client.NetworkingV1Api()
                policies = net_v1.list_namespaced_network_policy(ns)
                for p in policies.items:
                    net_v1.delete_namespaced_network_policy(p.metadata.name, ns)
                    logger.info(f"Removed networkpolicy '{p.metadata.name}' from {ns}")
            except ApiException:
                pass

        # Step 2: Reset hackathon namespace via manifests (if present)
        base_dir = os.path.join(self.manifests_dir, "base", "hackathon")
        if os.path.exists(base_dir):
            ns_file = os.path.join(self.manifests_dir, "namespaces.yaml")
            if os.path.exists(ns_file):
                subprocess.run(["kubectl", "apply", "-f", ns_file],
                               capture_output=True, timeout=30)
            subprocess.run(["kubectl", "apply", "-R", "-f", base_dir],
                           capture_output=True, timeout=60)

        reset_namespaces = list(HEALTHY_STATE.keys())
        return self._wait_for_reset_readiness(reset_namespaces)

    def check_health(self) -> dict:
        """Return {namespace: {pod_name: status}} for all app namespaces."""
        health = {}
        for ns in self.app_namespaces:
            try:
                pods = self.v1.list_namespaced_pod(ns)
                health[ns] = {
                    p.metadata.name: _pod_status(p)
                    for p in pods.items
                }
            except ApiException as e:
                logger.error(f"check_health: failed to list pods in '{ns}': {e.reason}")
                health[ns] = {}
        return health

    def check_health_detailed(self) -> dict:
        """Return {namespace: {pod_name: {status, restarts, oom_killed, ready}}} for all app namespaces.

        Used by the environment to detect OOM-flapping pods that briefly appear Running
        before getting killed again, and pods that are Running but not Ready
        (e.g., broken readiness probe).
        """
        health = {}
        for ns in self.app_namespaces:
            try:
                pods = self.v1.list_namespaced_pod(ns)
                health[ns] = {}
                for p in pods.items:
                    restarts = sum(
                        (cs.restart_count or 0)
                        for cs in (p.status.container_statuses or [])
                    )
                    oom_killed = any(
                        cs.last_state and cs.last_state.terminated
                        and cs.last_state.terminated.reason == "OOMKilled"
                        for cs in (p.status.container_statuses or [])
                    )
                    ready = all(
                        cs.ready for cs in (p.status.container_statuses or [])
                    ) if p.status.container_statuses else False
                    health[ns][p.metadata.name] = {
                        "status": _pod_status(p),
                        "restarts": restarts,
                        "oom_killed": oom_killed,
                        "ready": ready,
                    }
            except ApiException as e:
                logger.error(f"check_health_detailed: failed for '{ns}': {e.reason}")
                health[ns] = {}
        return health

    @staticmethod
    def _parse_namespace(parts: list[str]) -> str | None:
        for i, p in enumerate(parts):
            if p == "-n" and i + 1 < len(parts):
                return parts[i + 1]
        if "--all-namespaces" in parts or "-A" in parts:
            return "__all__"
        return None
