"""
Kubernetes API backend — auth, command dispatch, cluster reset, and health checks.

Command execution is delegated to k8s_commands.CommandHandler.
Failure injection is delegated to k8s_injectors.FailureInjector.
"""

import copy
import logging
import os
import subprocess
import time
from dataclasses import dataclass

from kubernetes import client, config
from kubernetes.client.rest import ApiException

from .base_manifest_registry import BaseManifestRegistry
from .constants import APP_NAMESPACES, RESET_POLL_INTERVAL, RESET_MAX_POLLS, INJECTED_TAINT_KEY, WORKER_ID, HEALTHY_STATE, ROLLOUT_PENDING
from .node_taints import remove_taint
from .k8s_commands import CommandHandler, _pod_status
from .k8s_injectors import FailureInjector, remaining_fault
from .worker_namespace import rewrite_worker_command

logger = logging.getLogger(__name__)


@dataclass
class ResetResult:
    success: bool
    blocking_resources: list[str]
    poll_count: int
    mode: str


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
    Reset:     Restores managed resources from sample_app/base/.
    """

    def __init__(self):
        self.manifests_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "sample_app")
        self.app_namespaces = APP_NAMESPACES
        self.base_registry = BaseManifestRegistry(self.manifests_dir)
        self.managed_namespaces = [
            self._worker_namespace(namespace)
            for namespace in self.base_registry.base_namespaces
        ]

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

    def _worker_namespace(self, base_namespace: str) -> str:
        if WORKER_ID <= 0:
            return base_namespace
        return f"{base_namespace}-{WORKER_ID}"

    def _ensure_namespace_exists(self, namespace: str) -> None:
        try:
            self.v1.read_namespace(namespace)
        except ApiException as exc:
            if exc.status != 404:
                raise
            self.v1.create_namespace(
                client.V1Namespace(metadata=client.V1ObjectMeta(name=namespace))
            )
            logger.info(f"Worker {WORKER_ID}: created namespace '{namespace}'")

    def _ensure_worker_namespaces(self):
        """Create worker-suffixed namespaces and deploy base manifests into them.

        Called only for WORKER_ID > 0. Worker 0 uses the original namespaces
        which are created by the deploy_all.sh script.
        """
        for namespace in self.app_namespaces:
            try:
                self.v1.read_namespace(namespace)
                logger.info(f"Worker {WORKER_ID}: namespace '{namespace}' already exists")
            except ApiException as exc:
                if exc.status != 404:
                    raise
                self._ensure_namespace_exists(namespace)

        for namespace in self.managed_namespaces:
            resources = self.base_registry.namespace_resources(namespace)
            for service_name, service_body in resources.services.items():
                try:
                    self.v1.read_namespaced_service(service_name, namespace)
                except ApiException as exc:
                    if exc.status != 404:
                        raise
                    self.v1.create_namespaced_service(namespace, service_body)
                    logger.info(
                        "Worker %s: created service '%s' in '%s'",
                        WORKER_ID,
                        service_name,
                        namespace,
                    )

            for deploy_name, deploy_body in resources.deployments.items():
                try:
                    self.apps_v1.read_namespaced_deployment(deploy_name, namespace)
                except ApiException as exc:
                    if exc.status != 404:
                        raise
                    self.apps_v1.create_namespaced_deployment(namespace, deploy_body)
                    logger.info(
                        "Worker %s: created deployment '%s' in '%s'",
                        WORKER_ID,
                        deploy_name,
                        namespace,
                    )

    def execute(self, command: str) -> str:
        """Parse and execute a kubectl-style command on the real cluster."""
        cmd = rewrite_worker_command(command.strip())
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
            if p in ("-n", "--namespace"):
                skip = True
                continue
            if p.startswith("--namespace="):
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

    def inject_failure(self, failure_type: str, params: dict) -> None:
        """Inject a real failure into the GKE cluster."""
        self.injector.inject(failure_type, params)

    def _cleanup_node_taints(self) -> None:
        try:
            nodes = self.v1.list_node()
            for node in nodes.items:
                # Only this worker's taint: the others may be mid-episode on the same node.
                if remove_taint(self.v1, node.metadata.name, INJECTED_TAINT_KEY):
                    logger.info(f"Removed {INJECTED_TAINT_KEY} taint from {node.metadata.name}")
        except ApiException as e:
            logger.warning(f"Failed to clean node taints: {e.reason}")

    def _cleanup_namespaced_fault_artifacts(self, namespace: str) -> None:
        try:
            quotas = self.v1.list_namespaced_resource_quota(namespace)
            for quota in quotas.items:
                self.v1.delete_namespaced_resource_quota(quota.metadata.name, namespace)
                logger.info("Removed quota '%s' from %s", quota.metadata.name, namespace)
        except ApiException:
            pass

        try:
            net_v1 = client.NetworkingV1Api()
            policies = net_v1.list_namespaced_network_policy(namespace)
            for policy in policies.items:
                net_v1.delete_namespaced_network_policy(policy.metadata.name, namespace)
                logger.info("Removed networkpolicy '%s' from %s", policy.metadata.name, namespace)
        except ApiException:
            pass

    @staticmethod
    def _label_selector(match_labels: dict[str, str]) -> str:
        return ",".join(f"{key}={value}" for key, value in sorted(match_labels.items()))

    def _replace_deployment_from_manifest(self, namespace: str, deployment_body: dict) -> None:
        deploy_name = deployment_body["metadata"]["name"]
        for attempt in range(5):
            try:
                live_deployment = self.apps_v1.read_namespaced_deployment(deploy_name, namespace)
            except ApiException as exc:
                if exc.status != 404:
                    raise
                self.apps_v1.create_namespaced_deployment(namespace, deployment_body)
                logger.info("Created deployment '%s' in %s", deploy_name, namespace)
                return

            body = copy.deepcopy(deployment_body)
            body.setdefault("metadata", {})["resourceVersion"] = live_deployment.metadata.resource_version
            try:
                self.apps_v1.replace_namespaced_deployment(deploy_name, namespace, body)
                logger.info("Restored deployment '%s' in %s from base manifest", deploy_name, namespace)
                return
            except ApiException as exc:
                if exc.status != 409 or attempt == 4:
                    raise
                delay = 0.1 * (attempt + 1)
                logger.info(
                    "Retrying deployment restore for '%s' in %s after 409 conflict (attempt %s/5, sleep=%.1fs)",
                    deploy_name,
                    namespace,
                    attempt + 2,
                    delay,
                )
                time.sleep(delay)

    def _replace_service_from_manifest(self, namespace: str, service_body: dict) -> None:
        service_name = service_body["metadata"]["name"]
        try:
            live_service = self.v1.read_namespaced_service(service_name, namespace)
        except ApiException as exc:
            if exc.status != 404:
                raise
            self.v1.create_namespaced_service(namespace, service_body)
            logger.info("Created service '%s' in %s", service_name, namespace)
            return

        body = copy.deepcopy(service_body)
        body.setdefault("metadata", {})["resourceVersion"] = live_service.metadata.resource_version
        spec = body.setdefault("spec", {})
        if live_service.spec.cluster_ip:
            spec["clusterIP"] = live_service.spec.cluster_ip
        if getattr(live_service.spec, "cluster_ips", None):
            spec["clusterIPs"] = list(live_service.spec.cluster_ips)
        if getattr(live_service.spec, "ip_families", None):
            spec["ipFamilies"] = list(live_service.spec.ip_families)
        if getattr(live_service.spec, "ip_family_policy", None):
            spec["ipFamilyPolicy"] = live_service.spec.ip_family_policy
        if getattr(live_service.spec, "session_affinity", None):
            spec["sessionAffinity"] = live_service.spec.session_affinity
        if getattr(live_service.spec, "internal_traffic_policy", None):
            spec["internalTrafficPolicy"] = live_service.spec.internal_traffic_policy
        if getattr(live_service.spec, "health_check_node_port", None):
            spec["healthCheckNodePort"] = live_service.spec.health_check_node_port

        existing_node_ports = {
            ((port.port or 0), (port.protocol or "TCP")): port.node_port
            for port in (live_service.spec.ports or [])
            if getattr(port, "node_port", None)
        }
        for port_spec in spec.get("ports", []):
            key = (port_spec.get("port", 0), port_spec.get("protocol", "TCP"))
            node_port = existing_node_ports.get(key)
            if node_port:
                port_spec["nodePort"] = node_port

        self.v1.replace_namespaced_service(service_name, namespace, body)
        logger.info("Restored service '%s' in %s from base manifest", service_name, namespace)

    def _restore_namespace_resources(self, namespace: str) -> None:
        resources = self.base_registry.namespace_resources(namespace)
        for service_body in resources.services.values():
            self._replace_service_from_manifest(namespace, service_body)
        for deployment_body in resources.deployments.values():
            self._replace_deployment_from_manifest(namespace, deployment_body)

    def _recycle_deployment_pods(self, namespace: str, deployment_body: dict) -> None:
        deploy_name = deployment_body["metadata"]["name"]
        selector = deployment_body.get("spec", {}).get("selector", {}).get("matchLabels", {})
        if not selector:
            return

        try:
            pods = self.v1.list_namespaced_pod(
                namespace,
                label_selector=self._label_selector(selector),
            )
        except ApiException as exc:
            if exc.status == 404:
                return
            raise

        deleted = 0
        delete_options = client.V1DeleteOptions(grace_period_seconds=0)
        for pod in pods.items:
            try:
                self.v1.delete_namespaced_pod(
                    pod.metadata.name,
                    namespace,
                    body=delete_options,
                    grace_period_seconds=0,
                )
            except ApiException as exc:
                if exc.status != 404:
                    raise
            else:
                deleted += 1

        if deleted:
            logger.info(
                "Recycled %s pods for deployment '%s' in %s",
                deleted,
                deploy_name,
                namespace,
            )

    def _recreate_namespace_deployments(self, namespace: str) -> None:
        resources = self.base_registry.namespace_resources(namespace)
        for service_body in resources.services.values():
            self._replace_service_from_manifest(namespace, service_body)
        for deployment_body in resources.deployments.values():
            self._replace_deployment_from_manifest(namespace, deployment_body)
        for deployment_body in resources.deployments.values():
            self._recycle_deployment_pods(namespace, deployment_body)

    def _collect_reset_deployment_readiness(self, reset_namespaces: list[str]) -> dict:
        readiness = {}
        for namespace in reset_namespaces:
            resources = self.base_registry.namespace_resources(namespace)
            try:
                deployments = {
                    deployment.metadata.name: deployment
                    for deployment in self.apps_v1.list_namespaced_deployment(namespace).items
                }
            except ApiException:
                deployments = {}

            namespace_readiness = {}
            for deployment_name, deployment_body in resources.deployments.items():
                selector = deployment_body.get("spec", {}).get("selector", {}).get("matchLabels", {})
                desired = int(deployment_body.get("spec", {}).get("replicas", 0) or 0)
                live_deployment = deployments.get(deployment_name)
                if live_deployment is None:
                    namespace_readiness[deployment_name] = {
                        "exists": False,
                        "selector": selector,
                        "desired": desired,
                    }
                    continue

                status = live_deployment.status
                namespace_readiness[deployment_name] = {
                    "exists": True,
                    "selector": selector,
                    "desired": desired,
                    "updated": int(getattr(status, "updated_replicas", 0) or 0),
                    "ready": int(getattr(status, "ready_replicas", 0) or 0),
                    "available": int(getattr(status, "available_replicas", 0) or 0),
                    "generation": int(getattr(live_deployment.metadata, "generation", 0) or 0),
                    "observed_generation": int(getattr(status, "observed_generation", 0) or 0),
                }
            readiness[namespace] = namespace_readiness
        return readiness

    def _sample_deployment_pods(self, namespace: str, selector: dict[str, str], limit: int = 3) -> list[str]:
        if not selector:
            return []
        try:
            pods = self.v1.list_namespaced_pod(
                namespace,
                label_selector=self._label_selector(selector),
            )
        except ApiException:
            return []

        samples = []
        for pod in sorted(pods.items, key=lambda item: item.metadata.name or ""):
            ready = all(
                container_status.ready for container_status in (pod.status.container_statuses or [])
            ) if pod.status.container_statuses else False
            status = _pod_status(pod)
            detail = "Running/NotReady" if status == "Running" and not ready else status
            samples.append(f"{pod.metadata.name}={detail}")
            if len(samples) >= limit:
                break
        return samples

    def _find_reset_blocking_resources(
        self,
        reset_namespaces: list[str],
        readiness: dict,
        *,
        include_pod_samples: bool = False,
    ) -> list[str]:
        blocking = []
        for namespace in reset_namespaces:
            namespace_readiness = readiness.get(namespace, {})
            for deployment_name, deployment_status in namespace_readiness.items():
                if not deployment_status.get("exists"):
                    blocking.append(f"{namespace}/{deployment_name}=Missing")
                    continue

                desired = deployment_status["desired"]
                updated = deployment_status["updated"]
                ready = deployment_status["ready"]
                available = deployment_status["available"]
                generation = deployment_status["generation"]
                observed_generation = deployment_status["observed_generation"]
                healthy = (
                    observed_generation >= generation
                    and updated == desired
                    and ready >= desired
                    and available >= desired
                )
                if healthy:
                    continue

                blocking.append(
                    f"{namespace}/{deployment_name}=updated {updated}/{desired}, "
                    f"ready {ready}/{desired}, available {available}/{desired}, "
                    f"observed {observed_generation}/{generation}"
                )
                if include_pod_samples:
                    samples = self._sample_deployment_pods(
                        namespace,
                        deployment_status.get("selector", {}),
                    )
                    if samples:
                        blocking.append(
                            f"{namespace}/{deployment_name} pods: {', '.join(samples)}"
                        )
        return blocking

    def _wait_for_reset_readiness(self, reset_namespaces: list[str], mode: str) -> ResetResult:
        blocking: list[str] = []
        readiness = {}
        for poll in range(RESET_MAX_POLLS):
            readiness = self._collect_reset_deployment_readiness(reset_namespaces)
            blocking = self._find_reset_blocking_resources(reset_namespaces, readiness)
            if not blocking:
                logger.info(
                    "Cluster reset complete (%s) — managed deployments healthy (poll %s)",
                    mode,
                    poll + 1,
                )
                return ResetResult(
                    success=True,
                    blocking_resources=[],
                    poll_count=poll + 1,
                    mode=mode,
                )
            if poll % 5 == 4:
                logger.info("Reset poll %s (%s): waiting on %s", poll + 1, mode, blocking[:3])
            time.sleep(RESET_POLL_INTERVAL)

        blocking = self._find_reset_blocking_resources(
            reset_namespaces,
            readiness,
            include_pod_samples=True,
        )
        logger.warning("Cluster reset timed out (%s) — blocking: %s", mode, blocking[:5])
        return ResetResult(
            success=False,
            blocking_resources=blocking,
            poll_count=RESET_MAX_POLLS,
            mode=mode,
        )

    def _ensure_databases(self, namespace: str) -> None:
        """Create the databases this namespace's apps connect to, if missing."""
        resources = self.base_registry.namespace_resources(namespace)
        created = []
        for name, body in resources.statefulsets.items():
            if f"@{name}." not in str(resources.deployments):
                continue
            try:
                self.apps_v1.read_namespaced_stateful_set(name, namespace)
            except ApiException as exc:
                if exc.status != 404:
                    raise
                self.apps_v1.create_namespaced_stateful_set(namespace, body)
                created.append(name)
        for _ in range(RESET_MAX_POLLS):
            created = [
                name for name in created
                if not self.apps_v1.read_namespaced_stateful_set(name, namespace).status.ready_replicas
            ]
            if not created:
                return
            time.sleep(RESET_POLL_INTERVAL)
        logger.warning("Databases not ready in %s: %s", namespace, created)

    def _forget_past_episodes(self, namespace: str) -> None:
        """Delete old events and rollout revisions, so they cannot mislead or help in this episode."""
        try:
            for deployment in self.base_registry.namespace_resources(namespace).deployments:
                for old in list(self.commands.revisions(deployment, namespace).values())[:-1]:
                    self.apps_v1.delete_namespaced_replica_set(old.metadata.name, namespace)
            self.v1.delete_collection_namespaced_event(namespace)
        except ApiException as exc:
            logger.warning("Failed to clear history in %s: %s", namespace, exc.reason)

    def deployment_problem(self, namespace: str, name: str) -> str | None:
        """Why a deployment is not repaired yet, or None once its fault is gone and it is fully rolled out."""
        try:
            d = self.apps_v1.read_namespaced_deployment(name, namespace)
        except ApiException as exc:
            return f"cannot read deployment: {exc.reason}"
        fault = remaining_fault(d)
        if fault:
            return fault
        wanted = HEALTHY_STATE.get(namespace, {}).get(name, {}).get("replicas", 1)
        status = d.status
        if (
            (status.observed_generation or 0) < d.metadata.generation
            or (status.updated_replicas or 0) < d.spec.replicas
            or (status.ready_replicas or 0) < max(wanted, d.spec.replicas)
            or (status.replicas or 0) > d.spec.replicas
        ):
            return ROLLOUT_PENDING
        return None

    def reset(self, mode: str = "in_place") -> ResetResult:
        """Reset cluster to the canonical base application state."""
        if mode not in {"in_place", "recreate"}:
            raise ValueError(f"Unsupported reset mode: {mode}")

        self._cleanup_node_taints()

        for namespace in self.managed_namespaces:
            self._ensure_namespace_exists(namespace)
            self._cleanup_namespaced_fault_artifacts(namespace)
            for service_body in self.base_registry.namespace_resources(namespace).services.values():
                self._replace_service_from_manifest(namespace, service_body)
            self._ensure_databases(namespace)
            if mode == "recreate":
                self._recreate_namespace_deployments(namespace)
            else:
                self._restore_namespace_resources(namespace)

        # Step 2: Reset hackathon namespace via manifests (if present)
        base_dir = os.path.join(self.manifests_dir, "base", "hackathon")
        if os.path.exists(base_dir):
            ns_file = os.path.join(self.manifests_dir, "namespaces.yaml")
            if os.path.exists(ns_file):
                subprocess.run(["kubectl", "apply", "-f", ns_file],
                               capture_output=True, timeout=30)
            subprocess.run(["kubectl", "apply", "-R", "-f", base_dir],
                           capture_output=True, timeout=60)

        result = self._wait_for_reset_readiness(self.managed_namespaces, mode)
        for namespace in self.managed_namespaces:
            self._forget_past_episodes(namespace)
        return result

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
            if p in ("-n", "--namespace") and i + 1 < len(parts):
                return parts[i + 1]
            if p.startswith("--namespace="):
                return p.split("=", 1)[1]
        if "--all-namespaces" in parts or "-A" in parts:
            return "__all__"
        return None
