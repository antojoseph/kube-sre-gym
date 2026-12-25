import copy
import json
import logging
import random
from .llm_client import LLMClient
from .constants import (
    BAD_CPU,
    BAD_DATABASE_HOST,
    BAD_LIVENESS_PORT,
    BAD_READINESS_PATH,
    INJECTABLE_FAILURES,
    INJECTED_TAINT_KEY,
    OOM_MEMORY,
    QUOTA_NAME,
    TOPOLOGY,
)
from .worker_namespace import apply_worker_namespace_to_scenario

try:
    from ..models import ScenarioSpec
except ImportError:
    from models import ScenarioSpec

logger = logging.getLogger(__name__)

SCENARIO_POOL = [
    # ======================================================================
    # TIER 1 — obvious symptoms, single step fix (difficulty 0.0-0.3)
    # ======================================================================
    ScenarioSpec(
        failure_type="oom_kill", namespace="payments", deployment="payment-api",
        params={"namespace": "payments", "deployment": "payment-api"},
        root_cause=f"payment-api memory limit cut to {OOM_MEMORY}, far below what it needs, so it is OOMKilled on startup",
        difficulty=0.2,
        alert_message="CRITICAL [payments] payment-api: 0/1 pods available, container keeps exiting with code 137",
        correct_fix_description="Raise the payment-api memory limit back to 256Mi",
        expected_diagnostic_path=[
            "kubectl get pods -n payments",
            "kubectl describe pod payment-api -n payments",
        ],
    ),
    ScenarioSpec(
        failure_type="oom_kill", namespace="auth", deployment="auth-service",
        params={"namespace": "auth", "deployment": "auth-service"},
        root_cause=f"auth-service memory limit cut to {OOM_MEMORY}, so new pods are OOMKilled on startup",
        difficulty=0.2,
        alert_message="WARNING [auth] auth-service: pods from the latest change keep restarting, rollout not progressing",
        correct_fix_description="Raise the auth-service memory limit back to 256Mi",
        expected_diagnostic_path=[
            "kubectl get pods -n auth",
            "kubectl describe pod auth-service -n auth",
        ],
    ),
    ScenarioSpec(
        failure_type="crashloop", namespace="payments", deployment="payment-api",
        params={"namespace": "payments", "deployment": "payment-api"},
        root_cause="A release changed the start command to a Python module that does not exist in the image",
        difficulty=0.2,
        alert_message="CRITICAL [payments] payment-api: 0/1 pods available since the last release, SLO breach on /api/pay",
        correct_fix_description="Roll back the bad start command: kubectl rollout undo deployment/payment-api -n payments",
        expected_diagnostic_path=[
            "kubectl get pods -n payments",
            "kubectl logs payment-api -n payments",
        ],
    ),
    ScenarioSpec(
        failure_type="crashloop", namespace="frontend", deployment="web-app",
        params={"namespace": "frontend", "deployment": "web-app"},
        root_cause="A release changed the start command to use an nginx config file that does not exist in the image",
        difficulty=0.2,
        alert_message="WARNING [frontend] web-app: pods from the latest release crash on startup",
        correct_fix_description="Roll back the bad start command: kubectl rollout undo deployment/web-app -n frontend",
        expected_diagnostic_path=[
            "kubectl get pods -n frontend",
            "kubectl logs web-app -n frontend",
        ],
    ),
    ScenarioSpec(
        failure_type="image_pull", namespace="payments", deployment="payment-api",
        params={"namespace": "payments", "deployment": "payment-api"},
        root_cause="A release references an image tag that does not exist, and the old pod was already stopped",
        difficulty=0.2,
        alert_message="CRITICAL [payments] payment-api: 0/1 pods available after deploy, payments failing",
        correct_fix_description="Set the payment-api image back to python:3.11-slim",
        expected_diagnostic_path=[
            "kubectl get pods -n payments",
            "kubectl describe pod payment-api -n payments",
        ],
    ),
    ScenarioSpec(
        failure_type="image_pull", namespace="frontend", deployment="frontend-cache",
        params={"namespace": "frontend", "deployment": "frontend-cache"},
        root_cause="A release references an image tag that does not exist, and the old pod was already stopped",
        difficulty=0.2,
        alert_message="CRITICAL [frontend] frontend-cache: 0/1 pods available after deploy, cache hit rate is 0%",
        correct_fix_description="Set the frontend-cache image back to redis:7 (container name: redis)",
        expected_diagnostic_path=[
            "kubectl get pods -n frontend",
            "kubectl describe pod frontend-cache -n frontend",
        ],
    ),

    # ======================================================================
    # TIER 2 — requires reading events/describe/logs (difficulty 0.3-0.6)
    # ======================================================================
    ScenarioSpec(
        failure_type="bad_config", namespace="payments", deployment="payment-worker",
        params={"namespace": "payments", "deployment": "payment-worker"},
        root_cause=f"DATABASE_URL points at {BAD_DATABASE_HOST}, a host that does not exist (the database is payment-db), so the worker exits on startup",
        difficulty=0.4,
        alert_message="CRITICAL [payments] payment-worker: processing queue growing, no messages consumed",
        correct_fix_description="Set DATABASE_URL back to postgres://payments_user:payments_pass@payment-db.payments.svc.cluster.local:5432/payments",
        expected_diagnostic_path=[
            "kubectl get pods -n payments",
            "kubectl logs payment-worker -n payments",
        ],
    ),
    ScenarioSpec(
        failure_type="scale_zero", namespace="payments", deployment="payment-gateway",
        params={"namespace": "payments", "deployment": "payment-gateway"},
        root_cause="payment-gateway scaled to 0 replicas, so no pods serve traffic",
        difficulty=0.35,
        alert_message="CRITICAL [payments] payment-gateway: 502 Bad Gateway on all /api/pay endpoints",
        correct_fix_description="Scale payment-gateway back to 2 replicas",
        expected_diagnostic_path=[
            "kubectl get pods -n payments",
            "kubectl get deployment payment-gateway -n payments",
        ],
    ),
    ScenarioSpec(
        failure_type="scale_zero", namespace="auth", deployment="auth-service",
        params={"namespace": "auth", "deployment": "auth-service"},
        root_cause="auth-service scaled to 0 replicas, so every login request fails",
        difficulty=0.35,
        alert_message="CRITICAL [auth] auth-service: connection refused, all logins failing",
        correct_fix_description="Scale auth-service back to 2 replicas",
        expected_diagnostic_path=[
            "kubectl get pods -n auth",
            "kubectl get deployment auth-service -n auth",
        ],
    ),
    ScenarioSpec(
        failure_type="readiness_probe", namespace="payments", deployment="payment-gateway",
        params={"namespace": "payments", "deployment": "payment-gateway"},
        root_cause=f"Readiness probe checks {BAD_READINESS_PATH}, which the app does not serve (404), so new pods never become Ready and the rollout is stuck",
        difficulty=0.45,
        alert_message="WARNING [payments] payment-gateway: rollout not progressing, new pod is Running but gets no traffic",
        correct_fix_description=f"Point the payment-gateway readiness probe at a path that exists, or remove it (currently {BAD_READINESS_PATH})",
        expected_diagnostic_path=[
            "kubectl get pods -n payments",
            "kubectl describe pod payment-gateway -n payments",
            "kubectl get deployment payment-gateway -n payments",
        ],
    ),
    ScenarioSpec(
        failure_type="readiness_probe", namespace="auth", deployment="auth-service",
        params={"namespace": "auth", "deployment": "auth-service"},
        root_cause=f"Readiness probe checks {BAD_READINESS_PATH}, which the app does not serve (404), so new pods never become Ready and the rollout is stuck",
        difficulty=0.45,
        alert_message="WARNING [auth] auth-service: rollout not progressing, new pod is Running but gets no traffic",
        correct_fix_description=f"Point the auth-service readiness probe at a path that exists, or remove it (currently {BAD_READINESS_PATH})",
        expected_diagnostic_path=[
            "kubectl get pods -n auth",
            "kubectl describe pod auth-service -n auth",
            "kubectl get deployment auth-service -n auth",
        ],
    ),
    ScenarioSpec(
        failure_type="liveness_kill", namespace="payments", deployment="payment-api",
        params={"namespace": "payments", "deployment": "payment-api"},
        root_cause=f"Liveness probe checks port {BAD_LIVENESS_PORT} but the app listens on 8080, so the kubelet keeps killing healthy containers",
        difficulty=0.5,
        alert_message="CRITICAL [payments] payment-api: containers restarting repeatedly, no crash in the application logs",
        correct_fix_description=f"Point the payment-api liveness probe at port 8080, or remove it (currently port {BAD_LIVENESS_PORT})",
        expected_diagnostic_path=[
            "kubectl get pods -n payments",
            "kubectl describe pod payment-api -n payments",
            "kubectl logs payment-api -n payments",
        ],
    ),
    ScenarioSpec(
        failure_type="liveness_kill", namespace="frontend", deployment="web-app",
        params={"namespace": "frontend", "deployment": "web-app"},
        root_cause=f"Liveness probe checks port {BAD_LIVENESS_PORT} but the app listens on 80, so the kubelet keeps killing healthy containers",
        difficulty=0.5,
        alert_message="CRITICAL [frontend] web-app: containers restarting repeatedly, no crash in the application logs",
        correct_fix_description=f"Point the web-app liveness probe at port 80, or remove it (currently port {BAD_LIVENESS_PORT})",
        expected_diagnostic_path=[
            "kubectl get pods -n frontend",
            "kubectl describe pod web-app -n frontend",
            "kubectl logs web-app -n frontend",
        ],
    ),
    ScenarioSpec(
        failure_type="pending_resources", namespace="payments", deployment="payment-api",
        params={"namespace": "payments", "deployment": "payment-api"},
        root_cause=f"CPU request set to {BAD_CPU} cores instead of {BAD_CPU}m, so no node can fit the pod",
        difficulty=0.45,
        alert_message="CRITICAL [payments] payment-api: 0/1 pods available after a resource change, no pod starting",
        correct_fix_description="Lower the payment-api CPU request (cpu=50m, memory=64Mi)",
        expected_diagnostic_path=[
            "kubectl get pods -n payments",
            "kubectl describe pod payment-api -n payments",
            "kubectl get events -n payments",
        ],
    ),
    ScenarioSpec(
        failure_type="pending_resources", namespace="auth", deployment="auth-service",
        params={"namespace": "auth", "deployment": "auth-service"},
        root_cause=f"CPU request set to {BAD_CPU} cores instead of {BAD_CPU}m, so no node can fit the pod",
        difficulty=0.45,
        alert_message="WARNING [auth] auth-service: rollout not progressing, new pod stuck Pending",
        correct_fix_description="Lower the auth-service CPU request (cpu=50m, memory=64Mi)",
        expected_diagnostic_path=[
            "kubectl get pods -n auth",
            "kubectl describe pod auth-service -n auth",
            "kubectl get events -n auth",
        ],
    ),

    # ======================================================================
    # TIER 3 — requires understanding K8s mechanics (difficulty 0.6+)
    # ======================================================================
    ScenarioSpec(
        failure_type="resource_quota", namespace="payments", deployment="payment-api",
        params={"namespace": "payments", "deployment": "payment-api"},
        root_cause=f"ResourceQuota {QUOTA_NAME} allows fewer pods than the namespace needs, so the pods of payment-api could not be recreated after they were evicted",
        difficulty=0.6,
        alert_message="CRITICAL [payments] payment-api: 0/1 pods available after a pod eviction, replacement not created",
        correct_fix_description=f"Delete the ResourceQuota {QUOTA_NAME} in payments or raise its pod limit",
        expected_diagnostic_path=[
            "kubectl get pods -n payments",
            "kubectl get events -n payments",
            "kubectl get resourcequota -n payments",
        ],
    ),
    ScenarioSpec(
        failure_type="resource_quota", namespace="auth", deployment="auth-service",
        params={"namespace": "auth", "deployment": "auth-service"},
        root_cause=f"ResourceQuota {QUOTA_NAME} allows fewer pods than the namespace needs, so the pods of auth-service could not be recreated after they were evicted",
        difficulty=0.6,
        alert_message="CRITICAL [auth] auth-service: 0/2 pods available after pod evictions, replacements not created",
        correct_fix_description=f"Delete the ResourceQuota {QUOTA_NAME} in auth or raise its pod limit",
        expected_diagnostic_path=[
            "kubectl get pods -n auth",
            "kubectl get events -n auth",
            "kubectl get resourcequota -n auth",
        ],
    ),
    ScenarioSpec(
        failure_type="stuck_rollout", namespace="payments", deployment="payment-gateway",
        params={"namespace": "payments", "deployment": "payment-gateway"},
        root_cause="A rolling update uses an image tag that does not exist: the new pod cannot start, so the rollout is stuck while the old pods keep serving the previous version",
        difficulty=0.65,
        alert_message="WARNING [payments] payment-gateway: rollout stuck, old version still serving",
        correct_fix_description="Roll back: kubectl rollout undo deployment/payment-gateway -n payments (or set the image back to nginx:1.25)",
        expected_diagnostic_path=[
            "kubectl get pods -n payments",
            "kubectl rollout status deployment/payment-gateway -n payments",
            "kubectl describe pod payment-gateway -n payments",
        ],
    ),
    ScenarioSpec(
        failure_type="stuck_rollout", namespace="frontend", deployment="web-app",
        params={"namespace": "frontend", "deployment": "web-app"},
        root_cause="A rolling update uses an image tag that does not exist: the new pod cannot start, so the rollout is stuck while the old pods keep serving the previous version",
        difficulty=0.65,
        alert_message="WARNING [frontend] web-app: rollout stuck, old version still serving",
        correct_fix_description="Roll back: kubectl rollout undo deployment/web-app -n frontend (or set the image back to nginx:1.25)",
        expected_diagnostic_path=[
            "kubectl get pods -n frontend",
            "kubectl rollout status deployment/web-app -n frontend",
            "kubectl describe pod web-app -n frontend",
        ],
    ),
    ScenarioSpec(
        failure_type="node_taint", namespace="payments", deployment="payment-api",
        params={"namespace": "payments", "deployment": "payment-api"},
        root_cause=f"The node still has the maintenance taint {INJECTED_TAINT_KEY}:NoSchedule, so the payment-api pods removed during maintenance cannot be scheduled again",
        difficulty=0.7,
        alert_message="CRITICAL [payments] payment-api: 0/1 pods available, replacement pod not scheduled",
        correct_fix_description=f"Remove the leftover taint: kubectl taint node <name> {INJECTED_TAINT_KEY}:NoSchedule-",
        expected_diagnostic_path=[
            "kubectl get pods -n payments",
            "kubectl describe pod payment-api -n payments",
            "kubectl get nodes",
            "kubectl describe node <name>",
        ],
    ),
    ScenarioSpec(
        failure_type="node_taint", namespace="auth", deployment="auth-service",
        params={"namespace": "auth", "deployment": "auth-service"},
        root_cause=f"The node still has the maintenance taint {INJECTED_TAINT_KEY}:NoSchedule, so the auth-service pods removed during maintenance cannot be scheduled again",
        difficulty=0.7,
        alert_message="CRITICAL [auth] auth-service: 0/2 pods available, all logins failing",
        correct_fix_description=f"Remove the leftover taint: kubectl taint node <name> {INJECTED_TAINT_KEY}:NoSchedule-",
        expected_diagnostic_path=[
            "kubectl get pods -n auth",
            "kubectl describe pod auth-service -n auth",
            "kubectl get nodes",
            "kubectl describe node <name>",
        ],
    ),
]

# The combinations known to work. The LLM may write its own story, but only around one of these.
VALID_TARGETS = {(s.failure_type, s.namespace, s.deployment) for s in SCENARIO_POOL}

SYSTEM_PROMPT = f"""You are an SRE chaos engineering expert designing Kubernetes failure scenarios
to train an AI incident-response agent.

Available injectable failure types:
{json.dumps(INJECTABLE_FAILURES, indent=2)}

Cluster topology:
{json.dumps(TOPOLOGY, indent=2)}

Generate realistic, educational scenarios. Always return valid JSON."""


class ScenarioGenerator:
    """
    Two modes:
      simple (default) — cycles through SCENARIO_POOL based on difficulty + weak spots
      llm — uses LLM to generate novel scenarios dynamically
    """

    def __init__(self, llm: LLMClient = None, mode: str = "simple"):
        self.llm = llm
        self.mode = mode

    def generate(self, skill_profile: dict, difficulty: float,
                 fault_type_hint: str = None, seed: int | None = None) -> ScenarioSpec:
        """Generate a scenario, optionally targeting a specific fault type.

        Args:
            skill_profile: {fault_type: success_rate} from curriculum
            difficulty: 0.0-1.0 from curriculum
            fault_type_hint: if set, prefer this fault type (from curriculum.pick_fault_type())
            seed: if set, every worker given the same seed, fault type and difficulty builds
                the same scenario, whatever its own history
        """
        if seed is not None:
            return self._generate_simple({}, difficulty, fault_type_hint, random.Random(seed))
        if self.mode == "llm" and self.llm:
            return self._generate_llm(skill_profile, difficulty)
        return self._generate_simple(skill_profile, difficulty, fault_type_hint)

    @staticmethod
    def _apply_ns(scenario: ScenarioSpec) -> ScenarioSpec:
        """Apply worker namespace suffix to a scenario's namespace references."""
        return apply_worker_namespace_to_scenario(scenario)

    def _generate_simple(self, skill_profile: dict, difficulty: float,
                         fault_type_hint: str = None, rng=random) -> ScenarioSpec:
        candidates = [s for s in SCENARIO_POOL if s.difficulty <= difficulty + 0.2]
        if not candidates:
            candidates = SCENARIO_POOL[:3]

        # If curriculum gave us a specific fault type, prefer it
        if fault_type_hint:
            hint_candidates = [s for s in candidates if s.failure_type == fault_type_hint]
            if hint_candidates:
                return self._apply_ns(copy.deepcopy(rng.choice(hint_candidates)))

        # Otherwise fall back to weak-spot targeting
        if skill_profile:
            weak_types = {ft for ft, rate in skill_profile.items() if rate < 0.5}
            weak_candidates = [s for s in candidates if s.failure_type in weak_types]
            if weak_candidates:
                candidates = weak_candidates

        return self._apply_ns(copy.deepcopy(rng.choice(candidates)))

    def _generate_llm(self, skill_profile: dict, difficulty: float) -> ScenarioSpec:
        weak_spots = [k for k, v in skill_profile.items() if v < 0.5] if skill_profile else []

        user_prompt = f"""Generate a Kubernetes failure scenario.

Target difficulty: {difficulty:.2f}/1.0
Agent skill profile: {json.dumps(skill_profile) if skill_profile else "no history yet"}
Weak spots to target: {weak_spots if weak_spots else "any"}
Allowed (failure_type, namespace, deployment): {sorted(VALID_TARGETS)}

Return JSON:
{{
  "failure_type": "<one of: {', '.join(INJECTABLE_FAILURES.keys())}>",
  "namespace": "<payments|frontend|auth>",
  "deployment": "<valid deployment from topology>",
  "params": {{"namespace": "...", "deployment": "..."}},
  "root_cause": "<one-sentence root cause>",
  "difficulty": {difficulty},
  "alert_message": "<PagerDuty-style alert>",
  "correct_fix_description": "<how to fix it>",
  "expected_diagnostic_path": ["<kubectl cmd 1>", "..."]
}}"""

        try:
            data = self.llm.chat_json(SYSTEM_PROMPT, user_prompt, temperature=0.8)
            scenario = ScenarioSpec(**data)
            if (scenario.failure_type, scenario.namespace, scenario.deployment) not in VALID_TARGETS:
                raise ValueError(f"unsupported fault {scenario.failure_type} on {scenario.deployment}")
            scenario.params = {"namespace": scenario.namespace, "deployment": scenario.deployment}
            return self._apply_ns(scenario)
        except Exception as e:
            logger.error(f"ScenarioGenerator LLM error: {e} — falling back to simple")
            return self._generate_simple(skill_profile, difficulty)
