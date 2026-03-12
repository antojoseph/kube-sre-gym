import json
import logging
import random
from .llm_client import LLMClient
from .constants import INJECTABLE_FAILURES, TOPOLOGY, _ns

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
        root_cause="Pod memory limit too low, causing OOMKill",
        difficulty=0.2,
        alert_message="CRITICAL [payments] payment-api pod restart rate >10/hr, exit code 137",
        correct_fix_description="Increase memory limits on payment-api to 256Mi",
        expected_diagnostic_path=["kubectl get pods -n payments", "kubectl describe pod payment-api -n payments"],
    ),
    ScenarioSpec(
        failure_type="oom_kill", namespace="auth", deployment="auth-service",
        params={"namespace": "auth", "deployment": "auth-service"},
        root_cause="auth-service memory limit too low, causing OOMKill and login failures",
        difficulty=0.2,
        alert_message="CRITICAL [auth] Login error rate >50%, auth-service pods restarting",
        correct_fix_description="Increase memory limits on auth-service to 256Mi",
        expected_diagnostic_path=["kubectl get pods -n auth", "kubectl describe pod auth-service -n auth"],
    ),
    ScenarioSpec(
        failure_type="crashloop", namespace="payments", deployment="payment-api",
        params={"namespace": "payments", "deployment": "payment-api"},
        root_cause="Container crashes on startup due to bad command",
        difficulty=0.2,
        alert_message="CRITICAL [payments] payment-api: 0 healthy endpoints for 5min, SLO breach",
        correct_fix_description="Fix container command via rollout restart",
        expected_diagnostic_path=["kubectl get pods -n payments", "kubectl logs payment-api -n payments"],
    ),
    ScenarioSpec(
        failure_type="image_pull", namespace="frontend", deployment="web-app",
        params={"namespace": "frontend", "deployment": "web-app"},
        root_cause="Deployment references non-existent image tag after bad deploy",
        difficulty=0.2,
        alert_message="WARNING [frontend] web-app: 0/2 pods available after deploy, rollout stuck",
        correct_fix_description="Set web-app image back to nginx:1.25",
        expected_diagnostic_path=["kubectl get pods -n frontend", "kubectl describe pod web-app -n frontend"],
    ),
    ScenarioSpec(
        failure_type="image_pull", namespace="auth", deployment="auth-service",
        params={"namespace": "auth", "deployment": "auth-service"},
        root_cause="auth-service image tag changed to nonexistent version",
        difficulty=0.2,
        alert_message="CRITICAL [auth] auth-service ImagePull errors, all login requests failing",
        correct_fix_description="Set auth-service image back to nginx:1.25",
        expected_diagnostic_path=["kubectl get pods -n auth", "kubectl describe pod auth-service -n auth"],
    ),

    # ======================================================================
    # TIER 2 — requires reading events/describe/logs (difficulty 0.3-0.6)
    # ======================================================================
    ScenarioSpec(
        failure_type="bad_config", namespace="payments", deployment="payment-worker",
        params={"namespace": "payments", "deployment": "payment-worker"},
        root_cause="DATABASE_URL env var changed to invalid host, worker can't connect to postgres",
        difficulty=0.4,
        alert_message="CRITICAL [payments] Payment processing queue depth >10k, payment-worker not consuming messages",
        correct_fix_description="Set DATABASE_URL back to postgres://payments_user:payments_pass@payment-db.payments.svc.cluster.local:5432/payments",
        expected_diagnostic_path=["kubectl get pods -n payments", "kubectl logs payment-worker -n payments"],
    ),
    ScenarioSpec(
        failure_type="scale_zero", namespace="payments", deployment="payment-gateway",
        params={"namespace": "payments", "deployment": "payment-gateway"},
        root_cause="payment-gateway scaled to 0 replicas — no pods serving traffic",
        difficulty=0.35,
        alert_message="CRITICAL [payments] payment-gateway: 502 Bad Gateway on all /api/pay endpoints",
        correct_fix_description="Scale payment-gateway back to 2 replicas",
        expected_diagnostic_path=["kubectl get pods -n payments", "kubectl get deployment payment-gateway -n payments"],
    ),
    ScenarioSpec(
        failure_type="scale_zero", namespace="auth", deployment="auth-service",
        params={"namespace": "auth", "deployment": "auth-service"},
        root_cause="auth-service scaled to 0 replicas — all login requests timeout",
        difficulty=0.35,
        alert_message="CRITICAL [auth] auth-service: connection refused from payment-api and web-app, cascading 503s",
        correct_fix_description="Scale auth-service back to 2 replicas",
        expected_diagnostic_path=["kubectl get pods -n auth", "kubectl get deployment auth-service -n auth"],
    ),
    ScenarioSpec(
        failure_type="readiness_probe", namespace="payments", deployment="payment-gateway",
        params={"namespace": "payments", "deployment": "payment-gateway"},
        root_cause="Readiness probe path changed to nonexistent endpoint — pods Running but 0/1 Ready, service has no endpoints",
        difficulty=0.45,
        alert_message="CRITICAL [payments] payment-gateway: 503 Service Unavailable, pods appear running but no traffic flowing",
        correct_fix_description="Fix or remove the broken readiness probe (currently pointing to /healthz/nonexistent)",
        expected_diagnostic_path=[
            "kubectl get pods -n payments",
            "kubectl describe pod payment-gateway -n payments",
            "kubectl get endpoints -n payments",
        ],
    ),
    ScenarioSpec(
        failure_type="readiness_probe", namespace="auth", deployment="auth-service",
        params={"namespace": "auth", "deployment": "auth-service"},
        root_cause="Readiness probe misconfigured — auth-service pods Running but failing readiness checks, 0 endpoints",
        difficulty=0.45,
        alert_message="CRITICAL [auth] auth-service pods are Running but login API returns 503, possible network issue",
        correct_fix_description="Fix or remove the broken readiness probe on auth-service",
        expected_diagnostic_path=[
            "kubectl get pods -n auth",
            "kubectl describe pod auth-service -n auth",
            "kubectl get endpoints -n auth",
        ],
    ),
    ScenarioSpec(
        failure_type="liveness_kill", namespace="payments", deployment="payment-api",
        params={"namespace": "payments", "deployment": "payment-api"},
        root_cause="Liveness probe targeting wrong port (9999) — kubelet kills healthy pods every few seconds",
        difficulty=0.5,
        alert_message="CRITICAL [payments] payment-api restart count >30 in last hour, CrashLoopBackOff but no crash in application logs",
        correct_fix_description="Fix or remove the liveness probe (currently checking port 9999, should be 8080)",
        expected_diagnostic_path=[
            "kubectl get pods -n payments",
            "kubectl describe pod payment-api -n payments",
            "kubectl logs payment-api -n payments",
        ],
    ),
    ScenarioSpec(
        failure_type="liveness_kill", namespace="frontend", deployment="web-app",
        params={"namespace": "frontend", "deployment": "web-app"},
        root_cause="Liveness probe on wrong port kills healthy nginx pods — kubelet restart loop",
        difficulty=0.5,
        alert_message="WARNING [frontend] web-app pods restarting every 10s, CrashLoopBackOff, but container logs show nginx started successfully",
        correct_fix_description="Fix liveness probe: currently targeting port 9999, should be port 80",
        expected_diagnostic_path=[
            "kubectl get pods -n frontend",
            "kubectl describe pod web-app -n frontend",
            "kubectl logs web-app -n frontend",
        ],
    ),
    ScenarioSpec(
        failure_type="pending_resources", namespace="payments", deployment="payment-api",
        params={"namespace": "payments", "deployment": "payment-api"},
        root_cause="Resource requests set impossibly high (100 CPU, 512Gi memory) — pod can't be scheduled",
        difficulty=0.45,
        alert_message="CRITICAL [payments] payment-api: 0 available replicas for 10min, deployment rollout not progressing",
        correct_fix_description="Reduce resource requests to reasonable values (cpu=50m, memory=64Mi)",
        expected_diagnostic_path=[
            "kubectl get pods -n payments",
            "kubectl describe pod payment-api -n payments",
            "kubectl get events -n payments",
        ],
    ),
    ScenarioSpec(
        failure_type="pending_resources", namespace="auth", deployment="auth-service",
        params={"namespace": "auth", "deployment": "auth-service"},
        root_cause="Someone set resource requests to 100 CPU cores — scheduler can't place pods anywhere",
        difficulty=0.45,
        alert_message="WARNING [auth] auth-service pods stuck Pending, cluster autoscaler not triggered",
        correct_fix_description="Reduce resource requests on auth-service to cpu=50m, memory=64Mi",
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
        params={"namespace": "payments"},
        root_cause="ResourceQuota (pods: 1, requests.memory: 32Mi) blocking pod creation in payments namespace",
        difficulty=0.6,
        alert_message="WARNING [payments] payment-api: scale-up failed, pod quota exceeded",
        correct_fix_description="Delete the restrictive ResourceQuota 'tight-quota' in payments namespace",
        expected_diagnostic_path=[
            "kubectl get pods -n payments",
            "kubectl get events -n payments",
            "kubectl get resourcequota -n payments",
        ],
    ),
    ScenarioSpec(
        failure_type="stuck_rollout", namespace="payments", deployment="payment-gateway",
        params={"namespace": "payments", "deployment": "payment-gateway"},
        root_cause="Bad image deployed with maxUnavailable=0 — old pods keep serving but new pod stuck in ImagePullBackOff, rollout frozen",
        difficulty=0.65,
        alert_message="WARNING [payments] payment-gateway deployment rollout stuck for >15min, 1 pod in ImagePullBackOff, service partially degraded",
        correct_fix_description="Rollback the deployment: kubectl rollout undo deployment/payment-gateway -n payments (or fix the image tag)",
        expected_diagnostic_path=[
            "kubectl get pods -n payments",
            "kubectl rollout status deployment/payment-gateway -n payments",
            "kubectl describe pod payment-gateway -n payments",
        ],
    ),
    ScenarioSpec(
        failure_type="stuck_rollout", namespace="frontend", deployment="web-app",
        params={"namespace": "frontend", "deployment": "web-app"},
        root_cause="Rolling update with nonexistent image tag stuck — old pods serving stale content, new pod can't pull image",
        difficulty=0.65,
        alert_message="WARNING [frontend] web-app: deployment shows 2/3 ready, rollout not completing, 1 pod ImagePullBackOff",
        correct_fix_description="Rollback via kubectl rollout undo, or fix image to nginx:1.25",
        expected_diagnostic_path=[
            "kubectl get pods -n frontend",
            "kubectl rollout status deployment/web-app -n frontend",
            "kubectl describe deployment web-app -n frontend",
        ],
    ),
    ScenarioSpec(
        failure_type="node_taint", namespace="payments", deployment="payment-api",
        params={"namespace": "payments", "deployment": "payment-api"},
        root_cause="Node tainted with sre-gym/fault:NoSchedule — pods deleted during maintenance but can't reschedule",
        difficulty=0.7,
        alert_message="CRITICAL [payments] payment-api: all pods Pending, FailedScheduling events, possible node issue",
        correct_fix_description="Remove the NoSchedule taint: kubectl taint node <name> sre-gym/fault:NoSchedule-",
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
        root_cause="Node tainted NoSchedule after failed maintenance — auth-service pods can't schedule",
        difficulty=0.7,
        alert_message="CRITICAL [auth] auth-service: 0 running pods, FailedScheduling for 10min, login system completely down",
        correct_fix_description="Remove the taint from the node to allow scheduling",
        expected_diagnostic_path=[
            "kubectl get pods -n auth",
            "kubectl describe pod auth-service -n auth",
            "kubectl get nodes",
            "kubectl describe node <name>",
        ],
    ),
]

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
                 fault_type_hint: str = None) -> ScenarioSpec:
        """Generate a scenario, optionally targeting a specific fault type.

        Args:
            skill_profile: {fault_type: success_rate} from curriculum
            difficulty: 0.0-1.0 from curriculum
            fault_type_hint: if set, prefer this fault type (from curriculum.pick_fault_type())
        """
        if self.mode == "llm" and self.llm:
            return self._generate_llm(skill_profile, difficulty)
        return self._generate_simple(skill_profile, difficulty, fault_type_hint)

    @staticmethod
    def _apply_ns(scenario: ScenarioSpec) -> ScenarioSpec:
        """Apply worker namespace suffix to a scenario's namespace references."""
        scenario.namespace = _ns(scenario.namespace)
        if "namespace" in scenario.params:
            scenario.params["namespace"] = _ns(scenario.params["namespace"])
        return scenario

    def _generate_simple(self, skill_profile: dict, difficulty: float,
                         fault_type_hint: str = None) -> ScenarioSpec:
        candidates = [s for s in SCENARIO_POOL if s.difficulty <= difficulty + 0.2]
        if not candidates:
            candidates = SCENARIO_POOL[:3]

        # If curriculum gave us a specific fault type, prefer it
        if fault_type_hint:
            hint_candidates = [s for s in candidates if s.failure_type == fault_type_hint]
            if hint_candidates:
                return self._apply_ns(random.choice(hint_candidates))

        # Otherwise fall back to weak-spot targeting
        if skill_profile:
            weak_types = {ft for ft, rate in skill_profile.items() if rate < 0.5}
            weak_candidates = [s for s in candidates if s.failure_type in weak_types]
            if weak_candidates:
                candidates = weak_candidates

        return self._apply_ns(random.choice(candidates))

    def _generate_llm(self, skill_profile: dict, difficulty: float) -> ScenarioSpec:
        weak_spots = [k for k, v in skill_profile.items() if v < 0.5] if skill_profile else []

        user_prompt = f"""Generate a Kubernetes failure scenario.

Target difficulty: {difficulty:.2f}/1.0
Agent skill profile: {json.dumps(skill_profile) if skill_profile else "no history yet"}
Weak spots to target: {weak_spots if weak_spots else "any"}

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
            return self._apply_ns(ScenarioSpec(**data))
        except Exception as e:
            logger.error(f"ScenarioGenerator LLM error: {e} — falling back to simple")
            return self._generate_simple(skill_profile, difficulty)
