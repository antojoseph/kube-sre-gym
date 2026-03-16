"""
Kube SRE Gym Environment Implementation.

Agent diagnoses and fixes real GKE incidents with curriculum-driven difficulty.

Modes (set via GYM_MODE env var):
  standard     — single-fault scenarios from pool or LLM generator (default)
  adversarial  — multi-step incidents designed by external LLM judge
"""

import json
import os
import logging
import time
from uuid import uuid4

from openenv.core.env_server.interfaces import Environment
from .constants import MAX_STEPS, INJECT_VISIBILITY_MAX_POLLS, INJECT_VISIBILITY_INTERVAL, HEALTHY_STATE

try:
    from ..models import KubeSreGymAction, KubeSreGymObservation, KubeSreGymState
except ImportError:
    from models import KubeSreGymAction, KubeSreGymObservation, KubeSreGymState

from .llm_client import LLMClient
from .k8s_backend import K8sBackend
from .scenario_generator import ScenarioGenerator
from .curriculum import CurriculumController
from .judge import LLMJudge, AdversarialJudge
from .adversarial_designer import AdversarialDesigner
from .worker_namespace import extract_command_namespace, rewrite_worker_command

logger = logging.getLogger(__name__)


class ResetFailedError(RuntimeError):
    """Raised when the backend cannot restore a healthy base cluster."""


class InjectionFailedError(RuntimeError):
    """Raised when a scenario injects but never becomes observable."""


class KubeSreGymEnvironment(Environment):
    """
    K8s SRE OpenEnv Environment — agent diagnoses and fixes real GKE incidents.

    Config via env vars:
      GYM_MODE       - "standard" (default) or "adversarial"
      LLM_BACKEND    - "openai" (default), "hf", or "anthropic"
      LLM_MODEL      - model name
      HF_TOKEN       - HuggingFace token
      ANTHROPIC_API_KEY - Anthropic API key (for adversarial mode)
      K8S_ENDPOINT   - GKE API endpoint
      K8S_TOKEN      - Bearer token for GKE
      K8S_CA_CERT    - Base64 CA cert
      GENERATOR_MODE - "simple" (default) or "llm"
    """

    SUPPORTS_CONCURRENT_SESSIONS: bool = False

    def __init__(self):
        try:
            logger.info("Initializing KubeSreGymEnvironment...")
            llm = LLMClient()
            logger.info("LLMClient initialized")
            self.backend = K8sBackend()
            logger.info("K8sBackend initialized")
            self.curriculum = CurriculumController()
            self.mode = os.environ.get("GYM_MODE", "standard")

            self.scenario = None
            self._step_count = 0
            self._base_max_steps = int(os.environ.get("MAX_STEPS", str(MAX_STEPS)))
            self.max_steps = self._base_max_steps
            self.history = []
            self._fault_visible = False
            self._state = KubeSreGymState(episode_id=str(uuid4()), step_count=0)

            # Always initialize both paths — curriculum may switch mid-training
            self.designer = AdversarialDesigner(llm, self.backend, max_steps=self.max_steps)
            self.generator = ScenarioGenerator(llm, mode=os.environ.get("GENERATOR_MODE", "simple"))

            if self.mode == "adversarial":
                self.judge = AdversarialJudge(llm)
                logger.info("GYM_MODE=adversarial — LLM designs multi-step incidents")
            else:
                self.judge = LLMJudge(llm)
                logger.info("GYM_MODE=standard — curriculum-driven single-fault injection")
            logger.info("KubeSreGymEnvironment initialized successfully")
        except Exception as e:
            logger.error(f"FATAL: KubeSreGymEnvironment.__init__ failed: {e}", exc_info=True)
            raise

    def reset(self) -> KubeSreGymObservation:
        logger.info("reset() called — resetting cluster...")
        try:
            return self._do_reset()
        except (ResetFailedError, InjectionFailedError) as e:
            logger.warning("reset() failed: %s", e)
            raise
        except Exception as e:
            logger.error(f"FATAL: reset() failed: {e}", exc_info=True)
            raise

    def _do_reset(self) -> KubeSreGymObservation:
        # If there's an active episode that wasn't marked done, log it as abandoned
        if self._step_count > 0 and self.scenario and self.history:
            track_type = self.scenario.failure_type
            if hasattr(self.scenario, "name") and self.scenario.name:
                track_type = f"adversarial:{self.scenario.name}"
            raw_sum = sum(h["reward"] for h in self.history)
            total_reward = raw_sum / self._step_count if self._step_count > 0 else 0.0
            self.curriculum.record(
                failure_type=track_type,
                success=False,
                steps=self._step_count,
                reward=total_reward,
            )
            logger.info(f"  === EPISODE DONE: ABANDONED | fault={track_type} | "
                        f"steps={self._step_count} | total_reward={total_reward:.2f} | "
                        f"tier={self.curriculum.get_tier_name()} | "
                        f"difficulty={self.curriculum.get_difficulty():.2f} ===")

        # Step 1: Deploy clean healthy cluster (base manifests only)
        self._reset_cluster()
        self._fault_visible = False

        skill_profile = self.curriculum.get_skill_profile()
        difficulty = self.curriculum.get_difficulty()

        # Step 2: Curriculum decides what fault to inject
        use_adversarial = (self.mode == "adversarial"
                           or self.curriculum.should_use_adversarial())

        if use_adversarial:
            # Adversarial: LLM designs a targeted compound incident
            logger.info(f"Episode {self.curriculum.episode_count + 1}: "
                        f"adversarial mode (difficulty={difficulty:.2f}, "
                        f"weak_spots={self.curriculum.get_weak_spots()})")
            self.scenario = self.designer.design(skill_profile, difficulty)
            self._inject_current_scenario(use_adversarial=True)
            if getattr(self.scenario, '_inject_success_count', 0) == 0:
                logger.warning("LLM scenario injection failed — using fallback")
                self.scenario = self.designer._fallback_scenario(difficulty)
                self._inject_current_scenario(use_adversarial=True)
            # Switch to stricter judge for adversarial
            if not isinstance(self.judge, AdversarialJudge):
                self.judge = AdversarialJudge(LLMClient())
        else:
            # Standard: curriculum picks ONE fault type, inject into clean cluster
            fault_type = self.curriculum.pick_fault_type()
            logger.info(f"Episode {self.curriculum.episode_count + 1}: "
                        f"standard mode, fault='{fault_type}' "
                        f"(difficulty={difficulty:.2f}, "
                        f"graduated={self.curriculum.get_graduated()})")
            self.scenario = self.generator.generate(
                skill_profile, difficulty, fault_type_hint=fault_type
            )
            self._inject_current_scenario(use_adversarial=False)

        # Step 3: Wait for fault to actually manifest before snapshotting
        self._fault_visible = self._wait_for_fault_visible()
        if not self._fault_visible:
            logger.warning(
                "Fault '%s' did not become visible after initial injection; retrying injection once",
                self.scenario.failure_type,
            )
            self._inject_current_scenario(use_adversarial=use_adversarial)
            self._fault_visible = self._wait_for_fault_visible()
        if not self._fault_visible:
            raise InjectionFailedError(
                f"INJECTION_FAILED: fault '{self.scenario.failure_type}' in namespace "
                f"'{self.scenario.namespace}' never became visible"
            )

        # Scale max steps with difficulty — harder scenarios need more investigation
        # Easy (0.15): 15 steps, Hard (0.80): 20 steps, Expert (0.95): 25 steps
        self.max_steps = int(self._base_max_steps + 10 * difficulty)

        self._step_count = 0
        self.history = []
        self._state = KubeSreGymState(
            episode_id=str(uuid4()),
            step_count=0,
            difficulty=difficulty,
            incident_type=self.scenario.failure_type,
            root_cause=self.scenario.root_cause,
            correct_fix=self.scenario.correct_fix_description,
            judge_persona=self.curriculum.get_judge_persona(),
            curriculum_stats=self.curriculum.get_stats(),
        )

        persona = self.curriculum.get_judge_persona()

        # Initial observation: worker-local snapshot with events scoped to the active incident.
        cluster_summary = self._build_cluster_summary(include_events=True)

        return KubeSreGymObservation(
            command_output=(
                f"PAGERDUTY ALERT: {self.scenario.alert_message}\n\n"
                f"You are the on-call SRE. Investigate and resolve this incident.\n"
                f"Use kubectl commands to diagnose, then submit:\n"
                f"  'diagnose: <root cause>'\n"
                f"  'fix: kubectl <fix command>'"
            ),
            cluster_status_summary=cluster_summary,
            active_alerts=[self.scenario.alert_message],
            steps_taken=0,
            max_steps=self.max_steps,
            hint="Start by checking pod status in the affected namespace." if persona == "junior" else "",
            done=False,
            reward=0.0,
            termination_reason="",
        )

    def _reset_cluster(self):
        last_result = None
        reset_modes = ("in_place", "recreate")
        for attempt, mode in enumerate(reset_modes):
            last_result = self.backend.reset(mode=mode)
            if last_result.success:
                logger.info(
                    "Cluster reset complete (attempt=%s mode=%s poll_count=%s)",
                    attempt + 1,
                    last_result.mode,
                    last_result.poll_count,
                )
                return last_result

            logger.warning(
                "Cluster reset attempt %s timed out after %s polls (mode=%s) — blocking: %s",
                attempt + 1,
                last_result.poll_count,
                last_result.mode,
                last_result.blocking_resources[:5],
            )
            if attempt == 0 and len(reset_modes) > 1:
                logger.info("Retrying cluster reset once in hard-recreate mode")

        blocking_preview = last_result.blocking_resources[:5] if last_result else []
        raise ResetFailedError(
            f"Cluster reset failed after 2 attempts; blocking={blocking_preview}"
        )

    def _build_cluster_summary(self, include_events: bool) -> str:
        sections = []
        for namespace in self.backend.app_namespaces:
            pods_output = self.backend.execute(f"kubectl get pods -n {namespace}")
            if pods_output and pods_output != "No resources found.":
                sections.append(f"=== {namespace.upper()} PODS ===\n{pods_output}")

        if include_events and self.scenario and self.scenario.namespace:
            events_output = self.backend.execute(f"kubectl get events -n {self.scenario.namespace}")
            if events_output and events_output != "No resources found.":
                sections.append(f"=== RECENT EVENTS ({self.scenario.namespace}) ===\n{events_output}")

        return "\n\n".join(sections)

    def _inject_current_scenario(self, use_adversarial: bool) -> None:
        if use_adversarial:
            self.designer.inject(self.scenario)
        else:
            self.backend.inject_failure(self.scenario.failure_type, self.scenario.params)

    @staticmethod
    def _fault_matches_visibility_signal(fault_type: str, info: dict) -> bool:
        status = info.get("status", "")
        ready = info.get("ready", True)
        restarts = int(info.get("restarts", 0) or 0)
        oom_killed = bool(info.get("oom_killed", False))

        if fault_type == "readiness_probe":
            return status == "Running" and not ready
        if fault_type == "oom_kill":
            return oom_killed or restarts > 0 or status not in ("Running", "Completed")
        if fault_type in {"crashloop", "bad_config", "liveness_kill"}:
            return restarts > 0 or status not in ("Running", "Completed")
        if fault_type in {"image_pull", "stuck_rollout", "pending_resources", "node_taint"}:
            return status not in ("Running", "Completed")
        return status not in ("Running", "Completed")

    def _wait_for_fault_visible(self) -> bool:
        """Poll until the injected fault is observable in the affected namespace."""
        fault_type = self.scenario.failure_type if self.scenario else ""
        affected_ns = self.scenario.namespace if self.scenario else None

        # resource_quota doesn't crash existing pods, just blocks new ones
        # scale_zero removes all pods — check for 0 pods instead of unhealthy
        if fault_type in ("resource_quota", "scale_zero", "adversarial"):
            time.sleep(3)
            return True

        for i in range(INJECT_VISIBILITY_MAX_POLLS):
            health = self.backend.check_health_detailed()
            # Only check the affected namespace
            if affected_ns and affected_ns in health:
                check_health = {affected_ns: health[affected_ns]}
            else:
                check_health = health

            visible = [
                f"{ns}/{pod}"
                for ns, pods in check_health.items()
                for pod, info in pods.items()
                if self._fault_matches_visibility_signal(fault_type, info)
            ]
            if visible:
                logger.info("Fault visible after %s polls: %s", i + 1, visible[:3])
                return True
            time.sleep(INJECT_VISIBILITY_INTERVAL)

        logger.warning(
            f"Fault '{fault_type}' not visible after {INJECT_VISIBILITY_MAX_POLLS} polls "
            f"({INJECT_VISIBILITY_MAX_POLLS * INJECT_VISIBILITY_INTERVAL}s)"
        )
        return False

    @staticmethod
    def _command_failed(output: str) -> bool:
        failure_prefixes = (
            "error:",
            "Error:",
            "ERROR:",
            "BLOCKED:",
            "Fix submitted but no kubectl command found.",
        )
        if not output:
            return False
        if output.startswith(failure_prefixes):
            return True
        return "Error from server (" in output

    def _deterministic_step_feedback(
        self,
        *,
        command: str,
        output: str,
        is_mutating: bool,
    ) -> tuple[float, str] | None:
        if output.startswith("BLOCKED:"):
            return -0.5, "Command blocked — repeated too many times."
        if output.startswith("Fix submitted but no kubectl command found."):
            return -0.4, "Fix format invalid — submit exactly one kubectl command."
        if output.startswith("error: only kubectl commands"):
            return -0.4, "Unsupported action format — submit a kubectl command or diagnose: line."
        if output.startswith("error: unknown command"):
            return -0.4, "Unsupported kubectl verb — use one of the supported kubectl commands."
        if "Error from server (NotFound)" in output:
            return -0.35, "Resource not found — check the namespace and object name."
        if is_mutating and self._command_failed(output):
            return -0.4, "Fix command failed at the Kubernetes API."
        return None

    def _latest_successful_mutating_entry(self, pending_entry: dict | None = None) -> dict | None:
        entries = list(self.history)
        if pending_entry is not None:
            entries.append(pending_entry)
        for entry in reversed(entries):
            if entry.get("mutating") and entry.get("command_succeeded"):
                return entry
        return None

    def step(self, action: KubeSreGymAction) -> KubeSreGymObservation:
        self._step_count += 1
        self._state.step_count = self._step_count
        raw_cmd = action.command.strip()
        canonical_cmd = rewrite_worker_command(raw_cmd)
        logger.info(f"  Step {self._step_count}/{self.max_steps}: {canonical_cmd}")
        if canonical_cmd != raw_cmd:
            logger.info("    -> canonicalized from: %s", raw_cmd)

        # Strip "fix:" or "diagnose:" prefix before executing
        is_fix = canonical_cmd.lower().startswith("fix:")
        is_diagnose = canonical_cmd.lower().startswith("diagnose:")

        if is_fix:
            exec_cmd = canonical_cmd[4:].strip()
        elif is_diagnose:
            exec_cmd = canonical_cmd[9:].strip()
        else:
            exec_cmd = canonical_cmd

        # Detect mutation commands as implicit fixes even without "fix:" prefix
        # This ensures the post-fix health check runs when the agent applies a fix
        _MUTATION_PATTERNS = ("kubectl set ", "kubectl patch ", "kubectl scale ",
                              "kubectl rollout restart", "kubectl rollout undo",
                              "kubectl taint ", "kubectl delete networkpolicy",
                              "kubectl delete resourcequota")
        is_mutating = any(exec_cmd.startswith(p) for p in _MUTATION_PATTERNS)
        if not is_fix and is_mutating:
            is_fix = True

        # Execute the kubectl command (if any remains after stripping prefix)
        if exec_cmd and exec_cmd.startswith("kubectl"):
            output = self.backend.execute(exec_cmd)
        elif is_diagnose:
            # "diagnose: <root cause>" — no command to execute, just the diagnosis text
            output = f"Diagnosis submitted: {exec_cmd}"
        elif is_fix and not exec_cmd.startswith("kubectl"):
            output = f"Fix submitted but no kubectl command found. Use: fix: kubectl <command>"
        else:
            output = "error: only kubectl commands, 'diagnose: <text>', and 'fix: kubectl <cmd>' are supported."

        # Penalize repeated commands — escalating penalty + circuit breaker at 3x
        repeat_count = sum(1 for h in self.history if h["command"] == canonical_cmd)
        persona = self.curriculum.get_judge_persona()
        command_namespace = extract_command_namespace(exec_cmd if exec_cmd.startswith("kubectl") else canonical_cmd)
        command_succeeded = not self._command_failed(output)

        if repeat_count >= 2:
            # Circuit breaker: block after 2 repeats, override output with hint
            output = (f"BLOCKED: You already tried this command {repeat_count + 1} times. "
                      "Try a different approach or check a different namespace.")
            reward = -0.5
            feedback = "Command blocked — repeated too many times."
            command_succeeded = False
        else:
            deterministic_feedback = self._deterministic_step_feedback(
                command=canonical_cmd,
                output=output,
                is_mutating=is_mutating,
            )
            if deterministic_feedback is not None:
                reward, feedback = deterministic_feedback
            else:
                reward, feedback = self.judge.evaluate(
                    canonical_cmd, output, self.scenario, self.history, persona
                )

        if repeat_count == 1:
            reward -= 0.3
            feedback += " Repeated command (2x) — try a different approach."

        # Log AFTER all reward adjustments so the displayed reward matches reality
        logger.info(f"    -> reward={reward:.2f} | {feedback[:80]}")
        if output:
            logger.info(f"    -> output: {output[:120].replace(chr(10), ' ')}")

        current_history_entry = {
            "step": self._step_count,
            "raw_command": raw_cmd,
            "command": canonical_cmd,
            "command_namespace": command_namespace or "",
            "mutating": is_mutating,
            "command_succeeded": command_succeeded,
            "output": output[:200],
            "reward": reward,
            "feedback": feedback,
        }

        done = False
        termination_reason = ""

        if is_fix:
            # Wait for rollout to progress (set/rollout/patch are async)
            STARTING_STATES = ("ContainerCreating", "PodInitializing")
            affected_ns = self.scenario.namespace if self.scenario else None
            is_adversarial = (self.scenario and self.scenario.failure_type == "adversarial")
            is_multi_fault = (is_adversarial
                              and hasattr(self.scenario, 'steps')
                              and len(getattr(self.scenario, 'steps', [])) > 1)

            # Snapshot restart counts BEFORE waiting — any increase = flapping
            pre_health = self.backend.check_health_detailed()
            pre_restarts = {}
            for ns, pods in pre_health.items():
                for pod_name, info in pods.items():
                    pre_restarts[f"{ns}/{pod_name}"] = info["restarts"]

            for poll in range(10):
                time.sleep(3)
                health = self.backend.check_health_detailed()
                if is_multi_fault:
                    check_health = health
                elif affected_ns and affected_ns in health:
                    check_health = {affected_ns: health[affected_ns]}
                else:
                    check_health = health

                all_pods = [
                    (f"{ns}/{name}", info)
                    for ns, pods in check_health.items()
                    for name, info in pods.items()
                ]
                total_count = len(all_pods)
                # Pods must be both Running AND Ready (not just Running).
                # A pod with a broken readiness probe is Running but not Ready.
                healthy_count = sum(
                    1 for _, info in all_pods
                    if (info["status"] == "Completed") or
                       (info["status"] == "Running" and info.get("ready", True))
                )
                starting_count = sum(1 for _, info in all_pods
                                     if info["status"] in STARTING_STATES)
                restarts_increased = any(
                    info["restarts"] > pre_restarts.get(key, 0)
                    for key, info in all_pods
                )

                expected_pods = 0
                for ns, deploys in HEALTHY_STATE.items():
                    if is_multi_fault or ns == affected_ns or affected_ns is None:
                        if ns in check_health:
                            expected_pods += sum(d["replicas"] for d in deploys.values())

                all_healthy = (healthy_count >= expected_pods
                               and healthy_count == total_count
                               and total_count > 0
                               and not restarts_increased)

                if all_healthy:
                    break
                if starting_count == 0 and poll >= 3:
                    break

                if all_healthy:
                    snapshot_lines = ["NAMESPACE    NAME    STATUS    RESTARTS"]
                    for ns, pods in health.items():
                        for pname, info in pods.items():
                            snapshot_lines.append(
                                f"{ns}    {pname}    {info['status']}    {info['restarts']}"
                            )
                    cluster_snapshot = "\n".join(snapshot_lines)
                    latest_mutation = self._latest_successful_mutating_entry(current_history_entry)
                    if not self._fault_visible:
                        judge_resolved = False
                        judge_reason = "Injected fault never became visible, so the resolution cannot be trusted."
                    elif latest_mutation is None:
                        judge_resolved = False
                        judge_reason = "No successful mutating fix command was recorded."
                    elif latest_mutation.get("command_namespace") != self.scenario.namespace:
                        judge_resolved = False
                        judge_reason = (
                            f"Latest successful fix targeted namespace "
                            f"{latest_mutation.get('command_namespace')!r}, expected {self.scenario.namespace!r}."
                        )
                    elif self._command_failed(output):
                        judge_resolved = False
                        judge_reason = "Latest fix command returned an error."
                    else:
                        judge_resolved, judge_reason = self.judge.verify_resolution(
                            self.scenario,
                            self.history + [{
                                "step": self._step_count,
                                "command": canonical_cmd,
                                "output": output[:200],
                            }],
                            cluster_snapshot,
                        )
                    if judge_resolved:
                        done = True
                        termination_reason = "resolved"
                        difficulty = self.curriculum.get_difficulty()
                        base_bonus = 1.0 + difficulty * 2.0
                    efficiency = base_bonus + 2.0 * (1.0 - self._step_count / self.max_steps)
                    reward += efficiency
                    feedback = f"Incident resolved! All pods healthy. (bonus: +{efficiency:.1f})"
                else:
                    feedback += f" Pods appear healthy but fix not confirmed: {judge_reason}"
            else:
                feedback += f" Fix applied. {healthy_count}/{expected_pods} expected pods healthy."

        if self._step_count >= self.max_steps:
            done = True
            termination_reason = "timeout"
            # Wipe out accumulated per-step rewards — failed episode should be net negative.
            # This ensures GRPO gets a clear negative signal for unresolved incidents.
            raw_sum = sum(h["reward"] for h in self.history) + reward
            reward -= raw_sum + 2.0  # net total will be -2.0
            feedback = "Timeout -- incident remains unresolved."

        current_history_entry["reward"] = reward
        current_history_entry["feedback"] = feedback
        current_history_entry["output"] = output[:200]
        self.history.append(current_history_entry)

        if done:
            # Track adversarial scenarios by name for curriculum granularity
            track_type = self.scenario.failure_type
            if hasattr(self.scenario, "name") and self.scenario.name:
                track_type = f"adversarial:{self.scenario.name}"

            # Normalize total reward by number of steps to avoid rewarding
            # long episodes over efficient ones
            raw_sum = sum(h["reward"] for h in self.history)
            total_reward = raw_sum / self._step_count if self._step_count > 0 else 0.0
            resolved = "Incident resolved!" in feedback
            self.curriculum.record(
                failure_type=track_type,
                success=resolved,
                steps=self._step_count,
                reward=total_reward,
            )
            self._state.is_resolved = resolved
            self._state.cumulative_reward = total_reward

            logger.info(f"  === EPISODE DONE: {'RESOLVED' if resolved else 'FAILED'} | "
                        f"fault={track_type} | steps={self._step_count} | "
                        f"total_reward={total_reward:.2f} | "
                        f"tier={self.curriculum.get_tier_name()} | "
                        f"difficulty={self.curriculum.get_difficulty():.2f} ===")

            # Save step count before zeroing (for transcript)
            episode_steps = self._step_count
            if not termination_reason:
                termination_reason = "resolved" if resolved else "timeout"

            # Mark episode as complete so _do_reset() doesn't double-log as ABANDONED
            self._step_count = 0

            # Save episode transcript to JSONL
            try:
                transcript = {
                    "episode": self.curriculum.episode_count,
                    "fault_type": track_type,
                    "resolved": resolved,
                    "steps": episode_steps,
                    "total_reward": total_reward,
                    "difficulty": self.curriculum.get_difficulty(),
                    "tier": self.curriculum.get_tier_name(),
                    "alert": self.scenario.alert_message,
                    "root_cause": self.scenario.root_cause,
                    "correct_fix": self.scenario.correct_fix_description,
                    "initial_observation": {
                        "cluster_status": self._state.curriculum_stats,
                        "incident_type": self._state.incident_type,
                    },
                    "history": self.history,
                }
                log_path = os.environ.get("EPISODE_LOG", "episode_transcripts.jsonl")
                with open(log_path, "a") as f:
                    f.write(json.dumps(transcript) + "\n")
            except Exception as e:
                logger.warning(f"Failed to save episode transcript: {e}")

        # Only auto-fetch cluster summary after fix attempts or on done
        # Otherwise the agent should run its own diagnostic commands
        if is_fix or done:
            cluster_summary = self._build_cluster_summary(include_events=False)
        else:
            cluster_summary = ""

        return KubeSreGymObservation(
            command_output=output,
            cluster_status_summary=cluster_summary,
            active_alerts=[self.scenario.alert_message] if not done else [],
            steps_taken=episode_steps if done else self._step_count,
            max_steps=self.max_steps,
            hint=feedback if persona != "principal" else "",
            done=done,
            reward=reward,
            termination_reason=termination_reason,
        )

    @property
    def state(self) -> KubeSreGymState:
        return self._state
