"""
GRPO Training Script — K8s SRE Agent

Multi-GPU architecture (all 8 GPUs active):
  GPUs 0-4: Training (5-GPU DDP, BF16 LoRA)
  GPUs 5-6: Judge vLLM (Nemotron-120B FP8, TP=2, separate judge-venv, port 8002)
  GPU 7:    Agent vLLM (Qwen3-8B, trl vllm-serve --enforce_eager, port 8000)

  16 env workers on ports 8010-8025, each with WORKER_ID namespace isolation.
  All-rank rollouts: every DDP rank runs episodes in parallel.

Launch:
  bash deploy/setup.sh         # one-time: k3s, venvs, models, sample app
  bash launch_optimized.sh 16  # starts everything in tmux 'sre-opt'
"""

from __future__ import annotations

import argparse
import contextlib
import logging
import os
import time
from datetime import datetime
from pathlib import Path
from threading import Lock

# Lock for vLLM generation — colocate mode is NOT thread-safe.
# In server mode, HTTP calls are thread-safe so we use nullcontext (set in main()).
_vllm_lock = Lock()

# Help PyTorch reuse fragmented GPU memory (critical for TRL+vLLM colocate on 80GB)
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

# Silence TRL experimental warning for rollout_func
os.environ.setdefault("TRL_EXPERIMENTAL_SILENCE", "1")

import torch
import torch.distributed as dist
from datasets import Dataset
from transformers import AutoTokenizer

from peft import LoraConfig
from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments
from trl import GRPOConfig, GRPOTrainer
from trl.experimental.openenv import generate_rollout_completions

# Requires: pip install -e ".[train]"  (from repo root)
try:
    from kube_sre_gym import KubeSreGymEnv, KubeSreGymAction
except ImportError:
    from . import KubeSreGymEnv, KubeSreGymAction


# ---- TRL 0.29.0 / vLLM 0.11.x compatibility ----
# TRL 0.29.0 expects vLLM logprobs as list-of-lists (top-k per token),
# but vLLM 0.11.x returns plain floats. Patch until TRL releases a fix.
# See: https://github.com/huggingface/trl/issues/4159

_orig_vllm_gen = None

def _patch_vllm_generate(trainer):
    """Wrap vLLM generate to ensure logprobs are in top-k list format."""
    global _orig_vllm_gen
    if _orig_vllm_gen is not None or not hasattr(trainer, 'vllm_generation'):
        return
    _orig_vllm_gen = trainer.vllm_generation.generate

    def _wrapped_generate(**kwargs):
        result = _orig_vllm_gen(**kwargs)
        prompt_ids, completion_ids, logprobs, *rest = result
        # If logprobs are plain floats, wrap them in lists for TRL's lp[0]
        if logprobs and logprobs[0] and isinstance(logprobs[0][0], float):
            logprobs = [[[lp] for lp in seq] for seq in logprobs]
        return (prompt_ids, completion_ids, logprobs, *rest)

    trainer.vllm_generation.generate = _wrapped_generate

def patch_trl_vllm_compat():
    """Apply TRL/vLLM compatibility patches. Call before trainer.train()."""
    _orig_train = GRPOTrainer.train

    def _patched_train(self, *args, **kwargs):
        _patch_vllm_generate(self)
        return _orig_train(self, *args, **kwargs)

    GRPOTrainer.train = _patched_train

# Auto-apply patches when running as script
if __name__ != "__main__":
    # Module import — patches available but not auto-applied
    pass
else:
    patch_trl_vllm_compat()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# ============================================================
# System prompt
# ============================================================

SYSTEM_PROMPT = """You are a Kubernetes SRE on-call. Diagnose and fix ALL broken services.

Output ONLY a single kubectl command. No explanations, no markdown, no commentary.

NAMESPACES: payments, frontend, auth

WORKFLOW:
1. kubectl get pods -A                          (triage: find broken pods)
2. kubectl describe pod <pod> -n <ns>           (investigate: find root cause)
3. kubectl logs <pod> -n <ns>                   (check application logs)
4+ Apply the fix matching what you found.

DIAGNOSIS GUIDE — match the symptoms to the fix:

  OOMKilled (exit code 137, pod restarts):
    kubectl set resources deployment/<name> -n <ns> --limits=memory=256Mi

  ImagePullBackOff / ErrImagePull:
    kubectl set image deployment/<name> -n <ns> <container>=<correct-image>
    Images: payment-gateway=nginx:1.25, web-app=nginx:1.25, auth-service=nginx:1.25, payment-api=python:3.11-slim, redis=redis:7

  CrashLoopBackOff (exit code 1, bad command):
    kubectl rollout restart deployment/<name> -n <ns>

  CrashLoopBackOff (logs show "Liveness probe failed" in events, but app logs are clean):
    The liveness probe is wrong, not the app. Remove or fix it:
    kubectl patch deployment/<name> -n <ns> -p '{"spec":{"template":{"spec":{"containers":[{"name":"<container>","livenessProbe":null}]}}}}'

  Running but 0/1 READY (readiness probe failing, service has no endpoints):
    kubectl get endpoints -n <ns>              (confirm <none>)
    kubectl patch deployment/<name> -n <ns> -p '{"spec":{"template":{"spec":{"containers":[{"name":"<container>","readinessProbe":null}]}}}}'

  Pending (describe shows "Insufficient cpu" or "Insufficient memory"):
    kubectl set resources deployment/<name> -n <ns> --requests=cpu=50m,memory=64Mi --limits=memory=256Mi

  Pending (describe shows "node had taints that the pod didn't tolerate"):
    kubectl get nodes                          (find node name)
    kubectl describe node <node>               (find the taint)
    kubectl taint node <node> <taint-key>:<effect>-

  0/0 READY (scaled to zero):
    kubectl scale deployment/<name> -n <ns> --replicas=N
    Counts: payment-gateway=2, web-app=2, auth-service=2, payment-api=1, payment-worker=1, frontend-cache=1

  Stuck rollout (old pods Running + new pod ImagePullBackOff, rollout not progressing):
    kubectl rollout undo deployment/<name> -n <ns>

  Bad DATABASE_URL (payment-worker CrashLoopBackOff, logs show connection error):
    kubectl set env deployment/payment-worker -n payments DATABASE_URL=postgres://payments_user:payments_pass@payment-db.payments.svc.cluster.local:5432/payments

  ResourceQuota blocking pods (events show "forbidden: exceeded quota"):
    kubectl get resourcequota -n <ns>
    kubectl delete resourcequota <name> -n <ns>

AFTER each fix: kubectl get pods -A (check ALL namespaces for remaining faults)

RULES:
- You MUST attempt a fix command by step 6. Only diagnosing will FAIL the incident.
- There may be 2-3 faults across DIFFERENT namespaces. Fix ALL of them.
- Never repeat the same command. If it failed, try a different approach.
- Read the describe output carefully — the root cause is always there."""


# ============================================================
# Args
# ============================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GRPO training for K8s SRE agent")
    parser.add_argument("--model-id", default="Qwen/Qwen3-8B", help="Agent model to fine-tune")
    parser.add_argument("--env-url", default="http://localhost:8000", help="OpenEnv server base URL (worker 0)")
    parser.add_argument("--num-env-workers", type=int, default=1, help="Parallel env workers (each on consecutive ports)")
    parser.add_argument("--dataset-size", type=int, default=50, help="Number of training episodes")
    parser.add_argument("--max-turns", type=int, default=25, help="Max commands per episode")
    parser.add_argument("--max-new-tokens", type=int, default=256, help="Max tokens per agent response")
    parser.add_argument("--num-generations", type=int, default=8, help="G for GRPO (8+ recommended for stable advantage estimation)")
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=2)
    parser.add_argument("--num-epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=200, help="Max GRPO training steps (early stopping may terminate sooner)")
    parser.add_argument("--early-stop-threshold", type=float, default=0.75, help="Resolution rate to trigger early stopping (0.0 to disable)")
    parser.add_argument("--early-stop-window", type=int, default=50, help="Episode window for early stopping check")
    parser.add_argument("--save-steps", type=int, default=10)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--push-to-hub", action="store_true", help="Push model to HF Hub after training")
    parser.add_argument("--hub-repo", default=None, help="HF Hub repo, e.g. your-name/k8s-sre-agent")
    parser.add_argument(
        "--vllm-mode", choices=("colocate", "server"), default="colocate",
        help="vLLM mode: colocate (1 GPU) or server (separate vLLM process)",
    )
    parser.add_argument("--vllm-server-url", default="http://localhost:8001", help="vLLM server URL (server mode)")
    parser.add_argument("--vllm-server-timeout", type=float, default=60.0, help="Seconds to wait for the vLLM server")
    parser.add_argument("--vllm-gpu-memory-utilization", type=float, default=0.5, help="vLLM GPU memory fraction (0.0-1.0)")
    parser.add_argument("--max-prompt-tokens", type=int, default=3072, help="Hard cap for rendered prompt tokens")
    parser.add_argument("--temperature", type=float, default=1.3)  # T>1 for 8B+ models to prevent premature convergence
    parser.add_argument("--logging-steps", type=int, default=1)
    parser.add_argument("--lora-r", type=int, default=64, help="LoRA rank")
    parser.add_argument("--lora-alpha", type=int, default=128, help="LoRA alpha (typically 2x rank)")
    parser.add_argument("--lora-dropout", type=float, default=0.05, help="LoRA dropout")
    parser.add_argument("--report-to", default="none", choices=("tensorboard", "wandb", "none"),
                        help="Logging backend for reward curves (default: none, uses CSV instead)")
    parser.add_argument("--reward-log", default="reward_log.csv",
                        help="CSV file for per-episode reward logging")
    return parser.parse_args()


# ============================================================
# Helpers
# ============================================================

def sanitize_name(name: str) -> str:
    return name.replace("/", "-")


def _truncate_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "... (truncated)"


def format_observation(obs, *, include_cluster_status: bool = True) -> str:
    """Format observation into agent-readable text."""
    command_output = getattr(obs, "command_output", "") or ""
    cluster_status = getattr(obs, "cluster_status_summary", "") or ""
    hint = getattr(obs, "hint", "") or ""
    steps = getattr(obs, "steps_taken", 0)
    max_steps = getattr(obs, "max_steps", 15)

    text = command_output
    if include_cluster_status and cluster_status:
        text += f"\n\nCURRENT CLUSTER STATUS:\n{cluster_status}"

    if hint:
        text += f"\n\nHINT: {hint}"

    remaining = max_steps - steps
    text += f"\n\nStep {steps}/{max_steps}."
    if remaining <= 5 and steps > 0:
        text += f" WARNING: Only {remaining} steps left! Apply fixes NOW or the incident will timeout."
    else:
        text += " Diagnose and fix this incident."
    return text


def format_history(
    history: list[dict],
    *,
    max_entries: int = 6,
    max_output_chars: int = 160,
    max_feedback_chars: int = 160,
) -> str:
    """Format conversation history into a condensed summary for the agent."""
    if not history:
        return ""
    lines = ["PREVIOUS COMMANDS AND RESULTS:"]
    for entry in history[-max_entries:]:
        cmd = entry["command"]
        output = _truncate_text(entry.get("output", ""), max_output_chars)
        feedback = _truncate_text(entry.get("feedback", ""), max_feedback_chars)
        lines.append(f"$ {cmd}")
        lines.append(f"  Output: {output}")
        if feedback:
            lines.append(f"  Feedback: {feedback}")
    return "\n".join(lines)


def count_prompt_tokens(tokenizer, prompt_text: str) -> int:
    return len(tokenizer(prompt_text, add_special_tokens=False)["input_ids"])


def build_bounded_prompt(
    tokenizer,
    system_prompt: str,
    observation,
    conversation_history: list[dict],
    *,
    max_prompt_tokens: int,
) -> dict[str, object]:
    history_slice = conversation_history[-6:]
    include_cluster_status = True

    while True:
        history_text = format_history(
            history_slice,
            max_entries=6,
            max_output_chars=160,
            max_feedback_chars=160,
        )
        obs_text = format_observation(observation, include_cluster_status=include_cluster_status)
        if history_text:
            user_prompt = f"{history_text}\n\n---\n\nCURRENT OBSERVATION:\n{obs_text}"
        else:
            user_prompt = obs_text

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        prompt_text = apply_chat_template(tokenizer, messages)
        prompt_tokens = count_prompt_tokens(tokenizer, prompt_text)
        snapshot_chars = len(getattr(observation, "cluster_status_summary", "") or "") if include_cluster_status else 0

        if prompt_tokens <= max_prompt_tokens:
            return {
                "prompt_text": prompt_text,
                "prompt_tokens": prompt_tokens,
                "history_entries": len(history_slice),
                "cluster_status_included": include_cluster_status,
                "snapshot_chars": snapshot_chars,
                "over_budget": False,
            }

        if history_slice:
            history_slice = history_slice[1:]
            continue

        if include_cluster_status and getattr(observation, "cluster_status_summary", ""):
            include_cluster_status = False
            continue

        return {
            "prompt_text": prompt_text,
            "prompt_tokens": prompt_tokens,
            "history_entries": 0,
            "cluster_status_included": include_cluster_status,
            "snapshot_chars": snapshot_chars,
            "over_budget": True,
        }


def parse_commands(text: str) -> list[str]:
    """Extract kubectl/diagnose/fix commands from agent response.

    Returns at most 2 commands per turn to prevent the agent from spamming
    duplicate commands in a single response. The system prompt tells the agent
    to output one command at a time.
    """
    commands = []
    seen = set()
    for line in text.strip().split("\n"):
        line = line.strip()
        if line.startswith(("kubectl ", "diagnose:", "fix:")):
            if line not in seen:
                commands.append(line)
                seen.add(line)
        elif line.startswith(("- kubectl", "* kubectl", "> kubectl")):
            cmd = line.lstrip("-*> ")
            if cmd not in seen:
                commands.append(cmd)
                seen.add(cmd)
        if len(commands) >= 2:
            break
    return commands


def apply_chat_template(tokenizer, messages):
    """Apply chat template with fallback if enable_thinking is not supported."""
    try:
        return tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
        )


# ============================================================
# Rollout — one full SRE episode
# ============================================================

def rollout_once(
    trainer: GRPOTrainer,
    env: KubeSreGymEnv,
    tokenizer: AutoTokenizer,
    system_prompt: str,
    max_turns: int,
    max_prompt_tokens: int,
) -> dict[str, list]:
    """
    Run one full K8s incident episode.

    The agent builds a conversation history across turns so it can do
    multi-step diagnosis (triage -> investigate -> fix -> verify).
    Each turn, the full history is included in the prompt so the agent
    knows what it already tried.

    Token accumulation: prompt_ids and completion_ids are extended across
    turns. This matches the TRL OpenEnv pattern (see wordle example) —
    GRPO assigns episode-level reward to the full token sequence.
    """
    result = env.reset()
    observation = result.observation

    prompt_ids: list[int] = []
    completion_ids: list[int] = []
    logprobs: list[float] = []
    step_rewards: list[float] = []

    # Conversation history — agent needs this to avoid repeating commands
    # and to build on previous investigation results
    conversation_history: list[dict] = []

    MAX_TOTAL_TOKENS = 4096  # cap to prevent OOM during backward pass
    is_main_process = getattr(getattr(trainer, "accelerator", None), "is_main_process", True)

    for _turn in range(max_turns):
        if result.done:
            break

        # Stop if we've accumulated too many tokens (prevents CUDA OOM)
        if len(completion_ids) >= MAX_TOTAL_TOKENS:
            break

        prompt_payload = build_bounded_prompt(
            tokenizer,
            system_prompt,
            observation,
            conversation_history,
            max_prompt_tokens=max_prompt_tokens,
        )
        prompt_text = prompt_payload["prompt_text"]
        prompt_tokens = prompt_payload["prompt_tokens"]
        history_entries = prompt_payload["history_entries"]
        cluster_status_included = prompt_payload["cluster_status_included"]
        snapshot_chars = prompt_payload["snapshot_chars"]

        if prompt_payload["over_budget"]:
            logger.warning(
                "Skipping generation because prompt exceeds budget even after trimming "
                "(tokens=%s, budget=%s, history_entries=%s, cluster_status_included=%s, snapshot_chars=%s)",
                prompt_tokens,
                max_prompt_tokens,
                history_entries,
                cluster_status_included,
                snapshot_chars,
            )
            step_rewards.append(-0.25)
            conversation_history.append({
                "command": "(generation skipped)",
                "output": "Prompt exceeded token budget.",
                "reward": -0.25,
                "feedback": "Cluster snapshot omitted but prompt still did not fit.",
            })
            break

        if is_main_process:
            logger.info(
                "Prompt stats: tokens=%s history_entries=%s cluster_status_included=%s snapshot_chars=%s",
                prompt_tokens,
                history_entries,
                cluster_status_included,
                snapshot_chars,
            )

        # Generate with vLLM via TRL (serialized — colocate mode isn't thread-safe)
        generation_started = time.perf_counter()
        try:
            with _vllm_lock:
                rollout_outputs = generate_rollout_completions(trainer, [prompt_text])[0]
        except Exception:
            logger.exception(
                "Generation failed (prompt_tokens=%s, history_entries=%s, cluster_status_included=%s, snapshot_chars=%s)",
                prompt_tokens,
                history_entries,
                cluster_status_included,
                snapshot_chars,
            )
            raise
        generation_latency = time.perf_counter() - generation_started
        if is_main_process:
            logger.info("Generation latency: %.2fs", generation_latency)
        if not prompt_ids:
            # First turn only: keep as the initial prompt context
            prompt_ids = list(rollout_outputs["prompt_ids"])
        completion_ids.extend(rollout_outputs["completion_ids"])
        logprobs.extend(rollout_outputs["logprobs"])

        completion_text = rollout_outputs.get("text") or tokenizer.decode(
            rollout_outputs["completion_ids"], skip_special_tokens=True
        )

        # Parse and execute commands on real cluster
        commands = parse_commands(completion_text)
        if not commands:
            step_rewards.append(-0.5)
            conversation_history.append({
                "agent_text": completion_text[:500],
                "command": completion_text[:100].strip(),
                "output": "(no valid command parsed)",
                "reward": -0.5,
                "feedback": "Invalid output — expected kubectl/diagnose:/fix: command.",
            })
            continue

        for cmd in commands:
            try:
                result = env.step(KubeSreGymAction(command=cmd))
                reward = float(result.reward or 0.0)
                step_rewards.append(reward)
                observation = result.observation

                # Record in history for next turn's context
                cmd_output = getattr(observation, "command_output", "") or ""
                hint = getattr(observation, "hint", "") or ""
                conversation_history.append({
                    "agent_text": completion_text[:500],
                    "command": cmd,
                    "output": cmd_output[:500],
                    "reward": reward,
                    "feedback": hint,
                })

                if result.done:
                    break
            except Exception as e:
                logger.warning(f"Step error: {e}")
                step_rewards.append(-0.1)
                conversation_history.append({
                    "command": cmd,
                    "output": f"ERROR: {e}",
                    "reward": -0.1,
                    "feedback": "",
                })
                break

    # Aggregate rewards
    total_reward = sum(step_rewards) if step_rewards else -1.0

    # Fallback: if episode didn't complete (rollout ran out of turns before
    # env timeout fired), force a negative reward. Without this, ABANDONED
    # episodes accumulate positive diagnostic rewards and GRPO learns to
    # diagnose forever instead of fixing.
    if not getattr(result, 'done', False):
        total_reward = -2.0

    # Save detailed agent transcript for eval/SFT
    try:
        import json
        transcript_path = os.environ.get("AGENT_TRANSCRIPT_LOG", "agent_transcripts.jsonl")
        initial_obs = getattr(observation, "command_output", "") or ""
        agent_transcript = {
            "total_reward": total_reward,
            "num_steps": len(conversation_history),
            "resolved": result.done and total_reward > 0,
            "conversation": conversation_history,
        }
        with open(transcript_path, "a") as f:
            f.write(json.dumps(agent_transcript) + "\n")
    except Exception as e:
        logger.warning(f"Failed to save agent transcript: {e}")

    return {
        "prompt_ids": prompt_ids,
        "completion_ids": completion_ids,
        "logprobs": logprobs,
        "total_reward": total_reward,
    }


# ============================================================
# Reward functions (TRL convention)
# ============================================================

def reward_total(completions: list[str], **kwargs) -> list[float]:
    rewards = kwargs.get("total_reward") if kwargs else None
    return [float(r) for r in rewards] if rewards else [0.0 for _ in completions]


# ============================================================
# Early stopping callback
# ============================================================

class MasteryEarlyStopCallback(TrainerCallback):
    """Stop training when the agent has mastered the curriculum.

    Checks after each training step whether the resolution rate over the
    last `window` episodes exceeds `threshold`. If so for `patience`
    consecutive checks, training stops.

    Also prevents premature stopping by requiring a minimum number of
    episodes before the check activates.
    """

    def __init__(self, all_rewards: list, threshold: float = 0.75,
                 window: int = 50, patience: int = 3, min_episodes: int = 100):
        self.all_rewards = all_rewards
        self.threshold = threshold
        self.window = window
        self.patience = patience
        self.min_episodes = min_episodes
        self._consecutive_above = 0

    def on_step_end(self, args: TrainingArguments, state: TrainerState,
                    control: TrainerControl, **kwargs):
        n = len(self.all_rewards)
        if n < max(self.window, self.min_episodes):
            return

        recent = self.all_rewards[-self.window:]
        resolution_rate = sum(1 for r in recent if r > 0) / len(recent)

        if resolution_rate >= self.threshold:
            self._consecutive_above += 1
            if self._consecutive_above >= self.patience:
                logger.info(
                    f"Early stop: resolution rate {resolution_rate:.0%} >= "
                    f"{self.threshold:.0%} for {self.patience} consecutive steps "
                    f"({n} episodes). Agent has mastered the curriculum."
                )
                control.should_training_stop = True
        else:
            self._consecutive_above = 0


class TemperatureAnnealCallback(TrainerCallback):
    """Lower temperature after initial exploration to stabilize policy."""

    def __init__(self, end_temp: float = 0.9, anneal_step: int = 20):
        self.end_temp = end_temp
        self.anneal_step = anneal_step
        self._applied = False

    def on_step_begin(self, args: TrainingArguments, state: TrainerState,
                      control: TrainerControl, **kwargs):
        if not self._applied and state.global_step >= self.anneal_step:
            old_temp = args.temperature
            args.temperature = self.end_temp
            logger.info(
                f"Temperature annealed: {old_temp} -> {self.end_temp} at step {state.global_step}"
            )
            self._applied = True

# ============================================================
# Reward visualization
# ============================================================

def plot_rewards(csv_path: Path, out_path: Path = None):
    """Plot reward curves from the CSV log. Works without tensorboard."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    episodes, totals, diags, fixes = [], [], [], []
    with open(csv_path) as f:
        reader = __import__("csv").reader(f)
        next(reader)  # skip header
        for row in reader:
            episodes.append(int(row[0]))
            totals.append(float(row[1]))
            diags.append(float(row[2]))
            fixes.append(float(row[3]))

    if not episodes:
        logger.warning("No episodes to plot")
        return

    fig, ax1 = plt.subplots(1, 1, figsize=(12, 6))

    # Rolling average
    window = min(10, len(episodes))
    def rolling_avg(vals):
        return [sum(vals[max(0,i-window):i+1]) / min(i+1, window) for i in range(len(vals))]

    rolling = rolling_avg(totals)

    # Total reward with rolling average
    ax1.plot(episodes, totals, alpha=0.25, color="blue", marker="o", markersize=3, label="Per episode")
    ax1.plot(episodes, rolling, color="blue", linewidth=2.5, label=f"Rolling avg ({window})")

    # Trend line
    import numpy as np
    z = np.polyfit(episodes, totals, 1)
    trend = np.poly1d(z)
    ax1.plot(episodes, trend(episodes), color="red", linewidth=1.5, linestyle="--",
             label=f"Trend ({'↑' if z[0] > 0 else '↓'} {abs(z[0]):.3f}/ep)")

    ax1.set_ylabel("Total Reward")
    ax1.set_xlabel("Episode")
    ax1.set_title("K8s SRE Agent — GRPO Training Reward Curve")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.axhline(y=0, color="gray", linestyle="--", alpha=0.5)

    # Annotate stats
    ax1.text(0.02, 0.02, f"Episodes: {len(episodes)} | Final avg: {rolling[-1]:.2f} | Best: {max(totals):.2f}",
             transform=ax1.transAxes, fontsize=9, verticalalignment="bottom",
             bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))

    plt.tight_layout()
    save_path = out_path or csv_path.with_suffix(".png")
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info(f"Reward plot saved to {save_path}")



# ============================================================
# All-rank rollout support
# ============================================================

def _assign_workers(all_envs: list, rank: int, world_size: int) -> list:
    """Assign a contiguous chunk of env workers to this DDP rank."""
    n = len(all_envs)
    chunk = n // world_size
    remainder = n % world_size
    if rank < remainder:
        start = rank * (chunk + 1)
        count = chunk + 1
    else:
        start = remainder * (chunk + 1) + (rank - remainder) * chunk
        count = chunk
    return all_envs[start:start + count]


def _patch_all_rank_generate(trainer, rank_aware_rollout_fn):
    """Monkey-patch VLLMGeneration.generate() to run rollouts on all DDP ranks.

    Replaces TRL's default rank-0-only pattern (gather -> rollout on rank 0 -> broadcast)
    with an all-rank pattern (all_gather prompts -> each rank runs its shard -> all_gather results).
    """
    original_generate = trainer.vllm_generation.generate

    def all_rank_generate(prompts=None, **kwargs):
        if prompts is None:
            prompts = kwargs.pop("prompts", [])

        if not dist.is_initialized() or dist.get_world_size() <= 1:
            return original_generate(prompts=prompts, **kwargs)

        # Step 1: All-gather prompts from all ranks
        gathered_prompts = [None] * dist.get_world_size()
        dist.all_gather_object(gathered_prompts, list(prompts))
        all_prompts = [p for rank_ps in gathered_prompts for p in rank_ps]

        # Step 2: All ranks call rank-aware rollout (shards + all_gathers internally)
        output = rank_aware_rollout_fn(all_prompts, trainer)

        # Step 3: Each rank slices its portion
        local_bs = len(prompts)
        rank = trainer.accelerator.process_index
        start = rank * local_bs
        end = start + local_bs

        sliced_extra = {}
        for k, v in output.items():
            if k not in ("prompt_ids", "completion_ids", "logprobs"):
                sliced_extra[k] = v[start:end] if isinstance(v, list) else v

        return (
            output["prompt_ids"][start:end],
            output["completion_ids"][start:end],
            output["logprobs"][start:end],
            None,
            sliced_extra,
        )

    trainer.vllm_generation.generate = all_rank_generate
    logger.info("Patched VLLMGeneration.generate() for all-rank rollouts")

# ============================================================
# Main
# ============================================================

def main() -> None:
    patch_trl_vllm_compat()
    args = parse_args()

    logger.info("=" * 60)
    logger.info("K8s SRE Agent — GRPO Training (OpenEnv + TRL)")
    logger.info("=" * 60)
    logger.info(f"Agent model:    {args.model_id}")
    logger.info(f"Env URL:        {args.env_url}")
    logger.info(f"Env workers:    {args.num_env_workers}")
    logger.info(f"Episodes:       {args.dataset_size}")
    logger.info(f"Generations/G:  {args.num_generations}")
    logger.info(f"vLLM mode:      {args.vllm_mode}")

    # Server mode: HTTP is thread-safe, no lock needed
    global _vllm_lock
    if args.vllm_mode == "server":
        _vllm_lock = contextlib.nullcontext()
        logger.info("vLLM lock disabled (server mode — HTTP is thread-safe)")
    logger.info(f"Prompt budget:  {args.max_prompt_tokens} tokens")

    # ---- Tokenizer ----
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ---- Connect to OpenEnv server(s) ----
    # Each DDP rank gets a subset of env workers for all-rank rollouts.
    base_port = int(args.env_url.rsplit(":", 1)[-1])
    base_url = args.env_url.rsplit(":", 1)[0]
    all_envs = []
    for i in range(args.num_env_workers):
        url = f"{base_url}:{base_port + i}"
        all_envs.append(KubeSreGymEnv(base_url=url))

    _rank = dist.get_rank() if dist.is_initialized() else 0
    _world = dist.get_world_size() if dist.is_initialized() else 1
    envs = _assign_workers(all_envs, _rank, _world)
    if envs:
        first_idx = all_envs.index(envs[0])
        last_idx = all_envs.index(envs[-1])
        logger.info(f"  Rank {_rank}/{_world}: {len(envs)} env workers "
                    f"(ports {base_port + first_idx}-{base_port + last_idx})")
    else:
        logger.warning(f"  Rank {_rank}/{_world}: no env workers assigned!")
    env = envs[0] if envs else all_envs[0]

    # ---- Dataset (each entry triggers one episode) ----
    dataset_prompt = "Diagnose and fix this Kubernetes incident."
    dataset = Dataset.from_dict({"prompt": [dataset_prompt] * args.dataset_size})

    # ---- GRPO Config (matches wordle.py pattern) ----
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    default_output_dir = Path("outputs") / f"k8s-sre-grpo-{sanitize_name(args.model_id)}-{timestamp}"
    output_dir = Path(args.output_dir or default_output_dir)

    grpo_config = GRPOConfig(
        use_vllm=True,
        vllm_mode=args.vllm_mode,
        vllm_server_base_url=args.vllm_server_url if args.vllm_mode == "server" else None,
        vllm_server_timeout=args.vllm_server_timeout,
        vllm_gpu_memory_utilization=args.vllm_gpu_memory_utilization,
        output_dir=str(output_dir),
        max_steps=args.max_steps,
        num_train_epochs=args.num_epochs,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",  # cosine decay works well with GRPO
        warmup_steps=0,
        max_grad_norm=1.0,  # standard clipping (0.1 was too conservative)
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        per_device_train_batch_size=1,
        generation_batch_size=args.num_generations,
        num_generations=args.num_generations,
        max_completion_length=args.max_new_tokens,
        logging_steps=args.logging_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        temperature=args.temperature,
        report_to=args.report_to,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        push_to_hub=args.push_to_hub,
        hub_model_id=args.hub_repo if args.push_to_hub else None,
        hub_strategy="every_save",  # push each checkpoint to HF, not just final
        save_total_limit=3,  # keep last 3 checkpoints to save disk
        # DAPO-style improvements over vanilla GRPO:
        loss_type="dapo",  # asymmetric clipping + dynamic sampling
        mask_truncated_completions=True,  # exclude token-capped episodes from loss
        beta=0.01,  # lighter KL penalty — model needs to diverge from base
    )

    # ---- Reward CSV logger ----
    import csv
    reward_log_path = output_dir / args.reward_log
    output_dir.mkdir(parents=True, exist_ok=True)
    episode_counter = [0]  # mutable counter for closure
    all_rewards = []  # track all episode rewards for running stats

    with open(reward_log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "total_reward", "timestamp"])

    def _log_episode(total_r: float):
        episode_counter[0] += 1
        all_rewards.append(total_r)
        with open(reward_log_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([episode_counter[0], total_r, datetime.now().isoformat()])

        n = len(all_rewards)
        mean_all = sum(all_rewards) / n
        last10 = all_rewards[-10:]
        mean_10 = sum(last10) / len(last10)
        best = max(all_rewards)

        logger.info(
            f"Episode {episode_counter[0]}: reward={total_r:.2f} | "
            f"mean={mean_all:.2f}, mean(10)={mean_10:.2f}, best={best:.2f}"
        )

        # Log per-episode metrics to W&B for real-time visibility
        try:
            import wandb
            if wandb.run is not None:
                wandb.log({
                    "episode/number": episode_counter[0],
                    "episode/total_reward": total_r,
                    "episode/mean_reward": mean_all,
                    "episode/mean_reward_10": mean_10,
                    "episode/resolved": 1.0 if total_r > 0 else 0.0,
                })
        except Exception:
            pass

    # ---- Rollout function (all-rank: each DDP rank runs its shard) ----
    def rollout_func(all_prompts: list[str], trainer: GRPOTrainer) -> dict[str, list]:
        num_workers = len(envs)
        rf_rank = dist.get_rank() if dist.is_initialized() else 0
        rf_world = dist.get_world_size() if dist.is_initialized() else 1

        # Shard prompts: interleaved for load balance (variable episode lengths)
        my_indices = list(range(rf_rank, len(all_prompts), rf_world))

        def _run_one(idx_prompt):
            idx, _prompt = idx_prompt
            worker_env = envs[idx % num_workers] if num_workers > 0 else env
            try:
                return rollout_once(
                    trainer=trainer,
                    env=worker_env,
                    tokenizer=tokenizer,
                    system_prompt=SYSTEM_PROMPT,
                    max_turns=args.max_turns,
                    max_prompt_tokens=args.max_prompt_tokens,
                )
            except Exception as e:
                logger.error(f"Rollout failed on rank {rf_rank}, index {idx}: {e}")
                return {"prompt_ids": [], "completion_ids": [], "logprobs": [], "total_reward": -2.0}

        # Run my shard of episodes across my env workers
        my_prompts = [(i, all_prompts[i]) for i in my_indices]
        my_episodes = []
        if num_workers > 1:
            from concurrent.futures import ThreadPoolExecutor
            for batch_start in range(0, len(my_prompts), num_workers):
                batch = my_prompts[batch_start:batch_start + num_workers]
                with ThreadPoolExecutor(max_workers=len(batch)) as pool:
                    my_episodes.extend(pool.map(_run_one, batch))
        else:
            my_episodes = [_run_one(ip) for ip in my_prompts]

        # All-gather episode results across ranks
        my_indexed = list(zip(my_indices, my_episodes))
        if rf_world > 1:
            gathered = [None] * rf_world
            dist.all_gather_object(gathered, my_indexed)
            all_indexed = sorted(
                [item for rank_results in gathered for item in rank_results],
                key=lambda x: x[0],
            )
        else:
            all_indexed = my_indexed

        # Reassemble in original prompt order
        episode_prompt_ids: list[list[int]] = []
        episode_completion_ids: list[list[int]] = []
        episode_logprobs: list[list[float]] = []
        total_rewards: list[float] = []
        for _, episode in all_indexed:
            episode_prompt_ids.append(episode["prompt_ids"])
            episode_completion_ids.append(episode["completion_ids"])
            episode_logprobs.append(episode["logprobs"])
            total_rewards.append(episode["total_reward"])
            _log_episode(episode["total_reward"])

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return {
            "prompt_ids": episode_prompt_ids,
            "completion_ids": episode_completion_ids,
            "logprobs": episode_logprobs,
            "total_reward": total_rewards,
        }

    # ---- LoRA config ----
    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )

    # ---- Trainer ----
    callbacks = []
    if args.early_stop_threshold > 0:
        callbacks.append(MasteryEarlyStopCallback(
            all_rewards=all_rewards,
            threshold=args.early_stop_threshold,
            window=args.early_stop_window,
        ))
        logger.info(f"Early stopping: {args.early_stop_threshold:.0%} resolution over "
                     f"{args.early_stop_window} episodes")

    callbacks.append(TemperatureAnnealCallback(end_temp=0.9, anneal_step=20))
    logger.info("Temperature anneal: 1.3 -> 0.9 at step 20")

    trainer = GRPOTrainer(
        model=args.model_id,
        processing_class=tokenizer,
        reward_funcs=[reward_total],
        train_dataset=dataset,
        args=grpo_config,
        rollout_func=rollout_func,
        peft_config=peft_config,
        callbacks=callbacks,
    )

    # Patch VLLMGeneration.generate() for all-rank rollouts (server mode only)
    if args.vllm_mode == "server" and dist.is_initialized() and dist.get_world_size() > 1:
        _patch_all_rank_generate(trainer, rollout_func)
        logger.info(f"All-rank rollouts enabled: {dist.get_world_size()} ranks x {len(envs)} workers each")

    # ---- Train ----
    # Define custom wandb step metric for episode-level logging.
    # TRL's trainer owns the global wandb step (increases every gradient step),
    # so episode/* metrics must use their own step axis to avoid being rejected
    # as "less than current step".
    try:
        import wandb
        if wandb.run is not None:
            wandb.define_metric("episode/number")
            wandb.define_metric("episode/*", step_metric="episode/number")
    except Exception:
        pass

    logger.info("Starting GRPO training...")
    logger.info(f"Using {args.num_generations} rollouts per episode")

    try:
        trainer.train()
    finally:
        for e in envs:
            try:
                e.close()
            except Exception:
                pass

        # Always generate the reward plot — even if training was interrupted.
        # CSV is written incrementally so we always have data.
        try:
            plot_rewards(reward_log_path, output_dir / "reward_plot.png")
        except Exception as e:
            logger.warning(f"Could not generate reward plot: {e}")

    # ---- Save ----
    trainer.save_model(str(output_dir))
    logger.info(f"Model saved to {output_dir}")
    logger.info(f"Reward log: {reward_log_path}")

    if args.push_to_hub and args.hub_repo:
        trainer.push_to_hub()
        logger.info(f"Model pushed to https://huggingface.co/{args.hub_repo}")

    logger.info("Done!")


if __name__ == "__main__":
    main()
