---
title: Kube SRE Gym
emoji: 🔧
colorFrom: red
colorTo: yellow
sdk: docker
pinned: false
app_port: 8000
base_path: /web
tags:
  - openenv
---

# Kube SRE Gym

An RL environment for training LLMs to diagnose and fix Kubernetes incidents. The agent receives a PagerDuty-style alert, runs kubectl commands against a real k3s cluster, and learns via GRPO (Group Relative Policy Optimization) which diagnostic and fix commands resolve which failure types.

Built with [OpenEnv](https://github.com/meta-pytorch/OpenEnv) and [TRL](https://github.com/huggingface/trl).

## Architecture

```
8x H100 Server (all GPUs active)              k3s Cluster (single node)
┌────────────────────────────────────┐        ┌─────────────────────────────┐
│                                    │        │ payments-{0..15}/           │
│  GPUs 0-4: Training                │        │   payment-gateway           │
│    5-GPU DDP (torchrun, QLoRA)     │  kubectl│   payment-worker            │
│    GRPO + LoRA (Qwen3-8B 4-bit)   │◄───────►│   payment-api               │
│                                    │        │                             │
│  GPUs 5-6: Judge vLLM (TP=2)      │        │ frontend-{0..15}/           │
│    Nemotron-120B FP8               │        │   web-app, frontend-cache   │
│    120B total, 12B active (MoE)    │        │                             │
│                                    │        │ auth-{0..15}/               │
│  GPU 7: Agent vLLM                 │        │   auth-service              │
│    Qwen3-8B (trl vllm-serve)      │        └─────────────────────────────┘
│    --enforce_eager                  │         16 namespace sets for parallel
│                                    │         episodes (WORKER_ID=0..15)
│  16 Env Workers (ports 8010-8025)  │
│    FastAPI + WebSocket per worker   │
└────────────────────────────────────┘
```

## How It Works

Each training episode:

1. **Reset** — cluster restored to healthy state via rollout restart (not bulk pod deletion)
2. **Inject** — one fault injected into a random deployment (curriculum-selected)
3. **Agent acts** — receives PagerDuty alert + pod status, outputs kubectl commands executed against the real cluster
4. **Judge scores** — local Nemotron-120B (FP8, TP=2) evaluates each action on [-1.0, 1.0] with feedback
5. **Resolution check** — polls pod health, then asks judge to verify the fix
6. **Reward** — resolved episodes get +3 to +5 (efficiency-scaled), timeouts get -2.0
7. **GRPO update** — 18 generations per prompt, best completions reinforce the policy

## Fault Types

| Type | Tier | Difficulty Gate | Symptoms | Fix |
|------|------|----------------|----------|-----|
| `oom_kill` | 1 | 0.00 | OOMKilled (exit 137) | `kubectl set resources --limits=memory=256Mi` |
| `crashloop` | 1 | 0.00 | CrashLoopBackOff | `kubectl rollout restart` |
| `image_pull` | 1 | 0.00 | ImagePullBackOff | `kubectl set image <correct-image>` |
| `scale_zero` | 2 | 0.25 | 0 pods running | `kubectl scale --replicas=N` |
| `bad_config` | 2 | 0.25 | CrashLoop from bad env var | `kubectl set env` with correct value |
| `readiness_probe` | 2 | 0.35 | Running but 0/1 Ready, no endpoints | Remove or fix readiness probe |
| `pending_resources` | 2 | 0.35 | Pods stuck Pending (Insufficient cpu) | `kubectl set resources` to sane values |
| `liveness_kill` | 2 | 0.45 | Looks like CrashLoop but logs show clean startup | Remove or fix liveness probe |
| `resource_quota` | 3 | 0.55 | New pods blocked from scheduling | `kubectl delete resourcequota` |
| `stuck_rollout` | 3 | 0.55 | Old pods serving, new pod in ImagePullBackOff | Fix image or `kubectl rollout undo` |
| `node_taint` | 3 | 0.65 | Pods stuck Pending, taint mismatch | `kubectl taint nodes --remove` |

## Curriculum System

The curriculum controller drives progressive difficulty:

- **Staggered unlock** — at most 2 new fault types per difficulty gate, preventing GRPO reward dilution from too many novel scenarios at once
- **Mastery tracking** — 70% success rate over last 10 episodes = graduated; graduated faults appear less frequently
- **Difficulty tiers** — warmup (0.0) → beginner (0.25) → intermediate (0.4) → advanced (0.6) → expert (0.8)
- **Judge persona scaling** — junior (lenient, gives hints) → senior (standard) → principal (strict, penalizes inefficiency)
- **Weak-spot targeting** — curriculum preferentially selects fault types the agent struggles with
- **Adversarial mode** — at difficulty >= 0.6 with 2+ graduated faults, LLM-designed multi-fault scenarios unlock

## Quick Start

Tested on: Ubuntu 22.04, 8x H100 80GB, 208 CPU cores, 1.8TB RAM.

```bash
# 1. Clone
git clone https://github.com/antojoseph/kube-sre-gym && cd kube-sre-gym

# 2. Full setup (k3s, both venvs, models, sample app — idempotent, safe to re-run)
bash deploy/setup.sh

# 3. Launch training (all 8 GPUs, 16 parallel env workers)
export WANDB_API_KEY=your_key  # optional — omit for CSV-only reward logging
bash launch_optimized.sh 16
```

Everything runs in a tmux session called `sre-opt`:
- `tmux attach -t sre-opt` — see all windows (monitor, agent-vllm, judge-vllm, env-0..15, train)
- `tail -f /tmp/train.log` — live training progress
- `nvidia-smi` — verify all 8 GPUs active

### What `deploy/setup.sh` does

1. Installs k3s (single-node K8s) with max-pods=800
2. Creates main venv (`.venv`): TRL 0.29.0 + vLLM 0.11.2
3. Creates judge venv (`~/judge-venv`): vLLM 0.17+ + transformers 5.x
4. Deploys sample app (payments, frontend, auth namespaces)
5. Pre-downloads models (Qwen3-8B agent, Nemotron-120B FP8 judge)

### What `launch_optimized.sh` does

1. Starts agent vLLM on GPU 7 (port 8000, `--enforce_eager`)
2. Starts judge vLLM on GPUs 5-6 (Nemotron-120B FP8, TP=2, port 8002, separate venv)
3. Starts 16 env workers on ports 8010-8025 (each with WORKER_ID namespace isolation)
4. Starts 5-GPU DDP QLoRA training on GPUs 0-4 via torchrun
5. Auto-detects WANDB_API_KEY — falls back to `--report-to none` if missing

## Training Configuration

| Parameter | Value | Notes |
|-----------|-------|-------|
| Model | Qwen/Qwen3-8B | Agent policy model |
| LoRA | r=64, alpha=128 | Parameter-efficient fine-tuning |
| Judge | Nemotron-120B FP8 (TP=2, GPUs 5-6) | 120B total, 12B active per token (MoE) |
| vLLM mode | server (`trl vllm-serve`) | `--enforce_eager` required |
| Temperature | 1.3 | High for exploration during GRPO |
| Num generations | 15 | Must be divisible by world size (15 % 5 = 0) |
| Gradient accumulation | 2 | Effective batch = 5 * 2 = 10 |
| Learning rate | 5e-6 | With linear warmup |
| Training GPUs | 5 (DDP via torchrun, QLoRA) | GPUs 0-4 contiguous for NCCL |
| Dataset size | 100 prompts | Curriculum generates scenarios dynamically |
| Max steps per episode | 15 | + difficulty scaling |

## Reward Structure

| Signal | Range | Source |
|--------|-------|--------|
| Per-step judge score | -1.0 to +1.0 | Judge LLM evaluates SRE workflow quality |
| Repeat penalty | -0.3 (2nd), -0.5 + blocked (3rd) | Environment |
| Resolution bonus | +1.0 to +5.0 | Efficiency-scaled: fewer steps = higher bonus |
| Timeout penalty | Net -2.0 | Environment wipes accumulated rewards at max_steps |
| Unresolved fallback | -2.0 | Training script, if episode ends without done=True |

Resolved episodes score +3 to +5, failed episodes score -2.0. This 5-7 point gap gives GRPO clear signal.

## Roadblocks and Solutions

An honest engineering log of problems hit during development:

| Problem | Root Cause | Solution |
|---------|-----------|----------|
| vLLM hangs after weight sync | CUDA graphs become stale when TRL updates model weights | `trl vllm-serve --enforce_eager` (disable CUDA graphs) |
| Judge outputs garbled JSON | Qwen3.5 is a thinking model — wraps output in `<think>` tags | Pass `enable_thinking=False` via `extra_body.chat_template_kwargs` |
| NCCL watchdog kills training | Rank 0 runs rollout_func for 10+ min while ranks 1-5 idle | `TORCH_NCCL_ENABLE_MONITORING=0` + 2hr heartbeat timeout |
| Bulk pod deletion overwhelms k3s | 16 parallel workers deleting + recreating pods exceed scheduling capacity | Use `rollout restart` instead of delete-and-recreate |
| TRL requires vLLM 0.11.2, judge needs newer vLLM | Nemotron-120B needs specific vLLM wheel for MoE support | Dual venvs: `.venv` (TRL+vLLM 0.11.2) and `judge-venv` (Nemotron vLLM wheel) |
| vLLM colocate mode not thread-safe | Multiple threads hit vLLM scheduler race condition | Switched to server mode; if using colocate, guard with `_vllm_lock` |
| WebSocket not thread-safe | Concurrent episode threads corrupt shared WebSocket state | Batch episodes so each env worker gets exactly 1 thread at a time |
| Training GPUs must be contiguous | NCCL requires GPUs 0-4 (not 0,2,5,7) for clean communication | Fixed GPU layout: 0-4 train, 5-6 judge, 7 agent |
| Kind clusters break on bare metal | cgroup nesting causes spurious OOMKills | Use k3s (lightweight, single-binary, bare-metal native) |
| `num_generations` must divide world size | TRL requires `generation_batch_size % world_size == 0` | 15 generations for 5 GPUs (15 % 5 = 0) |
| wandb crashes without API key | `--report-to wandb` fails if `WANDB_API_KEY` not set | Launch script auto-detects; falls back to `--report-to none` |
| wandb step counter mismatch | TRL owns global step; episode metrics rejected as "less than current step" | Use `wandb.define_metric("episode/*", step_metric="episode/number")` |

## Training Results

Training is in progress. Early results from tier-1 faults:

- OOM and image_pull resolved in 1-2 steps once learned
- Crashloop harder to discover (requires `rollout restart` rather than `set` command)
- Resolution rate improves as curriculum graduates mastered faults

Check `tail -f /tmp/train.log` on the server for live episode results.

## What's Next

- [ ] **FSDP + full-precision LoRA** — replace DDP + QLoRA with FSDP (Fully Sharded Data Parallel) + standard BF16 LoRA. FSDP shards the 16 GB base model across training GPUs (~3.2 GB each), matching QLoRA's memory savings but with clean BF16 gradients instead of noisy 4-bit quantized gradients. Better training quality, same memory footprint. Requires validating TRL's GRPOTrainer + FSDP + vLLM server mode + rollout_func compatibility.
- [ ] More real-world scenarios — network policies, cert expiration, PVC failures, DNS issues, init container crashes, HPA misconfiguration
- [ ] SFT warmup — supervised fine-tuning on successful episode transcripts before GRPO
- [ ] Eval harness — standardized scenario set with known solutions for benchmarking
- [ ] Multi-cluster — test generalization across different K8s distributions

## Project Structure

```
kube-sre-gym/
├── train.py                    # GRPO training loop (TRL 0.29.0 + vLLM server mode)
├── eval.py                     # Base vs trained model comparison
├── models.py                   # Action, Observation, State, ScenarioSpec, AdversarialScenarioSpec
├── client.py                   # KubeSreGymEnv WebSocket client
├── plot_rewards.py             # Reward curve visualization
├── server/
│   ├── app.py                  # FastAPI + WebSocket server
│   ├── kube_sre_gym_environment.py  # Core: reset → inject → step → judge → reward
│   ├── k8s_backend.py          # K8s auth, command execution, cluster reset (rollout restart)
│   ├── k8s_commands.py         # kubectl command handlers (get/describe/logs/set/patch/scale/...)
│   ├── k8s_injectors.py        # Fault injection via K8s API (11 types)
│   ├── judge.py                # LLMJudge (per-step) + AdversarialJudge (phase-aware scoring)
│   ├── curriculum.py           # Difficulty tiers, mastery tracking, fault selection, persona
│   ├── scenario_generator.py   # Scenario pool + LLM-generated scenarios
│   ├── adversarial_designer.py # LLM-designed multi-fault incidents
│   ├── llm_client.py           # OpenAI/HF/Anthropic LLM client with retries
│   └── constants.py            # Cluster topology, healthy state, namespace isolation
├── sample_app/
│   ├── namespaces.yaml         # payments, frontend, auth, hackathon (+ per-worker copies)
│   └── base/                   # Healthy deployment manifests
├── deploy/
│   ├── setup.sh                # Full setup: k3s, venvs, models, sample app
│   └── start.sh                # Simple single-GPU launcher
├── launch_optimized.sh         # Multi-GPU orchestrator (tmux session 'sre-opt')
└── tests/
    ├── test_prompt_budget.py        # Prompt token budget tests
    ├── test_worker_local_views.py   # Namespace isolation tests
    └── test_judge_verify_fallback.py # Judge fail-closed + prompt trimming tests
```


## Known Issues & Caveats

### Logprob context mismatch (prompt_ids fix)

The OOM fix in rollout_once only keeps the first turn's prompt_ids instead of
accumulating across all turns. This means during the backward pass, TRL computes
current-policy logprobs with only the initial prompt as context, while the reference
logprobs (from generation) were computed with the full per-turn context including
observations and feedback.

**Impact:** The importance ratio (new/ref logprobs) is biased for later turns in
multi-turn episodes. GRPO's clipping (eps_clip) limits the damage. In practice,
successful episodes (1-3 turns) are barely affected since the first turn's context
is nearly complete. Failed episodes (15+ turns) have noisier gradients but receive
strong negative reward regardless.

**Why we accept this:** Without the fix, accumulated prompt_ids created 48K+ token
sequences causing 14 GB logits tensors that OOM'd on 80 GB GPUs. The tradeoff
(noisy gradients vs. training crash) is clear.

### requests.Session thread safety

With the vLLM lock removed in server mode, multiple episode threads share the
VLLMClient's requests.Session concurrently. The requests library officially
documents Session as not thread-safe. In practice, our usage (read-only config,
independent POST requests) works without issues -- 16,000+ generations with zero
errors observed. If intermittent HTTP errors appear, re-enable the lock by removing
the contextlib.nullcontext() override in main().
