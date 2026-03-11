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

An RL environment for training LLMs to diagnose and fix Kubernetes incidents. The agent receives a PagerDuty-style alert, runs kubectl commands against a real K8s cluster, and learns via GRPO which commands resolve which failure types.

Built with [OpenEnv v0.2.1](https://github.com/meta-pytorch/OpenEnv/tree/v0.2.1) and [HF TRL](https://github.com/huggingface/trl).

## How It Works

```
GPU Server                                    K8s Cluster (k3s)
┌──────────────────────────────────┐          ┌─────────────────────────┐
│                                  │          │ payments/               │
│  OpenEnv Server :8000            │  K8s API │   payment-api           │
│  ├─ Environment (reset/step)     │◄────────►│   payment-gateway       │
│  ├─ Fault Injector               │          │   payment-worker        │
│  ├─ Curriculum Controller        │          │                         │
│  ├─ Scenario Generator           │          │ frontend/               │
│  └─ LLM Judge ──────────────────────►GPT5.4 │   web-app               │
│                                  │          │   frontend-cache        │
│  GRPO Trainer (TRL 0.29.0)       │          │                         │
│  ├─ Qwen3-8B + LoRA r=64 (BF16) │          │ auth/                   │
│  └─ vLLM colocate (inference)    │          │   auth-service          │
│                                  │          └─────────────────────────┘
└──────────────────────────────────┘
```

Each episode:

1. **Reset** — cluster restored to healthy state (all deployments patched to known-good spec, all pods deleted and recreated)
2. **Inject** — one fault injected into a random deployment (OOM, bad image, crashloop, etc.)
3. **Agent acts** — receives alert + pod status, outputs kubectl commands executed against the real cluster
4. **Judge scores** — external LLM (GPT 5.4) evaluates each action on [-1.0, 1.0] with feedback
5. **Resolution check** — after fix commands, polls pod health in the affected namespace, then asks judge to verify
6. **Reward** — resolved episodes get +3 to +5 (efficiency-scaled), timeouts get -2.0

The curriculum controller tracks per-fault-type success rates and escalates difficulty. When the agent masters tier-1 faults (OOM, image pull, crashloop), tier-2 unlocks (bad config, scale zero), then adversarial multi-fault scenarios.

## Failure Types

| Type | Injection | Fix | Tier |
|------|-----------|-----|------|
| `oom_kill` | Memory limit set to 4Mi | `kubectl set resources --limits=memory=256Mi` | 1 |
| `crashloop` | Container command set to `exit 1` | `kubectl rollout restart` | 1 |
| `image_pull` | Image set to nonexistent tag | `kubectl set image <container>=<correct-image>` | 1 |
| `bad_config` | DATABASE_URL pointed to invalid host | `kubectl set env` with correct URL | 2 |
| `scale_zero` | Replicas set to 0 | `kubectl scale --replicas=N` | 2 |
| `resource_quota` | Tight quota blocks pod creation | `kubectl delete resourcequota` | 3 |
| `adversarial` | 2-3 faults across namespaces (LLM-designed) | Find and fix all | 4 |

## Reward Structure

| Signal | Range | Source |
|--------|-------|--------|
| Per-step judge score | -1.0 to +1.0 | GPT 5.4 evaluates SRE workflow quality |
| Repeat penalty | -0.3 (2nd repeat), -0.5 + blocked (3rd) | Environment |
| Resolution bonus | +1.0 to +5.0 | Efficiency-scaled: fewer steps = higher bonus |
| Timeout penalty | Net -2.0 | Environment wipes accumulated rewards at max_steps |
| Unresolved fallback | -2.0 | Training script, if episode ends without done=True |

Resolved episodes score +3 to +5, failed episodes score -2.0. This 5-7 point gap gives GRPO clear signal.

## Training Results

Qwen3-8B + LoRA on 8xH100, GPT 5.4 judge, k3s cluster, `GYM_MODE=standard`:

| Episode | Fault | Result | Steps | Reward |
|---------|-------|--------|-------|--------|
| 1 | image_pull | FAILED | 16 | -2.00 |
| 2 | oom_kill | RESOLVED | 2 | +4.99 |
| 3 | crashloop | FAILED | 16 | -2.00 |
| 4 | image_pull | FAILED | 16 | -2.00 |
| 5 | image_pull | RESOLVED | 2 | +4.88 |
| 6 | image_pull | RESOLVED | 1 | +4.20 |
| 7 | crashloop | FAILED | 16 | -2.00 |
| 8 | image_pull | RESOLVED | 2 | +5.02 |
| 9 | crashloop | FAILED | 16 | -2.00 |
| 10 | image_pull | RESOLVED | 1 | +4.21 |

**45% resolution rate. OOM and image_pull mastered in 1-2 steps. Crashloop not yet learned (requires `rollout restart`).**

Resolved episodes complete in ~20 seconds. Failed episodes burn the full step budget (~6 minutes).

## Quick Start

```python
from kube_sre_gym import KubeSreGymAction, KubeSreGymEnv

with KubeSreGymEnv(base_url="http://localhost:8000") as client:
    obs = client.reset()
    print(obs.observation.command_output)  # PagerDuty alert

    obs = client.step(KubeSreGymAction(command="kubectl get pods -A"))
    obs = client.step(KubeSreGymAction(command="kubectl describe pod payment-gateway-xxx -n payments"))
    obs = client.step(KubeSreGymAction(command="kubectl set resources deployment/payment-gateway --limits=memory=256Mi -n payments"))
    # reward > 0 if fix is correct, episode done
```

## Setup

### Prerequisites

- A K8s cluster (k3s recommended for bare metal, GKE for cloud)
- Python 3.10+
- An LLM API key (OpenAI or Anthropic) for the judge
- GPU(s) for training (8xH100 tested)

### Install

```bash
git clone https://github.com/antojoseph/kube-sre-gym && cd kube-sre-gym
pip install -e ".[train]"
```

### K8s cluster (k3s on bare metal)

```bash
curl -sfL https://get.k3s.io | sh -
mkdir -p ~/.kube && sudo cp /etc/rancher/k3s/k3s.yaml ~/.kube/config && sudo chown $(id -u):$(id -g) ~/.kube/config
kubectl apply -f sample_app/namespaces.yaml
kubectl apply -R -f sample_app/base/
```

### Launch

```bash
# Terminal 1: Environment server
LLM_BACKEND=openai LLM_BASE_URL=https://api.openai.com/v1 \
LLM_API_KEY=<key> LLM_MODEL=gpt-5.4 \
GYM_MODE=standard MAX_STEPS=15 \
python -m server.app --port 8000

# Terminal 2: GRPO training
python train.py \
  --model-id Qwen/Qwen3-8B \
  --max-turns 25 \
  --num-generations 8 \
  --gradient-accumulation-steps 2 \
  --learning-rate 5e-6 \
  --lora-r 64 --lora-alpha 128 \
  --temperature 1.3 \
  --vllm-mode colocate \
  --report-to wandb
```

Start with `GYM_MODE=standard`. The curriculum auto-escalates to adversarial at difficulty >= 0.6 after the agent graduates 2+ fault types.

### Evaluation

```bash
python eval.py --base-model Qwen/Qwen3-8B --trained-model outputs/.../checkpoint-N
```

## Configuration

| Variable | Description | Default |
|----------|-------------|---------|
| `GYM_MODE` | `standard` (curriculum-driven) or `adversarial` (forced multi-fault) | `standard` |
| `LLM_BACKEND` | `openai`, `hf`, or `anthropic` | `openai` |
| `LLM_MODEL` | Judge model (e.g. `gpt-5.4`, `claude-sonnet-4-20250514`) | varies by backend |
| `MAX_STEPS` | Base max commands per episode (+ difficulty scaling) | `15` |
| `K8S_ENDPOINT` | K8s API endpoint (for token auth, not needed with kubeconfig) | — |
| `K8S_TOKEN` | Bearer token (for token auth) | — |
| `K8S_CA_CERT` | Base64 CA cert (for token auth) | — |

## Project Structure

```
kube-sre-gym/
├── train.py                 # GRPO training loop (TRL 0.29.0 + vLLM)
├── eval.py                  # Base vs trained model comparison
├── models.py                # Action, Observation, State dataclasses
├── client.py                # KubeSreGymEnv WebSocket client
├── server/
│   ├── app.py               # FastAPI + WebSocket server
│   ├── kube_sre_gym_environment.py  # Core: reset → inject → step → judge → reward
│   ├── k8s_backend.py       # K8s auth, command execution, cluster reset
│   ├── k8s_commands.py       # kubectl command handlers (get/describe/logs/set/patch/scale)
│   ├── k8s_injectors.py     # Fault injection via K8s API
│   ├── judge.py              # LLMJudge (per-step scoring) + AdversarialJudge (phase-aware)
│   ├── curriculum.py         # Difficulty tiers, mastery tracking, fault selection
│   ├── scenario_generator.py # Scenario pool + LLM scenario generation
│   ├── adversarial_designer.py  # LLM-designed multi-fault incidents
│   ├── llm_client.py        # OpenAI/HF/Anthropic client with retries
│   └── constants.py          # Cluster topology, healthy state definitions, timeouts
├── sample_app/
│   ├── namespaces.yaml       # payments, frontend, auth, hackathon
│   └── base/                 # Healthy deployment manifests
└── deploy/
    ├── setup.sh              # Server setup (k3s, kubectl, deps, model download)
    └── start.sh              # Launch training in tmux
```

## Known Issues

- **Kind doesn't work reliably** — cgroup nesting causes spurious OOMKills. Use k3s or a managed K8s service.
- **128Mi memory limits** are too tight on some kernels. The codebase uses 256Mi.
- **Crashloop fix** (`rollout restart`) is harder for the agent to discover than `set resources` or `set image`. The agent may need more episodes or prompt guidance.
- **Episode speed** is bottlenecked by K8s API calls + LLM judge latency, not GPU compute. Parallel environments (multiple OpenEnv servers) would give linear speedup.

## TODO

- [ ] **More real-world SRE scenarios** — network policies, cert expiration, PVC failures, node eviction, DNS failures, init container crashes, HPA misconfiguration, stuck rollouts, cascading upstream failures. Source from real incident postmortems.
- [ ] **Parallel environments** — run N OpenEnv servers on separate namespace sets for N-way episode parallelism.
- [ ] **SFT warmup** — supervised fine-tuning on successful episode transcripts before GRPO, to give the model a head start on fix command syntax.
- [ ] **Eval suite** — standardized set of scenarios with known solutions for benchmarking.
