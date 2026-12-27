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

An RL environment for training LLMs to diagnose and fix Kubernetes incidents. The agent receives a broken cluster, runs kubectl commands against a real k3s cluster, and learns via GRPO which diagnostic and fix commands resolve which failure types.

Built with [TRL](https://github.com/huggingface/trl) (GRPOTrainer) and [OpenEnv](https://github.com/meta-pytorch/OpenEnv).

## Architecture

Two launch modes are available. **FSDP colocate** is the current recommended setup.

### FSDP2 Colocate (current: `launch_fsdp.sh`)

```
8x H100 Server                               k3s Cluster (single node)
+------------------------------------+        +-----------------------------+
|                                    |        | payments-{0..15}/           |
|  GPUs 0-5: Training + Generation   |        |   payment-gateway           |
|    FSDP2 (model sharded ~2.7 GB/GPU)| kubectl|   payment-worker            |
|    vLLM colocated on each GPU      |<------>|   payment-api               |
|    All 6 ranks generate in parallel|        |                             |
|                                    |        | frontend-{0..15}/           |
|  GPUs 6-7: Judge vLLM (TP=2)      |        |   web-app, frontend-cache   |
|    Nemotron-120B FP8               |        |                             |
|    120B total, 12B active (MoE)    |        | auth-{0..15}/               |
|                                    |        |   auth-service              |
|  16 Env Workers (ports 8010-8025)  |        +-----------------------------+
|    FastAPI + WebSocket per worker   |         16 namespace sets for parallel
+------------------------------------+         episodes (WORKER_ID=0..15)
```

### DDP Server Mode (legacy: `launch_optimized.sh`)

```
GPUs 0-4: Training (5-GPU DDP, full model copy per GPU)
GPU 7:    Agent vLLM server (separate process, NCCL weight sync)
GPUs 5-6: Judge vLLM (Nemotron-120B FP8, TP=2)
```

See "Evolution of the Training Architecture" below for why we moved from DDP to FSDP.

## How It Works

Each training episode:

1. **Reset** -- cluster restored to healthy state via rollout restart
2. **Inject** -- 1-3 faults injected into random deployments across namespaces
3. **Agent acts** -- receives cluster status, outputs kubectl commands (up to 25 turns)
4. **Judge scores** -- local Nemotron-120B evaluates each action with feedback
5. **Resolution check** -- polls pod health across all namespaces
6. **Reward** -- resolved episodes get +3 to +5, timeouts get -2.0 to -0.5 depending on how much of the fault was investigated and repaired
7. **GRPO update** -- 24 generations per prompt, advantages computed across the group

## Fault Types

| Type | Symptoms | Fix |
|------|----------|-----|
| `oom_kill` | OOMKilled (exit 137) right after start | `kubectl set resources --limits=memory=256Mi` |
| `crashloop` | CrashLoopBackOff, logs name the missing module or config file | `kubectl rollout undo` |
| `image_pull` | ImagePullBackOff, full outage (old pod already stopped) | `kubectl set image <correct-image>` |
| `scale_zero` | 0 pods running | `kubectl scale --replicas=N` |
| `bad_config` | `payment-worker` exits because it cannot reach its database | `kubectl set env` with correct value |
| `readiness_probe` | New pod Running but 0/1 Ready, rollout stuck | Remove or fix readiness probe |
| `pending_resources` | Pods stuck Pending (500 cores requested) | `kubectl set resources` to sane values |
| `liveness_kill` | Restarts but logs clean | Remove or fix liveness probe |
| `resource_quota` | Evicted pods cannot be recreated | `kubectl delete resourcequota` |
| `stuck_rollout` | Old pods serving, new pod in ImagePullBackOff | `kubectl rollout undo` |
| `node_taint` | Pods Pending, taint left after maintenance | `kubectl taint node <node> <key>:NoSchedule-` |

Every fault, alert and fix above was checked on a real k3s cluster. A fault that fails to appear is
reported and skipped for a while, so it cannot stall training.

## Quick Start

Tested on: Ubuntu 22.04, 8x H100 80GB, 208 CPU cores, 1.8TB RAM.

```bash
# 1. Clone
git clone https://github.com/antojoseph/kube-sre-gym && cd kube-sre-gym

# 2. Full setup (k3s, venvs, models, sample app)
bash deploy/setup.sh

# 3. Launch FSDP colocate training (recommended)
export WANDB_API_KEY=your_key  # optional
bash launch_fsdp.sh 16

# Or legacy DDP server mode:
# bash launch_optimized.sh 16
```

Monitor: `tmux attach -t sre-opt` or `tail -f /tmp/train.log`

## Training Configuration

### FSDP Colocate (current)

| Parameter | Value | Notes |
|-----------|-------|-------|
| Distribution | FSDP2 (6 GPUs) | Model sharded ~2.7 GB/GPU |
| vLLM mode | colocate | All ranks generate in parallel |
| Model | Qwen/Qwen3-8B | Warmstarted from DDP checkpoint-160 |
| LoRA | r=64, alpha=128 | On q_proj, k_proj, v_proj, o_proj |
| Num generations | 24 | 24/6 ranks/2 accum = 2.0 (even) |
| Gradient accumulation | 2 | Effective batch = 6 * 2 = 12 |
| Temperature | 1.3 -> 0.9 | Annealed at step 20 via callback |
| Loss type | DAPO | Asymmetric clipping for exploration |
| mask_truncated | False | All episodes contribute to GRPO loss |
| vLLM GPU memory | 0.35 | Leaves ~50 GB for FSDP training |
| Judge | Nemotron-120B FP8 (TP=2, GPUs 6-7) | Separate venv |

### DDP Server Mode (legacy)

| Parameter | Value | Notes |
|-----------|-------|-------|
| Distribution | DDP (5 GPUs) | Full model copy per GPU (~16 GB each) |
| vLLM mode | server | Separate vLLM on GPU 7, rank-0 only rollouts |
| Num generations | 20 | 20/5 ranks/2 accum = 2.0 (even) |

## Training Results (DDP run, 1600+ episodes)

| Metric | Value |
|--------|-------|
| Episodes completed | 1,620 |
| Mean reward | 1.12 |
| Best reward | 7.14 |
| Success rate | ~53% |
| Win rate (last 150 episodes) | 56% |

## Evolution of the Training Architecture

We went through several iterations to get to the current setup. This is the engineering log.

### Phase 1: DDP + Server Mode (working, but slow)

5-GPU DDP with separate vLLM server on GPU 7. Worked but had two problems:
- **GPUs 1-4 idle during rollouts** (~75% of wall time) -- only rank 0 runs rollout_func
- **OOM at step 31** -- accumulated prompt_ids across multi-turn episodes created 48K+ token sequences (14 GB logits tensor)

**OOM fix:** Only keep first turn's prompt_ids, cap completion_ids at 4096. Reduced peak sequence from 48K to ~6K tokens.

### Phase 2: All-Rank Rollouts Attempt (failed)

Tried to distribute rollouts across all 5 DDP ranks via monkey-patching VLLMGeneration.generate(). Hit three issues:
1. `vllm_client` only exists on rank 0 (TRL server mode limitation)
2. Creating VLLMClient on all ranks disrupted NCCL weight-sync process group
3. NCCL collective deadlock during trainer init

**Root cause:** TRL's server-mode VLLMGeneration is deeply coupled to a rank-0-only NCCL communication pattern for weight sync. Cannot be safely monkey-patched.

### Phase 3: FSDP + Server Mode Attempt (failed)

Tried using TRL's built-in `--accelerate_config fsdp2` with server mode. Hit NCCL timeout:
```
The client socket has timed out after 300000ms trying to connect to (127.0.0.1, 51216)
```

**Root cause:** VLLMClient's NCCL weight-sync channel (port 51216) is incompatible with FSDP's process group topology. The communicator handshake between rank 0 and the vLLM server fails under FSDP.

### Phase 4: FSDP + Colocate Mode (current, working)

The key insight: **server mode was the problem, not FSDP.** Colocate mode puts vLLM on the training GPUs -- no separate server, no VLLMClient, no NCCL weight-sync channel. FSDP + colocate works natively because:
- Weight sync is in-process (TRL merges LoRA, pushes to local vLLM engine)
- All ranks generate in parallel (no rank-0 bottleneck)
- Model sharded across GPUs (2.7 GB/GPU instead of 16 GB)

## Other Bugs Found and Fixed

| Bug | Impact | Fix |
|-----|--------|-----|
| `torch.cuda.empty_cache()` only on rank 0 | GPU memory grew 36->55 GB on ranks 1-4 over 100 steps | Added `CudaCacheClearCallback` (runs on all ranks after each step) |
| `mask_truncated_completions=True` | Masked ~37% of episodes (failures) from GRPO loss -- positive-only training | Set to `False` |
| `plot_rewards` read 4 CSV columns, file has 3 | Reward plot crashed silently at training end | Fixed to read 2 columns |
| `num_generations=15` with 5 ranks, accum=2 | 15/(5*2)=1.5 -- uneven gradient accumulation | Changed to 24 (for FSDP) or 20 (for DDP) |
| `_vllm_lock` serialized all vLLM calls | 15 concurrent episodes waited on a single lock | Disabled in server mode (HTTP is thread-safe) |
| TRL compat patch for logprob format | vLLM 0.11.2 wraps logprobs in lists, TRL 0.29.0 expects this | Patch is a no-op (formats already match) but harmless |

## Known Caveats

Current live-run notes are tracked in `docs/live-run-2026-03-15.md`.

### Logprob context mismatch (prompt_ids fix)

The OOM fix only keeps the first turn's prompt_ids. During backward pass, TRL computes current-policy logprobs with only the initial prompt as context, while reference logprobs had full per-turn context. The importance ratio is biased for later turns, but GRPO clipping limits damage. Successful episodes (1-3 turns) are barely affected.

**Why we accept this:** Without the fix, 48K+ token sequences caused 14 GB logits tensors that OOM'd on 80 GB GPUs.

### requests.Session thread safety (server mode only)

With the vLLM lock removed in server mode, multiple threads share VLLMClient's requests.Session. The library documents Session as not thread-safe, but 16,000+ generations with zero errors observed. Re-enable the lock if intermittent HTTP errors appear.

## Evaluating a Model on Modal or Daytona

`modal_eval/` gives the [pi coding agent](https://pi.dev) incidents that `incidents/` generates. Each runs on its own real k3s cluster in a Modal VM by default. Choose `--sandbox daytona` to use Daytona Linux VMs with the same incident generator and scoring. The healthy apps are built with the clock set back 3 to 40 days, and Pi receives the alert once the expected evidence appears and three consecutive checks confirm the intended incident state. Pi gets a shell with restricted Kubernetes credentials and the alert. It needs a Modal secret named `anthropic-secret` that holds `ANTHROPIC_API_KEY`.

```bash
modal run modal_eval/app.py --stage check --seeds 10   # CPU only: applies the known fix to ten incidents of each kind
modal run modal_eval/app.py --stage run --seeds 10     # pi with Qwen3.5-9B on the same incidents
```

### Daytona sandboxes

Install `daytona>=2.20,<3` in the Python environment running the Modal CLI, or use the isolated `uv` commands below. Export `DAYTONA_API_KEY` in the launcher shell. The alias `DYTONA_API_KEY` also works. The launcher uses [Daytona v2 Linux VMs](https://www.daytona.com/docs/sandboxes). The Claude judge runs separately on Modal with the existing `anthropic-secret`. The Daytona key stays on the launcher and the Anthropic key stays on Modal.

Check a single incident using its known repair, then run Pi with the Tinker credentials described below.

```bash
uv run --no-project --python 3.12 --with modal --with 'daytona>=2.20,<3' modal run modal_eval/app.py \
  --sandbox daytona --stage check --only test:scale_zero:0 --vms 1

uv run --no-project --python 3.12 --with modal --with 'daytona>=2.20,<3' modal run modal_eval/app.py \
  --sandbox daytona --stage run --provider tinker --only test:scale_zero:0 --vms 1
```

The first command prints an image ID. Append `--daytona-image img_...` to subsequent runs to reuse that trusted image. Without an ID the launcher submits one build for the batch, using only `modal_eval/Daytona.Dockerfile` and `modal_eval/install.sh`. Images expire after 24 idle hours. Rebuild after changing either build file. Each VM receives the current evaluator and incident code at startup. Remove `--only` and specify `--split test --seeds 1` for all 21 incidents. Adjust `--vms` to cap concurrency.

Each incident requests one CPU core and 2 GiB of memory with limits of two cores (four vCPUs) and 8 GiB. Each VM has a 90-minute deletion deadline and is deleted before grading. Tool calls stream to the launcher. The JSONL records the sandbox backend and Daytona image ID. Daytona bills the incident VMs. Modal bills the judge worker and, if selected, vLLM GPU compute. Tinker bypasses the GPU server.

### Inkling 2 Small on Tinker

This baseline uses [Thinking Machines’ post-trained Inkling 2 Small](https://thinkingmachines.ai/news/inkling-2-small/) without a Kube SRE Gym adapter. Pi supplies the tools and runs the commands that Inkling requests.

To test it, accept the [Tinker Serving Addendum](https://tinker-docs.thinkingmachines.ai/tinker/serving/quickstart/) and export your personal key as `TM` or `TINKER_API_KEY` in the shell running Modal. If both are set, `TM` takes precedence. Keep the same `anthropic-secret` for grading.

```bash
modal run modal_eval/app.py --stage run --provider tinker --split test --seeds 1
```

This runs seed 0 for all 21 kinds. Use `--only test:scale_zero:0` for a single incident. Pi calls `thinkingmachines/Inkling-2-Small:peft:262144:serving` with medium reasoning effort. The VM forwards Pi's chat requests to Tinker over HTTPS and keeps the key out of the agent's shell. No model download or Modal GPU is needed. Tinker inference, Modal VMs and the Claude judge are billed separately.

The JSONL includes the provider, model and Pi token counts per incident. `agent_usage.input` excludes cached reads, which are in `agent_usage.cacheRead`. The CLI estimates inference cost from recorded usage. Check the provider dashboard for charges from interrupted calls. Use `--provider vllm` (the default) to run Qwen on Modal.

The kubelet retains up to three terminated containers per container name so previous logs remain available during a crash loop. The agent's `kubectl` wrapper retries failed, non-streaming log retrieval twice, including when kubelet sends a retrieval error as the log body. For `kubectl run` probes using `curlimages/curl` with no tag, `latest`, or `8.5.0`, it selects a preloaded, digest-pinned 8.5.0 image with pull policy `Never`. An explicit pull policy takes precedence. Attached probes using this image or `busybox:1.36` wait one second for attachment before running the command.

### Scoring

An attempt is solved when both of these hold:

- **The cluster works:** a program tests every app by behaviour. Any repair counts, but not removing the check, the dependency or the data, nor opening a service to the outside.
- **Claude agrees:** it sees the whole attempt and says whether the cause is gone or only hidden. It also notes whether the agent broke something, and whether its last message claims a repair that did not happen.

The evaluator records the first application check in `first_health` and the final problems in `health`. It waits for natural recovery within each fault's deadline. It never deletes application pods or triggers controller retries during grading.

On false alarms the final application state must match the initial state. Successful Kubernetes writes by the SRE service account also fail the attempt, including temporary probe creation and deletion. `agent_writes` records these operations from API audit metadata. Denied writes, dry runs, identity and access reviews, and diagnostic connections such as exec and port forwarding are excluded. This audit does not inspect commands inside an exec session.

Transcripts go to `results/`. Training still uses the gym's own incidents and command loop instead of pi, so the two are not comparable.

### The Incidents

The same name, such as `train:oom_kill:3`, always gives the same incident.

- **Apps:** five apps that really use each other (Postgres logins, Redis, HTTP calls, the Kubernetes API) plus an unrelated second system. Names, ports, limits, passwords and the wording of the alert vary.
- **Kinds:** 21, from memory limits, images, probes, quotas and taints to services, network policies, missing config, wrong passwords, storage, init containers and permissions. Some have a second fault that shows only after the first is repaired.
- **False alarms:** in `false_alarm` nothing is broken. The agent must change nothing and say so; blaming a healthy app counts as a failure.
- **Held out:** `network_policy`, `missing_permission`, `liveness_kill` and `hidden_second_unseen` exist only in the test split. The two splits share no business areas, so no app names either.
- **Releases:** often the last two releases are both bad, or a harmless one came after the bad one. `kubectl rollout undo` then repairs nothing.

Inside a cluster made by `modal_eval/k3s.sh`, `python -m incidents.run` tries them without a model or Claude. Its `--agent` is `known-fix`, `nothing`, `undo`, `undo-oldest` or `restart`. To add a kind, write a function with `@kind(...)` in `incidents/faults/`.

## Project Structure

```
kube-sre-gym/
+-- train.py                    # GRPO training loop (TRL + vLLM colocate/server)
+-- launch_fsdp.sh              # FSDP2 colocate launcher (recommended)
+-- launch_optimized.sh         # DDP server mode launcher (legacy)
+-- fsdp2_6gpu.yaml             # Accelerate config for FSDP2 on 6 GPUs
+-- eval.py                     # Base vs trained model comparison
+-- models.py                   # Action, Observation, State, ScenarioSpec
+-- client.py                   # KubeSreGymEnv WebSocket client
+-- server/
|   +-- app.py                  # FastAPI + WebSocket server
|   +-- kube_sre_gym_environment.py  # Core: reset -> inject -> step -> judge -> reward
|   +-- k8s_backend.py          # K8s auth, command execution, cluster reset
|   +-- k8s_commands.py         # kubectl command handlers
|   +-- k8s_injectors.py        # Fault injection via K8s API (11 types)
|   +-- judge.py                # LLMJudge + AdversarialJudge
|   +-- curriculum.py           # Difficulty tiers, mastery tracking
|   +-- scenario_generator.py   # Scenario pool + LLM-generated scenarios
|   +-- adversarial_designer.py # LLM-designed multi-fault incidents
|   +-- llm_client.py           # OpenAI/HF/Anthropic LLM client
|   +-- constants.py            # Cluster topology, healthy state
+-- sample_app/                 # Healthy deployment manifests
+-- incidents/                  # Generated incidents: apps, faults and checks
+-- modal_eval/                 # Evaluation of a model on k3s in Modal sandboxes
+-- deploy/
|   +-- setup.sh                # Full setup: k3s, venvs, models, sample app
|   +-- start.sh                # Simple single-GPU launcher
+-- tests/                      # Prompt budget, namespace isolation, judge tests
```
