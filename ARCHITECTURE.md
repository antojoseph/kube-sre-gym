# Kube SRE Gym — Architecture

Multi-process RL system for training a K8s SRE agent via GRPO on 8x H100 GPUs.

## System Overview

```
                    ┌─────────────────────────────────────────────────────┐
                    │                  8x H100 Server                     │
                    │                                                     │
                    │  ┌──────────────┐    weight sync    ┌────────────┐ │
                    │  │ GPUs 0-3     │ ──────────────── │ GPU 7      │ │
                    │  │ GRPO Trainer │  HTTP /update_    │ Agent vLLM │ │
                    │  │ (4-GPU DDP)  │  named_param/    │ Qwen3-8B   │ │
                    │  │ torchrun     │                   │ :8000      │ │
                    │  └──────┬───────┘                   └─────┬──────┘ │
                    │         │ rollout_func                     │ generate│
                    │         │ (rank 0 only)                    │        │
                    │  ┌──────▼────────────────────────────────▼──────┐ │
                    │  │        8 Env Workers (ports 8010-8017)        │ │
                    │  │   FastAPI + WebSocket, WORKER_ID=0..7         │ │
                    │  │   reset() → inject() → step() → judge()      │ │
                    │  └──────┬──────────────────────────────┬────────┘ │
                    │         │ kubectl                       │ LLM eval │
                    │         ▼                               ▼         │
                    │  ┌──────────────┐              ┌────────────┐    │
                    │  │ k3s Cluster  │              │ GPU 6      │    │
                    │  │ 8 namespace  │              │ Judge vLLM │    │
                    │  │ sets         │              │ Qwen3.5-9B │    │
                    │  │ (24 deploy-  │              │ :8002      │    │
                    │  │  ments x 8)  │              └────────────┘    │
                    │  └──────────────┘                                 │
                    └─────────────────────────────────────────────────────┘
```

## GPU Allocation

| GPU(s) | Process | Model | Port | Notes |
|--------|---------|-------|------|-------|
| 0-3 | GRPO Trainer (torchrun, 4-GPU DDP) | Qwen3-8B + LoRA | — | Must be contiguous for NCCL |
| 4-5 | Available | — | — | Reserved for future use |
| 6 | Judge vLLM (separate `judge-venv`) | Qwen3.5-9B | 8002 | `enable_thinking=False` |
| 7 | Agent vLLM (`trl vllm-serve`) | Qwen3-8B | 8000 | `--enforce_eager` required |

**Why contiguous GPUs for training?** NCCL communication requires devices 0-3 (not arbitrary GPU IDs). Non-contiguous layouts cause NCCL init failures or degraded performance.

**Why two venvs?** TRL 0.29.0 pins vLLM 0.11.2. Qwen3.5-9B's tokenizer requires transformers 5.x / vLLM 0.17+. Incompatible dependency trees force separate environments:
- `.venv`: TRL 0.29.0 + vLLM 0.11.2 (training + agent + env workers)
- `~/judge-venv`: vLLM 0.17+ + transformers 5.x (judge serving only)

## Parallel Episode Architecture

8 environment workers run independent episodes in parallel, isolated by namespace:

```
Worker 0 (WORKER_ID=0): payments, frontend, auth
Worker 1 (WORKER_ID=1): payments-1, frontend-1, auth-1
Worker 2 (WORKER_ID=2): payments-2, frontend-2, auth-2
...
Worker 7 (WORKER_ID=7): payments-7, frontend-7, auth-7
```

Each worker has its own:
- FastAPI server (ports 8010-8017)
- Namespace set in k3s (3 namespaces × 8 workers = 24 namespace sets)
- CurriculumController state
- WebSocket connection to the trainer

**Concurrency constraint**: WebSocket connections are not thread-safe. The trainer batches episodes so each worker receives exactly 1 thread at a time via `ThreadPoolExecutor`.

## Weight Sync Flow

TRL server mode separates training from inference:

```
1. Trainer (GPUs 0-3) runs GRPO backward pass, updates LoRA weights
2. Trainer sends HTTP POST /update_named_param/ to Agent vLLM (GPU 7)
3. vLLM reloads updated weights into the model
4. Next rollout uses updated policy for generation
```

**Critical**: `--enforce_eager` is required on the agent vLLM server. Without it, vLLM compiles CUDA graphs for the initial weights. After weight sync, the graphs become stale and generation hangs indefinitely.

**DDP coordination**: In TRL server mode with DDP, only rank 0 executes `rollout_func` (the episode collection loop). Ranks 1-3 idle during rollouts, then all ranks participate in the backward pass. TRL uses `broadcast_object_list` to distribute rollout results from rank 0 to all ranks.

This means ranks 1-3 can be idle for 10+ minutes during a rollout batch. The NCCL watchdog interprets this as a hang and kills the job. Fix: `TORCH_NCCL_ENABLE_MONITORING=0` + `TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=7200`.

## Curriculum Pipeline

```
Episode start
    │
    ▼
CurriculumController.pick_fault_type()
    ├── Priority 1: Untried fault types that just unlocked
    ├── Priority 2: Weak spots (below 70% success rate)
    └── Priority 3: Random from unlocked pool (graduated types weighted 1x, others 3x)
    │
    ▼
ScenarioGenerator.generate(fault_type, difficulty)
    │
    ▼
FaultInjector.inject(scenario)
    │
    ▼
Agent plays episode (kubectl commands against k3s)
    │
    ▼
LLMJudge.evaluate() per step (persona scales with difficulty)
    │
    ▼
CurriculumController.record(fault_type, success, steps, reward)
    ├── Check mastery graduation (70% over last 10 episodes)
    └── Check tier advancement (success rate ≥ tier threshold)
```

**Tier progression**: warmup → beginner → intermediate → advanced → expert. Each tier gates which fault types are available and sets the difficulty range. Fast-track: 90%+ success after 3 episodes skips the minimum episode requirement.

**Judge persona**: Scales with difficulty. Junior (< 0.4) gives hints and partial credit. Senior (0.4-0.7) applies standard expectations. Principal (> 0.7) penalizes inefficiency and incomplete fixes.

## Data Flow (One Training Step)

```
1. Trainer creates prompts from curriculum (Dataset of system + alert messages)
2. Prompts sent to Agent vLLM (GPU 7) → generates 16 completions per prompt
3. Each completion = a multi-turn episode:
   a. Completion parsed into kubectl commands
   b. Commands executed against k3s via env worker
   c. Judge (GPU 6) scores each command
   d. Episode terminates on resolution or max_steps
4. Rewards collected: [+4.2, -2.0, +3.8, -2.0, ...] for the 16 completions
5. GRPO computes per-token advantages from reward differences
6. Backward pass on GPUs 0-3 (gradient accumulation × 4)
7. Weight sync to Agent vLLM (GPU 7)
8. Repeat
```

## Key Design Decisions

| Decision | Why |
|----------|-----|
| k3s, not Kind | Kind uses cgroup nesting which causes spurious OOMKills on bare metal. k3s is a single binary, runs native, handles 400 pods. |
| Dual venvs | TRL 0.29 pins vLLM 0.11.2. Qwen3.5-9B needs vLLM 0.17+. No compatible single environment exists. |
| Server mode, not colocate | vLLM colocate mode is not thread-safe — concurrent episodes hit scheduler KeyError. Server mode isolates inference on a dedicated GPU. |
| `--enforce_eager` | CUDA graphs compiled at init become stale after weight sync. Eager mode avoids the hang at the cost of ~10% generation speed. |
| Rollout restart, not pod deletion | 8 workers deleting + recreating pods simultaneously creates a pod spike (200+) that exceeds k3s scheduling capacity. Rollout restart is graceful. |
| Namespace isolation | Each worker operates on its own namespace set (payments-0, payments-1, ...). No cross-worker interference, no locking needed for k3s operations. |
| Local judge (not API) | Eliminates network latency and API costs. Qwen3.5-9B fits on a single GPU with 0.6 memory utilization. Trade-off: weaker than Claude/GPT, but 100x cheaper and faster. |
