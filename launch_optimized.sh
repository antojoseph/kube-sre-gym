#!/bin/bash
# launch_optimized.sh — Multi-GPU DDP training with local judge
#
# GPU allocation (all 8 GPUs active):
#   GPUs 0-4: GRPO training (5-GPU DDP, contiguous, BF16 LoRA)
#   GPUs 5-6: Judge vLLM (Nemotron-120B FP8, TP=2)
#   GPU 7:    Agent vLLM (Qwen3-8B, trl vllm-serve)
#
# Training GPUs must be CONTIGUOUS (0-4) for clean NCCL.
# vLLM server on GPU 7, judge on GPUs 5-6 — out of the way.
# NCCL watchdog disabled because rollouts take 10+ minutes
# (ranks 1-4 idle during rank 0's rollout_func).

set -euo pipefail

NUM_WORKERS=${1:-16}
MODEL_ID="Qwen/Qwen3-8B"
JUDGE_MODEL="nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-FP8"
JUDGE_MAX_MODEL_LEN=${JUDGE_MAX_MODEL_LEN:-65536}  # it is shown whole attempts, uncut
MAX_STEPS=${MAX_STEPS:-8000}
MAX_PROMPT_TOKENS=${MAX_PROMPT_TOKENS:-7680}
AGENT_PORT=8000
JUDGE_PORT=8002
BASE_ENV_PORT=8010

echo "=========================================="
echo "Multi-GPU DDP Training (5 GPUs, BF16 LoRA)"
echo "  Agent: ${MODEL_ID} (GPU 7, trl vllm-serve)"
echo "  Train: GPUs 0-4 (5-GPU DDP, BF16 LoRA)"
echo "  Judge: ${JUDGE_MODEL} (GPUs 5-6, TP=2)"
echo "  Judge context: ${JUDGE_MAX_MODEL_LEN}"
echo "  Workers: ${NUM_WORKERS} parallel envs"
echo "  Step cap: ${MAX_STEPS}"
echo "  Prompt budget: ${MAX_PROMPT_TOKENS}"
echo "=========================================="

cd ~/kube-sre-gym
source .venv/bin/activate

# Kill existing
tmux kill-session -t sre-opt 2>/dev/null || true
tmux kill-server 2>/dev/null || true
sleep 1
pkill -9 -f "vllm\|uvicorn server.app\|train.py\|torchrun\|accelerate" 2>/dev/null || true
sleep 3
# Clear any orphaned GPU memory
nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | xargs -r kill -9 2>/dev/null || true
sleep 2

tmux new-session -d -s sre-opt -n "monitor" \
    "watch -n 5 'nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader; echo; grep \"Episode\" /tmp/train.log 2>/dev/null | tail -5'"

# ---- Step 1: Agent vLLM on GPU 7 ----
echo "[1/4] Starting agent vLLM (GPU 7)..."
> /tmp/agent_vllm.log
tmux new-window -t sre-opt -n "agent-vllm" \
    "cd ~/kube-sre-gym && source .venv/bin/activate && \
     CUDA_VISIBLE_DEVICES=7 trl vllm-serve \
       --model ${MODEL_ID} \
       --tensor_parallel_size 1 \
       --port ${AGENT_PORT} \
       --max_model_len 8192 \
       --enforce_eager \
       --gpu_memory_utilization 0.9 \
       2>&1 | tee /tmp/agent_vllm.log; exec bash"

for attempt in $(seq 1 120); do
    code=$(curl -s -o /dev/null -w '%{http_code}' "http://localhost:${AGENT_PORT}/health/" 2>/dev/null || true)
    if [ "$code" = "200" ]; then echo "  Agent vLLM: READY (${attempt}x5s)"; break; fi
    [ "$attempt" -eq 120 ] && echo "  TIMEOUT" && exit 1
    sleep 5
done

> /tmp/agent_watchdog.log
tmux new-window -t sre-opt -n "agent-watchdog" \
    "while true; do \
       code=\$(curl -s -o /dev/null -w '%{http_code}' http://localhost:${AGENT_PORT}/health/ 2>/dev/null || echo down); \
       if [ \"\$code\" != \"200\" ]; then \
         printf '%s agent server unhealthy (code=%s)\\n' \"\$(date -Is)\" \"\$code\" | tee -a /tmp/agent_watchdog.log; \
         break; \
       fi; \
       sleep 15; \
     done; exec bash"

# ---- Step 2: Judge vLLM on GPUs 5-6 (TP=2) ----
echo "[2/4] Starting judge vLLM (GPUs 5-6, TP=2)..."
echo "  Judge config: model=${JUDGE_MODEL} max_model_len=${JUDGE_MAX_MODEL_LEN}"
> /tmp/judge_vllm.log
tmux new-window -t sre-opt -n "judge-vllm" \
    "source ~/judge-venv/bin/activate && \
     CUDA_VISIBLE_DEVICES=5,6 python -m vllm.entrypoints.openai.api_server \
       --model ${JUDGE_MODEL} \
       --port ${JUDGE_PORT} \
       --tensor-parallel-size 2 \
       --max-model-len ${JUDGE_MAX_MODEL_LEN} \
       --gpu-memory-utilization 0.9 \
       --kv-cache-dtype fp8 \
       --attention-backend TRITON_ATTN \
       --enable-chunked-prefill \
       --trust-remote-code \
       --swap-space 0 \
       --dtype auto \
       --enforce-eager \
       2>&1 | tee /tmp/judge_vllm.log; exec bash"

for attempt in $(seq 1 120); do
    if curl -s "http://localhost:${JUDGE_PORT}/v1/models" 2>/dev/null | grep -q "id"; then
        echo "  Judge vLLM: READY (${attempt}x5s)"; break
    fi
    [ "$attempt" -eq 120 ] && echo "  TIMEOUT" && exit 1
    sleep 5
done

# ---- Step 3: Env workers ----
echo "[3/4] Starting ${NUM_WORKERS} env workers..."
for i in $(seq 0 $((NUM_WORKERS - 1))); do
    PORT=$((BASE_ENV_PORT + i))
    > /tmp/openenv_${i}.log
    tmux new-window -t sre-opt -n "env-${i}" \
        "cd ~/kube-sre-gym && source .venv/bin/activate && \
         export WORKER_ID=${i} && \
         export GYM_MODE=standard && \
         export LLM_BACKEND=openai && \
         export LLM_MODEL=${JUDGE_MODEL} && \
         export LLM_BASE_URL=http://localhost:${JUDGE_PORT}/v1 && \
         export LLM_API_KEY=local && \
         python -m uvicorn server.app:app --host 0.0.0.0 --port ${PORT} --log-level info \
         2>&1 | tee /tmp/openenv_${i}.log; exec bash"
done
sleep 20
ok=0
for i in $(seq 0 $((NUM_WORKERS - 1))); do
    PORT=$((BASE_ENV_PORT + i))
    for attempt in $(seq 1 30); do
        if curl -s "http://localhost:${PORT}/" >/dev/null 2>&1; then ok=$((ok+1)); break; fi
        sleep 2
    done
done
echo "  ${ok}/${NUM_WORKERS} env workers UP"
[ "$ok" -lt "$NUM_WORKERS" ] && echo "  WARNING: not all workers started"

# ---- Step 4: Training (5-GPU DDP on GPUs 0-4, QLoRA) ----
# Auto-detect wandb: use it if API key is set, otherwise fall back to none
REPORT_TO="none"
if [ -n "${WANDB_API_KEY:-}" ]; then
    REPORT_TO="wandb"
    echo "  W&B: enabled (API key set)"
else
    echo "  W&B: disabled (no WANDB_API_KEY, using CSV reward log only)"
fi

echo "[4/4] Starting 5-GPU DDP training (GPUs 0-4, BF16 LoRA)..."
> /tmp/train.log
tmux new-window -t sre-opt -n "train" \
    "cd ~/kube-sre-gym && source .venv/bin/activate && \
     export WANDB_API_KEY=${WANDB_API_KEY:-} && \
     export WANDB_PROJECT=kube-sre-gym && \
     ${WANDB_MODE:+export WANDB_MODE=${WANDB_MODE} &&} \
     export TORCH_NCCL_ENABLE_MONITORING=0 && \
     export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=7200 && \
     export NCCL_P2P_DISABLE=0 && \
     CUDA_VISIBLE_DEVICES=0,1,2,3,4 torchrun \
       --nproc_per_node=5 \
       --master_port=29500 \
       train.py \
       --model-id ${MODEL_ID} \
       --env-url http://localhost:${BASE_ENV_PORT} \
       --num-env-workers ${NUM_WORKERS} \
       --dataset-size 100 \
       --num-generations 20 \
       --gradient-accumulation-steps 2 \
       --max-steps ${MAX_STEPS} \
       --vllm-mode server \
       --vllm-server-url http://localhost:${AGENT_PORT} \
       --vllm-server-timeout 60 \
       --max-prompt-tokens ${MAX_PROMPT_TOKENS} \
       --max-new-tokens 256 \
       --temperature 1.3 \
       --report-to ${REPORT_TO} \
       2>&1 | tee /tmp/train.log; exec bash"

echo ""
echo "=========================================="
echo "All launched in tmux 'sre-opt'"
echo ""
echo "  GPUs 0-4: Training (5-GPU DDP, BF16 LoRA)"
echo "  GPUs 5-6: Judge (${JUDGE_MODEL}, TP=2)"
echo "  GPU 7:    Agent (${MODEL_ID})"
echo "  ${NUM_WORKERS} env workers (ports ${BASE_ENV_PORT}-$((BASE_ENV_PORT+NUM_WORKERS-1)))"
echo ""
echo "  tmux attach -t sre-opt"
echo "  tail -f /tmp/train.log"
echo "=========================================="
