#!/bin/bash
# launch_fsdp.sh — FSDP2 colocate training with local judge
#
# GPU allocation:
#   GPUs 0-5: Training + generation (FSDP2 colocate, model sharded ~2.7 GB/GPU)
#   GPUs 6-7: Judge vLLM (Nemotron-120B FP8, TP=2)
#
# Key difference from launch_optimized.sh (DDP + server mode):
#   - No separate agent vLLM server — generation colocated on training GPUs
#   - FSDP2 shards model weights — much lower memory per GPU
#   - All 6 ranks generate in parallel — no idle GPUs during rollouts
#   - NCCL heartbeat disabled because rollouts take 10+ minutes

set -euo pipefail

NUM_WORKERS=${1:-16}
SESSION_NAME=${SESSION_NAME:-sre-opt}
MAX_STEPS=${MAX_STEPS:-8000}
MAX_PROMPT_TOKENS=${MAX_PROMPT_TOKENS:-7680}

# Restart from base Qwen unless a checkpoint is set explicitly.
# The dead FSDP rollout should not be used as a warmstart.
CKPT=""
if [ -n "$CKPT" ] && [ -f "$CKPT/config.json" ]; then
  MODEL_ID="$CKPT"
  echo "Warmstarting from: $CKPT"
else
  MODEL_ID="Qwen/Qwen3-8B"
  echo "No checkpoint found, starting from base model"
fi

JUDGE_MODEL="nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-FP8"
JUDGE_MAX_MODEL_LEN=${JUDGE_MAX_MODEL_LEN:-65536}  # it is shown whole attempts, uncut
JUDGE_PORT=8002
BASE_ENV_PORT=8010

echo "=========================================="
echo "FSDP2 Colocate Training (6 GPUs)"
echo "  Train+Gen: GPUs 0-5 (FSDP2, colocate vLLM)"
echo "  Judge: ${JUDGE_MODEL} (GPUs 6-7, TP=2)"
echo "  Model: ${MODEL_ID}"
echo "  Workers: ${NUM_WORKERS} parallel envs"
echo "  Step cap: ${MAX_STEPS}"
echo "  Prompt budget: ${MAX_PROMPT_TOKENS}"
echo "=========================================="

cd ~/kube-sre-gym
source .venv/bin/activate

# Kill only the launcher's own tmux session; leave unrelated sessions alone.
tmux kill-session -t "${SESSION_NAME}" 2>/dev/null || true
sleep 1
pkill -9 -f "vllm\|uvicorn server.app\|train.py\|torchrun\|accelerate" 2>/dev/null || true
sleep 3
nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | xargs -r kill -9 2>/dev/null || true
sleep 2

tmux new-session -d -s "${SESSION_NAME}" -n "monitor" \
    "watch -n 5 'nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader; echo; grep \"Episode\" /tmp/train.log 2>/dev/null | tail -5'"

tmux set-environment -t "${SESSION_NAME}" WANDB_PROJECT "kube-sre-gym"
if [ -n "${WANDB_API_KEY:-}" ]; then
    tmux set-environment -t "${SESSION_NAME}" WANDB_API_KEY "${WANDB_API_KEY}"
else
    tmux set-environment -t "${SESSION_NAME}" -u WANDB_API_KEY 2>/dev/null || true
fi
if [ -n "${WANDB_MODE:-}" ]; then
    tmux set-environment -t "${SESSION_NAME}" WANDB_MODE "${WANDB_MODE}"
else
    tmux set-environment -t "${SESSION_NAME}" -u WANDB_MODE 2>/dev/null || true
fi

# ---- Step 1: Judge vLLM on GPUs 6-7 (TP=2) ----
echo "[1/3] Starting judge vLLM (GPUs 6-7, TP=2)..."
echo "  Judge config: model=${JUDGE_MODEL} max_model_len=${JUDGE_MAX_MODEL_LEN}"
> /tmp/judge_vllm.log
tmux new-window -t "${SESSION_NAME}" -n "judge-vllm" \
    "source ~/judge-venv/bin/activate && \
     CUDA_VISIBLE_DEVICES=6,7 python -m vllm.entrypoints.openai.api_server \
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

# ---- Step 2: Env workers ----
echo "[2/3] Starting ${NUM_WORKERS} env workers..."
for i in $(seq 0 $((NUM_WORKERS - 1))); do
    PORT=$((BASE_ENV_PORT + i))
    > /tmp/openenv_${i}.log
    tmux new-window -t "${SESSION_NAME}" -n "env-${i}" \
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

# ---- Step 3: FSDP2 colocate training (6 GPUs) ----
REPORT_TO="none"
if [ -n "${WANDB_API_KEY:-}" ]; then
    REPORT_TO="wandb"
    echo "  W&B: enabled (API key set)"
else
    echo "  W&B: disabled (no WANDB_API_KEY, using CSV reward log only)"
fi

echo "[3/3] Starting FSDP2 colocate training (GPUs 0-5)..."
> /tmp/train.log
tmux new-window -t "${SESSION_NAME}" -n "train" \
    "cd ~/kube-sre-gym && source .venv/bin/activate && \
     export TORCH_NCCL_ENABLE_MONITORING=0 && \
     export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=7200 && \
     export NCCL_P2P_DISABLE=0 && \
     CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 accelerate launch \
       --config_file ~/kube-sre-gym/fsdp2_6gpu.yaml \
       --main_process_port 29500 \
       train.py \
       --model-id ${MODEL_ID} \
       --env-url http://localhost:${BASE_ENV_PORT} \
       --num-env-workers ${NUM_WORKERS} \
       --dataset-size 100 \
       --num-generations 24 \
       --gradient-accumulation-steps 2 \
       --max-steps ${MAX_STEPS} \
       --vllm-mode colocate \
       --vllm-gpu-memory-utilization 0.35 \
       --max-prompt-tokens ${MAX_PROMPT_TOKENS} \
       --max-episode-tokens 12288 \
       --max-new-tokens 256 \
       --temperature 1.3 \
       --report-to ${REPORT_TO} \
       2>&1 | tee /tmp/train.log; exec bash"

tmux set-environment -t "${SESSION_NAME}" -u WANDB_API_KEY 2>/dev/null || true
tmux set-environment -t "${SESSION_NAME}" -u WANDB_MODE 2>/dev/null || true

echo ""
echo "=========================================="
echo "All launched in tmux '${SESSION_NAME}'"
echo ""
echo "  GPUs 0-5: Training + generation (FSDP2 colocate)"
echo "  GPUs 6-7: Judge (${JUDGE_MODEL}, TP=2)"
echo "  ${NUM_WORKERS} env workers (ports ${BASE_ENV_PORT}-$((BASE_ENV_PORT+NUM_WORKERS-1)))"
echo ""
echo "  tmux attach -t ${SESSION_NAME}"
echo "  tail -f /tmp/train.log"
echo "=========================================="
