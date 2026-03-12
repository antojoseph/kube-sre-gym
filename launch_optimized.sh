#!/bin/bash
# launch_optimized.sh — Optimized training with local judge + TP=2 agent
#
# GPU allocation:
#   GPU 0:    Agent vLLM + GRPO training (colocate mode)
#   GPU 1:    Judge vLLM (Qwen3.5-9B, standalone server, separate venv)
#   GPUs 2-7: Available
#
# Usage: ./launch_optimized.sh [NUM_WORKERS]

set -euo pipefail

NUM_WORKERS=${1:-8}
MODEL_ID="Qwen/Qwen3-8B"
JUDGE_MODEL="Qwen/Qwen3.5-9B"
JUDGE_VLLM_PORT=8002
BASE_ENV_PORT=8010

echo "=========================================="
echo "Optimized GRPO Training"
echo "  Agent: ${MODEL_ID} (GPU 0, colocate mode)"
echo "  Judge: ${JUDGE_MODEL} (GPU 1, local vLLM)"
echo "  Training: GPU 0 (colocate)"
echo "  Workers: ${NUM_WORKERS}"
echo "=========================================="

cd ~/kube-sre-gym
source .venv/bin/activate

# Kill existing sessions/processes
tmux kill-session -t sre-opt 2>/dev/null || true
sleep 1
pkill -f "vllm" 2>/dev/null || true
pkill -f "uvicorn server.app" 2>/dev/null || true
pkill -f "train.py" 2>/dev/null || true
sleep 2

tmux new-session -d -s sre-opt -n "monitor" \
    "watch -n 5 'nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader; echo; grep \"Episode\" /tmp/train.log 2>/dev/null | tail -5'"

# ---- Judge vLLM server (GPU 1) — uses separate venv with latest vLLM ----
echo "Starting judge vLLM (Qwen3.5-9B on GPU 1)..."
tmux new-window -t sre-opt -n "judge-vllm" \
    "source ~/judge-venv/bin/activate && \
     CUDA_VISIBLE_DEVICES=1 python -m vllm.entrypoints.openai.api_server \
       --model ${JUDGE_MODEL} \
       --port ${JUDGE_VLLM_PORT} \
       --max-model-len 2048 \
       --gpu-memory-utilization 0.6 \
       --dtype bfloat16 \
       --enable-prefix-caching \
       2>&1 | tee /tmp/judge_vllm.log; exec bash"

# ---- Wait for judge server ----
echo "Waiting for judge vLLM to load..."
for attempt in $(seq 1 120); do
    if curl -s "http://localhost:${JUDGE_VLLM_PORT}/v1/models" 2>/dev/null | grep -q "id"; then
        echo "  Judge vLLM (port ${JUDGE_VLLM_PORT}): READY"
        break
    fi
    if [ "$attempt" -eq 120 ]; then
        echo "  ERROR: Judge vLLM failed to start after 10min"
        echo "  Check: tmux attach -t sre-opt:judge-vllm"
        exit 1
    fi
    sleep 5
done

# ---- OpenEnv server workers ----
echo "Starting ${NUM_WORKERS} env workers..."
for i in $(seq 0 $((NUM_WORKERS - 1))); do
    PORT=$((BASE_ENV_PORT + i))
    tmux new-window -t sre-opt -n "env-${i}" \
        "cd ~/kube-sre-gym && source .venv/bin/activate && \
         export WORKER_ID=${i} && \
         export GYM_MODE=standard && \
         export LLM_BACKEND=openai && \
         export LLM_MODEL=${JUDGE_MODEL} && \
         export LLM_BASE_URL=http://localhost:${JUDGE_VLLM_PORT}/v1 && \
         export LLM_API_KEY=local && \
         python -m uvicorn server.app:app --host 0.0.0.0 --port ${PORT} \
         2>&1 | tee /tmp/openenv_${i}.log; exec bash"
done

echo "Waiting for env servers..."
sleep 15
for i in $(seq 0 $((NUM_WORKERS - 1))); do
    PORT=$((BASE_ENV_PORT + i))
    for attempt in $(seq 1 30); do
        if curl -s "http://localhost:${PORT}/" >/dev/null 2>&1; then
            echo "  Env worker ${i} (port ${PORT}): UP"
            break
        fi
        if [ "$attempt" -eq 30 ]; then
            echo "  WARN: Env worker ${i} (port ${PORT}) not responding"
        fi
        sleep 2
    done
done

# ---- GRPO Training (colocate mode — proven stable) ----
echo "Starting GRPO training (colocate mode on GPU 0 only)..."
tmux new-window -t sre-opt -n "train" \
    "cd ~/kube-sre-gym && source .venv/bin/activate && \
     export CUDA_VISIBLE_DEVICES=0 && \
     export WANDB_API_KEY=${WANDB_API_KEY:-} && \
     export WANDB_PROJECT=kube-sre-gym && \
     python train.py \
       --model-id ${MODEL_ID} \
       --env-url http://localhost:${BASE_ENV_PORT} \
       --num-env-workers ${NUM_WORKERS} \
       --dataset-size 100 \
       --num-generations 16 \
       --gradient-accumulation-steps 4 \
       --max-steps 100 \
       --vllm-mode colocate \
       --vllm-gpu-memory-utilization 0.35 \
       --temperature 1.3 \
       --report-to wandb \
       2>&1 | tee /tmp/train.log; exec bash"

echo ""
echo "=========================================="
echo "All processes launched in tmux 'sre-opt'"
echo ""
echo "  GPU 0: Agent + Training (colocate)"
echo "  GPU 1: Judge Qwen3.5-9B (port ${JUDGE_VLLM_PORT})"
echo ""
echo "  tmux attach -t sre-opt          # attach"
echo "  tail -f /tmp/train.log          # training"
echo "  tail -f /tmp/agent_vllm.log     # agent vLLM"
echo "  tail -f /tmp/judge_vllm.log     # judge vLLM"
echo "=========================================="
