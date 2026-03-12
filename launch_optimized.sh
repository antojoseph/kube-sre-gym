#!/bin/bash
# launch_optimized.sh — Optimized training with local judge + TP=2 agent
#
# GPU allocation:
#   GPUs 0-1: Agent vLLM (Qwen3-8B, TP=2 via `trl vllm-serve`)
#   GPU 2:    Judge vLLM (Qwen3.5-9B, standalone vLLM server)
#   GPU 3:    GRPO training (LoRA backward pass)
#   GPUs 4-7: Available
#
# Usage: ./launch_optimized.sh [NUM_WORKERS]

set -euo pipefail

NUM_WORKERS=${1:-8}
MODEL_ID="Qwen/Qwen3-8B"
JUDGE_MODEL="Qwen/Qwen3.5-9B"
AGENT_PORT=8000       # trl vllm-serve default
JUDGE_VLLM_PORT=8002
BASE_ENV_PORT=8010

echo "=========================================="
echo "Optimized GRPO Training"
echo "  Agent: ${MODEL_ID} (GPUs 0-1, TP=2, trl vllm-serve)"
echo "  Judge: ${JUDGE_MODEL} (GPU 2, local vLLM)"
echo "  Training: GPU 3"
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

# ---- Agent vLLM via trl vllm-serve (GPUs 0-1, TP=2) ----
echo "Starting agent vLLM (trl vllm-serve, TP=2 on GPUs 0-1)..."
tmux new-window -t sre-opt -n "agent-vllm" \
    "cd ~/kube-sre-gym && source .venv/bin/activate && \
     CUDA_VISIBLE_DEVICES=0,1 trl vllm-serve \
       --model ${MODEL_ID} \
       --tensor_parallel_size 2 \
       --port ${AGENT_PORT} \
       --max_model_len 4096 \
       --gpu_memory_utilization 0.85 \
       --enable_prefix_caching true \
       2>&1 | tee /tmp/agent_vllm.log; exec bash"

# ---- Judge vLLM server (GPU 2) — uses separate venv with latest vLLM ----
echo "Starting judge vLLM (Qwen3.5-9B on GPU 2)..."
tmux new-window -t sre-opt -n "judge-vllm" \
    "source ~/judge-venv/bin/activate && \
     CUDA_VISIBLE_DEVICES=2 python -m vllm.entrypoints.openai.api_server \
       --model ${JUDGE_MODEL} \
       --port ${JUDGE_VLLM_PORT} \
       --max-model-len 2048 \
       --gpu-memory-utilization 0.6 \
       --dtype bfloat16 \
       --enable-prefix-caching \
       2>&1 | tee /tmp/judge_vllm.log; exec bash"

# ---- Wait for both servers ----
echo "Waiting for vLLM servers to load models..."

# Agent (trl vllm-serve has /health/ endpoint)
for attempt in $(seq 1 120); do
    if curl -s "http://localhost:${AGENT_PORT}/health/" 2>/dev/null | grep -q "200\|OK\|ok" || \
       [ "$(curl -s -o /dev/null -w '%{http_code}' http://localhost:${AGENT_PORT}/health/ 2>/dev/null)" = "200" ]; then
        echo "  Agent vLLM (port ${AGENT_PORT}): READY"
        break
    fi
    if [ "$attempt" -eq 120 ]; then
        echo "  ERROR: Agent vLLM failed to start after 10min"
        echo "  Check: tmux attach -t sre-opt:agent-vllm"
        exit 1
    fi
    sleep 5
done

# Judge (standard vLLM has /v1/models)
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

# ---- GRPO Training (GPU 3, server mode pointing to trl vllm-serve) ----
echo "Starting GRPO training (GPU 3, server mode)..."
tmux new-window -t sre-opt -n "train" \
    "cd ~/kube-sre-gym && source .venv/bin/activate && \
     export CUDA_VISIBLE_DEVICES=3 && \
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
       --vllm-mode server \
       --vllm-server-url http://localhost:${AGENT_PORT} \
       --temperature 1.3 \
       --report-to wandb \
       2>&1 | tee /tmp/train.log; exec bash"

echo ""
echo "=========================================="
echo "All processes launched in tmux 'sre-opt'"
echo ""
echo "  GPU 0-1: Agent (trl vllm-serve, TP=2, port ${AGENT_PORT})"
echo "  GPU 2:   Judge (Qwen3.5-9B, port ${JUDGE_VLLM_PORT})"
echo "  GPU 3:   Training"
echo ""
echo "  tmux attach -t sre-opt          # attach"
echo "  tail -f /tmp/train.log          # training"
echo "  tail -f /tmp/agent_vllm.log     # agent vLLM"
echo "  tail -f /tmp/judge_vllm.log     # judge vLLM"
echo "=========================================="
