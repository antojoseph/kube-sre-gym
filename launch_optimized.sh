#!/bin/bash
# launch_optimized.sh — Multi-GPU training with local judge
#
# GPU allocation:
#   GPU 0:      Agent vLLM (trl vllm-serve, TP=1)
#   GPUs 1-4,6-7: GRPO training (6-GPU DDP via torchrun)
#   GPU 5:      Judge vLLM (Qwen3.5-9B, separate venv)
#
# Architecture:
#   - rollout_func runs on rank 0 only, broadcasts to ranks 1-3
#   - vLLM weight sync via HTTP (/update_named_param/)
#   - Judge inference 100% local (no OpenAI API)

set -euo pipefail

NUM_WORKERS=${1:-8}
MODEL_ID="Qwen/Qwen3-8B"
JUDGE_MODEL="Qwen/Qwen3.5-9B"
AGENT_PORT=8000
JUDGE_PORT=8002
BASE_ENV_PORT=8010
TRAIN_GPUS="2,3,4,6"
NUM_TRAIN_GPUS=4

echo "=========================================="
echo "Multi-GPU GRPO Training"
echo "  Agent: ${MODEL_ID} (GPU 0, trl vllm-serve)"
echo "  Train: GPUs ${TRAIN_GPUS} (${NUM_TRAIN_GPUS}-GPU DDP)"
echo "  Judge: ${JUDGE_MODEL} (GPU 5, local vLLM)"
echo "  Workers: ${NUM_WORKERS} parallel envs"
echo "=========================================="

cd ~/kube-sre-gym
source .venv/bin/activate

# Kill existing
tmux kill-session -t sre-opt 2>/dev/null || true
sleep 1
pkill -f "vllm" 2>/dev/null || true
pkill -f "uvicorn server.app" 2>/dev/null || true
pkill -f "train.py" 2>/dev/null || true
sleep 3

tmux new-session -d -s sre-opt -n "monitor" \
    "watch -n 5 'nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader; echo; grep \"Episode\" /tmp/train.log 2>/dev/null | tail -5'"

# ---- Agent vLLM (GPU 0, trl vllm-serve) ----
echo "Starting agent vLLM (GPU 0)..."
tmux new-window -t sre-opt -n "agent-vllm" \
    "cd ~/kube-sre-gym && source .venv/bin/activate && \
     CUDA_VISIBLE_DEVICES=0 trl vllm-serve \
       --model ${MODEL_ID} \
       --tensor_parallel_size 1 \
       --port ${AGENT_PORT} \
       --max_model_len 4096 \
       --gpu_memory_utilization 0.9 \
       2>&1 | tee /tmp/agent_vllm.log; exec bash"

# ---- Judge vLLM (GPU 5, separate venv) ----
echo "Starting judge vLLM (GPU 5)..."
tmux new-window -t sre-opt -n "judge-vllm" \
    "source ~/judge-venv/bin/activate && \
     CUDA_VISIBLE_DEVICES=5 python -m vllm.entrypoints.openai.api_server \
       --model ${JUDGE_MODEL} \
       --port ${JUDGE_PORT} \
       --max-model-len 2048 \
       --gpu-memory-utilization 0.6 \
       --dtype bfloat16 \
       --enable-prefix-caching \
       2>&1 | tee /tmp/judge_vllm.log; exec bash"

# ---- Wait for vLLM servers ----
echo "Waiting for vLLM servers..."
for attempt in $(seq 1 120); do
    if curl -s -o /dev/null -w '%{http_code}' "http://localhost:${AGENT_PORT}/health/" 2>/dev/null | grep -q 200; then
        echo "  Agent (port ${AGENT_PORT}): READY"
        break
    fi
    [ "$attempt" -eq 120 ] && echo "ERROR: Agent vLLM timeout" && exit 1
    sleep 5
done
for attempt in $(seq 1 120); do
    if curl -s "http://localhost:${JUDGE_PORT}/v1/models" 2>/dev/null | grep -q "id"; then
        echo "  Judge (port ${JUDGE_PORT}): READY"
        break
    fi
    [ "$attempt" -eq 120 ] && echo "ERROR: Judge vLLM timeout" && exit 1
    sleep 5
done

# ---- OpenEnv workers ----
echo "Starting ${NUM_WORKERS} env workers..."
for i in $(seq 0 $((NUM_WORKERS - 1))); do
    PORT=$((BASE_ENV_PORT + i))
    tmux new-window -t sre-opt -n "env-${i}" \
        "cd ~/kube-sre-gym && source .venv/bin/activate && \
         export WORKER_ID=${i} && \
         export GYM_MODE=standard && \
         export LLM_BACKEND=openai && \
         export LLM_MODEL=${JUDGE_MODEL} && \
         export LLM_BASE_URL=http://localhost:${JUDGE_PORT}/v1 && \
         export LLM_API_KEY=local && \
         python -m uvicorn server.app:app --host 0.0.0.0 --port ${PORT} \
         2>&1 | tee /tmp/openenv_${i}.log; exec bash"
done
sleep 15
ok=0
for i in $(seq 0 $((NUM_WORKERS - 1))); do
    PORT=$((BASE_ENV_PORT + i))
    for attempt in $(seq 1 30); do
        if curl -s "http://localhost:${PORT}/" >/dev/null 2>&1; then ok=$((ok+1)); break; fi
        sleep 2
    done
done
echo "  ${ok}/${NUM_WORKERS} env workers UP"

# ---- GRPO Training (4-GPU DDP via torchrun) ----
echo "Starting ${NUM_TRAIN_GPUS}-GPU training on GPUs ${TRAIN_GPUS}..."
tmux new-window -t sre-opt -n "train" \
    "cd ~/kube-sre-gym && source .venv/bin/activate && \
     export WANDB_API_KEY=${WANDB_API_KEY:-} && \
     export WANDB_PROJECT=kube-sre-gym && \
     export NCCL_TIMEOUT=3600 && \
     export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=3600 && \
     CUDA_VISIBLE_DEVICES=${TRAIN_GPUS} torchrun \
       --nproc_per_node=${NUM_TRAIN_GPUS} \
       --master_port=29500 \
       train.py \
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
echo "All launched in tmux 'sre-opt'"
echo ""
echo "  GPU 0:   Agent vLLM (port ${AGENT_PORT})"
echo "  GPUs 1-4: Training (${NUM_TRAIN_GPUS}-GPU DDP)"
echo "  GPU 5:   Judge vLLM (port ${JUDGE_PORT})"
echo "  ${NUM_WORKERS} env workers on ports ${BASE_ENV_PORT}-$((BASE_ENV_PORT + NUM_WORKERS - 1))"
echo ""
echo "  tmux attach -t sre-opt"
echo "  tail -f /tmp/train.log"
echo "=========================================="
