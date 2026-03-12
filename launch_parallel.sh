#!/bin/bash
# Launch parallel training: N OpenEnv servers + 1 GRPO trainer
#
# Usage: ./launch_parallel.sh [NUM_WORKERS] [MODEL_ID]
#   NUM_WORKERS: number of parallel env workers (default: 4)
#   MODEL_ID:    HuggingFace model ID (default: Qwen/Qwen3-8B)
#
# Each worker runs on its own port (8000, 8001, ...) with its own
# namespace set (payments, payments-1, payments-2, ...) for isolation.
#
# Prerequisites:
#   - OPENAI_API_KEY must be set (for LLM judge)
#   - WANDB_API_KEY must be set (for logging)
#   - k3s cluster must be running with base namespaces deployed

set -euo pipefail

NUM_WORKERS=${1:-4}
MODEL_ID=${2:-Qwen/Qwen3-8B}
BASE_PORT=8000

echo "=========================================="
echo "Parallel GRPO Training — $NUM_WORKERS workers"
echo "Model: $MODEL_ID"
echo "=========================================="

# Check required env vars
: "${OPENAI_API_KEY:?Set OPENAI_API_KEY}"
: "${WANDB_API_KEY:?Set WANDB_API_KEY}"

cd ~/kube-sre-gym
source .venv/bin/activate

# Kill any existing session
tmux kill-session -t sre-gym 2>/dev/null || true
sleep 1

# Start tmux session
tmux new-session -d -s sre-gym -n "monitor"

# Launch N server workers
for i in $(seq 0 $((NUM_WORKERS - 1))); do
    PORT=$((BASE_PORT + i))
    WINDOW_NAME="server-$i"
    tmux new-window -t sre-gym -n "$WINDOW_NAME" \
        "cd ~/kube-sre-gym && source .venv/bin/activate && \
         export WORKER_ID=$i && \
         export GYM_MODE=standard && \
         export LLM_BACKEND=openai && \
         export LLM_MODEL=gpt-4.1-nano && \
         export LLM_BASE_URL=https://api.openai.com/v1 && \
         export LLM_API_KEY=$OPENAI_API_KEY && \
         export OPENAI_API_KEY=$OPENAI_API_KEY && \
         echo \"Starting worker $i on port $PORT...\" && \
         python -m uvicorn server.app:app --host 0.0.0.0 --port $PORT 2>&1 | \
         tee /tmp/openenv_server_$i.log; exec bash"
    echo "Started server worker $i on port $PORT"
done

# Wait for all servers to come up
echo "Waiting for servers to start..."
sleep 20
for i in $(seq 0 $((NUM_WORKERS - 1))); do
    PORT=$((BASE_PORT + i))
    for attempt in $(seq 1 30); do
        if curl -s "http://localhost:$PORT/" >/dev/null 2>&1; then
            echo "  Worker $i (port $PORT): UP"
            break
        fi
        if [ "$attempt" -eq 30 ]; then
            echo "  Worker $i (port $PORT): FAILED TO START"
            echo "  Check: tmux attach -t sre-gym:server-$i"
            exit 1
        fi
        sleep 2
    done
done

# Launch training
tmux new-window -t sre-gym -n "train" \
    "cd ~/kube-sre-gym && source .venv/bin/activate && \
     export OPENAI_API_KEY=$OPENAI_API_KEY && \
     export WANDB_API_KEY=$WANDB_API_KEY && \
     export WANDB_PROJECT=kube-sre-gym && \
     python train.py \
       --model-id $MODEL_ID \
       --num-env-workers $NUM_WORKERS \
       --report-to wandb \
       2>&1 | tee /tmp/train.log; exec bash"

echo ""
echo "=========================================="
echo "Training started!"
echo "  tmux attach -t sre-gym          # attach to session"
echo "  tmux select-window -t train     # view training"
echo "  tail -f /tmp/train.log          # follow training log"
echo "  tail -f /tmp/openenv_server_0.log  # follow server 0"
echo "=========================================="
