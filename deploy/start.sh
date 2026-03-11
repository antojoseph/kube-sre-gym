#!/bin/bash
# Kube SRE Gym — Launch Training
#
# Starts three processes in a tmux session:
#   1. Judge LLM server (local vLLM on GPU 0, OR uses Anthropic API)
#   2. OpenEnv server (K8s env, talks to Kind cluster + judge)
#   3. GRPO training (Qwen3-8B with LoRA on remaining GPUs)
#
# Usage:
#   bash deploy/start.sh                              # local judge on GPU 0
#   ANTHROPIC_API_KEY=sk-ant-... bash deploy/start.sh # Claude judge, all 8 GPUs
#
set -euo pipefail

REPO_DIR="$HOME/kube-sre-gym"
VENV_DIR="$REPO_DIR/.venv"
SESSION="sre-gym"
AGENT_MODEL="Qwen/Qwen3-8B"
JUDGE_MODEL="Qwen/Qwen3-8B"

cd "$REPO_DIR"
export PATH="$HOME/.local/bin:$PATH"

# Kill existing session if any
tmux kill-session -t "$SESSION" 2>/dev/null || true
sleep 1

# ---- Determine judge backend and GPU allocation ----
if [ -n "${ANTHROPIC_API_KEY:-}" ]; then
    echo ">> Judge: Anthropic Claude (all 8 GPUs for training)"
    TRAIN_GPUS="0,1,2,3,4,5,6,7"
    NUM_TRAIN_GPUS=8
    SERVER_ENV="ANTHROPIC_API_KEY=${ANTHROPIC_API_KEY} LLM_BACKEND=anthropic"
    USE_LOCAL_JUDGE=0
else
    echo ">> Judge: Local vLLM (${JUDGE_MODEL}) on GPU 0"
    echo ">> Training: GPUs 1-7"
    TRAIN_GPUS="1,2,3,4,5,6,7"
    NUM_TRAIN_GPUS=7
    SERVER_ENV="LLM_BACKEND=openai LLM_BASE_URL=http://localhost:8001/v1 LLM_MODEL=${JUDGE_MODEL}"
    USE_LOCAL_JUDGE=1
fi

ACTIVATE="source ${VENV_DIR}/bin/activate && cd ${REPO_DIR}"

# ---- Create tmux session ----
tmux new-session -d -s "$SESSION" -x 220 -y 50

# ---- Pane 0: Judge server (local vLLM) ----
if [ "$USE_LOCAL_JUDGE" -eq 1 ]; then
    tmux send-keys -t "$SESSION" \
        "${ACTIVATE} && echo '=== JUDGE SERVER (GPU 0) ===' && CUDA_VISIBLE_DEVICES=0 python -m vllm.entrypoints.openai.api_server --model ${JUDGE_MODEL} --port 8001 --max-model-len 4096 --gpu-memory-utilization 0.85 --dtype bfloat16 --enable-prefix-caching 2>&1 | tee /tmp/judge.log" C-m

    tmux split-window -h -t "$SESSION"

    # Wait for judge to be ready
    echo ">> Waiting for judge vLLM server to start..."
    for i in $(seq 1 120); do
        if curl -s http://localhost:8001/health 2>/dev/null | grep -q "ok\|healthy\|true" 2>/dev/null; then
            echo ">> Judge server ready (${i}s)"
            break
        fi
        # Also check if the vLLM models endpoint responds (alternative health check)
        if curl -s http://localhost:8001/v1/models 2>/dev/null | grep -q "model" 2>/dev/null; then
            echo ">> Judge server ready (${i}s)"
            break
        fi
        if [ "$i" -eq 120 ]; then
            echo ">> WARNING: Judge server may not be ready yet, continuing anyway..."
        fi
        sleep 5
    done
else
    tmux split-window -h -t "$SESSION"
fi

# ---- Pane 1: OpenEnv server ----
tmux send-keys -t "$SESSION" \
    "${ACTIVATE} && echo '=== OPENENV SERVER ===' && ${SERVER_ENV} GYM_MODE=adversarial MAX_STEPS=15 python -m server.app --port 8000 2>&1 | tee /tmp/openenv.log" C-m

# Wait for OpenEnv server
echo ">> Waiting for OpenEnv server..."
for i in $(seq 1 60); do
    if curl -s http://localhost:8000/health 2>/dev/null | grep -q "ok\|healthy\|kube_sre_gym" 2>/dev/null; then
        echo ">> OpenEnv server ready (${i}s)"
        break
    fi
    if [ "$i" -eq 60 ]; then
        echo ">> WARNING: OpenEnv server may not be ready yet, continuing anyway..."
    fi
    sleep 3
done

# ---- Pane 2: GRPO Training ----
tmux split-window -v -t "$SESSION"

# Calculate vLLM memory utilization based on GPU count
# With 8B model on multiple GPUs, 0.45 is safe for colocate
VLLM_MEM=0.45

tmux send-keys -t "$SESSION" \
    "${ACTIVATE} && echo '=== GRPO TRAINING ===' && sleep 5 && CUDA_VISIBLE_DEVICES=${TRAIN_GPUS} python train.py \
    --model-id ${AGENT_MODEL} \
    --env-url http://localhost:8000 \
    --dataset-size 100 \
    --max-turns 15 \
    --max-new-tokens 256 \
    --num-generations 8 \
    --learning-rate 1e-6 \
    --lora-r 32 \
    --lora-alpha 64 \
    --vllm-mode colocate \
    --vllm-gpu-memory-utilization ${VLLM_MEM} \
    --temperature 1.0 \
    --save-steps 5 \
    --report-to none \
    --reward-log reward_log.csv \
    2>&1 | tee /tmp/training.log" C-m

echo ""
echo "============================================================"
echo " Training launched in tmux session '${SESSION}'"
echo ""
echo " Layout:"
if [ "$USE_LOCAL_JUDGE" -eq 1 ]; then
echo "   Left:         Judge vLLM server (GPU 0)"
fi
echo "   Right-top:    OpenEnv server (Kind cluster)"
echo "   Right-bottom: GRPO training (${AGENT_MODEL}, GPUs ${TRAIN_GPUS})"
echo ""
echo " Commands:"
echo "   tmux attach -t ${SESSION}    # monitor training"
echo "   tail -f /tmp/training.log    # follow training log"
echo "   tail -f /tmp/openenv.log     # follow environment log"
echo "   tmux kill-session -t ${SESSION}  # stop everything"
echo "============================================================"
echo ""
echo ">> Attaching to tmux session..."
tmux attach -t "$SESSION"
