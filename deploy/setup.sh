#!/bin/bash
# Kube SRE Gym — Full Setup (k3s cluster + training dependencies)
#
# Tested on: Ubuntu 22.04 with 8x H100 80GB, 1.8TB RAM, 208 CPU cores
# Idempotent: safe to re-run.
#
# What this sets up:
#   1. k3s single-node cluster (lightweight K8s)
#   2. Main venv: TRL 0.29.0 + vLLM 0.11.2 (agent training)
#   3. Judge venv: vLLM 0.17+ + transformers 5.x (Qwen3.5-9B judge serving)
#   4. Sample K8s application (payments, frontend, auth namespaces)
#   5. Pre-downloaded models (Qwen3-8B agent, Qwen3.5-9B judge)
#
# After setup, run:  bash launch_optimized.sh 8

set -euo pipefail

REPO_DIR="$HOME/kube-sre-gym"
VENV_DIR="$REPO_DIR/.venv"
JUDGE_VENV_DIR="$HOME/judge-venv"

echo "============================================================"
echo " Kube SRE Gym — Setup"
echo "============================================================"

# ---- 1. Install k3s ----
if ! command -v k3s &>/dev/null; then
    echo "[1/8] Installing k3s..."
    curl -sfL https://get.k3s.io | sh -s - \
        --write-kubeconfig-mode 644 \
        --disable traefik
    # Wait for k3s to be ready
    sleep 15
    # Set up kubeconfig for non-root user
    mkdir -p ~/.kube
    sudo cp /etc/rancher/k3s/k3s.yaml ~/.kube/config
    sudo chown "$(id -u):$(id -g)" ~/.kube/config
else
    echo "[1/8] k3s already installed: $(k3s --version 2>/dev/null | head -1)"
fi

# Configure k3s for high pod count (16 parallel workers need ~350 pods + rollout surge headroom)
echo "[1b/8] Configuring k3s for high pod throughput..."
sudo mkdir -p /etc/rancher/k3s
cat <<'K3SCONF' | sudo tee /etc/rancher/k3s/config.yaml
kubelet-arg:
  - "--max-pods=800"
K3SCONF
sudo systemctl restart k3s
sleep 15
echo "  Node ready: $(kubectl get nodes -o name)"
echo "  Max pods: $(kubectl get nodes -o jsonpath='{.items[0].status.capacity.pods}')"

# ---- 2. Install kubectl (if not provided by k3s) ----
if ! command -v kubectl &>/dev/null; then
    echo "[2/8] Installing kubectl..."
    KUBE_VERSION=$(curl -sL https://dl.k8s.io/release/stable.txt)
    curl -Lo /tmp/kubectl "https://dl.k8s.io/release/${KUBE_VERSION}/bin/linux/amd64/kubectl"
    chmod +x /tmp/kubectl
    sudo mv /tmp/kubectl /usr/local/bin/kubectl
else
    echo "[2/8] kubectl available: $(kubectl version --client --short 2>/dev/null || echo 'ok')"
fi

# ---- 3. Deploy sample application ----
echo "[3/8] Deploying sample K8s application..."
cd "$REPO_DIR"
kubectl apply -f sample_app/namespaces.yaml
kubectl apply -R -f sample_app/base/

echo "  Waiting for deployments..."
for ns in payments frontend auth; do
    kubectl wait --for=condition=available deployment --all -n "$ns" --timeout=180s 2>/dev/null || true
done
echo "  Running pods: $(kubectl get pods -A | grep -c Running)"

# ---- 4. Pre-pull container images ----
echo "[4/8] Pre-pulling container images (caches them for fast pod creation)..."
# k3s uses containerd directly; images are pulled on first pod creation
# Force pull now so training resets are fast
for img in nginx:1.25 redis:7 busybox:1.36 python:3.11-slim; do
    sudo k3s crictl pull "$img" 2>/dev/null || true
done
echo "  Images cached"

# ---- 5. Create main Python venv (TRL + vLLM 0.11.2) ----
echo "[5/8] Setting up main Python venv (TRL + vLLM 0.11.2)..."
if [ ! -d "$VENV_DIR" ]; then
    python3 -m venv "$VENV_DIR"
fi
source "$VENV_DIR/bin/activate"

# Install compatible versions: TRL 0.29.0 supports vLLM 0.11.2
pip install --upgrade pip
pip install \
    "vllm==0.11.2" \
    "trl[vllm]==0.29.0" \
    openenv \
    kubernetes \
    tabulate \
    anthropic \
    openai \
    peft \
    datasets \
    wandb \
    matplotlib \
    bitsandbytes \
    2>&1 | tail -5

# Install the project itself (registers openenv environment)
pip install -e "$REPO_DIR" 2>&1 | tail -3

echo "  Main venv: vllm=$(python -c 'import vllm; print(vllm.__version__)'), trl=$(python -c 'import trl; print(trl.__version__)')"

# ---- 6. Create judge Python venv (vLLM for Nemotron 120B) ----
echo "[6/8] Setting up judge Python venv (vLLM for Nemotron-120B-NVFP4)..."
if [ ! -d "$JUDGE_VENV_DIR" ]; then
    python3 -m venv "$JUDGE_VENV_DIR"
fi
source "$JUDGE_VENV_DIR/bin/activate"

pip install --upgrade pip
pip install -U vllm --extra-index-url https://wheels.vllm.ai/097eb544e9a22810c9b7a59e586b61627b308362 2>&1 | tail -5
pip install "transformers>=5" 2>&1 | tail -3

echo "  Judge venv: vllm=$(python -c 'import vllm; print(vllm.__version__)')"

# Switch back to main venv
source "$VENV_DIR/bin/activate"

# ---- 7. Pre-download models ----
echo "[7/8] Pre-downloading models..."
python -c "
from huggingface_hub import snapshot_download
print('  Downloading Qwen/Qwen3-8B (agent)...')
snapshot_download('Qwen/Qwen3-8B')
print('  Downloading nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4 (judge, ~67GB)...')
snapshot_download('nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4')
print('  Models cached')
" 2>&1 | tail -5

# ---- 8. Verify everything ----
echo "[8/8] Verifying setup..."
echo "  k3s:     $(kubectl get nodes -o jsonpath='{.items[0].status.nodeInfo.kubeletVersion}')"
echo "  Pods:    $(kubectl get pods -A | grep -c Running) running"
echo "  Main:    vllm=$(python -c 'import vllm; print(vllm.__version__)'), trl=$(python -c 'import trl; print(trl.__version__)')"
source "$JUDGE_VENV_DIR/bin/activate"
echo "  Judge:   vllm=$(python -c 'import vllm; print(vllm.__version__)')"
source "$VENV_DIR/bin/activate"
echo "  GPUs:    $(nvidia-smi --query-gpu=count --format=csv,noheader | head -1)x $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"

echo ""
echo "============================================================"
echo " Setup complete!"
echo ""
echo " To start training:"
echo "   export WANDB_API_KEY=your_key  # optional"
echo "   bash launch_optimized.sh 16"
echo ""
echo " GPU allocation:"
echo "   GPUs 0-5: Training (6-GPU DDP via torchrun)"
echo "   GPU 6:    Judge (Qwen3.5-9B, local vLLM)"
echo "   GPU 7:    Agent (Qwen3-8B, trl vllm-serve)"
echo "============================================================"
