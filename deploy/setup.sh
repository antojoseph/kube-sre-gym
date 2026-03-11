#!/bin/bash
# Kube SRE Gym — Server Setup (Kind cluster + dependencies)
# Idempotent: safe to re-run.
set -euo pipefail

REPO_DIR="$HOME/kube-sre-gym"
CLUSTER_NAME="sre-gym"
VENV_DIR="$REPO_DIR/.venv"

echo "============================================================"
echo " Kube SRE Gym — Setup"
echo "============================================================"

# ---- 1. Install Kind ----
if ! command -v kind &>/dev/null; then
    echo "[1/7] Installing Kind..."
    curl -Lo /tmp/kind https://kind.sigs.k8s.io/dl/v0.27.0/kind-linux-amd64
    chmod +x /tmp/kind
    sudo mv /tmp/kind /usr/local/bin/kind
else
    echo "[1/7] Kind already installed: $(kind version)"
fi

# ---- 2. Install kubectl ----
if ! command -v kubectl &>/dev/null; then
    echo "[2/7] Installing kubectl..."
    KUBE_VERSION=$(curl -sL https://dl.k8s.io/release/stable.txt)
    curl -Lo /tmp/kubectl "https://dl.k8s.io/release/${KUBE_VERSION}/bin/linux/amd64/kubectl"
    chmod +x /tmp/kubectl
    sudo mv /tmp/kubectl /usr/local/bin/kubectl
else
    echo "[2/7] kubectl already installed: $(kubectl version --client --short 2>/dev/null || kubectl version --client)"
fi

# ---- 3. Install uv ----
if ! command -v uv &>/dev/null; then
    echo "[3/7] Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
else
    echo "[3/7] uv already installed: $(uv --version)"
fi
export PATH="$HOME/.local/bin:$PATH"

# ---- 4. Create Kind cluster ----
if kind get clusters 2>/dev/null | grep -q "^${CLUSTER_NAME}$"; then
    echo "[4/7] Kind cluster '${CLUSTER_NAME}' already exists"
else
    echo "[4/7] Creating Kind cluster '${CLUSTER_NAME}'..."
    kind create cluster --name "$CLUSTER_NAME" --wait 120s
fi

# Ensure kubeconfig points to our cluster
kubectl cluster-info --context "kind-${CLUSTER_NAME}" >/dev/null 2>&1 \
    || kubectl config use-context "kind-${CLUSTER_NAME}"
echo "  Cluster ready: $(kubectl get nodes -o name)"

# ---- 5. Pre-pull container images into Kind ----
echo "[5/7] Pre-pulling container images into Kind node..."
IMAGES=(nginx:1.25 redis:7 busybox:1.36 python:3.11-slim postgres:15)
for img in "${IMAGES[@]}"; do
    if ! docker image inspect "$img" &>/dev/null; then
        echo "  Pulling $img..."
        docker pull "$img"
    fi
done
echo "  Loading images into Kind..."
kind load docker-image "${IMAGES[@]}" --name "$CLUSTER_NAME" 2>/dev/null || true

# ---- 6. Deploy sample application ----
echo "[6/7] Deploying sample application..."
cd "$REPO_DIR"
kubectl apply -f sample_app/namespaces.yaml
kubectl apply -R -f sample_app/base/

echo "  Waiting for deployments to be ready..."
for ns in payments frontend auth; do
    kubectl wait --for=condition=available deployment --all -n "$ns" --timeout=180s 2>/dev/null || true
done

echo "  Cluster state:"
kubectl get pods -A

# ---- 7. Install Python dependencies ----
echo "[7/7] Installing Python dependencies..."
cd "$REPO_DIR"

if [ ! -d "$VENV_DIR" ]; then
    uv venv "$VENV_DIR" --python 3.10
fi
source "$VENV_DIR/bin/activate"

# Install training deps (includes torch, vllm, trl, peft, transformers, etc.)
uv pip install -e ".[train]" 2>&1 | tail -5

# Pre-download the agent model so training starts instantly
echo "  Pre-downloading Qwen/Qwen3-8B..."
python -c "
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen3-8B')
print('Model downloaded successfully')
" 2>&1 | tail -3

echo ""
echo "============================================================"
echo " Setup complete!"
echo ""
echo " Cluster:  kind-${CLUSTER_NAME}"
echo " Venv:     ${VENV_DIR}"
echo " Next:     bash deploy/start.sh"
echo "============================================================"
