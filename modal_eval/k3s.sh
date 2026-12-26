#!/bin/bash
# Start a single-node k3s in this VM or privileged container, wait for the sample apps, then run "$@".
set -euo pipefail
export KUBECONFIG=/etc/rancher/k3s/k3s.yaml

# Processes may not sit in the root cgroup once it hands controllers to its children.
if [ -f /sys/fs/cgroup/cgroup.controllers ]; then
  mkdir -p /sys/fs/cgroup/init
  xargs -rn1 < /sys/fs/cgroup/cgroup.procs > /sys/fs/cgroup/init/cgroup.procs 2>/dev/null || true
  sed -e 's/ / +/g' -e 's/^/+/' < /sys/fs/cgroup/cgroup.controllers > /sys/fs/cgroup/cgroup.subtree_control || true
fi
[ -e /dev/kmsg ] || ln -s /dev/console /dev/kmsg
mount --make-rshared / || true

# containerd needs overlayfs on a disk that supports it; "native" copies files instead, slower but universal.
snapshotter=native
data=/var/lib/rancher/k3s
mkdir -p $data/probe/{lower,upper,work,merged}
if mount -t overlay overlay -o lowerdir=$data/probe/lower,upperdir=$data/probe/upper,workdir=$data/probe/work $data/probe/merged 2>/dev/null; then
  umount $data/probe/merged
  snapshotter=overlayfs
fi
rm -rf $data/probe
echo "kernel $(uname -r), snapshotter $snapshotter, $(nproc) CPUs"

k3s server --disable traefik,servicelb,metrics-server --flannel-backend=host-gw \
  --snapshotter=$snapshotter --write-kubeconfig-mode=600 > /var/log/k3s.log 2>&1 &

fail() { echo "FAILED: $1"; tail -40 /var/log/k3s.log; kubectl get pods -A 2>/dev/null || true; exit 1; }
wait_for() { for _ in $(seq "$1"); do eval "$3" >/dev/null 2>&1 && return; sleep 1; done; fail "$2"; }

wait_for 120 "k3s node never became ready" "kubectl get nodes | grep -q ' Ready'"
# The generated incidents in incidents/ bring their own apps: SAMPLE_APPS=no
if [ "${SAMPLE_APPS:-yes}" = yes ]; then
  kubectl apply -f sample_app/namespaces.yaml >/dev/null
  for ns in payments frontend auth; do kubectl apply -f "sample_app/base/$ns/" >/dev/null; done
  # Otherwise the agent could start a pod that mounts the node's disk, and read this repo or the admin login
  kubectl label namespace payments frontend auth pod-security.kubernetes.io/enforce=baseline >/dev/null
fi
wait_for 180 "the sample apps never became ready" \
  "kubectl wait --for=condition=Available deployment --all -A --timeout=1s"

# The agent gets its own restricted login, and cannot see this repo, the admin login or the keys in our environment.
kubectl apply -f modal_eval/agent_access.yaml >/dev/null 2>&1 || [ "${SAMPLE_APPS:-yes}" = no ]  # its bindings need the sample namespaces
install -d -m 700 -o sre -g sre /home/sre/.kube
kubectl config view --raw --minify > /home/sre/.kube/config
kubectl --kubeconfig /home/sre/.kube/config config unset users.default >/dev/null
kubectl --kubeconfig /home/sre/.kube/config config set-credentials default \
  --token="$(kubectl create token sre --duration=24h)" >/dev/null
chown -R sre:sre /home/sre/.kube
chmod 700 .
echo "cluster ready after ${SECONDS}s"
"$@"
