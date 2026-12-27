#!/bin/bash
# Start a single-node k3s in this VM or privileged container, give the agent its restricted login, then run "$@".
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
mount -o remount,hidepid=2 /proc  # the agent should see a cluster, not the scripts that run this test

# Daytona layers the VM root on overlayfs. containerd needs an ext4 backing directory
# for its own overlays. Keep our preloaded archives in the original agent/images path.
if [ "${SRE_SANDBOX:-}" = daytona ]; then
  store=/var/lib/rancher/k3s/agent/containerd
  install -d -m 700 "$store" /var/lib/containerd/kube-sre
  mount --bind /var/lib/containerd/kube-sre "$store"
fi

echo "kernel $(uname -r), $(nproc) CPUs"

# In a VM, which has a clock of its own, episodes.py sets it right again once the healthy apps run
if [ -n "${CLUSTER_AGE_DAYS:-}" ]; then date -s "-$CLUSTER_AGE_DAYS days" >/dev/null; SECONDS=0; fi

# A node reports its state every 5 minutes. Until then, it would look dead since the day the clock was set back to
mkdir -p /var/lib/rancher/k3s/agent/etc/kubelet.conf.d
cat > /var/lib/rancher/k3s/agent/etc/kubelet.conf.d/50-report.conf <<'CONF'
apiVersion: kubelet.config.k8s.io/v1beta1
kind: KubeletConfiguration
nodeStatusReportFrequency: 10s
CONF

# Record only the agent identity. Never collect request or response bodies.
install -d -m 700 /var/log/sre-audit
cat >/var/log/sre-audit/policy.yaml <<'POLICY'
apiVersion: audit.k8s.io/v1
kind: Policy
omitStages: [RequestReceived, ResponseStarted]
rules:
- level: Metadata
  users: ["system:serviceaccount:default:sre"]
- level: None
POLICY
install -D -m 755 modal_eval/agent_kubectl.py /opt/agent/bin/kubectl

# Keep previous logs even when both the current and previous container have exited.
# The controllers' own logins would expire when the clock is set right, so they share the certificate of their process
k3s server --disable traefik,servicelb,metrics-server --flannel-backend=host-gw \
  --kubelet-arg=maximum-dead-containers-per-container=3 \
  --kube-controller-manager-arg=use-service-account-credentials=false \
  --kube-apiserver-arg=audit-policy-file=/var/log/sre-audit/policy.yaml \
  --kube-apiserver-arg=audit-log-path=/var/log/sre-audit/events.jsonl \
  --kube-apiserver-arg=audit-log-mode=blocking \
  --write-kubeconfig-mode=600 > /var/log/k3s.log 2>&1 &

fail() { echo "FAILED: $1"; tail -40 /var/log/k3s.log; kubectl get pods -A 2>/dev/null || true; exit 1; }
wait_for() { for _ in $(seq "$1"); do eval "$3" >/dev/null 2>&1 && return; sleep 1; done; fail "$2"; }

wait_for 60 "the controllers got no rights" "kubectl create clusterrolebinding kube-controller-manager \
  --clusterrole=cluster-admin --user=system:kube-controller-manager"
wait_for 120 "k3s node never became ready" "kubectl get nodes | grep -q ' Ready'"

if [ "${SRE_SANDBOX:-}" = daytona ]; then
  wait_for 30 "flannel subnet missing" "test -s /run/flannel/subnet.env"
fi

# The agent gets its own restricted login, and cannot see this repo, the admin login or the keys in our environment.
kubectl apply -f modal_eval/agent_access.yaml >/dev/null
install -d -m 700 -o sre -g sre /home/sre/.kube
kubectl config view --raw --minify > /home/sre/.kube/config
kubectl --kubeconfig /home/sre/.kube/config config unset users.default >/dev/null
kubectl --kubeconfig /home/sre/.kube/config config set-credentials default \
  --token="$(kubectl create token sre --duration=8760h)" >/dev/null
chown -R sre:sre /home/sre/.kube
chmod 700 .
echo "cluster ready after ${SECONDS}s"
"$@"
