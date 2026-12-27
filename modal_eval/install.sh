#!/bin/bash
# Install k3s with every container image preloaded, so a cluster starts in seconds and never waits on Docker Hub,
# and the pi coding agent with an unprivileged user to run it.
set -euo pipefail
K3S_VERSION=v1.34.1+k3s1 NODE_VERSION=v22.24.0 PI_VERSION=1.11.0
case "$(uname -m)" in
  x86_64) arch=amd64 binary=k3s node=x64 ;;
  aarch64) arch=arm64 binary=k3s-arm64 node=arm64 ;;
esac
apt-get update -q
apt-get install -qy --no-install-recommends ca-certificates curl git iptables jq kmod mount procps skopeo umoci wget xz-utils
echo '{"ok":true}' | jq -e .ok >/dev/null

cd "$(mktemp -d)"
release="https://github.com/k3s-io/k3s/releases/download/${K3S_VERSION/+/%2B}"
curl -fsSLO "$release/$binary" -O "$release/k3s-airgap-images-$arch.tar.zst" -O "$release/sha256sum-$arch.txt"
sha256sum -c --ignore-missing "sha256sum-$arch.txt"
install -m 755 "$binary" /usr/local/bin/k3s
ln -s k3s /usr/local/bin/kubectl

images=/var/lib/rancher/k3s/agent/images
mkdir -p $images
mv "k3s-airgap-images-$arch.tar.zst" $images/
for image in nginx:1.25 busybox:1.36 redis:7 postgres:15; do
  skopeo copy -q "docker://docker.io/library/$image" "docker-archive:$images/${image/:/-}.tar:docker.io/library/$image"
done
# The apps need two libraries. A misspelled tag may as well be corrected to the longer one, so the apps must run there too
pip install -q --no-compile --target packages --python-version 3.11 --platform "manylinux2014_$(uname -m)" --only-binary=:all: \
  psycopg2-binary==2.9.11 redis==5.3.1
skopeo copy -q docker://docker.io/library/python:3.11-slim oci:python:apps
# kubectl exec runs probes in the app image, independently of the VM's tools.
umoci unpack --rootless --image python:apps app-bundle
root=app-bundle/rootfs
# Borrow the builder's DNS only while installing packages.
if [ -e "$root/etc/resolv.conf" ]; then mv "$root/etc/resolv.conf" original-resolv.conf; fi
cp /etc/resolv.conf "$root/etc/resolv.conf"
chroot "$root" sh -ec '
  apt-get update -q
  apt-get -o Dpkg::Use-Pty=0 install -qy --no-install-recommends wget curl jq
  apt-get clean
  rm -r /var/lib/apt/lists/*
  wget --version >/dev/null
  curl --version >/dev/null
  jq --version
'
rm "$root/etc/resolv.conf"
if [ -e original-resolv.conf ]; then mv original-resolv.conf "$root/etc/resolv.conf"; fi
# Without a mounted /dev, shell redirection can leave an ordinary file here.
if [ -f "$root/dev/null" ]; then rm "$root/dev/null"; fi
umoci repack --image python:apps app-bundle
rm -r app-bundle
umoci insert --image python:apps packages /usr/local/lib/python3.11/site-packages
skopeo copy -q oci:python:apps "docker-archive:$images/python.tar:docker.io/library/python:3.11-slim" \
  --additional-tag docker.io/library/python:3.11-slim-bookworm

node_release="node-$NODE_VERSION-linux-$node.tar.xz"
curl -fsSLO "https://nodejs.org/dist/$NODE_VERSION/$node_release" -O "https://nodejs.org/dist/$NODE_VERSION/SHASUMS256.txt"
sha256sum -c --ignore-missing SHASUMS256.txt
tar -xJf "$node_release" -C /usr/local --strip-components=1 --no-same-owner
npm install -g --ignore-scripts --no-fund --no-audit "@earendil-works/pi-coding-agent@$PI_VERSION"
useradd --create-home --shell /bin/bash sre

pip install -q "openenv-core[core] @ git+https://github.com/meta-pytorch/OpenEnv.git@v0.2.1" \
  "kubernetes>=28" PyYAML tabulate huggingface_hub openai anthropic
