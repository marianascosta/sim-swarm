#!/usr/bin/env bash
set -euo pipefail

echo "[1/10] Install K3s"
if ! command -v k3s >/dev/null 2>&1; then
  curl -sfL https://get.k3s.io | sh -
fi

echo "[2/10] Check K3s"
sudo systemctl status k3s --no-pager || true

echo "[3/10] Fix kubectl context"
mkdir -p ~/.kube
sudo cp /etc/rancher/k3s/k3s.yaml ~/.kube/config
sudo chown "$USER:$USER" ~/.kube/config
chmod 600 ~/.kube/config
export KUBECONFIG=~/.kube/config

kubectl get nodes -o wide

echo "[4/10] System dependencies"
sudo apt-get update
sudo apt-get install -y ca-certificates curl gnupg2

echo "[5/10] NVIDIA repo + toolkit"

sudo rm -f /etc/apt/sources.list.d/nvidia-container-toolkit.list || true
sudo mkdir -p /usr/share/keyrings

curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | \
  sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg

curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null

sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit

echo "[6/10] Configure containerd for K3s GPU"
if [ -f /var/lib/rancher/k3s/agent/etc/containerd/config.toml ]; then
  sudo nvidia-ctk runtime configure --runtime=containerd \
    --config=/var/lib/rancher/k3s/agent/etc/containerd/config.toml
fi

sudo systemctl restart k3s

echo "[7/10] Verify GPU driver"
command -v nvidia-smi >/dev/null || { echo "missing nvidia-smi"; exit 1; }
nvidia-smi >/dev/null || { echo "NVML broken"; exit 1; }

echo "[8/10] Install NVIDIA device plugin"
kubectl apply -f https://raw.githubusercontent.com/NVIDIA/k8s-device-plugin/v0.17.1/deployments/static/nvidia-device-plugin.yml

echo "[8.1] Wait for device plugin pods"

kubectl -n kube-system rollout status daemonset/nvidia-device-plugin-daemonset --timeout=180s || true

echo "[8.2] Wait for at least 1 running pod"

for i in {1..30}; do
  READY=$(kubectl -n kube-system get pods | grep nvidia-device-plugin | grep "1/1" || true)
  if [ -n "$READY" ]; then
    echo "Device plugin ready"
    break
  fi
  sleep 2
done

echo "[9/10] Verify GPU registration"

for i in {1..30}; do
  GPU=$(kubectl get nodes -o jsonpath='{.items[*].status.allocatable.nvidia\.com/gpu}' 2>/dev/null || true)

  if [ -n "$GPU" ]; then
    echo "GPU allocatable: $GPU"
    break
  fi

  echo "waiting for GPU registration..."
  sleep 2
done

if [ -z "${GPU:-}" ]; then
  echo "[ERROR] GPU still not registered"

  kubectl -n kube-system get pods | grep nvidia || true
  kubectl -n kube-system describe ds nvidia-device-plugin-daemonset || true
  kubectl -n kube-system logs -l app=nvidia-device-plugin --tail=100 || true

  exit 1
fi