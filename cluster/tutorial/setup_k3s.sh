#!/usr/bin/env bash
set -euo pipefail

echo "[1/8] System dependencies"
sudo apt-get update
sudo apt-get install -y curl ca-certificates gnupg2 jq

echo "[2/8] Install K3s"
if ! command -v k3s >/dev/null 2>&1; then
  curl -sfL https://get.k3s.io | sh -
fi

echo "[3/8] Configure kubectl"
mkdir -p ~/.kube
sudo cp /etc/rancher/k3s/k3s.yaml ~/.kube/config
sudo chown $USER:$USER ~/.kube/config
chmod 600 ~/.kube/config
export KUBECONFIG=~/.kube/config

echo "[4/8] Verify K3s"
sudo systemctl status k3s --no-pager || true
kubectl get nodes

echo "[5/8] NVIDIA Container Toolkit"
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | \
  sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg

curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

sudo apt-get update

sudo apt-get install -y nvidia-container-toolkit

echo "[6/8] Configure containerd for GPU runtime"
sudo nvidia-ctk runtime configure --runtime=containerd

sudo systemctl restart containerd
sudo systemctl restart k3s

echo "[7/8] Deploy NVIDIA device plugin"
kubectl apply -f https://raw.githubusercontent.com/NVIDIA/k8s-device-plugin/v0.17.1/deployments/static/nvidia-device-plugin.yml

echo "[8/8] GPU validation pods"
kubectl get pods -A | grep nvidia || true

echo "[9/9] GPU allocatable check (Kubernetes scheduling layer)"

GPU_ALLOCATABLE=$(kubectl get nodes -o jsonpath='{.items[*].status.allocatable.nvidia\.com/gpu}' 2>/dev/null || true)

echo "GPU allocatable per node: ${GPU_ALLOCATABLE:-NONE}"

if [ -z "$GPU_ALLOCATABLE" ]; then
  echo "[ERROR] No nvidia.com/gpu detected in Kubernetes node allocatable resources"
  echo "=> Device plugin or NVML integration is not working"
  exit 1
fi

echo "Done"