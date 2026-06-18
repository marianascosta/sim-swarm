#!/usr/bin/env bash
set -euo pipefail

echo "[1/10] System dependencies"
sudo apt-get update
sudo apt-get install -y curl ca-certificates gnupg2 jq

echo "[2/10] Install K3s"
if ! command -v k3s >/dev/null 2>&1; then
  curl -sfL https://get.k3s.io | \
    INSTALL_K3S_EXEC="--write-kubeconfig-mode 644" \
    sh -
fi

echo "[3/10] Configure kubectl"
mkdir -p ~/.kube
sudo cp /etc/rancher/k3s/k3s.yaml ~/.kube/config
sudo chown "$(id -u)":"$(id -g)" ~/.kube/config
chmod 600 ~/.kube/config
export KUBECONFIG=~/.kube/config

echo "[4/10] Verify cluster"
kubectl get nodes -o wide

echo "[5/10] Validate NVIDIA driver"
command -v nvidia-smi >/dev/null 2>&1 || {
  echo "[ERROR] nvidia-smi missing"
  exit 1
}
nvidia-smi >/dev/null || {
  echo "[ERROR] NVML not functional"
  exit 1
}

echo "[6/10] Install NVIDIA Container Toolkit"
sudo apt-get update
sudo apt-get install -y --no-install-recommends \
  nvidia-container-toolkit \
  libnvidia-container-tools \
  libnvidia-container1

echo "[6.1/10] Configure containerd runtime (K3s)"
CONTAINERD_CONFIG="/var/lib/rancher/k3s/agent/etc/containerd/config.toml"

sudo mkdir -p "$(dirname "$CONTAINERD_CONFIG")"

sudo nvidia-ctk runtime configure \
  --runtime=containerd \
  --config="$CONTAINERD_CONFIG" \
  --set-as-default

echo "[6.2/10] Enable CDI + envvar strategy (GPU injection)"
if grep -q "device_list_strategy" "$CONTAINERD_CONFIG"; then
  sudo sed -i 's/device_list_strategy.*/device_list_strategy = ["envvar","cdi"]/' "$CONTAINERD_CONFIG" || true
fi

echo "[7/10] Restart K3s for runtime changes"
sudo systemctl restart k3s
sleep 10

echo "[8/10] Install Helm (if missing)"
if ! command -v helm >/dev/null 2>&1; then
  curl -fsSL https://raw.githubusercontent.com/helm/helm/main/scripts/get-helm-3 | bash
fi

echo "[9/10] Install NVIDIA device plugin (clean reinstall)"

kubectl delete ds -A -l app=nvidia-device-plugin --ignore-not-found || true
kubectl delete ds -A -l name=nvidia-device-plugin --ignore-not-found || true

kubectl apply -f \
https://raw.githubusercontent.com/NVIDIA/k8s-device-plugin/v0.17.1/deployments/static/nvidia-device-plugin.yml

echo "[9.1/10] Wait for device plugin readiness"
kubectl wait --for=condition=ready pod -n kube-system \
  -l name=nvidia-device-plugin-ds --timeout=180s || true

echo "[10/10] Validate GPU registration"

GPU_ALLOCATABLE=$(kubectl get nodes -o jsonpath='{.items[*].status.allocatable.nvidia\.com/gpu}' 2>/dev/null || true)

echo "GPU allocatable: ${GPU_ALLOCATABLE:-NONE}"

if [ -z "${GPU_ALLOCATABLE:-}" ]; then
  echo "[ERROR] GPU not registered in Kubernetes"
  echo "Debug device plugin logs:"
  kubectl -n kube-system logs -l name=nvidia-device-plugin-ds --tail=200 || true
  exit 1
fi

echo "[11/10] End-to-end GPU runtime validation"

kubectl run gpu-test --rm -it --restart=Never \
  --image=nvidia/cuda:12.4.1-runtime-ubuntu22.04 \
  --limits="nvidia.com/gpu=1" \
  -- bash -lc "nvidia-smi"

echo "[OK] GPU stack fully operational"