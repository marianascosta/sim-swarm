#!/usr/bin/env bash
set -euo pipefail

# GPU control-plane installer for a small on-prem K3s + NVIDIA + KubeRay cluster.
# Assumption: Ubuntu/Debian-family host. NVIDIA driver auto-install is Ubuntu-oriented.
# Run: sudo bash install_gpu_control.sh

NVIDIA_CONTAINER_TOOLKIT_VERSION="${NVIDIA_CONTAINER_TOOLKIT_VERSION:-1.19.1-1}"
NVIDIA_DEVICE_PLUGIN_VERSION="${NVIDIA_DEVICE_PLUGIN_VERSION:-v0.17.1}"
KUBERAY_VERSION="${KUBERAY_VERSION:-v1.6.0}"
CONTROL_IP="${CONTROL_IP:-$(hostname -I | awk '{print $1}') }"
CONTROL_IP="${CONTROL_IP//[[:space:]]/}"
NODE_NAME="${NODE_NAME:-$(hostname -s)}"

log() {
  printf '[%s] %s\n' "$(date -Is)" "$*"
}

fail() {
  log "ERROR: $*"
  exit 1
}

need_root() {
  [ "$(id -u)" -eq 0 ] || fail "run as root: sudo bash $0"
}

run() {
  log "+ $*"
  "$@"
}

apt_install() {
  DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends "$@"
}

install_base_packages() {
  log "Installing base packages"
  run apt-get update
  apt_install ca-certificates curl git gnupg2 lsb-release pciutils software-properties-common
}

ensure_nvidia_driver() {
  log "Checking NVIDIA GPU and driver"
  if ! lspci | grep -qi nvidia; then
    fail "no NVIDIA PCI device detected"
  fi

  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
    log "NVIDIA driver is working"
    nvidia-smi --query-gpu=name,driver_version --format=csv,noheader || true
    return
  fi

  log "NVIDIA driver is missing or not loaded; installing with ubuntu-drivers"
  apt_install ubuntu-drivers-common
  run ubuntu-drivers autoinstall

  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
    log "NVIDIA driver is working after installation"
    return
  fi

  log "NVIDIA driver was installed, but nvidia-smi is not ready yet"
  log "Reboot this node, then rerun this script"
  log "If Secure Boot is enabled, the NVIDIA kernel module may require MOK enrollment or Secure Boot disablement"
  exit 20
}

install_nvidia_container_toolkit() {
  log "Installing NVIDIA Container Toolkit"

  rm -f /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
  curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
    | gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg

  curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
    | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
    > /etc/apt/sources.list.d/nvidia-container-toolkit.list

  run apt-get update

  if apt-cache madison nvidia-container-toolkit | awk '{print $3}' | grep -qx "$NVIDIA_CONTAINER_TOOLKIT_VERSION"; then
    log "Installing pinned NVIDIA Container Toolkit version $NVIDIA_CONTAINER_TOOLKIT_VERSION"
    apt_install \
      nvidia-container-toolkit="$NVIDIA_CONTAINER_TOOLKIT_VERSION" \
      nvidia-container-toolkit-base="$NVIDIA_CONTAINER_TOOLKIT_VERSION" \
      libnvidia-container-tools="$NVIDIA_CONTAINER_TOOLKIT_VERSION" \
      libnvidia-container1="$NVIDIA_CONTAINER_TOOLKIT_VERSION"
  else
    log "Pinned toolkit version not found; installing repository default"
    apt_install nvidia-container-toolkit
  fi

  if command -v nvidia-container-runtime >/dev/null 2>&1; then
    log "nvidia-container-runtime found at $(command -v nvidia-container-runtime)"
  else
    log "nvidia-container-runtime not found; trying separate package"
    apt_install nvidia-container-runtime || true
  fi

  command -v nvidia-container-runtime >/dev/null 2>&1 \
    || fail "nvidia-container-runtime is not available in PATH"

  if command -v nvidia-ctk >/dev/null 2>&1; then
    log "Configuring containerd NVIDIA runtime drop-in"
    nvidia-ctk runtime configure --runtime=containerd || true
  fi
}

install_k3s_server() {
  log "Installing K3s server on control node $NODE_NAME with API IP $CONTROL_IP"

  if systemctl is-active --quiet k3s 2>/dev/null; then
    log "K3s server is already running"
  else
    curl -sfL https://get.k3s.io \
      | INSTALL_K3S_EXEC="server --write-kubeconfig-mode 644 --tls-san $CONTROL_IP --node-name $NODE_NAME" sh -
  fi

  log "Restarting K3s so it detects the NVIDIA runtime"
  run systemctl restart k3s

  log "Waiting for Kubernetes API"
  until k3s kubectl get nodes >/dev/null 2>&1; do sleep 3; done

  log "Waiting for node readiness"
  k3s kubectl wait node "$NODE_NAME" --for=condition=Ready --timeout=180s || true
}

verify_k3s_nvidia_runtime() {
  log "Checking K3s containerd config for NVIDIA runtime"
  if grep -q nvidia /var/lib/rancher/k3s/agent/etc/containerd/config.toml; then
    grep -n nvidia /var/lib/rancher/k3s/agent/etc/containerd/config.toml | head -20
  else
    fail "K3s did not detect NVIDIA runtime in containerd config"
  fi
}

install_nvidia_device_plugin() {
  log "Installing NVIDIA Kubernetes device plugin $NVIDIA_DEVICE_PLUGIN_VERSION"
  k3s kubectl apply -f "https://raw.githubusercontent.com/NVIDIA/k8s-device-plugin/$NVIDIA_DEVICE_PLUGIN_VERSION/deployments/static/nvidia-device-plugin.yml"

  log "Waiting for NVIDIA device plugin daemonset"
  k3s kubectl -n kube-system rollout status daemonset/nvidia-device-plugin-daemonset --timeout=180s || true
}

install_kuberay_operator() {
  log "Installing KubeRay operator $KUBERAY_VERSION"
  if k3s kubectl get deployment kuberay-operator >/dev/null 2>&1; then
    log "KubeRay operator already exists"
  else
    k3s kubectl create -k "github.com/ray-project/kuberay/ray-operator/config/default?ref=$KUBERAY_VERSION"
  fi

  log "Waiting for KubeRay operator"
  k3s kubectl rollout status deployment/kuberay-operator --timeout=180s || true
}

print_summary() {
  local token
  token="$(cat /var/lib/rancher/k3s/server/node-token)"

  log "Cluster nodes"
  k3s kubectl get nodes -o wide || true

  log "GPU capacity"
  k3s kubectl describe node "$NODE_NAME" | grep -A6 'Capacity:' || true
  k3s kubectl describe node "$NODE_NAME" | grep -A6 'Allocatable:' || true

  cat <<SUMMARY

DONE
Control-plane IP: $CONTROL_IP
Node token: $token

Join a new GPU worker with:
  sudo bash install_gpu_worker.sh $CONTROL_IP '$token' <unique-node-name>

Validate later with:
  sudo k3s kubectl get nodes -o wide
  sudo k3s kubectl describe node <node-name> | grep -A6 'nvidia.com/gpu'
SUMMARY
}

main() {
  need_root
  install_base_packages
  ensure_nvidia_driver
  install_nvidia_container_toolkit
  install_k3s_server
  verify_k3s_nvidia_runtime
  install_nvidia_device_plugin
  install_kuberay_operator
  print_summary
}

main "$@"
