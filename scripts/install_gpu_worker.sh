#!/usr/bin/env bash
set -euo pipefail

# GPU worker-node installer for an existing K3s control plane.
# Assumption: Ubuntu/Debian-family host. NVIDIA driver auto-install is Ubuntu-oriented.
# Run: sudo bash install_gpu_worker.sh <CONTROL_IP> <NODE_TOKEN> [NODE_NAME]

NVIDIA_CONTAINER_TOOLKIT_VERSION="${NVIDIA_CONTAINER_TOOLKIT_VERSION:-1.19.1-1}"
CONTROL_IP="${1:-}"
NODE_TOKEN="${2:-}"
NODE_NAME="${3:-$(hostname -s)}"

log() {
  printf '[%s] %s\n' "$(date -Is)" "$*"
}

fail() {
  log "ERROR: $*"
  exit 1
}

need_root() {
  [ "$(id -u)" -eq 0 ] || fail "run as root: sudo bash $0 <CONTROL_IP> <NODE_TOKEN> [NODE_NAME]"
}

usage() {
  cat <<USAGE
Usage:
  sudo bash $0 <CONTROL_IP> <NODE_TOKEN> [NODE_NAME]

Example:
  sudo bash $0 <CONTROL_IP> <NODE_TOKEN> simbay-gpu-worker-01
USAGE
}

run() {
  log "+ $*"
  "$@"
}

apt_install() {
  DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends "$@"
}

validate_args() {
  [ -n "$CONTROL_IP" ] || { usage; exit 2; }
  [ -n "$NODE_TOKEN" ] || { usage; exit 2; }
  log "Joining K3s control plane at $CONTROL_IP as node $NODE_NAME"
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
  log "Reboot this node, then rerun this same join command"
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

join_k3s_agent() {
  log "Installing K3s agent"

  if systemctl is-active --quiet k3s-agent 2>/dev/null; then
    log "K3s agent is already running"
  else
    curl -sfL https://get.k3s.io \
      | K3S_URL="https://$CONTROL_IP:6443" K3S_TOKEN="$NODE_TOKEN" K3S_NODE_NAME="$NODE_NAME" sh -
  fi

  log "Restarting K3s agent so it detects the NVIDIA runtime"
  run systemctl restart k3s-agent
}

verify_k3s_nvidia_runtime() {
  log "Checking K3s containerd config for NVIDIA runtime"
  if grep -q nvidia /var/lib/rancher/k3s/agent/etc/containerd/config.toml; then
    grep -n nvidia /var/lib/rancher/k3s/agent/etc/containerd/config.toml | head -20
  else
    fail "K3s agent did not detect NVIDIA runtime in containerd config"
  fi
}

print_summary() {
  cat <<SUMMARY

DONE
Worker node: $NODE_NAME
Control-plane API: https://$CONTROL_IP:6443

On the control node, validate with:
  sudo k3s kubectl get nodes -o wide
  sudo k3s kubectl describe node $NODE_NAME | grep -A6 'nvidia.com/gpu'
SUMMARY
}

main() {
  need_root
  validate_args
  install_base_packages
  ensure_nvidia_driver
  install_nvidia_container_toolkit
  join_k3s_agent
  verify_k3s_nvidia_runtime
  print_summary
}

main "$@"
