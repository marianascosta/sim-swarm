# Simbay Cluster Runbook

This runbook covers the current two-node setup:

- Local node: k3s server / Kubernetes control plane / Ray head.
- Remote node: k3s agent / GPU worker.
- Current local head IP: `10.10.6.44`.
- Current remote worker IP: `10.10.0.107`.
- Current remote worker hostname: `pc1-llab`.

## Security Rule

Do not grant broad passwordless sudo:

```text
simbay ALL=(ALL) NOPASSWD:ALL
```

That gives the SSH user unrestricted root access without a password.

Preferred default:

- Keep sudo interactive.
- Run privileged setup manually on each node.
- Use automation only for non-privileged checks and Kubernetes operations.

If noninteractive automation is required, use a tightly scoped sudoers rule for only the exact k3s commands needed by the workflow.

## Configure `cluster.env`

Create the local cluster config:

```bash
cp cluster.env.example cluster.env
```

Set:

```bash
HEAD_IP="10.10.6.44"
WORKER_IPS="10.10.0.107"
SSH_USER=simbay
SSH_KEY_PATH=~/.ssh/id_ed25519
RAY_PORT=6379
```

Use an address from `hostname -I` for `HEAD_IP`. Do not use `127.0.0.1`, because the remote worker must reach the k3s API server through this address.

## SSH Setup

Ensure the local SSH key exists:

```bash
test -f ~/.ssh/id_ed25519 || ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519
```

Install the public key on the remote worker:

```bash
ssh-copy-id -i ~/.ssh/id_ed25519.pub simbay@10.10.0.107
```

Verify noninteractive SSH:

```bash
ssh -i ~/.ssh/id_ed25519 -o BatchMode=yes simbay@10.10.0.107 true
```

Verify repo preflight SSH checks:

```bash
make preflight-ping
```

Expected:

```text
[preflight-ping] 2 node(s)
  10.10.6.44       head     icmp=PASS  ssh=PASS
  10.10.0.107      worker   icmp=PASS  ssh=PASS
[preflight-ping] all nodes reachable
```

## Full Setup From Zero

1. Configure `cluster.env`.

```bash
cp cluster.env.example cluster.env
```

2. Verify both nodes are reachable.

```bash
make preflight-ping
```

3. Run base setup on the local head.

```bash
sudo bash scripts/setup_ubuntu_node.sh
```

4. Copy the setup script to the remote worker.

```bash
scp scripts/setup_ubuntu_node.sh simbay@10.10.0.107:/tmp/setup_ubuntu_node.sh
```

5. Run base setup on the remote worker from an interactive SSH session.

```bash
ssh simbay@10.10.0.107
sudo bash /tmp/setup_ubuntu_node.sh
exit
```

7. Verify SSH again.

```bash
make preflight-ping
```

8. Start or refresh k3s on the local head.

```bash
bash scripts/k3s_server_up.sh
```

This creates:

- `scripts/.cluster_secrets/node_token`
- `scripts/.cluster_secrets/kubeconfig`

9. Export kubeconfig for local `kubectl` commands.

```bash
export KUBECONFIG="$PWD/scripts/.cluster_secrets/kubeconfig"
```

10. If the remote worker has an old or stale k3s agent, remove it interactively.

```bash
ssh simbay@10.10.0.107
sudo /usr/local/bin/k3s-agent-uninstall.sh
exit
```

11. Join the remote worker manually when interactive sudo is required.

```bash
TOKEN="$(cat scripts/.cluster_secrets/node_token)"
printf '%s\n' "$TOKEN"
ssh simbay@10.10.0.107
curl -sfL https://get.k3s.io | sudo K3S_URL="https://10.10.6.44:6443" K3S_TOKEN="$TOKEN" INSTALL_K3S_EXEC="agent --node-external-ip=10.10.0.107" sh -
exit
```

Replace `<paste-token-here>` with the token printed locally.

12. Verify both Kubernetes nodes are registered.

```bash
kubectl get nodes -o wide
```

Expected:

- `lxviral2` is `Ready`.
- `pc1-llab` is `Ready`.

13. Label GPU nodes.

```bash
bash scripts/k3s_agents_join.sh
```

This script reads each node GPU model with `nvidia-smi`, maps it to a stable `gpu-type` label, and labels the registered Kubernetes node.

14. Verify labels.

```bash
kubectl get nodes -L gpu-type
```

Expected:

- `lxviral2` has `gpu-type=rtx5070` if the local RTX 5070 Ti is present.
- `pc1-llab` has `gpu-type=rtx4090`.

## Automated `cluster-up`

The full automated flow is:

```bash
make cluster-up
```

It runs:

```bash
bash scripts/preflight_ping.sh
bash scripts/k3s_server_up.sh
bash scripts/k3s_agents_join.sh
```

Use this only when the remote worker is already prepared for the required privileged commands. If the worker needs a sudo password, use the manual setup and manual join steps above.

## Optional Scoped Sudo For Automation

Only use this if noninteractive `make cluster-up` must install or restart `k3s-agent` remotely.

Create a sudoers file on the remote worker:

```bash
ssh simbay@10.10.0.107
sudo visudo -f /etc/sudoers.d/simbay-k3s
```

Example scoped rule:

```text
Cmnd_Alias SIMBAY_K3S = /usr/bin/env K3S_URL=* K3S_TOKEN=* INSTALL_K3S_EXEC=* /bin/sh *, /bin/systemctl enable --now k3s-agent, /usr/bin/systemctl enable --now k3s-agent, /usr/local/bin/k3s-agent-uninstall.sh
simbay ALL=(root) NOPASSWD: SIMBAY_K3S
```

Inspect allowed commands without starting or changing services:

```bash
ssh simbay@10.10.0.107 'sudo -n -l'
```

## NVIDIA Device Plugin

Install this after both nodes are registered and before scheduling GPU workloads.

Install or refresh the NVIDIA Kubernetes device plugin:

```bash
helm repo add nvdp https://nvidia.github.io/k8s-device-plugin
helm repo update
helm upgrade -i nvdp nvdp/nvidia-device-plugin \
  --namespace nvidia-device-plugin \
  --create-namespace \
  --version 0.17.1 \
  --set gfd.enabled=true \
  --set runtimeClassName=nvidia
```

If GPU resources still do not appear, ensure the NVIDIA runtime is configured on the GPU worker:

```bash
ssh simbay@10.10.0.107
sudo nvidia-ctk runtime configure --runtime=containerd
sudo systemctl restart k3s-agent
exit
```

Verify GPU resources:

```bash
kubectl get runtimeclass
kubectl get nodes -o jsonpath='{range .items[*]}{.metadata.name}{"\tallocatable gpu="}{.status.allocatable.nvidia\.com/gpu}{"\n"}{end}'
kubectl get pods -n nvidia-device-plugin -o wide
```

Expected:

- `nvdp-nvidia-device-plugin-*` pods are `Running`.
- `pc1-llab` reports `allocatable gpu=1`.
- If the local head has a GPU, `lxviral2` also reports `allocatable gpu=1`.

If `kubectl get runtimeclass` shows `nvidia` but `kubectl get pods -n nvidia-device-plugin` says `No resources found`, the runtime exists but the Kubernetes device plugin is not installed. Run the Helm install above.

## KubeRay Operator

Install this before applying `raycluster.yaml`. Without it, Kubernetes does not know the `RayCluster` custom resource and `kubectl apply` fails with:

```text
the server could not find the requested resource (post rayclusters.ray.io)
```

Install or refresh the KubeRay operator:

```bash
helm repo add kuberay https://ray-project.github.io/kuberay-helm/
helm repo update
helm upgrade --install kuberay-operator kuberay/kuberay-operator \
  --namespace kuberay-system \
  --create-namespace
```

Wait for the operator and CRD:

```bash
kubectl wait --namespace kuberay-system --for=condition=Available deployment/kuberay-operator --timeout=180s
kubectl wait --for=condition=Established crd/rayclusters.ray.io --timeout=180s
```

Verify:

```bash
kubectl get crd rayclusters.ray.io
kubectl get pods -n kuberay-system
```

## Render And Apply RayCluster

Render the RayCluster manifest:

```bash
make render
```

Create the namespace and apply the manifest:

```bash
kubectl create namespace simbay-test --dry-run=client -o yaml | kubectl apply -f -
kubectl apply -n simbay-test -f raycluster.yaml
# kubectl delete -n simbay-test -f raycluster.yaml
```

Check cluster state:

```bash
kubectl get rayclusters -n simbay-test
kubectl get pods -n simbay-test -o wide
```

Debug a worker pod:

```bash
kubectl describe pod -n simbay-test -l ray.io/node-type=worker
```

KubeRay does not reliably roll all changes into an existing cluster. If the image or pod spec changes, delete and reapply:

```bash
kubectl delete -n simbay-test -f raycluster.yaml
kubectl apply -n simbay-test -f raycluster.yaml
```

## Build And Publish Images

Build Ray images:

```bash
docker build -t marianascosta/simbay-ray:2.55.0 .
docker image push marianascosta/simbay-ray:2.55.0
```

The image copies `main.py`, `src/`, `app/`, and `assets/` into `/serve_app`, then installs the local package with `pip install --no-deps -e '.[ray]'`. The Ray job therefore uses the code baked into the image.

For local kind-only testing:

```bash
kind load docker-image simbay:ray-head
```

Docker on the host is not the same as Docker inside a kind node, so kind images must be loaded explicitly.

Build, push, and apply the RayCluster in one step:

```bash
make bootstrap
```

The Makefile Kubernetes targets use `scripts/.cluster_secrets/kubeconfig` through `KUBECONFIG_FILE`, so they do not depend on the default `kubectl` context.

## Submit Ray Jobs

Use the generated kubeconfig before running `kubectl port-forward`:

```bash
export KUBECONFIG="$PWD/scripts/.cluster_secrets/kubeconfig"
```

Port-forward the Ray dashboard and Ray client ports:

```bash
kubectl port-forward -n simbay-test svc/simbay-cluster-head-svc 8265:8265 >/dev/null 2>&1 &
kubectl port-forward -n simbay-test svc/simbay-cluster-head-svc 10001:10001 >/dev/null 2>&1 &
```

Submit through the Makefile:

```bash
make run-ray
```

Or submit directly:

```bash
ray job submit \
  --address http://localhost:8265 \
  --working-dir . \
  --runtime-env-json '{
    "env_vars": {
      "SB_EXECUTION_BACKEND": "ray",
      "SB_N_SHARDS": "2",
      "SIMBAY_N_PARTICLES": "100",
      "PYTHONPATH": "src:/serve_app:/serve_app/src"
    }
  }' \
  -- python main.py
```

## Useful Debug Commands

Current nodes:

```bash
kubectl get nodes -o wide
kubectl get nodes -L gpu-type
```

Ray resources:

```bash
kubectl get rayclusters -n simbay-test
kubectl get pods -n simbay-test -o wide
```

Head pod:

```bash
kubectl get pods -n simbay-test --selector=ray.io/node-type=head
kubectl logs -n simbay-test -l ray.io/node-type=head
```

Worker pod:

```bash
kubectl describe pod -n simbay-test -l ray.io/node-type=worker
kubectl logs -n simbay-test -l ray.io/node-type=worker
```

List outputs from the Ray head pod:

```bash
HEAD_POD="$(kubectl get pods -n simbay-test --selector=ray.io/node-type=head -o custom-columns=POD:metadata.name --no-headers | head -n 1)"
kubectl exec -n simbay-test "$HEAD_POD" -- ls -t /serve_app/outputs/
```

## Common Failures

### `ssh=FAIL`

Check the configured SSH user and key:

```bash
grep -E '^(SSH_USER|SSH_KEY_PATH|HEAD_IP|WORKER_IPS)=' cluster.env
ssh -i ~/.ssh/id_ed25519 -o BatchMode=yes simbay@10.10.0.107 true
```

### `sudo: a terminal is required`

The remote worker needs privileged actions, but the SSH session is noninteractive.

Use the manual setup and manual join steps, or configure a tightly scoped sudoers rule for the required k3s commands.

### `nodes "pc1-llab" not found`

The remote `k3s-agent` is installed or running, but it is not registered in the current cluster.

Check registered nodes:

```bash
kubectl get nodes -o wide
```

Reset and rejoin the worker:

```bash
ssh simbay@10.10.0.107
sudo /usr/local/bin/k3s-agent-uninstall.sh
exit
```

Then repeat the manual worker join.

### Worker pod stuck `Pending` with `Insufficient nvidia.com/gpu`

Check whether Kubernetes sees GPU capacity:

```bash
kubectl get nodes -o jsonpath='{range .items[*]}{.metadata.name}{"\tallocatable gpu="}{.status.allocatable.nvidia\.com/gpu}{"\n"}{end}'
```

If the GPU node has `nvidia-smi` but Kubernetes has no GPU capacity, refresh the NVIDIA device plugin:

```bash
helm repo add nvdp https://nvidia.github.io/k8s-device-plugin
helm repo update
helm upgrade -i nvdp nvdp/nvidia-device-plugin \
  --namespace nvidia-device-plugin \
  --create-namespace \
  --version 0.17.1 \
  --set gfd.enabled=true \
  --set runtimeClassName=nvidia
```

Then restart the worker agent if needed:

```bash
ssh simbay@10.10.0.107
sudo nvidia-ctk runtime configure --runtime=containerd
sudo systemctl restart k3s-agent
exit
```

### `No resources found in nvidia-device-plugin namespace`

The NVIDIA runtime class exists, but the NVIDIA Kubernetes device plugin is not installed in this cluster.

Install it:

```bash
helm repo add nvdp https://nvidia.github.io/k8s-device-plugin
helm repo update
helm upgrade -i nvdp nvdp/nvidia-device-plugin \
  --namespace nvidia-device-plugin \
  --create-namespace \
  --version 0.17.1 \
  --set gfd.enabled=true \
  --set runtimeClassName=nvidia
```

Then verify:

```bash
kubectl get pods -n nvidia-device-plugin -o wide
kubectl get nodes -o jsonpath='{range .items[*]}{.metadata.name}{"\tallocatable gpu="}{.status.allocatable.nvidia\.com/gpu}{"\n"}{end}'
```

### `post rayclusters.ray.io`

The KubeRay operator and CRDs are not installed.

Install them:

```bash
helm repo add kuberay https://ray-project.github.io/kuberay-helm/
helm repo update
helm upgrade --install kuberay-operator kuberay/kuberay-operator \
  --namespace kuberay-system \
  --create-namespace
kubectl wait --namespace kuberay-system --for=condition=Available deployment/kuberay-operator --timeout=180s
kubectl wait --for=condition=Established crd/rayclusters.ray.io --timeout=180s
```

### `tls: failed to verify certificate`

`kubectl` is using a stale or wrong kubeconfig. Use the kubeconfig generated by `scripts/k3s_server_up.sh`:

```bash
export KUBECONFIG="$PWD/scripts/.cluster_secrets/kubeconfig"
kubectl get nodes -o wide
```

Then retry the command, for example:

```bash
kubectl port-forward -n simbay-test svc/simbay-cluster-head-svc 8265:8265
```

For Make targets, use the default `KUBECONFIG_FILE=scripts/.cluster_secrets/kubeconfig` or override it explicitly:

```bash
make bootstrap KUBECONFIG_FILE=scripts/.cluster_secrets/kubeconfig
```

### `ModuleNotFoundError: No module named 'simbay'`

The Ray image does not contain or has not installed the local `simbay` package. Rebuild and push the image, then recreate the RayCluster so pods pull the updated image:

```bash
make bootstrap
kubectl delete -n simbay-test -f raycluster.yaml
kubectl apply -n simbay-test -f raycluster.yaml
```

The Dockerfile should copy `src/` and run `pip install --no-deps -e '.[ray]'`.

## Teardown

Delete the RayCluster:

```bash
kubectl delete -n simbay-test -f raycluster.yaml
```

Stop the k3s cluster:

```bash
make cluster-down
```

Manual worker uninstall:

```bash
ssh simbay@10.10.0.107
sudo /usr/local/bin/k3s-agent-uninstall.sh
exit
```

Manual local head uninstall:

```bash
sudo /usr/local/bin/k3s-uninstall.sh
```
