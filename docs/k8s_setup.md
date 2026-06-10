# Setting Up an On-Premise Ray Cluster with GPU Support

_Last reviewed: 2026-06-10_

This guide describes how to configure an on-premise Ray cluster on bare-metal or laboratory machines using k3s, the NVIDIA Container Toolkit, the NVIDIA Kubernetes device plugin, and KubeRay.

It is written for a small GPU cluster where one machine acts as the Kubernetes control-plane node and one or more machines act as GPU worker nodes. The target workload is distributed simulation or inference work, where Ray worker pods must be able to reserve and use physical NVIDIA GPUs.

## Source Documentation

This guide is based on the following upstream documentation:

- k3s Quick Start: https://docs.k3s.io/quick-start
- k3s NVIDIA Container Runtime: https://docs.k3s.io/advanced#nvidia-container-runtime
- NVIDIA Container Toolkit installation guide: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html
- NVIDIA Kubernetes device plugin: https://github.com/NVIDIA/k8s-device-plugin
- KubeRay RayCluster quickstart: https://docs.ray.io/en/latest/cluster/kubernetes/getting-started/raycluster-quick-start.html

## Table of Contents

1. [Prerequisites](#prerequisites)
2. [Why k3s Instead of kind?](#why-k3s-instead-of-kind)
3. [Architecture Overview](#architecture-overview)
4. [Step 1 — Create the k3s Control Plane](#step-1--create-the-k3s-control-plane)
5. [Step 2 — Prepare GPU Worker Nodes](#step-2--prepare-gpu-worker-nodes)
6. [Step 3 — Join Worker Nodes to the Cluster](#step-3--join-worker-nodes-to-the-cluster)
7. [Step 4 — Install the NVIDIA Kubernetes Device Plugin](#step-4--install-the-nvidia-kubernetes-device-plugin)
8. [Step 5 — Validate GPU Scheduling](#step-5--validate-gpu-scheduling)
9. [Step 6 — Install the KubeRay Operator](#step-6--install-the-kuberay-operator)
10. [Step 7 — Deploy the Ray Cluster](#step-7--deploy-the-ray-cluster)
11. [Step 8 — Access the Ray Dashboard and Submit a Test Job](#step-8--access-the-ray-dashboard-and-submit-a-test-job)
12. [Operational Notes](#operational-notes)
13. [Troubleshooting](#troubleshooting)

---

## Prerequisites

Before starting, verify the following on the machines that will be part of the cluster:

- Ubuntu or another Debian-derived Linux distribution, because the commands below use `apt`.
- Root or `sudo` access on every node.
- Network connectivity between all machines.
- Unique hostnames for every machine. If two machines share a hostname, set `K3S_NODE_NAME` when joining workers.
- NVIDIA drivers installed on every GPU node.
- `nvidia-smi` works on every GPU node before Kubernetes is installed or before a worker is joined.
- `curl`, `gnupg2`, and `ca-certificates` are available.
- Helm 3 is installed on the machine used to manage the cluster.

Install Helm if needed:

```bash
curl https://raw.githubusercontent.com/helm/helm/main/scripts/get-helm-3 | bash
```

Verify the GPU driver on each GPU node:

```bash
nvidia-smi
```

If `nvidia-smi` fails, fix the host driver installation before continuing. Kubernetes cannot expose a GPU that the host operating system cannot use.

---

## Why k3s Instead of kind?

For this deployment, k3s is a better fit than kind because the target environment is real on-premise hardware, not a single-machine development cluster.

| Feature | k3s | kind |
|---|---|---|
| Primary use case | Lightweight production Kubernetes | Local development and CI |
| Node model | Real machines or VMs | Kubernetes nodes simulated as Docker containers |
| Multi-node cluster | Real multi-node operation | Simulated on one host |
| GPU workloads | Suitable for real GPU scheduling | Awkward and fragile for physical GPU passthrough |
| Persistence | Designed to survive reboots | Usually recreated for tests |
| Runtime | Uses containerd by default | Runs through Docker |

Use k3s here because the Ray cluster needs to schedule pods on real GPU nodes, persist across machine reboots, and expose GPUs through the Kubernetes scheduler.

---

## Architecture Overview

```text
┌──────────────────────────────────────────────────────────────┐
│                    On-Premise GPU Cluster                    │
│                                                              │
│  ┌────────────────────────┐   ┌────────────────────────────┐  │
│  │ Control-plane node     │   │ GPU worker node(s)         │  │
│  │ k3s server             │   │ k3s agent                  │  │
│  │                        │   │                            │  │
│  │ - Kubernetes API       │   │ - NVIDIA driver            │  │
│  │ - Scheduler            │   │ - NVIDIA Container Runtime │  │
│  │ - KubeRay operator     │   │ - NVIDIA device plugin     │  │
│  │ - Ray head pod         │   │ - Ray worker pods          │  │
│  └────────────────────────┘   └────────────────────────────┘  │
└──────────────────────────────────────────────────────────────┘
```

The control-plane node runs the Kubernetes API server and manages cluster state. GPU worker nodes run the simulation or inference workloads. KubeRay manages the Ray head and worker pods as Kubernetes resources.

The important GPU invariant is:

```text
Host NVIDIA driver
        ↓
NVIDIA Container Runtime visible to k3s/containerd
        ↓
NVIDIA device plugin advertises nvidia.com/gpu
        ↓
Ray worker pod requests nvidia.com/gpu and uses runtimeClassName: nvidia
        ↓
Ray sees GPU resources inside the worker container
```

If any layer is missing, Ray may start successfully while GPU workloads still fail.

---

## Step 1 — Create the k3s Control Plane

Run this on the control-plane machine:

```bash
curl -sfL https://get.k3s.io | sh -
```

This installs k3s as a system service. The upstream k3s quick-start documents this installation method here:

https://docs.k3s.io/quick-start

Verify the control-plane node:

```bash
sudo k3s kubectl get nodes
```

Expected output shape:

```text
NAME        STATUS   ROLES                  AGE   VERSION
my-server   Ready    control-plane,master   30s   v1.x.x+k3s1
```

### Configure kubectl for the current user

k3s writes its kubeconfig file to:

```text
/etc/rancher/k3s/k3s.yaml
```

Copy it to the current user's Kubernetes configuration:

```bash
mkdir -p ~/.kube
sudo cp /etc/rancher/k3s/k3s.yaml ~/.kube/config
sudo chown $USER:$USER ~/.kube/config
```

Test access:

```bash
kubectl get nodes
```

### Retrieve the worker join token

Worker nodes need the k3s server URL and the node token.

On the control-plane node:

```bash
sudo cat /var/lib/rancher/k3s/server/node-token
```

Store this value as `NODE_TOKEN`. Treat it as a secret because it allows nodes to join the cluster.

Get the control-plane IP address:

```bash
hostname -I | awk '{print $1}'
```

Store this value as `SERVER_IP`.

---

## Step 2 — Prepare GPU Worker Nodes

Run this section on every node that will execute GPU workloads.

The most important point is that NVIDIA support is a node-level prerequisite. The NVIDIA runtime must be installed and visible to k3s before GPU pods can run correctly. If k3s is already installed on the node, restart `k3s-agent` after the runtime is installed.

### 2.1 Verify host GPU access

```bash
nvidia-smi
```

This must work before installing the Kubernetes GPU components.

### 2.2 Install NVIDIA Container Toolkit dependencies

```bash
sudo apt-get update && sudo apt-get install -y --no-install-recommends \
  ca-certificates \
  curl \
  gnupg2
```

### 2.3 Add the NVIDIA Container Toolkit repository

```bash
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg

curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

sudo apt-get update
```

These commands follow NVIDIA's current Container Toolkit installation guide:

https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html

### 2.4 Install the NVIDIA Container Toolkit

For reproducibility, pin the toolkit version used in the NVIDIA documentation:

```bash
export NVIDIA_CONTAINER_TOOLKIT_VERSION=1.19.1-1

sudo apt-get install -y \
  nvidia-container-toolkit=${NVIDIA_CONTAINER_TOOLKIT_VERSION} \
  nvidia-container-toolkit-base=${NVIDIA_CONTAINER_TOOLKIT_VERSION} \
  libnvidia-container-tools=${NVIDIA_CONTAINER_TOOLKIT_VERSION} \
  libnvidia-container1=${NVIDIA_CONTAINER_TOOLKIT_VERSION}
```

Check that the NVIDIA runtime executable exists:

```bash
command -v nvidia-container-runtime
```

If this command returns nothing, install the runtime package from the NVIDIA repository:

```bash
sudo apt-get install -y nvidia-container-runtime
```

The k3s NVIDIA runtime documentation explicitly states that NVIDIA GPUs require the NVIDIA Container Runtime in order to schedule and run accelerated workloads in pods:

https://docs.k3s.io/advanced#nvidia-container-runtime

### 2.5 Configure containerd for NVIDIA containers

k3s uses containerd by default. Configure the NVIDIA runtime for containerd:

```bash
sudo nvidia-ctk runtime configure --runtime=containerd
```

NVIDIA's documentation states that this command configures containerd by creating an NVIDIA drop-in configuration and updating the containerd imports configuration.

For a normal k3s worker node, restart the k3s agent so k3s regenerates and reloads its containerd configuration:

```bash
sudo systemctl restart k3s-agent
```

If k3s has not been installed yet on this worker, run the join command in the next section instead. The runtime will be detected when k3s starts.

If the machine also has a standalone `containerd` service, restart it as well:

```bash
sudo systemctl restart containerd
```

In a standard k3s installation, the critical restart is `k3s-agent`, because k3s manages its own containerd instance.

### 2.6 Optional driver-branch-specific packages

The k3s documentation gives the following example package set:

```bash
sudo apt-get install -y nvidia-container-runtime cuda-drivers-fabricmanager-515 nvidia-headless-515-server
```

Do not copy the `515` package branch blindly. Use driver, CUDA, and Fabric Manager packages that match the GPU model and the driver branch installed on the host. Fabric Manager is only required for specific NVIDIA datacenter configurations, such as systems that need NVSwitch support.

The invariant is not the exact `515` package version. The invariant is that the host driver works, the NVIDIA container runtime exists, and k3s detects the runtime.

---

## Step 3 — Join Worker Nodes to the Cluster

Run this on each worker node after completing the GPU preparation steps above.

Replace the placeholders:

- `<SERVER_IP>` with the control-plane IP address.
- `<NODE_TOKEN>` with the value from `/var/lib/rancher/k3s/server/node-token`.
- `<UNIQUE_WORKER_NAME>` with a stable unique node name.

```bash
curl -sfL https://get.k3s.io | \
  K3S_URL=https://<SERVER_IP>:6443 \
  K3S_TOKEN=<NODE_TOKEN> \
  K3S_NODE_NAME=<UNIQUE_WORKER_NAME> \
  sh -
```

The k3s quick-start explains that setting `K3S_URL` causes the installer to configure the machine as an agent instead of a server:

https://docs.k3s.io/quick-start

After the worker joins, verify it from the control-plane node:

```bash
kubectl get nodes -o wide
```

Expected output shape:

```text
NAME              STATUS   ROLES                  AGE   VERSION        INTERNAL-IP
control-plane     Ready    control-plane,master   10m   v1.x.x+k3s1    10.10.0.10
gpu-worker-01     Ready    <none>                 2m    v1.x.x+k3s1    10.10.0.11
```

### 3.1 Verify that k3s detected the NVIDIA runtime

On each GPU node:

```bash
grep -n "nvidia" /var/lib/rancher/k3s/agent/etc/containerd/config.toml
```

If the command returns no output, k3s did not detect the NVIDIA runtime. Check the runtime path:

```bash
command -v nvidia-container-runtime
```

Then restart the agent:

```bash
sudo systemctl restart k3s-agent
```

Run the grep command again.

---

## Step 4 — Install the NVIDIA Kubernetes Device Plugin

The NVIDIA Container Runtime allows containerd to start GPU-enabled containers. Kubernetes also needs a device plugin so the scheduler can see GPUs as allocatable resources.

The NVIDIA device plugin exposes GPUs to Kubernetes using the extended resource name:

```text
nvidia.com/gpu
```

Install the plugin with Helm:

```bash
helm repo add nvdp https://nvidia.github.io/k8s-device-plugin
helm repo update

helm upgrade -i nvdp nvdp/nvidia-device-plugin \
  --namespace nvidia-device-plugin \
  --create-namespace \
  --version 0.17.1
```

Verify the plugin pod:

```bash
kubectl get pods -n nvidia-device-plugin
```

Expected output shape:

```text
NAME                                      READY   STATUS    RESTARTS   AGE
nvdp-nvidia-device-plugin-xxxxx          1/1     Running   0          30s
```

Check the plugin logs if needed:

```bash
kubectl logs -n nvidia-device-plugin daemonset/nvdp-nvidia-device-plugin
```

---

## Step 5 — Validate GPU Scheduling

### 5.1 Check GPU capacity on Kubernetes nodes

From the control-plane node:

```bash
kubectl describe node <gpu-worker-node-name> | grep -A8 "Capacity"
```

Then check specifically for GPU resources:

```bash
kubectl describe node <gpu-worker-node-name> | grep -A5 "nvidia.com/gpu"
```

Expected signal:

```text
nvidia.com/gpu:  1
```

If `nvidia.com/gpu` does not appear, the problem is usually one of the following:

- NVIDIA driver is not working on the host.
- NVIDIA Container Runtime is not installed or not detected by k3s.
- The NVIDIA device plugin is not running.
- The node has a taint that prevents the plugin or workload from scheduling.

### 5.2 Run a minimal GPU test pod

If the NVIDIA runtime is not configured as the default runtime, the pod must explicitly request the runtime with:

```yaml
runtimeClassName: nvidia
```

Create a test pod:

```bash
kubectl apply -f - <<'EOF'
apiVersion: v1
kind: Pod
metadata:
  name: nvidia-gpu-test
spec:
  restartPolicy: OnFailure
  runtimeClassName: nvidia
  containers:
    - name: cuda
      image: nvcr.io/nvidia/k8s/cuda-sample:nbody
      args: ["nbody", "-gpu", "-benchmark"]
      resources:
        limits:
          nvidia.com/gpu: 1
      env:
        - name: NVIDIA_VISIBLE_DEVICES
          value: all
        - name: NVIDIA_DRIVER_CAPABILITIES
          value: all
EOF
```

Check the pod:

```bash
kubectl get pod nvidia-gpu-test
```

Read the logs:

```bash
kubectl logs nvidia-gpu-test
```

If the benchmark runs, Kubernetes can schedule GPU workloads successfully.

Clean up:

```bash
kubectl delete pod nvidia-gpu-test
```

---

## Step 6 — Install the KubeRay Operator

KubeRay is the Kubernetes operator that manages Ray clusters through Kubernetes custom resources. The main resources used here are:

- `RayCluster`: defines the Ray head pod and worker pod groups.
- `RayJob`: defines a job submitted to a Ray cluster.
- `RayService`: defines a Ray Serve deployment.

Add the KubeRay Helm repository:

```bash
helm repo add kuberay https://ray-project.github.io/kuberay-helm/
helm repo update
```

Install the operator:

```bash
helm install kuberay-operator kuberay/kuberay-operator --version 1.6.0
```

Verify it:

```bash
kubectl get pods
```

Expected output shape:

```text
NAME                                READY   STATUS    RESTARTS   AGE
kuberay-operator-xxxxxxxxxx-xxxxx   1/1     Running   0          30s
```

Check that the Ray custom resource definitions exist:

```bash
kubectl get crds | grep ray.io
```

---

## Step 7 — Deploy the Ray Cluster

You can either deploy the repository-specific manifest or use the example below as a minimal GPU-aware RayCluster.

If this repository contains a cluster manifest, apply it from the repository root:

```bash
kubectl apply -f ./cluster/raycluster.yaml
```

The worker pod template in that manifest must include GPU resource limits and the NVIDIA runtime class.

### 7.1 Minimal GPU-aware RayCluster example

Save the following as `raycluster-gpu.yaml` if you need a standalone example:

```yaml
apiVersion: ray.io/v1
kind: RayCluster
metadata:
  name: simbay-cluster
spec:
  rayVersion: "2.55.1"
  enableInTreeAutoscaling: true
  autoscalerOptions:
    upscalingMode: Default
    idleTimeoutSeconds: 60
  headGroupSpec:
    serviceType: ClusterIP
    rayStartParams:
      dashboard-host: "0.0.0.0"
      num-cpus: "0"
      num-gpus: "0"
    template:
      spec:
        containers:
          - name: ray-head
            image: rayproject/ray:2.55.1
            ports:
              - name: gcs
                containerPort: 6379
              - name: dashboard
                containerPort: 8265
              - name: client
                containerPort: 10001
            resources:
              requests:
                cpu: "1"
                memory: "2Gi"
              limits:
                cpu: "2"
                memory: "4Gi"
  workerGroupSpecs:
    - groupName: gpu-workers
      replicas: 1
      minReplicas: 1
      maxReplicas: 4
      rayStartParams: {}
      template:
        spec:
          runtimeClassName: nvidia
          containers:
            - name: ray-worker
              image: rayproject/ray:2.55.1
              resources:
                requests:
                  cpu: "2"
                  memory: "4Gi"
                  nvidia.com/gpu: 1
                limits:
                  cpu: "4"
                  memory: "8Gi"
                  nvidia.com/gpu: 1
              env:
                - name: NVIDIA_VISIBLE_DEVICES
                  value: all
                - name: NVIDIA_DRIVER_CAPABILITIES
                  value: all
```

Apply it:

```bash
kubectl apply -f raycluster-gpu.yaml
```

### 7.2 Verify the Ray pods

```bash
kubectl get pods -o wide
```

Expected output shape:

```text
NAME                                             READY   STATUS    NODE
simbay-cluster-head-xxxxx                       1/1     Running   control-plane
simbay-cluster-gpu-workers-worker-xxxxx         1/1     Running   gpu-worker-01
```

If the worker pod is stuck in `Pending`, inspect it:

```bash
kubectl describe pod <ray-worker-pod-name>
```

Common causes are missing GPU resources, missing `runtimeClassName: nvidia`, node taints, insufficient memory, or an unavailable container image.

### 7.3 Verify Ray sees the GPU

Identify the Ray head pod:

```bash
export HEAD_POD=$(kubectl get pods --selector=ray.io/node-type=head -o custom-columns=POD:metadata.name --no-headers)
echo $HEAD_POD
```

Print Ray cluster resources:

```bash
kubectl exec -it $HEAD_POD -- python -c "import ray; ray.init(); print(ray.cluster_resources())"
```

The output should include a GPU resource, for example:

```python
{'CPU': 4.0, 'GPU': 1.0, ...}
```

---

## Step 8 — Access the Ray Dashboard and Submit a Test Job

### 8.1 Forward Ray ports

The Ray head service exposes the dashboard and client ports. For the example cluster above, use:

```bash
kubectl port-forward service/simbay-cluster-head-svc 8265:8265 10001:10001 > /dev/null &
```

If your cluster name is different, list services:

```bash
kubectl get svc
```

Then forward the corresponding Ray head service.

Open the dashboard locally:

```text
http://localhost:8265
```

### 8.2 Submit a basic Ray job through the dashboard endpoint

Install Ray locally if needed:

```bash
pip install "ray[default]"
```

Submit a simple resource inspection job:

```bash
ray job submit --address http://localhost:8265 -- \
  python -c "import ray; ray.init(); print(ray.cluster_resources())"
```

Alternatively, connect through the Ray client port:

```python
import ray

ray.init("ray://localhost:10001")
print(ray.cluster_resources())
ray.shutdown()
```

---

## Operational Notes

### Runtime detection is a startup-time concern

k3s detects alternative runtimes when it starts. If the NVIDIA runtime is installed after k3s or `k3s-agent`, restart the relevant service.

On a server node:

```bash
sudo systemctl restart k3s
```

On a worker node:

```bash
sudo systemctl restart k3s-agent
```

Then verify:

```bash
grep -n "nvidia" /var/lib/rancher/k3s/agent/etc/containerd/config.toml
```

### `runtimeClassName: nvidia` is required unless NVIDIA is the default runtime

k3s includes runtime classes for detected alternative runtimes. If the node default runtime remains `runc`, GPU pods must request:

```yaml
runtimeClassName: nvidia
```

This applies to the Ray worker pod template as well as standalone test pods.

### The device plugin and the runtime solve different problems

The NVIDIA Container Runtime allows the container to start with GPU device access. The NVIDIA device plugin tells Kubernetes that the node has allocatable GPU resources.

Both are required for normal GPU scheduling.

### GPU resources are extended resources

For Kubernetes GPU scheduling, request GPUs using:

```yaml
resources:
  limits:
    nvidia.com/gpu: 1
```

When both `requests` and `limits` are specified for `nvidia.com/gpu`, keep them equal.

### Do not run the Ray head on GPU unless needed

For simulation workloads, the Ray head is usually part of the control plane. It should normally reserve CPU and memory but not GPU. GPU resources should be reserved by worker groups.

---

## Troubleshooting

### `nvidia-smi` fails on the host

The NVIDIA driver is not working correctly. Fix the host driver installation before debugging Kubernetes.

Useful checks:

```bash
nvidia-smi
lsmod | grep nvidia
```

### `grep nvidia /var/lib/rancher/k3s/agent/etc/containerd/config.toml` returns nothing

k3s did not detect the NVIDIA runtime.

Check:

```bash
command -v nvidia-container-runtime
```

Restart the relevant service:

```bash
sudo systemctl restart k3s-agent
```

or, on a server node:

```bash
sudo systemctl restart k3s
```

Then check again:

```bash
grep -n "nvidia" /var/lib/rancher/k3s/agent/etc/containerd/config.toml
```

### `kubectl describe node` does not show `nvidia.com/gpu`

The NVIDIA device plugin is not advertising GPUs.

Check the plugin pod:

```bash
kubectl get pods -n nvidia-device-plugin -o wide
```

Check logs:

```bash
kubectl logs -n nvidia-device-plugin daemonset/nvdp-nvidia-device-plugin
```

Also verify that the host driver works:

```bash
nvidia-smi
```

### GPU test pod is stuck in `Pending`

Inspect scheduling events:

```bash
kubectl describe pod nvidia-gpu-test
```

Common causes:

- No node advertises `nvidia.com/gpu`.
- Another pod has already reserved the GPU.
- The GPU node has a taint that the pod does not tolerate.
- The pod requests more GPU resources than the node has.

### GPU test pod starts but cannot see the GPU

Check whether the pod requested the NVIDIA runtime:

```yaml
runtimeClassName: nvidia
```

Check whether the environment exposes devices:

```yaml
env:
  - name: NVIDIA_VISIBLE_DEVICES
    value: all
  - name: NVIDIA_DRIVER_CAPABILITIES
    value: all
```

Also verify runtime detection:

```bash
grep -n "nvidia" /var/lib/rancher/k3s/agent/etc/containerd/config.toml
```

### Ray worker pod is stuck in `Pending`

Inspect the pod:

```bash
kubectl describe pod <ray-worker-pod-name>
```

Likely causes:

- `nvidia.com/gpu` is requested but not allocatable on any node.
- The requested CPU or memory exceeds available capacity.
- The image cannot be pulled.
- The worker group has node selectors, affinity rules, or tolerations that do not match the GPU node.

### Ray starts but `ray.cluster_resources()` shows no GPU

Check the Ray worker pod specification:

```bash
kubectl get pod <ray-worker-pod-name> -o yaml | grep -A20 -B5 "nvidia.com/gpu"
```

Check that the worker pod is actually scheduled on a GPU node:

```bash
kubectl get pod <ray-worker-pod-name> -o wide
```

Check inside the worker container:

```bash
kubectl exec -it <ray-worker-pod-name> -- nvidia-smi
```

If `nvidia-smi` fails inside the container but works on the host, the problem is usually the runtime class or container runtime configuration.

### Port forwarding disconnects

Re-run the port-forward command:

```bash
kubectl port-forward service/simbay-cluster-head-svc 8265:8265 10001:10001 > /dev/null &
```

For a longer-running internal deployment, expose the Ray dashboard through an internal `LoadBalancer`, ingress, or SSH tunnel instead of relying on a local port-forward.

---

## Final Checklist

Run these checks before using the cluster for GPU simulation workloads:

```bash
# On every GPU node
nvidia-smi
command -v nvidia-container-runtime
grep -n "nvidia" /var/lib/rancher/k3s/agent/etc/containerd/config.toml

# From the control-plane node
kubectl get nodes -o wide
kubectl get pods -A
kubectl describe node <gpu-worker-node-name> | grep -A5 "nvidia.com/gpu"
kubectl get pods -n nvidia-device-plugin
kubectl get rayclusters
kubectl get pods --selector=ray.io/cluster=simbay-cluster -o wide

# Through Ray
kubectl exec -it $HEAD_POD -- python -c "import ray; ray.init(); print(ray.cluster_resources())"
```

The cluster is ready when:

- Every node is `Ready`.
- Every GPU node passes `nvidia-smi`.
- k3s generated containerd config contains NVIDIA runtime entries.
- Kubernetes nodes expose `nvidia.com/gpu`.
- The GPU test pod runs successfully.
- Ray worker pods are scheduled on GPU nodes.
- Ray reports GPU resources from `ray.cluster_resources()`.