# Setting Up an On-Premise Ray Cluster with GPU Support

This guide walks through configuring a production-ready [Ray](https://ray.io/) cluster on bare-metal or on-premise hardware using Kubernetes (k3s), the NVIDIA Container Toolkit, and KubeRay. It is written for junior developers with no prior Kubernetes experience assumed.

---

## Table of Contents

1. [Prerequisites](#prerequisites)
2. [Why k3s Instead of kind?](#why-k3s-instead-of-kind)
3. [Architecture Overview](#architecture-overview)
4. [Step 1 — Create the k3s Cluster](#step-1--create-the-k3s-cluster)
5. [Step 2 — Add Worker Nodes](#step-2--add-worker-nodes)
6. [Step 3 — Install the NVIDIA Container Toolkit](#step-3--install-the-nvidia-container-toolkit)
7. [Step 4 — Install the KubeRay Operator](#step-4--install-the-kuberay-operator)
8. [Step 5 — Deploy the Ray Cluster](#step-5--deploy-the-ray-cluster)
9. [Step 6 — Access the Ray Dashboard and Submit a Job](#step-6--access-the-ray-dashboard-and-submit-a-job)
10. [Troubleshooting](#troubleshooting)

---

## Prerequisites

Before you begin, make sure every machine in your cluster has:

- **Ubuntu 20.04 or 22.04** (these instructions are Ubuntu-specific)
- **Root or `sudo` access**
- **NVIDIA GPU drivers already installed** on any node that will run GPU workloads (verify with `nvidia-smi`)
- **`curl` and `helm`** installed on the control-plane node
- **Network connectivity between all nodes** — they must be able to reach each other by IP
- **Helm 3** installed on the machine you'll use to manage the cluster:
  ```bash
  curl https://raw.githubusercontent.com/helm/helm/main/scripts/get-helm-3 | bash
  ```

---

## Why k3s Instead of kind?

When setting up a Kubernetes cluster for local or on-premise use, two common lightweight options are **k3s** and **kind**. Understanding the difference is important before choosing one.

| Feature | k3s | kind |
|---|---|---|
| **Purpose** | Production-grade lightweight Kubernetes | Local development / CI testing only |
| **Runs on** | Real hardware, VMs, edge nodes | Docker containers on a single machine |
| **Multi-node support** | Yes — real separate machines | Simulated, all on one host |
| **GPU passthrough** | Yes — works with real GPU hardware | Very difficult / unreliable |
| **Persistence** | Yes — survives reboots | No — cluster is destroyed when Docker stops |
| **Resource overhead** | ~70 MB binary, minimal RAM | Requires Docker daemon + overhead per node |

**We use k3s because:**

- We are running on real hardware with actual GPU cards that need to be exposed to pods.
- We have multiple physical machines that need to join the same cluster.
- The cluster needs to persist across reboots and be stable for long-running Ray jobs.
- kind is designed for local dev and CI pipelines, not for running distributed ML workloads.

---

## Architecture Overview

```
┌──────────────────────────────────────────────┐
│              On-Premise Machines             │
│                                              │
│  ┌──────────────────┐  ┌──────────────────┐  │
│  │  Control Plane   │  │   Worker Node(s) │  │
│  │  (k3s server)    │  │  (k3s agent)     │  │
│  │                  │  │                  │  │
│  │  - KubeRay       │  │  - GPU workloads │  │
│  │    Operator      │  │  - Ray workers   │  │
│  │  - Ray Head Pod  │  │                  │  │
│  └──────────────────┘  └──────────────────┘  │
└──────────────────────────────────────────────┘
```

- The **control-plane node** (k3s server) manages the cluster and runs the Ray head pod.
- **Worker nodes** (k3s agents) run Ray worker pods and are where GPU computation happens.
- **KubeRay** is the Kubernetes operator that manages Ray clusters as Kubernetes resources.

---

## Step 1 — Create the k3s Cluster

Run the following on your **control-plane machine** (the machine that will manage the cluster):

```bash
curl -sfL https://get.k3s.io | sh -
```

This downloads and installs k3s as a systemd service. It will start automatically. After ~30 seconds, verify the node is ready:

```bash
sudo k3s kubectl get node
```

Expected output:

```
NAME       STATUS   ROLES                  AGE   VERSION
my-node    Ready    control-plane,master   30s   v1.x.x+k3s1
```

> **What just happened?** k3s installed a single-node Kubernetes cluster. The `kubectl` command is the standard tool for interacting with Kubernetes clusters. Here it is bundled as `k3s kubectl`, but later steps will use the standard `kubectl` after we configure access.

### Make `kubectl` Available Without `sudo`

k3s writes its cluster configuration to `/etc/rancher/k3s/k3s.yaml`. Copy it to your user's config so you can run `kubectl` directly:

```bash
mkdir -p ~/.kube
sudo cp /etc/rancher/k3s/k3s.yaml ~/.kube/config
sudo chown $USER:$USER ~/.kube/config
```

Test it:

```bash
kubectl get node
```

---

## Step 2 — Add Worker Nodes

> **Skip this step if you only have one machine.** A single-node cluster works fine for testing.

Each additional machine that you want to join the cluster as a worker must run the k3s agent. You need two pieces of information from the control-plane node first.

### On the control-plane node — get the token

```bash
sudo cat /var/lib/rancher/k3s/server/node-token
```

Copy the output — this is your `NODE_TOKEN`. Keep it secret; it is the credential that allows nodes to join the cluster.

### On the control-plane node — get the server IP

```bash
hostname -I | awk '{print $1}'
```

Note this IP address. Worker nodes will connect to it.

### On each worker node — join the cluster

```bash
# Replace <SERVER_IP> with the IP of your control-plane node
# Replace <NODE_TOKEN> with the token you copied above
sudo k3s agent --server https://<SERVER_IP>:6443 --token <NODE_TOKEN>
```

To run this as a persistent background service (recommended so it restarts on reboot):

```bash
curl -sfL https://get.k3s.io | K3S_URL=https://<SERVER_IP>:6443 K3S_TOKEN=<NODE_TOKEN> sh -
```

Back on the control-plane node, verify the new node joined:

```bash
kubectl get nodes
```

You should see all your machines listed with `Ready` status.

---

## Step 3 — Install the NVIDIA Container Toolkit

This step must be performed on **every node that has a GPU**. It installs the NVIDIA Container Toolkit, which allows Kubernetes pods to access physical GPU hardware.

> Without this step, your Ray worker pods will not be able to see or use the GPUs even if the drivers are installed on the host.

Full documentation: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html

### 3.1 — Install dependencies

```bash
sudo apt-get update && sudo apt-get install -y --no-install-recommends \
  ca-certificates \
  curl \
  gnupg2
```

### 3.2 — Add the NVIDIA package repository

```bash
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg

curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

sudo apt-get update
```

### 3.3 — Install the toolkit (pinned version for reproducibility)

```bash
export NVIDIA_CONTAINER_TOOLKIT_VERSION=1.19.1-1

sudo apt-get install -y \
  nvidia-container-toolkit=${NVIDIA_CONTAINER_TOOLKIT_VERSION} \
  nvidia-container-toolkit-base=${NVIDIA_CONTAINER_TOOLKIT_VERSION} \
  libnvidia-container-tools=${NVIDIA_CONTAINER_TOOLKIT_VERSION} \
  libnvidia-container1=${NVIDIA_CONTAINER_TOOLKIT_VERSION}
```

### 3.4 — Configure the container runtime

k3s uses **containerd** as its container runtime (not Docker). Run:

```bash
sudo nvidia-ctk runtime configure --runtime=containerd
```

This edits containerd's configuration to use the NVIDIA runtime for GPU containers.

Restart containerd to apply:

```bash
sudo systemctl restart containerd
# Also restart k3s so it picks up the new containerd config
sudo systemctl restart k3s        # on the control-plane node
sudo systemctl restart k3s-agent  # on worker nodes
```

> **If you also use Docker** on the same machine for local development (outside of Kubernetes), you can configure Docker separately — but this is optional and not needed for the cluster itself:
> ```bash
> sudo nvidia-ctk runtime configure --runtime=docker
> sudo systemctl restart docker
> ```

### 3.5 — Verify GPU access in the cluster

```bash
kubectl get nodes -o json | grep -i nvidia
```

You should see `nvidia.com/gpu` listed as an allocatable resource on your GPU nodes.

---

## Step 4 — Install the KubeRay Operator

**KubeRay** is the Kubernetes operator that manages Ray clusters. An _operator_ is a piece of software that runs inside Kubernetes and understands how to create, update, and delete custom resources — in this case, Ray clusters and Ray jobs.

KubeRay introduces two types of custom Kubernetes resources (called **CRDs — Custom Resource Definitions**):
- `RayCluster` — defines a Ray cluster (head + worker pods)
- `RayJob` — defines a Ray job to run on the cluster

We install KubeRay via **Helm**, which is Kubernetes' package manager (similar to `apt` or `pip` but for Kubernetes applications).

Full documentation: https://docs.ray.io/en/latest/cluster/kubernetes/getting-started/raycluster-quick-start.html

### 4.1 — Add the KubeRay Helm repository

```bash
helm repo add kuberay https://ray-project.github.io/kuberay-helm/
helm repo update
```

### 4.2 — Install the KubeRay operator

```bash
helm install kuberay-operator kuberay/kuberay-operator --version 1.6.0
```

This installs both the CRDs (so Kubernetes understands what a `RayCluster` is) and the operator pod that watches for and manages those resources.

### 4.3 — Verify the operator is running

```bash
kubectl get pods
```

Expected output:

```
NAME                                READY   STATUS    RESTARTS   AGE
kuberay-operator-6bc45dd644-gwtqv   1/1     Running   0          24s
```

The operator is now running and waiting for you to create a `RayCluster` resource.

---

## Step 5 — Deploy the Ray Cluster

Rather than using the default example from the Ray documentation, we use the custom cluster definition in this repository at `./cluster/raycluster.yaml`. This file has been pre-configured with the correct resource requests, GPU limits, and image versions for this project.

### 5.1 — Apply the cluster manifest

From the root of this repository:

```bash
kubectl apply -f ./cluster/raycluster.yaml
```

Kubernetes will create the head pod and worker pods defined in the manifest. The KubeRay operator manages their lifecycle.

### 5.2 — Verify all pods are running

```bash
kubectl get pods
```

It may take a minute or two for the pods to pull their Docker images and start. Wait until all pods show `Running` status:

```
NAME                                          READY   STATUS    RESTARTS   AGE
kuberay-operator-6bc45dd644-gwtqv             1/1     Running   0          5m
raycluster-kuberay-head-xxxxx                 1/1     Running   0          90s
raycluster-kuberay-worker-workergroup-xxxxx   1/1     Running   0          90s
```

> **Pod stuck in `Pending`?** This usually means Kubernetes can't schedule the pod — often because the node doesn't have enough GPU resources or the image hasn't finished pulling. Run `kubectl describe pod <pod-name>` to see the reason.

---

## Step 6 — Access the Ray Dashboard and Submit a Job

### 6.1 — Forward the Ray ports to your local machine

The Ray head pod exposes two ports:
- `8265` — the Ray Dashboard (web UI)
- `10001` — the Ray client connection port (used by Python)

Run this command to forward both to your local machine:

```bash
kubectl port-forward service/raycluster-kuberay-head-svc 8265:8265 10001:10001 > /dev/null &
```

The `&` runs it in the background. You can now access:
- **Dashboard:** http://localhost:8265

### 6.2 — Connect from Python and run a Hello World job

Make sure you have the Ray Python package installed:

```bash
pip install ray
```

Then run the following Python script:

```python
import ray

# Connect to the cluster via the forwarded port
ray.init("ray://localhost:10001")

@ray.remote
def hello_world():
    return "Hello from Ray!"

# Submit the task to the cluster
result = ray.get(hello_world.remote())
print(result)  # Hello from Ray!

ray.shutdown()
```

### 6.3 — Confirm in the dashboard

Open http://localhost:8265 in your browser. You should see:

- **2 nodes** listed in the cluster view (the head node and one worker node)
- The **job you just ran** listed under the Jobs tab

---

## Troubleshooting

**`kubectl get nodes` shows `NotReady`**
Run `kubectl describe node <node-name>` and look at the `Conditions` section for a reason. Often this is a networking issue or containerd not being restarted after the NVIDIA toolkit was installed.

**Pods stuck in `ImagePullBackOff`**
The node can't pull the Docker image. Check your internet connection, or if images are hosted on a private registry, verify credentials are configured.

**GPU not visible in pods**
Make sure `nvidia-ctk runtime configure --runtime=containerd` was run and `containerd` and `k3s` were restarted afterward. Verify with `kubectl describe node <gpu-node> | grep nvidia`.
Also check the sate of `kubectl logs -n nvidia-device-plugin daemonset/nvdp-nvidia-device-plugin` is valid. Check `nvidia-smi` is working on the node.

**Port-forward disconnects**
This is normal for long-running sessions. Re-run the `kubectl port-forward` command. For production use, consider exposing the service via a `LoadBalancer` or `Ingress` instead.

**`ray.init` times out**
Make sure the port-forward is still running (`ps aux | grep port-forward`). Also confirm the head pod is in `Running` state.

---

## Further Reading

- [k3s documentation](https://docs.k3s.io)
- [NVIDIA Container Toolkit install guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
- [KubeRay quickstart](https://docs.ray.io/en/latest/cluster/kubernetes/getting-started/raycluster-quick-start.html)
- [Ray documentation](https://docs.ray.io/en/latest/)