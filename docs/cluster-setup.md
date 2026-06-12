# End-to-end cluster setup: 2-node k3s + KubeRay + Ray Jobs

This guide walks you through standing up a tiny GPU cluster from scratch
and submitting a Ray job to it. It is written for software engineering
students who have used Linux and Docker but not necessarily Kubernetes
or Ray before.

By the end you will have:

- A **local machine** acting as the **k3s server** (also called *head node*).
- A **remote machine** acting as a **k3s agent** (a *worker node*).
- A KubeRay `RayCluster` running on top, with one Ray head pod and one
  Ray worker pod that owns 1 GPU.
- A Ray job submitted from your local machine that runs `simbay`'s
  `main.py` inside the cluster.

---

## 0. Prerequisites

### What both machines need

| Item | Why | How to verify |
|---|---|---|
| Ubuntu 22.04 or 24.04 | The setup script targets these | `lsb_release -a` |
| 1 NVIDIA GPU | One Ray worker per machine | `lspci \| grep -i nvidia` |
| SSH access from local → remote | We drive the remote over SSH | `ssh ubuntu@<REMOTE_IP> uptime` |
| sudo without password (or you'll type it a lot) | k3s install needs root | `sudo -n true` |
| At least 8 GB RAM, ~20 GB free disk | Ray images + driver | `free -m`, `df -h` |

### What only the local (head) machine needs

| Item | Why | Install |
|---|---|---|
| `kubectl` | Talk to the k3s API | `curl -LO "https://dl.k8s.io/release/$(curl -L -s https://dl.k8s.io/release/stable.txt)/bin/linux/amd64/kubectl"` then `sudo install kubectl /usr/local/bin/` |
| `docker` (with login) | Build + push the simbay Ray image | `docker login` |
| `gettext-base` (for `envsubst`) | Render the RayCluster template | `sudo apt install gettext-base` |
| `ray[default]` Python package | `ray job submit` CLI | `pip install 'ray[default]==2.55.0'` |
| `make`, `git`, `curl`, `jq` | Drive the Makefile targets | `sudo apt install make git curl jq` |
| This repository cloned | Source of truth for everything | `git clone <repo>` |

> ⚠️ The remote node's public IP must be reachable from the head, **and**
> the head's public IP must be reachable from the remote on TCP/6443
> (k3s API). If either machine is behind NAT, set up a VPN
> (Tailscale, WireGuard) first and use the VPN IPs.

### Topology

```
┌──────────────────────────┐                    ┌──────────────────────────┐
│   LOCAL  (HEAD_IP)       │                    │   REMOTE  (WORKER_IP)    │
│   k3s server             │  ←── k3s API ────  │   k3s agent              │
│   1× GPU                 │      port 6443     │   1× GPU                 │
│   builds + pushes image  │                    │   pulls image            │
│   submits Ray jobs       │                    │   runs ray-worker pod    │
│   runs ray-head pod      │                    │                          │
└──────────────────────────┘                    └──────────────────────────┘
                       ▲                                ▲
                       └────── Docker Hub registry ─────┘
                              (or any image registry)
```

---

## 1. Configure cluster topology

All the cluster scripts read **one file**: `cluster.env`. It is gitignored
so your IPs never leak. Copy the example and fill it in:

```bash
cp cluster.env.example cluster.env
```

Edit `cluster.env`:

```bash
# Public/VPN IP of the local (head) machine. The k3s server binds here.
HEAD_IP=192.0.2.10

# Space-separated list. For now, just the one remote.
WORKER_IPS="192.0.2.20"

# SSH user that exists on every node and has passwordless sudo.
SSH_USER=ubuntu
SSH_KEY_PATH=~/.ssh/id_rsa
RAY_PORT=6379

# Preflight thresholds. Any node below these fails fast.
MIN_HOST_MEM_MIB=4096
MIN_GPU_MEM_MIB=2048

# Ray worker shape per GPU type. With one generic GPU per node we want
# two generic workers (one on local, one on remote).
GPU_T4_REPLICAS=0
GPU_A100_REPLICAS=0
GPU_GENERIC_REPLICAS=2
```

Sanity-check the helpers can read it:

```bash
bash -c 'source scripts/cluster_lib.sh && load_cluster_env && iter_all_nodes'
```

You should see your two IPs printed, head first.

---

## 2. Verify both nodes are reachable

Before installing anything, fail fast if SSH or ICMP is broken:

```bash
make preflight-ping
```

Expected output:

```
[preflight-ping] 2 node(s)
  192.0.2.10       head     icmp=PASS  ssh=PASS
  192.0.2.20       worker   icmp=PASS  ssh=PASS
[preflight-ping] all nodes reachable
```

If a node says `ssh=FAIL`, fix that first — every later step relies on
non-interactive SSH (`BatchMode=yes`). The fix is usually:

```bash
ssh-copy-id -i ~/.ssh/id_rsa.pub ubuntu@<that-ip>
```

---

## 3. Install Docker, NVIDIA driver, and firewall rules on every node

This step turns a fresh Ubuntu install into a node that can run GPU
containers. Idempotent — safe to re-run.

```bash
make setup-nodes
```

What it does on each node (`scripts/setup_ubuntu_node.sh`):

1. `apt install` curl, jq, ufw, gnupg, ca-certificates.
2. Install Docker CE + the buildx and compose plugins.
3. If a NVIDIA GPU is present, install the driver via `ubuntu-drivers
   autoinstall` and add `nvidia-container-toolkit` so containers can
   request `nvidia.com/gpu`.
4. Configure UFW to allow the k3s ports: `22/tcp`, `6443/tcp`,
   `8472/udp` (flannel VXLAN), `10250/tcp` (kubelet), `30000-32767/tcp`
   (NodePorts).

> ⚠️ If a fresh NVIDIA driver was just installed, **reboot that node**
> before continuing. The script prints a reminder when this is the
> case. After rebooting, run:
> ```bash
> ssh ubuntu@<ip> nvidia-smi
> ```
> and confirm the GPU shows up.

Now run the **full** preflight (pings + GPU + memory):

```bash
make preflight
```

Every line should end in `PASS`. If any line is `FAIL`, **stop here and
fix it** — k3s and KubeRay will not paper over hardware problems.

---

## 4. Bring up the k3s cluster

This is two scripts wrapped into one Makefile target:

```bash
make cluster-up
```

Step-by-step, this:

1. **Re-runs `preflight-ping`** so you don't waste time on a flaky network.
2. **Installs k3s server on `HEAD_IP`** (`scripts/k3s_server_up.sh`):
   - Downloads the official k3s installer.
   - Starts it with `--advertise-address=$HEAD_IP --node-external-ip=$HEAD_IP --tls-san=$HEAD_IP`.
     The advertise + tls-san flags are what make the cluster work when
     nodes have **different public IPs**: the API server certificate
     includes the public IP, so the agent's TLS check passes.
   - Disables Traefik (`--disable=traefik`) — KubeRay does not need it.
   - Copies two files back to your local machine:
     - `scripts/.cluster_secrets/node_token` — the join token.
     - `scripts/.cluster_secrets/kubeconfig` — your kubectl credentials.
3. **Joins every worker** in `WORKER_IPS` (`scripts/k3s_agents_join.sh`):
   - SSHs in and runs the k3s installer with `K3S_URL=https://$HEAD_IP:6443`
     and `K3S_TOKEN=<node_token>`.
   - Each agent uses its own `--node-external-ip=<self>` so the head can
     route traffic to it on heterogeneous networks.
   - After install, queries `nvidia-smi` over SSH on each worker and
     applies a `gpu-type=<short-label>` Kubernetes node label
     (`t4`, `a100`, `l4`, `rtx4090`, `generic`, `none`, …). This label
     is what the RayCluster manifest uses to pick which node each Ray
     worker lands on (heterogeneous-GPU support).

Configure your shell to use the new cluster:

```bash
export KUBECONFIG=$PWD/scripts/.cluster_secrets/kubeconfig
```

(Add this to your `~/.bashrc` if you want it permanent for this project.)

Verify:

```bash
kubectl get nodes -L gpu-type
```

Expected (the GPU label depends on what `nvidia-smi` reports):

```
NAME          STATUS   ROLES                  AGE     VERSION         GPU-TYPE
local-host    Ready    control-plane,master   2m      v1.30.x+k3s1    generic
remote-host   Ready    <none>                 1m      v1.30.x+k3s1    generic
```

If a node is `NotReady`, run `kubectl describe node <name>` and read the
conditions — the most common causes are missing CNI (rare with k3s) and
firewall blocking 8472/udp.

---

## 5. Install KubeRay

KubeRay is the Kubernetes operator that knows how to manage `RayCluster`
custom resources. Install it once per cluster:

```bash
helm repo add kuberay https://ray-project.github.io/kuberay-helm/
helm repo update
helm install kuberay-operator kuberay/kuberay-operator --version 1.4.2
kubectl get pods -l app.kubernetes.io/name=kuberay-operator
```

You want one `kuberay-operator-...` pod in `Running` state.

> If you don't have `helm`: `curl https://raw.githubusercontent.com/helm/helm/main/scripts/get-helm-3 | bash`.

---

## 6. Build and push the simbay Ray image

Your Ray pods need a Docker image with the simbay Python code, MuJoCo,
and the Ray runtime. The repo has a `Dockerfile` for that and the
Makefile drives the build/push.

The image name is set by `IMAGE` in the Makefile:

```bash
IMAGE ?= marianascosta/simbay-ray:2.55.0
```

Override it with your Docker Hub username:

```bash
export IMAGE=<your-dockerhub-user>/simbay-ray:2.55.0
```

Make sure you're logged in:

```bash
docker login
```

Build and push:

```bash
make build       # exports requirements.txt, builds the image
make push        # pushes to Docker Hub
# Or, in one go:
make release
```

The build is large the first time (PyTorch + CUDA + MuJoCo). Subsequent
builds use the layer cache and are fast.

> **Why push to a registry at all?** k3s pulls the image *on the node
> where the pod gets scheduled*. The remote worker node cannot read
> images from your local Docker daemon. A registry is the shared
> ground both nodes can pull from.

---

## 7. Render and apply the RayCluster

`raycluster.yaml.tmpl` is the source-of-truth template. It declares
three worker groups (`gpu-t4`, `gpu-a100`, `gpu-generic`), each with a
`nodeSelector: gpu-type: <label>`, so a worker pod only lands on a node
whose GPU matches.

The template uses `${VAR}` placeholders that come from `cluster.env`
(replica counts) and a few overridable env vars (image, particle
counts).

Render it, then apply:

```bash
RAY_IMAGE=$IMAGE SB_N_PARTICLES=10 SB_N_SHARDS=2 \
  bash scripts/render_raycluster.sh

# OR, in one step (apply already depends on render):
make apply
```

`make apply` runs `kubectl apply -f raycluster.yaml` against your
KUBECONFIG.

Watch the pods come up:

```bash
kubectl get pods -w
```

You should see, in order:

```
simbay-cluster-head-...                    0/1   ContainerCreating  ...
simbay-cluster-worker-gpu-generic-...      0/1   ContainerCreating  ...
simbay-cluster-head-...                    1/1   Running            ...
simbay-cluster-worker-gpu-generic-...      1/1   Running            ...
```

If a worker pod is stuck `Pending`, check:

```bash
kubectl describe pod <pod-name> | tail -n 20
```

The most common cause is `0/2 nodes are available: 2 Insufficient
nvidia.com/gpu`. That means k3s does not know there's a GPU on the node.
Make sure the **NVIDIA device plugin** is installed:

```bash
kubectl apply -f https://raw.githubusercontent.com/NVIDIA/k8s-device-plugin/v0.16.2/deployments/static/nvidia-device-plugin.yml
kubectl get pods -n kube-system -l name=nvidia-device-plugin-ds
```

After it's `Running`, `kubectl describe node <name>` shows
`nvidia.com/gpu: 1` under both `Capacity` and `Allocatable`.

---

## 8. Submit a Ray job from your local machine

Now the cluster is alive. Time to send it work.

### 8a. Port-forward the Ray dashboard

The dashboard is a HTTP API on port 8265 inside the head pod. Forward
it to your local machine:

```bash
kubectl port-forward svc/simbay-cluster-head-svc 8265:8265
```

Leave that terminal open. In a new terminal, you can also point your
browser at <http://localhost:8265> to see the live cluster UI (jobs,
actors, logs, metrics).

### 8b. Submit the job

Ray's job submission API ships your local working directory to the
cluster, runs your entry point inside the head pod, and streams logs
back. From the repo root:

```bash
ray job submit \
  --address http://localhost:8265 \
  --working-dir . \
  --runtime-env-json '{
    "env_vars": {
      "SB_EXECUTION_BACKEND": "ray",
      "SB_N_SHARDS": "2",
      "SB_HEADLESS": "true"
    }
  }' \
  -- python main.py
```

What's happening:

- `--working-dir .` zips the repo (minus `.gitignore`'d files) and
  uploads it. The cluster then unpacks it inside the runtime env so
  `python main.py` runs against the **code on your laptop**, not the
  code baked into the image. This is huge during development.
- `--runtime-env-json` injects environment variables into the worker
  processes. We tell `main.py` to use the Ray execution backend and
  shard the particle filter across two workers.
- Anything after `--` is the actual command. Here we just run the
  project's `main.py`.

You'll see something like:

```
Job submission server address: http://localhost:8265
2026-05-02 14:32:11,234 INFO dashboard_sdk.py:385 -- Uploading package gcs://_ray_pkg_<hash>.zip.
-------------------------------------------------------
Job 'raysubmit_xxxxxxxxxxxxxx' submitted successfully
-------------------------------------------------------
... live logs from main.py ...
```

### 8c. Manage the job

In another terminal:

```bash
ray job list                         # all jobs and their status
ray job logs <JOB_ID> --follow       # tail logs of a running job
ray job stop <JOB_ID>                # cancel
ray job status <JOB_ID>              # status + start/end time
```

The dashboard at `http://localhost:8265/#/jobs` shows the same
information graphically, plus per-actor CPU/GPU/memory utilisation.

---

## 9. Tear down

When you're done for the day:

```bash
# Remove the RayCluster but keep k3s running.
make delete

# Or nuke the whole cluster (uninstalls k3s on every node).
make cluster-down
```

`cluster-down` runs `/usr/local/bin/k3s-uninstall.sh` on the head and
`/usr/local/bin/k3s-agent-uninstall.sh` on every worker. After that,
the nodes are back to "Ubuntu with Docker and NVIDIA installed" — you
can re-run `make cluster-up` whenever you want to come back.

---

## Troubleshooting cheatsheet

| Symptom | Likely cause | Fix |
|---|---|---|
| `preflight-ping` says `ssh=FAIL` | SSH key not deployed | `ssh-copy-id ubuntu@<ip>` |
| `kubectl get nodes` shows `NotReady` | Firewall blocking 8472/udp | Re-run `make setup-nodes` or `sudo ufw allow 8472/udp` |
| Worker pod stuck `Pending` with `Insufficient nvidia.com/gpu` | NVIDIA device plugin not installed | Apply `nvidia-device-plugin.yml` (see §7) |
| Ray pod `ImagePullBackOff` | Wrong image name or registry not public | `docker pull $IMAGE` locally first; if it works, `kubectl create secret docker-registry ...` and reference it via `imagePullSecrets` |
| `ray job submit` cannot reach `http://localhost:8265` | Port-forward died | Re-run `kubectl port-forward svc/simbay-cluster-head-svc 8265:8265` |
| Job runs but uses 0 GPU | `SB_EXECUTION_BACKEND` not exported | Check `--runtime-env-json` env_vars block |
| `nvidia-smi` shows GPU but pods see none | Container runtime not configured | On the affected node: `sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker` |

---

## What you should now understand

- A **k3s cluster** is just a single binary running as a systemd
  service on each node, talking to a server on port 6443.
- A **KubeRay `RayCluster`** is a Kubernetes resource that the KubeRay
  operator turns into one head pod plus N worker pods.
- A **Ray job** is a Python entry point submitted to the dashboard
  HTTP API; the cluster runs it inside the head pod and the head
  schedules `@ray.remote` tasks onto the workers.
- The split between **k3s** (orchestrates pods) and **KubeRay**
  (orchestrates Ray inside those pods) is intentional: k3s gives you
  scheduling, GPU isolation, and rolling updates for free; KubeRay
  layers Ray's actor model on top.

When you bring more machines online, the only changes are:

1. Add their IPs to `WORKER_IPS` in `cluster.env`.
2. Re-run `make setup-nodes`, `make cluster-up`.
3. Bump the matching `GPU_*_REPLICAS` count and `make apply`.

Everything else stays the same.
