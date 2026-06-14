
# 1. Install K3s

```bash
curl -sfL https://get.k3s.io | sh -
```

Reference: [https://docs.k3s.io/quick-start#install-script](https://docs.k3s.io/quick-start#install-script)

---

# 2. Check K3s Status

```bash
sudo systemctl status k3s
```

---

# 3. Fix kubectl context (common issue)

If:

- `sudo k3s kubectl get nodes` works
    
- but `kubectl get nodes` fails
    

Run:

```bash
mkdir -p ~/.kube  
sudo cp /etc/rancher/k3s/k3s.yaml ~/.kube/config  
sudo chown $USER:$USER ~/.kube/config  
chmod 600 ~/.kube/config
```

---

# 4. NVIDIA Support in K3s

## 4.1 Install prerequisites

```bash
sudo apt-get update && sudo apt-get install -y --no-install-recommends \
   ca-certificates \
   curl \
   gnupg2
```

---

## 4.2 Add NVIDIA repo + GPG key

```bash
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg \
  && curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
    sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
    sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
```

```bash
sudo apt-get update
```

---

## 4.3 Install NVIDIA Container Toolkit

```bash
export NVIDIA_CONTAINER_TOOLKIT_VERSION=1.19.1-1

sudo apt-get install -y \
    nvidia-container-toolkit=${NVIDIA_CONTAINER_TOOLKIT_VERSION} \
    nvidia-container-toolkit-base=${NVIDIA_CONTAINER_TOOLKIT_VERSION} \
    libnvidia-container-tools=${NVIDIA_CONTAINER_TOOLKIT_VERSION} \
    libnvidia-container1=${NVIDIA_CONTAINER_TOOLKIT_VERSION}
```

---

## 4.4  driver stack

```bash
apt install -y nvidia-container-runtime cuda-drivers-fabricmanager-515 nvidia-headless-515-server
```

---

## 4.5 Restart K3s

```bash
sudo systemctl restart k3s
```

---

## 4.6 Verify container runtime config

```bash
grep nvidia /var/lib/rancher/k3s/agent/etc/containerd/config.toml
```

---

# 5. Docker runtime (if used)

```bash
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

---

# 6. containerd runtime (default K3s)

```bash
sudo nvidia-ctk runtime configure --runtime=containerd
sudo systemctl restart containerd
sudo systemctl restart k3s
```

---

# 7. Install NVIDIA Device Plugin

## Raw manifest

```bash
kubectl create -f https://raw.githubusercontent.com/NVIDIA/k8s-device-plugin/v0.17.1/deployments/static/nvidia-device-plugin.yml
```

---

## Helm install

```bash
helm repo add nvdp https://nvidia.github.io/k8s-device-plugin
helm repo update
```

Check versions:

```bash
helm search repo nvdp --devel
```

Install:

```bash
helm upgrade -i nvdp nvdp/nvidia-device-plugin \
  --namespace nvidia-device-plugin \
  --create-namespace \
  --version 0.19.2
```

---

# 8. KubeRay installation (simple cluster)

## Install operator

```bash
helm repo add kuberay https://ray-project.github.io/kuberay-helm/
helm repo update

helm install kuberay-operator kuberay/kuberay-operator --version 1.6.0
```

Verify:

```bash
kubectl get pods
```

---

## Install RayCluster

```bash
helm install raycluster kuberay/ray-cluster --version 1.6.0
```

Check:

```bash
kubectl get rayclusters
kubectl get pods --selector=ray.io/cluster=raycluster-kuberay
```

---

## Verify service

```bash
kubectl get service raycluster-kuberay-head-svc
```

---

## Dashboard port-forward

```bash
kubectl port-forward service/raycluster-kuberay-head-svc 8265:8265
```

---

## Smoke test

```bash
uv pip install "ray[default]"

uv run ray job submit \
  --address http://127.0.0.1:8265 \
  -- python -c "import ray; ray.init(address='auto'); print(ray.cluster_resources())"
```

---

# 9. KubeRay + Prometheus + Grafana

```bash
git clone https://github.com/ray-project/kuberay.git
cd kuberay
./install/prometheus/install.sh --auto-load-dashboard true
```

---

Enable metrics:

```bash
helm uninstall kuberay-operator -n default

helm install kuberay-operator kuberay/kuberay-operator \
  --version 1.6.0 \
  --set metrics.enabled=true \
  --set metrics.serviceMonitor.enabled=true \
  --set metrics.serviceMonitor.selector.release=prometheus
```

---

Verify rollout:

```bash
kubectl rollout status deploy/kuberay-operator -n default
```

---

Port-forward:

```bash
kubectl port-forward service/prometheus-grafana -n prometheus-system 3000:80
```

---

# 10. Custom Ray cluster (GPU + custom image)

## Set and build the docker image

### single node development

Build the image locally and save it to containerd. In a single node development enviroment you may want to quickly edit the code and update the cluster without the time consuming docker push command.

Build the image 
```bash
  docker build -t pysimbay-ray:local .
  docker save pysimbay-ray:local | sudo k3s ctr images import -
  # Restart the GPU worker so it picks up the new image
  kubectl delete pod -l ray.io/group=gpu-group
  kubectl wait --for=condition=ready pod -l ray.io/group=gpu-group --timeout=180s
```

Update cluster spec
```yaml
- name: ray-worker
  image: pysimbay-ray:local
  imagePullPolicy: Never
```

### production

In multi node enviroments each node needs to pull the image from a containter repository, in this example we are using docker-hub but you can also use others like github containes. Be aware that each node needs to have the required permissions to pull the image from the repository.

```bash
docker build -t <docker-hub>/pysimbay-ray:latest .
docker push <docker-hub>/pysimbay-ray:latest
  # Restart the GPU worker so it picks up the new image
  kubectl delete pod -l ray.io/group=gpu-group
  kubectl wait --for=condition=ready pod -l ray.io/group=gpu-group --timeout=180s
```

Update cluster spec
```yaml
- name: ray-worker
  image: <docker-hub>/pysimbay-ray:latest
  imagePullPolicy: IfNotPresent
```

---



---

## Switch clusters

```bash
kubectl get rayclusters
kubectl delete raycluster raycluster-embed-grafana
```

---

## Deploy custom cluster

```bash
kubectl apply -f cluster/pysimbay.ray-cluster.yaml
kubectl get rayclusters
```

---

## Verify services

```bash
kubectl get service
```

---

## Port-forward

```bash
kubectl port-forward service/pysimbay-raycluster-head-svc 8265:8265 10001:10001
kubectl port-forward service/prometheus-grafana -n prometheus-system 3000:80
```

---

## GPU + MuJoCo + Warp smoke test

```bash
uv pip install "ray[default]"

uv run ray job submit \
  --address http://127.0.0.1:8265 \
  -- python - <<'EOF'
import ray
ray.init(address="auto")

@ray.remote(num_gpus=1)
def mujoco_warp_probe():
    import torch
    import mujoco
    import warp as wp

    gpu_ok = torch.cuda.is_available()

    model = mujoco.MjModel.from_xml_string("""
    <mujoco>
      <worldbody>
        <body name="box">
          <geom type="box" size="0.1 0.1 0.1"/>
        </body>
      </worldbody>
    </mujoco>
    """)

    data = mujoco.MjData(model)
    mujoco.mj_step(model, data)

    wp.init()

    return {
        "cuda": gpu_ok,
        "mujoco_ok": True,
        "warp_cuda_device": wp.get_device().is_cuda
    }

print(ray.get(mujoco_warp_probe.remote()))
EOF
```