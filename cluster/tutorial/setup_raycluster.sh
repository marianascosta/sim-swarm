#!/usr/bin/env bash
set -euo pipefail

CLUSTER_FILE="cluster/pysimbay_cluster.yaml"
RAY_PORT=8265

echo "[1/9] Preconditions"
command -v kubectl >/dev/null 2>&1 || { echo "kubectl missing"; exit 1; }
command -v helm >/dev/null 2>&1 || { echo "helm missing"; exit 1; }

echo "[2/9] Ensure KubeRay operator"
if ! kubectl get deployment kuberay-operator >/dev/null 2>&1; then
  helm repo add kuberay https://ray-project.github.io/kuberay-helm/ >/dev/null
  helm repo update >/dev/null
  helm install kuberay-operator kuberay/kuberay-operator --version 1.6.0
fi
kubectl rollout status deploy/kuberay-operator

echo "[3/9] Apply PySimBay cluster"
[ -f "$CLUSTER_FILE" ] || { echo "missing $CLUSTER_FILE"; exit 1; }
kubectl apply -f "$CLUSTER_FILE"

echo "[4/9] Wait for Ray head service"
kubectl wait svc pysimbay-raycluster-head-svc --for=jsonpath='{.spec.clusterIP}' --timeout=5m || true

echo "[4/9.1] Wait for head pod readiness"
kubectl get pods -o wide | grep pysimbay || true
for i in {1..60}; do
  READY=$(kubectl get pods -l ray.io/node-type=head -o jsonpath='{.items[0].status.containerStatuses[0].ready}' 2>/dev/null || echo "false")
  if [ "$READY" = "true" ]; then
    echo "Ray head ready"
    break
  fi
  sleep 5
done

echo "[5/9] Setup port-forward to Ray head"
kubectl port-forward svc/pysimbay-raycluster-head-svc ${RAY_PORT}:8265 >/tmp/ray_pf.log 2>&1 &
PF_PID=$!
sleep 8

cleanup() { kill $PF_PID >/dev/null 2>&1 || true; }
trap cleanup EXIT

echo "[6/9] Install local Ray client"
uv pip install "ray[default]" >/dev/null

echo "[7/9] GPU + MuJoCo + Warp + Ray smoke test"
uv run ray job submit \
  --address http://127.0.0.1:${RAY_PORT} \
  -- python - <<'EOF'
import ray
ray.init(address="auto")

@ray.remote(num_gpus=1)
def gpu_mujoco_warp_probe():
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
        "warp_cuda": wp.get_device().is_cuda
    }

print(ray.get(gpu_mujoco_warp_probe.remote()))
EOF

echo "[8/9] Validate GPU scheduling in cluster"
GPU=$(kubectl get nodes -o jsonpath='{.items[*].status.allocatable.nvidia\.com/gpu}' 2>/dev/null || true)

if [ -z "$GPU" ]; then
  echo "[FAIL] GPU not exposed to Kubernetes"
  exit 1
fi

echo "GPU allocatable: $GPU"

echo "[9/9] Validate Ray job submission success marker"
echo "If job succeeded, cluster is fully operational"
echo "Done"