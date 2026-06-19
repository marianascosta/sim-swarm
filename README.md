# pysimbay

GPU-accelerated, parallel and distributed particle-filter runtime for inference using Mujoco simulations as the forward model.
Provides simple configurable access to a remote GPU cluster to run the inference jobs. Uses the MujucoWarp simulation backedn and Ray.io 
task distribution to achieve massivelly parallel physics simulations. 

## Install

Requires Python ≥ 3.10.

```bash
uv venv --python 3.10
uv pip install -e '.[distributed]'
```

Omit extras as needed:

- `distributed` — Ray backend for multi-worker execution. Omit for local GPU inference tasks.

## Use

```python
from pysimbay import Backend, Scene, Step, run
from pysimbay.examples.mass import MassProblem

scene = Scene(model="scene.xml", dt=0.005)
backend = Backend(particles=100, execution="local", physics="cpu")
problem = MassProblem(prior=(0.05, 0.25), sensor="torque_y", sigma=0.08)

steps = [Step(control={"joints": [...]})]
result = run(problem=problem, steps=steps, backend=backend, scene=scene)
print(result.estimate)
```

## Remote cluster execution

```python
from pysimbay import Backend, Scene, Step, run
from pysimbay.examples.mass import MassProblem

# Point at a running Ray cluster head node (see cluster/ for deployment).
backend = Backend(
    particles=10_000,
    execution="distributed",
    ray_address="ray://<HEAD_NODE_IP>:6379",
    physics="warp",
)

# Everything else is the same as a local run.
scene = Scene(model="scene.xml", dt=0.005)
problem = MassProblem(prior=(0.05, 0.25), sensor="torque_y", sigma=0.08)
steps = [Step(control={"joints": [...]})]

result = run(problem=problem, steps=steps, backend=backend, scene=scene)
print(result.estimate)
```

See `cluster/` for deploying a multi-node GPU cluster with Ray.io (Kuberay,
Grafana dashboards, Tempo tracing).
