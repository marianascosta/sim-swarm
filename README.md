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

See the tutorial notebook at `docs/franka_estimation_tutorial/` for a complete
walkthrough.
