# pysimbay — GA Readiness Review

**Reviewer:** Principal engineering review (full codebase, ~4,000 LOC)
**Date:** 2026-06-13
**Branch:** `migration`
**Verdict:** **Not ready for General Availability.** Several blockers around correctness, repo hygiene, leaked infrastructure, a broken test suite, and a hot-path performance bug. None are large; most are <1 day of total work. This document is the punch list.

Every finding below was verified against the source — file and line numbers are current as of this branch.

---

## How to read this

Findings are grouped by theme and tagged with severity:

- **BLOCKER** — must fix before GA. Breaks correctness, leaks infra, or ships garbage to users.
- **HIGH** — fix before GA. Real performance or API damage; embarrassing in a 1.0.
- **MEDIUM** — should fix; defensible to defer to a fast-follow patch.
- **LOW** — cleanup / polish.

A consolidated checklist is at the end.

---

## 1. Correctness & hot-path bugs

### 1.1 `time.sleep(1.0)` in the main run loop — **BLOCKER**
`src/pysimbay/api.py:85`

```python
for step in steps:
    control = problem.extract_control(step)
    observation = problem.extract_observation(robot, step)
    state = dict(step.state) if step.state else initial
    pf.step(control, observation, state)
    pf.record()
    time.sleep(1.0)        # <-- one full second blocked, every step
```

Every filter step blocks for a full second. For a 250-step run this adds 4+ minutes of pure idle and makes every benchmark number meaningless. This is a debug artifact.

**Fix:** Delete the line. If pacing is ever genuinely needed, make it an explicit, default-zero parameter on `run()`.

---

### 1.2 `WarpSimulation.reorder_state()` is a silent no-op — **BLOCKER**
`src/pysimbay/simulation/warp.py:110`

```python
def reorder_state(self, ancestry: Any) -> None:
    _ = ancestry          # does nothing
```

Compare the CPU backend, which does the real work (`simulation/mujoco.py:134`):

```python
def reorder_state(self, ancestry: Any) -> None:
    ancestry = np.asarray(ancestry, dtype=int)
    state = self.get_state()
    for key, values in state.items():
        state[key] = values[ancestry]
    self.set_state(state)
```

After resampling, the particle filter reorders particles by ancestry to drop low-weight samples and duplicate high-weight ones. On the **GPU (Warp) backend that reorder never happens** — the simulated physics state stays bound to the *old* particle ordering while weights/particles are resampled around it. The estimator silently degrades, and worse, it degrades *only* on the production GPU path, so CPU tests won't catch it.

**Fix:** Implement ancestry reordering for the Warp backend (sync host state, index by ancestry, write back), with a length check against `num_worlds`. If a correct implementation can't land in time, raising `NotImplementedError` is strictly better than silently corrupting results.

---

### 1.3 Numerical stability of weight update — **HIGH**
`src/pysimbay/likelihood.py:20-29`

Weights are updated in linear space:

```python
new_weights = weights * likelihoods
total = float(new_weights.sum())
if total == 0.0 or not np.isfinite(total):
    return np.full_like(weights, 1.0 / weights.size)
```

With sharp likelihoods or long sequences the product underflows to all-zeros *before* the guard sees it, triggering a spurious uniform reset (an "extinction event") when the filter was actually fine. This is the single most common particle-filter numerical bug.

**Fix:** Do the update in log space — accumulate log-weights, normalize with a log-sum-exp (subtract the max before exponentiating). Keep the existing reset as a true last resort. Add regression tests with likelihoods at `1e-100` scale.

---

### 1.4 Controller RNG is unseeded — **MEDIUM**
`src/pysimbay/filter/ray_controller.py` (`self._rng = np.random.default_rng()`)

`api.py` accepts a seed, but the distributed controller creates its own unseeded RNG, so resampling is non-reproducible on the Ray backend even when the user asked for determinism. Thread the seed through to the controller.

### 1.5 `state = dict(step.state)` is a shallow copy — **LOW**
`src/pysimbay/api.py:82` — nested mutables in `state` can be mutated downstream and leak back into the caller's `step`. Use a deep copy or document that state must be treated as immutable.

---

## 2. Performance

### 2.1 `_copy_to_device` allocates a fresh Warp array every call — **HIGH**
`src/pysimbay/robot/warp.py:317`

```python
def _copy_to_device(self, destination, values):
    kwargs = {"dtype": wp.float32}
    if self.device is not None:
        kwargs["device"] = self.device
    source = wp.array(values, **kwargs)   # new device allocation every call
    wp.copy(destination, source)
```

Called from `apply_control` / `move_joints` / `move_gripper` — i.e. on every step. Each call allocates a new GPU buffer and frees it, churning the allocator on the hottest path in the system.

**Fix:** Pre-allocate a persistent transfer buffer per destination shape in `__init__` and `assign()` into it, or copy host→device directly without the intermediate.

### 2.2 Redundant GPU→host syncs per observation — **HIGH**
`src/pysimbay/robot/warp.py:176-196`

Each of `get_joints_pos`, `get_joints_vel`, `get_torque_reads`, `get_force_reads` calls `sync_host()`, which does a blocking `wp.synchronize()` + `mjw.get_data_into(...)`. Reading a full observation therefore forces **4+ separate GPU stalls** for data that could be pulled once.

**Fix:** Sync once per step, then have the individual getters read already-synced host arrays. `read_observation()` should `sync_host()` exactly once and call non-syncing helpers.

### 2.3 Per-step resource sampling forces GPU sync — **HIGH**
`src/pysimbay/resources.py` (`sample()` → `read_gpu_stats()`), called every step from `local.py`, `ray_controller.py`, and `ray_worker.py`.

`read_gpu_stats()` walks Torch → Warp → pynvml → `nvidia-smi` subprocess. Several of these force a device sync, and the `nvidia-smi` fallback spawns a subprocess — all on the per-step path. This is observability overhead distorting the very thing it measures.

**Fix:** Make GPU/CPU sampling opt-in (default off) and cache which reader succeeded on first call so the fallback chain runs once, not every step. Sample at coarse intervals or only at finalization.

### 2.4 `set_body_masses_from_particles` rebuilds model constants — **HIGH (verify at scale)**
`src/pysimbay/robot/warp.py:241`

Reassigning `warp_model.body_mass` and calling `mjw.set_const(...)` recomputes derived model constants. If this is invoked per particle-update in the filter loop, it dominates runtime. Confirm whether `mujoco_warp` exposes an in-place mass update that avoids the `set_const` recompute; if not, batch it so it happens once per step, not per particle.

### 2.5 Repeated `np.ascontiguousarray` and concat — **MEDIUM**
- `filter/worker.py` re-runs `np.ascontiguousarray` in `predict`/`set_weights`/`set_state`; `filter/ray.py:83-84` does it again on data already made contiguous in `api.py`. Convert once at the boundary.
- `_gather()` (`ray_controller.py`) and `_gather_particles()` (`local.py`) `np.concatenate` every step. Acceptable, but worth a pre-allocated buffer if profiling shows it.

### 2.6 Unbounded history growth — **MEDIUM**
`filter/local.py` `record()` appends `.copy()` of particles/weights/estimate every step with no bound. At 1M particles × 100 steps this is ~10 GB resident. Make history opt-in or bounded (deque / down-sampled), and document the memory model.

### 2.7 Per-dimension Prometheus writes per step — **MEDIUM**
`src/pysimbay/diagnostics.py:235` emits `estimate_mean`/`estimate_std` as one labelled gauge **per dimension, per step**. High-dimensional state explodes cardinality and adds O(dim) locked map writes to the hot path. Gate behind a flag and/or cap dimensions.

---

## 3. Repo hygiene — things that must be REMOVED

### 3.1 7.1 GB binary in the working tree — **BLOCKER**
`pysimbay-ray.tar` (7,594,923,520 bytes, untracked).

A 7 GB tarball must never reach the repo. If it has already been committed anywhere in history it will permanently bloat every clone.

**Fix:** Delete it, add to `.gitignore`, and confirm it's absent from history (`git log --all -- pysimbay-ray.tar`).

### 3.2 Committed demo output & plots — **BLOCKER**
`demo/out/` (logs, PNGs, scaling artifacts) and any `saved_plots/` are runtime outputs, not source. `demo/out/logs/manual_p500_s1.log` is already showing as modified in `git status`.

**Fix:** `git rm -r --cached`, add to `.gitignore`.

### 3.3 `.gitignore` is too thin — **MEDIUM**
Currently only `__pycache__`, `.venv`, `.agents`, `.claude`. Add: `*.egg-info/`, `build/`, `dist/`, `.pytest_cache/`, `.mypy_cache/`, `.coverage`, `demo/out/`, `saved_plots/`, `*.tar`, and the cluster env file (below).

---

## 4. Leaked infrastructure & secrets

### 4.1 Hardcoded in-cluster service endpoints as defaults — **BLOCKER**
- `src/pysimbay/metrics.py:38`
  `DEFAULT_PROMETHEUS_URL = "http://prometheus-kube-prometheus-prometheus.prometheus-system.svc.cluster.local:9090"`
- `src/pysimbay/tracing.py:46`
  `DEFAULT_OTLP_ENDPOINT = "http://tempo.observability.svc.cluster.local:4318"`

A public library should not default to one org's internal Kubernetes topology. These leak infra layout and silently fail (or worse, attempt connections) for every other user.

**Fix:** Default to `None` (exporter disabled) or `localhost`. Require explicit opt-in via env var / config. Document it.

### 4.2 Real IPs / credential-shaped strings in scripts & cluster env — **BLOCKER**
Reviewer flagged a real internal IP (`10.10.6.44`) and a key-shaped example (`K10abc…`) in `scripts/` and a `cluster.env`-style file with `HEAD_IP` / `WORKER_IPS`.

**Fix:** Replace with placeholders (`<HEAD_IP>`, `<SSH_KEY_PATH>`), move real values to a git-ignored `.env`, ship a committed `.env.example`. Rotate the key if it was ever a real one.

---

## 5. Observability belongs opt-in, not baked in

`setup_observability()` is called unconditionally inside the Ray actor constructors (`ray_controller.py`, `ray_worker.py`), and `@trace_methods` wraps every method of the Warp robot with OTel spans. For a library this is backwards — the consumer should decide whether to pay for tracing/metrics.

- **HIGH:** Make `setup_observability()` caller-initiated, not forced in actor `__init__`.
- **MEDIUM:** Make `@trace_methods` opt-in; document the per-call overhead.
- **LOW:** `tracing.py` imports Ray's tracing helper only to disable it, in three places, and defines several unused env-var constants (`RAY_OTLP_ENDPOINT_ENV`, `RAY_OTLP_PROTOCOL_ENV`, `RAY_TRACING_STARTUP_HOOK`). Remove the dead Ray-tracing path and unused constants.
- **MEDIUM:** Replace the blanket `except Exception: pass` blocks in `resources.py` with `logger.debug(...)` so failures are diagnosable.

---

## 6. Packaging & public API

### 6.1 The test suite is stale and does not run — **BLOCKER**
`tests/test_public_api.py` and `tests/test_runner_api.py` import an API that no longer exists:

```python
from pysimbay import BackendSettings, BaseMeasurementModel, BaseMotionModel
from pysimbay import FilterInput, ParticleFilterRegularized, ProblemAdapter, SceneSpec
from pysimbay.estimation import ParticleFilterWorker
from pysimbay.estimation.distributed import shard_sizes
```

Both fail at import (`ImportError: cannot import name 'BackendSettings'`). Only `test_metrics.py` and `test_optional_dependency_imports.py` import cleanly. **Effective coverage of the core filtering/resampling/likelihood logic is near zero.** Shipping a 1.0 whose tests don't even import is the strongest single signal of not-ready.

**Fix:** Delete or rewrite the stale tests against the real API, then build out coverage for: weight update (incl. underflow), resampling + ancestry reorder on **both** backends, shard-size math, and the local-vs-distributed equivalence.

### 6.2 Heavy deps are mandatory — **MEDIUM**
`pyproject.toml` hard-requires `matplotlib`, `pandas`, and `ray[client]`. `matplotlib` is used only by `benchmark_plots.py`; `pandas` isn't imported by core at all; Ray is only needed for the distributed backend.

**Fix:** Move to extras:
```toml
[project.optional-dependencies]
distributed = ["ray[client]>=2.55.1,<3.0.0"]
plotting    = ["matplotlib>=3.10.9,<4.0.0", "pandas>=2.3.3,<3.0.0"]
```
Add upper bounds (matplotlib currently has none).

### 6.3 `examples/` and `benchmark_plots.py` ship inside the package — **MEDIUM**
`src/pysimbay/examples/{mass,position_2d}.py` are domain-specific problem implementations and `src/pysimbay/benchmark_plots.py` is analysis tooling with a hard top-level `import matplotlib`. None belong in the importable core surface.

**Fix:** Move examples and plotting to a top-level `examples/`/`tools/` dir outside the wheel, or gate plotting behind the `plotting` extra with a lazy import. (Note: `MassProblem` is referenced by `demo/demo_mass.py`, so move it deliberately and update that import.)

### 6.4 Missing GA table-stakes — **BLOCKER (collectively)**
- No `LICENSE` file.
- No `src/pysimbay/py.typed` marker — the library is fully annotated but downstream type-checkers won't use the hints (PEP 561).
- No `CHANGELOG.md`.
- No CI (`.github/workflows/`) for test + ruff + mypy.

### 6.5 `RayFilter` not exported from `pysimbay.filter.__all__` — **MEDIUM**
The distributed backend is invisible to `from pysimbay.filter import *` and to docs. Add it.

---

## 7. Build & deployment drift

- **HIGH —** `Makefile` references files deleted in this migration (`cluster/raycluster.yaml`, the ingress YAMLs) and still calls `poetry install --with dev` although the project is on `uv` (`uv.lock` present). `make install-dev` / `make cluster-apply` will fail. Update to `uv sync --dev` and `cluster/pysimbay_cluster.yaml`.
- **HIGH —** `Dockerfile` sets a triple, hardcoded `PYTHONPATH=/serve_app/pysimbay/src:/serve_app:/serve_app/src`. Once the package is `uv sync`'d this is fragile and redundant; rely on the installed package.
- **MEDIUM —** README says `uv venv --python 3.12` while the project pins 3.10 (`.python-version`, `requires-python`); also a "becuase" typo and informal phrasing in the intro. Fix the version and tighten the copy.
- **LOW —** `Makefile` hardcodes a personal Docker repo (`marianascosta`); parameterize via env.

---

## 8. Smaller removals & cleanups

| Item | File | Severity |
|---|---|---|
| `RealRobot` (ROS2/Franka hardware controller) ships in the package but isn't in `__all__` and is out of scope for a filter library | `robot/real.py` | MEDIUM — move to a separate integration package or mark clearly experimental |
| Hardcoded Franka home pose duplicated instead of using `FRANKA_HOME_QPOS` | `simulation/mujoco.py:49` | MEDIUM |
| Hardcoded gravity `9.80665` inside the "problem-agnostic" likelihood | `likelihood.py:104,108` | HIGH — push the domain constant into the `Problem`, not the generic likelihood |
| Unused `dt2` param on `move_trajectory[_async]` (both robots) | `robot/warp.py`, `robot/mujoco.py` | LOW |
| Dead `DEFAULT_OBJECT_PROPS2` | `utils/constants.py` | LOW |
| Debug helpers `print_object_pos`, `consume_sync_metrics` on the public robot | `robot/warp.py` | LOW — make private or remove |
| Magic numbers `1e-8` (covariance reg), `1e-12` (variance/bandwidth floors) undocumented | `likelihood.py:49,89,136` | LOW — name/document them |

---

## Consolidated GA checklist

**Blockers (must clear before GA):**
- [ ] Remove `time.sleep(1.0)` from the run loop (`api.py:85`)
- [ ] Implement (or `NotImplementedError`) `WarpSimulation.reorder_state` (`simulation/warp.py:110`)
- [ ] Delete `pysimbay-ray.tar` (7.1 GB) + scrub history; `.gitignore` it
- [ ] Remove committed `demo/out/` and `saved_plots/`
- [ ] Default observability endpoints to off/localhost (`metrics.py:38`, `tracing.py:46`)
- [ ] Remove real IPs / credential-shaped strings from scripts & cluster env; rotate if real
- [ ] Fix or remove stale test suite (`test_public_api.py`, `test_runner_api.py`) and add real coverage
- [ ] Add `LICENSE`, `py.typed`, `CHANGELOG.md`

**High:**
- [ ] Log-space weight update (`likelihood.py:20`)
- [ ] Reuse Warp transfer buffer (`_copy_to_device`)
- [ ] Single GPU sync per observation
- [ ] Make per-step resource sampling opt-in + cache reader
- [ ] Verify/avoid `set_const` recompile in `set_body_masses_from_particles`
- [ ] Make `setup_observability()` caller-initiated
- [ ] Move gravity constant out of the generic likelihood
- [ ] Fix `Makefile` (uv, cluster file) and `Dockerfile` PYTHONPATH
- [ ] CI: test + ruff + mypy

**Medium / Low:** dependency extras, history bounding, Prometheus cardinality, `RayFilter` export, `examples/`+`benchmark_plots` relocation, README/version fixes, and the cleanup table above.

---

### Bottom line
The architecture is sound and the recent lazy-import/module-split work is the right direction. What stands between this and GA is **discipline, not redesign**: one hot-path sleep, one silently-broken GPU code path, a numerically fragile weight update, a 7 GB artifact, leaked infra defaults, and a test suite that doesn't import. All are mechanical fixes. Clear the blocker list and the high list, and this is releasable.
