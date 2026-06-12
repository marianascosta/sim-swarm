# Simbay — Dataflow Specification

## GPU-Accelerated Bayesian Inference over MuJoCo Warp

---

## 1. Purpose

This document specifies the end-to-end dataflow of the Simbay system.

Simbay is both:

* a deterministic software execution pipeline
* a Sequential Monte Carlo (SMC) Bayesian inference system over physics simulation

It estimates latent physical parameters (e.g. mass) by comparing:

```text
measured wrench (z_t)
vs
simulated wrench (ẑ_i)
```

across a particle ensemble.

---

## 2. Core Variables (Canonical Specification)

All implementations must adhere to the following definitions.

### 2.1 Control Input

```text
u_t ∈ ℝ^d
```

Robot joint command vector applied to:

* physical system (CPU)
* all simulated particles (GPU)

---

### 2.2 Observation

```text
z_t ∈ ℝ^6
```

Measured wrench:

```text
[Fx, Fy, Fz, Tx, Ty, Tz]
```

Source:

* MuJoCo sensors (CPU)

---

### 2.3 Particle Parameter

```text
x_i
```

Static latent hypothesis (e.g. mass):

```text
x_i = m_i ∈ [0, 3] kg
```

---

### 2.4 Simulation State (CRITICAL)

```text
s_i
```

Full MuJoCo state per particle:

* qpos
* qvel
* actuator state
* contact state
* integrator state

Invariant:

```text
(x_i, s_i) must remain consistent at all times
```

---

### 2.5 Predicted Observation

```text
ẑ_i ∈ ℝ^6
```

Simulated wrench per particle from Warp batched dynamics.

---

### 2.6 Particle Weights

```text
w_i
```

Importance weights stored in log-space for numerical stability.

---

### 2.7 Resampling Indices

```text
a_i
```

Ancestor mapping after resampling.

---

### 2.8 Posterior Estimate

```text
m_t = Σ w_i x_i
```

---

## 3. System Architecture (Dataflow View)

```text
u_t
 ↓
CPU Robot (MuJoCo)
 ↓
z_t
 ↓
Likelihood(z_t, ẑ_i)
 ↑
GPU Simulation (Warp)
 ↑
(x_i, s_i)
```

---

## 4. Execution Phases

### 4.1 Warm-up Phase

Initialisation:

```text
CPU → GPU:
MuJoCo model → Warp Anys → batched particle states s_i
```

Responsibilities:

* GPU kernel compilation
* memory allocation
* particle state initialisation

---

### 4.2 Replay Phase (State Alignment)

Purpose:

* synchronise simulation state with robot trajectory
* no inference performed

Loop:

```text
robot.step(u_t)   (CPU)
env.step(u_t)     (GPU)
```

Properties:

* no likelihood evaluation
* no weight updates
* no resampling

Invariant:

```text
∀ i: s_i aligned with robot state at inference start
```

---

### 4.3 Run Phase (Inference Loop)

Core SMC execution loop.

---

## 5. Per-Step Dataflow (Critical Path)

### Step 1 — Control Execution

```text
CPU:
robot.step(u_t)
```

---

### Step 2 — Observation Acquisition

```text
CPU:
z_t ← sensors
```

---

### Step 3 — GPU Propagation

```text
GPU:
for all particles i:
    apply x_i, s_i, u_t
    simulate dynamics
```

Output:

```text
ẑ_i ∈ ℝ^(N × 6)
```

---

### Step 4 — GPU → CPU Synchronisation

Transfer:

```text
ẑ_i (device → host)
```

Barrier:

* GPU completion required before inference

---

### Step 5 — Likelihood Computation

```text
ℓ_i = exp( - || z_t - ẑ_i ||² / R )
```

Where:

* R = observation covariance

---

### Step 6 — Weight Update (Log Domain)

```text
log w_i ← log w_i + log(ℓ_i)

normalise:
log w_i ← log w_i - max(log w)
w_i = exp(log w_i)
```

---

### Step 7 — Effective Sample Size (ESS)

```text
ESS = 1 / Σ w_i²
```

---

### Step 8 — Conditional Resampling

If:

```text
ESS < τ
```

Then:

```text
a_i = resample(w_i)
```

---

### Step 9 — CPU → GPU State Reordering

```text
env.resample_states(a_i)
```

Effect:

```text
x_i ← x_{a_i}
s_i ← s_{a_i}
```

---

### Step 10 — State Estimate

```text
m_t = Σ w_i x_i
```

---

## 6. Full Pipeline View

```text
CPU: u_t → robot.step()
CPU: z_t ← sensors

GPU: simulate(x_i, s_i, u_t)
↓
ẑ_i → CPU

CPU:
  likelihood(z_t, ẑ_i)
  weight update

if ESS < τ:
  resample
  CPU → GPU reorder

CPU:
  posterior estimate m_t
```

---

## 7. Synchronisation Boundaries

### 7.1 GPU → CPU

Trigger:

* predicted wrench retrieval

Cost:

* O(N) transfer

---

### 7.2 CPU → GPU

Trigger:

* resampling event

Cost:

* state permutation / reorder

---

## 8. System Invariants

### 8.1 State Consistency

```text
(x_i, s_i) represent a single coherent world hypothesis
```

Violation ⇒ invalid physics likelihoods

---

### 8.2 Weight Alignment

Post-resampling:

```text
w_i must correspond to correct particle index
```

---

### 8.3 Numerical Validity

```text
ẑ_i must be finite
```

Else:

```text
ℓ_i = 0 (log ℓ_i = -∞)
```

---

## 9. Failure Modes

### 9.1 State Divergence

If:

```text
s_i not updated during resampling
```

Then:

* parameter–state mismatch
* corrupted inference
* filter collapse

---

### 9.2 Numerical Instability

Sources:

* contact divergence
* integrator instability

Handling:

```text
invalidate particle
```

---

### 9.3 Weight Collapse

Symptom:

* low particle diversity

Mitigation:

* ESS-based resampling

---

## 10. Performance Model

Dominant compute cost:

```text
GPU simulation >> CPU resampling >> likelihood evaluation
```

Typical timing:

* propagation: ~35 ms
* likelihood: ~1 ms
* resampling: ~8 ms

---

## 11. Conceptual Models

### 11.1 Software Model

```text
deterministic pipeline:
input → transform → output
```

---

### 11.2 Bayesian Model

```text
u_t → world → z_t
u_t → hypothesis ensemble → ẑ_i

comparison → posterior update → hypothesis refinement
```

---

## 12. System Summary

Simbay is:

> A tightly coupled CPU–GPU Sequential Monte Carlo system where physics simulation is embedded inside the inference loop.

Core properties:

* synchronous execution model
* batched GPU physics simulation
* CPU-driven inference logic
* strict state–weight coupling invariants

---

## 13. Scalability Roadmap

To reduce synchronisation overhead:

* move likelihood computation to GPU
* migrate weights to GPU
* implement GPU-native resampling
* minimise CPU↔GPU transfers to O(1) per step

---
