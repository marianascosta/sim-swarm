# Simbay — Engineering TODOs & Experimental Roadmap

## Purpose

This document defines the **next engineering actions and experiments** required to:

- reduce latency
- improve scalability (10⁴–10⁶ particles)
- increase robustness under instability
- validate architectural changes against estimation quality

All changes must be evaluated along two axes:

```text
1. Throughput (steps/sec, particle-steps/sec)
2. Estimation quality (error, convergence speed, stability)
````

---

## 1. GPU Likelihood Evaluation

### Objective

Eliminate GPU → CPU transfer of `ẑ_i` by computing likelihood directly on GPU.

### Hypothesis

```text
Moving likelihood to GPU reduces step latency without degrading estimation accuracy.
```

### Implementation

* Implement CUDA/Warp kernel:

```text
ℓ_i = exp( - || z_t - ẑ_i ||² / R )
```

* Keep weights on GPU (optional phase 2)
* Transfer only:

  * ESS
  * final estimate

---

### Metrics to Capture

* time per step (ms)
* GPU utilization (%)
* device → host transfer volume (bytes)
* ESS trajectory
* convergence error vs baseline

---

### Benchmark Protocol

Run with:

* N = [100, 400, 1000, 5000]
* same seed
* identical trajectory

Compare:

```text
CPU likelihood vs GPU likelihood
```

---

### Risks

* floating point drift (GPU vs CPU)
* numerical instability in exp/log
* reduction precision (ESS computation)

---

## 2. GPU Weight Update (Full Inference on Device)

### Objective

Remove CPU from inner loop entirely.

### Scope

Move to GPU:

* log weights
* normalization
* ESS computation

---

### Hypothesis

```text
Keeping weights on GPU removes sync barrier and improves throughput at large N.
```

---

### Required Components

* parallel reduction (sum, max)
* log-sum-exp stabilization
* ESS kernel

---

### Metrics

* kernel time breakdown
* occupancy
* numerical drift vs CPU baseline

---

### Failure Modes

* underflow/overflow
* divergence in weight normalization
* silent NaN propagation

---

## 3. GPU Resampling

### Objective

Eliminate CPU → GPU sync during resampling.

---

### Methods to Evaluate

#### A. Systematic Resampling (Parallel)

* prefix sum (CDF)
* parallel search

#### B. Multinomial Resampling

* simpler but noisier

#### C. Stratified / Residual

* variance reduction

---

### Hypothesis

```text
GPU-native resampling reduces latency and enables full device-side pipeline.
```

---

### Metrics

* resampling time (ms)
* particle diversity post-resample
* variance vs CPU method

---

### Critical Validation

Ensure invariant:

```text
(x_i, s_i) consistency is preserved after resampling
```

---

## 4. Lazy / Batched Resampling

### Objective

Reduce frequency of expensive resampling operations.

---

### Experiment Variants

* resample every K steps (K = 2, 5, 10)
* adaptive threshold scaling
* ESS smoothing

---

### Hypothesis

```text
Less frequent resampling improves throughput with minimal impact on accuracy.
```

---

### Metrics

* steps/sec
* convergence time
* final estimation error
* particle degeneracy (ESS)

---

### Risks

* particle collapse
* loss of diversity
* delayed recovery from wrong hypotheses

---

## 5. Async Pipeline / Overlap Execution

### Objective

Overlap CPU and GPU work to hide latency.

---

### Strategy

* double buffer `ẑ_i`
* run:

```text
GPU(t) || CPU(t-1)
```

---

### Constraints

* cannot overlap across resampling boundary
* requires careful stream management

---

### Metrics

* idle GPU time
* CPU wait time
* end-to-end latency

---

### Risks

* race conditions
* stale data usage
* debugging complexity

---

## 6. Multi-Step Rollout (Amortization)

### Objective

Reduce sync frequency by batching simulation steps.

---

### Approach

```text
simulate K steps → compute likelihood once
```

---

### Hypothesis

```text
Fewer syncs → higher throughput but lower correction frequency.
```

---

### Metrics

* steps/sec
* convergence delay
* steady-state error

---

### Risks

* filter lag
* divergence under fast dynamics

---

## 7. Warp Stability Investigation

### Objective

Understand and reduce invalid particle states.

---

### Metrics

* % invalid particles per step
* NaN occurrences
* contact instability frequency

---

### Experiments

* vary timestep (dt)
* vary solver iterations
* clamp forces / velocities
* perturbation magnitude (σ)

---

### Output

* stability vs performance curve

---

## 8. Replay Phase Optimization

### Problem

Replay is slower than inference phase.

---

### Hypothesis

```text
Replay inefficiency is due to unnecessary CPU/GPU synchronization.
```

---

### Experiments

* batch replay steps
* remove unnecessary sensor reads
* GPU-only replay path

---

### Metrics

* replay steps/sec
* total runtime impact

---

## 9. Scaling Study (Primary Goal)

### Objective

Validate scaling toward:

```text
N = 10⁴ – 10⁶ particles
```

---

### Dimensions

* particles
* GPU memory usage
* throughput
* accuracy

---

### Output

* scaling curves:

  * particles vs time
  * particles vs memory
  * particles vs error

---

## 10. Observability & Instrumentation

### Required Metrics (per step)

* total step time
* propagation time
* likelihood time
* resampling time
* GPU utilization
* memory usage
* ESS
* invalid particle ratio

---

### Required Tracing

* GPU kernel spans
* sync boundaries
* resampling events

---

## 11. Benchmark Definition (Canonical)

All experiments must report:

```text
- steps/sec
- particle-steps/sec
- time per step (ms)
- final error (%)
- convergence time (steps)
- ESS curve
```

---

## 12. Acceptance Criteria

A change is valid only if:

```text
- throughput improves
AND
- estimation error does not degrade significantly
```

---

## 13. Priority Order

1. GPU likelihood
2. GPU weight update
3. GPU resampling
4. Lazy resampling
5. Async pipeline
6. Multi-step rollout
7. Stability improvements
8. Scaling validation

