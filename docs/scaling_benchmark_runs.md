# PySimbay Scaling Benchmark Runs

Use one physical GPU per driver job. Set `PYSIMBAY_CONTROL_DEADLINE_MS` to the
control deadline you need to satisfy before starting each run.

Record at least these fields for every run:

- `run_id`
- `num_particles`
- `shard_size`
- `num_shards`
- `num_gpus_per_actor`
- `step_time_ms`
- `throughput_particles_per_s`
- `process_rss_bytes`
- `particle_state_bytes`
- `deadline_margin_ms`
- `deadline_met`

For each configuration, run one warmup pass and then at least 30 measured
control steps. Keep the model, control policy, observation source, Ray cluster,
GPU type, and deadline fixed across the comparison.

## 1. N Scaling

Hold shard size and GPU fraction fixed:

- `P = 500`
- `num_gpus_per_actor = 0.25`

Runs:

| run_id | num_particles | shard_size | num_gpus_per_actor | expected_num_shards |
|---|---:|---:|---:|---:|
| n-0100-p500-g025 | 100 | 500 | 0.25 | 1 |
| n-0250-p500-g025 | 250 | 500 | 0.25 | 1 |
| n-0500-p500-g025 | 500 | 500 | 0.25 | 1 |
| n-1000-p500-g025 | 1000 | 500 | 0.25 | 2 |
| n-2000-p500-g025 | 2000 | 500 | 0.25 | 4 |
| n-4000-p500-g025 | 4000 | 500 | 0.25 | 8 |
| n-8000-p500-g025 | 8000 | 500 | 0.25 | 16 |
| n-12000-p500-g025 | 12000 | 500 | 0.25 | 24 |

Compare:

- latency vs `N`
- throughput vs `N`
- RSS and particle-state bytes vs `N`
- largest `N` where p95 `step_time_ms <= PYSIMBAY_CONTROL_DEADLINE_MS`

## 2. Largest N Within One-GPU Deadline

Use the best `P` and GPU fraction found in the sweeps below. Then binary search
around the largest passing `N`.

Start from:

| run_id | num_particles | shard_size | num_gpus_per_actor |
|---|---:|---:|---:|
| deadline-8000 | 8000 | best P | best fraction |
| deadline-12000 | 12000 | best P | best fraction |
| deadline-16000 | 16000 | best P | best fraction |
| deadline-20000 | 20000 | best P | best fraction |

If the first failing value is `N_fail` and previous pass is `N_pass`, run:

| run_id | num_particles |
|---|---:|
| deadline-mid-1 | `(N_pass + N_fail) / 2` |
| deadline-mid-2 | next midpoint |
| deadline-mid-3 | next midpoint |

Report the largest passing `N` by p95 latency, not by mean latency.

## 3. Shard Size P Sweep

Hold `N` and GPU fraction fixed:

- `N = 4000`
- `num_gpus_per_actor = 0.25`

Runs:

| run_id | num_particles | shard_size | num_gpus_per_actor | expected_num_shards |
|---|---:|---:|---:|---:|
| p-0100-n4000-g025 | 4000 | 100 | 0.25 | 40 |
| p-0250-n4000-g025 | 4000 | 250 | 0.25 | 16 |
| p-0500-n4000-g025 | 4000 | 500 | 0.25 | 8 |
| p-1000-n4000-g025 | 4000 | 1000 | 0.25 | 4 |
| p-2000-n4000-g025 | 4000 | 2000 | 0.25 | 2 |
| p-4000-n4000-g025 | 4000 | 4000 | 0.25 | 1 |

Compare:

- step latency vs `P`
- phase latencies vs `P`
- memory vs `P`
- deadline margin vs `P`

## 4. Fractional-GPU Allocation Sweep

Hold `N` and shard size fixed:

- `N = 4000`
- `P = 500`

Runs:

| run_id | num_particles | shard_size | num_gpus_per_actor | expected_num_shards | expected_total_gpu_allocation |
|---|---:|---:|---:|---:|---:|
| g-0125-n4000-p500 | 4000 | 500 | 0.125 | 8 | 1.0 |
| g-0250-n4000-p500 | 4000 | 500 | 0.25 | 8 | 2.0 |
| g-0500-n4000-p500 | 4000 | 500 | 0.5 | 8 | 4.0 |
| g-1000-n4000-p500 | 4000 | 500 | 1.0 | 8 | 8.0 |

For a strict one-GPU study, only configurations with
`expected_total_gpu_allocation <= 1.0` fit on one GPU without oversubscription.
Use the larger allocation runs only to measure whether more reserved GPU share
changes latency when additional GPUs are available.

## Plotting

After writing run results to CSV, JSON, or JSONL:

```python
from pysimbay import plot_scaling_benchmarks

plot_scaling_benchmarks(
    "outputs/scaling_benchmark.csv",
    "saved_plots/scaling",
)
```

Generated plots:

- `latency_vs_particles.png`
- `throughput_vs_particles.png`
- `memory_vs_particles.png`
- `deadline_margin_vs_particles.png`
- `latency_by_shard_size.png`
- `latency_by_gpu_fraction.png`
