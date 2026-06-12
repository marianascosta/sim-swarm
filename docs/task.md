For every run, set:

EXECUTION=distributed
NUM_CPUS_PER_ACTOR=1.0
NUM_FILTER_STEPS=250
HEADLESS=true
SHOW_PLOT=false
PYTHONHASHSEED=$SEED
SEED=$SEED
Exercises
Exercise 1 — baseline: 1 actor, 1 full GPU

Purpose: measure single-actor scaling.

For each p in [400, 600, 800, 1000, 1200] and each sample:

EXPERIMENT_ID=E1
NUM_ACTORS=1
GPU_PER_ACTOR=1.0
PARTICLES_PER_ACTOR=$p
NUM_PARTICLES=$p

Run names:

E1_p400_s1, E1_p400_s2, E1_p400_s3
E1_p600_s1, E1_p600_s2, E1_p600_s3
E1_p800_s1, E1_p800_s2, E1_p800_s3
E1_p1000_s1, E1_p1000_s2, E1_p1000_s3
E1_p1200_s1, E1_p1200_s2, E1_p1200_s3
Exercise 2 — same GPU: 2 actors sharing 1 GPU

Purpose: measure contention when two actors share one GPU.

For each p and each sample:

EXPERIMENT_ID=E2
NUM_ACTORS=2
GPU_PER_ACTOR=0.5
PARTICLES_PER_ACTOR=$p
NUM_PARTICLES=$((2 * p))

Run names:

E2_p400_s1, E2_p400_s2, E2_p400_s3
E2_p600_s1, E2_p600_s2, E2_p600_s3
E2_p800_s1, E2_p800_s2, E2_p800_s3
E2_p1000_s1, E2_p1000_s2, E2_p1000_s3
E2_p1200_s1, E2_p1200_s2, E2_p1200_s3
Exercise 3 — distributed GPUs: 2 actors, 1 full GPU each

Purpose: measure scaling when actors do not share a GPU.

For each p and each sample:

EXPERIMENT_ID=E3
NUM_ACTORS=2
GPU_PER_ACTOR=1.0
PARTICLES_PER_ACTOR=$p
NUM_PARTICLES=$((2 * p))

Run names:

E3_p400_s1, E3_p400_s2, E3_p400_s3
E3_p600_s1, E3_p600_s2, E3_p600_s3
E3_p800_s1, E3_p800_s2, E3_p800_s3
E3_p1000_s1, E3_p1000_s2, E3_p1000_s3
E3_p1200_s1, E3_p1200_s2, E3_p1200_s3
Deterministic comparison rule

Compare only runs with the same p and sample.

Example:

E2_p1000_s1 vs E3_p1000_s1

Both must have:

NUM_PARTICLES=2000
PARTICLES_PER_ACTOR=1000
NUM_ACTORS=2
SEED=2026061101

Only GPU_PER_ACTOR changes:

E2: GPU_PER_ACTOR=0.5
E3: GPU_PER_ACTOR=1.0

Therefore, estimation should be the same or numerically very close. GPU utilisation and memory behaviour are the measured variables.

Total workload
3 exercises × 5 particle sizes × 3 samples = 45 runs

Minimum output per run:

run_id
experiment_id
sample_id
num_particles
particles_per_actor
num_actors
gpu_per_actor
start_date
end_date
duration_seconds
final_mass_estimate
absolute_error
relative_error
output_dir