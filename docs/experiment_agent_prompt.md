Objective

Run the mass-estimation demo under three GPU/actor layouts and record runtime, GPU usage, GPU memory usage, and estimation output.

The experiment only changes these three environment variables:

NUM_PARTICLES
PARTICLES_PER_ACTOR
GPU_PER_ACTOR

Everything else is fixed.

Fixed Environment

Use this for every run:

EXECUTION=distributed
NUM_CPUS_PER_ACTOR=1.0
NUM_FILTER_STEPS=250
HEADLESS=true
SHOW_PLOT=false
OUTPUT_DIR=demo/out/scaling
EXPERIMENT_LOG_DIR=demo/out/scaling/logs
EXPERIMENTS_LOG_PATH=demo/out/scaling/experiments_log.md
Runs To Execute

Run each configuration 3 times.

E1 — One actor, one full GPU
GPU_PER_ACTOR=1.0
PARTICLES_PER_ACTOR = NUM_PARTICLES

Run:

NUM_PARTICLES=400   PARTICLES_PER_ACTOR=400   GPU_PER_ACTOR=1.0
NUM_PARTICLES=600   PARTICLES_PER_ACTOR=600   GPU_PER_ACTOR=1.0
NUM_PARTICLES=800   PARTICLES_PER_ACTOR=800   GPU_PER_ACTOR=1.0
NUM_PARTICLES=1000  PARTICLES_PER_ACTOR=1000  GPU_PER_ACTOR=1.0
NUM_PARTICLES=1200  PARTICLES_PER_ACTOR=1200  GPU_PER_ACTOR=1.0
E2 — Two actors sharing one GPU
GPU_PER_ACTOR=0.5
NUM_PARTICLES = 2 × PARTICLES_PER_ACTOR

Run:

NUM_PARTICLES=800   PARTICLES_PER_ACTOR=400   GPU_PER_ACTOR=0.5
NUM_PARTICLES=1200  PARTICLES_PER_ACTOR=600   GPU_PER_ACTOR=0.5
NUM_PARTICLES=1600  PARTICLES_PER_ACTOR=800   GPU_PER_ACTOR=0.5
NUM_PARTICLES=2000  PARTICLES_PER_ACTOR=1000  GPU_PER_ACTOR=0.5
NUM_PARTICLES=2400  PARTICLES_PER_ACTOR=1200  GPU_PER_ACTOR=0.5
E3 — Two actors, one full GPU each
GPU_PER_ACTOR=1.0
NUM_PARTICLES = 2 × PARTICLES_PER_ACTOR

Run:

NUM_PARTICLES=800   PARTICLES_PER_ACTOR=400   GPU_PER_ACTOR=1.0
NUM_PARTICLES=1200  PARTICLES_PER_ACTOR=600   GPU_PER_ACTOR=1.0
NUM_PARTICLES=1600  PARTICLES_PER_ACTOR=800   GPU_PER_ACTOR=1.0
NUM_PARTICLES=2000  PARTICLES_PER_ACTOR=1000  GPU_PER_ACTOR=1.0
NUM_PARTICLES=2400  PARTICLES_PER_ACTOR=1200  GPU_PER_ACTOR=1.0
Total Workload
3 layouts × 5 particle configurations × 3 repetitions = 45 runs
Command Template

For each run:

PYTHONPATH=src \
EXECUTION=distributed \
NUM_CPUS_PER_ACTOR=1.0 \
NUM_FILTER_STEPS=250 \
HEADLESS=true \
SHOW_PLOT=false \
NUM_PARTICLES=$NUM_PARTICLES \
PARTICLES_PER_ACTOR=$PARTICLES_PER_ACTOR \
GPU_PER_ACTOR=$GPU_PER_ACTOR \
OUTPUT_DIR=demo/out/scaling \
EXPERIMENT_LOG_DIR=demo/out/scaling/logs \
EXPERIMENTS_LOG_PATH=demo/out/scaling/experiments_log.md \
.venv/bin/python demo/demo_mass.py

Save stdout and stderr for every execution to a unique log file under:

demo/out/scaling/logs/
Validation

After every run, verify:

grep "EXPERIMENT_RUN_RESULT" demo/out/scaling/logs/<run-log>.log

Also verify that the experiment tracker was updated:

grep "<run-id>" demo/out/scaling/experiments_log.md

Do not mark a run complete unless both checks pass.

Completion Criteria

The task is complete only when:

45 runs have completed
45 log files exist
each log contains EXPERIMENT_RUN_RESULT
experiments_log.md contains all completed runs
failed or suspicious runs are listed explicitly