from __future__ import annotations

import logging
import os
import re
import sys
from contextlib import contextmanager

os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")

import time
from datetime import datetime
from datetime import timezone
from pathlib import Path

import matplotlib
import numpy as np

from pysimbay import Backend, Scene, Step, run
from pysimbay.examples.mass import MassProblem


def env_bool(name: str, default: bool) -> bool:
    fallback = "true" if default else "false"
    return os.environ.get(name, fallback).lower() in {"1", "true", "yes", "on"}


SHOW_PLOT = env_bool("SHOW_PLOT", False)
HEADLESS = env_bool("HEADLESS", True)
if not SHOW_PLOT:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


NUM_PARTICLES = int(os.environ.get("NUM_PARTICLES", "1000"))
NUM_FILTER_STEPS = int(os.environ.get("NUM_FILTER_STEPS", "250"))

OBJECT_MASS = float(os.environ.get("OBJECT_MASS", "1.200"))
MIN_MASS = float(os.environ.get("MIN_MASS", "0.800"))
MAX_MASS = float(os.environ.get("MAX_MASS", "1.600"))
MEASUREMENT_NOISE_STD = float(os.environ.get("TORQUE_NOISE_STD", "0.20"))
MASS_SIGMA = float(
    os.environ.get("MASS_TORQUE_STD", str(max(MEASUREMENT_NOISE_STD, 0.20)))
)
MASS_SENSOR = os.environ.get("MASS_SENSOR", "force_norm")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYSIMBAY_PACKAGE = PROJECT_ROOT / "src" / "pysimbay"

EXECUTION = os.environ.get(
    "EXECUTION",
    os.environ.get("PYSIMBAY_EXECUTION", "distributed"),
).lower()
RAY_ADDRESS = os.environ.get(
    "RAY_ADDRESS",
    os.environ.get("PYSIMBAY_RAY_ADDRESS", "ray://127.0.0.1:10001"),
).strip() or None
PARTICLES_PER_ACTOR = int(os.environ.get("PARTICLES_PER_ACTOR", "500"))
NUM_CPUS_PER_ACTOR = float(os.environ.get("NUM_CPUS_PER_ACTOR", "1.0"))
GPU_PER_ACTOR = float(
    os.environ.get(
        "GPU_PER_ACTOR",
        os.environ.get("PYSIMBAY_NUM_GPUS_PER_ACTOR", "0.0"),
    )
)

SEED = os.environ.get("SEED")
RNG_SEED = int(SEED) if SEED is not None else None
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", "demo/out"))
RUN_TIMESTAMP = time.strftime("%Y%m%d_%H%M%S")
RUN_PREFIX = f"{RUN_TIMESTAMP}_new_api_n{NUM_PARTICLES}_steps{NUM_FILTER_STEPS}"
EXPERIMENT_ID = os.environ.get("EXPERIMENT_ID", "manual")
SAMPLE_ID = os.environ.get("SAMPLE_ID")
RUN_ID = os.environ.get("RUN_ID")
EXPERIMENT_LOG_DIR = Path(os.environ.get("EXPERIMENT_LOG_DIR", OUTPUT_DIR / "logs"))
EXPERIMENTS_LOG_PATH = Path(
    os.environ.get("EXPERIMENTS_LOG_PATH", OUTPUT_DIR / "experiments_log.md")
)
G = 9.80665


class MassSensorRobot:

    dt = 0.001

    def __init__(
        self,
        *,
        mass: float,
        sensor: str,
        noise_std: float,
        rng_seed: int | None,
    ) -> None:
        self.mass = float(mass)
        self.sensor = sensor
        self.noise_std = float(noise_std)
        self._rng = np.random.default_rng(rng_seed)
        self.measurements: list[float] = []

    def get_state(self) -> dict:
        return {}

    def get_force_reads(self) -> np.ndarray:
        if self.sensor == "mass_from_force":
            measurement = self._sample(self.mass)
            self.measurements.append(measurement)
            return np.asarray([0.0, 0.0, measurement * G], dtype=float)
        if self.sensor == "force_z":
            measurement = self._sample(self.mass * G)
            self.measurements.append(measurement)
            return np.asarray([0.0, 0.0, measurement], dtype=float)
        if self.sensor == "force_norm":
            measurement = self._sample(self.mass * G)
            self.measurements.append(measurement)
            return np.asarray([0.0, 0.0, measurement], dtype=float)
        return np.zeros(3, dtype=float)

    def get_torque_reads(self) -> np.ndarray:
        if self.sensor == "torque_y":
            measurement = self._sample(self.mass)
            self.measurements.append(measurement)
            return np.asarray([0.0, measurement, 0.0], dtype=float)
        if self.sensor == "torque_z":
            measurement = self._sample(self.mass)
            self.measurements.append(measurement)
            return np.asarray([0.0, 0.0, measurement], dtype=float)
        if self.sensor == "torque_norm":
            measurement = self._sample(self.mass)
            self.measurements.append(measurement)
            return np.asarray([measurement, 0.0, 0.0], dtype=float)
        return np.zeros(3, dtype=float)

    def _sample(self, center: float) -> float:
        if not self.noise_std:
            return float(center)
        return float(center + self._rng.normal(0.0, self.noise_std))


def main() -> None:
    with capture_run_output() as run_log_path:
        started_at = datetime.now(timezone.utc)
        monotonic_start = time.perf_counter()
        robot = build_robot()
        steps = build_steps()
        scene = build_scene()
        backend = build_backend()

        print_experiment_start(started_at, run_log_path)
        print("Initializing new API mass estimation...")
        print(f"[Debug] Ground truth mass: {OBJECT_MASS:.3f} kg")
        print(f"[Debug] Mass prior: [{MIN_MASS:.3f}, {MAX_MASS:.3f}] kg")
        print(f"[Debug] Mass sensor: {MASS_SENSOR}")
        print(f"[Debug] Mass likelihood sigma: {MASS_SIGMA:.3f}")
        print(f"[Debug] Output prefix: {RUN_PREFIX}")
        print(
            f"[Debug] execution={backend.execution} "
            f"ray_address={backend.ray_address or 'none'}"
        )

        result = run(
            robot=robot,
            steps=steps,
            scene=scene,
            backend=backend,
            problem=build_problem(),
        )
        print(
            f"[Debug] run complete after "
            f"{time.perf_counter() - monotonic_start:.3f}s",
            flush=True,
        )

        phase_start = time.perf_counter()
        print("[Debug] printing measurement summary...", flush=True)
        print_measurement_summary(robot.measurements)
        print(
            f"[Debug] measurement summary complete in "
            f"{time.perf_counter() - phase_start:.3f}s",
            flush=True,
        )

        phase_start = time.perf_counter()
        print("[Debug] printing final results...", flush=True)
        print_results(result.estimate)
        print(
            f"[Debug] final results complete in "
            f"{time.perf_counter() - phase_start:.3f}s",
            flush=True,
        )

        plot_path = output_path("mass.png")
        phase_start = time.perf_counter()
        print(f"[Debug] plotting estimation trace to {plot_path}...", flush=True)
        plot_estimation_trace(result.history, plot_path)
        print(
            f"[Debug] plotting complete in {time.perf_counter() - phase_start:.3f}s",
            flush=True,
        )

        phase_start = time.perf_counter()
        print("[Debug] writing experiment result...", flush=True)
        print_experiment_result(
            result.estimate,
            started_at=started_at,
            ended_at=datetime.now(timezone.utc),
            duration_seconds=time.perf_counter() - monotonic_start,
            run_log_path=run_log_path,
        )
        print(
            f"[Debug] experiment result complete in "
            f"{time.perf_counter() - phase_start:.3f}s",
            flush=True,
        )

        phase_start = time.perf_counter()
        print("[Debug] updating experiments log...", flush=True)
        update_experiments_log(run_log_path)
        print(
            f"[Debug] experiments log update complete in "
            f"{time.perf_counter() - phase_start:.3f}s",
            flush=True,
        )


def build_robot() -> MassSensorRobot:
    return MassSensorRobot(
        mass=OBJECT_MASS,
        sensor=MASS_SENSOR,
        noise_std=MEASUREMENT_NOISE_STD,
        rng_seed=RNG_SEED,
    )


def build_steps() -> list[Step]:
    return [Step(control={}) for _ in range(NUM_FILTER_STEPS)]


def build_scene() -> Scene:
    return Scene(
        model="unused.xml",
        object_props={"mass": OBJECT_MASS},
        dt=0.001,
    )


def build_problem() -> MassProblem:
    return MassProblem(
        prior=(MIN_MASS, MAX_MASS),
        sensor=MASS_SENSOR,
        sigma=MASS_SIGMA,
    )


def build_backend() -> Backend:
    ray_address = None if EXECUTION == "local" else RAY_ADDRESS
    return Backend(
        particles=NUM_PARTICLES,
        execution=EXECUTION,
        physics="none",
        particles_per_actor=PARTICLES_PER_ACTOR,
        gpus_per_actor=GPU_PER_ACTOR,
        cpus_per_actor=NUM_CPUS_PER_ACTOR,
        ray_address=ray_address,
        runtime_env=ray_runtime_env(),
    )


def ray_runtime_env() -> dict[str, object] | None:
    if EXECUTION == "local" or RAY_ADDRESS is None:
        return None
    import numpy as _np
    return {
        "py_modules": [str(PYSIMBAY_PACKAGE)],
        "pip": [f"numpy=={_np.__version__}"],
        "env_vars": {"PYTHONUNBUFFERED": "1"},
    }


def print_measurement_summary(measurements: list[float]) -> None:
    values = np.asarray(measurements, dtype=float)
    if values.size == 0:
        return
    print(
        f"[Debug] Measurement mean: {values.mean():.4f}  "
        f"(bias vs truth: {measurement_bias(values.mean()):+.4f})"
    )
    print(
        "[Debug] Measurement p05/p50/p95: "
        f"{np.percentile(values, 5):.3f} / "
        f"{np.percentile(values, 50):.3f} / "
        f"{np.percentile(values, 95):.3f}"
    )


def measurement_bias(mean_measurement: float) -> float:
    if MASS_SENSOR in {"force_z", "force_norm"}:
        return mean_measurement / G - OBJECT_MASS
    return mean_measurement - OBJECT_MASS


def print_results(estimate: np.ndarray) -> None:
    final_mass = float(estimate[0])
    abs_error = abs(final_mass - OBJECT_MASS)
    rel_error = abs_error / OBJECT_MASS

    print("\n" + "=" * 40)
    print("FINAL NEW API MASS ESTIMATION RESULTS")
    print("=" * 40)
    print(f"True Object Mass : {OBJECT_MASS:.3f} kg")
    print(f"Filter Est. Mass : {final_mass:.3f} kg")
    print(f"Absolute Error   : {abs_error:.6f} kg")
    print(f"Relative Error   : {rel_error:.6f}")
    print("=" * 40 + "\n")


def print_experiment_start(started_at: datetime, run_log_path: Path) -> None:
    print(
        format_experiment_log(
            "EXPERIMENT_RUN_START",
            {
                "run_id": experiment_run_id(),
                "experiment_id": EXPERIMENT_ID,
                "sample_id": sample_id(),
                "num_particles": NUM_PARTICLES,
                "particles_per_actor": PARTICLES_PER_ACTOR,
                "num_actors": expected_num_actors(),
                "gpu_per_actor": GPU_PER_ACTOR,
                "seed": SEED or "",
                "start_date": format_timestamp(started_at),
                "output_dir": str(OUTPUT_DIR),
                "log_file": str(run_log_path),
            },
        )
    )


def print_experiment_result(
    estimate: np.ndarray,
    *,
    started_at: datetime,
    ended_at: datetime,
    duration_seconds: float,
    run_log_path: Path,
) -> None:
    final_mass = float(estimate[0])
    abs_error = abs(final_mass - OBJECT_MASS)
    rel_error = abs_error / OBJECT_MASS
    print(
        format_experiment_log(
            "EXPERIMENT_RUN_RESULT",
            {
                "run_id": experiment_run_id(),
                "experiment_id": EXPERIMENT_ID,
                "sample_id": sample_id(),
                "num_particles": NUM_PARTICLES,
                "particles_per_actor": PARTICLES_PER_ACTOR,
                "num_actors": expected_num_actors(),
                "gpu_per_actor": GPU_PER_ACTOR,
                "start_date": format_timestamp(started_at),
                "end_date": format_timestamp(ended_at),
                "duration_seconds": f"{duration_seconds:.6f}",
                "final_mass_estimate": f"{final_mass:.9f}",
                "absolute_error": f"{abs_error:.9f}",
                "relative_error": f"{rel_error:.9f}",
                "output_dir": str(OUTPUT_DIR),
                "log_file": str(run_log_path),
            },
        )
    )


@contextmanager
def capture_run_output():
    EXPERIMENT_LOG_DIR.mkdir(parents=True, exist_ok=True)
    run_log_path = EXPERIMENT_LOG_DIR / f"{safe_filename(experiment_run_id())}.log"
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    with run_log_path.open("a", encoding="utf-8") as log_file:
        print(
            f"\n--- run_log_session start={format_timestamp(datetime.now(timezone.utc))} ---",
            file=log_file,
            flush=True,
        )
        sys.stdout = TeeStream(original_stdout, log_file)
        sys.stderr = TeeStream(original_stderr, log_file)
        try:
            yield run_log_path
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            sys.stdout = original_stdout
            sys.stderr = original_stderr


class TeeStream:
    def __init__(self, *streams) -> None:
        self._streams = streams

    def write(self, data: str) -> int:
        for stream in self._streams:
            stream.write(data)
        return len(data)

    def flush(self) -> None:
        for stream in self._streams:
            stream.flush()

    def isatty(self) -> bool:
        return any(
            getattr(stream, "isatty", lambda: False)()
            for stream in self._streams
        )


def update_experiments_log(run_log_path: Path) -> None:
    result = latest_experiment_result(run_log_path)
    if not result:
        print(f"EXPERIMENT_TRACKER_SKIPPED reason=no_result_line log_file={run_log_path}")
        return

    EXPERIMENTS_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    rows = read_experiment_rows(EXPERIMENTS_LOG_PATH)
    rows[result["run_id"]] = result
    write_experiment_rows(EXPERIMENTS_LOG_PATH, rows)
    print(
        format_experiment_log(
            "EXPERIMENT_TRACKER_UPDATED",
            {
                "run_id": result["run_id"],
                "experiments_log": str(EXPERIMENTS_LOG_PATH),
            },
        )
    )


def latest_experiment_result(run_log_path: Path) -> dict[str, str] | None:
    for line in reversed(run_log_path.read_text(encoding="utf-8").splitlines()):
        if line.startswith("EXPERIMENT_RUN_RESULT "):
            return parse_experiment_log_line(line)
    return None


def parse_experiment_log_line(line: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    for item in line.split()[1:]:
        key, separator, value = item.partition("=")
        if separator:
            fields[key] = value
    return fields


EXPERIMENTS_LOG_COLUMNS = (
    "run_id", "experiment_id", "sample_id", "num_particles",
    "particles_per_actor", "num_actors", "gpu_per_actor",
    "start_date", "end_date", "duration_seconds",
    "final_mass_estimate", "absolute_error", "relative_error",
    "output_dir", "log_file",
)


def read_experiment_rows(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    rows: dict[str, dict[str, str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("| "):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if cells == list(EXPERIMENTS_LOG_COLUMNS):
            continue
        if all(set(cell) <= {"-"} for cell in cells):
            continue
        if len(cells) != len(EXPERIMENTS_LOG_COLUMNS):
            continue
        row = dict(zip(EXPERIMENTS_LOG_COLUMNS, cells, strict=True))
        rows[row["run_id"]] = row
    return rows


def write_experiment_rows(path: Path, rows: dict[str, dict[str, str]]) -> None:
    lines = [
        "# Experiments Log",
        "",
        "| " + " | ".join(EXPERIMENTS_LOG_COLUMNS) + " |",
        "| " + " | ".join("---" for _ in EXPERIMENTS_LOG_COLUMNS) + " |",
    ]
    for run_id in sorted(rows):
        row = rows[run_id]
        lines.append(
            "| "
            + " | ".join(
                markdown_cell(row.get(column, ""))
                for column in EXPERIMENTS_LOG_COLUMNS
            )
            + " |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def markdown_cell(value: str) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def format_experiment_log(event: str, fields: dict[str, object]) -> str:
    values = " ".join(f"{key}={value}" for key, value in fields.items())
    return f"{event} {values}"


def experiment_run_id() -> str:
    if RUN_ID:
        return RUN_ID
    return f"{EXPERIMENT_ID}_p{PARTICLES_PER_ACTOR}_s{sample_id()}"


def sample_id() -> str:
    if SAMPLE_ID:
        return SAMPLE_ID.removeprefix("s")
    if RUN_ID:
        match = re.search(r"(?:^|_)s(?P<sample>\d+)(?:_|$)", RUN_ID)
        if match:
            return match.group("sample")
    return "1"


def expected_num_actors() -> int:
    return int(os.environ.get("NUM_ACTORS", max(1, -(-NUM_PARTICLES // PARTICLES_PER_ACTOR))))


def format_timestamp(value: datetime) -> str:
    return value.isoformat(timespec="seconds").replace("+00:00", "Z")


def safe_filename(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._") or "run"


def plot_estimation_trace(
    history: dict[str, list],
    plot_path: Path,
) -> None:
    estimates = [float(estimate[0]) for estimate in history["estimates"]]
    if not estimates:
        raise RuntimeError("No estimates recorded.")

    p5, p50, p95 = [], [], []
    for particles, weights in zip(history["particles"], history["weights"]):
        masses = particles[:, 0]
        order = np.argsort(masses)
        cumw = np.cumsum(weights[order])
        cumw /= cumw[-1]
        sorted_m = masses[order]
        p5.append(float(sorted_m[np.searchsorted(cumw, 0.05)]))
        p50.append(float(sorted_m[np.searchsorted(cumw, 0.5)]))
        p95.append(float(sorted_m[np.searchsorted(cumw, 0.95)]))

    resampled = history.get("resampled", [])
    resample_steps = [i for i, r in enumerate(resampled) if r]

    steps = np.arange(len(estimates))
    plt.figure(figsize=(9, 4))
    plt.fill_between(steps, p5, p95, color="lightskyblue", alpha=0.5, label="p5–p95 cloud")
    plt.plot(steps, p50, color="steelblue", linewidth=1, label="p50 (median)")
    plt.plot(steps, estimates, color="tab:orange", label="weighted mean")
    plt.axhline(OBJECT_MASS, color="black", linestyle="--", label="true mass")
    if resample_steps:
        plt.scatter(
            resample_steps,
            [estimates[i] for i in resample_steps],
            marker="|", color="red", s=60, zorder=5, label="resample",
        )
    plt.xlabel("step")
    plt.ylabel("mass")
    plt.title("new API mass estimation convergence")
    plt.legend()
    plt.tight_layout()

    plot_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(plot_path, dpi=150)
    if SHOW_PLOT:
        plt.show()
    plt.close()
    print("saved:", plot_path)
    if resample_steps:
        print(f"resample events: {len(resample_steps)} at steps {resample_steps}")


def output_path(name: str) -> Path:
    return OUTPUT_DIR / f"{RUN_PREFIX}_{name}"


if __name__ == "__main__":
    main()
