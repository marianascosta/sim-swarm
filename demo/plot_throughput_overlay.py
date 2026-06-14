"""Quick one-off: overlay throughput vs particles for the last N benchmark CSVs."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT_ROOT = Path(__file__).resolve().parent / "out"
N_LAST = 3

csvs = sorted(sorted(OUT_ROOT.glob("*/throughput_summary.csv"))[-N_LAST:],
              key=lambda p: int(list(csv.DictReader(p.open()))[0]["num_workers"]))

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
fig, ax = plt.subplots(figsize=(8.0, 5.0), layout="constrained")
colors = ["#111827", "#2563eb", "#059669", "#d97706", "#7c3aed", "#dc2626"]

for idx, path in enumerate(csvs):
    rows = list(csv.DictReader(path.open()))
    rows.sort(key=lambda r: int(r["num_particles"]))
    x = np.array([int(r["num_particles"]) for r in rows])
    y = np.array([float(r["world_steps_per_s"]) for r in rows])
    nodes = rows[0]["num_workers"]
    ax.plot(x, y, marker="o", linewidth=1.8, color=colors[idx % len(colors)], label=f"{nodes} nodes")

ax.set_title("Simulation Throughput")
ax.set_xlabel("Number of particles")
ax.set_ylabel("World-steps / second")
ax.legend(frameon=False)
ax.grid(True, axis="y", color="#e5e7eb", linewidth=0.8)

out = OUT_ROOT / "throughput_overlay.png"
fig.savefig(out, dpi=220)
print(out)
