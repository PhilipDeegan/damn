"""etc/bench/mpi/copy_overlap.cpp over ranks, with and without a simulated network latency: a
step's median wall time with the copy after the work (whole_patch) and in flight while it runs
(distance_first_overlaps). Timings from a shared CI runner: trends, not benchmarks"""

import os
import re
import subprocess

from ._plotting import SERIES, plt, save

CASE = {
    "title": "Copy and work overlap (damn::mpi::Copy)",
    "category": "copies",
    "summary": "Mock fields on a 256^2 periodic level of 32^2 patches: per patch work, then a "
    "border sum between the level's patches, either after all the work or in flight while it "
    "runs (ThreadPool::patch_exec's hooks). Both must give bit equal fields.",
    "builds": ["bench_damn_mpi"],
}

RANKS = (1, 2, 4)
LATENCIES = (0, 200)  # microseconds a message
MODES = ("whole_patch", "distance_first_overlaps")


def bench(bin_dir, ranks, latency):
    cmd = [str(bin_dir / "bench_damn_mpi/bench_damn_mpi"), "cells=256", "patch=32", "pools=2",
           "steps=40", f"latency={latency}", f"jitter={latency // 2}"]
    if ranks > 1:
        cmd = ["mpirun", "-n", str(ranks), "--bind-to", "none", "--oversubscribe", *cmd]
    text = subprocess.run(cmd, check=True, capture_output=True, text=True,
                          env={**os.environ, "OMPI_MCA_rmaps_base_oversubscribe": "1"}).stdout
    medians = {m: float(re.search(rf"{m}\s+median\s+([\d.]+) ms", text)[1]) for m in MODES}
    return medians, "fields bit equal: yes" in text


def run(out, bin_dir):
    results, equal = {}, True
    for latency in LATENCIES:
        for ranks in RANKS:
            results[latency, ranks], same = bench(bin_dir, ranks, latency)
            equal &= same

    fig, axes = plt.subplots(1, len(LATENCIES), figsize=(10, 3.4), sharey=True,
                             constrained_layout=True)
    for ax, latency in zip(axes, LATENCIES):
        for colour, mode in zip(SERIES, MODES):
            ax.plot(RANKS, [results[latency, r][mode] for r in RANKS], color=colour,
                    marker="o", markersize=5, label=mode)
        ax.set(xticks=RANKS, xlabel="ranks (2 pools each)", title=f"latency {latency} us")
    axes[0].set_ylabel("median step (ms)")
    axes[0].legend(frameon=False)
    steps = save(fig, out, "steps.png")

    speedup = {k: v["whole_patch"] / v["distance_first_overlaps"] for k, v in results.items()}
    top = (LATENCIES[-1], RANKS[-1])
    return {
        "plots": [(steps, "A step's median wall time (the slowest rank's) per mode.")],
        "metrics": {
            "fields_bit_equal": {"value": int(equal), "expected": 1, "atol": 0, "unit": ""},
            **{f"speedup_{r}_ranks_{lat}us": {"value": round(speedup[lat, r], 3), "unit": "x"}
               for lat, r in [(0, RANKS[-1]), top]},
            "step_ms_whole_patch_1_rank": {"value": results[0, 1]["whole_patch"], "unit": "ms"},
        },
    }
