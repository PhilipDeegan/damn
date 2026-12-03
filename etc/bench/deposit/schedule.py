#!/usr/bin/env python3
"""
Runs schedule's cases, each alone in its own process (its own warm up, checked exact, then one
timed run), every case runs times, rounds of all the cases in turn. Prints per case the mean, the
spread (standard deviation, % of the mean), and for times the speed up over its context's serial
case's mean.
doc/etc/bench/deposit_phases.md

  ./schedule.py [--runs N, default 10] [--match text] [--binary path, default ./schedule]
                [schedule's arguments: steps, particles a cell, threads, spread]
"""

import argparse
import statistics
import subprocess
import sys
from collections import defaultdict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--match", default="", help="only the cases whose name holds this")
    parser.add_argument("--binary", default="./schedule")
    parser.add_argument("args", nargs="*")
    opts = parser.parse_args()
    if opts.runs < 1:
        sys.exit("--runs must be positive")

    run = [opts.binary, *opts.args]
    listed = subprocess.run(run + ["--list"], check=True, capture_output=True, text=True)
    cases = [c for c in listed.stdout.splitlines() if opts.match in c]
    if not cases:
        sys.exit(f"no case holds '{opts.match}'")

    values = defaultdict(list)  # (context, case and metric) -> values
    units, races, order = {}, defaultdict(int), []
    for r in range(opts.runs):
        print(f"run {r + 1} / {opts.runs}", file=sys.stderr)
        for case in cases:
            out = subprocess.run(run + ["--case", case], check=True, capture_output=True, text=True)
            for line in out.stdout.splitlines():
                context, name, value, unit, exact = line.split("\t")
                key = (context, name)
                if key not in units:
                    order.append(key)
                values[key].append(float(value))
                units[key] = unit
                races[key] += exact != "exact"

    serial = {c: statistics.mean(values[(c, n)]) for c, n in order if n == "serial"}
    context = None
    for key in order:
        c, n = key
        if c != context:
            context = c
            print(f"\n{c} ({opts.runs} runs, a process each)")
        v = values[key]
        mean = statistics.mean(v)
        spread = statistics.stdev(v) / mean * 100 if len(v) > 1 and mean else 0
        speed = f"{serial[c] / mean:6.2f}x" if units[key] == "ms" and c in serial and n != "serial" else ""
        race = f" RACE {races[key]} / {len(v)}" if races[key] else ""
        print(f"  {n:46} {mean:10.3f} {units[key]:2} +-{spread:4.1f} % {speed:>7}{race}")


if __name__ == "__main__":
    main()
