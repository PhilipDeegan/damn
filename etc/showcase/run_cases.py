#!/usr/bin/env python3
"""the showcase's cases run, each into its own directory of plots and a case.json: what the
site (make_site.py) publishes

    python3 etc/showcase/run_cases.py --out bin/showcase/current [--cases fk_langmuir ...]
    python3 etc/showcase/run_cases.py --builds      # the mkn profiles the cases run

A case is a module in etc/showcase/cases: CASE (a dict: title, summary, category, the site's
group for it, builds, the mkn profiles it runs) and run(out, bin_dir) -> {"plots": [(file,
caption), ...], "metrics": {name: metric}}, its plots written into out. A metric: {"value": v, "unit": "", "expected": e, "rtol": r} (or
"atol"), expected and a tolerance optional: with them the metric passes or fails. case.json:
the case's title, summary, plots, metrics (each with "pass"), its wall time, the commit and a
status: "pass" (every checked metric passes), "fail", or "error" (run raised: its message).
Exit 1 when a case does not pass.
"""

import argparse
import importlib
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent


def case_names():
    return sorted(p.stem for p in (HERE / "cases").glob("*.py") if not p.stem.startswith("_"))


def case_module(name):
    sys.path.insert(0, str(HERE))
    try:
        return importlib.import_module(f"cases.{name}")
    finally:
        sys.path.pop(0)


def checked(metric):
    """the metric with "pass": within its tolerance of its expected value, None unchecked"""
    if "expected" not in metric:
        return {**metric, "pass": None}
    err = abs(metric["value"] - metric["expected"])
    bound = metric.get("atol", 0) + metric.get("rtol", 0) * abs(metric["expected"])
    return {**metric, "pass": bool(err <= bound)}


def commit():
    out = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                         text=True, check=False)
    return out.stdout.strip()


def run_case(name, out, bin_dir):
    module = case_module(name)
    case_dir = out / name
    case_dir.mkdir(parents=True, exist_ok=True)
    record = {"name": name, **{k: module.CASE[k] for k in ("title", "summary")},
              "category": module.CASE.get("category", "other"),
              "commit": commit(), "plots": [], "metrics": {}}
    start = time.monotonic()
    try:
        result = module.run(case_dir, bin_dir)
        record["plots"] = [{"file": f, "caption": c} for f, c in result["plots"]]
        record["metrics"] = {k: checked(m) for k, m in result["metrics"].items()}
        failed = [k for k, m in record["metrics"].items() if m["pass"] is False]
        record["status"] = "fail" if failed else "pass"
    except Exception as e:  # noqa: BLE001 (a case's failure is recorded, the others still run)
        record["status"] = "error"
        record["error"] = f"{type(e).__name__}: {e}"
        traceback.print_exc()
    record["seconds"] = round(time.monotonic() - start, 1)
    (case_dir / "case.json").write_text(json.dumps(record, indent=1) + "\n")
    print(f"{name}: {record['status']} in {record['seconds']} s")
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=ROOT / "bin/showcase/current")
    parser.add_argument("--bin", type=Path, default=ROOT / "bin", help="mkn's bin directory")
    parser.add_argument("--cases", nargs="+", default=None, choices=case_names())
    parser.add_argument("--builds", action="store_true", help="print the profiles, run nothing")
    a = parser.parse_args(argv)
    names = a.cases or case_names()
    if a.builds:
        profiles = {p for n in names for p in case_module(n).CASE["builds"]}
        print(" ".join(sorted(profiles)))
        return 0
    records = [run_case(n, a.out, a.bin) for n in names]
    return 0 if all(r["status"] == "pass" for r in records) else 1


if __name__ == "__main__":
    sys.exit(main())
