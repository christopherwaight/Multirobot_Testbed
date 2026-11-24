"""Compare simulation outputs before and after the 2026-11-23 robot-step fix.

    python3 analysis/rerun_compare.py > analysis/rerun_compare_out.txt

Old outputs: analysis/_archive_asbuilt_2026-11-16/ (alpha update, effective delay 0.056 s).
New outputs: analysis/simulation/, analysis/limit_cycle/ (exact step of paper Eq. 12).
Prints every numeric leaf of the summary JSON files that changed, the summary CSVs side by side,
and the changed lines of the generated LaTeX tables.
"""
import csv
import difflib
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OLD = os.path.join(HERE, "_archive_asbuilt_2026-11-16")
PAIRS = [("simulation/revision_metrics/results", "simulation/revision_metrics/results"),
         ("simulation", "simulation"), ("limit_cycle/outputs", "limit_cycle/outputs")]
JSONS = ["simulation/revision_metrics/results/summary.json",
         "simulation/revision_metrics/results/nonlinear_summary.json",
         "simulation/revision_metrics/results/baselines_summary.json",
         "simulation/revision_metrics/results/baselines_v2s_summary.json",
         "simulation/revision_metrics/results/triangle_summary.json",
         "simulation/v4_numbers.json",
         "limit_cycle/outputs/limit_cycle_scan.json"]
CSVS = ["simulation/paired/paired_attraction_summary.csv", "simulation/paired/paired_orbits_summary.csv"]
TABLES = sorted(os.listdir(os.path.join(HERE, "simulation/revision_metrics/tables")))


def leaves(x, pre=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from leaves(v, f"{pre}.{k}" if pre else str(k))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from leaves(v, f"{pre}[{i}]")
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        yield pre, float(x)


def changed(a, b):
    if math.isnan(a) and math.isnan(b):
        return False
    return not math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)


def compare_json(rel):
    po, pn = os.path.join(OLD, rel), os.path.join(HERE, rel)
    if not (os.path.exists(po) and os.path.exists(pn)):
        print(f"\n## {rel}: missing ({'old' if not os.path.exists(po) else 'new'})")
        return
    o, n = dict(leaves(json.load(open(po)))), dict(leaves(json.load(open(pn))))
    keys = [k for k in o if k in n and changed(o[k], n[k])]
    print(f"\n## {rel}: {len(keys)} of {len(o)} numbers changed")
    for k in keys:
        rel_ch = (n[k] - o[k]) / abs(o[k]) * 100 if o[k] else float("inf")
        print(f"  {k:70s} {o[k]:>12.6g} -> {n[k]:<12.6g} ({rel_ch:+.1f}%)")


def compare_csv(rel):
    po, pn = os.path.join(OLD, rel), os.path.join(HERE, rel)
    if not (os.path.exists(po) and os.path.exists(pn)):
        print(f"\n## {rel}: missing")
        return
    print(f"\n## {rel} (old | new)")
    ro, rn = list(csv.reader(open(po))), list(csv.reader(open(pn)))
    for a, b in zip(ro, rn):
        print("  " + " | ".join(f"{x}->{y}" if x != y else x for x, y in zip(a, b)))


def compare_tex(name):
    po = os.path.join(OLD, "simulation/revision_metrics/tables", name)
    pn = os.path.join(HERE, "simulation/revision_metrics/tables", name)
    if not os.path.exists(po):
        print(f"\n## table {name}: no old copy")
        return
    d = [l for l in difflib.unified_diff(open(po).read().splitlines(), open(pn).read().splitlines(),
                                         lineterm="", n=0) if not l.startswith(("---", "+++", "@@"))]
    print(f"\n## table {name}: {len(d) // 2} lines changed")
    for l in d:
        print("  " + l)


if __name__ == "__main__":
    for rel in JSONS:
        compare_json(rel)
    for rel in CSVS:
        compare_csv(rel)
    for name in TABLES:
        compare_tex(name)
