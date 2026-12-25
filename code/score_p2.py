"""Paper 2: score saved answers with paper 1's scorer (benchmark.score_saved.score_spur, imported, read only),
then write results/runs.csv (one row per answer file) and results/summary.md.

A scored file is only rewritten when its answer file is newer. Run with the CPU Python (CadQuery).
  ..\\small-model-gear-cad\\.venv\\Scripts\\python.exe code\\score_p2.py
"""
import collections
import csv
import glob
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
P1 = os.path.join(os.path.dirname(ROOT), "small-model-gear-cad")
sys.path.insert(0, P1)
sys.stdout.reconfigure(encoding="utf-8")

from benchmark import run, score_saved  # noqa: E402

LABEL = "paper 2 (synthetic data size, SmolLM2)"
ANS = os.path.join(ROOT, "results", "answers")


def complete(path, total=250):
    meta, rows = score_saved.read(path)
    return meta, rows, len(rows) >= total


def main():
    cache = {}
    out_rows = []
    for path in sorted(glob.glob(os.path.join(ANS, "*", "*.jsonl"))):
        meta, rows, full = complete(path)
        if run.sha256(os.path.join(P1, meta["case_file"])) != meta["case_sha256"]:
            print(f"skip {path}: case file changed")
            continue
        if not full:
            print(f"skip {path}: only {len(rows)} answers so far")
            continue
        scored = os.path.join(os.path.dirname(path), "scored", meta["job"] + ".jsonl")
        os.makedirs(os.path.dirname(scored), exist_ok=True)
        if not os.path.exists(scored) or os.path.getmtime(scored) < os.path.getmtime(path):
            score_saved.score_spur(meta, rows, scored, LABEL, cache)
            print(f"scored {scored}", flush=True)
        with open(scored, encoding="utf-8") as f:
            res = [json.loads(x) for x in f if x.strip()][1:]
        model = os.path.basename(os.path.dirname(path))
        m = re.match(r"spur_(?:\w+?)_n(\d+)_s(\d+)(_net)?$", meta["job"])
        n, seed, net = (int(m.group(1)), int(m.group(2)), bool(m.group(3))) if m else (0, 0, False)
        cats = collections.Counter(r["category"] for r in res)
        ok = collections.Counter(r["category"] for r in res if r.get("task_success"))
        row = {"model": model, "n": n, "seed": seed, "net": net, "job": meta["job"], "cases": len(res),
               "task_success": sum(1 for r in res if r.get("task_success")),
               "strict_success": sum(1 for r in res if r.get("task_success") and not r.get("param_errors")),
               "action_ok": sum(1 for r in res if r.get("action_ok"))}
        row.update({f"ok_{c}": ok[c] for c in sorted(cats)})
        out_rows.append(row)
    if not out_rows:
        return
    keys = sorted({k for r in out_rows for k in r}, key=lambda k: (not k in ("model", "n", "seed", "net", "job"), k))
    with open(os.path.join(ROOT, "results", "runs.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(sorted(out_rows, key=lambda r: (r["model"], r["net"], r["n"], r["seed"])))
    print(f"wrote results/runs.csv ({len(out_rows)} rows)")


if __name__ == "__main__":
    main()
