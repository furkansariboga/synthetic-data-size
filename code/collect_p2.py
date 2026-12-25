"""Paper 2: run paper 1's benchmark.collect (read only, imported) with a SmolLM2 base model.

Only change: benchmark.gpu_model.BASE points to --base, and the job list comes from --jobs.
Prompt format (ChatML), system prompt, greedy decoding and max_new_tokens = 160 are paper 1's.
  ..\\small-model-gear-cad\\.venv-gpu\\Scripts\\python.exe code\\collect_p2.py --base models\\SmolLM2-135M-Instruct --jobs <jobs.json> --out-dir <dir> --spur-cases <cases>
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
P1 = os.path.join(os.path.dirname(os.path.dirname(HERE)), "small-model-gear-cad")
sys.path.insert(0, P1)
sys.path.insert(0, os.path.join(P1, "data"))

from benchmark import collect, gpu_model  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True)
ap.add_argument("--jobs", required=True)
ap.add_argument("--out-dir", required=True)
ap.add_argument("--spur-cases", required=True)
ap.add_argument("--min-free-mb", default="2500")
a = ap.parse_args()
gpu_model.BASE = os.path.abspath(a.base)
with open(a.jobs, encoding="utf-8") as f:
    collect.PLANS["p2"] = json.load(f)
collect.main(["--plan", "p2", "--spur-cases", os.path.abspath(a.spur_cases), "--out-dir", os.path.abspath(a.out_dir),
              "--min-free-mb", a.min_free_mb])
