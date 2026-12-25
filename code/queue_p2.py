"""Paper 2 queue: SmolLM2-135M and -360M spur bots, n = 25..6400, seeds 1-3, then answers and scores.

One block per seed: train the 10 runs of that seed (GPU, one at a time), collect answers on the locked
testset_v1 spur requests (GPU, batched), then score them (CPU, CadQuery). Seed blocks run in order 1, 2, 3.
A new seed block starts only if its estimated training time still fits in the training budget (8 h).

Everything is resumable: start the same command again and finished work is skipped.
Stop: create synthetic-data-size\\STOP (the queue stops after the current step).

  ..\\small-model-gear-cad\\.venv\\Scripts\\python.exe code\\queue_p2.py           (run from synthetic-data-size)
  powershell -NoProfile -ExecutionPolicy Bypass -File code\\start_detached.ps1    (same, outlives Claude)
"""
import argparse
import json
import math
import os
import random
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                                   # synthetic-data-size
P1 = os.path.join(os.path.dirname(ROOT), "small-model-gear-cad")  # paper 1 repo, read only
GPU_PY = os.path.join(P1, ".venv-gpu", "Scripts", "python.exe")
CPU_PY = os.path.join(P1, ".venv", "Scripts", "python.exe")
MODELS = {"135m": "SmolLM2-135M-Instruct", "360m": "SmolLM2-360M-Instruct"}
SIZES = (25, 100, 400, 1600, 6400)
SEEDS = (1, 2, 3)
BUDGET_S = 8 * 3600
MIN_STEPS = 30
COMMON = {"tokens_per_batch": 512, "accumulate": 12, "lr": 2e-4, "rank": 16}
MAX_LEN, VAL_EVERY = 640, 50
VAL = os.path.join(P1, "data", "curve_val.jsonl")
CASES = os.path.join(P1, "testset_v1", "expected", "spur_cases_v1.jsonl")
STATUS = os.path.join(ROOT, "status")
LOGS = os.path.join(ROOT, "logs")


def job_name(model, n, seed):
    return f"{model}_n{n}_s{seed}"


def base_dir(model):
    return os.path.join(ROOT, "models", MODELS[model])


def read_json(path, default=None):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {} if default is None else default


def write_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(path + ".tmp", path)


def log(text):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + text
    print(line, flush=True)
    os.makedirs(LOGS, exist_ok=True)
    with open(os.path.join(LOGS, "queue.log"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def stop():
    return os.path.exists(os.path.join(ROOT, "STOP"))


def plan_epochs(train_file):
    """Whole epochs so that the run has at least MIN_STEPS optimizer steps (paper 1 rule, this model's tokenizer)."""
    sys.path.insert(0, HERE)
    import train as trainer
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(trainer.BASE)
    rows = trainer.load(train_file, tokenizer, MAX_LEN)
    per_epoch = math.ceil(len(trainer.batches(rows, COMMON["tokens_per_batch"], random.Random(0))) / COMMON["accumulate"])
    epochs = 1 if per_epoch >= MIN_STEPS else math.ceil(MIN_STEPS / per_epoch)
    return epochs, per_epoch, len(rows), sum(len(r[0]) for r in rows)


def train_seconds_done():
    total = 0
    for m in MODELS:
        for n in SIZES:
            for s in SEEDS:
                st = read_json(os.path.join(STATUS, job_name(m, n, s) + ".json"))
                total += sum(a["wall_seconds"] for a in st.get("attempts", []))
    return total


def train(model, n, seed):
    job = job_name(model, n, seed)
    path = os.path.join(STATUS, job + ".json")
    st = read_json(path)
    if st.get("done"):
        return True
    env = dict(os.environ, GEARBOT_BASE=base_dir(model), PYTHONIOENCODING="utf-8")
    train_file = os.path.join(P1, "curve", "data", f"spur_n{n}.jsonl")
    out = os.path.join(ROOT, "runs", job)
    if "epochs" not in st:
        epochs, per_epoch, rows, tokens = json.loads(subprocess.check_output(
            [CPU_PY, os.path.abspath(__file__), "--plan", train_file], env=env, cwd=ROOT).decode().strip().splitlines()[-1])
        st.update({"job": job, "model": MODELS[model], "dialogues": n, "seed": seed,
                   "train_file": os.path.relpath(train_file, ROOT), "val_file": os.path.relpath(VAL, ROOT),
                   "rows": rows, "train_tokens": tokens, "epochs": epochs, "steps_per_epoch": per_epoch,
                   "min_steps": MIN_STEPS, "max_len": MAX_LEN, **COMMON, "attempts": []})
        write_json(path, st)
    attempts = [("gpu", GPU_PY, ["--device", "cuda"]),
                ("gpu-checkpointing", GPU_PY, ["--device", "cuda", "--checkpointing"]),
                ("cpu", CPU_PY, ["--device", "cpu", "--threads", "8"])]
    for name, python, extra in attempts:
        cmd = [python, os.path.join(HERE, "train.py"), "--train", train_file, "--val", VAL, "--out", out,
               "--epochs", str(st["epochs"]), "--lr", str(COMMON["lr"]), "--rank", str(COMMON["rank"]),
               "--tokens-per-batch", str(COMMON["tokens_per_batch"]), "--accumulate", str(COMMON["accumulate"]),
               "--max-len", str(MAX_LEN), "--val-every", str(VAL_EVERY), "--save-every", "20",
               "--seed", str(seed), "--memory-gb", "15", *extra]
        log(f"{job}: train on {name}, {st['epochs']} epoch(s) x {st['steps_per_epoch']} steps")
        t0 = time.time()
        with open(os.path.join(LOGS, job + ".log"), "a", encoding="utf-8") as f:
            f.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} {name}\n")
            f.flush()
            code = subprocess.call(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
        secs = round(time.time() - t0)
        st["attempts"].append({"device": name, "exit_code": code, "wall_seconds": secs, "ended": time.strftime("%Y-%m-%d %H:%M:%S")})
        write_json(path, st)
        log(f"{job}: {name} exit {code} after {secs} s")
        if code == 0:
            try:
                with open(os.path.join(out, "train_log.jsonl"), encoding="utf-8") as f:
                    recs = [json.loads(x) for x in f if x.strip()]
            except OSError:
                recs = []
            fin = recs[-1] if recs else {}
            st.update({"done": True, "device_finished": name, "total_wall_seconds": sum(a["wall_seconds"] for a in st["attempts"]),
                       "steps": fin.get("step"), "final_loss": fin.get("loss"),
                       "final_val_loss": next((r["val_loss"] for r in reversed(recs) if "val_loss" in r), None),
                       "peak_committed_gb": max((r.get("peak_gb", 0) for r in recs), default=None),
                       "peak_gpu_gb": max((r.get("gpu_peak_gb", 0) or 0 for r in recs), default=None),
                       "tokens_per_s_last": fin.get("tokens_per_s"),
                       "adapter": os.path.relpath(os.path.join(out, "adapter"), ROOT)})
            write_json(path, st)
            return True
        if stop():
            return False
    return False


def collect(model, seed):
    jobs = []
    if seed == 1:
        jobs.append({"job": "spur_base", "kind": "spur", "system": "qwen-base", "adapter": None})
    for n in SIZES:
        job = job_name(model, n, seed)
        if not read_json(os.path.join(STATUS, job + ".json")).get("done"):
            continue
        adapter = os.path.join(ROOT, "runs", job, "adapter")
        jobs.append({"job": f"spur_{job}", "kind": "spur", "system": "qwen-trained", "adapter": adapter})
        jobs.append({"job": f"spur_{job}_net", "kind": "spur", "system": "qwen-trained-net", "adapter": adapter})
    out = os.path.join(ROOT, "results", "answers", model)
    os.makedirs(out, exist_ok=True)
    jobs_file = os.path.join(out, f"jobs_s{seed}.json")
    write_json(jobs_file, jobs)
    log(f"collect {model} seed {seed}: {len(jobs)} jobs")
    with open(os.path.join(LOGS, "collect.log"), "a", encoding="utf-8") as f:
        code = subprocess.call([GPU_PY, os.path.join(HERE, "collect_p2.py"), "--base", base_dir(model), "--jobs", jobs_file,
                                "--out-dir", out, "--spur-cases", CASES], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT,
                               env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    log(f"collect {model} seed {seed}: exit {code}")
    return code == 0


def collect_ref():
    """Paper 1's existing Qwen2.5-0.5B spur adapters (seed 1, read only), scored here with the same runner."""
    jobs = []
    for n in SIZES:
        adapter = os.path.join(P1, "runs", f"curve_spur_n{n}", "adapter")
        if os.path.exists(os.path.join(adapter, "adapter_model.safetensors")):
            jobs.append({"job": f"spur_05b_n{n}_s1", "kind": "spur", "system": "qwen-trained", "adapter": adapter})
            jobs.append({"job": f"spur_05b_n{n}_s1_net", "kind": "spur", "system": "qwen-trained-net", "adapter": adapter})
        else:
            log(f"reference: paper 1 adapter n{n} missing")
    out = os.path.join(ROOT, "results", "answers", "05b")
    os.makedirs(out, exist_ok=True)
    jobs_file = os.path.join(out, "jobs_ref.json")
    write_json(jobs_file, jobs)
    log(f"collect 0.5B reference: {len(jobs)} jobs")
    with open(os.path.join(LOGS, "collect.log"), "a", encoding="utf-8") as f:
        code = subprocess.call([GPU_PY, os.path.join(HERE, "collect_p2.py"), "--base",
                                os.path.join(P1, "models", "Qwen2.5-0.5B-Instruct"), "--jobs", jobs_file,
                                "--out-dir", out, "--spur-cases", CASES], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT,
                               env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    log(f"collect 0.5B reference: exit {code}")


def score():
    with open(os.path.join(LOGS, "score.log"), "a", encoding="utf-8") as f:
        code = subprocess.call([CPU_PY, os.path.join(HERE, "score_p2.py")], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT,
                               env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    log(f"score: exit {code}")
    return code == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.plan:
        print(json.dumps(plan_epochs(args.plan)))
        return
    log("queue start")
    block_s = None
    for seed in SEEDS:
        jobs = [(m, n) for m in MODELS for n in SIZES]
        pending = [j for j in jobs if not read_json(os.path.join(STATUS, job_name(*j, seed) + ".json")).get("done")]
        used = train_seconds_done()
        if pending and block_s and used + block_s * len(pending) / len(jobs) > BUDGET_S:
            log(f"seed {seed}: skipped, {used / 3600:.2f} h used, block needs ~{block_s / 3600:.2f} h, budget 8 h")
            break
        for m, n in pending:
            if stop():
                log("STOP file found")
                return
            if not train(m, n, seed):
                log(f"{job_name(m, n, seed)}: failed on every device, continuing")
        if seed == 1:
            block_s = sum(sum(a["wall_seconds"] for a in read_json(os.path.join(STATUS, job_name(m, n, 1) + ".json")).get("attempts", []))
                          for m, n in jobs)
        for m in MODELS:
            if stop():
                log("STOP file found")
                return
            collect(m, seed)
        if seed == 1 and not stop():
            collect_ref()
        score()
    log(f"queue finished, training {train_seconds_done() / 3600:.2f} h; GPU is free")
    with open(os.path.join(ROOT, "status", "QUEUE_DONE"), "w", encoding="utf-8") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S\n"))


if __name__ == "__main__":
    main()
