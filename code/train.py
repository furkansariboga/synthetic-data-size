"""LoRA fine-tuning of Qwen2.5-0.5B-Instruct on CPU.

The default batch size keeps memory near 7.2 GB, nothing enforces a limit unless
--memory-gb is given. Training resumes from the last checkpoint when started
again with the same output folder.

  python train.py --bench 6          measure speed and memory, then stop
  python train.py --epochs 2         full run on the CPU
  python train.py --device cuda      run on the GPU (use the .venv-gpu Python)
  python train.py --init-adapter runs/gearbot/adapter --out runs/next
                                     keep training a finished adapter on new data

See TRAINING.md for the whole process.
"""
import argparse
import ctypes
import json
import math
import os
import random
import sys
import time
from ctypes import wintypes

import psutil
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
# Paper 2 copy of paper 1 train.py: the base model folder comes from GEARBOT_BASE.
BASE = os.environ.get("GEARBOT_BASE") or os.path.join(HERE, "..", "models", "SmolLM2-360M-Instruct")


FP16 = [False]


def limit_memory(gigabytes):
    """Optional: put this process in a job object with a hard memory limit."""
    if sys.platform != "win32":
        return

    class BasicLimits(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class IoCounters(ctypes.Structure):
        _fields_ = [(name, ctypes.c_uint64) for name in
                    ("ReadOps", "WriteOps", "OtherOps", "ReadBytes", "WriteBytes", "OtherBytes")]

    class ExtendedLimits(ctypes.Structure):
        _fields_ = [("Basic", BasicLimits), ("Io", IoCounters), ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t)]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    job = kernel32.CreateJobObjectW(None, None)
    info = ExtendedLimits()
    info.Basic.LimitFlags = 0x100  # JOB_OBJECT_LIMIT_PROCESS_MEMORY
    info.ProcessMemoryLimit = int(gigabytes * 1024 ** 3)
    if not kernel32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
        raise OSError(ctypes.get_last_error(), "could not set the memory limit")
    if not kernel32.AssignProcessToJobObject(job, kernel32.GetCurrentProcess()):
        raise OSError(ctypes.get_last_error(), "could not join the memory limited job")


def encode(tokenizer, messages, max_len):
    """Token ids and a mask that is 1 on the assistant's own tokens."""
    ids, mask = [], []
    for message in messages:
        head = tokenizer.encode(f"<|im_start|>{message['role']}\n", add_special_tokens=False)
        body = tokenizer.encode(message["content"] + "<|im_end|>", add_special_tokens=False)
        tail = tokenizer.encode("\n", add_special_tokens=False)
        train_on = message["role"] == "assistant"
        ids += head + body + tail
        mask += [0] * len(head) + [1 if train_on else 0] * len(body) + [0] * len(tail)
    return (ids, mask) if len(ids) <= max_len else None


def load(path, tokenizer, max_len):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = encode(tokenizer, json.loads(line)["messages"], max_len)
            if row:
                rows.append(row)
    return rows


def batches(rows, tokens_per_batch, rng):
    """Group examples of similar length so little time goes to padding."""
    order = list(range(len(rows)))
    rng.shuffle(order)
    chunks = [order[i:i + 256] for i in range(0, len(order), 256)]
    result = []
    for chunk in chunks:
        chunk.sort(key=lambda i: len(rows[i][0]))
        current, longest = [], 0
        for i in chunk:
            longest = max(longest, len(rows[i][0]))
            if current and longest * (len(current) + 1) > tokens_per_batch:
                result.append(current)
                current, longest = [], len(rows[i][0])
            current.append(i)
        if current:
            result.append(current)
    rng.shuffle(result)
    return result


def collate(rows, indices, pad_id, device="cpu"):
    width = max(len(rows[i][0]) for i in indices)
    ids = torch.full((len(indices), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(indices), width), dtype=torch.long)
    attention = torch.zeros((len(indices), width), dtype=torch.long)
    for n, i in enumerate(indices):
        row_ids, row_mask = rows[i]
        ids[n, :len(row_ids)] = torch.tensor(row_ids)
        mask[n, :len(row_ids)] = torch.tensor(row_mask)
        attention[n, :len(row_ids)] = 1
    return ids.to(device), mask.to(device), attention.to(device)


def loss_sum(causal_lm, ids, mask, attention):
    """Summed loss. lm_head only runs on assistant tokens, it is a quarter of the model."""
    with torch.autocast("cuda", dtype=torch.float16, enabled=ids.is_cuda and FP16[0]):
        hidden = causal_lm.model(input_ids=ids, attention_mask=attention).last_hidden_state
        select = mask[:, 1:].bool()
        logits = causal_lm.lm_head(hidden[:, :-1][select])
    return torch.nn.functional.cross_entropy(logits.float(), ids[:, 1:][select], reduction="sum"), int(select.sum())


def evaluate(causal_lm, rows, pad_id, tokens_per_batch, device="cpu"):
    causal_lm.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for group in batches(rows, tokens_per_batch, random.Random(0)):
            loss, n = loss_sum(causal_lm, *collate(rows, group, pad_id, device))
            total, count = total + loss.item(), count + n
    causal_lm.train()
    return total / max(count, 1)


def portable_adapter(folder):
    """Name the base model by its Hub id in a saved adapter, so it holds no local path.

    The bots and export_gguf.py load the base from models/ themselves; this field is only a label.
    """
    import re
    name = os.path.basename(os.path.normpath(BASE))
    hub_id = ("Qwen/" if name.lower().startswith("qwen") else "HuggingFaceTB/" if name.lower().startswith("smollm") else "") + name
    config = os.path.join(folder, "adapter_config.json")
    with open(config, encoding="utf-8") as f:
        data = json.load(f)
    data["base_model_name_or_path"] = hub_id
    with open(config, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    card = os.path.join(folder, "README.md")
    if os.path.exists(card):
        with open(card, encoding="utf-8") as f:
            text = f.read()
        text = re.sub(r"(?m)^base_model:.*$", "base_model: " + hub_id, text)
        text = re.sub(r"(?m)^- base_model:adapter:.*$", "- base_model:adapter:" + hub_id, text)
        with open(card, "w", encoding="utf-8") as f:
            f.write(text)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default=os.path.join(HERE, "data", "train.jsonl"))
    parser.add_argument("--val", default=os.path.join(HERE, "data", "val.jsonl"))
    parser.add_argument("--out", default=os.path.join(HERE, "runs", "gearbot"))
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--tokens-per-batch", type=int, default=768)
    parser.add_argument("--accumulate", type=int, default=8)
    parser.add_argument("--max-len", type=int, default=640)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--memory-gb", type=float, default=0.0, help="hard limit, 0 means none")
    parser.add_argument("--save-every", type=int, default=20)
    parser.add_argument("--val-every", type=int, default=100)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--precision", default="fp32", choices=["fp32", "fp16"], help="GPU only")
    parser.add_argument("--checkpointing", action="store_true", help="recompute activations, slower but less GPU memory")
    parser.add_argument("--init-adapter", help="start from this finished adapter instead of a new one")
    parser.add_argument("--bench", type=int, default=0, help="stop after this many optimizer steps")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    if args.memory_gb:
        limit_memory(args.memory_gb)
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    log_path = os.path.join(args.out, "train_log.jsonl")
    process = psutil.Process()

    tokenizer = AutoTokenizer.from_pretrained(BASE)
    pad_id = tokenizer.pad_token_id
    train_rows = load(args.train, tokenizer, args.max_len)
    val_rows = load(args.val, tokenizer, args.max_len)
    print(f"examples: {len(train_rows)} train, {len(val_rows)} val", flush=True)

    cuda = args.device == "cuda"
    if cuda and not torch.cuda.is_available():
        sys.exit("CUDA is not available here, run this with the .venv-gpu Python.")
    FP16[0] = cuda and args.precision == "fp16"
    # With fp16 the frozen base model is half size, the LoRA weights stay fp32 either way.
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float16 if FP16[0] else torch.float32)
    state_path = os.path.join(args.out, "state.pt")
    adapter_path = os.path.join(args.out, "adapter")
    resume = os.path.exists(state_path) and not args.bench
    if resume or args.init_adapter:
        model = PeftModel.from_pretrained(model, adapter_path if resume else args.init_adapter, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(
            r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.0, task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    model.to(args.device)
    causal_lm = model.base_model.model
    if cuda and args.checkpointing:
        causal_lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        causal_lm.enable_input_require_grads()
    causal_lm.train()
    scaler = torch.amp.GradScaler("cuda", enabled=FP16[0])
    print(f"trainable parameters: {sum(p.numel() for p in params):,}", flush=True)
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)

    steps_per_epoch = math.ceil(len(batches(train_rows, args.tokens_per_batch, random.Random(0))) / args.accumulate)
    total_steps = int(steps_per_epoch * args.epochs)
    warmup = max(10, total_steps // 30)
    step = 0
    if resume:
        state = torch.load(state_path, weights_only=False, map_location="cpu")
        optimizer.load_state_dict(state["optimizer"])
        step = state["step"]
        print(f"resuming at step {step}", flush=True)
    print(f"steps: {total_steps} ({steps_per_epoch} per epoch)", flush=True)

    def rate(s):
        if s < warmup:
            return (s + 1) / warmup
        return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(total_steps - warmup, 1)))

    def save():
        model.save_pretrained(adapter_path + ".tmp")
        portable_adapter(adapter_path + ".tmp")
        if os.path.exists(adapter_path):
            for name in os.listdir(adapter_path + ".tmp"):
                os.replace(os.path.join(adapter_path + ".tmp", name), os.path.join(adapter_path, name))
            os.rmdir(adapter_path + ".tmp")
        else:
            os.replace(adapter_path + ".tmp", adapter_path)
        torch.save({"optimizer": optimizer.state_dict(), "step": step}, state_path + ".tmp")
        os.replace(state_path + ".tmp", state_path)

    # The batch order depends only on the epoch, so a resumed run continues where it stopped.
    epoch, position = divmod(step * args.accumulate, max(steps_per_epoch * args.accumulate, 1))
    plan = batches(train_rows, args.tokens_per_batch, random.Random(args.seed + epoch))
    start = time.time()
    tokens_done = 0
    peak = 0
    while step < total_steps:
        step_loss, step_count = 0.0, 0
        groups = []
        for _ in range(args.accumulate):
            if position >= len(plan):
                epoch += 1
                position = 0
                plan = batches(train_rows, args.tokens_per_batch, random.Random(args.seed + epoch))
            groups.append(plan[position])
            position += 1
        counts = [sum(sum(train_rows[i][1]) for i in group) for group in groups]
        for group in groups:
            ids, mask, attention = collate(train_rows, group, pad_id, args.device)
            loss, n = loss_sum(causal_lm, ids, mask, attention)
            scaler.scale(loss / sum(counts)).backward()
            step_loss, step_count = step_loss + loss.item(), step_count + n
            tokens_done += int(attention.sum())
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        for group_params in optimizer.param_groups:
            group_params["lr"] = args.lr * rate(step)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        step += 1

        peak = max(peak, process.memory_info().peak_pagefile)  # committed memory
        elapsed = time.time() - start
        record = {"step": step, "of": total_steps, "loss": round(step_loss / max(step_count, 1), 4),
                  "tokens_per_s": round(tokens_done / elapsed, 1), "seconds": round(elapsed),
                  "eta_min": round(elapsed / max(step, 1) * (total_steps - step) / 60) if not resume else None,
                  "peak_gb": round(peak / 1024 ** 3, 2)}
        if cuda:
            record["gpu_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1024 ** 3, 2)
        if step % args.val_every == 0 or step == total_steps:
            record["val_loss"] = round(evaluate(causal_lm, val_rows, pad_id, args.tokens_per_batch, args.device), 4)
        print(json.dumps(record), flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        if args.bench and step >= args.bench:
            print("benchmark finished", flush=True)
            return
        if step % args.save_every == 0:
            save()
    save()
    print("training finished", flush=True)


if __name__ == "__main__":
    main()
