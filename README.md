# GearBot report 2: how much synthetic data does a small spur gear bot need?

> **This is an AI-assisted research report, not a peer-reviewed paper.** AI tools did most of the work.
> **Read [DISCLAIMER.md](DISCLAIMER.md) first.** Research and educational use only. No warranty. Not engineering advice.
> Not for safety-critical use. Use is at your own risk.

Learning curves for LoRA fine-tuned SmolLM2-135M-Instruct and SmolLM2-360M-Instruct on the spur gear
task of report 1, with report 1's Qwen2.5-0.5B-Instruct adapters as a reference. Training sets of
25, 100, 400, 1600 and 6400 synthetic dialogues; seeds 1 and 2.

## What is here

| Path | Content |
|---|---|
| `code/train.py` | Report 1 `train.py`, base model taken from the `GEARBOT_BASE` environment variable |
| `code/queue_p2.py` | Resumable queue: per seed, train 10 runs, collect answers, score |
| `code/collect_p2.py` | Runs report 1 `benchmark.collect` with another base model |
| `code/score_p2.py` | Scores saved answers with report 1 `benchmark.score_saved`, writes `results/runs.csv` |
| `code/report_p2.py` | Writes `results/tables.md` and the figures |
| `code/start_detached.ps1` | Starts the queue as a process that keeps running after the shell closes (Windows) |
| `results/` | Result tables (`runs.csv`, `tables.md`) and figures |

## Report and adapters

- The report: `paper/main.pdf` (source `paper/main.tex`, references `paper/literature/references.bib`).
- Release v1.0.0 also holds the trained LoRA adapters, each zip with a model card, `LICENSE`, `NOTICE.txt` and `DISCLAIMER.md`:
  - `gearbot-report2-smollm2-135m-adapters.zip`: 10 adapters (n = 25 to 6400, seeds 1 and 2)
  - `gearbot-report2-smollm2-360m-adapters.zip`: 10 adapters (n = 25 to 6400, seeds 1 and 2)
  - `gearbot-report2-qwen05b-reference-adapters.zip`: report 1's Qwen2.5-0.5B spur adapters for n = 25 to 1600
    (seed 1). The n = 6400 adapter is in gear-cad-0.5b release v1.0.2.
  The base models are not included.

## Requirements

- The report 1 repository, https://github.com/furkansariboga/gear-cad-0.5b at tag `v1.0.2`, cloned as the
  sibling folder `../small-model-gear-cad` (the scripts expect this folder name). The scripts use its virtual
  environments (`.venv` for CPU and CadQuery, `.venv-gpu` for CUDA; see its `setup.bat` and `setup_gpu.bat`),
  its validation set (`data/curve_val.jsonl`), its locked test set (`testset_v1/`) and its benchmark code
  (`benchmark/collect.py`, `benchmark/gpu_model.py`, and the scorer `benchmark/score_saved.py`, function
  `score_spur`). Nothing in report 1 is changed.
- The nested training subsets `curve/data/spur_n*.jsonl` are not stored in report 1. Make them there with
  `.venv\Scripts\python.exe curve\make_subsets.py` (fixed seed 0). They come out byte for byte the same as the
  files used here (checked on 26 December 2026).
- The Qwen2.5-0.5B reference adapters are read from `../small-model-gear-cad/runs/curve_spur_n<N>/adapter`.
  Report 1's release `v1.0.2` contains only the n = 6400 spur adapter; the n = 25 to 1600 adapters come from
  report 1's `curve/run_curve.py` (seed 1). The reference step is skipped for a missing adapter.
- Base models in `models/` (download with `huggingface_hub.snapshot_download`):
  - `HuggingFaceTB/SmolLM2-135M-Instruct`, revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`
  - `HuggingFaceTB/SmolLM2-360M-Instruct`, revision `a10cc1512eabd3dde888204e902eca88bddb4951`
- A CUDA GPU with 4 GB is enough (measured on a GTX 1650 Ti).

## Protocol

- Same settings as report 1: LoRA r 16, alpha 32, dropout 0, all attention and MLP projections,
  AdamW lr 2e-4, 512-token micro-batches x 12 accumulation, max length 640, fp32,
  one epoch or at least 30 optimizer steps in whole epochs (computed with each model's tokenizer).
- Training subsets are report 1's nested subsets (fixed, subset seed 0). The training seed sets the LoRA
  initialisation and the batch order only.
- ChatML prompt format and report 1's system prompt for all models. Greedy decoding, max 160 new tokens.
- Test: the 250 spur requests of report 1's locked `testset_v1`. The requests and the expected answers were
  written by an AI model and were not checked by a person.
- Every adapter is scored alone and with report 1's rule net. Base models without adapter are scored too.
- Training budget: 8 h in total. A new seed starts only if it fits; seed 3 did not fit.

## Run

```
..\small-model-gear-cad\.venv\Scripts\python.exe code\queue_p2.py
..\small-model-gear-cad\.venv\Scripts\python.exe code\report_p2.py
```
Create a file `STOP` in this folder to stop after the current step. Start the queue again to resume.

## Licence

Code and results: Apache License 2.0, see `LICENSE` and `NOTICE`.
Research report (`paper/`): CC BY 4.0, see `paper/LICENSE.md`. See also `DISCLAIMER.md`.
