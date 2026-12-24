# Activation patching: Qwen2.5-0.5B base vs instruct

A small mechanistic-interpretability experiment on what instruction tuning changes inside a matched model pair.

**Models:** [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) → [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) (same 24-layer architecture and tokenizer; instruct is post-trained from base).

**Question:** where in the residual stream does the instruct next-token distribution live, relative to base?

Both models see the **exact same chat-formatted tokens**. Otherwise the activation diff is just "different prompt format".

Notes from the runs live in [`results/FINDINGS.md`](results/FINDINGS.md). Licensed under MIT (Copyright 2026 Andrew Prakash).

## Results

Measured on **20 prompts** (CPU rerun). Recovery = fraction of next-token KL(instruct ‖ base) closed by swapping the instruct residual into the base model at layer *L*.

| Layer | Mean KL recovery | Mean top-1 match to instruct |
| ---: | ---: | ---: |
| 0 | 30% | 70% |
| 11 | 80% | 70% |
| **22** | **94.5%** | **90%** |
| 23 | 75.9% | 65% |

Other headline numbers from the same run:

- Next-token top-1 agreement: **60%** (12/20)
- Mean KL(instruct ‖ base): **1.81**
- Weight Δ is roughly flat by depth (layers 0–5 ≈ 0.050 vs 18–23 ≈ 0.053 relative), while **patching is sharply late-layer**

So weights move almost everywhere, but the instruct *decision* is carried by late residuals. Layer 23 underperforms 22 because after the last layer hook only base final RMSNorm + unembed remain — and those weights changed.

### Methodology note: post-RMSNorm hook bug

An early version patched from `hidden_states[-1]`. In this Transformers stack that tensor is **after** the final RMSNorm, while a layer-23 forward hook sits **before** it. Using the post-norm state as a pre-norm donor made layer-23 recovery collapse. The fix is to cache true per-layer outputs with forward hooks (see comments in `run_diff.py`). That bug is why the layer-22 vs 23 gap is trustworthy rather than an artifact.

### Plots

![Relative weight change by layer](results/weight_delta_by_layer.png)

![Last-token residual cosine by layer](results/residual_cosine_by_layer.png)

![Patching KL recovery by layer](results/patching_recovery_by_layer.png)

## What is measured

- Greedy generations on the same chat prompt
- Next-token agreement and KL
- Relative weight change by layer (attention / MLP)
- Last-token residual cosine by layer
- Residual patching: run base, swap in instruct residual at layer *L*, measure KL-gap recovery

## Reproduce

Needs Python 3.11+, ~2–4 GB RAM free while a model is loaded, and disk for the two checkpoints under `.hf/` (or your `HF_HOME`). The script loads **one model at a time**. A full 20-prompt run finished in about **2.5 minutes on CPU** in this environment; MPS/CUDA is fine too.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# first time only — downloads both checkpoints into .hf/
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-0.5B'); snapshot_download('Qwen/Qwen2.5-0.5B-Instruct')"

python run_diff.py
```

`run_diff.py` writes JSON + plots into `results/` and refreshes `results/run_summary.md`. It does **not** overwrite `results/FINDINGS.md`.

If the models are already cached elsewhere, set `HF_HOME` before running.

Prompts live in `prompts.py` (20 chat prompts in the same `{id, user}` format). Expand that list and re-run to refresh plots and numbers.

## Files

- `run_diff.py` — experiment
- `prompts.py` — prompt set
- `results/` — JSON, plots, findings
- `LICENSE` — MIT
