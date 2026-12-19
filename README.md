# Base vs instruct: what did post-training change?

This project diffs **Qwen2.5-0.5B** (base) against **Qwen2.5-0.5B-Instruct**. Same architecture, same vocabulary, same 24 layers. The instruct model started as a copy of the base model and was then post-trained to act as an assistant.

The question is mechanistic, not just behavioral:

> Did instruction tuning mostly rewrite late-layer computation and output format, while leaving early representations of content largely intact?

## Hypothesis

1. **Weights:** relative change is larger in later layers than in early layers.
2. **Activations:** residual streams stay similar in early layers and diverge later, especially at the last token.
3. **Behavior:** the clearest gap is turn-taking and assistant format. Factual next tokens often already agree.
4. **Causality:** patching late instruct residuals into the base model should recover more of the instruct next-token distribution than patching early residuals.

If the plots come out flat across layers, the hypothesis is wrong. That is a useful result too.

## Why this pair, on this machine

- 0.5B fits in 8 GB RAM if we load **one model at a time**.
- Both checkpoints are ungated and about 1 GB each.
- Chat template tokens let us feed **identical token sequences** to both models, so activation diffs are not an artifact of different formatting.

## Method

| Experiment | What it measures | Causal? |
|---|---|---|
| Greedy generations | Does instruct answer, format, and stop? | No |
| Next-token overlap | How often the two models already agree | No |
| Weight delta by layer | Where parameters actually moved | No |
| Residual cosine by layer | Where internal states diverge | No |
| Residual patching | Which layers carry the instruct behavior | Yes |

Patching: run the base model, but replace the residual stream at layer \(L\) with the instruct model's residual at the same tokens. Then measure how much of the next-token KL gap closes.

## Run

```bash
cd ~/model-diff-interp
source .venv/bin/activate
python run_diff.py
```

Results land in `results/`: JSON metrics, plots, and `FINDINGS.md`.

The first run is already done. Read `results/FINDINGS.md` for the interpretation.

## Files

- `run_diff.py` — the full experiment
- `prompts.py` — the prompt set
- `results/` — outputs after a run
