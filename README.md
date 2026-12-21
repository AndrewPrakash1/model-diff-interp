# base vs instruct on Qwen2.5-0.5B

I wanted to see what instruction tuning actually changes inside a model, not just that the chat model "sounds better".

The pair is [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) and [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct). Same 24-layer architecture, same tokenizer. Instruct started from the base weights and was post-trained.

My guess going in was pretty simple: early layers should stay similar, later layers should move, and the obvious behavioral gap should be answering + stopping.

That guess was only half right. Weights moved almost everywhere. The next-token decision still showed up late when I patched residuals. Notes are in `results/FINDINGS.md`.

## what I measured

- greedy generations on the same chat prompt
- next-token agreement and KL
- relative weight change by layer, split into attention / MLP
- last-token residual cosine by layer
- residual patching: run the base model, swap in the instruct residual at layer L, see how much of the KL gap closes

Both models get the exact same chat-formatted tokens. Otherwise the activation diff is just "different prompt format".

## running it

This was on a MacBook Air M1 with 8 GB RAM, so the script loads one model at a time.

```bash
python3.11 -m virtualenv --system-site-packages .venv
source .venv/bin/activate
pip install -r requirements.txt

# first time only, downloads the two checkpoints into .hf/
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-0.5B'); snapshot_download('Qwen/Qwen2.5-0.5B-Instruct')"

python run_diff.py
```

`run_diff.py` writes json + plots into `results/`. It does not overwrite `FINDINGS.md`.

If the models are already cached somewhere else, set `HF_HOME` before running.

## files

- `run_diff.py` - the experiment
- `prompts.py` - the 8 prompts
- `results/` - first run outputs and notes
