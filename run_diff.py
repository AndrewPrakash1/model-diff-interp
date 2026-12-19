#!/usr/bin/env python3
"""Diff Qwen2.5-0.5B (base) against Qwen2.5-0.5B-Instruct.

Loads one model at a time so this can run on an 8 GB Mac.
"""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from prompts import PROMPTS

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
HF_HOME = ROOT / ".hf"
os.environ.setdefault("HF_HOME", str(HF_HOME))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

BASE_ID = "Qwen/Qwen2.5-0.5B"
INSTRUCT_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_NEW_TOKENS = 48
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
DTYPE = torch.float16 if DEVICE.type == "mps" else torch.float32


def free_memory() -> None:
    gc.collect()
    if DEVICE.type == "mps":
        torch.mps.empty_cache()


def load_tokenizer():
    tok = AutoTokenizer.from_pretrained(INSTRUCT_ID, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(model_id: str):
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=DTYPE, local_files_only=True
    )
    model.to(DEVICE)
    model.eval()
    return model


def chat_text(tokenizer, user: str) -> str:
    messages = [{"role": "user", "content": user}]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def encode(tokenizer, text: str) -> dict[str, torch.Tensor]:
    batch = tokenizer(text, return_tensors="pt")
    return {k: v.to(DEVICE) for k, v in batch.items()}


@torch.no_grad()
def generate(model, tokenizer, text: str) -> str:
    inputs = encode(tokenizer, text)
    out = model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
    )
    new_tokens = out[0, inputs["input_ids"].shape[1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=False)


@torch.no_grad()
def forward_cache(model, inputs: dict[str, torch.Tensor]):
    layer_outs: dict[int, torch.Tensor] = {}
    handles = []
    for i, layer in enumerate(model.model.layers):
        def make_hook(idx: int):
            def hook(_module, _args, output):
                hidden = output[0] if isinstance(output, tuple) else output
                layer_outs[idx] = hidden.detach().float().cpu()
            return hook
        handles.append(layer.register_forward_hook(make_hook(i)))
    try:
        out = model(**inputs, output_hidden_states=True, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    # hidden_states[0] is the embedding; hidden_states[-1] is after the final RMSNorm
    hidden = [h.detach().float().cpu() for h in out.hidden_states]
    logits = out.logits.detach().float().cpu()
    layers = [layer_outs[i] for i in range(len(model.model.layers))]
    return hidden, layers, logits


def last_token_logprobs(logits: torch.Tensor) -> torch.Tensor:
    return F.log_softmax(logits[0, -1], dim=-1)


def kl_div(log_p: torch.Tensor, log_q: torch.Tensor) -> float:
    """KL(P || Q) from log-probs."""
    p = log_p.exp()
    return float((p * (log_p - log_q)).sum().clamp_min(0.0))


def topk_ids(logprobs: torch.Tensor, k: int = 5) -> list[int]:
    return torch.topk(logprobs, k).indices.tolist()


def module_bucket(name: str) -> str:
    if "embed" in name or name.endswith("lm_head.weight"):
        return "embed"
    if "self_attn" in name:
        return "attn"
    if "mlp" in name:
        return "mlp"
    if "norm" in name or "ln" in name:
        return "norm"
    return "other"


def layer_index(name: str) -> int | None:
    parts = name.split(".")
    if "layers" in parts:
        i = parts.index("layers")
        if i + 1 < len(parts) and parts[i + 1].isdigit():
            return int(parts[i + 1])
    return None


def compare_weights() -> dict:
    """Load both state dicts on CPU and measure relative change."""
    print("Comparing weights...")
    base = AutoModelForCausalLM.from_pretrained(
        BASE_ID, dtype=torch.float16, local_files_only=True
    )
    instruct = AutoModelForCausalLM.from_pretrained(
        INSTRUCT_ID, dtype=torch.float16, local_files_only=True
    )
    base_sd = base.state_dict()
    inst_sd = instruct.state_dict()

    per_tensor = []
    layer_acc: dict[int, dict[str, list[float]]] = {}
    bucket_acc: dict[str, list[float]] = {}

    for name, w_base in base_sd.items():
        if name not in inst_sd:
            continue
        w_inst = inst_sd[name]
        if w_base.shape != w_inst.shape or not torch.is_floating_point(w_base):
            continue
        b = w_base.float()
        d = w_inst.float() - b
        rel = float(d.norm() / b.norm().clamp_min(1e-8))
        bf = b.double().flatten()
        inf = w_inst.double().flatten()
        cos = float(torch.dot(bf, inf) / (bf.norm() * inf.norm()).clamp_min(1e-12))
        bucket = module_bucket(name)
        layer = layer_index(name)
        per_tensor.append(
            {"name": name, "layer": layer, "bucket": bucket, "rel_delta": rel, "cosine": cos}
        )
        bucket_acc.setdefault(bucket, []).append(rel)
        if layer is not None:
            layer_acc.setdefault(layer, {}).setdefault(bucket, []).append(rel)

    n_layers = max(layer_acc) + 1
    by_layer = []
    for i in range(n_layers):
        row = {"layer": i}
        for bucket in ("attn", "mlp", "norm"):
            vals = layer_acc.get(i, {}).get(bucket, [])
            row[bucket] = float(np.mean(vals)) if vals else 0.0
        attn_mlp = layer_acc.get(i, {}).get("attn", []) + layer_acc.get(i, {}).get("mlp", [])
        row["mean"] = float(np.mean(attn_mlp)) if attn_mlp else 0.0
        by_layer.append(row)

    del base, instruct, base_sd, inst_sd
    free_memory()

    return {
        "by_layer": by_layer,
        "by_bucket": {k: float(np.mean(v)) for k, v in bucket_acc.items()},
        "top_changed": sorted(per_tensor, key=lambda r: r["rel_delta"], reverse=True)[:15],
    }


def collect_model_caches(model_id: str, tokenizer) -> dict:
    print(f"Caching activations for {model_id} on {DEVICE}...")
    model = load_model(model_id)
    caches = {}
    generations = {}
    for item in PROMPTS:
        text = chat_text(tokenizer, item["user"])
        inputs = encode(tokenizer, text)
        hidden, layers, logits = forward_cache(model, inputs)
        caches[item["id"]] = {
            "text": text,
            "input_ids": inputs["input_ids"].cpu(),
            "hidden": hidden,
            "layers": layers,
            "logits": logits,
        }
        generations[item["id"]] = generate(model, tokenizer, text)
        print(f"  {item['id']}: {generations[item['id']][:80]!r}")
    del model
    free_memory()
    return {"caches": caches, "generations": generations}


def residual_and_logit_diff(base_pack: dict, inst_pack: dict, tokenizer) -> dict:
    rows = []
    layer_cos = None
    n_layers = None

    for item in PROMPTS:
        pid = item["id"]
        b = base_pack["caches"][pid]
        i = inst_pack["caches"][pid]
        assert torch.equal(b["input_ids"], i["input_ids"]), "token sequences must match"

        n_states = len(b["hidden"])
        n_layers = n_states - 1
        cos = []
        for s in range(n_states):
            # last-token residual: the state that writes the next token
            vb = b["hidden"][s][0, -1]
            vi = i["hidden"][s][0, -1]
            cos.append(float(F.cosine_similarity(vb, vi, dim=0)))
        if layer_cos is None:
            layer_cos = np.zeros(n_states, dtype=np.float64)
        layer_cos += np.array(cos)

        log_b = last_token_logprobs(b["logits"])
        log_i = last_token_logprobs(i["logits"])
        top_b = topk_ids(log_b)
        top_i = topk_ids(log_i)
        rows.append(
            {
                "id": pid,
                "user": item["user"],
                "base_generation": base_pack["generations"][pid],
                "instruct_generation": inst_pack["generations"][pid],
                "base_top1": tokenizer.decode([top_b[0]]),
                "instruct_top1": tokenizer.decode([top_i[0]]),
                "top1_agree": top_b[0] == top_i[0],
                "top5_overlap": len(set(top_b) & set(top_i)),
                "kl_instruct_base": kl_div(log_i, log_b),
                "residual_cosine_by_state": cos,
            }
        )

    layer_cos = (layer_cos / len(PROMPTS)).tolist()
    return {
        "n_layers": n_layers,
        "mean_residual_cosine": layer_cos,
        "top1_agreement": float(np.mean([r["top1_agree"] for r in rows])),
        "mean_kl": float(np.mean([r["kl_instruct_base"] for r in rows])),
        "prompts": rows,
    }


def _layer_output_hidden(output):
    if isinstance(output, tuple):
        return output[0]
    return output


def _replace_layer_output(output, new_hidden):
    if isinstance(output, tuple):
        return (new_hidden,) + output[1:]
    return new_hidden


@torch.no_grad()
def patch_layer(model, inputs, layer: int, donor_hidden: torch.Tensor) -> torch.Tensor:
    donor = donor_hidden.to(device=DEVICE, dtype=DTYPE)

    def hook(_module, _args, output):
        hidden = _layer_output_hidden(output)
        patched = donor.to(dtype=hidden.dtype, device=hidden.device)
        return _replace_layer_output(output, patched)

    handle = model.model.layers[layer].register_forward_hook(hook)
    try:
        logits = model(**inputs, use_cache=False).logits.detach().float().cpu()
    finally:
        handle.remove()
    return logits


def run_patching(tokenizer, inst_pack: dict, behavioral: dict) -> dict:
    """Patch instruct residuals into the base model, one layer at a time."""
    print("Patching instruct residuals into the base model...")
    model = load_model(BASE_ID)
    n_layers = behavioral["n_layers"]
    recovery_by_layer = np.zeros(n_layers, dtype=np.float64)
    top1_by_layer = np.zeros(n_layers, dtype=np.float64)
    per_prompt = []

    for item in PROMPTS:
        pid = item["id"]
        text = chat_text(tokenizer, item["user"])
        inputs = encode(tokenizer, text)
        inst_cache = inst_pack["caches"][pid]
        log_i = last_token_logprobs(inst_cache["logits"])
        base_row = next(r for r in behavioral["prompts"] if r["id"] == pid)
        kl_base = max(base_row["kl_instruct_base"], 1e-8)
        instruct_top1 = topk_ids(log_i)[0]

        prompt_recovery = []
        prompt_top1 = []
        for layer in range(n_layers):
            # Use the pre-norm layer output. hidden_states[-1] is after final RMSNorm.
            donor = inst_cache["layers"][layer]
            patched_logits = patch_layer(model, inputs, layer, donor)
            log_p = last_token_logprobs(patched_logits)
            kl_p = kl_div(log_i, log_p)
            recovery = 1.0 - (kl_p / kl_base)
            prompt_recovery.append(recovery)
            prompt_top1.append(topk_ids(log_p)[0] == instruct_top1)
        recovery_by_layer += np.array(prompt_recovery)
        top1_by_layer += np.array(prompt_top1, dtype=np.float64)
        per_prompt.append({"id": pid, "recovery": prompt_recovery, "top1_match": prompt_top1})
        print(f"  patched {pid}")

    del model
    free_memory()
    recovery_by_layer = (recovery_by_layer / len(PROMPTS)).tolist()
    top1_by_layer = (top1_by_layer / len(PROMPTS)).tolist()
    return {
        "mean_kl_recovery": recovery_by_layer,
        "mean_top1_match_instruct": top1_by_layer,
        "prompts": per_prompt,
    }


def plot_weights(weights: dict) -> None:
    layers = [r["layer"] for r in weights["by_layer"]]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(layers, [r["attn"] for r in weights["by_layer"]], marker="o", label="attention")
    ax.plot(layers, [r["mlp"] for r in weights["by_layer"]], marker="o", label="MLP")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Mean relative weight change  ||ΔW|| / ||W_base||")
    ax.set_title("Where instruction tuning moved the weights")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "weight_delta_by_layer.png", dpi=140)
    plt.close(fig)


def plot_residuals(behavioral: dict) -> None:
    cos = behavioral["mean_residual_cosine"]
    xs = list(range(len(cos)))
    labels = ["emb"] + [str(i) for i in range(len(cos) - 2)] + ["norm"]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(xs, cos, marker="o")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=0)
    ax.set_xlabel("Residual stream site (embed, layers 0-22, final norm)")
    ax.set_ylabel("Mean cosine similarity, last token")
    ax.set_title("Base vs instruct residual similarity")
    ax.set_ylim(0.0, 1.02)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "residual_cosine_by_layer.png", dpi=140)
    plt.close(fig)


def plot_patching(patch: dict) -> None:
    rec = patch["mean_kl_recovery"]
    layers = list(range(len(rec)))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(layers, rec, marker="o", label="KL gap closed")
    ax.plot(layers, patch["mean_top1_match_instruct"], marker="o", label="top-1 matches instruct")
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xlabel("Patched layer")
    ax.set_ylabel("Mean recovery across prompts")
    ax.set_title("Causal effect of swapping in instruct residuals")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "patching_recovery_by_layer.png", dpi=140)
    plt.close(fig)


def write_findings(weights: dict, behavioral: dict, patch: dict) -> None:
    w = weights["by_layer"]
    early_w = float(np.mean([r["mean"] for r in w[:6]]))
    late_w = float(np.mean([r["mean"] for r in w[-6:]]))
    cos = behavioral["mean_residual_cosine"]
    early_c = float(np.mean(cos[1:7]))
    late_c = float(np.mean(cos[-6:]))
    rec = patch["mean_kl_recovery"]
    early_r = float(np.mean(rec[:6]))
    late_r = float(np.mean(rec[-6:]))

    lines = [
        "# Findings",
        "",
        f"Device: `{DEVICE}`  ",
        f"Prompts: {len(PROMPTS)}  ",
        f"Next-token top-1 agreement: **{behavioral['top1_agreement']:.1%}**  ",
        f"Mean KL(instruct || base): **{behavioral['mean_kl']:.3f}**",
        "",
        "## Hypothesis checks",
        "",
        f"- Weight change, layers 0-5 vs 18-23: {early_w:.4f} vs {late_w:.4f}",
        f"- Residual cosine, early vs late: {early_c:.3f} vs {late_c:.3f}",
        f"- Patching KL recovery, early vs late: {early_r:.3f} vs {late_r:.3f}",
        "",
        "## Generations",
        "",
    ]
    for row in behavioral["prompts"]:
        lines += [
            f"### {row['id']}: {row['user']}",
            "",
            f"- Base top-1: `{row['base_top1']}`",
            f"- Instruct top-1: `{row['instruct_top1']}`",
            f"- Base: {row['base_generation']!r}",
            f"- Instruct: {row['instruct_generation']!r}",
            "",
        ]
    (RESULTS / "FINDINGS.md").write_text("\n".join(lines))


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    print(f"Device={DEVICE} dtype={DTYPE}")
    tokenizer = load_tokenizer()

    weights = compare_weights()
    (RESULTS / "weights.json").write_text(json.dumps(weights, indent=2))
    plot_weights(weights)

    base_pack = collect_model_caches(BASE_ID, tokenizer)
    inst_pack = collect_model_caches(INSTRUCT_ID, tokenizer)
    behavioral = residual_and_logit_diff(base_pack, inst_pack, tokenizer)
    serializable = {
        k: v
        for k, v in behavioral.items()
        if k != "prompts"
    }
    serializable["prompts"] = [
        {kk: vv for kk, vv in row.items()} for row in behavioral["prompts"]
    ]
    (RESULTS / "behavior.json").write_text(json.dumps(serializable, indent=2))
    plot_residuals(behavioral)

    # Keep instruct caches for donors; drop base caches to save RAM.
    del base_pack
    free_memory()

    patch = run_patching(tokenizer, inst_pack, behavioral)
    (RESULTS / "patching.json").write_text(json.dumps(patch, indent=2))
    plot_patching(patch)

    write_findings(weights, behavioral, patch)
    print(f"Wrote results to {RESULTS}")


if __name__ == "__main__":
    main()
