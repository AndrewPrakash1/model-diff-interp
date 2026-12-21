# notes from the first run

ran this on mps, 8 prompts, same chat template for both models.

top-1 next token agreed on 5/8 prompts. mean KL(instruct || base) was 1.80.

## generations

base already knows a lot of the answers. on "capital of France" it starts with the wrong sentence (`France is the capital of France`) and then says Paris. instruct just says `The capital of France is Paris.` and stops with `<|im_end|>`.

same pattern on math: both get 42, base then loops on junk tokens. instruct writes a sentence and stops.

the format prompt was the biggest gap. I asked for three colors, one per line. instruct started with `Red`. base started with `Sure`. KL was 6.28 there, vs 0.16 on the gravity prompt where both just start with `Gravity`.

so the behavioral story is mostly format + turn taking. the knowledge is often already there.

## weights

I expected later layers to move more. they didn't, not really.

mean relative change:
- layers 0-5: 0.050
- layers 18-23: 0.053

MLP weights moved more than attention at every layer. the biggest single tensor was the tied embedding / lm_head, 11.2%. mid MLPs peak around layers 10-12.

plot: `weight_delta_by_layer.png`

## residuals

last-token cosine is 0.998 at the embedding, then drops fast. by layer 3 it's already ~0.80. after that it sits around 0.74-0.87 until the final RMSNorm, where it drops to 0.72.

so the residual streams split early/mid, not only at the end.

plot: `residual_cosine_by_layer.png`

## patching

this is the part I trust more than the weight plot.

I ran the base model and replaced the residual at one layer with the instruct residual from the same tokens. recovery = fraction of the next-token KL gap that closes.

- layer 0: 20%
- layer 11: 80%
- layer 22: 96%
- layer 23: 81%

late residuals carry the instruct next token, even though the raw weight deltas are spread out.

layer 23 being worse than layer 22 is annoying but I think it's real. after patching layer 23, the only thing left is the base model's final norm + unembed. those weights changed, so an instruct residual is not fully readable by the base head.

one bug from the first attempt: I patched using `hidden_states[-1]`. on this transformers version that tensor is *after* the final RMSNorm, but the layer-23 hook sits *before* the norm. recovery at layer 23 collapsed. fixed by caching the actual layer outputs with forward hooks.

plot: `patching_recovery_by_layer.png`

## limits

8 prompts, one 0.5B pair, last token only. Qwen2.5 base is already a bit assistant-like, so this is a conservative diff.

## next

- which embedding rows moved, especially `<|im_start|>` / `<|im_end|>`
- patch only the last token vs earlier tokens
- when does `<|im_end|>` become the likely next token
- try a base model that does not already answer questions
