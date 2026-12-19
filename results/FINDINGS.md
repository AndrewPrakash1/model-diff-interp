# Findings

Device: `mps`  
Models: `Qwen/Qwen2.5-0.5B` vs `Qwen/Qwen2.5-0.5B-Instruct`  
Prompts: 8, identical chat-formatted tokens  
Next-token top-1 agreement: **62.5%**  
Mean KL(instruct || base): **1.802**

## What the hypothesis got right and wrong

The original guess was: instruction tuning mostly rewrites late layers, while early content representations stay intact.

**Weights.** Layer-average relative change is almost flat: 0.050 in layers 0-5 vs 0.053 in layers 18-23. MLP weights move more than attention weights at every layer. The largest single change is the tied embedding / unembedding matrix, at 11.2%. Mid-network MLPs peak around layers 10-12.

**Activations.** Last-token residuals are almost identical after the embedding (cosine 0.998) and already down to 0.80 by layer 3. They stay in the 0.74-0.87 band through the rest of the stack, then drop to 0.72 after the final RMSNorm. The split is early-to-middle, not "late only."

**Causality.** This is the cleanest result. Patching the instruct residual into the base model closes 20% of the next-token KL gap at layer 0 and 96% at layer 22. Late residuals carry the instruct next-token decision, even though the raw weight deltas are spread across the network.

**Readout.** Patching layer 23 recovers only 81.5%. After that patch, the remaining computation is the base model's final norm and unembedding. Those readout weights changed, so an instruct residual is not fully readable by the base head.

## Behavior

On these prompts the base model often already knows the answer. The instruct model is better at answering in the requested form and at ending the turn with `<|im_end|>`.

| Prompt | Base next token | Instruct next token | KL |
|---|---|---|---|
| Who are you? | I | I | 1.66 |
| Capital of France? | France | The | 1.44 |
| 17 + 25? | 1 | 1 | 1.66 |
| Explain gravity | Gravity | Gravity | 0.16 |
| List three colors | Sure | Red | 6.28 |
| Say hello and stop | Hello | Hello | 0.79 |
| Python add function | Sure | Certainly | 1.57 |
| Tea recipe | Sure | Sure | 0.86 |

The format prompt has the largest distribution gap: instruct starts with the first color, base starts with "Sure".

## Limits

Eight prompts, one 0.5B pair, last-token metrics only. Qwen2.5 base is already somewhat assistant-like, so this is a conservative diff. A less chatty base model would likely show a larger behavioral gap.

## Next experiments

1. Measure which embedding rows moved most, especially chat special tokens.
2. Patch only the last token, then only earlier tokens, to see where the instruct signal sits.
3. Trace the stop-token decision: when does `<|im_end|>` become likely?
4. Repeat on a base/instruct pair whose base model does not already answer questions.
