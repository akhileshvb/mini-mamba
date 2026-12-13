# Live demo: Mamba-3 1.5B, naive vs optimized

```bash
python -m demo                  # ~10 s to load, then the page opens at http://127.0.0.1:8765
python -m demo --no-browser     # just print the address
```

Close other heavy apps first: the two models take about 9 GB. Press Ctrl-C in the terminal to quit.

## What the two sides are

| | Naive baseline (left) | Optimized (right) |
|---|---|---|
| weights | fp32 | 4-bit GPTQ + Hadamard, 8-bit certified output layer |
| compute | MLX, one operation at a time | fused Metal kernels, compiled steps |
| reading the prompt | one token at a time | chunked scan kernel |
| decoding | one token per 1.5B forward pass | 187M Mamba-3 drafts + n-gram copies, one fused pass verifies several |

Both decode greedily (the most likely token each time), so the two texts differ only where the 4-bit
weights change a near-tied choice. After each run the page shows the speedup and the perplexity of
both outputs under the naive fp32 model (lower = text the reference model finds more likely).

The two runs share one GPU, so they run one after the other: the optimized run is measured first, then
replayed on the same clock as the live naive run. On the right, green tokens were copied by n-gram
lookup, purple ones drafted by the 187M model, black ones are the 1.5B's own; every token is checked
by the 1.5B.

## Suggested flow (about 3 minutes)

1. **Generate** tab, **answer mode** on (the default): click a question (e.g. "Why is the sky blue?")
   and Run. The right side finishes in well under a second while the left is still writing; the
   summary shows ~5-7x, and below it the same run against a tuned bf16 fused-kernel baseline (~2-3x;
   that baseline decodes 2.26x faster than the naive side, `results/1.5b/naive_baseline`).
2. Let the audience ask anything. Answer mode sends their text as "Question: ... Answer:" (shown in
   both panels) and ends the output at the end of the answer or when it starts repeating itself, the
   same rule on both sides. For code, a letter or a story opening, click one of the continuation
   examples (that turns answer mode off) or untick it. With **Run → optimized only** they can try
   many prompts quickly.
3. **Long document** tab: pick "Little Gidding (poem)" and Read document. Both sides read it in
   chunks (~1 s each for ~2,000 tokens: reading a known text is parallel for any Mamba); the point is
   that the model state after the whole document, a fixed 51.7 MB whatever the length, is saved as a
   ~2 MB checkpoint that every question starts from.
4. Click the suggested question ("When was Little Gidding published? ... According to the article,")
   with **stop at end of line** checked, and Run: both sides answer "September 1942".

## Notes

- This is a base (pretrained) model, not a chat model: it continues text. Prompts that set up the
  answer ("Question: ... Answer:", "In one sentence, X is") work best; it can be wrong about facts.
- Greedy decoding can repeat itself on open-ended prompts; that is the model, on both sides. Answer
  mode stops at the first repeated 12-token span, so a fragment of the repeat can still show. Without
  it, loops make the optimized side look faster than it is: n-gram lookup copies them almost for free.
- The first request after loading can be slightly slower; each run is preceded by a short untimed
  warm-up so idle time does not distort the numbers.
- Prompts are limited to 4,096 tokens and documents to 12,288 tokens here.
