"""Live demo: plain greedy decoding vs hybrid speculative decoding, streamed side by side in time.

    python -m mamba3.demo --prompt "The history of the Roman Empire"
    python -m mamba3.demo                       # interactive: type prompts, empty line to quit
    python -m mamba3.demo --target w8 --n 300   # W8 target (near-lossless) for more speed

Baseline: the target's greedy decoding on the fused kernels, pipelined (mamba3/generate.py), which is
already ~1.4x mlx-lm's Mamba-3 port. Fast: mamba3/speculative.py HybridSpecDecoder with siso/mimo-187m
(W8) as the draft, n-gram prompt lookup, and the fused multi-token verify (mamba3/multistep.py).
In the fast output, tokens are coloured by who proposed them:
  green = copied by n-gram lookup, cyan = drafted by the 187M model, plain = the 1.5B model's own token.
Every token is checked by the 1.5B model, so the text is its greedy output. Both decoders settle bf16
logit near-ties in fp32 (multistep.refined_argmax), so they pick the same token where bf16 rounding
alone would let the verify pass and the decode step disagree.
"""

from __future__ import annotations

import argparse
import sys
import time

import mlx.core as mx
import numpy as np

from eval.common import BOS, tokenizer
from mamba3 import model as M
from mamba3.multistep import refined_argmax
from mamba3.quant import quantize_params
from mamba3.speculative import HybridSpecDecoder

PREC = M.NATIVE_BF16_K
COLOR = {"ngram": "\033[32m", "draft": "\033[36m", "target": ""}
RESET, DIM, BOLD = "\033[0m", "\033[2m", "\033[1m"


class Stream:
    """Prints a growing token list as text (decoding the whole list keeps multi-byte pieces intact)."""

    def __init__(self, tok, color: bool):
        self.tok, self.color, self.ids, self.text = tok, color, [], ""

    def __call__(self, ids, source="target"):
        if not ids:
            return
        self.ids += list(ids)
        text = self.tok.decode(self.ids)
        new, self.text = text[len(self.text):], text
        c = COLOR[source] if self.color else ""
        sys.stdout.write(f"{c}{new}{RESET if c else ''}")
        sys.stdout.flush()


def greedy_stream(cfg, p, prompt: np.ndarray, n_new: int, on_tokens, cert=None) -> float:
    """The baseline: compiled fused-kernel step, pipelined (step t + 1 queued before token t is read).
    cert: a mamba3.certified.CertifiedHead: the step skips the lm_head and the token is the certified
    exact argmax; when a token's candidate set overflows (`ok` False, read with the token, so no
    extra sync), the step already queued with it is redone from the full lm_head's token."""
    fh, lg, cache = M.forward_chunked(cfg, p, mx.array(prompt)[None], prec=PREC, logits="last")
    step = M.compile_step(cfg, p, PREC, logits=cert is None)

    def choose(fh, lg):
        if cert is None:
            return refined_argmax(p, fh, lg), None
        t, ok, _ = cert(fh)
        return t, ok
    tok, ok, fh_tok = refined_argmax(p, fh[:, -1], lg[:, -1]), None, None
    mx.eval(tok, [st.arrays() for st in cache])
    t0 = time.perf_counter()
    for i in range(n_new):
        last = i == n_new - 1
        if not last:
            fh2, lg2, cache2 = step(tok, cache)
            nxt, ok2 = choose(fh2, lg2)
            mx.async_eval(nxt, ok2, [st.arrays() for st in cache2])
        if ok is not None and not ok.item():           # rare: redo with the full lm_head's token
            tok = refined_argmax(p, fh_tok, M._lin(fh_tok, p["lm_head.weight"], PREC))
            if not last:
                fh2, lg2, cache2 = step(tok, cache)
                nxt, ok2 = choose(fh2, lg2)
                mx.async_eval(nxt, ok2, [st.arrays() for st in cache2])
        on_tokens([tok.item()])
        if not last:
            tok, ok, fh_tok, cache = nxt, ok2, fh2, cache2
    return time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompt", help="text prompt (omit for interactive mode)")
    ap.add_argument("--n", type=int, default=200, help="tokens to generate")
    ap.add_argument("--family", default="siso", choices=["siso", "mimo"])
    ap.add_argument("--target", default="bf16", choices=["bf16", "w8"], help="w8: 8-bit target weights (near-lossless)")
    ap.add_argument("--no-baseline", action="store_true", help="only run the fast decoder")
    ap.add_argument("--no-color", action="store_true")
    args = ap.parse_args()

    tok = tokenizer()
    print(f"{DIM}loading {args.family}-1.5b ({args.target}) + {args.family}-187m (W8 draft)...{RESET}", flush=True)
    cfg, p = M.load_model(f"weights/{args.family}-1.5b-mlx", prec=PREC)
    if args.target == "w8":
        p = quantize_params(p, bits=8)
    dcfg, dp = M.load_model(f"weights/{args.family}-187m-mlx", prec=PREC)
    fast = HybridSpecDecoder(cfg, p, dcfg, quantize_params(dp, bits=8), PREC, refine=True)
    warm = np.array([BOS, *tok("Warm up the compiled shapes.", add_special_tokens=False).input_ids], np.int32)
    fast.warmup(warm)
    greedy_stream(cfg, p, warm, 4, lambda ids: None)

    prompts = [args.prompt] if args.prompt else iter(lambda: input(f"\n{BOLD}prompt> {RESET}"), "")
    for text in prompts:
        ids = np.array([BOS, *tok(text, add_special_tokens=False).input_ids], np.int32)
        base_s = None
        if not args.no_baseline:
            print(f"\n{BOLD}── baseline: greedy, fused kernels ──{RESET}\n{text}", end="")
            s = Stream(tok, False)
            base_s = greedy_stream(cfg, p, ids, args.n, s)
            base_ids = s.ids
            print(f"\n{DIM}{args.n / base_s:.1f} tok/s{RESET}")
        print(f"\n{BOLD}── fast: hybrid speculative (n-gram + 187M draft, fused multi-token verify) ──{RESET}\n{text}", end="")
        s = Stream(tok, not args.no_color)
        r = fast.generate(ids, args.n, on_tokens=s)
        st = fast.stats
        print(f"\n{DIM}{args.n / r.seconds:.1f} tok/s, {r.tokens_per_round:.2f} tokens per 1.5B forward "
              f"({st['ngram_rounds']} n-gram rounds, {st['model_rounds']} draft rounds){RESET}")
        if not args.no_color:
            print(f"{DIM}legend: {COLOR['ngram']}n-gram copy{RESET}{DIM}  {COLOR['draft']}187M draft{RESET}{DIM}  "
                  f"plain = 1.5B's own token{RESET}")
        if base_s is not None:
            same = int(np.argmax(np.append(np.array(r.tokens) != np.array(base_ids[:args.n]), True)))
            print(f"{BOLD}speedup x{base_s / r.seconds:.2f}{RESET}  "
                  f"{DIM}(identical to baseline for {same}/{args.n} tokens; a divergence is a bf16 near-tie){RESET}")


if __name__ == "__main__":
    main()
