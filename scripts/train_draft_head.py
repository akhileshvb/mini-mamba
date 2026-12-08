"""Train the recurrent draft head (mamba3/draft_head.py) by self-distillation from the 1.5B model.

    python -m scripts.train_draft_head --data data/draft_head/siso-1.5b --out weights/draft-head/siso-1.5b.safetensors

Data: scripts/gen_draft_data.py (the 1.5B model's own samples and its final hidden states). The last
shard is held out for validation. No external text is used.

For each row and position t the head reads (h_t, x_{t+1}) and predicts ĥ_{t+1}. Losses:
  ce   soft cross-entropy against the target's next-token distribution softmax(lm_head(h_{t+1}))
       (forward KL up to a constant; the target needs no storage, it is recomputed from h_{t+1})
  reg  smooth-L1 between ĥ_{t+1} and h_{t+1} (in units of h's RMS), so ĥ can be fed back.
When drafting, steps after the first read the head's own ĥ instead of the target's h. A second pass
trains for that: a random fraction (--mix) of the input features are replaced by the first pass's
ĥ (gradient stopped), so the head learns to continue from its own guesses as well as from true
features. Both passes are scored.

Metrics: acc = top-1 agreement with the target (the per-token acceptance of greedy drafting);
acc_mix = the same in the mixed pass; chain = on the greedy segments of held-out rows, the mean
number of tokens accepted when drafting --k tokens recurrently (the actual drafting procedure).
"""

from __future__ import annotations

import argparse
import json
import time
from functools import partial
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_map

from mamba3 import draft_head as DH
from mamba3 import model as M

TRAIN_PREC = M.FP32                # differentiable op-by-op path (the fused kernels have no gradients)


class Data:
    def __init__(self, root: Path):
        shards = sorted(int(f.stem.split("_")[1]) for f in root.glob("meta_*.json"))
        assert len(shards) >= 2, f"need >= 2 finished shards in {root}"
        self.ids = [np.load(root / f"ids_{s}.npy") for s in shards]
        self.feat = [np.load(root / f"feat_{s}.npy", mmap_mode="r") for s in shards]
        self.meta = [json.loads((root / f"meta_{s}.json").read_text()) for s in shards]
        self.train = [(s, r) for s in range(len(shards) - 1) for r in range(len(self.ids[s]))]
        self.val_shard = len(shards) - 1
        self.n_tokens = sum(i.shape[0] * (i.shape[1] - 1) for i in self.ids[:-1])

    def rows(self, pairs):
        ids = np.stack([self.ids[s][r] for s, r in pairs])
        feat = np.stack([self.feat[s][r] for s, r in pairs])
        return mx.array(ids), DH.bf16_feats(feat)


def measure_scales(cfg, p, data: Data, layer: int):
    """RMS of h, of the embedding rows, and of the target's residual stream entering `layer`."""
    ids, feats = data.rows([(0, 0), (0, 1)])
    rms = lambda a: float(mx.sqrt(mx.mean(mx.square(a.astype(mx.float32)))))   # noqa: E731
    h = M.embed(p, ids[:, :-1])
    res = None
    st = M.init_cache(cfg, 2)
    for i in range(layer % cfg.n_layer):
        h, res, _ = M.block_step(cfg, p, i, h, res, st[i], M.NATIVE_BF16, None, "prefill", None, M.mixer_chunked)
        mx.eval(h, res)
    return rms(feats), rms(p["backbone.embedding.weight"][ids]), rms(h + res)


def make_loss(hcfg, emb, lm_w, rms_h: float, mix: float, w_reg: float):
    def logits(x):
        return (x.astype(lm_w.dtype) @ lm_w.T).astype(mx.float32)

    def scores(hhat, neg_ent, tgt_p, tgt_arg, h_next):
        logq = logits(hhat)
        logq = logq - mx.logsumexp(logq, axis=-1, keepdims=True)
        ce = neg_ent - mx.mean(mx.sum(tgt_p * logq, axis=-1))    # = KL(p || q)
        d = mx.abs((hhat - h_next.astype(mx.float32)) / rms_h)
        reg = mx.mean(mx.where(d < 1, 0.5 * d * d, d - 0.5))
        acc = mx.mean((mx.argmax(logq, axis=-1) == tgt_arg).astype(mx.float32))
        return ce, reg, acc

    def loss_fn(hp, feats, ids, mask):
        L = feats.shape[1] - 1
        f_in, nxt, h_next = feats[:, :L], ids[:, 1:L + 1], feats[:, 1:L + 1]
        tl = logits(h_next)
        tgt_logp = tl - mx.logsumexp(tl, axis=-1, keepdims=True)
        tgt_p = mx.exp(tgt_logp)
        neg_ent = mx.stop_gradient(mx.mean(mx.sum(tgt_p * tgt_logp, axis=-1)))   # KL = -H(p) - Σ p log q
        tgt_p, tgt_arg = mx.stop_gradient(tgt_p.astype(mx.bfloat16)), mx.argmax(tl, axis=-1)
        del tl, tgt_logp
        hhat1, _ = DH.head_seq(hcfg, hp, emb, f_in, nxt, None, TRAIN_PREC)
        ce1, reg1, acc1 = scores(hhat1, neg_ent, tgt_p, tgt_arg, h_next)
        if mix <= 0:
            return ce1 + w_reg * reg1, (ce1, reg1, acc1, acc1)
        # the guess for h_{t+1} replaces the true h_{t+1} at masked positions t + 1
        prev = mx.stop_gradient(hhat1[:, :-1]).astype(f_in.dtype)
        f_mix = mx.concatenate([f_in[:, :1], mx.where(mask[:, 1:L, None], prev, f_in[:, 1:])], axis=1)
        hhat2, _ = DH.head_seq(hcfg, hp, emb, f_mix, nxt, None, TRAIN_PREC)
        ce2, reg2, acc2 = scores(hhat2, neg_ent, tgt_p, tgt_arg, h_next)
        loss = 0.5 * (ce1 + ce2) + w_reg * 0.5 * (reg1 + reg2)
        return loss, (ce1, reg1, acc1, acc2)
    return loss_fn


def chain_eval(hcfg, hp, emb, lm_w, data: Data, k: int, n_rows: int = 8, starts_per_row: int = 8,
               seed: int = 0):
    """Mean tokens accepted per drafting round of k tokens, simulated exactly on greedy segments of
    held-out rows (there the stored token is the target's argmax, so the stored features are what the
    target computes while decoding greedily). Step 0 reads the true h_t; later steps read ĥ."""
    s = data.val_shard
    meta = data.meta[s]
    rows = [r for r in range(len(data.ids[s])) if meta["greedy_row"][r]][:n_rows]
    rng = np.random.default_rng(seed)
    hp_eval = hp
    accepted, firsts = [], []
    for r in rows:
        ids, feats = data.rows([(s, r)])
        g = meta["greedy_from"][r]
        L = feats.shape[1]
        for t in sorted(rng.choice(np.arange(g + 1, L - k - 1), starts_per_row, replace=False)):
            # state after (h_j, x_{j+1}) for j < t, then step 0 with (h_t, x_{t+1})
            _, st = DH.head_seq(hcfg, hp_eval, emb, feats[:, :t], ids[:, 1:t + 1], None, TRAIN_PREC)
            f, x = feats[:, t], ids[:, t + 1]
            n_ok = 0
            for j in range(k):
                hhat, st = DH.head_seq(hcfg, hp_eval, emb, f, x, st, TRAIN_PREC, M.mixer_step, "step")
                pred = mx.argmax((hhat.astype(lm_w.dtype) @ lm_w.T), axis=-1)
                if int(pred[0]) != int(ids[0, t + 2 + j]):
                    break
                n_ok += 1
                f, x = hhat, pred
            accepted.append(n_ok)
            firsts.append(n_ok > 0)
    return float(np.mean(accepted)), float(np.mean(firsts))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="siso-1.5b")
    ap.add_argument("--data", default="data/draft_head/siso-1.5b")
    ap.add_argument("--out", default="weights/draft-head/siso-1.5b.safetensors")
    ap.add_argument("--layer", type=int, default=-1, help="target block to initialize from")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--mix", type=float, default=0.3, help="fraction of features replaced in the 2nd pass")
    ap.add_argument("--w-reg", type=float, default=1.0)
    ap.add_argument("--k", type=int, default=4, help="draft length for the chain metric")
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--max-steps", type=int, default=0, help="stop early (smoke tests)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mem-gb", type=int, default=12, help="MLX memory limit")
    args = ap.parse_args()

    mx.set_cache_limit(1 << 30)                       # do not hoard freed buffers (24 GB machine)
    mx.set_memory_limit(args.mem_gb << 30)
    data = Data(Path(args.data))
    cfg, p = M.load_model(f"weights/{args.model}-mlx", M.NATIVE_BF16)
    hcfg = DH.head_config(cfg)
    emb = lm_w = p["backbone.embedding.weight"]          # tied, frozen, bf16
    rms_h, rms_e, rms_u = measure_scales(cfg, p, data, args.layer)
    hp = DH.init_head(cfg, p, args.layer, rms_h, rms_e, rms_u)
    for k in list(p):                                    # keep only what the head needs
        if k.startswith("backbone.layers."):
            del p[k]
    mx.eval(hp)
    n_par = sum(v.size for v in hp.values())
    print(f"train {data.n_tokens / 1e6:.2f}M tokens in {len(data.train)} rows; head {n_par / 1e6:.1f}M params; "
          f"rms h {rms_h:.3f} e {rms_e:.4f} u {rms_u:.2f}", flush=True)

    loss_fn = make_loss(hcfg, emb, lm_w, rms_h, args.mix, args.w_reg)
    steps = args.max_steps or int(args.epochs * len(data.train) / args.batch)
    sched = optim.join_schedules([optim.linear_schedule(args.lr / args.warmup, args.lr, args.warmup),
                                  optim.cosine_decay(args.lr, max(1, steps - args.warmup))], [args.warmup])
    opt = optim.AdamW(learning_rate=sched, weight_decay=0.0)
    vg = mx.value_and_grad(loss_fn, argnums=0)
    state = [hp, opt.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def train_step(feats, ids, mask):
        (loss, aux), grads = vg(hp, feats, ids, mask)
        grads = tree_map(lambda g: mx.clip(g, -1.0, 1.0), grads)
        opt.update(hp, grads)
        return loss, aux

    def evaluate():
        val = [(data.val_shard, r) for r in range(min(16, len(data.ids[data.val_shard])))]
        tot = np.zeros(4)
        for i in range(0, len(val), args.batch):
            ids, feats = data.rows(val[i:i + args.batch])
            mask = mx.zeros(ids[:, :-1].shape, mx.bool_)   # no mixing: the teacher-forced score
            _, aux = loss_fn(hp, feats, ids, mask)
            mx.eval(aux)
            tot += np.array([float(a) for a in aux])
        tot /= -(-len(val) // args.batch)
        chain, first = chain_eval(hcfg, hp, emb, lm_w, data, args.k, seed=args.seed)
        return {"val_kl": tot[0], "val_reg": tot[1], "val_acc": tot[2], f"chain@{args.k}": chain, "first": first}

    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(data.train))
    log = []
    print("step 0", {k: round(v, 4) for k, v in evaluate().items()}, flush=True)
    t0, pos, run = time.perf_counter(), 0, np.zeros(5)
    for s in range(steps):
        if pos + args.batch > len(order):
            order, pos = rng.permutation(len(data.train)), 0
        ids, feats = data.rows([data.train[j] for j in order[pos:pos + args.batch]])
        pos += args.batch
        mask = mx.array(rng.random(ids[:, :-1].shape) < args.mix)
        loss, aux = train_step(feats, ids, mask)
        mx.eval(loss, aux, state)
        run += np.array([float(loss)] + [float(a) for a in aux])
        if (s + 1) % 25 == 0:
            run /= 25
            dt = time.perf_counter() - t0
            print(f"step {s + 1}/{steps} loss {run[0]:.4f} kl {run[1]:.4f} reg {run[2]:.4f} acc {run[3]:.3f} "
                  f"acc_mix {run[4]:.3f} | {25 * args.batch * (feats.shape[1] - 1) / dt:.0f} tok/s "
                  f"lr {float(sched(mx.array(s))):.2e} peak {mx.get_peak_memory() / 2**30:.1f} GB", flush=True)
            run, t0 = np.zeros(5), time.perf_counter()
        if (s + 1) % args.eval_every == 0 or s + 1 == steps:
            ev = evaluate()
            ev["step"] = s + 1
            log.append(ev)
            print("eval", {k: round(v, 4) for k, v in ev.items()}, f"peak {mx.get_peak_memory() / 2**30:.1f} GB", flush=True)
            DH.save_head(args.out, hp, {"model": args.model, "layer": args.layer, "step": s + 1,
                                        **{k: v for k, v in ev.items()}})
            t0 = time.perf_counter()
    Path(args.out).with_suffix(".json").write_text(json.dumps({"args": vars(args), "evals": log}, indent=1))


if __name__ == "__main__":
    main()
