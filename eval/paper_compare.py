"""Our zero-shot numbers (eval/quality.py zeroshot) vs the paper's 180M rows.

    python -m eval.paper_compare [--out results/]

Paper values: Mamba-3 (arXiv 2603.15569), Table 3, "Downstream language modeling evaluations on
models trained with 100B FineWeb-Edu tokens", rows Mamba-3-SISO-180M and Mamba-3-MIMO-180M (MIMO
R = 4), copied from the PDF's text layer (page 12). Protocol per the paper's Appendix D: zero-shot,
LM Evaluation Harness v0.4.3 (ours: 0.4.13, 0-shot). The paper's table also has FW-Edu ppl and
OpenBookQA, which we did not run. Metrics: LAMBADA ppl and acc, HellaSwag acc_norm, PIQA acc, ARC-E
acc, ARC-C acc_norm, WinoGrande acc (the paper's column labels).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval.common import write_csv, write_json

PAPER_TABLE3_180M = {
    "siso-187m": {"lambada_ppl": 37.7, "lambada_acc": 32.5, "hellaswag_acc_norm": 40.8, "piqa_acc": 66.1,
                  "arc_easy_acc": 61.5, "arc_challenge_acc_norm": 27.9, "winogrande_acc": 52.0},
    "mimo-187m": {"lambada_ppl": 32.1, "lambada_acc": 34.0, "hellaswag_acc_norm": 41.0, "piqa_acc": 66.7,
                  "arc_easy_acc": 60.6, "arc_challenge_acc_norm": 27.7, "winogrande_acc": 52.9},
}
# (our metric name) -> (lm-eval task, metric key, scale to the paper's units)
METRICS = {
    "lambada_ppl": ("lambada_openai", "perplexity", 1.0),
    "lambada_acc": ("lambada_openai", "acc", 100.0),
    "hellaswag_acc_norm": ("hellaswag", "acc_norm", 100.0),
    "piqa_acc": ("piqa", "acc", 100.0),
    "arc_easy_acc": ("arc_easy", "acc", 100.0),
    "arc_challenge_acc_norm": ("arc_challenge", "acc_norm", 100.0),
    "winogrande_acc": ("winogrande", "acc", 100.0),
}


def main(args):
    rows = []
    for model, paper in PAPER_TABLE3_180M.items():
        res = json.load(open(args.out / f"quality_zeroshot_{model}_native_bf16.json"))["results"]
        for name, (task, key, scale) in METRICS.items():
            ours, se = res[task][f"{key},none"] * scale, res[task][f"{key}_stderr,none"] * scale
            rows.append({"model": model, "precision": "native_bf16", "metric": name, "ours": round(ours, 2),
                         "ours_stderr": round(se, 2), "paper": paper[name], "diff": round(ours - paper[name], 2),
                         "diff_in_stderr": round((ours - paper[name]) / se, 2)})
            print(f"{model:10s} {name:24s} ours {ours:6.2f} ± {se:4.2f}  paper {paper[name]:5.1f}  "
                  f"diff {ours - paper[name]:+5.2f} ({(ours - paper[name]) / se:+.1f} se)")
    write_csv(args.out / "quality_zeroshot_vs_paper.csv", rows)
    write_json(args.out / "quality_zeroshot_vs_paper.json", {
        "meta": {"paper": "arXiv 2603.15569 Table 3 (PDF text layer, p. 12), 180M rows, 100B FineWeb-Edu tokens",
                 "paper_protocol": "zero-shot, LM Evaluation Harness v0.4.3 (Appendix D)",
                 "ours": "lm_eval 0.4.13, num_fewshot 0, native_bf16 (eval/quality.py)",
                 "not_compared": ["FW-Edu ppl", "OpenBookQA", "Average"]}, "rows": rows})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("results"))
    main(ap.parse_args())
