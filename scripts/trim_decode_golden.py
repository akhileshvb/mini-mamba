"""Write decode_trimmed.npz from decode.npz: what the tests use.

Usage: python scripts/trim_decode_golden.py [golden_dir]

decode_mode "step" (SISO): drop the step states except at steps KEEP_STEPS (listed in kept_steps).
decode_mode "prefill_snapshots" (MIMO): decode.npz already holds only the saved steps (save_steps);
step_logits is identical to parallel_logits by construction (asserted) and is dropped; kept_steps =
save_steps.
"""
import sys
from pathlib import Path

import numpy as np

KEEP_STEPS = (0, 1, 15, 63)
gdir = Path(sys.argv[1] if len(sys.argv) > 1 else "tests/golden/siso-187m")
src = np.load(gdir / "decode.npz", allow_pickle=False)
mode = str(src["decode_mode"]) if "decode_mode" in src.files else "step"
out = {}
if mode == "prefill_snapshots":
    assert np.array_equal(src["step_logits"], src["parallel_logits"])
    out = {k: src[k] for k in src.files if k != "step_logits"}
    out["kept_steps"] = src["save_steps"]
else:
    keep_prefixes = tuple(f"step{s:03d}__" for s in KEEP_STEPS)
    for k in src.files:
        is_step_state = k.startswith("step") and not k.startswith("step_")
        if not is_step_state or k.startswith(keep_prefixes):
            out[k] = src[k]
    out["kept_steps"] = np.array(KEEP_STEPS)
np.savez(gdir / "decode_trimmed.npz", **out)
print(f"[{mode}] kept {len(out)} of {len(src.files)} arrays")
