"""Write decode_trimmed.npz: decode.npz minus step states except at a few steps.

Usage: python scripts/trim_decode_golden.py [golden_dir]
"""
import sys
from pathlib import Path

import numpy as np

KEEP_STEPS = (0, 1, 15, 63)
gdir = Path(sys.argv[1] if len(sys.argv) > 1 else "tests/golden/siso-187m")
src = np.load(gdir / "decode.npz", allow_pickle=False)
keep_prefixes = tuple(f"step{s:03d}__" for s in KEEP_STEPS)
out = {}
for k in src.files:
    is_step_state = k.startswith("step") and not k.startswith("step_")
    if not is_step_state or k.startswith(keep_prefixes):
        out[k] = src[k]
out["kept_steps"] = np.array(KEEP_STEPS)
np.savez(gdir / "decode_trimmed.npz", **out)
print(f"kept {len(out)} of {len(src.files)} arrays")
