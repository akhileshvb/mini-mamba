"""Print every checkpoint key/shape/dtype and cross-check against golden modules.txt.

Usage: python scripts/inspect_checkpoint.py [weights_dir] [modules_txt]
"""
import sys
from pathlib import Path

import torch

wdir = Path(sys.argv[1] if len(sys.argv) > 1 else "weights/siso-187m")
mod_txt = Path(sys.argv[2] if len(sys.argv) > 2 else "tests/golden/siso-187m/modules.txt")

sd = torch.load(wdir / "pytorch_model.bin", map_location="cpu", weights_only=True)
total = 0
for k, v in sd.items():
    print(f"{k:55s} {str(tuple(v.shape)):20s} {v.dtype}")
    total += v.numel()
print(f"\n{len(sd)} tensors, {total/1e6:.2f}M params "
      f"(tied lm_head counted {'twice' if 'lm_head.weight' in sd else 'once'})")

# Cross-check: every parameter-holding module in modules.txt should own >=1 key,
# and every key's owning module should be in modules.txt.
modules = {}
for line in mod_txt.read_text().splitlines():
    name, typ = line.split("\t")
    modules[name] = typ
owners = {k.rsplit(".", 1)[0] for k in sd}
param_types = {"Embedding", "Linear", "RMSNorm"}
missing = sorted(m for m, t in modules.items() if t in param_types and m not in owners)
orphans = sorted(o for o in owners if o not in modules)
print("leaf modules with no checkpoint keys:", missing)
print("checkpoint key owners not in modules.txt:", orphans)
