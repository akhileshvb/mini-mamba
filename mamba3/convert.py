"""Convert the mamba_ssm checkpoint (pytorch_model.bin) to MLX safetensors.

    python -m mamba3.convert [--src weights/siso-187m] [--dst weights/siso-187m-mlx]

Layout: MLX's nn.Linear / Embedding use the same (out, in) / (vocab, d) layout as torch, so
every tensor is copied as-is. Keys are the ORIGINAL checkpoint keys, unchanged, so anything in
mamba3/model.py traces 1:1 to mamba_ssm and to reference_torch.py. Values stay bf16, bit-exact
(precision is a model-time policy, see mamba3/model.py:Precision).

The only change: `lm_head.weight` is dropped because it is tied to `backbone.embedding.weight`
(asserted bit-identical here; the model re-ties it at load).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch

TIED = {"lm_head.weight": "backbone.embedding.weight"}


def _to_mx(t: torch.Tensor) -> mx.array:
    if t.dtype == torch.bfloat16:
        # numpy has no bf16: move the raw 16-bit patterns and reinterpret them.
        return mx.array(t.view(torch.uint16).numpy()).view(mx.bfloat16)
    return mx.array(t.numpy())


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def convert(src: Path, dst: Path) -> Path:
    sd = torch.load(src / "pytorch_model.bin", map_location="cpu", weights_only=True)
    for tied, target in TIED.items():
        assert torch.equal(sd[tied], sd[target]), f"{tied} is not identical to {target}"
    arrays = {k: _to_mx(v) for k, v in sd.items() if k not in TIED}

    dst.mkdir(parents=True, exist_ok=True)
    out = dst / "model.safetensors"
    metadata = {
        "source": str(src / "pytorch_model.bin"),
        "source_sha256": _sha256(src / "pytorch_model.bin"),
        "tied": json.dumps(TIED),
        "note": "keys identical to mamba_ssm checkpoint; values bit-exact bf16",
    }
    mx.save_safetensors(str(out), arrays, metadata=metadata)
    shutil.copy(src / "config.json", dst / "config.json")

    # Verify round trip bit-exactly.
    back = mx.load(str(out))
    assert set(back) == set(arrays)
    for k, v in sd.items():
        if k in TIED:
            continue
        a = np.array(back[k].view(mx.uint16)) if v.dtype == torch.bfloat16 else np.array(back[k])
        b = v.view(torch.uint16).numpy() if v.dtype == torch.bfloat16 else v.numpy()
        assert a.shape == b.shape and np.array_equal(a, b), k
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=Path("weights/siso-187m"))
    ap.add_argument("--dst", type=Path, default=Path("weights/siso-187m-mlx"))
    args = ap.parse_args()
    out = convert(args.src, args.dst)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB), verified bit-exact")


if __name__ == "__main__":
    main()
