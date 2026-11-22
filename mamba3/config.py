"""Model config shared by the torch reference and the MLX model (no framework imports)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    d_model: int
    n_layer: int
    d_intermediate: int
    vocab_size: int
    d_state: int
    expand: int
    headdim: int
    ngroups: int
    rope_fraction: float
    A_floor: float
    mimo_rank: int = 1
    norm_eps: float = 1e-5     # norm_epsilon default in mixer_seq_simple.create_block
    bc_norm_eps: float = 1e-5  # Mamba3.B_norm / C_norm

    @property
    def d_inner(self) -> int:
        return self.expand * self.d_model

    @property
    def nheads(self) -> int:
        return self.d_inner // self.headdim

    @property
    def num_rope_angles(self) -> int:
        split = int(self.d_state * self.rope_fraction)  # mamba3.py:100-103
        split -= split % 2
        return split // 2

    @property
    def split_sizes(self) -> list[int]:
        """in_proj output split: [z, x, B, C, dd_dt, dd_A, trap, angles] (mamba3.py:106)."""
        bc = self.d_state * self.ngroups * self.mimo_rank
        h = self.nheads
        return [self.d_inner, self.d_inner, bc, bc, h, h, h, self.num_rope_angles]

    @classmethod
    def from_json(cls, path: str | Path) -> "Config":
        raw = json.loads(Path(path).read_text())
        ssm = raw["ssm_cfg"]
        assert ssm["layer"] == "Mamba3" and not ssm["is_mimo"] and not ssm["is_outproj_norm"], \
            "reference only implements SISO without out-proj norm"
        assert raw["rms_norm"] and raw["tie_embeddings"] and not raw["attn_layer_idx"]
        assert raw["vocab_size"] % raw["pad_vocab_size_multiple"] == 0, "vocab padding not handled"
        return cls(
            d_model=raw["d_model"], n_layer=raw["n_layer"], d_intermediate=raw["d_intermediate"],
            vocab_size=raw["vocab_size"], d_state=ssm["d_state"], expand=ssm["expand"],
            headdim=ssm["headdim"], ngroups=ssm["ngroups"], rope_fraction=ssm["rope_fraction"],
            A_floor=ssm["A_floor"],
        )
