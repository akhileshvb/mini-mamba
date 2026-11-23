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
    mimo_rank: int = 1         # R; SISO is R = 1 with no mimo_x/z/o parameters
    mimo: bool = False         # is_mimo in config.json; stays True for a MIMO model truncated to R = 1
    fused_add_norm: bool = True  # False for the MIMO checkpoint (only affects bf16 rounding, §8)
    chunk_size: int = 64       # CUDA prefill chunk length (64 SISO, 16 MIMO); our scan accepts any
    norm_eps: float = 1e-5     # norm_epsilon default in mixer_seq_simple.create_block
    bc_norm_eps: float = 1e-5  # Mamba3.B_norm / C_norm
    layer_ranks: tuple | None = None  # per-layer MIMO rank after structural rank pruning (eval/rank.py prune)

    def layer(self, i: int) -> "Config":
        """The config layer i runs with: mimo_rank = layer_ranks[i] if per-layer ranks are set."""
        if self.layer_ranks is None:
            return self
        from dataclasses import replace
        return replace(self, mimo_rank=self.layer_ranks[i], layer_ranks=None)

    @property
    def d_inner(self) -> int:
        return self.expand * self.d_model

    @property
    def nheads(self) -> int:
        return self.d_inner // self.headdim

    @property
    def is_mimo(self) -> bool:
        return self.mimo

    @property
    def rotate_pairwise(self) -> bool:
        """SISO rotates interleaved pairs (2i, 2i+1); MIMO rotates halves (i, i + N/2)
        (mamba3.py:360-368; mamba3_mimo_fwd.py:265-275)."""
        return not self.is_mimo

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
        assert ssm["layer"] == "Mamba3" and not ssm["is_outproj_norm"], \
            "out-proj norm (is_outproj_norm) not implemented"
        assert raw["rms_norm"] and raw["tie_embeddings"] and not raw["attn_layer_idx"]
        assert raw["residual_in_fp32"], "residual stream is always fp32 here"
        assert raw["vocab_size"] % raw["pad_vocab_size_multiple"] == 0, "vocab padding not handled"
        return cls(
            d_model=raw["d_model"], n_layer=raw["n_layer"], d_intermediate=raw["d_intermediate"],
            vocab_size=raw["vocab_size"], d_state=ssm["d_state"], expand=ssm["expand"],
            headdim=ssm["headdim"], ngroups=ssm["ngroups"], rope_fraction=ssm["rope_fraction"],
            A_floor=ssm["A_floor"],
            mimo_rank=ssm["mimo_rank"] if ssm["is_mimo"] else 1, mimo=bool(ssm["is_mimo"]),  # mamba3.py:87-88
            fused_add_norm=raw["fused_add_norm"], chunk_size=ssm["chunk_size"],
        )
