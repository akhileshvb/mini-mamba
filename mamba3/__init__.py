import os

# MLX's CUDA backend runs fp32 matmuls in TF32 unless told otherwise (~3e-4 relative error); the
# fp32 baselines and parity tests assume true fp32, as on Apple silicon. No effect on Metal.
os.environ.setdefault("MLX_ENABLE_TF32", "0")
