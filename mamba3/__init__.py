import os

# MLX CUDA runs fp32 matmuls as TF32 by default (~3e-4 rel. error); fp32 baselines and parity tests
# need true fp32, as on Apple silicon. No-op on Metal.
os.environ.setdefault("MLX_ENABLE_TF32", "0")
