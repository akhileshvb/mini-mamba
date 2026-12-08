"""Live demo: the Mamba-3 1.5B, naive vs optimized, side by side in the browser.

    python -m demo                  # loads the models (~10 s), then opens http://127.0.0.1:8765
    python -m demo --port 9000 --no-browser

Needs weights/siso-1.5b-mlx, weights/siso-1.5b-w4, weights/siso-187m-mlx (see README) and about
10 GB of free memory. Press Ctrl-C to quit.
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NEEDED = ["weights/siso-1.5b-mlx/model.safetensors", "weights/siso-1.5b-mlx/certified_U32.npy",
          "weights/siso-1.5b-w4/weights.safetensors", "weights/siso-187m-mlx/model.safetensors",
          "results/state_decay_gain_siso-1.5b.npy", "data/tokenizer-llama31/tokenizer.json"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to let other machines on the network connect")
    ap.add_argument("--no-browser", action="store_true", help="do not open a browser tab")
    args = ap.parse_args()

    missing = [p for p in NEEDED if not (ROOT / p).exists()]
    if missing:
        sys.exit("missing files (see README):\n  " + "\n  ".join(missing))

    import mlx.core as mx

    from demo.server import GpuWorker, serve

    mx.set_cache_limit(2 * 2**30)
    t0 = time.perf_counter()
    worker = GpuWorker(log=lambda msg: print(msg, flush=True))
    worker.wait_ready()
    server = serve(worker, args.host, args.port)
    url = f"http://{'127.0.0.1' if args.host == '0.0.0.0' else args.host}:{args.port}"
    print(f"ready in {time.perf_counter() - t0:.0f} s: {url}   (Ctrl-C to quit)", flush=True)
    if not args.no_browser:
        threading.Timer(0.5, webbrowser.open, (url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
