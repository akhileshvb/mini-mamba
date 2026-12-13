"""Regenerate every paper figure: python -m paper_figures [--out DIR]"""
import argparse
import warnings
from pathlib import Path

from plotnine.exceptions import PlotnineWarning

from . import analysis, method, results
from .common import HERE, register_fonts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "figures", help="output directory (default: paper_figures/figures)")
    args = parser.parse_args()
    panels = args.out / "panels"
    panels.mkdir(parents=True, exist_ok=True)

    warnings.filterwarnings("ignore", category=PlotnineWarning)
    register_fonts()
    method.make(args.out)
    results.make(args.out, panels)
    analysis.make(args.out, panels)
    print(f"wrote figures to {args.out}")


if __name__ == "__main__":
    main()
