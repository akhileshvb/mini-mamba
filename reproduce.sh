#!/usr/bin/env bash
# One entry point for everything in this repo. Run from anywhere; paths are relative to the repo root.
#
#   ./reproduce.sh setup                 Python env, model weights (4 checkpoints, ~13 GB) and eval data
#   ./reproduce.sh test                  test suite (~7 min; tests whose inputs are missing are skipped)
#   ./reproduce.sh figures               every figure and the poster from the committed results/ (~2 min)
#   ./reproduce.sh experiments [GROUP..] rerun experiments and overwrite results/ (all groups: most of a day)
#   ./reproduce.sh list                  the experiment groups and their commands
#   ./reproduce.sh demo                  live side-by-side demo (needs the `fast` group's weights)
#   ./reproduce.sh all                   setup, test, experiments, figures
#
# Needs Apple silicon (the kernels are Metal; numbers in results/ are from an M4 Pro with 24 GB) and
# Python 3.13. Each experiment command logs to logs/<group>.log; a failing command is reported at the
# end and does not stop the others.

set -uo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python
HF=.venv/bin/hf
MODELS=(siso-187m mimo-187m siso-1.5b mimo-1.5b)

# ------------------------------------------------------------------------------------------- setup
setup() {
  set -e
  if [ ! -x "$PY" ]; then
    if command -v uv >/dev/null; then uv venv .venv --python 3.13; else python3.13 -m venv .venv; fi
  fi
  if command -v uv >/dev/null; then
    uv pip install --python "$PY" -r requirements.txt
  else
    "$PY" -m pip install -r requirements.txt
  fi
  for m in "${MODELS[@]}"; do
    [ -f "weights/$m/pytorch_model.bin" ] || "$HF" download "state-spaces/mamba3-$m" --local-dir "weights/$m"
    [ -f "weights/$m-mlx/model.safetensors" ] || "$PY" -m mamba3.convert --src "weights/$m" --dst "weights/$m-mlx"
  done
  "$HF" download Salesforce/wikitext --repo-type dataset --local-dir data/wikitext \
    --include "wikitext-103-raw-v1/test-*" --include "wikitext-103-raw-v1/train-00000-*"
  "$HF" download unsloth/Meta-Llama-3.1-8B tokenizer.json tokenizer_config.json special_tokens_map.json \
    --local-dir data/tokenizer-llama31
  set +e
  echo "setup done. Optional, for the mlx-lm baseline rows of the kernels and stack groups:"
  echo "  uv pip install --python $PY --no-deps 'mlx-lm @ git+https://github.com/ml-explore/mlx-lm.git@refs/pull/1021/head'"
}

# ------------------------------------------------------------------------------------- experiments
# Each group is a list of commands, run in order. Groups are ordered so that every group's inputs
# come from groups before it (state_decay_gain_<model>.npy is computed by whichever command needs it first).
EXPERIMENTS=(quality angles quant_state quant_weights deploy rank kernels stack spec state_decay
        checkpoint compose fast naive_baseline)

group_quality() {
  run eval.quality ppl
  run eval.quality zeroshot
  run eval.quality compare
  run eval.quality zeroshot --models siso-1.5b mimo-1.5b
}
group_angles() {
  if [ -f tests/golden/siso-187m/decode_trimmed.npz ]; then run eval.angles drift
  else echo "  skip eval.angles drift: needs the CUDA golden files (tests/golden/, see README)"; fi
  run eval.angles offset
  run eval.angles quant
  run eval.angles timescale
  run eval.angles offset --model mimo-1.5b --out results/1.5b
  run eval.angles quant --model mimo-1.5b --out results/1.5b
}
group_quant_state() {
  run eval.quant_study ef
  run eval.quant_study loo
  run eval.quant_study state
  run eval.quant_study state_rounding
  run eval.quant_study state --models mimo-1.5b --state-fields angle --out results/1.5b
  run eval.quant_study state_rounding --models mimo-1.5b --state-bits 8 --out results/1.5b
}
group_quant_weights() {
  run eval.quant_study weights
  run eval.quant_study weights --long
  run eval.quant_study granularity
  run eval.quant_study modules
  run eval.quant_study method
  run eval.quant_study method_exact
  run eval.quant_study hadamard
}
group_deploy() {
  run eval.quant_study deploy_table
  run eval.quant_study deploy_pipeline
  run eval.quant_study deploy_zeroshot
  run eval.quant_study deploy_save
  run eval.quant_study deploy_save --models mimo-1.5b siso-1.5b --lean --out results/1.5b
}
group_rank() {
  run eval.rank contrib
  run eval.rank prune
}
group_kernels() {
  run eval.kernels baseline
  run eval.kernels breakdown
  run eval.kernels deploy
  run eval.kernels baseline --models siso-1.5b mimo-1.5b --out results/1.5b
  run eval.kernels breakdown --models siso-1.5b mimo-1.5b --out results/1.5b
}
group_stack() {
  run eval.stack
  run eval.stack --models mimo-1.5b siso-1.5b --out results/1.5b
}
group_spec() {
  run eval.spec_decode heads
  run eval.spec_decode spec --models siso-1.5b mimo-1.5b --prec native_bf16_kernels --drafts rtn --out results/1.5b
  run eval.spec_decode spec --models siso-1.5b mimo-1.5b --prec native_bf16 --drafts rtn --out results/1.5b/native_bf16
  run eval.spec_hybrid
}
group_state_decay() {
  local W=(--windows 4 --len 4096)
  run eval.state_decay sens --models mimo-187m --layers 0 1 2 3 4 --heads-per-layer 24
  run eval.state_decay sens --models siso-187m --layers 0 1 2 3 4 --heads-per-layer 24 --out results/siso_sens
  run eval.state_decay alloc "${W[@]}"
  run eval.state_decay alloc "${W[@]}" --rounding stochastic --shuffles 1
  run eval.state_decay alloc "${W[@]}" --group row --uniform 8 --b0 --int4-frac 0.25 0.4 0.5 --suffix _classes
  run eval.state_decay alloc "${W[@]}" --rounding stochastic --group row --uniform --b0 --int4-frac 0.25 0.4 0.5 --suffix _classes
  run eval.state_decay alloc "${W[@]}" --rounding stochastic --group row --uniform 6 8 --b0 --coefs 0.5 --target-bits 5.6 6.6 --suffix _row
  run eval.state_decay alloc "${W[@]}" --rounding stochastic --uniform --b0 --coefs 0.25 0.5 0.75 1 --target-bits 5.6 7.6 --suffix _coef
  run eval.state_decay kernel "${W[@]}"
  run eval.state_decay kernel --models siso-1.5b --windows 2 --len 4096 --kernel-prec bf16 --suffix _1.5b_siso
  run eval.state_decay kernel --models mimo-1.5b --windows 2 --len 4096 --kernel-prec bf16 --suffix _1.5b_mimo
  run eval.state_decay throughput
  run eval.state_decay throughput --models siso-1.5b mimo-1.5b --batches 1 16 32 --suffix _1.5b
  run eval.state_decay stability --windows 2
  run eval.state_decay stability --models siso-1.5b mimo-1.5b --windows 1 --load-prec bf16 --suffix _1.5b
}
group_checkpoint() {
  run eval.state_checkpoint --models siso-1.5b siso-187m
  run eval.state_checkpoint --models mimo-187m mimo-1.5b
}
group_compose() {
  run eval.compose --models siso-1.5b siso-187m
  run eval.compose --models mimo-187m mimo-1.5b
}
group_fast() {   # W4 1.5B targets calibrated on the models' own samples, then the fast decoders
  run scripts.gen_draft_data --model siso-1.5b --tokens 1500000 --out data/draft_head/siso-1.5b
  run scripts.gen_draft_data --model mimo-1.5b --tokens 200000 --out data/draft_head/mimo-1.5b
  run scripts.build_w4 --model siso-1.5b --out weights/siso-1.5b-w4
  run scripts.build_w4 --model mimo-1.5b --cal-data data/draft_head/mimo-1.5b --out weights/mimo-1.5b-w4
  run eval.spec_fast --out results/1.5b/fast
  run eval.spec_fast --model mimo-1.5b --w4 weights/mimo-1.5b-w4 --out results/1.5b/fast_mimo
}
group_naive_baseline() {
  run eval.naive_baseline
}

FAILED=()
LOG=/dev/null
run() {
  echo "  [$(date +%H:%M)] python -m $*"
  if ! "$PY" -m "$@" >>"$LOG" 2>&1; then
    echo "    FAILED (see $LOG)"
    FAILED+=("$*")
  fi
}

experiments() {
  local groups=("$@")
  [ ${#groups[@]} -eq 0 ] && groups=("${EXPERIMENTS[@]}")
  mkdir -p logs
  for g in "${groups[@]}"; do
    if ! declare -F "group_$g" >/dev/null; then echo "unknown group: $g (see ./reproduce.sh list)"; exit 2; fi
    LOG="logs/$g.log"
    : >"$LOG"
    echo "[$g]"
    "group_$g"
  done
}

list() {
  run() { echo "  python -m $*"; }
  for g in "${EXPERIMENTS[@]}"; do echo "[$g]"; "group_$g"; done
}

# ----------------------------------------------------------------------------------------- figures
figures() {
  LOG=logs/figures.log
  mkdir -p logs
  : >"$LOG"
  echo "[figures]"
  run scripts.poster_figures
  run scripts.poster_deck_figures
  run scripts.poster_fill
  run paper_figures
}

# -------------------------------------------------------------------------------------------- main
cmd=${1:-help}
[ $# -gt 0 ] && shift
case "$cmd" in
  setup) setup ;;
  test) "$PY" -m pytest tests -q ;;
  figures) figures ;;
  experiments) experiments "$@" ;;
  list) list ;;
  demo) "$PY" -m demo ;;
  all) setup && "$PY" -m pytest tests -q; experiments; figures ;;
  *) sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
esac

if [ ${#FAILED[@]} -gt 0 ]; then
  echo
  echo "${#FAILED[@]} command(s) failed:"
  printf '  python -m %s\n' "${FAILED[@]}"
  exit 1
fi
