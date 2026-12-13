#!/usr/bin/env bash
# Fills the SISO/MIMO gaps in results/ for the paper's Results and Analysis figures.
# Run from anywhere on the Mac (needs the M4 Pro GPU):  bash paper_figures/run_missing_experiments.sh
# Each step logs to logs/paper_<step>.log and the script continues if one step fails.
# Steps are ordered cheapest first; the W4 MIMO pipeline (step 6) is the longest.
cd "$(dirname "$0")/.."
PY=.venv/bin/python
run() { name=$1; shift; echo "[$(date +%H:%M)] $name: $*"; "$@" > "logs/paper_$name.log" 2>&1 && echo "  ok" || echo "  FAILED (see logs/paper_$name.log)"; }

# 1. Composable context caches, MIMO (SISO exists): results/compose/mimo-*.{json,csv}
run compose_mimo        $PY -m eval.compose --models mimo-187m mimo-1.5b
# 2. State checkpoint codec, MIMO (SISO exists): results/state_checkpoint/mimo-*.{json,csv}
run checkpoint_mimo     $PY -m eval.state_checkpoint --models mimo-187m mimo-1.5b
# 3. Per-head sensitivity vs decay, SISO-187M (MIMO exists), separate folder so nothing is overwritten
mkdir -p results/siso_sens
run sens_siso           $PY -m eval.state_decay sens --models siso-187m --layers 0 1 2 3 4 --heads-per-layer 24 --out results/siso_sens
# 4. Zero-shot accuracy at 1.5B, both variants (only 187M exists)
run zeroshot_1.5b       $PY -m eval.quality zeroshot --models siso-1.5b mimo-1.5b
# 5. Rounding schemes over position at 187M are in results/quant_state_rounding_curves.csv (both models);
#    nothing to run.
# 6. MIMO W4 target + certified head + hybrid speculation (SISO exists in results/1.5b/fast_v4)
run draftdata_mimo      $PY -m scripts.gen_draft_data --model mimo-1.5b --tokens 200000 --out data/draft_head/mimo-1.5b
run build_w4_mimo       $PY -m scripts.build_w4 --model mimo-1.5b --cal-data data/draft_head/mimo-1.5b --out weights/mimo-1.5b-w4
run spec_fast_mimo      $PY -m eval.spec_fast --model mimo-1.5b --w4 weights/mimo-1.5b-w4 --out results/1.5b/fast_v4_mimo
echo "done"
