#!/bin/sh
# Layers per depth: d64 at L = 4, 8, 16 and the parameter-matched d128/L4, two train seeds.
# Seed 42's four runs first, so a stop after them leaves one complete set. Between runs the
# script stops if air's slots are paused; it stops at the first failed run. Exit code 5 from
# the runner means the run already exists: skipped. Started by air's slot watcher:
#   slots add @agpt 240 "..." --run "cd <agpt> && sh rnd/layers-per-depth/run_grid.sh >> rnd/layers-per-depth/run_grid.out 2>&1"
# The trainer is the PyTorch minibatch trainer, as in noise-cadence's mb-* runs.
set -u
export OMP_NUM_THREADS=2
T=src/tools/agpt_minibatch_train.py
PAUSED="${XDG_STATE_HOME:-$HOME/.local/state}/air-slots/paused"
for c in d64l4-s42 d64l8-s42 d64l16-s42 d128l4-s42 d64l4-s43 d64l8-s43 d64l16-s43 d128l4-s43; do
    if [ -e "$PAUSED" ]; then
        echo "$(date -u +%FT%TZ) slots paused; stopping before $c"
        exit 0
    fi
    echo "$(date -u +%FT%TZ) start $c"
    bin/agpt_experiment --config "rnd/layers-per-depth/configs/$c.yml" --trainer "$T"
    s=$?
    echo "$(date -u +%FT%TZ) end $c exit $s"
    if [ "$s" -ne 0 ] && [ "$s" -ne 5 ]; then
        echo "stopping: $c failed"
        exit "$s"
    fi
done
