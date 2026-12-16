#!/bin/sh
# Looped layer: d64, one layer looped 2, 4, 8, 16 times (weights tied), and untied L1, two train seeds.
# Seed 42's five runs first, so a stop after them leaves one complete set. Between runs the
# script stops if air's slots are paused; it stops at the first failed run. Exit code 5 from
# the runner means the run already exists: skipped. Started by air's slot watcher:
#   slots add @agpt 240 "..." --run "cd <agpt> && sh rnd/looped-layer/run_grid.sh >> rnd/looped-layer/run_grid.out 2>&1"
# The trainer is the PyTorch minibatch trainer, as in layers-per-depth (tie_layers from this experiment).
set -u
export OMP_NUM_THREADS=2
T=src/tools/agpt_minibatch_train.py
PAUSED="${XDG_STATE_HOME:-$HOME/.local/state}/air-slots/paused"
for c in d64l1-s42 d64t2-s42 d64t4-s42 d64t8-s42 d64t16-s42 d64l1-s43 d64t2-s43 d64t4-s43 d64t8-s43 d64t16-s43; do
    if [ -e "$PAUSED" ]; then
        echo "$(date -u +%FT%TZ) slots paused; stopping before $c"
        exit 0
    fi
    echo "$(date -u +%FT%TZ) start $c"
    bin/agpt_experiment --config "rnd/looped-layer/configs/$c.yml" --trainer "$T"
    s=$?
    echo "$(date -u +%FT%TZ) end $c exit $s"
    if [ "$s" -ne 0 ] && [ "$s" -ne 5 ]; then
        echo "stopping: $c failed"
        exit "$s"
    fi
done
