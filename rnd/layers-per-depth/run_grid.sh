#!/bin/sh
# Layers per depth: d64 at L = 4, 8, 16 and the parameter-matched d128/L4, two train seeds.
# Seed 42's four runs first, so a stop after them leaves one complete set. Between runs the
# script stops if air's slots are paused. Run from the project root inside an @air slot:
#   nohup nice -n 19 ionice -c 3 sh rnd/layers-per-depth/run_grid.sh > rnd/layers-per-depth/run_grid.out 2>&1 &
set -u
export OMP_NUM_THREADS=2
PAUSED="${XDG_STATE_HOME:-$HOME/.local/state}/air-slots/paused"
for c in d64l4-s42 d64l8-s42 d64l16-s42 d128l4-s42 d64l4-s43 d64l8-s43 d64l16-s43 d128l4-s43; do
    if [ -e "$PAUSED" ]; then
        echo "$(date -u +%FT%TZ) slots paused; stopping before $c"
        exit 0
    fi
    echo "$(date -u +%FT%TZ) start $c"
    bin/agpt_experiment --config "rnd/layers-per-depth/configs/$c.yml"
    echo "$(date -u +%FT%TZ) end $c exit $?"
done
