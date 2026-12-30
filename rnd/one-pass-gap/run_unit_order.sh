#!/bin/sh
# Unit order at pd=1 (context-tree-orientation's check 3): v2's fixed radix-id order against
# units shuffled each pass (experimental.unit_order_seed 1; seed 2 and a fixed-order rerun with
# the current build at each pass count's best rate). Run only inside a GPU slot.
D=rnd/one-pass-gap
sh $D/run_grid.sh $D/configs/agpt-fx-*.yml $D/configs/agpt-uo1-*.yml $D/configs/agpt-uo2-*.yml
