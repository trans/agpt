#!/bin/sh
# The noise penalty test (README "The noise penalty test"). Run only inside a GPU slot
# (sh /home/trans/Projects/air/tools/slots add @agpt ...).
# 1. step_noise.py: deff of the packed plans against random windows at four weight points.
# 2. random windows, b a step in 12,675 steps (configs/), through the orchestrator: the curve
#    deff is read against. A config whose run already exists is skipped (exit 5).
renice -n 19 -p $$ > /dev/null
ionice -c3 -p $$
export OMP_NUM_THREADS=2
D=rnd/sharing-vs-updates
just build-agpt-experiment > $D/build.log 2>&1 || { echo "build failed, see $D/build.log"; exit 1; }
if [ ! -f $D/step_noise.json ]; then
  python3 $D/step_noise.py --out $D/step_noise.json > $D/step_noise.log 2>&1 \
    || { echo "step_noise failed, see $D/step_noise.log"; exit 1; }
  grep -E "B_noise" $D/step_noise.log
fi
for c in $D/configs/*.yml; do
  bin/agpt_experiment --config $c --trainer src/tools/agpt_minibatch_train.py > $D/last_run.log 2>&1
  s=$?
  case $s in
    0) echo "$(basename $c .yml): $(grep -m1 'lm_eval_rolling_byte_perplexity' $D/last_run.log | tr -s ' ')" ;;
    5) echo "$(basename $c .yml): already run, skipped" ;;
    *) echo "$(basename $c .yml): FAILED (exit $s), see $D/last_run.log"; exit $s ;;
  esac
done
