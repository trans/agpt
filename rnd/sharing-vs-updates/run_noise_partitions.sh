#!/bin/sh
# Step noise of the trainer's partitions (pd=1, pd=3) and the equal-size 65-step packing, against
# random batches, at the four weight points of step_noise.py. Run only inside a GPU slot
# (sh /home/trans/Projects/air/tools/slots add @agpt ...).
renice -n 19 -p $$ > /dev/null
ionice -c3 -p $$
export OMP_NUM_THREADS=2
D=rnd/sharing-vs-updates
python3 $D/step_noise.py --plans random,pd1,pk260833x65,pd3 \
  --out $D/step_noise_partitions.json > $D/step_noise_partitions.log 2>&1 \
  || { echo "step_noise failed, see $D/step_noise_partitions.log"; exit 1; }
grep -E "B_noise" $D/step_noise_partitions.log
