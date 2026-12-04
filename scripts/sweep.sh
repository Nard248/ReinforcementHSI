#!/usr/bin/env bash
# RL-course hyperparameter sweep (one factor at a time against the defaults in train_sb3.py), 2 seeds x 3e5 steps,
# all runs in parallel on the CPU. Outputs runs/sweep/<variant>/<algo>_s<seed>/.
#   bash scripts/sweep.sh [steps] [threads_per_run]
set -u
STEPS=${1:-300000}; export OMP_NUM_THREADS=${2:-2}
OUT=runs/sweep; mkdir -p $OUT/logs
VARIANTS=(
  "sac_lr1e-4|--algo sac --lr 1e-4"
  "sac_lr1e-3|--algo sac --lr 1e-3"
  "sac_tent-1|--algo sac --target-entropy=-1"
  "td3_sig0.05|--algo td3 --noise-sigma 0.05"
  "td3_sig0.3|--algo td3 --noise-sigma 0.3"
  "ppo_ent0.01|--algo ppo --ent-coef 0.01"
)
for v in "${VARIANTS[@]}"; do
  name=${v%%|*}; args=${v#*|}; algo=$(echo $args | awk '{print $2}')
  for seed in 0 1; do
    [ -f $OUT/$name/${algo}_s$seed/model.zip ] && { echo "skip $name s$seed (done)"; continue; }
    python scripts/train_sb3.py $args --steps $STEPS --seed $seed --out $OUT/$name \
      > $OUT/logs/${name}_s$seed.log 2>&1 &
  done
done
wait
echo "sweep finished"; ls $OUT/*/*/model.zip | wc -l
