#!/usr/bin/env bash
set -euo pipefail
phase=${1:?train or evaluate}
root=${2:-e3_run_v1}
[[ "$phase" == train || "$phase" == evaluate ]] || exit 2
mkdir -p "$root/logs"
for task in binary multi; do
 for seed in 42 43 44; do
  tag="${task}_deepvp_ordinary_${seed}"
  if [[ "$phase" == train ]]; then
   [[ ! -f "$root/train/$tag/complete.json" ]] || continue
   /usr/bin/time -v python -u ProteoKnight_E3_DeePVP/deepvp.py train --task "$task" --seed "$seed" --out "$root/train/$tag" 2>&1 | tee "$root/logs/train_$tag.log"
  else
   [[ -f "$root/train/$tag/complete.json" ]] || exit 1
   [[ ! -f "$root/test/$tag/complete.json" ]] || continue
   /usr/bin/time -v python -u ProteoKnight_E3_DeePVP/deepvp.py evaluate --run "$root/train/$tag" --out "$root/test/$tag" 2>&1 | tee "$root/logs/test_$tag.log"
  fi
 done
done
