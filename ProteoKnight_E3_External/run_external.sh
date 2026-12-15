#!/usr/bin/env bash
set -euo pipefail
phase=${1:?train-phavip, train-phanns, or evaluate}
root=${2:-e3_run_v1}
cache=${3:-e3_cache_v1}
features=${4:-e3_phanns_features_v1}
mkdir -p "$root/logs"
[[ "$phase" == train-phavip || "$phase" == train-phanns || "$phase" == evaluate ]] || exit 2
run() {
  local method=$1 task=$2 weight=$3 seed=$4 tag
  tag="${task}_${method}_${weight}_${seed}"
  if [[ "$phase" == evaluate ]]; then
    [[ -f "$root/train/$tag/complete.json" ]] || { echo "Missing completed $tag"; exit 1; }
    [[ ! -f "$root/test/$tag/complete.json" ]] || return 0
    /usr/bin/time -v python -u ProteoKnight_E3_External/external.py evaluate \
      --cache "$cache" --features "$features" --run "$root/train/$tag" --out "$root/test/$tag" \
      2>&1 | tee "$root/logs/test_$tag.log"
  else
    [[ ! -f "$root/train/$tag/complete.json" ]] || return 0
    /usr/bin/time -v python -u ProteoKnight_E3_External/external.py train \
      --cache "$cache" --features "$features" --task "$task" --method "$method" --seed "$seed" \
      --out "$root/train/$tag" 2>&1 | tee "$root/logs/train_$tag.log"
  fi
}
if [[ "$phase" == train-phavip || "$phase" == evaluate ]]; then
  for task in binary multi; do
    for seed in 42 43 44; do run phavip "$task" ordinary "$seed"; done
  done
fi
if [[ "$phase" == train-phanns || "$phase" == evaluate ]]; then
  run phanns multi weighted 42
fi
