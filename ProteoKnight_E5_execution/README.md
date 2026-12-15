# ProteoKnight E5 — fixed-budget initialization and efficiency experiment

Run from `~/Desktop/proteoknight` with the original `.venv` active. This package
reuses the exact E3 `e3.py`, `model.py`, source encoder, E1 frozen v3, E3
Knight image arrays, and six original pretrained GoogLeNet checkpoints. It
writes only to a new `e5_run_*` directory. It does not edit E1–E4.

## Protocol
- Both binary and eight-class tasks, seeds 42,43,44, ordinary CE.
- Original Knight, original E3 224x224 normalized RGB data and loader (16
  workers, batch32), Adam 1e-4, 25 epochs, BF16 autocast, all trainable.
- 6 E3 controls; 6 new random GoogLeNet (E3 factory, weights=None,
  init_weights=False, PyTorch default layer initialization); 6 new ImageNet
  EfficientNetV2-Small (official IMAGENET1K_V1; native stochastic depth .2;
  classifier dropout .2; replace last linear layer). Same input normalization
  and size, not the architecture's recommended 384px recipe.
- No architecture-specific hyperparameter optimization. The experiment measures
  equal-budget performance, not globally optimized performance or convergence
  in the limit. Fixed 25 epochs; report all validation learning curves and
  first best epoch. If more training is scientifically necessary, define a
  separate symmetric extension protocol before new test evaluation; don't
  silently change this run. No selection using test.
- Pilot: one epoch, deterministic random 2048 train and 512 validation records,
  one run per new architecture per task, seed42. Pilot excluded from tables.
- New evaluations after all 12 full runs, validation review and 18-model lock.
  Copy existing E3 test evidence only after lock (historical E3 early-test
  deviation remains). Existing controls and source fingerprints are embedded.
- Timing: original E3 elapsed training time includes train+validation,
  validation evidence and final frozen check; new run timer similarly scoped.
  Time to first maximum validation macro-F1 from sum of epoch times; epoch
  times exclude checkpoint saving between epochs. Hardware is shared but E3
  and E5 full runs occur at different times; not simultaneous matched speed
  experiments. Control peak reserved memory missing, reported blank.
- Benchmark seed42 only, for each task and configuration. One fixed validation
  GPU-resident batch (1 or 32) per model, 50 warm-ups then 5 x 200 synchronized
  wall-clock logits forwards (BF16 autocast per forward; excludes transfer,
  encoding and softmax). Memory includes model, input and allocator state;
  allocated/reserved reported separately. Repeated observations are technical
  repetitions, not independent model seeds.
- Shared serial CPU encoding: 512 unique validation sequences, 5 repeats,
  32 warm-ups/pixel checks against original E3 cache; includes cleaning,
  rasterization, resizing and array copy; excludes disk I/O. Per-model
  end-to-end serial latency: fixed 256 validation records per task, 32 warmups,
  encode/normalize/H2D/forward/softmax/D2H, no disk I/O. Same record order
  across architectures for that task; duplicate sequences may occur.
- Separate matched training-step memory/timing probe, 10 warmups + 30 measured
  Adam steps on 1280 fixed training records, batch32, disposable restored
  checkpoint; no persistent updates or selection. Includes serial cached-image
  normalization, H2D, training compute and synchronization. Do not equate
  probe memory with a complete training run or throughput with original loader.
- Record-weighted metrics, three-seed means/sample SD, paired seed differences
  descriptive, no inference about all datasets or statistically independent
  repetitions. Keep negative results. Original E3 seed42 remains E6 model.

## Commands
```
cd ~/Desktop/proteoknight
source .venv/bin/activate
mkdir -p e5_logs
set -o pipefail
unzip ProteoKnight_E5_execution.zip
/usr/bin/time -v python -u ProteoKnight_E5_execution/e5.py init --out e5_run_v1 2>&1 | tee e5_logs/init_v1.log
/usr/bin/time -v python -u ProteoKnight_E5_execution/e5.py pilot --out e5_run_v1 2>&1 | tee e5_logs/pilot_v1.log
```
Init may download official ImageNet EfficientNetV2-S weights via torchvision;
internet access and free space needed. No pip installation needed. If pilot
OOMs, stop and report error; do not change batch/precision for only one model.

After pilot success:
```
/usr/bin/time -v python -u ProteoKnight_E5_execution/e5.py train --out e5_run_v1 2>&1 | tee e5_logs/train_v1.log
/usr/bin/time -v python -u ProteoKnight_E5_execution/e5.py review --out e5_run_v1 2>&1 | tee e5_logs/review_v1.log
```
Inspect convergence.tsv and convergence plots. Before test evaluation, record
whether the equal-budget experiment is sufficient for the intended claim.
If continuing fixed protocol:
```
/usr/bin/time -v python -u ProteoKnight_E5_execution/e5.py lock --out e5_run_v1 2>&1 | tee e5_logs/lock_v1.log
/usr/bin/time -v python -u ProteoKnight_E5_execution/e5.py evaluate --out e5_run_v1 2>&1 | tee e5_logs/evaluate_v1.log
/usr/bin/time -v python -u ProteoKnight_E5_execution/e5.py benchmark --out e5_run_v1 2>&1 | tee e5_logs/benchmark_v1.log
/usr/bin/time -v python -u ProteoKnight_E5_execution/e5.py summarize --out e5_run_v1 2>&1 | tee e5_logs/summarize_v1.log
python -u ProteoKnight_E5_execution/e5.py package --out e5_run_v1
```
Run each stage only after the previous succeeds. Retain all logs, including
failures. On failed training/eval/benchmark child, move only that incomplete
child directory outside the output directory with a unique name, preserve its
log, then rerun same stage with new log filename. Completed child receipts
are rehashed and skipped. Never move a completed run just because of its
scores; never alter locked training files. If init partially fails, use new
`e5_run_v2` instead of editing the plan. If source is changed, stop and use a
new versioned plan, not a modified locked run. For a failure share error and
stage log before making scientific changes.

## Evidence
- `plan.json`, `environment.json`, `pip_freeze.txt`, `nvidia_smi.txt`
- `pilot/`, `train/`: configs, best.pt (local), validation predictions,
  histories, parameter and memory info, receipts
- `convergence.tsv`, learning curve PNGs, `model_lock.json`
- `test/`: 18 test evidence directories
- `benchmark/`: per-iteration latency, encoding samples, memory and cost data
- `runs.tsv`, `mean_sd.tsv`, `paired_seed_deltas.tsv`, `efficiency.tsv`, plots
- `e5_run_v1_results.zip`: upload for audit; excludes checkpoints to reduce size.
  Keep all original and new checkpoints locally; receipts retain their hashes.
  ZIP also contains E3 control training metadata and E5 logs.

Package validated for syntax and static source compatibility only; GPU
execution is the author's pilot. No scientific results are fabricated.
