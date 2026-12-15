# E4: Knight encoder ablations (protocol v1)

Run from `~/Desktop/proteoknight` inside the existing `.venv`. No dependency upgrade, no global CPU limits. Requires the local, unmodified E3 code, frozen E1 v3, E3 caches and E3 controls. The uploaded E3 final evidence archive contains logs and config hashes but not trainer source or arrays; the wrapper is based on that documented interface, with local fail-closed preflight and pilot. The E4 renderer was smoke-tested on 72 synthetic inputs (12 variants × 6 inputs) against the original source for the baseline; real GPU integration has not been run here. If pilot fails, share its logs and the local `ProteoKnight_E3` source ZIP before full training. Never bypass a mismatch.

## Fixed design

All variants use ordinary CE, both tasks, three seeds (42,43,44), exact E3 trainer, 25 epochs, batch 32, Adam 1e-4, ImageNet GoogLeNet, dropout .2, 224×224 bilinear RGB, validation macro-F1 selection. E3 baseline controls are reused, not retrained. 11 new variants × 2 tasks × 3 seeds = 66 new runs. No selection or pruning using test results. No weighted-loss variants in E4 (ordinary CE held constant). E5/E6 continue to use original seed 42 regardless of E4 test scores. The prior E3 early test evaluation deviation remains reportable; E4 lock does not retroactively repair it.

Original 640 canvas, radius 15, point parameter 2 (5×5 bounding box), source palette, source angular order, black background. White monochrome removes RGB identity, but also changes luminance; interpret accordingly. Two fixed derangements each for palette and angular order (seeds 4101/4102 and 4201/4202); same colors or angular positions reassigned, never per-sequence randomization. Radius 8 and 30 at fixed 640. Canvas 320 and 1280 with radius 15, point 2; these change relative geometric scale. Additional approximately scale-matched 320/r7.5/p1 and 1280/r30/p4 retain nominal radius and point ratios, not exact continuous geometry due to integer displacement, raster footprint and bilinear resizing. Not factorial; no interactions or optimality claim. Exact mappings in generated plan.json. Same XBZJ removal as E3; no synthetic proteins, no new splits. Native/resized collisions are exact hash equality; different-clean-sequence collisions separate from equivalence after ambiguous-residue stripping. Per-length summaries are unique-sequence weighted, classification record weighted. Geometry is descriptive, not proof of information loss or causal accuracy effects.

## Commands

```bash
cd ~/Desktop/proteoknight
source .venv/bin/activate
python e1_run_v3/frozen/pipeline.py check --frozen e1_run_v3/frozen
df -h .
free -h
nvidia-smi
set -o pipefail
mkdir -p e4_logs
/usr/bin/time -v python -u ProteoKnight_E4/e4.py preflight --out e4_run_v1 2>&1 | tee e4_logs/preflight.log
/usr/bin/time -v python -u ProteoKnight_E4/e4.py pilot --out e4_run_v1 2>&1 | tee e4_logs/pilot.log
# After verifying both pass:
/usr/bin/time -v python -u ProteoKnight_E4/e4.py train --out e4_run_v1 2>&1 | tee e4_logs/train.log
python -u ProteoKnight_E4/e4.py lock --out e4_run_v1 2>&1 | tee e4_logs/lock.log
# Only after lock completes:
/usr/bin/time -v python -u ProteoKnight_E4/e4.py evaluate --out e4_run_v1 2>&1 | tee e4_logs/evaluate.log
python -u ProteoKnight_E4/e4.py summarize --out e4_run_v1 2>&1 | tee e4_logs/summary.log
```

Run each command individually, stop on nonzero status. For interrupted train/evaluate, the command can resume completed receipts. If it stops on an incomplete run or log, rename ONLY the specifically reported E4 incomplete directory and associated log (keep for audit); do not alter E1/E3 or completed receipts. If cache generation failed, preserve the specifically reported `e4_run_v1/cache/<variant>/<split>` by moving it aside (may consume disk); do not change E3 symlink targets. A failed preflight before output creation can be retried; after output creation use new directory for changes. No selective retraining after lock. Keep logs by choosing new tee filenames on retries. The wrapper uses E3 cache layout with new derived Knight array and adjusted hash; other files are symlinked read-only by convention (not OS enforced), never modified by wrapper. E4 sidecar receipts and plan identify actual ablated encoder despite E3 configs saying `method: knight`. Cache arrays are discarded automatically after variant training or evaluation, with checksums retained; E3 originals remain. Regeneration must match old array digest. One variant's train/validation array ~7.7 GiB, test ~1.35 GiB. At least 15 GiB initial free, preferably 20+ GiB; checkpoints/outputs accumulate. No artificial CPU caps; process pool uses os.cpu_count(), E3 default workers unchanged. Do not start parallel GPU training.

Outputs: plan, pilot evidence, train checkpoints/config/history, per-variant split encoding statistics and digests, per-run receipts, lock, test predictions/metrics/confusions, summary runs/mean-SD/geometry/cross-split collisions and macro-F1 plots. Summary verifies original E3 test hashes against uploaded archive, new checkpoint receipts, prediction rows against frozen manifests, and accuracy/macro-F1 numerically. Test macro-F1 differences paired by seed, descriptive, no significance claim. Existing E3 test predictions remain separate. Preserve all weights locally for audit; upload evidence without heavy arrays or weights.

```bash
zip -r E4_results_v1.zip ProteoKnight_E4 e4_run_v1 e4_logs -x 'e4_run_v1/cache/*' '*.pt' '*.pth' '*/__pycache__/*'
sha256sum E4_results_v1.zip
```
