# Fresh training and analysis (new implementation)

**Not the original scientific archive replay.** These workflows generate
new models and evidence; no original checkpoint hash is weakened. The
reference results remain in `results/`. New score differences must be
reported, not optimized away. Full benchmark training was not run in
the packaging environment.

## 1. Prepare

Install the reference GPU environment and the maintained package; for
R/kaos and exact E3 core benchmarking see REPRODUCE.

```bash
bash scripts/setup_gpu.sh
source .venv/bin/activate
python -m pip install -e . --no-deps
python scripts/install_assets.py /path/to/ProteoKnight-data-and-replay.zip
python scripts/verify.py --assets
```

To build a **new** E1 similarity-controlled benchmark from raw FASTA,
the recovered balanced pipeline also supports initial clustering (without
the historical v2 reuse):
```bash
python ProteoKnight_E1/e1_balanced.py build --data ProteoKnight-main/fasta_datasets --out reproduction/e1_new --threads 12 --memory 16G --seed 42
```
This requires MMseqs2. Inspect new candidate and verify before freezing;
see E1 README and `--help` for the approval/freeze command. This is not
guaranteed to reproduce the original v3 partitions. Exact historical v2
allocator is missing. Use original frozen E1 for the paper comparison.

## 2. E2 and E3

Use archived E2, and `scripts/run_e3_core.py` for the 45 core E3 runs
(GoogLeNet Knight/FCGR/Dey literal/inferred, one-hot CNN, k-mer logistic
regression; exact E3 code recovered from E5 preflight). The 13 external
baseline runs require the original PhaVIP, PhANNs and DeePVP adapters
from the workstation. See the maintainer recovery checklist. No fabricated
replacement is included.

## 3. Fresh E4 and E5

New E4 matrix performs 72 fits (12 variants × 2 tasks × 3 seeds), including
new baseline controls, not the original reused weights. E5 matrix performs
18 fits (3 architecture/initialization conditions × 2 tasks × 3 seeds).
These are expensive runs. On a new checkout run each stage separately.
`plan` freezes the run matrix before training. `lock` locks all models
before test evaluation. If a training run fails midway, keep its evidence,
move the incomplete output aside only after inspection, then retry `train`.
No automatic overwrite or partial-test resume is provided.

```bash
for stage in plan train lock test summary; do
  python scripts/run_fresh.py E4 "$stage" --out reproduction/e4_new --cache reproduction/cache --workers 4 || break
done
python scripts/fresh_geometry.py --out reproduction/e4_geometry
```

```bash
for stage in plan train lock test summary; do
  python scripts/run_fresh.py E5 "$stage" --out reproduction/e5_new --cache reproduction/cache --workers 4 || break
done
```

Review validation histories before lock; commands above assume acceptance of
the fixed budget. To measure newly fitted models on validation records
(e.g. the seed-42 pretrained GoogLeNet):
```bash
python scripts/fresh_efficiency.py --run reproduction/e5_new/train/binary_original_googlenet_pretrained_42 --task binary --out reproduction/e5_timing_google
```
Run with the other two seed-42 architecture/initialization directories and
both tasks for the full comparison. New timing scope includes synchronized
model-only inference, serial end-to-end inference and encoding, and records
training cost from new runs. It is not a replacement for the exact E5
disposable training-step probe or original timing protocol. Use the original
E5 script and original checkpoints for those archived procedures.

## 4. Fresh E6

Use the original Knight seed-42 pretrained binary model from the new E4
matrix (or a prospectively designated independently trained model with that
configuration). This is not the E3 original seed-42 checkpoint.

```bash
RUN=reproduction/e4_new/train/binary_original_googlenet_pretrained_42
proteoknight uncertainty validation --run "$RUN" --out reproduction/e6_new --cache reproduction/cache --passes 100
proteoknight uncertainty lock --run "$RUN" --out reproduction/e6_new --cache reproduction/cache --passes 100
proteoknight uncertainty test --run "$RUN" --out reproduction/e6_new --cache reproduction/cache --passes 100
```
Inspect validation stability and threshold lock before test. All three
commands require the same device, workers, passes and dataset.

## 5. Fresh E7

```bash
python scripts/fresh_e7.py --uncertainty reproduction/e6_new --out reproduction/e7_new
```

The adapter verifies new E6 receipts and exact frozen benchmark membership,
recalculates probabilities/variance/entropy from raw arrays, regenerates
default Knight geometry from the same sequences, then invokes the archived
E7 statistical functions (1,000 group bootstrap replicates, fixed common
length bins and training-derived weights). The new analysis is not claimed
to reproduce the numerical outcomes of a different checkpoint. The historical
E7 replay remains the independently verified way to recompute reference tables.

## Reproducibility limits

Exact source/data hashes and locked configurations are required for archival
replay. New training is hardware/software-sensitive. Seeds are not a
guarantee of identical model bytes. The new package's cache, loaders and
execution differ from the original trainer. Compare per-seed metrics and
retain all deviations; do not tune on test.
