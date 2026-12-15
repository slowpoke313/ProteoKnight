# Maintained framework

The new package is deliberately independent of the archived E1–E7
source. Do not edit the archived source to remove hash locks. It is valid to
use the paper's frozen dataset with new code, but identify the implementation,
environment, run configuration and model lock in any new reported result.

## Installation

For CPU-only modeling, install the official CPU wheels first:
```bash
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[ml,analysis,dev]"
```
For the reference CUDA stack, use `scripts/setup_gpu.sh` and
`environment/requirements-cuda-lock.txt` as described in REPRODUCE. The
package's dependency ranges target convenient software use, not exact paper
reproduction. Record the resolved `pip freeze` for new results. Do not
silently substitute CUDA or R versions. The exact archived dependency
inventory is retained in `environment/`.

## Encode and classify

`proteoknight encode --input PATH --out NEW_DIR --variant original --geometry`
produces numbered PNG files, a mapping TSV and the encoder configuration.
`--size 224` saves resized images. Available variants are `original`, `mono`,
`rgb_perm1`, `rgb_perm2`, `angle_perm1`, `angle_perm2`, `radius8`, `radius30`,
`canvas320`, `canvas1280`, `scale320`, `scale1280`. The fixed permutations
and scales match the E4 plan. The API returns in-memory Pillow images.
FASTA identifiers must be unique and nonempty; sequence text must be uppercase.

`proteoknight train` accepts `--task binary|multi`, `--architecture
googlenet|efficientnet_v2_s|onehot`, `--variant`, `--random-init`,
`--weighted`, `--seed`, `--epochs`, `--batch`, `--workers`, `--lr`,
`--device cpu|cuda`, `--cache PATH`, `--data PATH`, `--custom-data`,
and a required `--out NEW_DIR`. One-hot is always random initialized;
other models default to ImageNet initialization. Weight downloads require
internet. Standard loss is cross entropy; weighted loss uses only training
counts. Adam defaults to 1e-4. CUDA uses BF16 and CPU FP32. The model is
selected by first maximum validation macro-F1, not test scores. Each run
stores configuration, source hashes, environment, dataset hashes, per-epoch
history, best checkpoint and validation metrics. A cache is optional:
it is a disposable, per-sequence NPY cache keyed by sequence, renderer, Pillow
version and encoder configuration. It verifies shape and dtype but not the
contents of every cached image; remove the cache for an independent rebuild
or if corruption is suspected. Do not treat it as archived scientific evidence.
The new training engine is not byte-for-byte equivalent to E3 training (e.g.
new loader/cache and logging); no GPU numerical equivalence is asserted.

`proteoknight lock --run RUN` creates a checksum lock after training. It
refuses to overwrite a prior lock. `proteoknight evaluate --run RUN --task
binary --out NEW_DIR` verifies source, dataset and model lock, then produces
test probabilities, per-class metrics, confusion matrices and an output
receipt. Evaluation does not choose a model. Run configurations and
test directories must not be overwritten. Test set is reused for research
comparison; the lock is not an independent external validation guarantee.
`proteoknight predict --run RUN --input FASTA --out NEW_TSV --device cpu`
loads a trusted, locked checkpoint from the maintained package (not an
archived E3 checkpoint). Probabilities are not calibrated or validated
biological confidence. Use only trusted model files.

## Custom datasets

Supply `--data /path/to/benchmark --custom-data` to training and evaluation.
Use this layout:
```
benchmark/
  dataset/
    sequences.fasta
    binary_train.tsv
    binary_validation.tsv
    binary_test.tsv
```
For eight classes, name the manifests `multi_*.tsv`. FASTA first-token IDs
match `sequence_id`. Each TSV has columns `task`, `label`, `accession`,
`sequence_id`, `length`, `group_id`, `split` (extra metadata permitted).
Binary labels: `non_pvp`, `pvp`. Multi labels: `baseplate`, `major_capsid`,
`major_tail`, `minor_capsid`, `minor_tail`, `other`, `portal`, `tail_fiber`.
All classes must occur in training. Group and accession IDs, exact raw and
cleaned sequences must not cross partitions. The loader checks these
invariants but **does not infer homology for custom group IDs**. Generate
groups with an appropriate similarity-clustering method before assigning
partitions. See E1 for the paper's joint tasks and verification procedure.

## Uncertainty

The fresh E6-style command is limited to binary GoogLeNet with the original
Knight configuration. Use the predesignated seed-42 baseline for paper-style
analysis, not the best test model. `uncertainty validation` stores deterministic
and stochastic probabilities, calibration, error detection, risk–coverage,
and confidence cutoffs. `uncertainty lock` freezes the validation outputs
and checks 50/100-draw stability for 100 passes. `uncertainty test` checks
the lock, applies its thresholds and stores raw arrays plus receipts.
Variance uses population denominator; entropy is in nats. Only `nn.Dropout`
is enabled and BatchNorm stays frozen. The workflow checks complete model
state hashes before and after inference. It does not establish Bayesian
posterior accuracy, OOD detection or clinical confidence.

See [FRESH_RUNS.md](FRESH_RUNS.md) for complete commands and E7 analysis.
