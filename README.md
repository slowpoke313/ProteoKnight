# ProteoKnight

**Protein sequence representation, phage virion protein classification, computational trade-offs, and uncertainty analysis.**

ProteoKnight renders amino acid sequences as colored walks and evaluates their
utility for binary and eight-class phage virion protein (PVP) classification.
This repository contains two intentionally separate workflows:

- **Maintained framework (`src/proteoknight`)** — installable Python package,
  reusable API and CLI, configurable encoding, manifest-based training,
  locked evaluation, FASTA prediction and Monte Carlo dropout.
- **Paper reproducibility artifact (`ProteoKnight_E1`–`ProteoKnight_E7`)** —
  the exact available revision experiment scripts, fixed benchmark and
  reference tables. Original source hashes are preserved. The archive replay
  protocol is separate from newly trained models.

**Status: 2.1.0 release candidate.** The maintained framework passed local CPU
regression and smoke tests. Full fresh GPU training and the external adapters
still require verification/recovery before claiming complete independent
reproduction. Read the [release checklist](docs/RELEASE_CHECKLIST.md).

## Quick start (encoding)

Python 3.12 is recommended. Encoding itself does not require a GPU or PyTorch.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
proteoknight --help
proteoknight encode --input examples/proteins.fasta --out encoded_examples --geometry
```

Python API:

```python
from proteoknight import KnightEncoder, EncoderConfig
encoder = KnightEncoder(EncoderConfig(canvas=640, radius=15, point=2))
image, stats = encoder.encode_with_stats("ACDEFGHIKLMNPQRSTVWY")
image.save("protein.png")
print(stats)
```

The default reproduces the original 640 × 640 RGB walk, including the source
valine color, integer-truncated steps and center resets. X/B/Z/J are skipped;
unsupported residues and empty canonical sequences raise explicit errors.
See [framework guide](docs/FRAMEWORK.md) for the complete API and CLI.

## Run a model (fresh training)

Obtain `ProteoKnight-data-and-replay.zip` from the maintainers or Releases
once redistribution has been approved. It is separate from the Git source.
For a compatible CUDA installation use the reference environment instructions
in [REPRODUCE](docs/REPRODUCE.md). On a CPU install CPU torch and torchvision
first; full dataset CNN training on CPU is expensive.

```bash
python -m pip install -e ".[ml,analysis]"
python scripts/install_assets.py /path/to/ProteoKnight-data-and-replay.zip
python scripts/verify.py --assets
proteoknight train --task binary --architecture googlenet --device cuda \
    --out reproduction/new_binary --cache reproduction/image_cache
proteoknight lock --run reproduction/new_binary
proteoknight evaluate --task binary --run reproduction/new_binary \
    --out reproduction/new_binary_test --device cuda --cache reproduction/image_cache
proteoknight predict --run reproduction/new_binary \
    --input examples/proteins.fasta --out reproduction/predictions.tsv
```

The CLI selects the first maximum validation macro-F1 checkpoint. Test
evaluation requires a model lock. New checkpoints are not substitutes for
original hash-pinned paper checkpoints. The CLI supports fresh Knight image
models and the generic one-hot CNN; the full FCGR/Dey/k-mer core benchmarking
is available through the original E3 script.

## Reproduce the paper evidence

See [REPRODUCE.md](docs/REPRODUCE.md) for the original E1–E7 commands,
dependencies and exact archived evidence, and [FRESH_RUNS.md](docs/FRESH_RUNS.md)
for separate fresh E4–E7 workflows. The original evidence replay can run on
CPU without training or checkpoint files:

```bash
python -m pip install -e ".[analysis]"
python scripts/install_assets.py /path/to/ProteoKnight-data-and-replay.zip
python scripts/verify.py --assets
python ProteoKnight_E7/e7.py preflight --out e7_run_replay
python ProteoKnight_E7/e7.py analyse --out e7_run_replay
python ProteoKnight_E7/e7.py check --out e7_run_replay
python scripts/compare_e7.py e7_run_replay
```

## Repository layout

| Directory | Purpose |
|---|---|
| `src/proteoknight/` | Maintained Python package and CLI |
| `tests/` | CPU regression, metrics, data, training and inference tests |
| `examples/` | Synthetic example FASTA |
| `ProteoKnight-main/` | Historical encoder, helper scripts and source-only notebooks |
| `ProteoKnight_E1/`–`ProteoKnight_E7/` | Original available revision experiment code |
| `ProteoKnight_E5_execution/` | Original E5 execution script |
| `scripts/` | Asset installation, verification, fresh run matrices and paper replay |
| `configs/`, `environment/` | Reference run matrix, configuration and dependency inventories |
| `results/` | Compact archived reference results (not new software-run results) |
| `docs/` | Protocols, limitations, verification and publication guide |

## Reference findings

On the frozen benchmark, three-seed test macro-F1 was 74.29% binary and
34.15% eight-class for Knight + GoogLeNet, compared with 82.52% and 50.95%
for FCGR + the matched GoogLeNet. The adapted DeePVP model and PhANNs ensemble
were stronger under the tested configurations. MCD did not materially improve
calibration or error detection over deterministic confidence for the studied
checkpoint. These are the archived E1–E7 results, not results generated by
the maintained package. This software is a research artifact, not a validated
clinical or biological annotation service.

## Verification and citation

```bash
python scripts/verify.py
python scripts/verify_release.py
python -m pip install -e ".[ml,analysis,dev]"
python -m pytest -q
```

See [verification report](docs/VERIFICATION.md), [scientific protocol](docs/PROTOCOL.md)
and [new implementation verification](docs/FRAMEWORK_TESTS.md). For upload and
release steps, see [GITHUB_UPLOAD.md](docs/GITHUB_UPLOAD.md).

The provisional citation file is `CITATION.cff`; authors must verify the final
paper citation and software authorship. No final DOI is asserted. See
[LICENSE_NOTICE.md](LICENSE_NOTICE.md) before any redistribution.
