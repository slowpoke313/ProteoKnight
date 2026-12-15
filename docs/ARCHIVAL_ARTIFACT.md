# ProteoKnight

**A systematic investigation of protein representation, phage virion protein classification, computational trade-offs and uncertainty limitations.**

ProteoKnight encodes protein sequences as residue-colored walks and evaluates image-based and sequence-based classification on a fixed, similarity-controlled benchmark. This repository preserves the revision experiment sources and compact reference results, with a separate checksum-verified data bundle. It is a **release candidate**: exact evidence replay and fresh core E3 training are supported by the supplied files; some original external trainers and trained artifacts must still be recovered before full E1–E7 from-scratch reproduction is possible.

## Quick start

Ubuntu 24.04, Python 3.12.3 recommended. From the repository root:
```bash
sudo apt update
sudo apt install -y python3.12 python3.12-venv
bash scripts/setup_cpu.sh
source .venv/bin/activate
python scripts/install_assets.py /path/to/ProteoKnight-data-and-replay.zip
python scripts/verify.py --assets
python e1_run_v3/frozen/pipeline.py check --frozen e1_run_v3/frozen
```

Download the separately distributed data/replay bundle from the maintainer (GitHub Releases once published). No model weights are required for the following:
```bash
python ProteoKnight_E7/e7.py preflight --out e7_run_replay
python ProteoKnight_E7/e7.py analyse --out e7_run_replay
python ProteoKnight_E7/e7.py check --out e7_run_replay
python scripts/compare_e7.py e7_run_replay
```

For R/kaos and CUDA installation, full experiment commands, reference counts and fresh training, read **[Reproduction guide](docs/REPRODUCE.md)**. Do not use the legacy random-split builder to recreate the revised results.

## Repository guide

| Directory | Contents |
|---|---|
| `ProteoKnight-main/` | Archived encoder and legacy helper source; not the revised training workflow |
| `ProteoKnight_E1/` | Final balanced benchmark pipeline |
| `ProteoKnight_E2/` | Representation comparison, R FCGR |
| `ProteoKnight_E3/` | Exact recovered core trainer, encoders and model definitions |
| `ProteoKnight_E4/` | Encoder ablations |
| `ProteoKnight_E5/`, `ProteoKnight_E5_execution/` | Transfer and efficiency |
| `ProteoKnight_E6/` | Monte Carlo dropout and calibration |
| `ProteoKnight_E7/` | Class/length uncertainty analysis |
| `scripts/`, `configs/` | Reproducibility tooling and 45-run core matrix |
| `environment/` | Recorded dependency inventories and installation requirements |
| `results/` | Compact, archived reference tables/plots (not newly generated scores) |
| `docs/` | Protocol, checksums, release checklist, upload instructions |

The original scientific scripts retain their archived directory names and bytes because later stages verify their hashes. New runs must use separate directories. Generated artifacts, datasets, model weights, virtual environments and large archives are excluded from Git.

## Results at a glance

Record-weighted test macro-F1 (%), mean of three seeds except where noted:

| Method | Binary | Eight-class ordinary loss |
|---|---:|---:|
| Knight + GoogLeNet | 74.29 | 34.15 |
| FCGR + GoogLeNet | 82.52 | 50.95 |
| Adapted DeePVP | 91.09 | 66.60 |

Full results, including negative outcomes, in `results/`. PhANNs weighted ensemble obtained 69.67% multi-class macro-F1 (one ensemble). These are comparisons under specified benchmark configurations, not claims about fully optimized tools. MCD does not materially improve calibration or error ranking over deterministic confidence for the studied checkpoint.

## Reproducibility status

| Component | Status |
|---|---|
| E1 frozen data | Distributed separately; hash-verifiable |
| E1 original v2 allocator | Missing from supplied archives |
| E2 | Original script + data; R/kaos needed |
| E3 core | 45 configurations; exact source + new runner; GPU rerun not validated here |
| E3 external | Results available; original adapters missing |
| E4–E6 | Original scripts available; exact original checkpoints/control artifacts needed |
| E7 | Archived-input replay, CPU only |

See [packaging verification](docs/VERIFICATION.md), [protocol](docs/PROTOCOL.md) and [release checklist](docs/RELEASE_CHECKLIST.md) for provenance, limitations and missing files. Seeds and pinned dependencies improve repeatability; bitwise equality across hardware and independent retraining is not promised. Original data and code license/redistribution terms must be confirmed before public release.

## Citation
ProteoKnight: Convolution-based Phage Virion Protein Classification and Uncertainty Analysis. Manuscript under revision; final bibliographic metadata and DOI to be added by authors. Cite original PhaVIP, PhANNs, DeePVP and polar-walk methods as appropriate. No license is inferred from the supplied archives.
