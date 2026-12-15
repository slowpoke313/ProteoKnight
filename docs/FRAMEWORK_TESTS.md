# Maintained package verification

Local CPU validation used Python 3.13, PyTorch 2.10.0+cpu and torchvision
0.25.0+cpu in the available execution environment, not the reference CUDA
workstation. No new paper scores or GPU training runs were produced.

- 34/34 archived source files match the existing authoritative source manifest.
- All 48 frozen E1 files passed SHA-256 checks. Both full manifest tasks loaded:
  binary 57,388/12,297/12,284, multi 24,101/5,173/5,147 train/validation/test.
- 53 fixed/random sequences (including long boundary-reset cases and ambiguous
  residues) produced exactly equal native and resized pixels in the legacy
  and maintained encoder using the local Pillow version.
- 64 randomly selected archived E4 test sequences matched recorded native and
  resized SHA-256 image hashes, reset counts, reset fractions, center revisits,
  overdraw, occupied pixels and footprint.
- CPU tests cover invalid residues, mappings, population variance, metrics,
  group overlap, one-epoch one-hot training, checkpoint lock enforcement,
  test evaluation, FASTA prediction, dropout-only inference and a tiny
  GoogLeNet validation/threshold-lock/test MCD workflow.
- A Python wheel built successfully without downloading dependencies.
- Python sources were syntax-compiled. A GitHub Actions workflow is supplied;
  it has not yet run on GitHub.

Full E2 R execution, E1 MMseqs2 rebuild, the complete new E4–E7 workflow,
fresh external baseline runs, CUDA training and a clean network installation
of the exact reference environment were not performed here. The original
E7 evidence replay and 142 original classification evaluation metric audits
were previously checked as described in VERIFICATION.md. Those are not
independent GPU retraining.

Publication remains conditional on original external trainers, missing E1 v2
source, model checkpoint availability, full fresh-run testing, provenance
checks and code/data licensing. New training runs must never be represented
as exact archived model artifacts.
