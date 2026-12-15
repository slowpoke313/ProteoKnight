# Reproduce the ProteoKnight revision experiments

Run commands from repository root. Use separate output directories and stop on errors.
The published results are reference data, not scores to optimize against. There are three levels:

1. **Evidence replay**: verifies saved data and recomputes E7 analysis without model training.
2. **Fresh E3 core benchmark**: trains 45 core configurations with the frozen E1 partition.
3. **Original E4–E6 replay**: needs original local models/caches/receipts and exact hashes. Full from-scratch E1–E7 requires additional sources and a new-run workflow (see checklist).

## Environment

Reference: Ubuntu 24.04.5 LTS, Python 3.12.3, Ryzen 7 7700 (16 logical CPUs), 32 GB RAM, RTX 5080 16 GB, PyTorch 2.10.0+cu128, torchvision 0.25.0+cu128, R 4.3.3, kaos 0.1.2, MMseqs2 commit `9cb844daadc42d3d260e4dbdc38bd83fb671af4a`.
The two lock files under `environment/` are actual recorded package inventories; installation scripts pin direct dependencies, not a wheel-hash lock. Use the CUDA lock for a closer recreation after installing torch/torchvision from the CUDA index. Package availability and NVIDIA driver compatibility must be checked on the new machine. No version substitution is claimed to reproduce the original numerically.

```bash
sudo apt update
sudo apt install -y python3.12 python3.12-venv git unzip time r-base r-cran-kaos
bash scripts/setup_cpu.sh
source .venv/bin/activate
Rscript --vanilla -e 'library(kaos); stopifnot(as.character(packageVersion("kaos"))=="0.1.2"); g <- cgr(strsplit("ACDEFGHIKLMNPQRSTVWY","")[[1]], seq.base="AMINO", res=64); stopifnot(sum(g$matrix)==20)'
```

For GPU experiments use `bash scripts/setup_gpu.sh` instead; confirm `nvidia-smi`. The official torchvision ImageNet weights download during initial training. Original hashes: GoogLeNet `1378be20a8e875cf1568b8a71654e704449655e34711a959a38b04fb34905cef`; EfficientNetV2-S `dd5fe13b1d60ec15317ccc8ca158186e134d3366c3dde9cb9a4e301f2dc66c74`. Plan for tens of GiB of storage, including about 16 GiB of E3 image caches, multiple models and E4 transient cache. Inspect `df -h .` first.

## Data installation and E1 check

Obtain `ProteoKnight-data-and-replay.zip` from the maintainer (release asset once published). Do not unzip arbitrary files over the repo; use the checksum-aware installer.

```bash
python scripts/install_assets.py /path/to/ProteoKnight-data-and-replay.zip
python scripts/verify.py --assets
python e1_run_v3/frozen/pipeline.py check --frozen e1_run_v3/frozen
```

Expected: 48 frozen-file hashes pass; 81,969 binary and 34,421 multi-class task records; 64,393 unique sequences jointly; 23,812 eligible similarity groups. All six directed MMseqs2 searches have zero *detected* qualifying matches at 70% identity and 80% bidirectional coverage. Exact original raw FASTA are included in the asset ZIP, not Git. Do not change frozen files. The original successful v2 allocator is missing. The balanced pipeline supports a separate direct build from raw FASTA without `--reuse-run`; that new benchmark is not guaranteed to reproduce the exact historical v3 membership. To rebuild once recovered, install the precise MMseqs2 binary and run:
```bash
python ProteoKnight_E1/e1.py audit --data ProteoKnight-main/fasta_datasets --out e1_audit_new
python ProteoKnight_E1/e1.py build --data ProteoKnight-main/fasta_datasets --out e1_run_new_v2 --threads 12 --memory 16G --seed 42
python ProteoKnight_E1/e1_balanced.py build --data ProteoKnight-main/fasta_datasets --reuse-run e1_run_new_v2 --out e1_run_new_v3 --threads 12 --memory 16G --seed 42
```
Compare manifests before approving/freezing a new benchmark. Timing, logs and paths can change hashes; downstream scripts use the original frozen artifact, not the regenerated folder.

## E2: controlled representation comparison (CPU)

```bash
python -u ProteoKnight_E2/e2.py --stage pilot --frozen e1_run_v3/frozen --source ProteoKnight-main/Dataset_Creation/SequenceEncoder.py --out e2_pilot_new
python -u ProteoKnight_E2/e2.py --stage full --frozen e1_run_v3/frozen --source ProteoKnight-main/Dataset_Creation/SequenceEncoder.py --out e2_run_new
```
Expect 902 full parents, 2,706 changed pairs, zero Knight collisions and one FCGR collision in the recorded reference; compare `paired_summary.tsv` and `overlap_summary.tsv` against `results/E2/`. R/kaos is mandatory. Dey variants are explicit reconstructions, not original author implementation.

## E3: fresh 45-run core classifier benchmark (GPU)

```bash
bash scripts/setup_gpu.sh
source .venv/bin/activate
python scripts/run_e3_core.py prepare
python scripts/run_e3_core.py pilot
python scripts/run_e3_core.py train
python scripts/run_e3_core.py lock
python scripts/run_e3_core.py test
```

Train and select first maximum validation macro-F1 before test encoding/evaluation. The new wrapper uses the archived 45 core test configurations, seeds 42/43/44, 25 epochs, batch 32, Adam 1e-4, original class-weighting rules. Logistic regression runs once per task/loss with validation C search. Worker count defaults to 16; `--workers 4` is a resource adjustment, not an exact timing recreation. Keep `--out` and `--device` consistent across stages; use a new output path under `reproduction/` if retrying failed runs. `--device cpu` is available for pilot only; the archived full trainer requires CUDA. The maintained package provides a separate CPU workflow. The wrapper does not implement the 13 external runs. Their original protocols are in `docs/PROTOCOL.md`; recover the original adapters to reproduce. Compare test outputs with `results/E3/mean_sd.tsv` and per-class evidence; exact checkpoint bytes, timestamps and scores are not guaranteed.

## E4: original ablations (GPU; original E3 dependencies required)

Copy the complete original E3 source/cache/control model artifacts and results from the experiment workstation into a **separate checkout** using their original layout. The original E4 preflight checks exact archived E3 lock and evidence hashes. New E3 checkpoints will fail, intentionally.
```bash
for stage in preflight pilot train lock evaluate summarize; do
  python -u ProteoKnight_E4/e4.py "$stage" --out e4_run_replay || break
done
```
66 new fits, 6 reused original E3 controls. See `ProteoKnight_E4/README.md`. Output directory must be new; do not override plans or hashes.

## E5: initialization and efficiency (GPU; original E3 dependencies)

Use the same original E3 workstation layout; run original preflight as documented in `ProteoKnight_E5_execution/README.md`. Original control predictions/configs/checkpoints are hash pinned. Review convergence before lock.
```bash
python -u ProteoKnight_E5_execution/e5.py init --out e5_run_replay
python -u ProteoKnight_E5_execution/e5.py pilot --out e5_run_replay
python -u ProteoKnight_E5_execution/e5.py train --out e5_run_replay
python -u ProteoKnight_E5_execution/e5.py review --out e5_run_replay
# Inspect convergence. If continuing the fixed protocol:
for stage in lock evaluate benchmark summarize; do
  python -u ProteoKnight_E5_execution/e5.py "$stage" --out e5_run_replay || break
done
```
12 new fits, 6 reused E3 controls; timings are hardware-dependent.

## E6: uncertainty (GPU; original E3 seed42 checkpoint required)

Use separate original-artifact checkout, not a fresh E3 checkpoint; verify original model SHA and original cache metadata first. Outputs and raw arrays from the original run are in the replay ZIP, so E7 does not require rerunning this inference.
```bash
python ProteoKnight_E6/self_test.py
for stage in preflight pilot validation lock test summarize; do
  python -u ProteoKnight_E6/e6.py "$stage" --out e6_run_replay || break
done
```
Review validation stability before lock. 100 draws, final dropout .2 only, BN frozen. See original README. New runs cannot be substituted into the archived E7 script without a separate new-run protocol.

## E7: evidence replay (CPU, no checkpoints)

After data installation, run:
```bash
python -u ProteoKnight_E7/e7.py preflight --out e7_run_replay
python -u ProteoKnight_E7/e7.py analyse --out e7_run_replay
python -u ProteoKnight_E7/e7.py check --out e7_run_replay
python scripts/compare_e7.py e7_run_replay
```
E7 uses the archived E6 arrays, E4 original geometry and E2 summary with exact SHA pins. Recalculates predictions/uncertainty and stratified group-bootstrap intervals. No new training. Compare tables by numerical tolerance; figure bytes and run-time metadata can differ.

## Optional independent classification metric audit (CPU, standard library)

Place original E3/E4/E5 result ZIPs in `archives/` and run:
```bash
python scripts/audit_predictions.py archives/E3_final_results_v1.zip archives/E4_results_v1.zip archives/e5_run_v1_results.zip
```
Checks original archive SHA, all test prediction manifest rows, probabilities, class labels, accuracy, macro/weighted F1 and per-class precision/recall/F1/support. It does not rerun model inference or verify unavailable weights.

## Replication criteria

Exact dataset/source hashes and group counts; exact run matrix and validation selection; report per-seed test metrics and deviations from the reference. There is no empirically justified universal score tolerance from an independent clean retraining yet. Match software/hardware as closely as possible; do not discard differing results, tune on test, or change precision/splits without documenting a distinct experiment. Saved predictions permit strong evidence replay, not proof of independent training.
