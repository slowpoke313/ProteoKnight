# ProteoKnight E7 — class- and length-controlled uncertainty

Reviewer mapping: R2-C8, R1-C7. Analysis only: E1 frozen v3, E6 original binary Knight–GoogLeNet seed42, epoch24, 100 stochastic draws, fixed E6 confidence thresholds. No new inference, training, filters, model/threshold selection or benchmark changes.

## Execution (Ubuntu, existing virtual environment)

Extract this package into `~/Desktop/proteoknight/`, not into frozen or any earlier run directory. From the project root:

```bash
cd ~/Desktop/proteoknight
source .venv/bin/activate
set -o pipefail
python -c 'import numpy,pandas,matplotlib; print(numpy.__version__, pandas.__version__, matplotlib.__version__)'
python e1_run_v3/frozen/pipeline.py check --frozen e1_run_v3/frozen
mkdir -p e7_logs
/usr/bin/time -v python -u ProteoKnight_E7/e7.py preflight --out e7_run_v1 2>&1 | tee e7_logs/preflight.log
# Review training_support.tsv and plan.json; continue only after PASS.
/usr/bin/time -v python -u ProteoKnight_E7/e7.py analyse --out e7_run_v1 2>&1 | tee e7_logs/analyse.log
/usr/bin/time -v python -u ProteoKnight_E7/e7.py check --out e7_run_v1 2>&1 | tee e7_logs/check.log
zip -r E7_results_v1.zip ProteoKnight_E7 e7_run_v1 e7_logs -x '*/__pycache__/*'
unzip -t E7_results_v1.zip
```

Run individually, stop after any failure. New output/log directory names for retries; never overwrite earlier experiments. Existing dependencies: NumPy, pandas, Matplotlib, already installed for E2–E6. No dependency upgrade, CUDA, torch or GPU needed. Optional `--root /path/to/project` if the directory layout differs; use an explicit output path in that case.

Inputs: local E1 frozen tree, `e6_run_v1/{validation,test}/` including raw probability arrays, `plan.json`, `threshold_lock.json`, split receipts, `e4_run_v1/encoding/original/{validation,test}/` including per_sequence.tsv and complete.json, and `e2_run_v1/overlap_summary.tsv`. Use exact archived files if local files missing. The bundled source_hashes.json pins the uploaded version of the frozen manifest, E6 plan/lock/receipts, E4 geometry receipts, and E2 summary. Preflight verifies all frozen files, locks bins and weights from training only. Analysis verifies pinned source hashes, all E6 receipt files, E1 membership/order and E6 probability arithmetic, fixed threshold flags, and E4 geometry hashes and matching cache identifiers. Check verifies output checksums and locked plan. Never bypass a failed hash check.

## Predeclared analysis choices

- Raw E1 sequence length bins <=100, 101–250, 251–500, 501–1000, >1000. Training-only minimum 100 records and 50 similarity groups in each class/bin; all pass. If this rule ever fails, stop rather than merging using evaluation outcomes. No extra exclusions, no E2 minimum-length or canonical-AA filter. Validation/test separate. Primary metrics record weighted, secondary sensitivity means over unique sequences (average duplicate record predictions first). Actual label, not predicted label, defines class. Accuracy within a true-class stratum is class recall within that stratum.
- Mean accuracy and confidence (fraction), predictive entropy (nats), PVP population probability variance (ddof=0), fraction below the fixed MCD confidence threshold. Entropy and confidence are nearly equivalent rankings in binary classification; not independent confirmation. Quantiles and correct/error comparisons are descriptive; boxplots hide fliers visually only.
- PVP minus non-PVP within each length bin; additionally crude and length-standardized differences. Standardized contrast = sum over bins of pooled E1 training record proportions times within-bin class differences. Fixed weights, not a causal adjustment; residual within-bin length differences and other confounders remain. Crude contrast has no interval. No optional regression: simple stratification and standardization suffice; no additional fitted models.
- 1,000 whole-similarity-group bootstrap replicates per split (seed70242 validation, 70243 test). Each replicate resamples all groups with replacement, retaining all records and using the same draws for all cells/contrasts. Percentile 95% intervals conditional on one fitted model, unadjusted descriptive intervals, not training-seed uncertainty. Suppress intervals if any required cell has fewer than 20 original groups or fewer than 95% finite replicates; report support and point estimates regardless. No multiplicity-adjusted significance claims.
- E4 original geometry matched to E6 by sequence ID, raw length and exact E3 cache hash. Unique-sequence weighting for geometry; calculate mean uncertainty across repeated records of a sequence. Within class/bin descriptive Spearman rank correlations, and reset/no-reset summaries (no p-values or causal interpretation; constant/empty cells undefined). In geometry tables `records` refers to rows of the unique-sequence table, equal to `sequences`. E2 Knight original validation summary (canonical, >=40, stratified sample) is contextual only, not pooled into E7. Distinguish raw from encoded length and reset counts from reset fractions.
- E3 early-test deviation and unresolved historical/upstream provenance still apply. This is reused test data, not a new blinded external benchmark. Preserve negative findings, do not claim MCD advantage merely because uncertainty differs by class/length.

## Outputs

`plan.json`, `training_support.tsv`, `environment.json`, `completion.json`; `results/{validation,test}/` each contain `class_length.tsv`, `cell_intervals.tsv`, `pvp_minus_non_pvp.tsv`, `overall.tsv`, `overall_by_class.tsv`, `uncertainty_quantiles.tsv`, `correct_vs_error.tsv`, `unique_sequence_sensitivity.tsv`, `geometry_by_class_length.tsv`, `geometry_reset_groups.tsv`, `geometry_rank_correlations.tsv`, `joined_records.tsv`, and five figures (PNG and SVG). `results/e2_knight_validation_context.tsv` and `scope.json` document the contextual evidence and fixed thresholds. NA denotes undefined or suppressed estimate, never zero. Upload the result ZIP for independent audit and E7 handover before manuscript revision.

Package tested end-to-end on extracted uploaded archives in a separate temporary runtime: preflight, full validation/test analysis, output checksum check all passed. This is a reproducibility test, not evidence of execution on the author's Ubuntu workstation. Runtime there is unmeasured; capture actual `/usr/bin/time -v` logs. No model weights or image caches needed.
