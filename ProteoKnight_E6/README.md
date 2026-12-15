# ProteoKnight E6 — Correct Monte Carlo Dropout and uncertainty validation

Reviewer mapping R1-C7, R2-C7, R2-C10. Uses original E3 binary Knight+GoogLeNet seed 42 only, no training. Run from `~/Desktop/proteoknight`, in the existing `.venv` (torch 2.10.0+cu128, torchvision 0.25.0+cu128). Keep all existing sources, E1 frozen files, E3 cache and model unchanged. This package does not ship the checkpoint or large caches. E3 code/config/cache metadata hashes are taken from the supplied E5 preflight and E3 final results archives. No downloads or package upgrades needed if E3/E5 environment is intact.

## Stages

```bash
cd ~/Desktop/proteoknight
source .venv/bin/activate
set -o pipefail
mkdir -p e6_logs
python e1_run_v3/frozen/pipeline.py check --frozen e1_run_v3/frozen
python ProteoKnight_E6/self_test.py
/usr/bin/time -v python -u ProteoKnight_E6/e6.py preflight --out e6_run_v1 2>&1 | tee e6_logs/preflight.log
/usr/bin/time -v python -u ProteoKnight_E6/e6.py pilot --out e6_run_v1 2>&1 | tee e6_logs/pilot.log
/usr/bin/time -v python -u ProteoKnight_E6/e6.py validation --out e6_run_v1 2>&1 | tee e6_logs/validation.log
cat e6_run_v1/validation/stability.json
cat e6_run_v1/validation/metrics.json
/usr/bin/time -v python -u ProteoKnight_E6/e6.py lock --out e6_run_v1 2>&1 | tee e6_logs/lock.log
/usr/bin/time -v python -u ProteoKnight_E6/e6.py test --out e6_run_v1 2>&1 | tee e6_logs/test.log
/usr/bin/time -v python -u ProteoKnight_E6/e6.py summarize --out e6_run_v1 2>&1 | tee e6_logs/summarize.log
zip -r E6_results_v1.zip ProteoKnight_E6 e6_run_v1 e6_logs -x '*/__pycache__/*'
sha256sum E6_results_v1.zip
```
Run stages individually, check each exit status immediately (`echo $?`) and stop on failure. The output stages refuse to overwrite; preserve failed evidence and choose a new `e6_run_v2` and distinct log paths if restarting. Do not edit the plan, thresholds or receipts to bypass checks. `preflight` checks validation cache only; E1 integrity check reads hashes of all frozen files. No new test inference until validation output and thresholds are locked. Previously measured E3 test results exist; this is not a newly blinded external evaluation. E3 test-timing deviation remains documented.

## Protocol (predeclared before inference)

- Model: exact E3 `best.pt` seed42, two logits, dropout 0.2, only named `dropout` layer enabled during MC inference. BN and all other modules remain eval; digest of all state tensors and BN buffers verified before/after inference. A deterministic repeated batch and nonzero stochastic variation are checked. Uses the unchanged E3 model factory and dataset/normalization. Existing Knight cache hashes and IDs checked against archived metadata and frozen E1. Checkpoint strict-load, config, code, lock and validation-selected epoch checked. No optimizer or training. No initial ImageNet weights downloaded (full state restored).
- Validation 12,297 records, test 12,284 records; pilot random 128 validation records, excluded from reported full metrics (pilot records remain part of full validation, not an independent evaluation). All task records retained, including consistent duplicates; record-weighted metrics. Four loader workers, batch32, CUDA BF16 autocast, FP32 softmax, FP64 aggregate calculations. Batch-major evaluation: one deterministic forward per batch and 100 full stochastic forwards per batch. Independent fixed random streams pilot/validation/test 60201/60202/60203; no re-seeding between draws. Nested first 50 and all 100 on validation only. Hardware-dependent numerical variation possible.
- Store `mcd_draws.npy` [N,100,2], `deterministic.npy` [N,2], both float32, aligned exactly to `manifest.tsv`; index 0 non_pvp, index 1 pvp. `predictions.tsv` retains full manifest fields and summary uncertainty. MCD prediction = argmax mean probabilities (not mean logits). Population variance = mean squared deviations around mean over T draws (ddof=0); binary class variances theoretically equal. Predictive entropy = -sum(mean p log mean p), natural log (nats). Expected entropy and mutual information are supplementary; MI is entropy difference, finite-precision values near zero may be slightly negative. Not a biological ground truth for uncertainty.
- Top-label reliability and ECE: 15 equal-width bins [0,1], last includes 1; empty bins retained in TSV, not plotted. Accuracy/macro-F1, binary Brier (mean squared PVP probability error), NLL (probability clipped to >=1e-15), ECE. Error detection: errors positive; AUROC and average precision (AUPRC definition), prevalence as no-skill AP reference. Deterministic score 1-max(p); MCD scores 1-max(mean p), entropy and PVP variance. Own-prediction error target and fixed deterministic-prediction error target (the latter isolates error ranking from changed predictions). Binary entropy and confidence monotonic transforms so no independent evidence from their rankings. Risk–coverage: accept low uncertainty first, include full tie blocks, right-endpoint discrete AURC; lower better. Own-prediction curves only. Not a statistical significance test; no independent training seed replication in E6.
- Validation stability heuristics: mean absolute PVP probability difference <=.01, class agreement >=.99, absolute ECE difference <=.01. Also report p95/max difference, mean absolute variance/entropy change, and threshold change. These are pragmatic diagnostics, not formal convergence proof. If a criterion fails, retain T=100 as planned, report instability; do not silently increase T or select using test. Review before lock.
- Low-confidence operating point: for each of deterministic and MCD mean confidence, choose kth highest validation confidence, k=ceil(0.90*N), include ties. Reject strictly below threshold. Target 90% validation coverage is a predeclared illustrative operating point, not a clinical target or optimization of accuracy. Test coverage may differ. Report retained accuracy, rejected error rate, counts; no test threshold re-selection. Pilot thresholds are disposable. Lock validation file hashes and threshold values before new test inference.
- Test deterministic reproduction: compare to exact archived E3 predictions (hash and manifest order checked), mean absolute probability difference <=.001 and prediction agreement >=.999; report exact equality and max deviation. A mismatch beyond limits stops stage; investigate rather than discard or overwrite. This diagnostic is not used to tune model.

## Evidence

`plan.json`, preflight report/environment, pilot/validation/test inference reports, per-record raw arrays and manifests, metrics/reliability/error-detection/risk-coverage TSVs, plots, validation stability tables, threshold lock, receipts and summary. E7 uses `test/predictions.tsv` and `validation/predictions.tsv` (E1 length and group_id preserved), no training required. Keep raw arrays for independent audit. ZIP contains no checkpoint or caches. No extra experiment outside E6 scope.

## Testing / limitations

CPU synthetic tests check variance, entropy, ECE, tie-aware risk coverage, threshold, and output generation. The script is syntax-checked; real RTX5080 inference cannot be run in the authoring environment (no GPU or local checkpoint bytes). Local preflight and pilot are mandatory. E5 forward latency ~4.323 ms per batch32 suggests ~166 seconds of GPU forward time per split for 100 passes, before overhead; allow several minutes per split and use actual pilot/wall time. Previous E1 upstream provenance and E3 test-timing limitations remain; no conclusions before evidence audit.
