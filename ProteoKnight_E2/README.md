# ProteoKnight E2: controlled representation comparison

## Protocol (predeclared before real encoding results)

Use immutable E1 v3, original archived Knight implementation (SHA-256 checked), PhaVIP's kaos 0.1.2 `AMINO`, resolution 64, default scaling, vectorize output; and Dey et al. 2020 Table 2 polar trajectory plus a separately named inferred correction sensitivity analysis. No biological training or inference. E1 test is untouched. Parent labels are sampling metadata only; permutations have no biological labels. Do not use E2 output to change E1 membership. No CPU caps; one process per available logical CPU up to number of sampled parents. R workers are independent. All output directories must be new.

- Pilot: seed 42, train, up to 2 unique similarity groups per binary label × length bin. Full: validation, up to 100 groups per stratum; choose scarce strata first, never reuse a group anywhere. Choose one unique sequence in each group from the stratum. Include only canonical 20-residue sequences of length >=40 (exclusions only for E2, not E1). Length strata 40–100, 101–250, 251–500, 501–1000, >1000. Real E1 manifests yield 20 pilot parents and 902 full parents (shortfalls of 81 long non-PVP and 17 short PVP). The sample is stratified, not prevalence-representative. Seed and selection fixed. First sampled parent of every stratum is a case study, not outcome-selected.
- Original plus three variants: full residue shuffle; equal-length segment exchange starting at floor(L/4) and floor(3L/4), length min(20,max(4,floor(L/10))); and randomized Euler trail preserving exact directed dipeptide multiset and original endpoints. All preserve exact residue composition and length. Shuffle and dipeptide attempt at most 20 draws to find a change; report unchanged separately and exclude from changed-pair collision denominator. Not uniform random sampling over all Euler trails. Blocks are arbitrary sequence segments, not validated functional motifs. Sequence Hamming fraction and dipeptide preservation stored. Synthetic variants never enter E3.
- Native Knight image from original code; trace drawn centers, check against exact source displacement and reset rules; count repeated centers, center resets and pixel overdraw (1 - final occupied pixels / total in-bounds ellipse footprint including repeats). Edge clipping accounted for. FCGR counts are the genuine R package output; count bin revisits as 1 - occupied bins/sequence length. FCGR is not simply a k-mer histogram. Count metrics and walk metrics measure different mechanisms; do not rank them as equivalent measures of information loss.
- Dey: ordered real-valued cumulative unit-step coordinates from origin, native equality after rounding to 8 decimals; quotient radius is norm of mean residue endpoint (origin excluded). Printed table maps C and G to 36°, and uses swapped tyrosine/threonine names. Literal table variant uses printed abbreviation pairs unchanged. Inferred variant sets G=0°, T=180°, Y=162° to restore unique angles and align names; NOT claimed as verified author code. 2020 worked example inconsistent with Table 2; 2021 follow-up confirms geometry, not used as an independently verified mapping here. Dey is a geometric method, not originally a fixed-size CNN raster; E2 renders a 640 grayscale connected line, isotropically fitted per sequence with 5% margin. This is an explicitly new visualization choice. Native ordered path is richer than a rendered plot; don't conflate these. Neither Dey path has a fixed-canvas reset rule.
- Compare exact original/changed-variant equality at native representation, native raster and 224x224 bilinear spatial grid. FCGR vectors reshaped row-major, raw counts; 224 float32 bilinear; Knight RGB and Dey grayscale bilinear in uint8. This is not a common trained model input tensor; E3 will specify preprocessing. Support Jaccard compares nonzero cells (ignores color/count values), not comparable directly across native sizes or modalities. No-op variants excluded. Parent collisions also counted among sampled unmodified sequences via SHA-256 hashes of representation bytes, not all E1 proteins. Dey hash after rounding. No claim that noncollision implies invertibility, order recoverability, biological classification advantage, or universal absence of collisions. Wilson intervals descriptive; stratified sample not a random prevalence sample, no population-generalized inference. Case study FCGR pictures scaled jointly across all variants of that parent; calculations on raw counts. Dey native and raster both reported. No learned probe because controlled matched case studies are included in E2 plan; E3 tests classification.

## Install and execute (Ubuntu)

From ~/Desktop/proteoknight with this folder extracted:

```bash
cd ~/Desktop/proteoknight
source .venv/bin/activate
python e1_run_v3/frozen/pipeline.py check --frozen e1_run_v3/frozen
python -m pip install -r ProteoKnight_E2/requirements.txt
sudo apt update
sudo apt install -y r-base r-cran-kaos
Rscript --vanilla -e 'library(kaos); stopifnot(as.character(packageVersion("kaos"))=="0.1.2"); g <- cgr(strsplit("ACDEFGHIKLMNPQRSTVWY", "")[[1]], seq.base="AMINO", res=64); stopifnot(sum(g$matrix)==20); print(packageVersion("kaos"))'
set -o pipefail
mkdir -p e2_logs
python -m pip freeze > e2_logs/pip_freeze.txt
/usr/bin/time -v python -u ProteoKnight_E2/e2.py --stage pilot --frozen e1_run_v3/frozen --source ProteoKnight-main/Dataset_Creation/SequenceEncoder.py --out e2_pilot_v1 2>&1 | tee e2_logs/pilot_v1.log
cat e2_pilot_v1/completed.json
/usr/bin/time -v python -u ProteoKnight_E2/e2.py --stage full --frozen e1_run_v3/frozen --source ProteoKnight-main/Dataset_Creation/SequenceEncoder.py --out e2_run_v1 2>&1 | tee e2_logs/full_v1.log
cat e2_run_v1/completed.json
python e1_run_v3/frozen/pipeline.py check --frozen e1_run_v3/frozen
zip -r E2_results_v1.zip ProteoKnight_E2 e2_pilot_v1 e2_run_v1 e2_logs
```

Run pilot and full separately. Only proceed if pilot completes and has 20 parents, 320 encoding rows and 240 pair rows. Full should have 902 parents, 14,432 encoding rows and 10,824 pair rows. If R installation fails, Ubuntu package unavailable, version assertion fails, original hash differs, or any step fails, stop and inspect error; do not overwrite directories. Use v2 names for retries. `completed.json` is written only after all work and final E1 integrity check complete. Use htop/free -h/df -h for monitoring. The Python virtual environment is reused; R installed as an OS-level dependency. No GPU/CUDA/PyTorch needed.

## Outputs

`settings.json` seeds, versions and hashes; `R_session.txt` R/kaos version metadata; `sampling_counts.tsv` stratum support; `sample.tsv` parent IDs, accessions, sequences, group IDs; `variants.tsv` sequences and perturbation details; `encoding_metrics.tsv` hashes and overlap/reset metrics; `paired_metrics.tsv` pair equality and support Jaccard; `paired_summary.tsv` method×perturbation×length rates; `paired_by_class_length.tsv` class/length sensitivity; `overlap_summary.tsv` native overlap statistics; `parent_collisions.tsv` original-sequence collisions and members; `cases/` matched figures for preselected parents; `collision_summary.png`; `completed.json` actual time and counts. Log and preserve pilot and full output. Submit archive for verification before making manuscript claims. No results included in this code package.

## Sources and validation status

- Original user-provided ProteoKnight-main.zip `Dataset_Creation/SequenceEncoder.py`; E1 v3 `E1_final_results.zip` (SHA-256 2252d171de2f69461c6733ce33e32041f23acabdfaf6aa2b2b47da5d65c728c7).
- PhaVIP: https://pmc.ncbi.nlm.nih.gov/articles/PMC10311294/ ; https://github.com/KennthShang/PhaVIP/blob/main/generate_cgr.R ; https://github.com/KennthShang/PhaVIP/blob/main/phavip.yml ; https://github.com/KennthShang/PhaVIP/blob/main/run_PhaVIP.py ; https://search.r-project.org/CRAN/refmans/kaos/html/cgr.html .
- Dey et al.: https://doi.org/10.3390/mol2net-06-06790 ; https://sciforum.net/manuscripts/6790/manuscript.pdf ; follow-up https://pmc.ncbi.nlm.nih.gov/articles/PMC7837166/ . Original PDF text accessible, screenshot service failed; angle table transcription based on extracted PDF text. Review original figure manually if desired before paper revision.
- Verified E1 archive checksum and 48 internal files; deterministic sampling and composition/dipeptide invariants checked on all 902 full parents. Python encoding and reporting exercised with a deliberately fake FCGR fixture in development (not included in released script). R unavailable in preparation environment; actual R call must pass Ubuntu pilot. No scientific results from fixture. No historical checkpoint inference. The R wrapper validates count conservation and count multiset against original matrix; any failure stops. Retain real output evidence for final audit.
