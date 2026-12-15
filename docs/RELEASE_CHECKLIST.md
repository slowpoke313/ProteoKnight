# Maintainer release checklist

**Status: release candidate, not a complete independent end-to-end reproduction.**

Before public release:
- Confirm permission to redistribute archived FASTA and derived benchmark data (original source: https://phage.ee.cityu.edu.hk/download). Exact upstream snapshot and annotations not independently verified. Confirm all author and third-party code rights and select a license. No license is inferred or granted by this package.
- Add the missing local `ProteoKnight_E1/e1.py` (the successful v2 allocator) and its README/config, `ProteoKnight_E3_External/` and `ProteoKnight_E3_DeePVP/` (complete code, dependencies, run commands, original upstream notices). Recover original E3 orchestration/summary scripts if available. Do not replace missing scientific code with a guessed implementation.
- Preserve local original `e3_run_v1/train/`, `E3_locked_models_v1.sha256`, `e3_cache_v1/`, PhANNs features, and E4/E5 trained weights. Publish checkpoint bundles separately if permitted. E6 requires binary Knight seed42 checkpoint SHA-256 `29a0a2997dae78b4f3a686b5f1a9a045c41e7f70c0ef90f3eebc65cd6e02bacf`. E4/E5 also check original E3 control receipts, hashes and cache identity; original scripts deliberately reject newly trained checkpoints. Never edit those pins to pretend a rerun is identical.
- A separate fresh-training workflow for E4–E7 is now supplied (`docs/FRESH_RUNS.md`); validate the complete new workflow on a clean GPU machine before claiming independent end-to-end reproducibility. Original replay scripts remain separate.
- Publish the data/replay ZIP plus the original E1–E7 result ZIPs as GitHub Release assets or a DOI archive, with checksums in `docs/`. Keep files out of Git history. Original archives may contain local paths, logs and sensitive metadata; inspect them before release.
- Review the original E3 early-test timing deviation: 22 test completion markers predate formal lock; whether test outcomes informed later decisions is not independently established. Confirm author decisions and disclose in the paper. E4–E7 reused the benchmark, not new external blind evaluation.
- Confirm citation details and final manuscript title/DOI; replace the provisional citation text after publication. Keep repository private until approved by coauthors/journal policy.
- Run verification, CPU replay, then clean GPU pilot and full workflow as applicable. Record environment, version, seed, hardware, runtime and output hashes. Retain negative results; do not select by test performance.

## Suggested local recovery commands (run from the new repo)

```bash
OLD="$HOME/Desktop/proteoknight"
# Inspect and copy missing scripts, not caches or .venv.
ls -la "$OLD/ProteoKnight_E1" "$OLD/ProteoKnight_E3_External" "$OLD/ProteoKnight_E3_DeePVP"
cp -n "$OLD/ProteoKnight_E1/e1.py" ProteoKnight_E1/
cp -a "$OLD/ProteoKnight_E3_External" .
cp -a "$OLD/ProteoKnight_E3_DeePVP" .
# Inspect copied folders and remove generated binaries, private files and upstream
# source that lacks redistribution permission before git add.
```

The code and all original results are separate from the manuscript/reviewer correspondence. No reviewer document or manuscript ZIP is included in Git.
