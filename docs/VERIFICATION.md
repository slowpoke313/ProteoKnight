# Packaging verification

Performed against extracted project archives during repository construction:

- Python syntax compilation: all distributed Python files passed.
- Source manifest: all 34 archived source files matched SHA-256.
- Asset installation and integrity: all 115 distributed data/replay files matched SHA-256.
- Frozen E1: all 48 internal file hashes passed.
- E7 CPU replay: preflight, full validation/test analysis and output checksum verification passed. All 10 primary comparison tables (five per split) matched the archived reference within rtol=1e-7, atol=1e-10. Includes group-bootstrap intervals and unique-sequence sensitivity.
- E3/E4/E5 metric audit: passed 58 + 66 + 18 = 142 archived evaluation directories (E5 includes six reused E3 controls). Exact record order/membership, probability bounds/argmax, accuracy, macro/weighted F1 and per-class precision/recall/F1/support verified.
- Verification runtime used Python 3.13.5, NumPy 2.3.5, pandas 2.2.3, Matplotlib 3.10.8, not the original pinned environment. This does not validate installing the original dependency versions. 
- No new GPU training, model inference, R FCGR run or MMseqs2 rebuild was performed during packaging. No missing checkpoint bytes were fabricated; E3 fresh runner was checked for syntax and its matrix matched the archived configs, not executed. E4–E6 remain original-artifact replay only. See release checklist.

The source archive is not the same as the raw evidence ZIPs; exact original source files are tracked via `source_manifest.json`. The data ZIP is separate, and the full archived test prediction audit needs the original three result archives.
