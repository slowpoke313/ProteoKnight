#!/usr/bin/env python3
"""Check exact distributed source-package bytes (including the maintained package)."""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
    m=json.loads((ROOT/"docs/release_manifest.json").read_text())
    for name,expected in m.items():
        path=ROOT/name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise SystemExit(f"Missing or changed release file: {name}")
    print(f"PASS: {len(m)} release files")
if __name__=="__main__": main()
