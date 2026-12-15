#!/usr/bin/env python3
"""Verify distributed source and optional data bytes; no ML dependencies."""
import argparse, hashlib, json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def verify(mapping):
    for path, expected in mapping.items():
        p=ROOT/path
        if not p.is_file() or sha(p)!=expected: raise SystemExit(f'FAIL: missing or changed {path}')
    print(f'PASS: {len(mapping)} files')
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--assets',action='store_true'); a=ap.parse_args()
    verify({k:v['sha256'] for k,v in json.loads((ROOT/'docs/source_manifest.json').read_text()).items()})
    if a.assets:
        verify(json.loads((ROOT/'docs/asset_manifest.json').read_text()))
