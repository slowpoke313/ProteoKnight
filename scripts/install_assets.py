#!/usr/bin/env python3
"""Install the separately distributed reference data; never overwrite changed files."""
import argparse, hashlib, json, shutil, zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    p=argparse.ArgumentParser(); p.add_argument('archive',type=Path); a=p.parse_args()
    expected=(ROOT/'docs/asset_zip_sha256.txt').read_text().split()[0]
    if sha(a.archive)!=expected: raise SystemExit('Asset ZIP checksum mismatch')
    m=json.loads((ROOT/'docs/asset_manifest.json').read_text())
    with zipfile.ZipFile(a.archive) as z:
        if len(z.namelist())!=len(m) or set(z.namelist())!=set(m): raise SystemExit('Unexpected ZIP member list')
        for k,h in m.items():
            d=ROOT/k
            if not d.resolve().is_relative_to(ROOT) or (d.exists() and (not d.is_file() or sha(d)!=h)): raise SystemExit(f'Unsafe path or changed file: {k}')
        for k,h in m.items():
            d=ROOT/k
            if d.exists(): continue
            d.parent.mkdir(parents=True,exist_ok=True)
            with z.open(k) as src, d.open('xb') as dst: shutil.copyfileobj(src,dst)
            if sha(d)!=h: raise SystemExit(f'Extracted file checksum mismatch: {k}')
    print(f'PASS: installed/verified {len(m)} reference files')
if __name__=='__main__': main()
