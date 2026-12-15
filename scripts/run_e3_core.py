#!/usr/bin/env python3
"""Fresh E3 core run; do not confuse outputs with original hash-pinned evidence."""
import argparse, hashlib, json, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def cmd(*args):
    subprocess.run([sys.executable,'-u',str(ROOT/'ProteoKnight_E3/e3.py'),*map(str,args)],cwd=ROOT,check=True)
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('stage',choices=['prepare','pilot','train','lock','test']); ap.add_argument('--out',type=Path,default=Path('reproduction/e3')); ap.add_argument('--workers',type=int,default=16); ap.add_argument('--device',choices=['cpu','cuda'],default='cuda'); a=ap.parse_args()
    out=(ROOT/a.out).resolve(); base=ROOT/'reproduction'
    if not out.is_relative_to(base) or out==base: raise SystemExit('Use a subdirectory of reproduction/')
    out.mkdir(parents=True,exist_ok=True); cache=out/'cache'; matrix=json.loads((ROOT/'configs/e3_core_runs.json').read_text()); assert len(matrix)==45
    def runopts(c): return ['--task',c['task'],'--method',c['method'],'--seed',c['seed'],'--epochs',c['epochs'],'--batch',c['batch'],*(['--weighted'] if c['weighted'] else []),'--workers',a.workers,'--device',a.device,'--cache',cache]
    def lock_files():
        entries={}
        for c in matrix:
            d=out/'train'/c['run']
            for name in ['config.json','complete.json','history.tsv','best.joblib' if c['method']=='kmer' else 'best.pt']:
                p=d/name; entries[str(p.relative_to(out))]=sha(p)
        return entries
    lock=out/'model_lock.json'
    if a.stage=='prepare': cmd('prepare','--cache',cache,'--splits','train','validation')
    elif a.stage=='pilot':
        for task in ['binary','multi']:
            c=next(c for c in matrix if c['task']==task and c['method']=='knight' and not c['weighted'] and c['seed']==42)
            c={**c,'epochs':1}; cmd('train',*runopts(c),'--pilot','--out',out/'pilot'/task)
    elif a.stage=='train':
        if lock.exists(): raise SystemExit('Training locked; start a new reproduction directory')
        for c in matrix:
            cmd('train',*runopts(c),'--out',out/'train'/c['run'])
    elif a.stage=='lock':
        entries=lock_files()
        with lock.open('x') as f: json.dump(entries,f,indent=2)
    elif a.stage=='test':
        if json.loads(lock.read_text())!=lock_files(): raise SystemExit('Model lock mismatch')
        if not (cache/'test').exists(): cmd('prepare','--cache',cache,'--splits','test')
        cmd('verify-cache','--cache',cache,'--splits','test')
        for c in matrix: cmd('evaluate','--cache',cache,'--run',out/'train'/c['run'],'--out',out/'test'/c['run'],'--workers',a.workers,'--device',a.device)
if __name__=='__main__': main()
