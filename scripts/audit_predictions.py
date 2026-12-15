#!/usr/bin/env python3
"""Recalculate record-level metrics from original E3/E4/E5 result ZIPs, without GPU."""
import argparse, csv, io, json, math, zipfile, hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
LABELS={'binary':['non_pvp','pvp'],'multi':['baseplate','major_capsid','major_tail','minor_capsid','minor_tail','other','portal','tail_fiber']}
FIELDS=['task','label','accession','sequence_id','length','file','header','group_id','split']
ARCHIVES={'E3_final_results_v1.zip':('e3_run_v1/test/',58),'E4_results_v1.zip':('e4_run_v1/test/',66),'e5_run_v1_results.zip':('e5_run_v1/test/',18)}
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def check(x,y,name):
    if not math.isclose(x,y,rel_tol=1e-9,abs_tol=1e-9): raise ValueError(f'{name}: {x} != {y}')
def rows(f): return csv.DictReader(f,delimiter='\t')
def audit(path,manifests):
    prefix,expected=ARCHIVES[path.name]; count=0
    with zipfile.ZipFile(path) as z:
        for p in sorted(z.namelist()):
            if not p.startswith(prefix) or not p.endswith('/predictions.tsv'): continue
            task=p[len(prefix):].split('_')[0]; labels=LABELS[task]; k=len(labels); cm=[[0]*k for _ in labels]; n=0
            with z.open(p) as raw, io.TextIOWrapper(raw,encoding='utf-8',newline='') as f:
                for r,m in zip(rows(f),manifests[task],strict=True):
                    if any(r[a]!=m[a] for a in FIELDS): raise ValueError(f'{p}: manifest row {n}')
                    probs=[float(r['p_'+c]) for c in labels]; actual=labels.index(m['label']); pred=max(range(k),key=probs.__getitem__)
                    if any(not math.isfinite(v) or v<0 or v>1 for v in probs) or abs(sum(probs)-1)>1e-5 or int(r['true_index'])!=actual or r['prediction']!=labels[pred]: raise ValueError(f'{p}: invalid prediction at {n}')
                    cm[actual][pred]+=1; n+=1
            metric=json.loads(z.read(p.replace('predictions.tsv','metrics.json'))); f1=[]; supports=[]
            for i in range(k):
                tp=cm[i][i]; sup=sum(cm[i]); pred=sum(x[i] for x in cm); pr=tp/pred if pred else 0.; re=tp/sup if sup else 0.; f=2*pr*re/(pr+re) if pr+re else 0.
                for a,b in [('precision',pr),('recall',re),('f1',f),('support',sup)]: check(b,metric['per_class'][i][a],p+' '+a)
                f1.append(f); supports.append(sup)
            check(sum(cm[i][i] for i in range(k))/n,metric['accuracy'],p+' accuracy')
            check(sum(f1)/k,metric['macro_f1'],p+' macro_f1')
            check(sum(a*b for a,b in zip(f1,supports))/n,metric['weighted_f1'],p+' weighted_f1')
            count+=1
    if count!=expected: raise ValueError(f'{path.name}: {count} != {expected} runs')
    print(f'PASS: {path.name}: {count} test runs')
def main():
    p=argparse.ArgumentParser(); p.add_argument('archives',nargs='+',type=Path); a=p.parse_args()
    hashes=json.loads((ROOT/'docs/archive_sha256.json').read_text()); manifests={}
    for task in LABELS:
        with (ROOT/f'e1_run_v3/frozen/dataset/{task}_test.tsv').open() as f: manifests[task]=list(rows(f))
    for path in a.archives:
        if path.name not in ARCHIVES or sha(path)!=hashes[path.name]: raise SystemExit(f'Unknown or changed archive: {path}')
        audit(path,manifests)
if __name__=='__main__': main()
