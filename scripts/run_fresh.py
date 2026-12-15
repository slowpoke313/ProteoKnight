#!/usr/bin/env python3
"""Fresh E4/E5-style training matrix; independently locked, not original evidence replay."""
import argparse,json
from pathlib import Path
from proteoknight.encoding import variants
from proteoknight.data import Benchmark, dump, load, sha, write_rows
from proteoknight.training import configuration, train, lock, check_lock, evaluate

def matrix(a):
    if a.experiment=="E4":
        settings=[(v,"googlenet",True) for v in variants()]
    else:
        settings=[("original","googlenet",True),("original","googlenet",False),("original","efficientnet_v2_s",True)]
    result={}
    for task in ("binary","multi"):
        for v,arch,pre in settings:
            for seed in (42,43,44):
                name=f"{task}_{v}_{arch}_{'pretrained' if pre else 'random'}_{seed}"
                result[name]=configuration(task=task,architecture=arch,variant=v,pretrained=pre,seed=seed,workers=a.workers,device=a.device)
    return result

def main():
    p=argparse.ArgumentParser(); p.add_argument("experiment",choices=["E4","E5"])
    p.add_argument("stage",choices=["plan","train","lock","test","summary"])
    p.add_argument("--out",required=True,type=Path); p.add_argument("--data",default="e1_run_v3/frozen")
    p.add_argument("--workers",type=int,default=4); p.add_argument("--device",choices=["cuda","cpu"],default="cuda"); p.add_argument("--cache",required=True)
    a=p.parse_args(); out=a.out.resolve()
    if out==Path(a.data).resolve() or Path(a.data).resolve() in out.parents: raise ValueError("Output inside benchmark")
    configs=matrix(a); bs={t:Benchmark(a.data,t) for t in ("binary","multi")}
    plan=dict(experiment=a.experiment,configs=configs,datasets={t:b.hashes for t,b in bs.items()},cache=str(Path(a.cache).resolve()))
    if a.stage=="plan":
        out.mkdir(parents=True,exist_ok=False); dump(out/"plan.json",plan); return
    if load(out/"plan.json")!=plan: raise ValueError("Plan mismatch")
    paths={n:out/"train"/n for n in configs}
    def locks(): return {n:check_lock(d) for n,d in paths.items()}
    if a.stage=="train":
        if (out/"matrix_lock.json").exists(): raise ValueError("Already locked")
        for n,c in configs.items():
            d=paths[n]
            if d.exists():
                if not (d/"complete.json").exists() or load(d/"config.json")!=c: raise ValueError(f"Incomplete or mismatched run: {d}")
                continue
            train(bs[c["task"]],d,c,a.cache)
    elif a.stage=="lock":
        if (out/"test").exists() or (out/"matrix_lock.json").exists(): raise ValueError("Test exists or already locked")
        for n,d in paths.items():
            if load(d/"config.json")!=configs[n]: raise ValueError(f"Config mismatch: {n}")
            if not (d/"model_lock.json").exists(): lock(d)
        dump(out/"matrix_lock.json",locks())
    elif a.stage=="test":
        if load(out/"matrix_lock.json")!=locks(): raise ValueError("Matrix lock mismatch")
        for n,c in configs.items():
            d=out/"test"/n
            if d.exists(): raise ValueError(f"Existing test output {d}; do not overwrite")
            evaluate(bs[c["task"]],paths[n],d,a.device,a.cache,a.workers)
    else:
        if load(out/"matrix_lock.json")!=locks(): raise ValueError("Matrix lock mismatch")
        rows=[]
        for n,c in configs.items():
            d=out/"test"/n; m=load(d/"metrics.json")
            if load(d/"receipt.json")["model_lock"]!=check_lock(paths[n]) or load(d/"receipt.json")["files"]!={p.name:sha(p) for p in sorted(d.iterdir()) if p.name!="receipt.json"}: raise ValueError("Test provenance mismatch")
            rows.append(dict(run=n,task=c["task"],variant=c["variant"],architecture=c["architecture"],pretrained=c["pretrained"],seed=c["seed"],**{k:m[k] for k in ("accuracy","macro_f1","weighted_f1")},**{k:load(paths[n]/"complete.json")[k] for k in ("seconds","total_parameters","peak_cuda_bytes")}))
        write_rows(out/"runs.tsv",rows)
        import pandas as pd
        df=pd.DataFrame(rows); df.groupby(["task","variant","architecture","pretrained"])[["accuracy","macro_f1","weighted_f1","seconds"]].agg(["mean","std"]).to_csv(out/"mean_sd.tsv",sep="\t",mode="x")
if __name__=="__main__": main()
