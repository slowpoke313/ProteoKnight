#!/usr/bin/env python3
"""Fresh E5-style synchronized validation-only inference and encoding cost.
Different implementation/timing scope from archival E5; record environment.
"""
import argparse,time
from pathlib import Path
import numpy as np
import torch
from proteoknight.data import Benchmark,dump,write_rows,sha
from proteoknight.training import restore,autocast,environment,fresh_output,check_lock
from proteoknight.features import Features

def stats(times):
    return dict(mean_ms=float(np.mean(times)),median_ms=float(np.median(times)),p95_ms=float(np.quantile(times,.95)),sd_ms=float(np.std(times,ddof=1)) if len(times)>1 else 0.)
def sync(dev):
    if dev.type=="cuda": torch.cuda.synchronize()
def main():
    p=argparse.ArgumentParser(); p.add_argument("--run",required=True); p.add_argument("--data",default="e1_run_v3/frozen"); p.add_argument("--task",choices=["binary","multi"],default="binary"); p.add_argument("--out",required=True); p.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    p.add_argument("--warmups",type=int,default=50); p.add_argument("--repeats",type=int,default=1000); a=p.parse_args()
    if a.warmups<0 or a.repeats<1: raise ValueError("Invalid timing counts")
    b=Benchmark(a.data,a.task); m,c,dev,labels=restore(a.run,a.device,b); m.eval()
    if c["architecture"]=="onehot" or c["variant"]!="original": raise ValueError("E5 image model required")
    f=Features(c); rng=np.random.default_rng(42); rows=b.rows["validation"]; sample=rng.choice(len(rows),size=256,replace=False)
    ss=[b.seqs[rows[i]["sequence_id"]] for i in sample]
    out=fresh_output(a.out,b); result=[]; raw=[]
    with torch.inference_mode():
        for batch in (1,32):
            x=torch.stack([f(s) for s in ss[:batch]]).to(dev)
            with autocast(dev):
                for _ in range(a.warmups): m(x)
                sync(dev)
                if dev.type=="cuda": torch.cuda.reset_peak_memory_stats()
                t=[]
                for j in range(a.repeats):
                    sync(dev); start=time.perf_counter(); m(x); sync(dev); t.append((time.perf_counter()-start)*1000)
                result.append(dict(scope="model_only",batch=batch,**stats(t),proteins_per_s=batch*1000/np.mean(t),
                    peak_cuda_bytes=torch.cuda.max_memory_allocated() if dev.type=="cuda" else None))
                raw.extend(dict(scope="model_only",batch=batch,rep=j,ms=v) for j,v in enumerate(t))
        t=[]
        with autocast(dev):
            for s in ss[:32]: m(f(s).unsqueeze(0).to(dev)).float().softmax(1).cpu()
            for s in ss:
                sync(dev); start=time.perf_counter(); m(f(s).unsqueeze(0).to(dev)).float().softmax(1).cpu(); sync(dev); t.append((time.perf_counter()-start)*1000)
        result.append(dict(scope="serial_end_to_end",batch=1,**stats(t),proteins_per_s=1000/np.mean(t),peak_cuda_bytes=None))
        raw.extend(dict(scope="serial_end_to_end",batch=1,rep=j,ms=v) for j,v in enumerate(t))
    ids=sorted({r["sequence_id"] for r in rows}); chosen=rng.choice(ids,size=512,replace=False); t=[]
    for _ in range(5):
        for sid in chosen:
            start=time.perf_counter(); f.image(b.seqs[sid]); t.append((time.perf_counter()-start)*1000)
    result.append(dict(scope="encode_resize_copy",batch=1,**stats(t),proteins_per_s=1000/np.mean(t),peak_cuda_bytes=None))
    raw.extend(dict(scope="encode_resize_copy",batch=1,rep=j,ms=v) for j,v in enumerate(t))
    write_rows(out/"timings.tsv",raw); write_rows(out/"summary.tsv",result)
    b.check(); dump(out/"receipt.json",dict(environment=environment(),model_lock=check_lock(a.run),dataset=b.hashes,device=a.device,
        parameters=sum(x.numel() for x in m.parameters()),checkpoint_bytes=(Path(a.run)/"best.pt").stat().st_size,
        warmups=a.warmups,repeats=a.repeats,validation_records=[int(i) for i in sample],encoding_ids=chosen.tolist()))
if __name__=="__main__": main()
