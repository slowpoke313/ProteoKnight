#!/usr/bin/env python3
"""Use the archived E7 statistical analysis on newly locked E6-style outputs."""
import argparse, importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
from proteoknight.data import Benchmark, load, sha, dump
from proteoknight.encoding import KnightEncoder
from proteoknight.metrics import mc_summary,validate_probabilities

ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser(); p.add_argument("--data",default="e1_run_v3/frozen"); p.add_argument("--uncertainty",required=True,type=Path); p.add_argument("--out",required=True,type=Path)
    a=p.parse_args(); b=Benchmark(a.data,"binary"); src=a.uncertainty.resolve(); out=a.out.resolve()
    if out==b.root or b.root in out.parents: raise ValueError("Output inside benchmark")
    spec=importlib.util.spec_from_file_location("archived_e7",ROOT/"ProteoKnight_E7/e7.py"); e=importlib.util.module_from_spec(spec); spec.loader.exec_module(e)
    lk=load(src/"threshold_lock.json"); receipt=load(src/"test_receipt.json")
    if lk["plan"]["dataset"]!=b.hashes or lk["plan"]["draws"]!=100 or receipt["threshold_lock"]!=sha(src/"threshold_lock.json"): raise ValueError("Wrong dataset, draws or threshold lock")
    c=lk["plan"]["training_config"]
    if c["seed"]!=42 or not c["pretrained"] or c["variant"]!="original" or c["architecture"]!="googlenet" or c["task"]!="binary" or c["weighted"] or c["epochs"]!=25 or c["batch"]!=32 or c["lr"]!=1e-4:
        raise ValueError("Fresh E7 paper-style analysis requires the predesignated original Knight seed-42 pretrained baseline protocol")
    for split,expected in (("validation",lk["validation_files"]),("test",receipt["test_files"])):
        if {p.name:sha(p) for p in sorted((src/split).iterdir())}!=expected: raise ValueError("Uncertainty evidence changed")
    tr=e.bins(pd.DataFrame(b.rows["train"]))
    counts=[dict(label=c,length_bin=x,**e.support(e.subset(tr,c,x))) for c in e.CLASSES for x in e.BINS]
    if not all(r["records"]>=100 and r["groups"]>=50 for r in counts): raise ValueError("Training length support fails")
    weights=np.array([(tr.length_bin==x).mean() for x in e.BINS])
    out.mkdir(parents=True,exist_ok=False); dump(out/"plan.json",dict(dataset=b.hashes,threshold_lock=sha(src/"threshold_lock.json"),test_receipt=sha(src/"test_receipt.json"),analysis_sha=sha(ROOT/"ProteoKnight_E7/e7.py"),weights=weights.tolist(),train_counts=counts,scope="fresh E7; default Knight geometry regenerated"))
    enc=KnightEncoder()
    for split in e.SPLITS:
        rows=b.rows[split]; d=src/split
        det=validate_probabilities(np.load(d/"deterministic.npy",allow_pickle=False))
        mc=np.load(d/"mcd_draws.npy",allow_pickle=False)
        if det.shape!=(len(rows),2) or mc.shape!=(len(rows),100,2): raise ValueError("Invalid shape")
        frame=pd.DataFrame(rows); saved=pd.read_csv(d/"predictions.tsv",sep="\t",dtype=str,keep_default_na=False)
        if not frame.equals(saved[list(frame.columns)]): raise ValueError("Prediction membership mismatch")
        mean,var,h,_,_=mc_summary(mc); y=frame.label.map({"non_pvp":0,"pvp":1}).to_numpy()
        for key,q in (("det",det),("mcd",mean)):
            frame[f"{key}_accuracy"]=(q.argmax(1)==y).astype(float); frame[f"{key}_confidence"]=q.max(1)
        frame["mcd_low_confidence"]=(mean.max(1)<lk["thresholds"]["mcd"]).astype(float)
        frame["predictive_entropy"]=h; frame["variance_pvp"]=var[:,1]
        geom={}
        for sid in frame.sequence_id.unique():
            im,g=enc.encode_with_stats(b.seqs[sid]); im.close(); geom[sid]=g
        for field in ("encoded_length","resets","reset_fraction","center_revisit","pixel_overdraw"):
            frame[field]=frame.sequence_id.map({sid:g[field] for sid,g in geom.items()})
        e.analyse(e.bins(frame),weights,out)
    b.check()
    dump(out/"completion.json",{str(p.relative_to(out)):sha(p) for p in sorted(out.rglob("*")) if p.is_file()})
if __name__=="__main__": main()
