#!/usr/bin/env python3
"""Fresh E4-style native/resized hashes and geometry, no training required."""
import argparse, collections, hashlib
from pathlib import Path
import numpy as np
from proteoknight import KnightEncoder,variants
from proteoknight.encoding import clean
from proteoknight.data import Benchmark,dump,write_rows,sha

def h(a): return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def main():
    p=argparse.ArgumentParser(); p.add_argument("--data",default="e1_run_v3/frozen"); p.add_argument("--out",required=True,type=Path); p.add_argument("--variant",choices=["all",*variants()],default="all")
    a=p.parse_args(); b={t:Benchmark(a.data,t) for t in ("binary","multi")}
    out=a.out.resolve()
    if out==b["binary"].root or b["binary"].root in out.parents: raise ValueError("Output inside benchmark")
    out.mkdir(parents=True,exist_ok=False); summaries=[]; cross=[]
    for name,c in variants().items():
        if a.variant not in ("all",name): continue
        encoder=KnightEncoder(c); hashes={}
        for split in ("train","validation","test"):
            ids=sorted({r["sequence_id"] for x in b.values() for r in x.rows[split]})
            seqs=b["binary"].seqs; rows=[]
            for sid in ids:
                im,g=encoder.encode_with_stats(seqs[sid]); native=h(np.asarray(im)); resized=h(np.asarray(im.resize((224,224),2))); im.close()
                rows.append(dict(sequence_id=sid,clean_sha=hashlib.sha256(clean(seqs[sid]).encode()).hexdigest(),native_sha=native,resized_sha=resized,**g))
            d=out/name/split; d.mkdir(parents=True); write_rows(d/"per_sequence.tsv",rows)
            def maps(rr):
                out={}
                for k in ("native_sha","resized_sha"):
                    dd=collections.defaultdict(set)
                    for r in rr: dd[r[k]].add(r["clean_sha"])
                    out[k]=dd
                return out
            hashes[split]=maps(rows)
            bins=[("all",rows)]+[(label,[r for r in rows if lo<=r["length"]<=hi]) for lo,hi,label in [(0,100,"<=100"),(101,250,"101-250"),(251,500,"251-500"),(501,1000,"501-1000"),(1001,10**12,">1000")]]
            for label,rr in bins:
                if not rr: continue
                summaries.append(dict(variant=name,split=split,length_bin=label,n=len(rr),mean_resets=float(np.mean([r["resets"] for r in rr])),
                  any_reset_fraction=float(np.mean([r["resets"]>0 for r in rr])),mean_reset_fraction=float(np.mean([r["reset_fraction"] for r in rr])),
                  mean_center_revisit=float(np.mean([r["center_revisit"] for r in rr])),
                  mean_pixel_overdraw=float(np.mean([r["pixel_overdraw"] for r in rr])),
                  mean_occupied_pixels=float(np.mean([r["occupied_pixels"] for r in rr])),
                  **{k+"_pairs_distinct_clean":sum(len(v)*(len(v)-1)//2 for v in cc.values()) for k,cc in maps(rr).items()}))
        import itertools
        for a1,a2 in itertools.combinations(hashes,2):
            for k in ("native_sha","resized_sha"):
                x,y=hashes[a1][k],hashes[a2][k]
                cross.append(dict(variant=name,stage=k,split_a=a1,split_b=a2,collision_pairs=sum(len(x[h])*len(y[h]) for h in x.keys()&y.keys())))
    write_rows(out/"geometry.tsv",summaries); write_rows(out/"cross_split_collisions.tsv",cross)
    for x in b.values(): x.check()
    dump(out/"receipt.json",{str(f.relative_to(out)):sha(f) for f in sorted(out.rglob("*")) if f.is_file()})
if __name__=="__main__": main()
