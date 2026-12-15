"""Command line interface for maintained, fresh workflows."""
import argparse
from pathlib import Path
from dataclasses import asdict
from .encoding import KnightEncoder, variants
from .data import fasta, Benchmark, write_rows, load, verify_frozen, dump

def main(argv=None):
    p=argparse.ArgumentParser(prog="proteoknight",description="Protein encoding and reproducible classification")
    sub=p.add_subparsers(dest="cmd",required=True)
    q=sub.add_parser("encode"); q.add_argument("--input",required=True); q.add_argument("--out",required=True); q.add_argument("--variant",choices=variants(),default="original"); q.add_argument("--size",type=int); q.add_argument("--geometry",action="store_true")
    q=sub.add_parser("verify-data"); q.add_argument("--data",default="e1_run_v3/frozen")
    def data(q):
        q.add_argument("--data",default="e1_run_v3/frozen"); q.add_argument("--task",choices=["binary","multi"],default="binary"); q.add_argument("--custom-data",action="store_true")
    def runtime(q,default="cuda"):
        q.add_argument("--device",choices=["cpu","cuda"],default=default); q.add_argument("--workers",type=int,default=4); q.add_argument("--cache")
    q=sub.add_parser("train"); data(q); runtime(q); q.add_argument("--out",required=True)
    q.add_argument("--architecture",choices=["googlenet","efficientnet_v2_s","onehot"],default="googlenet")
    q.add_argument("--variant",choices=variants(),default="original"); q.add_argument("--random-init",action="store_true")
    q.add_argument("--weighted",action="store_true"); q.add_argument("--seed",type=int,default=42); q.add_argument("--epochs",type=int,default=25); q.add_argument("--batch",type=int,default=32); q.add_argument("--lr",type=float,default=1e-4)
    q=sub.add_parser("lock"); q.add_argument("--run",required=True)
    q=sub.add_parser("evaluate"); data(q); runtime(q); q.add_argument("--run",required=True); q.add_argument("--out",required=True)
    q=sub.add_parser("predict"); q.add_argument("--run",required=True); q.add_argument("--input",required=True); q.add_argument("--out",required=True); q.add_argument("--device",choices=["cpu","cuda"],default="cpu"); q.add_argument("--batch",type=int,default=32)
    q=sub.add_parser("uncertainty"); q.add_argument("stage",choices=["validation","lock","test"]); data(q); runtime(q); q.add_argument("--run",required=True); q.add_argument("--out",required=True); q.add_argument("--passes",type=int,default=100)
    a=p.parse_args(argv)
    if a.cmd=="encode":
        records=fasta(a.input); enc=KnightEncoder(variants()[a.variant]); out=Path(a.out); out.mkdir(parents=True,exist_ok=False); rows=[]
        for i,(k,s) in enumerate(records.items(),1):
            if a.geometry: im,g=enc.encode_with_stats(s)
            else: im=enc.encode(s); g={}
            if a.size:
                from PIL import Image
                im=im.resize((a.size,a.size),Image.Resampling.BILINEAR)
            name=f"{i:06d}.png"; im.save(out/name); im.close(); rows.append(dict(id=k,image=name,**g))
        write_rows(out/"manifest.tsv",rows); dump(out/"encoder.json",asdict(enc.config)); print(f"Encoded {len(rows)} proteins"); return
    if a.cmd=="verify-data": verify_frozen(a.data); return
    from . import training as t
    if a.cmd=="lock": t.lock(a.run); return
    if a.cmd=="predict": t.predict_fasta(a.run,fasta(a.input),a.out,a.device,a.batch); return
    b=Benchmark(a.data,a.task,a.custom_data)
    if a.cmd=="train":
        c=t.configuration(task=a.task,architecture=a.architecture,variant=a.variant,pretrained=not a.random_init and a.architecture!="onehot",weighted=a.weighted,seed=a.seed,epochs=a.epochs,batch=a.batch,workers=a.workers,device=a.device,lr=a.lr)
        t.train(b,a.out,c,a.cache)
    elif a.cmd=="evaluate": t.evaluate(b,a.run,a.out,a.device,a.cache,a.workers)
    else:
        from .uncertainty import run_stage
        run_stage(b,a.run,a.out,a.stage,a.passes,a.device,a.cache,a.workers)

if __name__=="__main__": main()
