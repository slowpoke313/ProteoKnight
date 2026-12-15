"""Fresh training and locked evaluation. Does not overwrite archival runs."""
from dataclasses import asdict
from pathlib import Path
import random
import time
import platform
import sys
import numpy as np
import torch
from .data import Benchmark, LABELS, dump, load, sha, write_rows
from .encoding import EncoderConfig, variants
from .features import ProteinDataset, loader, forward
from .models import build_model
from .metrics import classification

def configuration(task="binary", architecture="googlenet", variant="original", pretrained=True,
                  weighted=False, seed=42, epochs=25, batch=32, workers=4, device="cuda", lr=1e-4):
    if task not in LABELS or architecture not in ("googlenet","efficientnet_v2_s","onehot"):
        raise ValueError("Unsupported task or architecture")
    if architecture=="onehot" and pretrained: raise ValueError("Use random init for onehot")
    if min(epochs,batch)<1 or workers<0 or lr<=0: raise ValueError("Invalid training settings")
    return dict(task=task,architecture=architecture,variant=variant,encoder=asdict(variants()[variant]),
        pretrained=pretrained,weighted=weighted,seed=seed,epochs=epochs,batch=batch,
        workers=workers,device=device,lr=lr,precision="bf16" if device=="cuda" else "fp32",
        selection="first maximum validation macro-F1")

def set_seed(seed,device):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if device=="cuda":
        if not torch.cuda.is_available(): raise RuntimeError("CUDA is unavailable")
        if not torch.cuda.is_bf16_supported(): raise RuntimeError("This workflow requires CUDA BF16")
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
    return torch.device(device)

def source_hashes():
    return {p.name:sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))}

def environment():
    import torchvision, PIL, sklearn
    return dict(python=sys.version,platform=platform.platform(),torch=str(torch.__version__),
                torchvision=str(torchvision.__version__),numpy=np.__version__,pillow=PIL.__version__,
                sklearn=sklearn.__version__,cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)

def autocast(device):
    return torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=device.type=="cuda")

def make_dataset(b,split,c,cache):
    rows=b.rows[split]; return ProteinDataset([b.seqs[r["sequence_id"]] for r in rows],
        [b.labels.index(r["label"]) for r in rows],c,cache)

def infer(model,dl,device):
    model.eval(); y=[]; p=[]
    with torch.inference_mode():
        for x,t in dl:
            with autocast(device): z=forward(model,x,device)
            y.append(t.numpy()); p.append(z.float().softmax(1).cpu().numpy())
    return np.concatenate(y),np.concatenate(p)

def fresh_output(path,benchmark=None):
    out=Path(path).resolve()
    if benchmark and (out==benchmark.root or benchmark.root in out.parents):
        raise ValueError("Output inside benchmark is forbidden")
    out.mkdir(parents=True,exist_ok=False)
    return out

def safe_cache(cache,benchmark):
    if cache:
        q=Path(cache).resolve()
        if q==benchmark.root or benchmark.root in q.parents: raise ValueError("Cache inside benchmark is forbidden")

def save_results(out,rows,y,p,labels):
    m=classification(y,p,labels); dump(out/"metrics.json",m)
    write_rows(out/"predictions.tsv",({**r,"true_index":int(y[i]),"prediction":labels[p[i].argmax()],
        **{f"p_{n}":float(p[i,j]) for j,n in enumerate(labels)}} for i,r in enumerate(rows)))
    write_rows(out/"per_class.tsv",m["per_class"])
    for name in ("raw","normalized"):
        np.savetxt(out/f"confusion_{name}.csv",m[f"confusion_{name}"],delimiter=",",
            header=",".join(labels),comments="",fmt="%d" if name=="raw" else "%.8f")
    return m

def train(benchmark,out,config,cache=None):
    b=benchmark; c=config; safe_cache(cache,b)
    if c["task"]!=b.task: raise ValueError("Task mismatch")
    device=set_seed(c["seed"],c["device"])
    tr=make_dataset(b,"train",c,cache); va=make_dataset(b,"validation",c,cache)
    counts=np.bincount(tr.ys,minlength=len(b.labels))
    if np.any(counts==0): raise ValueError("Every class must occur in training")
    out=fresh_output(out,b)
    dump(out/"config.json",c)
    dump(out/"provenance.json",dict(dataset=b.hashes,custom=b.custom,code=source_hashes(),environment=environment()))
    dl=loader(tr,c,True); vl=loader(va,c)
    model=build_model(c["architecture"],len(b.labels),c["pretrained"]).to(device)
    w=torch.tensor(len(tr)/(len(counts)*counts),dtype=torch.float32,device=device) if c["weighted"] else None
    loss_fn=torch.nn.CrossEntropyLoss(weight=w); opt=torch.optim.Adam(model.parameters(),lr=c["lr"])
    if device.type=="cuda": torch.cuda.reset_peak_memory_stats()
    history=[]; best=-1.; start=time.perf_counter()
    for epoch in range(1,c["epochs"]+1):
        model.train(); total=0.; denom=0.; correct=0; n=0; t=time.perf_counter()
        for x,y in dl:
            y=y.to(device); opt.zero_grad(set_to_none=True)
            with autocast(device): z=forward(model,x,device); loss=loss_fn(z,y)
            loss.backward(); opt.step()
            # CE weighted mean has sum of target weights as denominator.
            d=float(w[y].sum()) if w is not None else len(y)
            total+=float(loss.detach())*d; denom+=d; correct+=int((z.argmax(1)==y).sum()); n+=len(y)
        vy,vp=infer(model,vl,device); m=classification(vy,vp,b.labels)
        row=dict(epoch=epoch,train_loss=total/denom,train_accuracy=correct/n,
                 validation_accuracy=m["accuracy"],validation_macro_f1=m["macro_f1"],seconds=time.perf_counter()-t)
        history.append(row); print(row,flush=True)
        if m["macro_f1"]>best:
            best=m["macro_f1"]; best_epoch=epoch
            torch.save(dict(state=model.state_dict(),config=c,epoch=epoch,labels=b.labels),out/"best.pt")
            bestp=vp.copy(); besty=vy.copy()
    write_rows(out/"history.tsv",history)
    val=out/"validation"; val.mkdir(); save_results(val,b.rows["validation"],besty,bestp,b.labels)
    b.check()
    dump(out/"complete.json",dict(best_epoch=best_epoch,best_validation_macro_f1=best,seconds=time.perf_counter()-start,
        total_parameters=sum(x.numel() for x in model.parameters()),trainable_parameters=sum(x.numel() for x in model.parameters() if x.requires_grad),
        peak_cuda_bytes=torch.cuda.max_memory_allocated() if device.type=="cuda" else None))
    return out

LOCK_FILES=("config.json","provenance.json","complete.json","best.pt","history.tsv","validation/metrics.json","validation/predictions.tsv")
def lock(run):
    run=Path(run).resolve()
    dump(run/"model_lock.json",{n:sha(run/n) for n in LOCK_FILES})

def check_lock(run):
    run=Path(run).resolve()
    if load(run/"model_lock.json")!={n:sha(run/n) for n in LOCK_FILES}: raise ValueError("Model lock mismatch")
    return sha(run/"model_lock.json")

def restore(run,device,benchmark=None):
    run=Path(run).resolve(); check_lock(run)
    c=load(run/"config.json"); prov=load(run/"provenance.json")
    if prov["code"]!=source_hashes(): raise ValueError("Training package source changed")
    if benchmark and (benchmark.hashes!=prov["dataset"] or benchmark.task!=c["task"] or benchmark.custom!=prov["custom"]):
        raise ValueError("Dataset provenance mismatch")
    device=set_seed(c["seed"],device)
    ck=torch.load(run/"best.pt",map_location=device,weights_only=True)
    if ck["config"]!=c or ck["labels"]!=LABELS[c["task"]]: raise ValueError("Checkpoint configuration mismatch")
    model=build_model(c["architecture"],len(ck["labels"]),False).to(device)
    model.load_state_dict(ck["state"]); return model,c,device,ck["labels"]

def evaluate(benchmark,run,out,device="cuda",cache=None,workers=None):
    b=benchmark; safe_cache(cache,b)
    model,c,dev,labels=restore(run,device,b); c={**c,"device":device,"workers":c["workers"] if workers is None else workers}
    out=fresh_output(out,b)
    y,p=infer(model,loader(make_dataset(b,"test",c,cache),c),dev)
    save_results(out,b.rows["test"],y,p,labels); b.check()
    dump(out/"receipt.json",dict(model_lock=check_lock(run),dataset=b.hashes,environment=environment(),device=device,files={p.name:sha(p) for p in sorted(out.iterdir())}))
    return out

def predict_fasta(run,seqs,out,device="cpu",batch=32):
    model,c,dev,labels=restore(run,device); c={**c,"device":device,"batch":batch,"workers":0}
    ds=ProteinDataset(list(seqs.values()),[0]*len(seqs),c)
    _,p=infer(model,loader(ds,c),dev)
    write_rows(out,({"id":k,"prediction":labels[p[i].argmax()],"confidence":float(p[i].max()),
                    **{f"p_{n}":float(p[i,j]) for j,n in enumerate(labels)}} for i,k in enumerate(seqs)))
