"""Fresh MCD validation/test pipeline. Original hash-pinned E6 remains untouched."""
from pathlib import Path
import hashlib
import numpy as np
import torch
from torch import nn
from .data import dump, load, sha, write_rows
from .features import loader, forward
from .training import restore, make_dataset, set_seed, autocast, fresh_output, check_lock, safe_cache, environment
from .metrics import mc_summary, reliability, error_scores, cutoff, selective, classification

def digest(model):
    h=hashlib.sha256()
    for name,value in model.state_dict().items():
        h.update(name.encode()); h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def stochastic(model,enabled):
    model.eval()
    drops=[m for m in model.modules() if isinstance(m,nn.Dropout)]
    if not drops: raise ValueError("No supported dropout module")
    for d in drops: d.train(enabled)
    if any(m.training for m in model.modules() if isinstance(m,nn.modules.batchnorm._BatchNorm)):
        raise RuntimeError("BatchNorm must remain frozen")
    return drops

def infer_draws(model,dl,dev,draws):
    if draws<2: raise ValueError("At least two passes required")
    initial=digest(model); ys=[]; ds=[]; ms=[]
    with torch.inference_mode():
        for x,y in dl:
            stochastic(model,False)
            with autocast(dev): det=forward(model,x,dev).float().softmax(1)
            ds.append(det.cpu().numpy()); ys.append(y.numpy())
            stochastic(model,True)
            samples=[]
            for _ in range(draws):
                with autocast(dev): z=forward(model,x,dev)
                samples.append(z.float().softmax(1).cpu().numpy())
            ms.append(np.stack(samples,axis=1))
    stochastic(model,False)
    if digest(model)!=initial: raise RuntimeError("Model state changed during inference")
    return np.concatenate(ys),np.concatenate(ds),np.concatenate(ms)

def analyse(out,rows,y,det,mc,labels,thresholds=None):
    p,v,h,eh,mi=mc_summary(mc)
    if thresholds is None: thresholds={"deterministic":cutoff(det),"mcd":cutoff(p)}
    np.save(out/"deterministic.npy",det,allow_pickle=False); np.save(out/"mcd_draws.npy",mc,allow_pickle=False)
    rr=[]; metrics={}; errors=[]; curves=[]
    for name,q in (("deterministic",det),("mcd",p)):
        ece,rel=reliability(y,q)
        metrics[name]={**classification(y,q,labels),"ece":ece,"mean_confidence":float(q.max(1).mean()),
            "nll":float(-np.log(np.clip(q[np.arange(len(y)),y],1e-15,1)).mean()),
            "brier":float(np.mean((q[:,1]-y)**2)) if len(labels)==2 else float(np.mean(np.sum((q-np.eye(len(labels))[y])**2,axis=1))),
            "selective":selective(y,q,thresholds[name])}
        rr.extend(dict(method=name,**r) for r in rel)
    scores=[("deterministic_confidence",det,1-det.max(1)),("mcd_confidence",p,1-p.max(1)),
            ("mcd_entropy",p,h),("mcd_variance",p,v[:,1] if len(labels)==2 else v.mean(1))]
    for name,q,u in scores:
        for target,err in (("own",q.argmax(1)!=y),("fixed_deterministic",det.argmax(1)!=y)):
            m,c,r=error_scores(err,u); errors.append(dict(score=name,target=target,**m))
            if target=="own": curves.extend(dict(score=name,coverage=float(a),risk=float(b)) for a,b in zip(c,r))
    dump(out/"metrics.json",metrics); dump(out/"thresholds.json",thresholds)
    write_rows(out/"reliability.tsv",rr); write_rows(out/"error_detection.tsv",errors); write_rows(out/"risk_coverage.tsv",curves)
    write_rows(out/"predictions.tsv",({**r,"true_index":int(y[i]),"det_prediction":labels[det[i].argmax()],
        "det_confidence":float(det[i].max()),"mcd_prediction":labels[p[i].argmax()],"mcd_confidence":float(p[i].max()),
        "mcd_low_confidence":int(p[i].max()<thresholds["mcd"]),
        "det_low_confidence":int(det[i].max()<thresholds["deterministic"]),
        **{f"det_p_{n}":float(det[i,j]) for j,n in enumerate(labels)},
        **{f"mcd_p_{n}":float(p[i,j]) for j,n in enumerate(labels)},
        **{f"variance_{n}":float(v[i,j]) for j,n in enumerate(labels)},
        "mean_class_variance":float(v[i].mean()),"predictive_entropy":float(h[i]),
        "expected_entropy":float(eh[i]),"mutual_information":float(mi[i])} for i,r in enumerate(rows)))
    return thresholds

def run_stage(b,run,out,stage,draws=100,device="cuda",cache=None,workers=4):
    safe_cache(cache,b); run=Path(run).resolve(); out=Path(out).resolve()
    if out==b.root or b.root in out.parents: raise ValueError("Output inside benchmark")
    model,c,dev,labels=restore(run,device,b)
    c={**c,"device":device,"workers":workers}
    if c["task"]!="binary" or c["architecture"]!="googlenet" or c["variant"]!="original":
        raise ValueError("E6-style workflow requires binary GoogLeNet with original Knight encoding")
    plan=dict(model_lock=check_lock(run),dataset=b.hashes,training_config=load(run/"config.json"),draws=draws,device=device,workers=workers,environment=environment())
    if stage=="validation":
        out.mkdir(parents=True,exist_ok=False); dump(out/"plan.json",plan)
        split=out/"validation"; split.mkdir(); set_seed(60202,device)
        y,det,mc=infer_draws(model,loader(make_dataset(b,"validation",c,cache),c),dev,draws)
        thresholds=analyse(split,b.rows["validation"],y,det,mc,labels)
        if draws>=100:
            p50=mc_summary(mc[:,:50])[0]; p100=mc_summary(mc[:,:100])[0]
            d=float(np.abs(p50[:,1]-p100[:,1]).mean()); a=float((p50.argmax(1)==p100.argmax(1)).mean())
            e=abs(reliability(y,p50)[0]-reliability(y,p100)[0])
            dump(split/"stability.json",dict(mean_abs_delta_pvp=d,prediction_agreement=a,ece_abs_delta=e,
                passed=d<=.01 and a>=.99 and e<=.01))
    elif stage=="lock":
        if load(out/"plan.json")!=plan or (out/"test").exists(): raise ValueError("Plan mismatch or test exists")
        if draws>=100 and not load(out/"validation/stability.json")["passed"]:
            raise ValueError("Validation stability failed; do not evaluate test under this protocol")
        dump(out/"threshold_lock.json",dict(plan=plan,thresholds=load(out/"validation/thresholds.json"),
            validation_files={p.name:sha(p) for p in sorted((out/"validation").iterdir())}))
    elif stage=="test":
        lk=load(out/"threshold_lock.json")
        if lk["plan"]!=plan or lk["validation_files"]!={p.name:sha(p) for p in sorted((out/"validation").iterdir())}:
            raise ValueError("Threshold lock mismatch")
        split=out/"test"; split.mkdir(); set_seed(60203,device)
        y,det,mc=infer_draws(model,loader(make_dataset(b,"test",c,cache),c),dev,draws)
        analyse(split,b.rows["test"],y,det,mc,labels,lk["thresholds"])
        dump(out/"test_receipt.json",dict(threshold_lock=sha(out/"threshold_lock.json"),test_files={p.name:sha(p) for p in sorted(split.iterdir())}))
    else: raise ValueError("Unknown stage")
    b.check()
