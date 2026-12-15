#!/usr/bin/env python3
"""E6: fixed-checkpoint dropout-only uncertainty, separate validation and test."""
import argparse, csv, hashlib, json, math, pathlib, subprocess, sys, time
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
P=pathlib.Path
ROOT=P(__file__).resolve().parent.parent
FROZEN=ROOT/'e1_run_v3/frozen'; CACHE=ROOT/'e3_cache_v1'; RUN=ROOT/'e3_run_v1/train/binary_knight_ordinary_42'
E3=ROOT/'ProteoKnight_E3'; CK='29a0a2997dae78b4f3a686b5f1a9a045c41e7f70c0ef90f3eebc65cd6e02bacf'
CONFIG='c8154d491359f560a60b0e6b6cd1eb949a7b669ff58098acbc1e1775e369cdd2'
COMPLETE='370b869764e27e37cf99caef35db394c7c914e16f69f884851a63ff8927e0e41'
META={'validation':'0ce3bc53d6c742d7b882fdfb9a941b18a833923b9416a0351c33440b4666112f','test':'c0c15d6e3cf76225705668e7d21e7a6398118f88b5ba71cf6ee9daf08200fbd5'}
SEEDS={'pilot':60201,'validation':60202,'test':60203}; T=100; BATCH=32; BINS=15; TARGET=.90
NAMES=['non_pvp','pvp']; EXPECTED={'validation':12297,'test':12284}
def sha(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def read(p): return json.loads(P(p).read_text())
def dump(p,d): P(p).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def tsv(p,rr):
    with open(p,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]),delimiter='\t'); w.writeheader(); w.writerows(rr)
def rows(p):
    with open(p,newline='') as f: return list(csv.DictReader(f,delimiter='\t'))
def hashes(d): return {str(p.relative_to(d)):sha(p) for p in sorted(d.rglob('*')) if p.is_file()}
def verify(d,hh): require(hashes(d)==hh,f'Changed/missing/extra files in {d}')
def plan(): return dict(script_sha256=sha(__file__),checkpoint_sha256=CK,config_sha256=CONFIG,cache_metadata_sha256=META,seed=SEEDS,draws=T,batch=BATCH,workers=4,precision='BF16 autocast; FP32 softmax; FP64 aggregation',dropout=.2,threshold_target_validation_coverage=TARGET,ece_bins=BINS,variance_ddof=0,entropy_units='nats',stability_criteria={'mean_abs_delta_pvp':.01,'prediction_agreement_min':.99,'ece_abs_delta':.01},threshold_rule='kth highest confidence, k=ceil(0.90*N); include ties; separately for deterministic and MCD',scope='E3 original binary Knight seed42, no training or test-based selection')
def load(split,stage):
    import torch, torchvision
    sys.path.insert(0,str(E3)); import e3; from model import make_model
    require(torch.__version__=='2.10.0+cu128' and torchvision.__version__=='0.25.0+cu128','Expected E3/E5 torch/torchvision versions; do not upgrade blindly')
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),'CUDA BF16 unavailable')
    e3.check(FROZEN)
    cfg=read(RUN/'config.json'); require(sha(RUN/'config.json')==CONFIG and sha(RUN/'complete.json')==COMPLETE and sha(RUN/'best.pt')==CK,'E3 checkpoint/config/receipt mismatch')
    require(cfg['code']=={**e3.filemeta(),'model.py':sha(E3/'model.py')},'E3 source mismatch')
    require(sha(ROOT/'ProteoKnight-main/Dataset_Creation/SequenceEncoder.py')==e3.SOURCE_SHA,'Original encoder mismatch')
    lock=ROOT/'E3_locked_models_v1.sha256'; require(any(line.split()==[CK,str((RUN/'best.pt').relative_to(ROOT))] for line in lock.read_text().splitlines()),'E3 model lock mismatch')
    folder=CACHE/split; require(sha(folder/'complete.json')==META[split],'E3 cache metadata mismatch')
    d=e3.cachecheck(CACHE,split,FROZEN)
    for name in ['ids.json','knight.npy']:
        require(sha(d/name)==read(d/'complete.json')['files'][name],f'Cache hash mismatch: {name}')
    arr=np.load(d/'knight.npy',mmap_mode='r'); require(arr.dtype==np.uint8 and arr.shape==(len(read(d/'ids.json')),224,224,3),'Cache shape/dtype mismatch'); del arr
    ds,rr=e3.data(FROZEN,CACHE,'binary',split,'knight'); require(len(rr)==EXPECTED[split],'Unexpected split size')
    device=e3.setup(SEEDS[stage],'cuda'); m=make_model('knight',2,pretrained=False).to(device)
    ck=torch.load(RUN/'best.pt',map_location=device,weights_only=True); require(ck['config']==cfg,'Embedded config mismatch'); m.load_state_dict(ck['state'],strict=True)
    hist=rows(RUN/'history.tsv'); best=max(hist,key=lambda r:float(r['val_macro_f1'])); require(int(best['epoch'])==ck['epoch'] and float(best['val_macro_f1'])==read(RUN/'complete.json')['best_validation_macro_f1'],'Checkpoint epoch mismatch')
    m.eval(); drops=[(n,x) for n,x in m.named_modules() if isinstance(x,torch.nn.modules.dropout._DropoutNd)]
    require(len(drops)==1 and drops[0][0]=='dropout' and type(drops[0][1])==torch.nn.Dropout and drops[0][1].p==.2 and not m.aux_logits and not m.transform_input,'Unexpected model/dropout structure')
    bn=[(n,x) for n,x in m.named_modules() if isinstance(x,torch.nn.modules.batchnorm._BatchNorm)]
    require(len(bn)>0 and all(x.track_running_stats for _,x in bn),'Missing BatchNorm running buffers')
    info=dict(torch=torch.__version__,torchvision=torchvision.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),epoch=ck['epoch'],parameters=sum(x.numel() for x in m.parameters()),dropout=[dict(name=n,p=x.p) for n,x in drops],batchnorm_count=len(bn),checkpoint_sha256=CK,cache_sha256=read(d/'complete.json')['files']['knight.npy'])
    return e3,device,m,drops,bn,ds,rr,info

def state_digest(m):
    h=hashlib.sha256()
    for n,x in m.state_dict().items(): h.update(n.encode()); h.update(x.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def bn_digest(bn):
    h=hashlib.sha256()
    for n,x in bn:
        h.update(n.encode())
        for a in (x.running_mean,x.running_var,x.num_batches_tracked): h.update(a.detach().cpu().numpy().tobytes())
    return h.hexdigest()
def mode(m,drops,bn,stochastic):
    m.eval()
    if stochastic:
        for _,x in drops: x.train(True)
    active={n for n,x in m.named_modules() if x.training}
    require(active==({n for n,_ in drops} if stochastic else set()) and all(not x.training for _,x in bn),'Non-dropout training mode')
def infer(stage,d):
    import torch
    split='test' if stage=='test' else 'validation'; e3,device,m,drops,bn,ds,rr,info=load(split,stage)
    if stage=='pilot':
        take=np.random.default_rng(SEEDS[stage]).choice(len(rr),128,replace=False); take.sort(); ds.indices=ds.indices[take]; ds.y=ds.y[take]; rr=[rr[i] for i in take]
    dl=e3.loader(ds,BATCH,False,SEEDS[stage],4)
    before=state_digest(m); bnb=bn_digest(bn); ys=[]; det=[]; draws=[]; start=time.perf_counter(); torch.cuda.reset_peak_memory_stats(); first=True
    with torch.inference_mode():
        for i,(x,y) in enumerate(dl,1):
            x=x.to(device,non_blocking=True)
            mode(m,drops,bn,False)
            with torch.autocast('cuda',dtype=torch.bfloat16): z=m(x)
            p=z.float().softmax(1)
            if first:
                with torch.autocast('cuda',dtype=torch.bfloat16): z2=m(x)
                require(torch.equal(p,z2.float().softmax(1)),'Deterministic repeat differs')
            mode(m,drops,bn,True)
            with torch.autocast('cuda',dtype=torch.bfloat16): zs=torch.stack([m(x) for _ in range(T)],dim=1)
            pp=zs.float().softmax(-1)
            if first: require(bool((pp.std(dim=1)>0).any()),'Dropout produced no variation'); first=False
            det.append(p.cpu().numpy()); draws.append(pp.cpu().numpy()); ys.append(y.numpy())
            if i%25==0 or i==len(dl): print(stage,i,'/',len(dl),'batches; seconds',round(time.perf_counter()-start,1),flush=True)
    torch.cuda.synchronize(); duration=time.perf_counter()-start; mode(m,drops,bn,False)
    require(before==state_digest(m) and bnb==bn_digest(bn),'Model state or BN buffers changed')
    y=np.concatenate(ys); p=np.concatenate(det); mc=np.concatenate(draws)
    require(np.array_equal(y,ds.y) and mc.shape==(len(rr),T,2),'Prediction order/shape mismatch')
    for a in [p,mc]: require(np.isfinite(a).all() and (a>=0).all() and (a<=1).all() and np.allclose(a.sum(-1),1,atol=1e-6),'Invalid probabilities')
    np.save(d/'mcd_draws.npy',mc,allow_pickle=False); np.save(d/'deterministic.npy',p,allow_pickle=False); tsv(d/'manifest.tsv',rr)
    info.update(records=len(rr),draws=T,seed=SEEDS[stage],seconds=duration,peak_allocated_bytes=torch.cuda.max_memory_allocated(),state_sha256_before=before,state_sha256_after=state_digest(m),bn_sha256_before=bnb,bn_sha256_after=bn_digest(bn),deterministic_repeat_pass=True,stochastic_variation_pass=True)
    dump(d/'inference.json',info); e3.check(FROZEN); require(sha(RUN/'best.pt')==CK,'Checkpoint changed')
    return rr,y,p,mc

def entropy(p):
    p=np.asarray(p,dtype=np.float64); return -np.sum(p*np.log(np.clip(p,1e-300,1)),axis=-1)
def summary(mc):
    a=mc.astype(np.float64); p=a.mean(1); v=a.var(1,ddof=0); h=entropy(p); eh=entropy(a).mean(1)
    return p,v,h,eh,h-eh

def reliability(y,p):
    c=p.max(1); correct=p.argmax(1)==y; idx=np.minimum((c*BINS).astype(int),BINS-1); rr=[]; ece=0.
    for b in range(BINS):
        mask=idx==b; n=int(mask.sum()); conf=float(c[mask].mean()) if n else None; acc=float(correct[mask].mean()) if n else None
        if n: ece+=n/len(y)*abs(acc-conf)
        rr.append(dict(bin=b,lower=b/BINS,upper=(b+1)/BINS,count=n,mean_confidence=conf,accuracy=acc))
    return float(ece),rr

def rc(err,u):
    order=np.argsort(u,kind='stable'); s=u[order]; e=err[order]; ends=np.r_[np.flatnonzero(s[:-1]!=s[1:])+1,len(s)]; cov=ends/len(s); risk=np.cumsum(e)[ends-1]/ends
    aurc=float(np.dot(np.diff(np.r_[0,cov]),risk)); return cov,risk,aurc

def errors(err,u):
    cov,risk,aurc=rc(err,u); return dict(error_prevalence=float(err.mean()),auroc=float(roc_auc_score(err,u)) if len(np.unique(err))==2 else None,auprc=float(average_precision_score(err,u)) if len(np.unique(err))==2 else None,aurc=aurc),cov,risk

def threshold(c): return float(np.sort(c)[-math.ceil(TARGET*len(c))])
def selective(y,p,t):
    keep=p.max(1)>=t; ok=p.argmax(1)==y
    return dict(threshold=t,coverage=float(keep.mean()),retained=int(keep.sum()),rejected=int((~keep).sum()),retained_accuracy=float(ok[keep].mean()) if keep.any() else None,rejected_error_rate=float((~ok[~keep]).mean()) if (~keep).any() else None,retained_errors=int((~ok[keep]).sum()),rejected_errors=int((~ok[~keep]).sum()))

def analysis(d,rr,y,det,mc,thresholds=None,stability=False):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    det=det.astype(np.float64); p,v,h,eh,mi=summary(mc); pp={'deterministic':det,'mcd':p}; met={}; rel=[]; curves=[]; errrows=[]; fixederr=det.argmax(1)!=y
    if thresholds is None: thresholds={k:threshold(q.max(1)) for k,q in pp.items()}
    for k,q in pp.items():
        ece,r=reliability(y,q); rel.extend([dict(method=k,**a) for a in r]); met[k]=dict(accuracy=float((q.argmax(1)==y).mean()),macro_f1=float(f1_score(y,q.argmax(1),average='macro')),ece=ece,brier=float(np.mean((q[:,1]-y)**2)),nll=float(-np.log(np.clip(q[np.arange(len(y)),y],1e-15,1)).mean()),mean_confidence=float(q.max(1).mean()),selective=selective(y,q,thresholds[k]))
    scores={'deterministic_confidence':('deterministic',1-det.max(1)),'mcd_confidence':('mcd',1-p.max(1)),'mcd_entropy':('mcd',h),'mcd_variance':('mcd',v[:,1])}
    for name,(k,u) in scores.items():
        for target,err in [('own_prediction',pp[k].argmax(1)!=y),('fixed_deterministic_prediction',fixederr)]:
            a,c,r=errors(err,u); errrows.append(dict(score=name,target=target,**a,mean_correct=float(u[~err].mean()) if (~err).any() else None,mean_error=float(u[err].mean()) if err.any() else None))
            if target=='own_prediction': curves.extend(dict(score=name,coverage=float(x),risk=float(z)) for x,z in zip(c,r))
    dump(d/'metrics.json',met); tsv(d/'reliability.tsv',rel); tsv(d/'error_detection.tsv',errrows); tsv(d/'risk_coverage.tsv',curves)
    tsv(d/'predictions.tsv',[dict(**r,true_index=int(y[i]),det_p_non_pvp=float(det[i,0]),det_p_pvp=float(det[i,1]),det_prediction=NAMES[det[i].argmax()],det_confidence=float(det[i].max()),det_low_confidence=int(det[i].max()<thresholds['deterministic']),mcd_p_non_pvp=float(p[i,0]),mcd_p_pvp=float(p[i,1]),mcd_prediction=NAMES[p[i].argmax()],mcd_confidence=float(p[i].max()),mcd_low_confidence=int(p[i].max()<thresholds['mcd']),variance_non_pvp=float(v[i,0]),variance_pvp=float(v[i,1]),mean_class_variance=float(v[i].mean()),predictive_entropy=float(h[i]),expected_entropy=float(eh[i]),mutual_information=float(mi[i])) for i,r in enumerate(rr)])
    fig,ax=plt.subplots(figsize=(6,5)); ax.plot([0,1],[0,1],'--',color='gray',label='Perfect calibration')
    for k in pp:
        r=[a for a in rel if a['method']==k and a['count']]; ax.plot([a['mean_confidence'] for a in r],[a['accuracy'] for a in r],'o-',label=f'{k} (ECE={met[k]["ece"]:.3f})')
    ax.set(xlabel='Mean confidence',ylabel='Empirical accuracy',xlim=(0,1),ylim=(0,1)); ax.legend(); fig.tight_layout(); fig.savefig(d/'reliability.png',dpi=240); plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,5))
    for k in scores:
        r=[a for a in curves if a['score']==k]; ax.step([0]+[a['coverage'] for a in r],[r[0]['risk']]+[a['risk'] for a in r],where='pre',label=k)
    ax.set(xlabel='Coverage (fraction retained)',ylabel='Risk (error fraction among retained)',xlim=(0,1),ylim=(0,1)); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(d/'risk_coverage.png',dpi=240); plt.close(fig)
    if stability:
        p50,v50,h50,_,_=summary(mc[:,:50]); ec50,_=reliability(y,p50); ec100=met['mcd']['ece']; dp=np.abs(p50[:,1]-p[:,1]); agreement=float(np.mean(p50.argmax(1)==p.argmax(1)))
        st=dict(mean_abs_delta_pvp=float(dp.mean()),p95_abs_delta_pvp=float(np.quantile(dp,.95)),max_abs_delta_pvp=float(dp.max()),prediction_agreement=agreement,mean_abs_delta_variance=float(np.abs(v50-v).mean()),mean_abs_delta_entropy=float(np.abs(h50-h).mean()),ece_50=ec50,ece_100=ec100,ece_abs_delta=abs(ec50-ec100),accuracy_50=float((p50.argmax(1)==y).mean()),accuracy_100=met['mcd']['accuracy'],threshold_50=threshold(p50.max(1)),threshold_100=thresholds['mcd'])
        st['heuristic_pass']=bool(dp.mean()<=.01 and agreement>=.99 and abs(ec50-ec100)<=.01); dump(d/'stability.json',st)
        tsv(d/'stability_per_record.tsv',[dict(row=i,sequence_id=r['sequence_id'],p_pvp_50=float(p50[i,1]),p_pvp_100=float(p[i,1]),variance_50=float(v50[i,1]),variance_100=float(v[i,1]),entropy_50=float(h50[i]),entropy_100=float(h[i])) for i,r in enumerate(rr)])
    return thresholds

def main():
    p=argparse.ArgumentParser(); p.add_argument('stage',choices=['preflight','pilot','validation','lock','test','summarize']); p.add_argument('--out',default='e6_run_v1'); a=p.parse_args(); out=P(a.out).resolve(); require(out!=ROOT and ROOT in out.parents and FROZEN not in out.parents and out!=FROZEN and out.parent==ROOT and out.name.startswith('e6_run_'),'Use new e6_run_* directory directly in project root')
    if a.stage=='preflight':
        out.mkdir(exist_ok=False); dump(out/'plan.json',plan()); d=out/'preflight'; d.mkdir(); *_,info=load('validation','pilot'); dump(d/'report.json',info); (d/'pip_freeze.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True)); (d/'nvidia_smi.txt').write_text(subprocess.check_output(['nvidia-smi'],text=True)); dump(d/'complete.json',{'plan_sha256':sha(out/'plan.json')}); print('Preflight PASS'); return
    require(read(out/'plan.json')==plan(),'Plan or code changed; new output required'); require(read(out/'preflight/complete.json')['plan_sha256']==sha(out/'plan.json'),'Preflight incomplete')
    if a.stage in ['pilot','validation','test']:
        if a.stage=='validation': verify(out/'pilot',read(out/'pilot_receipt.json'))
        thresholds=None
        if a.stage=='test':
            lock=read(out/'threshold_lock.json'); require(lock['plan_sha256']==sha(out/'plan.json'),'Plan mismatch'); verify(out/'validation',lock['validation_files']); thresholds=lock['thresholds']; require(thresholds==read(out/'validation/thresholds.json'),'Threshold mismatch')
        d=out/a.stage; d.mkdir(exist_ok=False); rr,y,det,mc=infer(a.stage,d); th=analysis(d,rr,y,det,mc,thresholds,stability=a.stage=='validation'); dump(d/'thresholds.json',th)
        if a.stage=='test':
            ref=ROOT/'e3_run_v1/test/binary_knight_ordinary_42/predictions.tsv'; require(sha(ref)=='00a8be036a8acef5cabf11e41362726ce222b689146bea4f368e0ca1a5b2fa05','E3 reference predictions changed'); r=rows(ref); require(len(r)==len(rr) and all(all(a[k]==b[k] for k in b) for a,b in zip(r,rr)),'E3 reference order mismatch'); rp=np.array([[float(a['p_non_pvp']),float(a['p_pvp'])] for a in r]); delta=np.abs(rp-det); agree=float((rp.argmax(1)==det.argmax(1)).mean()); dump(d/'e3_reproduction.json',dict(mean_abs_probability_delta=float(delta.mean()),max_abs_probability_delta=float(delta.max()),prediction_agreement=agree,exact_probability_match=bool(np.array_equal(rp,det)),heuristic_pass=bool(delta.mean()<=.001 and agree>=.999))); require(delta.mean()<=.001 and agree>=.999,'Deterministic E3 reproduction mismatch; investigate, do not summarize')
        dump(out/f'{a.stage}_receipt.json',hashes(d)); print(a.stage,'PASS'); return
    if a.stage=='lock':
        verify(out/'validation',read(out/'validation_receipt.json')); require(not (out/'test').exists(),'Test directory exists before lock'); require(not (out/'threshold_lock.json').exists(),'Threshold lock already exists'); dump(out/'threshold_lock.json',dict(plan_sha256=sha(out/'plan.json'),validation_files=hashes(out/'validation'),thresholds=read(out/'validation/thresholds.json'),stability=read(out/'validation/stability.json'))); print('Thresholds locked:',read(out/'validation/thresholds.json')); return
    lock=read(out/'threshold_lock.json'); require(lock['plan_sha256']==sha(out/'plan.json'),'Lock mismatch'); verify(out/'validation',lock['validation_files']); verify(out/'test',read(out/'test_receipt.json')); require(read(out/'test/thresholds.json')==lock['thresholds'],'Test thresholds changed'); d=out/'summary'; d.mkdir(exist_ok=False)
    rr=[]; ee=[]
    for split in ['validation','test']:
        for k,v in read(out/split/'metrics.json').items(): rr.append(dict(split=split,method=k,**{a:b for a,b in v.items() if a!='selective'},**v['selective']))
        ee.extend(dict(split=split,**r) for r in rows(out/split/'error_detection.tsv'))
    tsv(d/'comparison.tsv',rr); tsv(d/'error_detection.tsv',ee); dump(d/'complete.json',dict(plan_sha256=sha(out/'plan.json'),lock_sha256=sha(out/'threshold_lock.json'),test_receipt_sha256=sha(out/'test_receipt.json'))); print('Summary PASS')
if __name__=='__main__': main()
