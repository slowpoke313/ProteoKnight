#!/usr/bin/env python3
"""E3 controlled benchmark; preparation, training, and held-out evaluation separate."""
import argparse, collections, concurrent.futures, csv, hashlib, json, os, pathlib, random, subprocess, sys, time, tempfile
import numpy as np
from PIL import Image
from e2_encoders import AA, DEY, FIXED, fasta, load_knight, dey, SOURCE_SHA
P=pathlib.Path; HERE=P(__file__).resolve().parent
FROZEN_SHA='c2306b4fd243f2501e8af259d4cc0be8cc1fe1eff19a19511ab7b0d1ededf237'
LABELS={'binary':['non_pvp','pvp'],'multi':['baseplate','major_capsid','major_tail','minor_capsid','minor_tail','other','portal','tail_fiber']}
METHODS=['knight','fcgr','dey','dey_inferred','onehot','kmer']
SEEDS=[42,43,44]
def cpus(): return len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else (os.cpu_count() or 1)
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def dump(p,d): P(p).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def read(p): return json.loads(P(p).read_text())
def rows(p):
    with open(p,newline='') as f: return list(csv.DictReader(f,delimiter='\t'))
def tsv(p,rr):
    with open(p,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]),delimiter='\t'); w.writeheader(); w.writerows(rr)
def check(f):
    assert sha(f/'SHA256SUMS.json')==FROZEN_SHA,'Not the approved E1 v3 benchmark'
    subprocess.run([sys.executable,str(f/'pipeline.py'),'check','--frozen',str(f)],check=True)
def outside(p,f):
    p=P(p).resolve(); f=P(f).resolve()
    if p==f or f in p.parents: raise ValueError('Cannot write inside frozen data')
    return p
def clean(s):
    assert set(s)<=set(AA+'XBZJ'),set(s)-set(AA+'XBZJ')
    r=''.join(c for c in s if c in AA); assert r; return r
def manifest(f,task,split): return rows(f/'dataset'/f'{task}_{split}.tsv')
def ids_for(f,split): return sorted({r['sequence_id'] for task in LABELS for r in manifest(f,task,split)})
def filemeta(): return {p.name:sha(p) for p in [HERE/'e3.py',HERE/'e2_encoders.py',HERE/'fcgr.R']}
def encode_chunk(payload):
    start,ss,source,folder=payload; folder=P(folder); cls=load_knight(source)
    with tempfile.TemporaryDirectory(dir=folder) as td:
        td=P(td); (td/'seq.txt').write_text('\n'.join(ss)+'\n')
        subprocess.run(['Rscript','--vanilla',str(HERE/'fcgr.R'),str(td/'seq.txt'),str(td/'fc.bin')],check=True)
        fc=np.fromfile(td/'fc.bin',dtype='<f8').reshape(len(ss),64,64)
    assert np.array_equal(fc.sum((1,2)),[len(s) for s in ss]); assert fc.max()<65536
    arrays={m:np.load(folder/f'{m}.npy',mmap_mode='r+') for m in ['knight','fcgr','dey','dey_inferred']}
    for i,s in enumerate(ss,start):
        e=cls(seq=s); arrays['knight'][i]=np.asarray(e.image.resize((224,224),Image.Resampling.BILINEAR)); e.image.close()
        arrays['fcgr'][i]=fc[i-start].astype(np.uint16)
        for m,mapping in [('dey',DEY),('dey_inferred',FIXED)]:
            _,a,_=dey(s,mapping); arrays[m][i]=np.asarray(Image.fromarray(a).resize((224,224),Image.Resampling.BILINEAR))
    for a in arrays.values(): a.flush()
    return len(ss)
def prepare(a):
    f=P(a.frozen).resolve(); check(f); source=P(a.source).resolve(); assert sha(source)==SOURCE_SHA
    out=outside(a.cache,f); out.mkdir(parents=True,exist_ok=True); seqs=fasta(f/'dataset/sequences.fasta')
    for split in a.splits:
        folder=out/split; folder.mkdir(exist_ok=False); t=time.perf_counter(); ids=ids_for(f,split); ss=[clean(seqs[i]) for i in ids]
        dump(folder/'ids.json',ids); dump(folder/'sequence_audit.json',dict(unique=len(ids),changed=sum(seqs[i]!=s for i,s in zip(ids,ss)),removed_residues=sum(len(seqs[i])-len(s) for i,s in zip(ids,ss)),max_length=max(map(len,ss))))
        for m,shape,dtype in [('knight',(224,224,3),'uint8'),('fcgr',(64,64),'uint16'),('dey',(224,224),'uint8'),('dey_inferred',(224,224),'uint8')]:
            x=np.lib.format.open_memmap(folder/f'{m}.npy',mode='w+',dtype=dtype,shape=(len(ids),*shape)); del x
        n=cpus(); chunk=(len(ss)+n-1)//n; jobs=[(i,ss[i:i+chunk],str(source),str(folder)) for i in range(0,len(ss),chunk)]
        with concurrent.futures.ProcessPoolExecutor(max_workers=n) as pool:
            for j,count in enumerate(pool.map(encode_chunk,jobs),1): print(split,j,'/',len(jobs),count,flush=True)
        checks={p.name:sha(p) for p in folder.iterdir() if p.is_file()}
        dump(folder/'complete.json',dict(split=split,seconds=time.perf_counter()-t,frozen=FROZEN_SHA,source=SOURCE_SHA,code=filemeta(),files=checks)); print('Prepared',split,flush=True)
    check(f)
def cachecheck(cache,split,f,deep=False):
    d=cache/split; meta=read(d/'complete.json'); assert meta['frozen']==FROZEN_SHA and meta['source']==SOURCE_SHA and meta['code']==filemeta(); assert read(d/'ids.json')==ids_for(f,split)
    if deep:
        for name,digest in meta['files'].items(): assert sha(d/name)==digest,name
    return d

def kfeat(s):
    v=np.array([AA.index(c) for c in s]); a=np.bincount(v,minlength=20)/len(v); b=np.bincount(v[:-1]*20+v[1:],minlength=400)/max(1,len(v)-1); return np.r_[a,b].astype(np.float32)
def data(f,cache,task,split,method):
    import torch
    rr=manifest(f,task,split); d=cachecheck(cache,split,f); ids=read(d/'ids.json'); index={v:i for i,v in enumerate(ids)}; indices=np.array([index[r['sequence_id']] for r in rr]); y=np.array([LABELS[task].index(r['label']) for r in rr]);
    ss=None
    if method in ['onehot','kmer']:
        raw=fasta(f/'dataset/sequences.fasta'); ss=[clean(raw[i]) for i in ids]
    from model import Dataset
    return Dataset(method,d,indices,y,ss),rr

def loader(ds,batch,shuffle,seed,workers):
    import torch
    from model import collate
    return torch.utils.data.DataLoader(ds,batch_size=batch,shuffle=shuffle,generator=torch.Generator().manual_seed(seed),num_workers=workers,pin_memory=True,persistent_workers=workers>0,**({'prefetch_factor':1} if workers else {}),collate_fn=collate if ds.method=='onehot' else None)
def setup(seed,device):
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if device=='cuda':
        if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable; run GPU preflight')
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
    return torch.device(device)
def metrics(y,p,k):
    from sklearn.metrics import confusion_matrix,precision_recall_fscore_support,roc_auc_score,average_precision_score
    pred=p.argmax(1); cm=confusion_matrix(y,pred,labels=range(k)); pr,re,f,s=precision_recall_fscore_support(y,pred,labels=range(k),zero_division=0)
    result=dict(accuracy=float(np.mean(y==pred)),macro_f1=float(f.mean()),weighted_f1=float(np.dot(f,s)/s.sum()),micro_f1=float(np.mean(y==pred)),per_class=[dict(precision=float(pr[i]),recall=float(re[i]),f1=float(f[i]),support=int(s[i])) for i in range(k)],averages={})
    for av in ['macro','micro','weighted']:
        a,b,c,_=precision_recall_fscore_support(y,pred,labels=range(k),average=av,zero_division=0); result['averages'][av]=dict(precision=float(a),recall=float(b),f1=float(c))
    if k==2 and len(set(y))==2: result.update(pvp_precision=float(pr[1]),pvp_recall=float(re[1]),pvp_f1=float(f[1]),auroc=float(roc_auc_score(y,p[:,1])),auprc=float(average_precision_score(y,p[:,1])))
    return result,cm

def forward(model,x,device):
    if isinstance(x,(tuple,list)): return model(*(v.to(device,non_blocking=True) for v in x))
    return model(x.to(device,non_blocking=True))
def predict(model,dl,device):
    import torch
    model.eval(); yy=[]; pp=[]
    with torch.inference_mode():
        for x,y in dl:
            with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'): z=forward(model,x,device)
            pp.append(z.float().softmax(1).cpu().numpy()); yy.append(y.numpy())
    return np.concatenate(yy),np.concatenate(pp)
def save_predictions(out,rr,y,p,task):
    names=LABELS[task]; m,cm=metrics(y,p,len(names)); dump(out/'metrics.json',m)
    tsv(out/'predictions.tsv',[{**r,'true_index':int(y[i]),'prediction':names[p[i].argmax()],**{f'p_{n}':float(p[i,j]) for j,n in enumerate(names)}} for i,r in enumerate(rr)])
    tsv(out/'per_class.tsv',[dict(label=n,**v) for n,v in zip(names,m['per_class'])]); np.savetxt(out/'confusion_raw.csv',cm,fmt='%d',delimiter=',',header=','.join(names),comments=''); norm=cm/np.maximum(cm.sum(1,keepdims=True),1); np.savetxt(out/'confusion_normalized.csv',norm,fmt='%.8f',delimiter=',',header=','.join(names),comments='')
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    for matrix,kind in [(cm,'raw'),(norm,'normalized')]:
        fig,ax=plt.subplots(figsize=(8,7)); im=ax.imshow(matrix,cmap='Blues'); ax.set_xticks(range(len(names)),names,rotation=45,ha='right'); ax.set_yticks(range(len(names)),names); ax.set_xlabel('Predicted'); ax.set_ylabel('True'); fig.colorbar(im,ax=ax)
        for i in range(len(names)):
            for j in range(len(names)): ax.text(j,i,f'{matrix[i,j]:.2f}' if kind=='normalized' else str(matrix[i,j]),ha='center',va='center',fontsize=8,color='white' if matrix[i,j]>matrix.max()/2 else 'black')
        fig.tight_layout(); fig.savefig(out/f'confusion_{kind}.png',dpi=220); plt.close(fig)
    return m

def config(a):
    return dict(task=a.task,method=a.method,weighted=a.weighted,seed=a.seed,epochs=a.epochs,batch=a.batch,lr=1e-4,device=a.device,workers=a.workers,pilot=a.pilot,pretrained=a.method in ['knight','fcgr','dey','dey_inferred'],dropout=.2 if a.method!='kmer' else None,selection='validation_macro_f1',code={**filemeta(),'model.py':sha(HERE/'model.py')},frozen=FROZEN_SHA)
def train(a):
    import torch
    from model import make_model
    f=P(a.frozen).resolve(); check(f); cache=P(a.cache).resolve(); out=outside(a.out,f); out.mkdir(parents=True,exist_ok=False); cfg=config(a); dump(out/'config.json',cfg)
    if a.weighted and a.task!='multi': raise ValueError('Weighted loss for multi only')
    if not a.pilot and (a.epochs!=25 or a.batch!=32 or a.device!='cuda' or a.seed not in SEEDS): raise ValueError('Full protocol: 25 epochs, batch 32, CUDA, seed 42/43/44')
    device=setup(a.seed,a.device); t=time.perf_counter(); tr,_=data(f,cache,a.task,'train',a.method); va,vr=data(f,cache,a.task,'validation',a.method)
    if a.pilot:
        rng=np.random.default_rng(a.seed)
        for ds in (tr,va):
            take=np.concatenate([rng.choice(np.flatnonzero(ds.y==i),min(32,int((ds.y==i).sum())),replace=False) for i in range(len(LABELS[a.task]))]); ds.indices=ds.indices[take]; ds.y=ds.y[take]
        vr=[vr[i] for i in take]
    k=len(LABELS[a.task]); counts=np.bincount(tr.y,minlength=k); weights=len(tr.y)/(k*counts) if a.weighted else np.ones(k); dump(out/'class_weights.json',dict(labels=LABELS[a.task],counts=counts.tolist(),weights=weights.tolist()))
    if a.method=='kmer':
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        import joblib
        x=tr.features[tr.indices]; xv=va.features[va.indices]; scaler=StandardScaler().fit(x); x=scaler.transform(x); xv=scaler.transform(xv); best=-1; history=[]
        for c in [.01,.1,1,10]:
            clf=LogisticRegression(C=c,max_iter=1000,class_weight={i:weights[i] for i in range(k)},random_state=a.seed).fit(x,tr.y); p=clf.predict_proba(xv); m,_=metrics(va.y,p,k); history.append(dict(C=c,macro_f1=m['macro_f1'],iterations=int(clf.n_iter_.max())))
            if m['macro_f1']>best: best=m['macro_f1']; joblib.dump((scaler,clf),out/'best.joblib'); bestp=p
        tsv(out/'history.tsv',history); save_predictions(out,vr,va.y,bestp,a.task)
    else:
        model=make_model(a.method,k,pretrained=True).to(device); opt=torch.optim.Adam(model.parameters(),lr=cfg['lr']); loss=torch.nn.CrossEntropyLoss(weight=torch.tensor(weights,dtype=torch.float32,device=device)); tl=loader(tr,a.batch,True,a.seed,a.workers); vl=loader(va,a.batch,False,a.seed,a.workers); best=-1; history=[]
        if device.type=='cuda': torch.cuda.reset_peak_memory_stats()
        for epoch in range(1,a.epochs+1):
            et=time.perf_counter(); model.train(); total=0.; n=0
            for x,y in tl:
                y=y.to(device,non_blocking=True); opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'): z=forward(model,x,device); l=loss(z,y)
                if not torch.isfinite(l): raise RuntimeError('Nonfinite loss')
                l.backward(); opt.step(); total+=float(l.detach())*len(y); n+=len(y)
            y,p=predict(model,vl,device); m,_=metrics(y,p,k); row=dict(epoch=epoch,train_batch_weighted_loss=total/n,val_macro_f1=m['macro_f1'],val_accuracy=m['accuracy'],seconds=time.perf_counter()-et); history.append(row); tsv(out/'history.tsv',history); print(row,flush=True)
            if m['macro_f1']>best:
                best=m['macro_f1']; torch.save(dict(state=model.state_dict(),config=cfg,epoch=epoch),out/'best.pt'); bestp=p; besty=y
        save_predictions(out,vr,besty,bestp,a.task)
        dump(out/'model_info.json',dict(total_parameters=sum(x.numel() for x in model.parameters()),trainable_parameters=sum(x.numel() for x in model.parameters() if x.requires_grad),peak_cuda_bytes=torch.cuda.max_memory_allocated() if device.type=='cuda' else None,torch=torch.__version__,cuda=torch.version.cuda))
    check(f); dump(out/'complete.json',dict(seconds=time.perf_counter()-t,best_validation_macro_f1=best)); print('Finished training',out,flush=True)

def evaluate(a):
    import torch
    from model import make_model
    f=P(a.frozen).resolve(); check(f); run=P(a.run).resolve(); cfg=read(run/'config.json'); assert (run/'complete.json').exists() and not cfg['pilot']; assert cfg['code']=={**filemeta(),'model.py':sha(HERE/'model.py')}; assert cfg['frozen']==FROZEN_SHA
    out=outside(a.out,f); out.mkdir(parents=True,exist_ok=False); task=cfg['task']; method=cfg['method']; ds,rr=data(f,P(a.cache).resolve(),task,'test',method); device=setup(cfg['seed'],a.device)
    if method=='kmer':
        import joblib
        scaler,clf=joblib.load(run/'best.joblib'); p=clf.predict_proba(scaler.transform(ds.features[ds.indices])); y=ds.y
    else:
        m=make_model(method,len(LABELS[task]),pretrained=False).to(device); ck=torch.load(run/'best.pt',map_location=device,weights_only=True); m.load_state_dict(ck['state']); y,p=predict(m,loader(ds,cfg['batch'],False,cfg['seed'],a.workers),device)
    assert np.array_equal(y,ds.y); save_predictions(out,rr,y,p,task); dump(out/'config.json',cfg); dump(out/'checkpoint.json',dict(sha256=sha(run/('best.joblib' if method=='kmer' else 'best.pt')),validation=read(run/'complete.json'))); check(f); dump(out/'complete.json',dict(records=len(rr)))

def export(a):
    f=P(a.frozen).resolve(); check(f); out=outside(a.out,f); out.mkdir(parents=True,exist_ok=False); ss=fasta(f/'dataset/sequences.fasta')
    for task in LABELS:
        for split in a.splits:
            rr=manifest(f,task,split)
            with (out/f'{task}_{split}.csv').open('w',newline='') as fp:
                w=csv.writer(fp); w.writerow(['accession','label','sequence']); w.writerows((f'{i}_{r["sequence_id"]}',{'non_pvp':'non-PVP','pvp':'PVP'}.get(r['label'],r['label']),clean(ss[r['sequence_id']])) for i,r in enumerate(rr))
            tsv(out/f'{task}_{split}_mapping.tsv',[dict(export_id=f'{i}_{r["sequence_id"]}',**r) for i,r in enumerate(rr)])
    check(f)

def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='cmd',required=True)
    for cmd in ['prepare','train','evaluate','export','verify-cache']:
        q=sub.add_parser(cmd); q.add_argument('--frozen',default='e1_run_v3/frozen')
        if cmd!='export': q.add_argument('--cache',default='e3_cache_v1')
        if cmd in ['prepare','export','verify-cache']: q.add_argument('--splits',nargs='+',choices=['train','validation','test'],default=['train','validation'])
        if cmd=='prepare': q.add_argument('--source',default='ProteoKnight-main/Dataset_Creation/SequenceEncoder.py')
        if cmd in ['train','evaluate','export']: q.add_argument('--out',required=True)
        if cmd in ['train','evaluate']: q.add_argument('--device',choices=['cuda','cpu'],default='cuda'); q.add_argument('--workers',type=int,default=cpus())
        if cmd=='train':
            q.add_argument('--task',choices=LABELS,required=True); q.add_argument('--method',choices=METHODS,required=True); q.add_argument('--seed',type=int,default=42); q.add_argument('--epochs',type=int,default=25); q.add_argument('--batch',type=int,default=32); q.add_argument('--weighted',action='store_true'); q.add_argument('--pilot',action='store_true')
        if cmd=='evaluate': q.add_argument('--run',required=True)
    a=p.parse_args()
    if a.cmd=='verify-cache':
        f=P(a.frozen).resolve(); check(f)
        for s in a.splits: cachecheck(P(a.cache),s,f,True); print('Verified cache',s)
    else: {'prepare':prepare,'train':train,'evaluate':evaluate,'export':export}[a.cmd](a)
if __name__=='__main__': main()
