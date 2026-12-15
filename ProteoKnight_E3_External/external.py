#!/usr/bin/env python3
"""E3 external adapters. No pretrained protein model weights; no test access in train."""
import argparse, concurrent.futures, collections, hashlib, importlib.util, json, os, pathlib, sys, time
import numpy as np
import torch
from torch import nn
P=pathlib.Path
HERE=P(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'ProteoKnight_E3'))
import e3
from e3 import LABELS, check, cachecheck, sha, dump, read, tsv, manifest, metrics, save_predictions, setup, outside, FROZEN_SHA
MODEL_SHA="af86091f1b0a791d9b9e3fb1650e3004b8efb9bf2f91ff374d748108da4f192e"
AA="ACDEFGHIKLMNPQRSTVWY"
SC_TRANS=str.maketrans("AILMVNQSTGPCHKRDEFWY","11111222233455566777")
FEATURES=10409

def phavip_model(source, device, k):
    assert sha(source)==MODEL_SHA, 'Unexpected PhaVIP model source'
    spec=importlib.util.spec_from_file_location('audited_phavip',source)
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod.Transformer(src_vocab_size=256,src_pad_idx=0,embed_size=128,num_layers=1,
           forward_expansion=4,heads=8,dropout=.2,device=device,max_length=16,out_dim=k).to(device)

def patches(x):
    # Source split_patch.py: row-major 16x16 patches, then per-protein min-max.
    a=np.asarray(x,dtype=np.float32)
    a=a.reshape(4,16,4,16).transpose(0,2,1,3).reshape(16,256)
    lo=a.min(); hi=a.max()
    if hi==lo: raise ValueError('Constant FCGR: original normalization undefined')
    return (a-lo)/(hi-lo)

class Data(torch.utils.data.Dataset):
    def __init__(self, array, ix, y, method):
        self.array=array; self.ix=np.asarray(ix); self.y=np.asarray(y); self.method=method
    def __len__(self): return len(self.y)
    def __getitem__(self,i):
        x=self.array[self.ix[i]]
        x=patches(x) if self.method=='phavip' else np.array(x,dtype=np.float32,copy=True)
        return torch.from_numpy(x),int(self.y[i])
    def subset(self,idx): return Data(self.array,self.ix[idx],self.y[idx],self.method)

def dataset(f,cache,features,task,split,method):
    rr=manifest(f,task,split); d=cachecheck(cache,split,f)
    ids=read(d/'ids.json'); idx={v:i for i,v in enumerate(ids)}
    if method=='phavip': a=np.load(d/'fcgr.npy',mmap_mode='r')
    else:
        d=features/split; meta=read(d/'complete.json')
        assert meta['frozen']==FROZEN_SHA and meta['code_sha']==sha(HERE/'external.py')
        assert read(d/'ids.json')==ids
        assert sha(d/'features.npy')==meta['features_sha']
        a=np.load(d/'features.npy',mmap_mode='r')
        assert a.shape==(len(ids),FEATURES)
    return Data(a,[idx[r['sequence_id']] for r in rr],[LABELS[task].index(r['label']) for r in rr],method),rr

def dl(ds,batch,shuffle,seed,device):
    # In-memory/mmap vectors, use main process (no global CPU thread restrictions).
    return torch.utils.data.DataLoader(ds,batch_size=batch,shuffle=shuffle,
           generator=torch.Generator().manual_seed(seed),num_workers=0,pin_memory=device.type=='cuda')

def nonoverlap(s,k,alphabet):
    # Exactly str.count(pattern): count non-overlapping occurrences per pattern.
    out=np.zeros(len(alphabet)**k,dtype=np.float64); ix={c:i for i,c in enumerate(alphabet)}
    nextpos={}
    for i in range(len(s)-k+1):
        p=s[i:i+k]
        if any(c not in ix for c in p) or i<nextpos.get(p,0): continue
        j=0
        for c in p: j=j*len(alphabet)+ix[c]
        out[j]+=1; nextpos[p]=i+k
    return out/(len(s)-k+1)

def phanns_features(s):
    from Bio.SeqUtils.ProtParam import ProteinAnalysis
    # Preserve upstream handling: original residues for n-grams, replacements for chemistry only.
    ll=len(s); assert ll>=4
    p=ProteinAnalysis(s.translate(str.maketrans("XJ*ZB","ALAED")))
    # X->A, J->L, *->A, Z->E, B->D.
    tt=np.array([p.isoelectric_point(),p.instability_index(),ll,p.aromaticity(),
                 *p.molar_extinction_coefficient(),p.gravy(),p.molecular_weight()])
    a=np.concatenate((nonoverlap(s.translate(SC_TRANS),4,'1234567'),nonoverlap(s,3,AA),tt))
    assert a.shape==(FEATURES,) and np.isfinite(a).all()
    return a.astype(np.float32)

def feat_chunk(job):
    i,seqs=job
    return i,np.stack([phanns_features(s) for s in seqs])

def prepare(a):
    f=P(a.frozen).resolve(); check(f); raw=e3.fasta(f/'dataset/sequences.fasta')
    cache=P(a.cache).resolve(); root=outside(a.features,f); root.mkdir(parents=True,exist_ok=True)
    for split in a.splits:
        cd=cachecheck(cache,split,f,True); ids=read(cd/'ids.json')
        d=root/split; d.mkdir(exist_ok=False); t=time.perf_counter()
        x=np.lib.format.open_memmap(d/'features.npy',mode='w+',dtype='float32',shape=(len(ids),FEATURES))
        n=e3.cpus(); chunk=256
        jobs=((i,[raw[v] for v in ids[i:i+chunk]]) for i in range(0,len(ids),chunk))
        # bounded batches to avoid retaining all feature blocks in memory
        with concurrent.futures.ProcessPoolExecutor(max_workers=n) as pool:
            import itertools
            while True:
                block=list(itertools.islice(jobs,n))
                if not block: break
                for i,b in pool.map(feat_chunk,block): x[i:i+len(b)]=b
                print(split,min(i+len(b),len(ids)),'/',len(ids),flush=True)
        x.flush(); del x
        dump(d/'ids.json',ids)
        dump(d/'complete.json',dict(frozen=FROZEN_SHA,code_sha=sha(HERE/'external.py'),
          features_sha=sha(d/'features.npy'),ids_sha=sha(d/'ids.json'),seconds=time.perf_counter()-t,
          features=FEATURES,workers=n,biopython=__import__('Bio').__version__))
    check(f)

class Phanns(nn.Module):
    def __init__(self,k):
        super().__init__()
        self.layers=nn.Sequential(nn.Linear(FEATURES,FEATURES),nn.ReLU(),nn.Dropout(.2),
          nn.Linear(FEATURES,200),nn.ReLU(),nn.Dropout(.2),nn.Linear(200,200),nn.ReLU(),nn.Dropout(.2),
          nn.Linear(200,k))
        # Keras random_uniform first layer; default Glorot uniform subsequent layers.
        for i,m in enumerate(x for x in self.layers if isinstance(x,nn.Linear)):
            if i==0: nn.init.uniform_(m.weight,-.05,.05)
            else: nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)
    def forward(self,x): return self.layers(x)

def stats(ds,device):
    ss=np.zeros(FEATURES,dtype=np.float64); sq=np.zeros_like(ss); n=len(ds)
    for i in range(0,n,512):
        b=np.asarray(ds.array[ds.ix[i:i+512]],dtype=np.float64); ss+=b.sum(0); sq+=np.square(b).sum(0)
    m=ss/n; v=np.maximum(sq/n-m*m,0); std=np.sqrt(v)
    # Source inference leaves zero-variance columns unchanged.
    zero=std<1e-12; m[zero]=0.; std[zero]=1.
    return torch.tensor(m,dtype=torch.float32,device=device),torch.tensor(std,dtype=torch.float32,device=device)

def norm(x,ms): return x if ms is None else (x-ms[0])/ms[1]
def probs(model,loader,device,ms=None):
    model.eval(); yy=[]; pp=[]
    with torch.inference_mode():
        for x,y in loader:
            x=norm(x.to(device,non_blocking=True),ms)
            with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
                logits=model(x)
            pp.append(logits.float().softmax(1).cpu().numpy()); yy.append(y.numpy())
    return np.concatenate(yy),np.concatenate(pp)

def fit_epoch(model,loader,device,opt,loss,ms=None):
    model.train(); total=0.; n=0
    for x,y in loader:
        x=norm(x.to(device,non_blocking=True),ms); y=y.to(device,non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
            z=model(x); l=loss(z,y)
        if not torch.isfinite(l): raise ValueError('Nonfinite loss')
        l.backward(); opt.step(); total+=float(l.detach())*len(y); n+=len(y)
    return total/n

def cfg(a):
    return dict(task=a.task,method=a.method,weighted=a.method=='phanns',seed=a.seed,
        epochs=1 if a.pilot else 25,batch=(256 if a.method=='phavip' else 1024),
        lr=.001,device=a.device,pilot=a.pilot,pretrained=False,dropout=.2,
        selection='validation_macro_f1' if a.method=='phavip' else 'fixed epoch budget per member; mean probabilities',
        frozen=FROZEN_SHA,code_sha=sha(HERE/'external.py'),phavip_source_sha=MODEL_SHA if a.method=='phavip' else None,
        ensemble_members=(1 if a.pilot else 10) if a.method=='phanns' else 1,
        protocol='source architecture with E1 labels/splits; see README')

def pilot_subset(ds,rr,seed):
    rng=np.random.default_rng(seed); idx=np.concatenate([rng.choice(np.flatnonzero(ds.y==i),min(256,int((ds.y==i).sum())),replace=False) for i in sorted(set(ds.y))])
    return ds.subset(idx),[rr[i] for i in idx]

def train(a):
    f=P(a.frozen).resolve(); check(f); cache=P(a.cache).resolve(); features=P(a.features).resolve()
    if a.method=='phanns' and (a.task!='multi' or a.seed!=42): raise ValueError('PhANNs multi seed42 ensemble only')
    if not a.pilot and (a.device!='cuda' or a.seed not in (42,43,44)): raise ValueError('Full runs require CUDA and predeclared seeds')
    out=outside(a.out,f); out.mkdir(parents=True,exist_ok=False); c=cfg(a); dump(out/'config.json',c)
    device=setup(a.seed,a.device); t=time.perf_counter()
    tr,rr=dataset(f,cache,features,a.task,'train',a.method); va,vr=dataset(f,cache,features,a.task,'validation',a.method)
    if a.pilot: tr,rr=pilot_subset(tr,rr,a.seed); va,vr=pilot_subset(va,vr,a.seed)
    k=len(LABELS[a.task]); hist=[]; vl=dl(va,c['batch'],False,a.seed,device)
    if device.type=='cuda': torch.cuda.reset_peak_memory_stats()
    if a.method=='phavip':
        m=phavip_model(P(a.source),device,k); opt=torch.optim.Adam(m.parameters(),lr=c['lr']); loss=nn.CrossEntropyLoss()
        tl=dl(tr,c['batch'],True,a.seed,device); best=-1
        # Fixed full dataset sizes do not leave a singleton batch for BatchNorm.
        assert len(tr)%c['batch']!=1
        for epoch in range(1,c['epochs']+1):
            et=time.perf_counter(); l=fit_epoch(m,tl,device,opt,loss); y,p=probs(m,vl,device); mm,_=metrics(y,p,k)
            row=dict(epoch=epoch,train_batch_weighted_loss=l,val_macro_f1=mm['macro_f1'],val_accuracy=mm['accuracy'],seconds=time.perf_counter()-et)
            hist.append(row); tsv(out/'history.tsv',hist); print(row,flush=True)
            if mm['macro_f1']>best:
                best=mm['macro_f1']; torch.save(dict(state=m.state_dict(),config=c,epoch=epoch),out/'best.pt'); bestp=p; besty=y
        dump(out/'model_info.json',dict(total_parameters=sum(x.numel() for x in m.parameters()),peak_cuda_bytes=torch.cuda.max_memory_allocated() if device.type=='cuda' else None))
    else:
        from sklearn.model_selection import StratifiedGroupKFold
        groups=np.array([r['group_id'] for r in rr])
        if a.pilot: folds=[(np.arange(len(tr)),np.array([],dtype=int))]
        else: folds=list(StratifiedGroupKFold(n_splits=10,shuffle=True,random_state=a.seed).split(np.zeros(len(tr)),tr.y,groups))
        if not a.pilot:
            assignment=np.full(len(tr),-1)
            for i,(ti,vi) in enumerate(folds):
                assert not set(groups[ti])&set(groups[vi]); assert (assignment[vi]<0).all(); assignment[vi]=i
            assert (assignment>=0).all()
            tsv(out/'inner_folds.tsv',[dict(**r,inner_fold=int(assignment[i])) for i,r in enumerate(rr)])
        ps=[]; members=[]
        for i,(ti,vi) in enumerate(folds):
            mt=time.perf_counter(); setup(a.seed+i,a.device); ds=tr.subset(ti); ms=stats(ds,device)
            counts=np.bincount(ds.y,minlength=k); assert (counts>0).all()
            weights=len(ds)/(k*counts); wt=torch.tensor(weights,dtype=torch.float32,device=device)
            # Keras class_weight uses sum of weighted sample losses / batch size.
            def loss(logits, labels):
                return (nn.functional.cross_entropy(logits,labels,reduction='none')*wt[labels]).mean()
            m=Phanns(k).to(device); opt=torch.optim.Adam(m.parameters(),lr=c['lr'],eps=1e-7); tl=dl(ds,c['batch'],True,a.seed+i,device)
            for epoch in range(1,c['epochs']+1):
                et=time.perf_counter(); l=fit_epoch(m,tl,device,opt,loss,ms)
                row=dict(member=i,epoch=epoch,train_batch_weighted_loss=l,seconds=time.perf_counter()-et)
                hist.append(row); tsv(out/'history.tsv',hist); print(row,flush=True)
            y,p=probs(m,vl,device,ms); ps.append(p); besty=y
            fn=out/f'member_{i:02d}.pt'
            torch.save(dict(state=m.state_dict(),mean=ms[0].cpu(),std=ms[1].cpu(),config=c,member=i),fn)
            members.append(dict(member=i,training_records=len(ds),counts=counts.tolist(),weights=weights.tolist(),sha256=sha(fn),seconds=time.perf_counter()-mt))
            del opt,m,tl,ms
        bestp=np.mean(ps,axis=0); best=metrics(besty,bestp,k)[0]['macro_f1']
        dump(out/'members.json',members)
    assert np.array_equal(besty,va.y); save_predictions(out,vr,besty,bestp,a.task)
    check(f); dump(out/'complete.json',dict(seconds=time.perf_counter()-t,best_validation_macro_f1=best)); print('Finished training',out,flush=True)

def evaluate(a):
    f=P(a.frozen).resolve(); check(f); run=P(a.run).resolve(); c=read(run/'config.json'); assert (run/'complete.json').exists() and not c['pilot']
    assert c['frozen']==FROZEN_SHA and c['code_sha']==sha(HERE/'external.py')
    out=outside(a.out,f); out.mkdir(parents=True,exist_ok=False)
    device=setup(c['seed'],a.device); ds,rr=dataset(f,P(a.cache).resolve(),P(a.features).resolve(),c['task'],'test',c['method'])
    k=len(LABELS[c['task']]); loader=dl(ds,c['batch'],False,c['seed'],device); files={}
    if c['method']=='phavip':
        m=phavip_model(P(a.source),device,k); fn=run/'best.pt'
        ck=torch.load(fn,map_location='cpu',weights_only=True); assert ck['config']==c
        m.load_state_dict(ck['state']); y,p=probs(m,loader,device); files[fn.name]=sha(fn)
    else:
        ps=[]; members=read(run/'members.json'); assert len(members)==10
        for member in members:
            fn=run/f"member_{member['member']:02d}.pt"; assert sha(fn)==member['sha256']
            ck=torch.load(fn,map_location='cpu',weights_only=True); assert ck['config']==c
            m=Phanns(k).to(device); m.load_state_dict(ck['state']); y,p=probs(m,loader,device,(ck['mean'].to(device),ck['std'].to(device))); ps.append(p); files[fn.name]=member['sha256']; del m,ck
        p=np.mean(ps,axis=0)
    assert np.array_equal(y,ds.y); save_predictions(out,rr,y,p,c['task']); dump(out/'config.json',c); dump(out/'checkpoint.json',files)
    check(f); dump(out/'complete.json',dict(records=len(rr)))

def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='cmd',required=True)
    for cmd in ['prepare-phanns','train','evaluate']:
        q=sub.add_parser(cmd); q.add_argument('--frozen',default='e1_run_v3/frozen'); q.add_argument('--cache',default='e3_cache_v1'); q.add_argument('--features',default='e3_phanns_features_v1')
        if cmd=='prepare-phanns': q.add_argument('--splits',nargs='+',choices=['train','validation','test'],default=['train','validation'])
        else:
            q.add_argument('--source',default='e3_external_audit/PhaVIP/training/model.py'); q.add_argument('--device',choices=['cuda','cpu'],default='cuda'); q.add_argument('--out',required=True)
            if cmd=='train':
                q.add_argument('--method',choices=['phavip','phanns'],required=True); q.add_argument('--task',choices=LABELS,required=True); q.add_argument('--seed',type=int,default=42); q.add_argument('--pilot',action='store_true')
            else: q.add_argument('--run',required=True)
    a=p.parse_args(); {'prepare-phanns':prepare,'train':train,'evaluate':evaluate}[a.cmd](a)
if __name__=='__main__': main()
