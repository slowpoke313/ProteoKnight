#!/usr/bin/env python3
"""DeePVP architecture adaptation; training and held-out evaluation separate."""
import argparse, pathlib, sys, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
P=pathlib.Path; HERE=P(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'ProteoKnight_E3'))
import e3
AA='YWVTSRQPNMLKIHGFEDCA' # exact reversed alphabetical order in aa2onehot.m
L=2000
BATCH=32

def metadata(task):
    d=e3.read(HERE/f'{task}.json'); layers=d['model_config']['config']['layers']; c=[x['config'] for x in layers]
    assert d['task']==task and c[0]['batch_input_shape']==[None,L,20]
    assert [x['class_name'] for x in layers]==['InputLayer','Conv1D','GlobalMaxPooling1D','BatchNormalization','Dropout','Dense','Dropout','Dense']
    n,k,drop=(700,9,.55) if task=='binary' else (600,8,.5)
    assert c[1]['filters']==n and c[1]['kernel_size']==[k] and c[1]['padding']=='same' and c[5]['units']==n and c[4]['rate']==c[6]['rate']==drop
    assert c[7]['units']==(1 if task=='binary' else 10)
    return n,k,drop

class DeePVP(nn.Module):
    def __init__(self,task):
        super().__init__(); n,k,drop=metadata(task); self.task=task; self.k=k
        self.conv=nn.Conv1d(20,n,k); self.bn=nn.BatchNorm1d(n,eps=.001,momentum=.01)
        self.drop=nn.Dropout(drop); self.fc=nn.Linear(n,n); self.head=nn.Linear(n,1 if task=='binary' else 8)
        for m in (self.conv,self.fc,self.head): nn.init.xavier_uniform_(m.weight); nn.init.zeros_(m.bias)
    def forward(self,x):
        # Keras SAME, including asymmetric padding for even kernel size.
        x=F.one_hot(x.long(),num_classes=21)[...,:20].transpose(1,2).float().contiguous()
        p=self.k-1; x=F.pad(x,(p//2,p-p//2))
        x=self.conv(x).relu().amax(dim=-1); x=self.drop(self.bn(x)); x=self.drop(self.fc(x).relu()); return self.head(x)

def encode(s):
    lut={c:i for i,c in enumerate(AA)}; a=np.full(L,20,dtype=np.uint8)
    a[:min(L,len(s))]=[lut.get(c,20) for c in s[:L].upper()]; return a

class Data(torch.utils.data.Dataset):
    def __init__(self,x,ix,y): self.x=x; self.ix=np.asarray(ix); self.y=np.asarray(y)
    def __len__(self): return len(self.y)
    def __getitem__(self,i): return torch.from_numpy(self.x[self.ix[i]]),int(self.y[i])
    def subset(self,i): return Data(self.x,self.ix[i],self.y[i])

def data(f,task,split):
    rr=e3.manifest(f,task,split); ss=e3.fasta(f/'dataset/sequences.fasta'); ids=sorted({r['sequence_id'] for r in rr}); idx={s:i for i,s in enumerate(ids)}
    x=np.stack([encode(ss[s]) for s in ids]); y=[e3.LABELS[task].index(r['label']) for r in rr]
    audit=dict(records=len(rr),unique=len(ids),truncated_records=sum(len(ss[r['sequence_id']])>L for r in rr),truncated_unique=sum(len(ss[s])>L for s in ids),ambiguous_records=sum(any(c not in AA for c in ss[r['sequence_id']][:L]) for r in rr))
    return Data(x,[idx[r['sequence_id']] for r in rr],y),rr,audit

def loader(ds,shuffle,seed,device,workers):
    return torch.utils.data.DataLoader(ds,batch_size=BATCH,shuffle=shuffle,generator=torch.Generator().manual_seed(seed),num_workers=workers,pin_memory=device.type=='cuda',persistent_workers=workers>0,drop_last=False)

def predict(m,dl,device):
    m.eval(); ys=[]; ps=[]
    with torch.inference_mode():
        for x,y in dl:
            with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'): z=m(x.to(device,non_blocking=True))
            z=z.float(); p=torch.cat((1-z.sigmoid(),z.sigmoid()),dim=1) if m.task=='binary' else z.softmax(1)
            ys.append(y.numpy()); ps.append(p.cpu().numpy())
    return np.concatenate(ys),np.concatenate(ps)

def code(task): return {p.name:e3.sha(p) for p in [HERE/'deepvp.py',HERE/f'{task}.json',HERE.parent/'ProteoKnight_E3/e3.py']}

def train(a):
    f=P(a.frozen).resolve(); e3.check(f); out=e3.outside(a.out,f)
    if not a.pilot and a.device!='cuda': raise ValueError('Full runs require CUDA')
    out.mkdir(parents=True,exist_ok=False); device=e3.setup(a.seed,a.device); t=time.perf_counter(); n,k,drop=metadata(a.task)
    c=dict(task=a.task,method='deepvp',weighted=False,seed=a.seed,epochs=1 if a.pilot else 25,batch=BATCH,lr=.001,device=a.device,workers=a.workers,pilot=a.pilot,pretrained=False,dropout=drop,selection='validation_macro_f1',frozen=e3.FROZEN_SHA,code=code(a.task),input_length=L,filters=n,kernel=k,loss='BCEWithLogitsLoss' if a.task=='binary' else 'CrossEntropyLoss'); e3.dump(out/'config.json',c)
    tr,rr,ta=data(f,a.task,'train'); va,vr,vau=data(f,a.task,'validation'); e3.dump(out/'sequence_audit.json',dict(train=ta,validation=vau))
    if a.pilot:
        rng=np.random.default_rng(a.seed)
        def subset(ds,rr):
            ix=np.concatenate([rng.choice(np.flatnonzero(ds.y==i),min(64,int((ds.y==i).sum())),replace=False) for i in range(len(e3.LABELS[a.task]))]); return ds.subset(ix),[rr[i] for i in ix]
        tr,rr=subset(tr,rr); va,vr=subset(va,vr)
    # BatchNorm after pooling requires >1 record. Frozen full and pilot sizes meet this.
    assert len(tr)%BATCH!=1
    tl=loader(tr,True,a.seed,device,a.workers); vl=loader(va,False,a.seed,device,a.workers)
    m=DeePVP(a.task).to(device); opt=torch.optim.Adam(m.parameters(),lr=.001,eps=1e-8); best=-1; hist=[]
    if device.type=='cuda': torch.cuda.reset_peak_memory_stats()
    for epoch in range(1,c['epochs']+1):
        et=time.perf_counter(); m.train(); total=0.; count=0
        for x,y in tl:
            x=x.to(device,non_blocking=True); y=y.to(device,non_blocking=True); opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
                z=m(x); loss=F.binary_cross_entropy_with_logits(z[:,0],y.float()) if a.task=='binary' else F.cross_entropy(z,y)
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
            loss.backward(); opt.step(); total+=float(loss.detach())*len(y); count+=len(y)
        assert count==len(tr); y,p=predict(m,vl,device); assert np.array_equal(y,va.y) and np.isfinite(p).all()
        mm,_=e3.metrics(y,p,len(e3.LABELS[a.task])); row=dict(epoch=epoch,train_batch_weighted_loss=total/count,val_macro_f1=mm['macro_f1'],val_accuracy=mm['accuracy'],seconds=time.perf_counter()-et); hist.append(row); e3.tsv(out/'history.tsv',hist); print(row,flush=True)
        if mm['macro_f1']>best:
            best=mm['macro_f1']; bp=p; by=y; torch.save(dict(state=m.state_dict(),config=c,epoch=epoch),out/'best.pt')
    e3.save_predictions(out,vr,by,bp,a.task); e3.dump(out/'model_info.json',dict(total_parameters=sum(p.numel() for p in m.parameters()),trainable_parameters=sum(p.numel() for p in m.parameters() if p.requires_grad),peak_cuda_bytes=torch.cuda.max_memory_allocated() if device.type=='cuda' else None,torch=torch.__version__,cuda=torch.version.cuda)); e3.check(f); e3.dump(out/'complete.json',dict(seconds=time.perf_counter()-t,best_validation_macro_f1=best,checkpoint_sha=e3.sha(out/'best.pt'))); print('Finished training',out,flush=True)

def evaluate(a):
    f=P(a.frozen).resolve(); e3.check(f); run=P(a.run).resolve(); c=e3.read(run/'config.json'); done=e3.read(run/'complete.json'); assert not c['pilot'] and c['method']=='deepvp' and c['frozen']==e3.FROZEN_SHA and c['code']==code(c['task']); assert e3.sha(run/'best.pt')==done['checkpoint_sha']
    out=e3.outside(a.out,f); out.mkdir(parents=True,exist_ok=False); device=e3.setup(c['seed'],a.device); ds,rr,audit=data(f,c['task'],'test'); e3.dump(out/'sequence_audit.json',audit)
    m=DeePVP(c['task']).to(device); ck=torch.load(run/'best.pt',map_location='cpu',weights_only=True); assert ck['config']==c; m.load_state_dict(ck['state']); y,p=predict(m,loader(ds,False,c['seed'],device,c['workers']),device); assert np.array_equal(y,ds.y) and np.isfinite(p).all()
    e3.save_predictions(out,rr,y,p,c['task']); e3.dump(out/'config.json',c); e3.dump(out/'checkpoint.json',dict(sha256=done['checkpoint_sha'],epoch=ck['epoch'])); e3.check(f); e3.dump(out/'complete.json',dict(records=len(rr)))

def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='cmd',required=True)
    for cmd in ('train','evaluate'):
        q=sub.add_parser(cmd); q.add_argument('--frozen',default='e1_run_v3/frozen'); q.add_argument('--device',choices=['cpu','cuda'],default='cuda'); q.add_argument('--out',required=True)
        if cmd=='train':
            q.add_argument('--task',choices=e3.LABELS,required=True); q.add_argument('--seed',type=int,choices=[42,43,44],default=42); q.add_argument('--pilot',action='store_true'); q.add_argument('--workers',type=int,default=4)
        else: q.add_argument('--run',required=True)
    a=p.parse_args(); {'train':train,'evaluate':evaluate}[a.cmd](a)
if __name__=='__main__': main()
