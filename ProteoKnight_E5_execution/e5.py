#!/usr/bin/env python3
"""E5: fixed-budget transfer/architecture comparison; original E3 source is read-only."""
import argparse, hashlib, json, os, pathlib, shutil, subprocess, sys, time, zipfile
ROOT=pathlib.Path.cwd().resolve()
E3=ROOT/'ProteoKnight_E3'
sys.path.insert(0,str(E3))
import e3
import model as original
import numpy as np
import torch, torchvision
from PIL import Image
P=pathlib.Path
F=ROOT/'e1_run_v3/frozen'; C=ROOT/'e3_cache_v1'
SOURCE=ROOT/'ProteoKnight-main/Dataset_Creation/SequenceEncoder.py'
EXPECTED={'e3.py':'05668c0f40ee525542682926894da24097d7b10ab1e5ec57f9e40e944919105d','e2_encoders.py':'16cf4496107ec996670194d79295b52fa37c6f843b1b7465a38744a86efd0c46','fcgr.R':'2a9ea42a5bdeea17bfc6e624f379ff6e3cf623a9147cfe37a9ecf4983d97e26e','model.py':'189457a95b48ab1b97e0bb9ba8d819c56efbd19650eb95d745b6a01c777f9097'}
LOCK=ROOT/'E3_locked_models_v1.sha256'
LOCK_SHA='47d260abce1a67a80d883b3390312496f80b21d7593ea57bee0ebba40a7d262f'
CONTROL_EVIDENCE={'e3_run_v1/train/binary_knight_ordinary_42/history.tsv': '89a225d0992d142f6a5d5c0797af03945706aa5d3bdde5f8461a67da256977e6', 'e3_run_v1/train/binary_knight_ordinary_42/model_info.json': '169fd09c4f81b3d6f08f82873893035df8753b172a42e717a77424c673c6a265', 'e3_run_v1/train/binary_knight_ordinary_42/class_weights.json': 'b182d2906002965c76d42e07482e90e0b2198158673d7f2676dcae7f4c4dd5b1', 'e3_run_v1/test/binary_knight_ordinary_42/metrics.json': '7b157073ff34e1a48b179cae323064b03ab423f4d92cdc53dd9734dc27749cc0', 'e3_run_v1/test/binary_knight_ordinary_42/predictions.tsv': '00a8be036a8acef5cabf11e41362726ce222b689146bea4f368e0ca1a5b2fa05', 'e3_run_v1/test/binary_knight_ordinary_42/per_class.tsv': 'c202b8ff12ce8b5ac35a117a1911c36c64391221af2ee7cfc6fd7c7aee6db241', 'e3_run_v1/test/binary_knight_ordinary_42/confusion_raw.csv': '655501ab205c2fdeb96db0948b07155aca0339d355abedc4087348ef4b2aa610', 'e3_run_v1/test/binary_knight_ordinary_42/confusion_normalized.csv': 'e5b6e3b4a80ce602df7819c789cddbcb2063494e6bc490e079c7633394ef3012', 'e3_run_v1/test/binary_knight_ordinary_42/checkpoint.json': 'a77cdc6b5d32fc4f0b0324be24e9fa3ec65d872455b31c1de56d115021b4de9e', 'e3_run_v1/test/binary_knight_ordinary_42/complete.json': '6185bde4b27c7cad9c457721839b2d403f566c8c6cef883b15987a2ecba73981', 'e3_run_v1/train/binary_knight_ordinary_43/history.tsv': '399e68a7958071aae94f1e843a3c65416530e1a15125a32bbb39548f151f08cf', 'e3_run_v1/train/binary_knight_ordinary_43/model_info.json': '169fd09c4f81b3d6f08f82873893035df8753b172a42e717a77424c673c6a265', 'e3_run_v1/train/binary_knight_ordinary_43/class_weights.json': 'b182d2906002965c76d42e07482e90e0b2198158673d7f2676dcae7f4c4dd5b1', 'e3_run_v1/test/binary_knight_ordinary_43/metrics.json': '24ba88cbd0f1fd6609e38f3f1058bb845f1e370693f24ac8c157d82caf06a1d1', 'e3_run_v1/test/binary_knight_ordinary_43/predictions.tsv': 'd7e13b64dd86f900b64d265b1abb279e927f0ea410b1246585528cf6bd900e2a', 'e3_run_v1/test/binary_knight_ordinary_43/per_class.tsv': '24ddc446189fbbc728251c7671324f077d6b8f833ce6843f39b1580ae74a0c11', 'e3_run_v1/test/binary_knight_ordinary_43/confusion_raw.csv': 'b0606b550da7b4ecd5fb7d7ce7f517c9d638fc4ead3190d1853623a1020ac35e', 'e3_run_v1/test/binary_knight_ordinary_43/confusion_normalized.csv': '992959c2316e20a7ab8120b35c2fa71883f2a10ccb6a3c118586eeaf152f5534', 'e3_run_v1/test/binary_knight_ordinary_43/checkpoint.json': 'd5f6878fefba23ec292600fe9064f35980206f0d49d9e5acda66ca16e8a103d3', 'e3_run_v1/test/binary_knight_ordinary_43/complete.json': '6185bde4b27c7cad9c457721839b2d403f566c8c6cef883b15987a2ecba73981', 'e3_run_v1/train/binary_knight_ordinary_44/history.tsv': '11c09641fae252af130d57c91d91e13ae08c041391a9ba3f27d8e42bd523741b', 'e3_run_v1/train/binary_knight_ordinary_44/model_info.json': '169fd09c4f81b3d6f08f82873893035df8753b172a42e717a77424c673c6a265', 'e3_run_v1/train/binary_knight_ordinary_44/class_weights.json': 'b182d2906002965c76d42e07482e90e0b2198158673d7f2676dcae7f4c4dd5b1', 'e3_run_v1/test/binary_knight_ordinary_44/metrics.json': 'c9fe2bd8601aebe07d1de8cf0e0f0b1eac6aab565bd5fccc1a9b2161e329f9ac', 'e3_run_v1/test/binary_knight_ordinary_44/predictions.tsv': 'd55ee2a1ae54ff26b1704ad2f5ece352d17e703862ec7ef1920f4deec9c53bbf', 'e3_run_v1/test/binary_knight_ordinary_44/per_class.tsv': '1e66a3256374eb1c6b73cf5ddfcc925ebf87126051c624507dc4b77af28a493e', 'e3_run_v1/test/binary_knight_ordinary_44/confusion_raw.csv': '420774a6a01bc368a853e915c3d8cd9e70d895b84e8910647a08126aab58d07d', 'e3_run_v1/test/binary_knight_ordinary_44/confusion_normalized.csv': '13bcdafe1041b1f2dbf47ad3723e1f375b0ea17fd22dd30c8e276b1ac8a7c14a', 'e3_run_v1/test/binary_knight_ordinary_44/checkpoint.json': 'fb9fca07780ac25818f7e30090e59ca381a0048450f1a7e6a1b406c8d3f05bac', 'e3_run_v1/test/binary_knight_ordinary_44/complete.json': '6185bde4b27c7cad9c457721839b2d403f566c8c6cef883b15987a2ecba73981', 'e3_run_v1/train/multi_knight_ordinary_42/history.tsv': '9b7c2ae0cc933c46c4279abb3f3f537fce84cb25884b0164e41cc9d963b94537', 'e3_run_v1/train/multi_knight_ordinary_42/model_info.json': '7e9c0e39b1d03cbf22226541d4e68d9b79a9d54fe5a81a155ce206e94eecb38e', 'e3_run_v1/train/multi_knight_ordinary_42/class_weights.json': 'f566c9ff9c5d09525938259887115cda87fed27faf8ce2b4340daf5e7b953b96', 'e3_run_v1/test/multi_knight_ordinary_42/metrics.json': '442f748bfc75682882a3f60c44fde3799a8bac1b1f0b6d9843988562c399a3c0', 'e3_run_v1/test/multi_knight_ordinary_42/predictions.tsv': 'a6e95e05fe1c518f440c9469cf64bf483d60267f2818fd7a2af693a8119632a4', 'e3_run_v1/test/multi_knight_ordinary_42/per_class.tsv': '09e61de034cbb92ac29857ee0e3477af8efa1700af2105c472cb40a69d5c4b3c', 'e3_run_v1/test/multi_knight_ordinary_42/confusion_raw.csv': '6056876cfb66ef498fae09f25ad38ba97f6711813c9d5af45864d1670b830dea', 'e3_run_v1/test/multi_knight_ordinary_42/confusion_normalized.csv': '25dfd88556de2f29112f39f2b8c14947d8539a9ef3c061f4061c93123e367eeb', 'e3_run_v1/test/multi_knight_ordinary_42/checkpoint.json': '0d371f71fb6d699b4c215e88e8023af826d03dee5b23c9f0c3cc045d2b05b189', 'e3_run_v1/test/multi_knight_ordinary_42/complete.json': 'c0fa8c69b73b7d79f0ec661209ab124bdbe8eded0b35d510b424fba253d58a78', 'e3_run_v1/train/multi_knight_ordinary_43/history.tsv': '61dd29e7281d0ce6356fa6fd9c5816d2cf7539c0dac24de82c075acd48c7f243', 'e3_run_v1/train/multi_knight_ordinary_43/model_info.json': '7e9c0e39b1d03cbf22226541d4e68d9b79a9d54fe5a81a155ce206e94eecb38e', 'e3_run_v1/train/multi_knight_ordinary_43/class_weights.json': 'f566c9ff9c5d09525938259887115cda87fed27faf8ce2b4340daf5e7b953b96', 'e3_run_v1/test/multi_knight_ordinary_43/metrics.json': '9cc3fdf62669e86e2011d3e285a40b114318d43b337dccc8a41db61b4ccab4fc', 'e3_run_v1/test/multi_knight_ordinary_43/predictions.tsv': 'ba4ddbc328a79688534003dee757f5bb3f28779e4bfc81ab416b01fcdc590489', 'e3_run_v1/test/multi_knight_ordinary_43/per_class.tsv': '53e81eb76db63d9fd0f030634c43b0a5e38189d0ba28b5744b7f978cc478968c', 'e3_run_v1/test/multi_knight_ordinary_43/confusion_raw.csv': 'f62a04dc4a69dbaec45340d02cf5023fa3c1414006a0baf10097fc41dfc41275', 'e3_run_v1/test/multi_knight_ordinary_43/confusion_normalized.csv': '3e3a8c6becf4f72baed9bc8c9bf08dd0d72bba23e60a60cc20b89fab0931d760', 'e3_run_v1/test/multi_knight_ordinary_43/checkpoint.json': '84629a0636e8edf9788c53890a91f40167647d4cb79260173b02ed0b2a36d793', 'e3_run_v1/test/multi_knight_ordinary_43/complete.json': 'c0fa8c69b73b7d79f0ec661209ab124bdbe8eded0b35d510b424fba253d58a78', 'e3_run_v1/train/multi_knight_ordinary_44/history.tsv': 'b822b92b7471dba02a7427340f92a6bd3061663200895fe815a855a90408ef5c', 'e3_run_v1/train/multi_knight_ordinary_44/model_info.json': '7e9c0e39b1d03cbf22226541d4e68d9b79a9d54fe5a81a155ce206e94eecb38e', 'e3_run_v1/train/multi_knight_ordinary_44/class_weights.json': 'f566c9ff9c5d09525938259887115cda87fed27faf8ce2b4340daf5e7b953b96', 'e3_run_v1/test/multi_knight_ordinary_44/metrics.json': '0745159ac609d0e4b6baf58cae18dab3be2de6d3f5dfce03178b9f16c54be808', 'e3_run_v1/test/multi_knight_ordinary_44/predictions.tsv': '103ac3e8222ccd78ac1840bb11996cd67d3f8b57109deb3da858778aa9831b9b', 'e3_run_v1/test/multi_knight_ordinary_44/per_class.tsv': 'ab52ff5ad1d4681990373b167a9d1438b6bea9b7e19e5cea28a8ea96925d9a6b', 'e3_run_v1/test/multi_knight_ordinary_44/confusion_raw.csv': '581a928526db1d632e92832d27e7eb155d471a999030f2011c05057e6275abea', 'e3_run_v1/test/multi_knight_ordinary_44/confusion_normalized.csv': '0d3a35cd7290112b7d8252c7686539eb4884df209b7fdd5d72dc100a48155ddc', 'e3_run_v1/test/multi_knight_ordinary_44/checkpoint.json': 'e395a5d4f89c4dd2a57026fe1e33159304b7fd93210f6ce946f29311f82dd53c', 'e3_run_v1/test/multi_knight_ordinary_44/complete.json': 'c0fa8c69b73b7d79f0ec661209ab124bdbe8eded0b35d510b424fba253d58a78'}
TASKS=['binary','multi']; ARCH=['google_pretrained','google_random','efficient_pretrained']; SEEDS=[42,43,44]
NEW=[(t,m,s) for t in TASKS for m in ARCH[1:] for s in SEEDS]
ALL=[(t,m,s) for t in TASKS for m in ARCH for s in SEEDS]
PILOT=[(t,m,42) for t in TASKS for m in ARCH[1:]]
WORKERS=16; BATCH=32
def req(x,msg):
    if not x: raise RuntimeError(msg)
def rid(t,m,s): return f'{t}_{m}_{s}'
def control(t,s): return ROOT/'e3_run_v1/train'/f'{t}_knight_ordinary_{s}'
def runpath(o,t,m,s): return control(t,s) if m==ARCH[0] else o/'train'/rid(t,m,s)
def read(p): return e3.read(p)
def dump(p,x): e3.dump(p,x)
def sha(p): return e3.sha(p)
def src():
    req(P(sys.prefix).resolve()==ROOT/'.venv','Activate project .venv')
    for n,h in EXPECTED.items(): req(sha(E3/n)==h,f'E3 source mismatch {n}')
    req(sha(SOURCE)==e3.SOURCE_SHA,'Encoder source mismatch')
    req(sha(LOCK)==LOCK_SHA,'E3 lock mismatch')
    req(torch.__version__=='2.10.0+cu128' and torchvision.__version__=='0.25.0+cu128','Version mismatch')
    req(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),'CUDA BF16 unavailable')
    req(torch.cuda.get_device_name()=='NVIDIA GeForce RTX 5080','Different GPU')
    req(e3.cpus()>=WORKERS,'Fewer than 16 available CPU threads')
def verify_controls():
    hashes={l.split(maxsplit=1)[1].strip():l.split()[0] for l in LOCK.read_text().splitlines() if l.strip()}
    for t in TASKS:
        for s in SEEDS:
            d=control(t,s)
            for n in ['best.pt','config.json','complete.json']:
                p=d/n; req(sha(p)==hashes[str(p.relative_to(ROOT))],f'Control mismatch {p}')
            for n in ['history.tsv','model_info.json','class_weights.json']:
                p=d/n; req(sha(p)==CONTROL_EVIDENCE[str(p.relative_to(ROOT))],f'Control evidence mismatch {p}')
            cfg=read(d/'config.json')
            req(cfg['task']==t and cfg['seed']==s and cfg['method']=='knight' and cfg['pretrained'] and not cfg['weighted'] and cfg['workers']==WORKERS and cfg['epochs']==25 and cfg['batch']==BATCH and cfg['lr']==1e-4 and cfg['code']==EXPECTED,'Control config mismatch')
def cache(split):
    d=e3.cachecheck(C,split,F)
    meta=read(d/'complete.json')
    for n in ['ids.json','knight.npy']: req(sha(d/n)==meta['files'][n],f'Cache mismatch {split}/{n}')
    a=np.load(d/'knight.npy',mmap_mode='r')
    req(a.dtype==np.uint8 and a.shape==(len(e3.ids_for(F,split)),224,224,3),'Bad cache shape')
def factory(m,k,initial=True):
    if m.startswith('google'):
        return original.make_model('knight',k,pretrained=(initial and m==ARCH[0]))
    from torchvision.models import efficientnet_v2_s, EfficientNet_V2_S_Weights
    net=efficientnet_v2_s(weights=EfficientNet_V2_S_Weights.IMAGENET1K_V1 if initial else None,dropout=.2)
    net.classifier[1]=torch.nn.Linear(net.classifier[1].in_features,k)
    return net
def plan(o):
    p=read(o/'plan.json'); req(p['script_sha256']==sha(P(__file__)),'E5 script changed; new output required'); return p
def init(o):
    req(not o.exists(),'Output already exists')
    src(); e3.check(F); verify_controls()
    for s in ['train','validation']: cache(s)
    # Download official weights before the timed training runs, not during them.
    for m in [ARCH[0],ARCH[2]]:
        net=factory(m,2); del net
    o.mkdir()
    from torchvision.models import GoogLeNet_Weights, EfficientNet_V2_S_Weights
    cache_dir=P(torch.hub.get_dir())/'checkpoints'
    weights={w.url:sha(cache_dir/w.url.rsplit('/',1)[-1]) for w in [GoogLeNet_Weights.IMAGENET1K_V1,EfficientNet_V2_S_Weights.IMAGENET1K_V1]}
    dump(o/'environment.json',dict(torch=torch.__version__,torchvision=torchvision.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),gpu_bytes=torch.cuda.get_device_properties(0).total_memory,cpu_threads=e3.cpus(),weight_file_sha256=weights))
    (o/'pip_freeze.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))
    (o/'nvidia_smi.txt').write_text(subprocess.check_output(['nvidia-smi'],text=True))
    dump(o/'plan.json',dict(script_sha256=sha(P(__file__)),frozen=e3.FROZEN_SHA,e3_code=EXPECTED,control_lock=LOCK_SHA,
         tasks=TASKS,architectures=ARCH,seeds=SEEDS,epochs=25,batch=BATCH,workers=WORKERS,lr=1e-4,dropout=.2,
         precision='BF16 autocast FP32 parameters',optimizer='Adam defaults',loss='ordinary CE',selection='first maximum validation macro-F1',
         scratch_init='E3 factory weights=None init_weights=False (PyTorch default layer initialization)',
         efficient_weights='ImageNet1K_V1',efficient_stochastic_depth=.2,
         pilot='2048 train / 512 validation records without replacement, seed42, one epoch; excluded',
         convergence='fixed 25 epochs, report curves and first best epoch; no automatic extension or test tuning',
         benchmark='seed42, validation inputs, batch1/32, 50 warmups and 200 timed forwards per repeat, 5 repeats; encoding all tasks shared sample; fresh training-step probe',
         runs=[rid(*x) for x in NEW]))
    print('INIT PASS',flush=True)
def subset(ds,n,seed):
    ix=np.random.default_rng(seed).choice(len(ds),min(n,len(ds)),replace=False); ds.indices=ds.indices[ix]; ds.y=ds.y[ix]; return ix
def train_one(o,t,m,s,pilot):
    plan(o); src(); e3.check(F)
    out=o/('pilot' if pilot else 'train')/rid(t,m,s); out.mkdir(parents=True,exist_ok=False)
    cfg=dict(task=t,method='knight',architecture=m,pretrained=m!=ARCH[1],weighted=False,seed=s,epochs=1 if pilot else 25,batch=BATCH,lr=1e-4,workers=WORKERS,device='cuda',pilot=pilot,dropout=.2,selection='validation_macro_f1',frozen=e3.FROZEN_SHA,code=EXPECTED,e5_sha=sha(P(__file__)))
    dump(out/'config.json',cfg)
    device=e3.setup(s,'cuda'); torch.cuda.synchronize(); start=time.perf_counter()
    tr,_=e3.data(F,C,t,'train','knight'); va,vr=e3.data(F,C,t,'validation','knight')
    if pilot:
        subset(tr,2048,s); ix=subset(va,512,s+1); vr=[vr[i] for i in ix]
    k=len(e3.LABELS[t]); counts=np.bincount(tr.y,minlength=k)
    dump(out/'class_weights.json',dict(labels=e3.LABELS[t],counts=counts.tolist(),weights=[1.]*k))
    if m==ARCH[2]:
        env=read(o/'environment.json'); from torchvision.models import EfficientNet_V2_S_Weights
        url=EfficientNet_V2_S_Weights.IMAGENET1K_V1.url
        req(sha(P(torch.hub.get_dir())/'checkpoints'/url.rsplit('/',1)[-1])==env['weight_file_sha256'][url],'EfficientNet weight file changed')
    net=factory(m,k).to(device)
    opt=torch.optim.Adam(net.parameters(),lr=1e-4)
    loss=torch.nn.CrossEntropyLoss(weight=torch.ones(k,device=device))
    tl=e3.loader(tr,BATCH,True,s,WORKERS); vl=e3.loader(va,BATCH,False,s,WORKERS)
    best=-1.; history=[]
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(1,cfg['epochs']+1):
        torch.cuda.synchronize(); et=time.perf_counter(); net.train(); total=0.; n=0
        for x,y in tl:
            y=y.to(device,non_blocking=True); opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16): l=loss(e3.forward(net,x,device),y)
            if not torch.isfinite(l): raise RuntimeError('Nonfinite loss')
            l.backward(); opt.step(); total+=float(l.detach())*len(y); n+=len(y)
        y,p=e3.predict(net,vl,device); metrics,_=e3.metrics(y,p,k); torch.cuda.synchronize()
        row=dict(epoch=epoch,train_batch_weighted_loss=total/n,val_macro_f1=metrics['macro_f1'],val_accuracy=metrics['accuracy'],seconds=time.perf_counter()-et)
        history.append(row); e3.tsv(out/'history.tsv',history); print(row,flush=True)
        if metrics['macro_f1']>best:
            best=metrics['macro_f1']; torch.save(dict(state=net.state_dict(),config=cfg,epoch=epoch),out/'best.pt'); bestp=p; besty=y
    e3.save_predictions(out,vr,besty,bestp,t)
    dump(out/'model_info.json',dict(total_parameters=sum(x.numel() for x in net.parameters()),trainable_parameters=sum(x.numel() for x in net.parameters() if x.requires_grad),peak_cuda_bytes=torch.cuda.max_memory_allocated(),peak_reserved_cuda_bytes=torch.cuda.max_memory_reserved(),torch=torch.__version__,cuda=torch.version.cuda))
    e3.check(F)
    dump(out/'complete.json',dict(seconds=time.perf_counter()-start,best_validation_macro_f1=best))
    receipt(out,['best.pt','config.json','complete.json','history.tsv','model_info.json','class_weights.json','predictions.tsv','metrics.json'])
def receipt(d,names): dump(d/'receipt.json',{n:sha(d/n) for n in names})
def verified(d):
    q=read(d/'receipt.json')
    req(bool(q),'Empty receipt')
    for n,h in q.items(): req(sha(d/n)==h,f'Receipt mismatch {d/n}')
def launch(o,stage,items,subfolder):
    plan(o); src()
    for t,m,s in items:
        d=o/subfolder/rid(t,m,s)
        if d.exists():
            req((d/'receipt.json').exists(),f'Incomplete {d}; move it aside before retry')
            verified(d); print('Verified, skipping',d,flush=True); continue
        subprocess.run([sys.executable,str(P(__file__).resolve()),stage,'--out',str(o),'--task',t,'--architecture',m,'--seed',str(s)],check=True)
def review(o):
    plan(o); req(not (o/'model_lock.json').exists(),'Review already locked'); verify_controls(); rr=[]
    for t,m,s in ALL:
        d=runpath(o,t,m,s)
        if m!=ARCH[0]: verified(d)
        hist=e3.rows(d/'history.tsv'); req(len(hist)==25,'Expected 25 epochs')
        scores=np.array([float(x['val_macro_f1']) for x in hist]); secs=np.array([float(x['seconds']) for x in hist]); j=int(scores.argmax())
        req(abs(scores[j]-read(d/'complete.json')['best_validation_macro_f1'])<1e-12,'Best validation mismatch')
        rr.append(dict(task=t,architecture=m,seed=s,best_epoch=j+1,best_val_macro_f1=float(scores[j]),epoch1=float(scores[0]),epoch25=float(scores[-1]),last5_best=float(scores[-5:].max()),best_first20=float(scores[:20].max()),seconds_to_best=float(secs[:j+1].sum()),total_epoch_seconds=float(secs.sum()),best_last5=bool(j>=20)))
    e3.tsv(o/'convergence.tsv',rr)
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    for t in TASKS:
        fig,ax=plt.subplots(1,2,figsize=(12,4))
        for m in ARCH:
            for s in SEEDS:
                hist=e3.rows(runpath(o,t,m,s)/'history.tsv'); yy=[float(x['val_macro_f1'])*100 for x in hist]
                for a,xx in zip(ax,[range(1,26),np.cumsum([float(x['seconds']) for x in hist])/60]):
                    a.plot(xx,yy,label=m if s==42 else None,alpha=.85 if s==42 else .4)
        ax[0].set_xlabel('Epoch'); ax[1].set_xlabel('Cumulative epoch time (min)')
        for a in ax: a.set_ylabel('Validation macro-F1 (%)'); a.legend(fontsize=8); a.grid(alpha=.2)
        fig.tight_layout(); fig.savefig(o/f'convergence_{t}.png',dpi=180); plt.close(fig)
    print('Validation-only convergence evidence saved. Fixed budget, no test inspected here.',flush=True)
def lock(o):
    plan(o); src(); e3.check(F); verify_controls()
    req(not (o/'model_lock.json').exists(),'Model lock already exists')
    req((o/'convergence.tsv').exists(),'Run review first')
    q={}
    for t,m,s in ALL:
        d=runpath(o,t,m,s)
        if m!=ARCH[0]: verified(d)
        for n in ['best.pt','config.json','complete.json','history.tsv','model_info.json','class_weights.json']:
            p=d/n; q[str(p.relative_to(ROOT))]=sha(p)
    q[str((o/'plan.json').relative_to(ROOT))]=sha(o/'plan.json')
    q[str((o/'convergence.tsv').relative_to(ROOT))]=sha(o/'convergence.tsv')
    q[str((o/'environment.json').relative_to(ROOT))]=sha(o/'environment.json')
    dump(o/'model_lock.json',q); print('LOCK PASS',len(q),'files',flush=True)
def checklock(o):
    plan(o); q=read(o/'model_lock.json'); req(len(q)==111,'Unexpected lock length')
    for n,h in q.items(): req(sha(ROOT/n)==h,f'Lock mismatch {n}')
def restore(o,t,m,s,device):
    d=runpath(o,t,m,s); cfg=read(d/'config.json')
    net=factory(m,len(e3.LABELS[t]),initial=False).to(device)
    ck=torch.load(d/'best.pt',map_location=device,weights_only=True); req(ck['config']==cfg,'Checkpoint config mismatch')
    net.load_state_dict(ck['state']); return net
def evaluate_one(o,t,m,s):
    plan(o); src(); checklock(o); e3.check(F)
    d=o/'test'/rid(t,m,s); d.mkdir(parents=True,exist_ok=False)
    ds,rr=e3.data(F,C,t,'test','knight'); device=e3.setup(s,'cuda'); net=restore(o,t,m,s,device)
    y,p=e3.predict(net,e3.loader(ds,BATCH,False,s,WORKERS),device); req(np.array_equal(y,ds.y),'Test labels mismatch')
    e3.save_predictions(d,rr,y,p,t)
    dump(d/'checkpoint.json',dict(sha256=sha(runpath(o,t,m,s)/'best.pt')))
    e3.check(F); dump(d/'complete.json',dict(records=len(rr)))
    receipt(d,['metrics.json','predictions.tsv','per_class.tsv','confusion_raw.csv','confusion_normalized.csv','checkpoint.json','complete.json'])
def evaluate(o):
    checklock(o); src(); e3.check(F); cache('test')
    # Copy already evaluated E3 controls; verify provenance and record order.
    for t in TASKS:
        for s in SEEDS:
            d=o/'test'/rid(t,ARCH[0],s); old=ROOT/'e3_run_v1/test'/f'{t}_knight_ordinary_{s}'
            if d.exists(): verified(d); continue
            for n in ['metrics.json','predictions.tsv','per_class.tsv','confusion_raw.csv','confusion_normalized.csv','checkpoint.json','complete.json']:
                p=old/n; req(sha(p)==CONTROL_EVIDENCE[str(p.relative_to(ROOT))],f'E3 test evidence mismatch {p}')
            req(read(old/'checkpoint.json')['sha256']==sha(control(t,s)/'best.pt'),'Control test provenance mismatch')
            rr=e3.rows(old/'predictions.tsv'); expected=e3.manifest(F,t,'test')
            req(len(rr)==len(expected) and all(all(x[k]==v for k,v in y.items()) for x,y in zip(rr,expected)),'Control test record mismatch')
            shutil.copytree(old,d); receipt(d,['metrics.json','predictions.tsv','per_class.tsv','confusion_raw.csv','confusion_normalized.csv','checkpoint.json','complete.json'])
    launch(o,'eval-child',NEW,'test')
def sync(): torch.cuda.synchronize()
def stats(xs):
    x=np.asarray(xs); return dict(mean=float(x.mean()),median=float(np.median(x)),p95=float(np.percentile(x,95)),sd=float(x.std(ddof=1)) if len(x)>1 else 0.)
def encode_array(cls,seq):
    e=cls(seq=e3.clean(seq)); a=np.asarray(e.image.resize((224,224),Image.Resampling.BILINEAR)).copy(); e.image.close(); return a
def encode_bench(o):
    plan(o); d=o/'benchmark'; d.mkdir(exist_ok=True)
    p=d/'encoding.json'
    if p.exists(): req((d/'encoding_samples.tsv').exists(),'Incomplete encoding benchmark'); return
    ids=e3.ids_for(F,'validation'); chosen=np.random.default_rng(42).choice(ids,512,replace=False).tolist()
    seqs=e3.fasta(F/'dataset/sequences.fasta'); cls=e3.load_knight(str(SOURCE))
    cache_folder=e3.cachecheck(C,'validation',F); cache_ids=read(cache_folder/'ids.json'); pos={s:i for i,s in enumerate(cache_ids)}
    images=np.load(cache_folder/'knight.npy',mmap_mode='r')
    for i in chosen[:32]:
        req(np.array_equal(encode_array(cls,seqs[i]),images[pos[i]]),'Encoding pixel equivalence failed')
    del images
    rr=[]
    for rep in range(5):
        for i in chosen:
            start=time.perf_counter(); arr=encode_array(cls,seqs[i]); sec=time.perf_counter()-start
            rr.append(dict(repeat=rep+1,sequence_id=i,length=len(seqs[i]),milliseconds=sec*1000))
    e3.tsv(d/'encoding_samples.tsv',rr); dump(p,dict(unique=512,repeats=5,serial_cpu=True,includes='clean+native raster+bilinear resize+numpy copy; no file I/O',ms=stats([x['milliseconds'] for x in rr]),proteins_per_second=1000/np.mean([x['milliseconds'] for x in rr])))
def bench_one(o,t,m,s):
    plan(o); src(); checklock(o); e3.check(F)
    d=o/'benchmark'/rid(t,m,s); d.mkdir(parents=True,exist_ok=False)
    device=e3.setup(s,'cuda'); net=restore(o,t,m,s,device); net.eval()
    ds,rr=e3.data(F,C,t,'validation','knight')
    ix=np.random.default_rng(42).choice(len(ds),256,replace=False)
    x=torch.stack([ds[int(i)][0] for i in ix]); sync()
    rrtime=[]; memory=[]
    # One fixed GPU batch at a time; H2D excluded from the model-only timing.
    for b in [1,32]:
        q=x[:b].to(device); torch.cuda.empty_cache(); sync()
        def infer():
            with torch.autocast('cuda',dtype=torch.bfloat16):
                return net(q)
        with torch.inference_mode():
            for j in range(50): infer()
            sync(); torch.cuda.reset_peak_memory_stats()
            for rep in range(5):
                for j in range(200):
                    sync(); st=time.perf_counter(); infer(); sync()
                    rrtime.append(dict(batch=b,repeat=rep+1,iteration=j+1,ms=(time.perf_counter()-st)*1000))
            memory.append(dict(batch=b,allocated_bytes=torch.cuda.max_memory_allocated(),reserved_bytes=torch.cuda.max_memory_reserved()))
        del q
    # End-to-end serial single-protein: encode, normalize, H2D, logits+softmax, D2H.
    cls=e3.load_knight(str(SOURCE)); seqs=e3.fasta(F/'dataset/sequences.fasta')
    mean=torch.tensor([.485,.456,.406])[:,None,None]; std=torch.tensor([.229,.224,.225])[:,None,None]
    ids=[rr[int(i)]['sequence_id'] for i in ix]; end=[]
    with torch.inference_mode():
        for j,i in enumerate(ids[:32]+ids):
            sync(); st=time.perf_counter(); a=encode_array(cls,seqs[i]); q=((torch.from_numpy(a).permute(2,0,1).float()/255-mean)/std).unsqueeze(0).to(device)
            with torch.autocast('cuda',dtype=torch.bfloat16): p=net(q).float().softmax(1).cpu()
            sync()
            if j>=32: end.append(dict(sequence_id=i,length=len(seqs[i]),ms=(time.perf_counter()-st)*1000))
    e3.tsv(d/'forward_samples.tsv',rrtime); e3.tsv(d/'end_to_end_samples.tsv',end)
    # Free inference sample allocation before matched training-step memory probe.
    del x,q,p,net; torch.cuda.empty_cache(); sync()
    net=restore(o,t,m,s,device); net.train(); opt=torch.optim.Adam(net.parameters(),lr=1e-4); loss=torch.nn.CrossEntropyLoss()
    tr,_=e3.data(F,C,t,'train','knight'); ix=np.random.default_rng(42).choice(len(tr),32*40,replace=False)
    def step(j):
        batch=[tr[int(i)] for i in ix[j*32:(j+1)*32]]
        x=torch.stack([v[0] for v in batch]).to(device); y=torch.tensor([v[1] for v in batch],device=device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16): l=loss(net(x),y)
        req(bool(torch.isfinite(l)),'Nonfinite probe loss'); l.backward(); opt.step(); sync()
    for j in range(10): step(j)
    torch.cuda.reset_peak_memory_stats(); times=[]
    for j in range(10,40):
        st=time.perf_counter(); step(j); times.append((time.perf_counter()-st)*1000)
    training=dict(allocated_bytes=torch.cuda.max_memory_allocated(),reserved_bytes=torch.cuda.max_memory_reserved(),ms=stats(times),steps=30,warmup=10,includes='serial CPU cached data normalization+H2D+forward/backward/Adam; disposable checkpoint copy')
    dump(d/'benchmark.json',dict(task=t,architecture=m,seed=s,forward=[dict(batch=b,**stats([q['ms'] for q in rrtime if q['batch']==b]),proteins_per_second=b*1000/np.mean([q['ms'] for q in rrtime if q['batch']==b])) for b in [1,32]],inference_memory=memory,end_to_end_ms=stats([v['ms'] for v in end]),training_probe=training,checkpoint_bytes=(runpath(o,t,m,s)/'best.pt').stat().st_size,checkpoint_sha256=sha(runpath(o,t,m,s)/'best.pt')))
    receipt(d,['benchmark.json','forward_samples.tsv','end_to_end_samples.tsv'])
def summarize(o):
    checklock(o); e3.check(F); rr=[]; costs=[]
    for t,m,s in ALL:
        d=runpath(o,t,m,s); ev=o/'test'/rid(t,m,s); verified(ev); q=read(ev/'metrics.json'); info=read(d/'model_info.json'); c=read(d/'complete.json')
        rr.append(dict(task=t,architecture=m,seed=s,accuracy=q['accuracy'],macro_f1=q['macro_f1'],weighted_f1=q['weighted_f1'],pvp_f1=q.get('pvp_f1',''),best_val_macro_f1=c['best_validation_macro_f1'],training_seconds=c['seconds'],total_parameters=info['total_parameters'],trainable_parameters=info['trainable_parameters'],training_peak_allocated_bytes=info['peak_cuda_bytes'],training_peak_reserved_bytes=info.get('peak_reserved_cuda_bytes','')))
    e3.tsv(o/'runs.tsv',rr)
    agg=[]
    for t in TASKS:
        for m in ARCH:
            sub=[v for v in rr if v['task']==t and v['architecture']==m]
            a=dict(task=t,architecture=m,n=3)
            for key in ['accuracy','macro_f1','weighted_f1','best_val_macro_f1','training_seconds']:
                x=np.array([v[key] for v in sub]); a[key+'_mean']=float(x.mean()); a[key+'_sd']=float(x.std(ddof=1))
            a['total_parameters']=sub[0]['total_parameters']; a['trainable_parameters']=sub[0]['trainable_parameters']; agg.append(a)
            b=o/'benchmark'/rid(t,m,42); verified(b); q=read(b/'benchmark.json')
            costs.append(dict(task=t,architecture=m,seed=42,parameters=a['total_parameters'],checkpoint_bytes=q['checkpoint_bytes'],batch1_mean_ms=q['forward'][0]['mean'],batch1_p95_ms=q['forward'][0]['p95'],batch32_mean_ms=q['forward'][1]['mean'],batch32_p95_ms=q['forward'][1]['p95'],batch32_proteins_s=q['forward'][1]['proteins_per_second'],batch1_peak_allocated_bytes=q['inference_memory'][0]['allocated_bytes'],batch1_peak_reserved_bytes=q['inference_memory'][0]['reserved_bytes'],batch32_peak_allocated_bytes=q['inference_memory'][1]['allocated_bytes'],batch32_peak_reserved_bytes=q['inference_memory'][1]['reserved_bytes'],end_to_end_mean_ms=q['end_to_end_ms']['mean'],end_to_end_p95_ms=q['end_to_end_ms']['p95'],training_probe_peak_allocated_bytes=q['training_probe']['allocated_bytes'],training_probe_peak_reserved_bytes=q['training_probe']['reserved_bytes'],training_probe_mean_ms=q['training_probe']['ms']['mean']))
    e3.tsv(o/'mean_sd.tsv',agg); e3.tsv(o/'efficiency.tsv',costs)
    delta=[]
    for t in TASKS:
        for m in ARCH[1:]:
            for s in SEEDS:
                a=next(x for x in rr if (x['task'],x['architecture'],x['seed'])==(t,m,s)); b=next(x for x in rr if (x['task'],x['architecture'],x['seed'])==(t,ARCH[0],s))
                delta.append(dict(task=t,architecture=m,seed=s,delta_macro_f1_pp=100*(a['macro_f1']-b['macro_f1']),delta_accuracy_pp=100*(a['accuracy']-b['accuracy'])))
    e3.tsv(o/'paired_seed_deltas.tsv',delta)
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    for t in TASKS:
        sub=[a for a in agg if a['task']==t]; fig,ax=plt.subplots(figsize=(8,4))
        ax.bar(range(3),[100*a['macro_f1_mean'] for a in sub],yerr=[100*a['macro_f1_sd'] for a in sub],capsize=5)
        ax.set_xticks(range(3),['GoogLeNet\npretrained','GoogLeNet\nrandom','EfficientNetV2-S\npretrained']); ax.set_ylabel('Test macro-F1 (%)'); ax.set_ylim(bottom=0); fig.tight_layout(); fig.savefig(o/f'macro_f1_{t}.png',dpi=180); plt.close(fig)
    print('SUMMARY PASS',flush=True)
def package(o):
    checklock(o); req((o/'efficiency.tsv').exists() and (o/'mean_sd.tsv').exists(),'Summarize first')
    dest=ROOT/(o.name+'_results.zip'); req(not dest.exists(),'Archive exists')
    with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for p in sorted(o.rglob('*')):
            if p.is_file() and p.suffix!='.pt': z.write(p,p.relative_to(ROOT))
        for p in sorted((ROOT/'e5_logs').glob('*.log')): z.write(p,p.relative_to(ROOT))
        for p in [P(__file__).resolve(),P(__file__).resolve().with_name('README.md')]: z.write(p,p.relative_to(ROOT))
        for t in TASKS:
            for s in SEEDS:
                d=control(t,s)
                for n in ['config.json','complete.json','history.tsv','model_info.json','class_weights.json']: z.write(d/n,(d/n).relative_to(ROOT))
    print(dest,flush=True)
def main():
    p=argparse.ArgumentParser(); p.add_argument('stage',choices=['init','pilot','train','review','lock','evaluate','benchmark','summarize','package','pilot-child','train-child','eval-child','bench-child']); p.add_argument('--out',default='e5_run_v1'); p.add_argument('--task',choices=TASKS); p.add_argument('--architecture',choices=ARCH); p.add_argument('--seed',type=int,choices=SEEDS,default=42); a=p.parse_args(); o=P(a.out).resolve()
    req(o.parent==ROOT and o.name.startswith('e5_run_'),'Output must be e5_run_* in project root')
    stage=a.stage
    if stage=='init': init(o)
    elif stage=='pilot': launch(o,'pilot-child',PILOT,'pilot')
    elif stage=='train':
        for x in PILOT: verified(o/'pilot'/rid(*x))
        launch(o,'train-child',NEW,'train')
    elif stage=='review': review(o)
    elif stage=='lock': lock(o)
    elif stage=='evaluate': evaluate(o)
    elif stage=='benchmark':
        checklock(o); encode_bench(o); launch(o,'bench-child',[(t,m,42) for t in TASKS for m in ARCH],'benchmark')
    elif stage=='summarize': summarize(o)
    elif stage=='package': package(o)
    else:
        req(a.task and a.architecture,'Child args missing')
        x=(a.task,a.architecture,a.seed)
        if stage=='pilot-child':
            req(x in PILOT,'Not a pilot run'); train_one(o,*x,True)
        elif stage=='train-child':
            req(x in NEW,'Not a full run'); train_one(o,*x,False)
        elif stage=='eval-child':
            req(x in NEW,'Not a new evaluation'); evaluate_one(o,*x)
        elif stage=='bench-child':
            req(a.seed==42,'Benchmark seed fixed'); bench_one(o,*x)
if __name__=='__main__': main()
