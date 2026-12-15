#!/usr/bin/env python3
"""E4 orchestration: reuse byte-identical E3 trainer and isolate derived caches."""
import argparse, csv, hashlib, importlib.util, itertools, json, math, os, random, re, shutil, statistics, subprocess, sys, time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
ROOT=Path.cwd(); HERE=Path(__file__).resolve().parent
FROZEN=ROOT/'e1_run_v3/frozen'; SOURCE=ROOT/'ProteoKnight-main/Dataset_Creation/SequenceEncoder.py'
E3=ROOT/'ProteoKnight_E3'; OLD=ROOT/'e3_cache_v1'; RUN3=ROOT/'e3_run_v1'
AA='ACDEFGHIKLMNPQRSTVWY'; SEEDS=(42,43,44); TASKS=('binary','multi'); SPLITS=('train','validation','test')
EXPECTED={'e3.py':'05668c0f40ee525542682926894da24097d7b10ab1e5ec57f9e40e944919105d','e2_encoders.py':'16cf4496107ec996670194d79295b52fa37c6f843b1b7465a38744a86efd0c46','fcgr.R':'2a9ea42a5bdeea17bfc6e624f379ff6e3cf623a9147cfe37a9ecf4983d97e26e','model.py':'189457a95b48ab1b97e0bb9ba8d819c56efbd19650eb95d745b6a01c777f9097'}
FROZEN_SHA='c2306b4fd243f2501e8af259d4cc0be8cc1fe1eff19a19511ab7b0d1ededf237'; SOURCE_SHA='4f14cc911292debb7f3d292f7bee0998e195a852a0fedd05d9a2cf3b9f95152e'
def digest(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def read(p): return json.loads(p.read_text())
def write(p,d):
    p.parent.mkdir(parents=True,exist_ok=True); tmp=p.with_name(p.name+'.tmp'); tmp.write_text(json.dumps(d,indent=2)+'\n'); tmp.replace(p)
def require(x,msg):
    if not x: raise RuntimeError(msg)
def table(p,rows):
    require(rows,f'Empty table: {p}'); p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t'); w.writeheader(); w.writerows(rows)
def records(p):
    with p.open() as f: return list(csv.DictReader(f,delimiter='\t'))
def perm(seed):
    # Reproducible derangement: no residue retains its original assignment.
    rng=random.Random(seed)
    while True:
        a=list(AA); rng.shuffle(a)
        if all(x!=y for x,y in zip(a,AA)): return ''.join(a)
def config(name,canvas=640,radius=15,point=2,palette=AA,angles=AA,mono=False):
    return dict(name=name,canvas=canvas,radius=radius,point=point,palette=palette,angles=angles,mono=mono,radius_ratio=radius/canvas,point_ratio=point/canvas)
VARIANTS=[config('original'),config('mono',mono=True),config('rgb_perm1',palette=perm(4101)),config('rgb_perm2',palette=perm(4102)),config('angle_perm1',angles=perm(4201)),config('angle_perm2',angles=perm(4202)),config('radius8',radius=8),config('radius30',radius=30),config('canvas320',canvas=320),config('canvas1280',canvas=1280),config('scale320',canvas=320,radius=7.5,point=1),config('scale1280',canvas=1280,radius=30,point=4)]
V={v['name']:v for v in VARIANTS}
def load_source():
    spec=importlib.util.spec_from_file_location('original_knight',SOURCE); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m.SequenceEncoder

def fasta():
    d={}; k=None; chunks=[]
    for line in (FROZEN/'dataset/sequences.fasta').read_text().splitlines():
        if line.startswith('>'):
            if k is not None: d[k]=''.join(chunks)
            k=line[1:].split()[0]; chunks=[]
        else: chunks.append(line.strip())
    if k is not None: d[k]=''.join(chunks)
    return d

def clean(s): return s.translate(str.maketrans('','','XBZJ'))
def hbytes(a): return hashlib.sha256(a).hexdigest()
# Worker globals initialized per pool; no CPU thread caps.
def init_worker(cfg):
    global C, COLORS, STEPS, MASK, OFF, SRC
    C=cfg; SRC=load_source(); base=SRC(seq='A').colors
    COLORS={a:((255,255,255) if C['mono'] else base[b]) for a,b in zip(AA,C['palette'])}
    STEPS={a:(int(C['radius']*math.cos(math.radians(18*C['angles'].index(a)))),-int(C['radius']*math.sin(math.radians(18*C['angles'].index(a))))) for a in AA}
    p=C['point']; m=Image.new('1',(2*p+1,2*p+1)); ImageDraw.Draw(m).ellipse((0,0,2*p,2*p),fill=1)
    OFF=[(i-p,j-p) for j in range(2*p+1) for i in range(2*p+1) if m.getpixel((i,j))]

def encode(item):
    i,sid,raw=item; s=clean(raw); n=C['canvas']; p=C['point']; x=y=n//2; seen=set(); resets=0; footprint=0
    im=Image.new('RGB',(n,n),'black'); draw=ImageDraw.Draw(im)
    for a in s:
        dx,dy=STEPS[a]; x+=dx; y+=dy
        if x<=0 or x>=n or y<=0 or y>=n: x=y=n//2; resets+=1
        seen.add((x,y)); draw.ellipse((x-p,y-p,x+p,y+p),fill=COLORS[a])
        if p<=x<n-p and p<=y<n-p: footprint+=len(OFF)
        else: footprint+=sum(0<=x+u<n and 0<=y+v<n for u,v in OFF)
    native=np.asarray(im); occupied=int(np.count_nonzero(np.any(native,axis=2))); resized=np.asarray(im.resize((224,224),Image.Resampling.BILINEAR))
    if C['name']=='original' and i<64 and s:
        require(np.array_equal(native,np.asarray(SRC(seq=s).image)),f'Original renderer mismatch {sid}')
    k=len(s)
    row=dict(sequence_id=sid,length=len(raw),encoded_length=k,clean_sha=hbytes(s.encode()),native_sha=hbytes(native.tobytes()),resized_sha=hbytes(resized.tobytes()),resets=resets,reset_fraction=resets/max(1,k),center_revisit=1-len(seen)/k if k else 0,pixel_overdraw=1-occupied/footprint if footprint else 0,occupied_pixels=occupied,footprint=footprint)
    return i,resized,row

def check_frozen():
    require(digest(FROZEN/'SHA256SUMS.json')==FROZEN_SHA,'Wrong E1 frozen manifest'); subprocess.run([sys.executable,str(FROZEN/'pipeline.py'),'check','--frozen',str(FROZEN)],check=True)
def check_code():
    for f,h in EXPECTED.items(): require(digest(E3/f)==h,f'E3 code differs: {f}; do not patch or continue')
    require(digest(SOURCE)==SOURCE_SHA,'Original source differs')
def baseline_names(): return [f'{t}_knight_ordinary_{s}' for t in TASKS for s in SEEDS]
def check_controls():
    require(digest(ROOT/'E3_locked_models_v1.sha256')=='47d260abce1a67a80d883b3390312496f80b21d7593ea57bee0ebba40a7d262f','E3 model lock differs from uploaded archive')
    locks={line.split(maxsplit=1)[1].strip():line.split()[0] for line in (ROOT/'E3_locked_models_v1.sha256').read_text().splitlines() if line.strip()}
    for name in baseline_names():
        for file in ('best.pt','complete.json','config.json'):
            p=RUN3/'train'/name/file; require(digest(p)==locks[str(p.relative_to(ROOT))],f'E3 control changed: {p}')
        cfg=read(RUN3/'train'/name/'config.json'); require(cfg['epochs']==25 and cfg['batch']==32 and cfg['lr']==.0001 and cfg['pretrained'] and not cfg['weighted'] and cfg['code']==EXPECTED,'Unexpected E3 control recipe')
def cache_info(split):
    d=OLD/split; meta=read(d/'complete.json'); ids=read(d/'ids.json'); require(meta['frozen']==FROZEN_SHA and meta['source']==SOURCE_SHA,'Old cache provenance mismatch')
    require(all(EXPECTED[k]==h for k,h in meta['code'].items()),'Old cache code mismatch')
    require(digest(d/'ids.json')==meta['files']['ids.json'],'Old IDs checksum mismatch')
    target={r['sequence_id'] for t in TASKS for r in records(FROZEN/f'dataset/{t}_{split}.tsv')}; require(len(ids)==len(set(ids)) and set(ids)==target,'Old cache IDs differ from E1')
    a=np.load(d/'knight.npy',mmap_mode='r'); require(a.dtype==np.uint8 and a.shape in ((len(ids),224,224,3),(len(ids),3,224,224)),f'Unsupported original cache shape/dtype {a.shape} {a.dtype}')
    return d,meta,ids,a

def layout(im,a): return im if a.shape[-1]==3 else im.transpose(2,0,1)
def validate_baseline_sample(split,seqs):
    d,meta,ids,a=cache_info(split); init_worker(V['original']); indices=random.Random(44).sample(range(len(ids)),min(64,len(ids)))
    for i in indices:
        _,im,_=encode((i,ids[i],seqs[ids[i]])); require(np.array_equal(layout(im,a),a[i]),f'Baseline pixel mismatch {split} {ids[i]}')
    print('Baseline cache sample PASS',split,flush=True)

def summary_rows(rows,variant,split):
    groups={'all':rows}; bins=[(0,100,'<=100'),(101,250,'101-250'),(251,500,'251-500'),(501,1000,'501-1000'),(1001,10**12,'>1000')]
    for lo,hi,b in bins: groups[b]=[r for r in rows if lo<=r['length']<=hi]
    result=[]
    for b,rr in groups.items():
        if not rr: continue
        out=dict(variant=variant,split=split,length_bin=b,n=len(rr),mean_resets=statistics.mean(r['resets'] for r in rr),any_reset_fraction=statistics.mean(r['resets']>0 for r in rr),mean_reset_fraction=statistics.mean(r['reset_fraction'] for r in rr),mean_center_revisit=statistics.mean(r['center_revisit'] for r in rr),mean_pixel_overdraw=statistics.mean(r['pixel_overdraw'] for r in rr),mean_occupied_pixels=statistics.mean(r['occupied_pixels'] for r in rr))
        for stage in ('native','resized'):
            h=defaultdict(set)
            for r in rr: h[r[stage+'_sha']].add(r['clean_sha'])
            out[stage+'_distinct_hashes']=len(h); out[stage+'_collision_groups_distinct_clean']=sum(len(v)>1 for v in h.values()); out[stage+'_collision_pairs_distinct_clean']=sum(len(v)*(len(v)-1)//2 for v in h.values())
        result.append(out)
    return result

def prepare(out,name,split,seqs):
    cfg=V[name]; old,meta,ids,ref=cache_info(split); stats=out/'encoding'/name/split; d=out/'cache'/name/split; arr=d/'knight.npy'; receipt=stats/'complete.json'
    if receipt.exists() and (name=='original' or arr.exists()):
        r=read(receipt); require(r['config']==cfg and digest(stats/'per_sequence.tsv')==r['stats_sha'] and digest(stats/'summary.tsv')==r['summary_sha'],'Cache stats changed')
        if name!='original': require(digest(arr)==r['array_sha'] and read(d/'complete.json')['files']['knight.npy']==r['array_sha'],'Derived cache corrupted')
        return
    start=time.monotonic(); stats.mkdir(parents=True,exist_ok=True)
    if name!='original':
        require(shutil.disk_usage(out).free>ref.nbytes+2*1024**3,'Insufficient disk for next cache; move unrelated files to another disk')
        d.mkdir(parents=True,exist_ok=True); require(not arr.exists(),f'Incomplete array {arr}; move cache directory aside before retry')
        for f in meta['files']:
            if f!='knight.npy':
                link=d/f
                if not link.exists(): link.symlink_to((old/f).resolve())
                require(link.is_symlink() and link.resolve()==(old/f).resolve(),f'Unexpected cache path {link}')
        a=np.lib.format.open_memmap(arr,mode='w+',dtype=ref.dtype,shape=ref.shape)
    rows=[]
    with ProcessPoolExecutor(max_workers=os.cpu_count(),initializer=init_worker,initargs=(cfg,)) as pool:
        jobs=((i,sid,seqs[sid]) for i,sid in enumerate(ids))
        while batch:=list(itertools.islice(jobs,1024)):
            for i,img,row in pool.map(encode,batch,chunksize=16):
                if name=='original': require(np.array_equal(layout(img,ref),ref[i]),f'Baseline mismatch {split} {ids[i]}')
                else: a[i]=layout(img,ref)
                rows.append(row)
                if (i+1)%5000==0: print(name,split,i+1,'/',len(ids),flush=True)
    table(stats/'per_sequence.tsv',rows); table(stats/'summary.tsv',summary_rows(rows,name,split))
    if name!='original':
        a.flush(); del a; ah=digest(arr); derived=dict(meta); derived['files']=dict(meta['files'],**{'knight.npy':ah}); derived['seconds']=time.monotonic()-start
        # E3 schema retained for trainer compatibility. E4 provenance is explicit here and in separate receipt.
        write(d/'complete.json',derived)
    else: ah=digest(old/'knight.npy'); require(ah==meta['files']['knight.npy'],'Original array checksum mismatch')
    if receipt.exists(): require(read(receipt)['array_sha']==ah,'Regenerated cache changed')
    write(receipt,dict(config=cfg,split=split,n=len(ids),array_sha=ah,stats_sha=digest(stats/'per_sequence.tsv'),summary_sha=digest(stats/'summary.tsv'),seconds=time.monotonic()-start,base_cache_meta_sha=digest(old/'complete.json'),e4_code_sha=digest(Path(__file__))))
    print('Prepared',name,split,flush=True)

def command(out,log,args):
    p=out/'logs'/log; p.parent.mkdir(parents=True,exist_ok=True); require(not p.exists(),f'Log exists: {p}; preserve failed log by renaming before retry')
    cmd=['/usr/bin/time','-v',sys.executable,'-u',str(E3/'e3.py'),*map(str,args)]
    with p.open('w') as f:
        proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        for line in proc.stdout: print(line,end='',flush=True); f.write(line); f.flush()
        require(proc.wait()==0,f'E3 command failed; see {p}')

def new_names(): return [(v['name'],t,s,f'{t}_{v["name"]}_{s}') for v in VARIANTS[1:] for t in TASKS for s in SEEDS]
def plan(out):
    return dict(variants=VARIANTS,tasks=TASKS,seeds=SEEDS,loss='ordinary CE',epochs=25,batch=32,lr=.0001,baseline=baseline_names(),new_runs=[n for _,_,_,n in new_names()],e3_code=EXPECTED,e4_code=digest(Path(__file__)),control_test_hashes=digest(HERE/'control_test_hashes.json'),frozen=FROZEN_SHA)
def verify_plan(out): require(read(out/'plan.json')==json.loads(json.dumps(plan(out))),'Plan or code changed; use new experiment directory')
def train_receipt(out,name,t,s,n):
    d=out/'train'/n; cfg=read(d/'config.json'); base=read(RUN3/'train'/f'{t}_knight_ordinary_{s}'/'config.json')
    require(cfg==base,f'Training configuration differs from E3 {n}')
    return dict(variant=name,task=t,seed=s,files={f:digest(d/f) for f in ('best.pt','config.json','complete.json')},caches={sp:read(out/'encoding'/name/sp/'complete.json')['array_sha'] for sp in SPLITS[:2]})
def clear_cache(out,name,splits):
    for sp in splits:
        p=out/'cache'/name/sp/'knight.npy'
        if p.exists(): require(not p.is_symlink(),'Refusing to delete symlink array'); p.unlink()

def preflight(out):
    require(not out.exists(),'Preflight output already exists; use same directory for next stages'); check_frozen(); check_code(); check_controls()
    import torch, torchvision
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),'CUDA/BF16 unavailable'); require(torch.__version__=='2.10.0+cu128' and torchvision.__version__=='0.25.0+cu128','Environment differs from E3')
    print(torch.__version__,torchvision.__version__,torch.cuda.get_device_name(), 'CPUs',os.cpu_count(),flush=True)
    import PIL
    require(np.__version__=='2.5.5' and PIL.__version__=='13.0.0','NumPy/Pillow differs from E3')
    require(shutil.disk_usage(ROOT).free>=15*1024**3,'Need at least 15 GiB free before E4; 20 GiB recommended')
    seqs=fasta(); [validate_baseline_sample(sp,seqs) for sp in SPLITS[:2]]
    out.mkdir(); write(out/'plan.json',plan(out)); print('Preflight PASS',flush=True)

def pilot(out):
    seqs=fasta(); name='mono'; [prepare(out,name,sp,seqs) for sp in SPLITS[:2]]
    for t in TASKS:
        n=f'pilot_{t}_mono'; command(out,n+'.log',['train','--cache',out/'cache'/name,'--task',t,'--method','knight','--epochs',1,'--pilot','--out',out/'pilot'/n]); require((out/'pilot'/n/'complete.json').exists(),'Pilot missing marker')
    write(out/'pilot_pass.json',{'plan_sha':digest(out/'plan.json')}); print('Pilot PASS; no test accessed',flush=True)

def train(out):
    require(read(out/'pilot_pass.json')['plan_sha']==digest(out/'plan.json'),'Pilot required'); require(not (out/'model_lock.json').exists(),'Already locked; no training allowed')
    seqs=fasta(); [prepare(out,'original',sp,seqs) for sp in SPLITS[:2]]
    for v in VARIANTS[1:]:
        name=v['name']; jobs=[x for x in new_names() if x[0]==name]
        if all((out/'receipts'/f'{n}.json').exists() for _,_,_,n in jobs):
            for _,t,s,n in jobs: require(read(out/'receipts'/f'{n}.json')==train_receipt(out,name,t,s,n),f'Receipt mismatch {n}')
            clear_cache(out,name,SPLITS[:2]); continue
        [prepare(out,name,sp,seqs) for sp in SPLITS[:2]]
        for _,t,s,n in jobs:
            p=out/'receipts'/f'{n}.json'
            if p.exists(): require(read(p)==train_receipt(out,name,t,s,n),f'Receipt mismatch {n}'); continue
            require(not (out/'train'/n).exists(),f'Incomplete or unreceipted run {n}; move it and log aside before retry')
            command(out,'train_'+n+'.log',['train','--cache',out/'cache'/name,'--task',t,'--method','knight','--seed',s,'--out',out/'train'/n]); write(p,train_receipt(out,name,t,s,n))
        clear_cache(out,name,SPLITS[:2])
    print('All training complete; lock next',flush=True)

def make_lock(out):
    d={n:train_receipt(out,v,t,s,n) for v,t,s,n in new_names()}
    for n,r in d.items(): require(read(out/'receipts'/f'{n}.json')==r,f'Receipt mismatch {n}')
    return dict(plan_sha=digest(out/'plan.json'),runs=d,controls={n:{f:digest(RUN3/'train'/n/f) for f in ('best.pt','config.json','complete.json')} for n in baseline_names()})
def lock(out):
    require(not (out/'model_lock.json').exists(),'Already locked'); write(out/'model_lock.json',make_lock(out)); print('LOCKED: all 66 new runs + 6 E3 controls',flush=True)
def check_lock(out): require(read(out/'model_lock.json')==make_lock(out),'Locked model or receipt changed')
def evaluate(out):
    check_lock(out); seqs=fasta(); validate_baseline_sample('test',seqs); prepare(out,'original','test',seqs)
    for v in VARIANTS[1:]:
        name=v['name']; jobs=[x for x in new_names() if x[0]==name]
        if all((out/'eval_receipts'/f'{n}.json').exists() for _,_,_,n in jobs):
            for _,_,_,n in jobs: verify_eval(out,n)
            clear_cache(out,name,['test']); continue
        prepare(out,name,'test',seqs)
        for _,t,s,n in jobs:
            p=out/'eval_receipts'/f'{n}.json'
            if p.exists(): verify_eval(out,n); continue
            require(not (out/'test'/n).exists(),f'Unreceipted test run {n}; preserve it and its log before retry')
            command(out,'test_'+n+'.log',['evaluate','--cache',out/'cache'/name,'--run',out/'train'/n,'--out',out/'test'/n]); d=out/'test'/n
            require(read(d/'checkpoint.json')['sha256']==read(out/'model_lock.json')['runs'][n]['files']['best.pt'],'Wrong checkpoint evaluated')
            require((d/'complete.json').exists(),'Missing test completion'); write(p,dict(files={f:digest(d/f) for f in ('metrics.json','predictions.tsv','checkpoint.json','config.json','complete.json')},cache_sha=read(out/'encoding'/name/'test'/'complete.json')['array_sha']))
        clear_cache(out,name,['test'])
    check_lock(out); print('All evaluations complete',flush=True)
def verify_eval(out,n):
    r=read(out/'eval_receipts'/f'{n}.json'); require(all(digest(out/'test'/n/f)==h for f,h in r['files'].items()),f'Test artifact changed {n}')
    v=next(v for v,t,s,k in new_names() if k==n); require(r['cache_sha']==read(out/'encoding'/v/'test'/'complete.json')['array_sha'],'Test cache receipt mismatch')

def summarize(out):
    check_lock(out); rows=[]; geom=[]; cross=[]
    for v in VARIANTS:
        name=v['name']
        enc={}
        for sp in SPLITS:
            d=out/'encoding'/name/sp; receipt=read(d/'complete.json')
            require(digest(d/'per_sequence.tsv')==receipt['stats_sha'] and digest(d/'summary.tsv')==receipt['summary_sha'],'Encoding stats changed')
            geom.extend(records(d/'summary.tsv')); enc[sp]=records(d/'per_sequence.tsv')
        for stage in ('native','resized'):
            for a,b in itertools.combinations(SPLITS,2):
                h=defaultdict(set)
                for r in enc[a]: h[r[stage+'_sha']].add(r['clean_sha'])
                matches=[r for r in enc[b] if r[stage+'_sha'] in h]
                cross.append(dict(variant=name,stage=stage,split_a=a,split_b=b,n_b=len(enc[b]),b_sequences_matching_any=len(matches),b_sequences_matching_different_clean=sum(any(c!=r['clean_sha'] for c in h[r[stage+'_sha']]) for r in matches)))
        for t in TASKS:
            for s in SEEDS:
                n=f'{t}_{name}_{s}' if name!='original' else f'{t}_knight_ordinary_{s}'; d=(RUN3 if name=='original' else out)/'test'/n
                if name!='original': verify_eval(out,n)
                else: require(all(digest(d/f)==h for f,h in read(HERE/'control_test_hashes.json')[n].items()),'E3 control test differs from archive')
                ck=read(d/'checkpoint.json'); tr=(RUN3 if name=='original' else out)/'train'/n; require(ck['sha256']==digest(tr/'best.pt'),'Control/test checkpoint mismatch')
                pred=records(d/'predictions.tsv'); expected=records(FROZEN/f'dataset/{t}_test.tsv'); require(len(pred)==len(expected) and all(all(a[k]==b[k] for k in b) for a,b in zip(pred,expected)),f'Test manifest mismatch {n}')
                m=read(d/'metrics.json'); from sklearn.metrics import accuracy_score, f1_score
                y=[r['label'] for r in pred]; yp=[r['prediction'] for r in pred]; require(abs(accuracy_score(y,yp)-m['accuracy'])<1e-10 and abs(f1_score(y,yp,average='macro')-m['macro_f1'])<1e-10,'Metric mismatch '+n)
                row=dict(variant=name,task=t,seed=s,accuracy=m['accuracy'],macro_f1=m['macro_f1'],weighted_f1=m['weighted_f1'],pvp_precision=m.get('pvp_precision',''),pvp_recall=m.get('pvp_recall',''),pvp_f1=m.get('pvp_f1',''),val_macro_f1=ck['validation']['best_validation_macro_f1']); rows.append(row)
    base={(r['task'],r['seed']):r for r in rows if r['variant']=='original'}; means=[]
    for v in VARIANTS:
        for t in TASKS:
            rr=[r for r in rows if r['task']==t and r['variant']==v['name']]; result=dict(variant=v['name'],task=t,n=len(rr))
            for k in ('accuracy','macro_f1','weighted_f1','val_macro_f1')+ (('pvp_precision','pvp_recall','pvp_f1') if t=='binary' else ()):
                result[k+'_mean']=statistics.mean(r[k] for r in rr); result[k+'_sd']=statistics.stdev(r[k] for r in rr)
            if t=='multi':
                for k in ('pvp_precision','pvp_recall','pvp_f1'): result[k+'_mean']=result[k+'_sd']=''
            result['delta_macro_f1_pp']=100*statistics.mean(r['macro_f1']-base[t,r['seed']]['macro_f1'] for r in rr); means.append(result)
    table(out/'summary'/'runs.tsv',rows); table(out/'summary'/'mean_sd.tsv',means); table(out/'summary'/'geometry.tsv',geom); table(out/'summary'/'cross_split_collisions.tsv',cross)
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    for t in TASKS:
        rr=[r for r in means if r['task']==t]; fig,ax=plt.subplots(figsize=(9,5)); ax.barh([r['variant'] for r in rr],[100*r['macro_f1_mean'] for r in rr],xerr=[100*r['macro_f1_sd'] for r in rr]); ax.invert_yaxis(); ax.set_xlabel('Test macro-F1 (%) ± seed SD'); fig.tight_layout(); fig.savefig(out/'summary'/f'{t}_macro_f1.png',dpi=180); plt.close(fig)
    print('Summary complete',flush=True)

def main():
    p=argparse.ArgumentParser(); p.add_argument('stage',choices=['preflight','pilot','train','lock','evaluate','summarize']); p.add_argument('--out',default='e4_run_v1'); a=p.parse_args(); out=Path(a.out).resolve(); require(out.parent==ROOT and out.name.startswith('e4_run_'),'Use a separate e4_run_* directory in project root')
    if a.stage!='preflight': check_frozen(); check_code(); check_controls(); verify_plan(out)
    globals()[a.stage](out); check_frozen()
if __name__=='__main__': main()
