#!/usr/bin/env python3
"""E2: matched encoding perturbations; no biological classifier or test-set use."""
import argparse, collections, concurrent.futures, csv, hashlib, importlib.util, json, math, os, pathlib, random, subprocess, sys, time
import numpy as np
from PIL import Image, ImageDraw
P=pathlib.Path
HERE=P(__file__).resolve().parent
AA='ACDEFGHIKLMNPQRSTVWY'
# Literal printed abbreviation/angle pairs, 2020 Table 2; errors not silently repaired.
DEY=dict(zip(AA,[18,36,324,198,72,36,288,108,306,90,144,252,270,216,234,342,162,54,126,180]))
# Inferred sensitivity variant, NOT author-confirmed: restore missing 0 and correct swapped names.
FIXED={**DEY,'G':0,'T':180,'Y':162}
BINS=['40-100','101-250','251-500','501-1000','1001+']
KINDS=['shuffle','block_swap','dipeptide_shuffle']
SEED=42
SOURCE_SHA='4f14cc911292debb7f3d292f7bee0998e195a852a0fedd05d9a2cf3b9f95152e'

def sha(x): return hashlib.sha256(x).hexdigest()
def digest(a): return sha(np.ascontiguousarray(a).tobytes())
def stable_rng(*parts): return random.Random(int(sha('|'.join(map(str,parts)).encode()),16))
def binof(n): return BINS[0 if n<=100 else 1 if n<=250 else 2 if n<=500 else 3 if n<=1000 else 4]
def fasta(path):
    d={}; key=None; buf=[]
    with path.open() as f:
        for line in f:
            line=line.strip()
            if line.startswith('>'):
                if key is not None: d[key]=''.join(buf)
                key=line[1:].split()[0]; buf=[]
            else: buf.append(line)
    if key is not None: d[key]=''.join(buf)
    return d

def tsv(path, rows):
    rows=list(rows)
    if not rows: raise ValueError(f'No rows: {path}')
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fields,delimiter='\t'); w.writeheader(); w.writerows(rows)

def verify(frozen):
    subprocess.run([sys.executable,str(frozen/'pipeline.py'),'check','--frozen',str(frozen)],check=True)

def select(frozen,split,quota):
    seqs=fasta(frozen/'dataset/sequences.fasta'); pools=collections.defaultdict(dict); seen=set(); exclusions=collections.Counter()
    with (frozen/f'dataset/binary_{split}.tsv').open() as f:
        for r in csv.DictReader(f,delimiter='\t'):
            sid=r['sequence_id']; s=seqs[sid]
            if sid in seen: continue
            seen.add(sid)
            if len(s)<40: exclusions['shorter_than_40']+=1; continue
            if not set(s)<=set(AA): exclusions['noncanonical']+=1; continue
            b=binof(len(s)); key=(r['label'],b); g=r['group_id']
            pools[key].setdefault(g,[]).append(dict(sequence_id=sid,group_id=g,accession=r['accession'],parent_label=r['label'],split=split,length=len(s),length_bin=b,sequence=s))
    used=set(); chosen=[]; counts=[]
    # Scarce strata first, no more than one parent per similarity group globally.
    for key in sorted(pools,key=lambda k:(len(pools[k]),k)):
        groups=sorted(pools[key]); rng=stable_rng(SEED,split,*key); rng.shuffle(groups); n=0
        for g in groups:
            if g in used: continue
            r=rng.choice(sorted(pools[key][g],key=lambda x:x['sequence_id'])); used.add(g); n+=1
            r['case_study']=(n==1); chosen.append(r)
            if n==quota: break
        counts.append(dict(label=key[0],length_bin=key[1],eligible_groups=len(groups),selected=n,requested=quota))
    if not chosen: raise ValueError('No eligible parents')
    return chosen,counts,dict(exclusions)

def dipeptides(s): return collections.Counter(zip(s,s[1:]))
def euler(s,rng):
    edges=collections.defaultdict(list)
    for a,b in zip(s,s[1:]): edges[a].append(b)
    for a in sorted(edges): rng.shuffle(edges[a])
    stack=[s[0]]; rev=[]
    while stack:
        if edges[stack[-1]]: stack.append(edges[stack[-1]].pop())
        else: rev.append(stack.pop())
    return ''.join(reversed(rev))

def variants(r):
    s=r['sequence']; n=len(s); result=[('original',s,'')]
    for kind in KINDS:
        rng=stable_rng(SEED,r['sequence_id'],kind)
        if kind=='block_swap':
            k=min(20,max(4,n//10)); a=n//4; b=3*n//4
            v=s[:a]+s[b:b+k]+s[a+k:b]+s[a:a+k]+s[b+k:]; detail=f'zero_based_starts={a},{b};block_length={k}'
        else:
            v=s
            for _ in range(20):
                if kind=='shuffle':
                    x=list(s); rng.shuffle(x); v=''.join(x)
                else: v=euler(s,rng)
                if v!=s: break
            detail='first_distinct_of_up_to_20_attempts'
        assert len(v)==n and collections.Counter(v)==collections.Counter(s)
        if kind=='dipeptide_shuffle': assert dipeptides(v)==dipeptides(s) and v[0]==s[0] and v[-1]==s[-1]
        result.append((kind,v,detail))
    return result

def load_knight(path):
    spec=importlib.util.spec_from_file_location('original_knight',path); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod.SequenceEncoder

def knight(s,cls):
    class Traced(cls):
        def __init__(self,seq): self.centers=[]; super().__init__(seq=seq)
        def drawEllipse(self,x,y,color): self.centers.append((x,y)); super().drawEllipse(x,y,color)
    e=Traced(s); arr=np.array(e.image); e.image.close(); x=y=320; resets=0; footprint=0; check=[]
    offsets=[(i-2,j-2) for j in range(5) for i in range(5) if MASK[j,i]]
    for c in s:
        a=math.radians(AA.index(c)*18); x+=int(15*math.cos(a)); y-=int(15*math.sin(a))
        if x<=0 or x>=640 or y<=0 or y>=640: x=y=320; resets+=1
        check.append((x,y)); footprint+=sum(0<=x+i<640 and 0<=y+j<640 for i,j in offsets)
    assert check==e.centers
    occ=np.any(arr!=0,axis=2); n=len(s)
    return arr,dict(center_revisit_fraction=1-len(set(check))/n,reset_count=resets,reset_fraction=resets/n,pixel_overdraw_fraction=1-occ.sum()/footprint,occupied_cells=int(occ.sum()))

_m=Image.new('1',(5,5)); ImageDraw.Draw(_m).ellipse((0,0,4,4),fill=1); MASK=np.asarray(_m)
def dey(s,mapping):
    a=np.deg2rad([mapping[c] for c in s]); xy=np.vstack(([0.,0.],np.cumsum(np.stack((np.cos(a),np.sin(a)),axis=1),axis=0)))
    # 8-decimal tolerance is an explicit numerical equality convention, not bitwise exactness.
    rounded=np.round(xy,8); rounded[rounded==0]=0
    # Independent isotropic fit with 5% margin, black canvas, white connected line. E2 adaptation only.
    lo=xy.min(axis=0); hi=xy.max(axis=0); span=max(float((hi-lo).max()),1e-12)
    p=(xy-(hi+lo)/2)*(0.9*639/span)+319.5; p[:,1]=639-p[:,1]
    im=Image.new('L',(640,640)); ImageDraw.Draw(im).line([tuple(z) for z in np.rint(p).astype(int)],fill=255,width=1)
    a=np.asarray(im).copy(); n=len(s)
    return rounded,a,dict(center_revisit_fraction=1-len(np.unique(rounded[1:],axis=0))/n,occupied_cells=int(np.count_nonzero(a)),quotient_radius=float(np.linalg.norm(xy[1:].mean(axis=0))))

def resize(a):
    if a.dtype==np.uint8: return np.asarray(Image.fromarray(a).resize((224,224),Image.Resampling.BILINEAR)).copy()
    return np.asarray(Image.fromarray(a.astype(np.float32)).resize((224,224),Image.Resampling.BILINEAR)).copy()
def occupancy(a): return np.any(a!=0,axis=2) if a.ndim==3 else a!=0
def pair(a,b):
    ma,mb=occupancy(a),occupancy(b); union=(ma|mb).sum()
    # Support-only Jaccard ignores colors/counts; value equality separately includes them.
    return dict(equal=int(np.array_equal(a,b)),support_jaccard=float((ma&mb).sum()/union) if union else 1.0)
def save_picture(a,path,scale=None):
    if a.dtype!=np.uint8: a=np.rint(a/max(float(scale if scale is not None else a.max()),1)*255).astype(np.uint8)
    Image.fromarray(a).save(path)

def worker(payload):
    index,parents,out,source=payload; out=P(out); cls=load_knight(source); work=out/'chunks'; work.mkdir(exist_ok=True)
    prepared=[(r,variants(r)) for r in parents]; seqs=[s for _,vs in prepared for _,s,_ in vs]
    inp=work/f'{index}.txt'; raw=work/f'{index}.bin'; inp.write_text('\n'.join(seqs)+'\n')
    subprocess.run(['Rscript','--vanilla',str(HERE/'fcgr.R'),str(inp),str(raw)],check=True)
    fc=np.fromfile(raw,dtype='<f8').reshape(len(seqs),64,64)
    assert np.all(fc.sum(axis=(1,2))==np.array([len(s) for s in seqs]))
    raw.unlink()
    all_rows=[]; pair_rows=[]; var_rows=[]; k=0
    for r,vs in prepared:
        ref={}; fc_scale=float(fc[k:k+len(vs)].max()); original=r['sequence']; case=r['case_study']; sid=r['sequence_id']; meta={key:r[key] for key in ('sequence_id','group_id','parent_label','split','length','length_bin')}
        for kind,s,detail in vs:
            x=fc[k]; k+=1; ka,kstat=knight(s,cls); d1,di1,ds1=dey(s,DEY); d2,di2,ds2=dey(s,FIXED)
            var_rows.append({**meta,'variant':kind,'variant_sha256':sha(s.encode()),'sequence':s,'changed':int(s!=original),'hamming_fraction':sum(a!=b for a,b in zip(s,original))/len(s),'dipeptide_preserved':int(dipeptides(s)==dipeptides(original)),'detail':detail})
            for name,native,img,stat in [('knight',ka,ka,kstat),('phavip_fcgr',x,x,dict(occupied_cells=int(np.count_nonzero(x)),bin_revisit_fraction=1-np.count_nonzero(x)/len(s))),('dey_table',d1,di1,ds1),('dey_inferred',d2,di2,ds2)]:
                small=resize(img); row={**meta,'variant':kind,'method':name,'native_sha256':digest(native),'raster_sha256':digest(img),'resized_sha256':digest(small),**stat}; all_rows.append(row)
                if kind=='original': ref[name]=(native,img,small)
                else:
                    a,b,c=ref[name]; pn=pair(b,img); ps=pair(c,small)
                    pair_rows.append({**meta,'variant':kind,'method':name,'changed':int(s!=original),'native_equal':int(np.array_equal(a,native)),'raster_equal':pn['equal'],'raster_support_jaccard':pn['support_jaccard'],'resized_equal':ps['equal'],'resized_support_jaccard':ps['support_jaccard']})
                if case:
                    folder=out/'cases'/sid; folder.mkdir(parents=True,exist_ok=True); save_picture(img,folder/f'{name}_{kind}.png',fc_scale if name=='phavip_fcgr' else None)
    inp.unlink()
    return all_rows,pair_rows,var_rows

def summarize(out,parents,rows,pairs,vars_):
    tsv(out/'encoding_metrics.tsv',rows); tsv(out/'paired_metrics.tsv',pairs); tsv(out/'variants.tsv',vars_)
    summaries=[]; overlaps=[]; collisions=[]
    for method in sorted({r['method'] for r in rows}):
        for kind in KINDS:
            for b in ['all']+BINS:
                rr=[r for r in pairs if r['method']==method and r['variant']==kind and (b=='all' or r['length_bin']==b)]; valid=[r for r in rr if r['changed']]
                if not rr: continue
                line=dict(method=method,variant=kind,length_bin=b,attempted=len(rr),changed=len(valid),unchanged=len(rr)-len(valid))
                for field in ('native_equal','raster_equal','resized_equal','raster_support_jaccard','resized_support_jaccard'):
                    line[field+'_mean']=float(np.mean([r[field] for r in valid])) if valid else ''
                # parent-level Wilson intervals, distinct group per parent; descriptive stratified sample.
                if valid:
                    n=len(valid); p=line['native_equal_mean']; z=1.96; den=1+z*z/n; mid=(p+z*z/(2*n))/den; half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
                    line.update(native_equal_wilson_low=max(0,mid-half),native_equal_wilson_high=min(1,mid+half))
                summaries.append(line)
        for b in ['all']+BINS:
            rr=[r for r in rows if r['method']==method and r['variant']=='original' and (b=='all' or r['length_bin']==b)]
            if not rr: continue
            for field in ('center_revisit_fraction','reset_count','reset_fraction','pixel_overdraw_fraction','bin_revisit_fraction','occupied_cells','quotient_radius'):
                vv=[float(r[field]) for r in rr if field in r];
                if vv: overlaps.append(dict(method=method,length_bin=b,metric=field,n=len(vv),mean=float(np.mean(vv)),median=float(np.median(vv)),p95=float(np.quantile(vv,.95))))
        rr=[r for r in rows if r['method']==method and r['variant']=='original']
        for field in ('native_sha256','raster_sha256','resized_sha256'):
            groups=collections.defaultdict(list)
            for r in rr: groups[r[field]].append(r['sequence_id'])
            collisions.append(dict(method=method,representation=field,n=len(rr),distinct=len(groups),collision_groups=sum(len(v)>1 for v in groups.values()),parents_in_collision_groups=sum(len(v) for v in groups.values() if len(v)>1),collision_members=json.dumps([v for v in groups.values() if len(v)>1])))
    tsv(out/'paired_summary.tsv',summaries)
    class_rows=[]
    for m in sorted({r['method'] for r in rows}):
        for kind in KINDS:
            for label in sorted({r['parent_label'] for r in pairs}):
                for b in ['all']+BINS:
                    rr=[r for r in pairs if r['method']==m and r['variant']==kind and r['parent_label']==label and (b=='all' or r['length_bin']==b)]
                    if not rr: continue
                    v=[r for r in rr if r['changed']]
                    class_rows.append(dict(method=m,variant=kind,parent_label=label,length_bin=b,attempted=len(rr),changed=len(v),native_equal_mean=float(np.mean([r['native_equal'] for r in v])) if v else '',raster_equal_mean=float(np.mean([r['raster_equal'] for r in v])) if v else '',resized_equal_mean=float(np.mean([r['resized_equal'] for r in v])) if v else ''))
    tsv(out/'paired_by_class_length.tsv',class_rows)
    tsv(out/'overlap_summary.tsv',overlaps); tsv(out/'parent_collisions.tsv',collisions)
    # All representative examples preselected, no selection by outcome.
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    methods=['knight','phavip_fcgr','dey_table','dey_inferred']
    for r in parents:
        if not r['case_study']: continue
        folder=out/'cases'/r['sequence_id']; fig,axs=plt.subplots(4,4,figsize=(10,10))
        for i,m in enumerate(methods):
            for j,v in enumerate(['original']+KINDS):
                ax=axs[i,j]; ax.imshow(Image.open(folder/f'{m}_{v}.png'),cmap='gray',vmin=0,vmax=255); ax.set_xticks([]); ax.set_yticks([])
                if i==0: ax.set_title(v,fontsize=9)
                if j==0: ax.set_ylabel(m,fontsize=9)
        fig.suptitle(f"{r['accession']} | parent {r['parent_label']} | {r['length']} residues\nFCGR display scaled jointly per parent; metrics use unscaled counts")
        fig.tight_layout(); fig.savefig(folder/'comparison.png',dpi=180); plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(12,4))
    for i,kind in enumerate(KINDS):
        rr=[r for r in summaries if r['variant']==kind and r['length_bin']=='all']; vals=[100*r['native_equal_mean'] if r['native_equal_mean']!='' else np.nan for r in rr]
        axs[i].bar([r['method'] for r in rr],vals); axs[i].set_ylim(0,100); axs[i].set_title(kind); axs[i].tick_params(axis='x',rotation=50); axs[i].set_ylabel('Native collision (%)')
    fig.tight_layout(); fig.savefig(out/'collision_summary.png',dpi=180); plt.close(fig)

def run(args):
    frozen=P(args.frozen).resolve(); source=P(args.source).resolve(); out=P(args.out).resolve()
    if out==frozen or frozen in out.parents: raise ValueError('Output cannot be inside frozen benchmark')
    verify(frozen)
    if sha(source.read_bytes())!=SOURCE_SHA: raise ValueError('Original SequenceEncoder.py hash differs from project archive; stop and review')
    out.mkdir(parents=True,exist_ok=False); start=time.perf_counter(); split='train' if args.stage=='pilot' else 'validation'; quota=2 if args.stage=='pilot' else 100
    parents,counts,excluded=select(frozen,split,quota); tsv(out/'sample.tsv',parents); tsv(out/'sampling_counts.tsv',counts)
    workers=min(len(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else (os.cpu_count() or 1),len(parents)); chunks=[parents[i::workers] for i in range(workers)]
    print(f'{args.stage}: {len(parents)} parents, {workers} CPU workers, {4*len(parents)} sequences',flush=True)
    settings=dict(stage=args.stage,split=split,quota_per_stratum=quota,seed=SEED,workers=workers,parents=len(parents),excluded=excluded,source_sha256=sha(source.read_bytes()),frozen_manifest_sha256=sha((frozen/'SHA256SUMS.json').read_bytes()),script_sha256=sha(P(__file__).read_bytes()),r_script_sha256=sha((HERE/'fcgr.R').read_bytes()),dey_table=DEY,dey_inferred=FIXED,python=sys.version,numpy=np.__version__,pillow=__import__('PIL').__version__,matplotlib=__import__('matplotlib').__version__)
    (out/'settings.json').write_text(json.dumps(settings,indent=2));
    with (out/'R_session.txt').open('w') as f: subprocess.run(['Rscript','--vanilla','-e','library(kaos); stopifnot(as.character(packageVersion("kaos"))=="0.1.2"); sessionInfo()'],stdout=f,check=True)
    rows=[]; pairs=[]; vs=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        for i,(r,p,v) in enumerate(pool.map(worker,[(i,c,str(out),str(source)) for i,c in enumerate(chunks)]),1):
            rows.extend(r); pairs.extend(p); vs.extend(v); print(f'Completed chunk {i}/{workers}',flush=True)
    assert len(rows)==len(parents)*4*4 and len(pairs)==len(parents)*3*4
    summarize(out,parents,rows,pairs,vs)
    verify(frozen)
    (out/'completed.json').write_text(json.dumps(dict(seconds=time.perf_counter()-start,parents=len(parents),encoding_rows=len(rows),pair_rows=len(pairs)),indent=2)); print('Completed:',out,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--stage',choices=['pilot','full'],required=True); p.add_argument('--frozen',required=True); p.add_argument('--source',required=True); p.add_argument('--out',required=True); run(p.parse_args())
