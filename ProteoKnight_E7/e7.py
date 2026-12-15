#!/usr/bin/env python3
"""E7: analysis only; frozen E1 and archived E6, E4, E2 evidence."""
import argparse, hashlib, json, platform, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
CLASSES=['non_pvp','pvp']; BINS=['<=100','101-250','251-500','501-1000','>1000']
EDGES=[0,100,250,500,1000,np.inf]; SPLITS=['validation','test']
METRICS=['det_accuracy','mcd_accuracy','det_confidence','mcd_confidence','predictive_entropy','variance_pvp','mcd_low_confidence']
UNC=['predictive_entropy','variance_pvp','mcd_confidence']
NBOOT=1000; SEED=70242; MINGROUP=20
FIELDS=['task','label','accession','sequence_id','length','file','header','group_id','split']
CK='29a0a2997dae78b4f3a686b5f1a9a045c41e7f70c0ef90f3eebc65cd6e02bacf'

def require(cond,msg):
    if not cond: raise RuntimeError(msg)
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def js(p): return json.loads(p.read_text())
def dump(p,obj): p.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def tsv(p,d): pd.DataFrame(d).to_csv(p,sep='\t',index=False,na_rep='NA')
def read(p): return pd.read_csv(p,sep='\t',dtype=str,keep_default_na=False)
def bins(x):
    x=x.copy(); x['length']=x.length.astype(int)
    require((x.length>0).all(),'Nonpositive sequence length')
    x['length_bin']=pd.cut(x.length,EDGES,labels=BINS).astype(str)
    return x

def support(d):
    return dict(records=len(d),sequences=d.sequence_id.nunique(),groups=d.group_id.nunique())
def subset(d,c,b): return d[(d.label==c)&(d.length_bin==b)]
def verify(root,paths):
    for rel,h in paths.items(): require(sha(root/rel)==h,f'Hash mismatch: {rel}')
def plan(root):
    f=root/'e1_run_v3/frozen'; pinned=js(HERE/'source_hashes.json')
    # Only E1 evidence at preflight: no E7 outcomes are read.
    verify(root,{k:v for k,v in pinned.items() if k.startswith('e1_run_v3/')})
    hashes=js(f/'SHA256SUMS.json'); actual={str(p.relative_to(f)) for p in f.rglob('*') if p.is_file()}
    require(actual==set(hashes)|{'SHA256SUMS.json'},'Frozen file inventory changed'); verify(f,hashes)
    tr=bins(read(f/'dataset/binary_train.tsv')); require(len(tr)==57388,'Unexpected training size')
    counts=[dict(label=c,length_bin=b,**support(subset(tr,c,b))) for c in CLASSES for b in BINS]
    require(all(r['records']>=100 and r['groups']>=50 for r in counts),'Training support rule fails; stop, do not use test to merge bins')
    w=[float((tr.length_bin==b).mean()) for b in BINS]
    return dict(code_sha=sha(HERE/'e7.py'),pinned_sources=pinned,train_counts=counts,bins=BINS,train_pooled_weights=w,
        train_support_rule='>=100 records and >=50 groups per class/bin; if fails stop for prospective adjacent-bin plan',
        bootstrap={'replicates':NBOOT,'seed':SEED,'unit':'whole E1 similarity groups; common draws across cells within split','interval':'2.5/97.5 percentile, conditional on fixed model, descriptive, unadjusted','minimum_groups_per_cell':MINGROUP,'minimum_finite_draw_fraction':.95},
        weighting='record weighted primary; unique-sequence mean sensitivity; pooled training length weights for standardized class contrast',
        scope='E6 seed42 checkpoint only; no training, inference, threshold or model changes; validation and test separate; raw E1 lengths; no regression',
        geometry='E4 original matched cache, unique-sequence means; descriptive within-bin rank correlations and reset/no-reset means; E2 validation context only')

def load(root,s,p):
    r=root/'e6_run_v1'; d=r/s; e4=root/'e4_run_v1/encoding/original'/s; f=root/'e1_run_v3/frozen/dataset'
    receipt=js(r/f'{s}_receipt.json'); verify(d,receipt)
    lock=js(r/'threshold_lock.json'); require(lock['plan_sha256']==sha(r/'plan.json'),'E6 plan lock mismatch')
    if s=='validation': require(lock['validation_files']==receipt,'E6 validation lock mismatch')
    inf=js(d/'inference.json'); require(inf['checkpoint_sha256']==CK and inf['draws']==100 and inf['epoch']==24,'Wrong checkpoint/draws')
    require(inf['state_sha256_before']==inf['state_sha256_after'] and inf['bn_sha256_before']==inf['bn_sha256_after'],'E6 state changed')
    m=read(f/f'binary_{s}.tsv'); df=read(d/'predictions.tsv'); saved=read(d/'manifest.tsv')
    require(m.equals(saved[FIELDS]) and m.equals(df[FIELDS]),'E1/E6 record membership or order differs')
    n=len(m); require(n=={'validation':12297,'test':12284}[s],'Unexpected split size')
    det=np.load(d/'deterministic.npy',allow_pickle=False).astype(np.float64); draws=np.load(d/'mcd_draws.npy',allow_pickle=False).astype(np.float64)
    require(det.shape==(n,2) and draws.shape==(n,100,2),'Probability array shape mismatch')
    for arr in (det,draws): require(np.isfinite(arr).all() and (arr>=0).all() and (arr<=1).all() and np.allclose(arr.sum(-1),1,atol=1e-6,rtol=0),'Invalid probability')
    mean=draws.mean(1); var=draws.var(1); entropy=lambda a: -(a*np.log(np.clip(a,1e-300,1))).sum(-1)
    truth=m.label.map({'non_pvp':0,'pvp':1}).to_numpy(); require(np.array_equal(truth,df.true_index.astype(int)),'True labels mismatch')
    checks={'variance_pvp':var[:,1],'variance_non_pvp':var[:,0],'mean_class_variance':var.mean(1),'predictive_entropy':entropy(mean),'expected_entropy':entropy(draws).mean(1),'mutual_information':entropy(mean)-entropy(draws).mean(1)}
    for key,q in [('det',det),('mcd',mean)]:
        checks.update({f'{key}_p_non_pvp':q[:,0],f'{key}_p_pvp':q[:,1],f'{key}_confidence':q.max(1),f'{key}_low_confidence':(q.max(1)<lock['thresholds']['deterministic' if key=='det' else 'mcd']).astype(int)})
        require(np.array_equal(np.array(CLASSES)[q.argmax(1)],df[f'{key}_prediction']),'Predicted labels mismatch')
        df[f'{key}_accuracy']=(q.argmax(1)==truth).astype(float)
    for k,v in checks.items():
        require(np.allclose(df[k].astype(float),v,rtol=1e-7,atol=1e-12),f'Numerical mismatch: {s}/{k}')
        df[k]=v
    g=read(e4/'per_sequence.tsv'); comp=js(e4/'complete.json')
    require(sha(e4/'per_sequence.tsv')==comp['stats_sha'] and comp['array_sha']==inf['cache_sha256'],'E4 geometry/cache mismatch')
    require(comp['config']['name']=='original' and comp['split']==s and len(g)==comp['n'] and g.sequence_id.is_unique,'E4 geometry identity mismatch')
    require(set(g.sequence_id)==set(df.sequence_id),'E4/E6 sequence IDs differ')
    g=g[['sequence_id','length','encoded_length','resets','reset_fraction','center_revisit','pixel_overdraw']].rename(columns={'length':'geometry_length'})
    for col in g.columns[1:]: g[col]=pd.to_numeric(g[col])
    df=bins(df).merge(g,on='sequence_id',validate='many_to_one',sort=False)
    require((df.length==df.geometry_length).all() and len(df)==n,'Geometry length or record mismatch')
    return df

def means(d): return {k:float(d[k].mean()) if len(d) else np.nan for k in METRICS}
def bootstrap(df):
    # Group-level sufficient statistics; one multinomial resample across all cells.
    groups,gi=np.unique(df.group_id,return_inverse=True); G=len(groups)
    cell=np.array([CLASSES.index(c)*5+BINS.index(b) for c,b in zip(df.label,df.length_bin)])
    vals=np.column_stack([np.ones(len(df)),df[METRICS].to_numpy(float)])
    A=np.zeros((G,10,len(METRICS)+1)); np.add.at(A,(gi,cell),vals)
    rng=np.random.default_rng(SEED+(0 if df.split.iloc[0]=='validation' else 1)); out=[]
    for start in range(0,NBOOT,50):
        weights=rng.multinomial(G,np.full(G,1/G),size=min(50,NBOOT-start))
        sums=(weights@A.reshape(G,-1)).reshape(-1,10,len(METRICS)+1)
        with np.errstate(divide='ignore',invalid='ignore'): out.append(sums[:,:,1:]/sums[:,:,:1])
    return np.concatenate(out)
def ci(x,ok):
    good=x[np.isfinite(x)]; n=len(good)
    if not ok or n<.95*NBOOT:return dict(ci_low=np.nan,ci_high=np.nan,finite_bootstrap=n)
    a,b=np.quantile(good,[.025,.975]); return dict(ci_low=a,ci_high=b,finite_bootstrap=n)
def analyse(df,weights,out):
    s=df.split.iloc[0]; d=out/s; d.mkdir(); boot=bootstrap(df); cells=[]; contrasts=[]; quant=[]; errors=[]; geometry=[]; unique=[]
    # Average record predictions for identical sequences, retain class and group.
    u=df.groupby(['sequence_id','label','length_bin','group_id'],sort=False,as_index=False).agg({**{k:'mean' for k in METRICS},**{k:'first' for k in ['length','encoded_length','resets','reset_fraction','center_revisit','pixel_overdraw']}})
    for c in CLASSES:
        for b in BINS:
            x=subset(df,c,b); z=subset(u,c,b); j=CLASSES.index(c)*5+BINS.index(b); sup=support(x)
            cells.append(dict(label=c,length_bin=b,**sup,mean_length=x.length.mean(),**means(x)))
            unique.append(dict(label=c,length_bin=b,**support(z),**means(z)))
            for k in UNC:
                q=x[k].quantile([.05,.25,.5,.75,.95]); quant.append(dict(label=c,length_bin=b,metric=k,**sup,mean=x[k].mean(),p05=q.loc[.05],p25=q.loc[.25],median=q.loc[.5],p75=q.loc[.75],p95=q.loc[.95]))
            for correct in [0,1]:
                y=x[x.mcd_accuracy==correct]; errors.append(dict(label=c,length_bin=b,mcd_correct=correct,**support(y),**{k:y[k].mean() for k in UNC}))
            for has in [0,1]:
                y=z[(z.resets>0)==bool(has)]; geometry.append(dict(label=c,length_bin=b,any_reset=has,**support(y),mean_resets=y.resets.mean(),mean_overdraw=y.pixel_overdraw.mean(),mean_entropy=y.predictive_entropy.mean(),mean_variance=y.variance_pvp.mean(),mean_accuracy=y.mcd_accuracy.mean()))
    cell=pd.DataFrame(cells); tsv(d/'class_length.tsv',cell); tsv(d/'unique_sequence_sensitivity.tsv',unique); tsv(d/'uncertainty_quantiles.tsv',quant); tsv(d/'correct_vs_error.tsv',errors); tsv(d/'geometry_reset_groups.tsv',geometry)
    intervals=[]; correlations=[]
    for j,r in cell.iterrows():
        for k,m in enumerate(METRICS): intervals.append(dict(label=r.label,length_bin=r.length_bin,metric=m,estimate=r[m],**ci(boot[:,j,k],r.groups>=MINGROUP)))
    for c in CLASSES:
        for b in BINS:
            z=subset(u,c,b)
            for g in ['resets','reset_fraction','pixel_overdraw','center_revisit']:
                for m in ['predictive_entropy','variance_pvp']:
                    # pandas rank + Pearson = Spearman with average ranks, no p-value.
                    rho=z[g].rank().corr(z[m].rank()) if len(z)>=2 and z[g].nunique()>1 and z[m].nunique()>1 else np.nan
                    correlations.append(dict(label=c,length_bin=b,geometry=g,metric=m,**support(z),spearman_rho=rho))
    tsv(d/'geometry_rank_correlations.tsv',correlations); tsv(d/'cell_intervals.tsv',intervals)
    for k,m in enumerate(METRICS):
        for j,b in enumerate(BINS):
            ok=min(cell.iloc[j].groups,cell.iloc[j+5].groups)>=MINGROUP
            contrasts.append(dict(metric=m,contrast=b,estimate=cell.iloc[j+5][m]-cell.iloc[j][m],**ci(boot[:,j+5,k]-boot[:,j,k],ok)))
        dif=boot[:,5:,k]-boot[:,:5,k]; est=cell.iloc[5:][m].to_numpy()-cell.iloc[:5][m].to_numpy()
        contrasts.append(dict(metric=m,contrast='train_length_standardized',estimate=float(est@weights),**ci(dif@weights,cell.groups.min()>=MINGROUP)))
        # Crude estimate/CI uses group totals directly, not equal bin weighting.
        a=df.groupby('label')[m].mean(); contrasts.append(dict(metric=m,contrast='crude',estimate=a['pvp']-a['non_pvp'],ci_low=np.nan,ci_high=np.nan,finite_bootstrap=0))
    tsv(d/'pvp_minus_non_pvp.tsv',contrasts)
    tsv(d/'overall_by_class.tsv',[dict(label=c,**support(df[df.label==c]),**means(df[df.label==c])) for c in CLASSES])
    tsv(d/'overall.tsv',[dict(split=s,**support(df),**means(df))]); tsv(d/'joined_records.tsv',df)
    geom=[]
    for c in CLASSES:
        for b in BINS:
            z=subset(u,c,b); geom.append(dict(label=c,length_bin=b,**support(z),mean_resets=z.resets.mean(),fraction_any_reset=(z.resets>0).mean(),mean_overdraw=z.pixel_overdraw.mean(),mean_center_revisit=z.center_revisit.mean(),mean_entropy=z.predictive_entropy.mean(),mean_variance=z.variance_pvp.mean()))
    tsv(d/'geometry_by_class_length.tsv',geom)
    plot(d,cell,pd.DataFrame(intervals),pd.DataFrame(contrasts),df,pd.DataFrame(geom))
    print(f'{s}: {len(df)} records, {df.sequence_id.nunique()} sequences, {df.group_id.nunique()} groups; complete',flush=True)

def plot(d,cell,ints,contrasts,df,geom):
    labels=['≤100','101–250','251–500','501–1000','>1000']; x=np.arange(5); colors=['#3269a8','#c55a36']; names=['Non-PVP','PVP']
    def finish(fig,name):
        fig.tight_layout(); fig.savefig(d/(name+'.png'),dpi=220,bbox_inches='tight'); fig.savefig(d/(name+'.svg'),bbox_inches='tight'); plt.close(fig)
    fig,axs=plt.subplots(2,2,figsize=(10,7))
    for ax,m,title in zip(axs.ravel(),['mcd_accuracy','mcd_confidence','predictive_entropy','variance_pvp'],['MCD accuracy','MCD mean confidence','Predictive entropy (nats)','PVP probability variance']):
        for i,c in enumerate(CLASSES):
            a=ints[(ints.label==c)&(ints.metric==m)]; pos=x+(-.07 if i==0 else .07); ax.plot(pos,a.estimate,'o-',color=colors[i],label=names[i]); ax.vlines(pos,a.ci_low,a.ci_high,color=colors[i],lw=1.4)
        ax.set_xticks(x,labels,rotation=15); ax.set_title(title); ax.grid(alpha=.2); ax.set_xlabel('Raw sequence length (residues)')
    axs[0,0].legend(); fig.suptitle(f'{d.name.capitalize()}: class × length (record weighted, group-bootstrap 95% intervals)'); finish(fig,'class_length_uncertainty')
    fig,ax=plt.subplots(figsize=(8,4));
    for i,c in enumerate(CLASSES):
        a=cell[cell.label==c]; ax.bar(x+(-.18 if i==0 else .18),a.records,.36,label=names[i],color=colors[i]);
    ax.set_xticks(x,labels); ax.set_ylabel('Records'); ax.legend(); ax.set_title(f'{d.name.capitalize()}: stratum support'); finish(fig,'support')
    fig,axs=plt.subplots(1,2,figsize=(11,4.5))
    for ax,m,title in zip(axs,['predictive_entropy','variance_pvp'],['Predictive entropy (nats)','PVP probability variance']):
        for i,c in enumerate(CLASSES):
            a=[subset(df,c,b)[m].to_numpy() for b in BINS]; bp=ax.boxplot(a,positions=x+(-.18 if i==0 else .18),widths=.29,showfliers=False,patch_artist=True,manage_ticks=False)
            for patch in bp['boxes']:patch.set_facecolor(colors[i]);patch.set_alpha(.65)
        ax.set_xticks(x,labels,rotation=15); ax.set_title(title); ax.set_xlabel('Raw sequence length'); ax.grid(alpha=.2)
    from matplotlib.patches import Patch
    axs[0].legend(handles=[Patch(facecolor=colors[i],label=names[i]) for i in range(2)]); fig.suptitle('Uncertainty distributions (outliers omitted from display only)'); finish(fig,'uncertainty_distributions')
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    for ax,m,title in zip(axs,['fraction_any_reset','mean_overdraw'],['Fraction with ≥1 reset','Mean pixel overdraw']):
        for i,c in enumerate(CLASSES): ax.plot(x,geom[geom.label==c][m],'o-',label=names[i],color=colors[i])
        ax.set_xticks(x,labels,rotation=15); ax.set_title(title); ax.grid(alpha=.2)
    axs[0].legend(); fig.suptitle('Original Knight geometry (unique-sequence weighted)'); finish(fig,'geometry_by_length')
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    for ax,m,title in zip(axs,['predictive_entropy','variance_pvp'],['Entropy difference (nats)','Variance difference']):
        a=contrasts[(contrasts.metric==m)&(contrasts.contrast!='crude')]; pos=np.arange(len(a)); ax.scatter(pos,a.estimate,color='#3269a8'); ax.vlines(pos,a.ci_low,a.ci_high,color='#3269a8'); ax.axhline(0,color='black',lw=.8); ax.set_xticks(pos,labels+['Standardized'],rotation=30); ax.set_title(title); ax.grid(alpha=.2)
    fig.suptitle('PVP minus non-PVP (group-bootstrap 95% intervals)'); finish(fig,'class_contrasts')

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('stage',choices=['preflight','analyse','check']); ap.add_argument('--root',type=Path,default=HERE.parent); ap.add_argument('--out',type=Path,required=True); a=ap.parse_args(); root=a.root.resolve(); out=a.out.resolve(); start=time.monotonic()
    if a.stage=='preflight':
        require(not out.exists(),'Output exists; use a new directory'); p=plan(root); out.mkdir(parents=True); dump(out/'plan.json',p); tsv(out/'training_support.tsv',p['train_counts']); dump(out/'environment.json',dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,matplotlib=matplotlib.__version__)); print('PASS: frozen E1 and training support; all 5 bins locked'); print(pd.DataFrame(p['train_counts']).to_string(index=False))
    elif a.stage=='analyse':
        require(not (out/'results').exists(),'Results exist; use a new output directory'); p=js(out/'plan.json'); require(p==plan(root),'Plan or source changed'); verify(root,p['pinned_sources']); result=out/'results'; result.mkdir()
        for s in SPLITS: analyse(load(root,s,p),np.array(p['train_pooled_weights']),result)
        e2=read(root/'e2_run_v1/overlap_summary.tsv'); tsv(result/'e2_knight_validation_context.tsv',e2[e2.method=='knight']); dump(result/'scope.json',dict(e6_thresholds=js(root/'e6_run_v1/threshold_lock.json')['thresholds'],notes=['No regression, no model selection, no retuning, no new inference','Intervals are descriptive, unadjusted and conditional on one fitted checkpoint','Geometry correlations are not causal; E2 sample restricted to canonical length>=40, not pooled with E7','Crude contrasts are descriptive without CI; standardized weights use pooled training distribution','NA indicates undefined or suppressed interval, never zero'],elapsed_seconds=time.monotonic()-start)); dump(out/'completion.json',dict(plan_sha=sha(out/'plan.json'),files={str(q.relative_to(result)):sha(q) for q in sorted(result.rglob('*')) if q.is_file()})); print('PASS: E7 analysis complete')
    else:
        p=js(out/'plan.json'); require(p==plan(root),'Plan or source changed'); verify(root,p['pinned_sources']); receipt=js(out/'completion.json'); require(receipt['plan_sha']==sha(out/'plan.json'),'Plan digest mismatch'); verify(out/'results',receipt['files']); require({str(q.relative_to(out/'results')) for q in (out/'results').rglob('*') if q.is_file()}==set(receipt['files']),'Unexpected output files'); print('PASS: E7 output inventory and checksums')
    print(f'Elapsed {time.monotonic()-start:.2f} seconds')
if __name__=='__main__': main()
