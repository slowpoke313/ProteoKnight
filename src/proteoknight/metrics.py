"""Evaluation metrics shared by deterministic and stochastic classifiers."""
import math
import numpy as np

def validate_probabilities(p):
    p=np.asarray(p,dtype=np.float64)
    if p.ndim<2 or not len(p) or p.shape[-1]<2 or not np.isfinite(p).all() or np.any(p<0) or np.any(p>1) or not np.allclose(p.sum(-1),1,atol=1e-6,rtol=0):
        raise ValueError("Expected finite normalized class probabilities")
    return p

def classification(y,p,labels):
    from sklearn.metrics import precision_recall_fscore_support,confusion_matrix,roc_auc_score,average_precision_score
    p=validate_probabilities(p); y=np.asarray(y,dtype=int)
    if p.shape!=(len(y),len(labels)) or not np.all((0<=y)&(y<len(labels))): raise ValueError("Shape or label mismatch")
    pred=p.argmax(1); cm=confusion_matrix(y,pred,labels=range(len(labels)))
    pr,re,f,s=precision_recall_fscore_support(y,pred,labels=range(len(labels)),zero_division=0)
    result=dict(accuracy=float((pred==y).mean()),macro_f1=float(f.mean()),weighted_f1=float(np.dot(f,s)/s.sum()),micro_f1=float((pred==y).mean()),
        per_class=[dict(label=n,precision=float(a),recall=float(b),f1=float(c),support=int(d)) for n,a,b,c,d in zip(labels,pr,re,f,s)],
        confusion_raw=cm.tolist(),confusion_normalized=(cm/np.maximum(cm.sum(1,keepdims=True),1)).tolist())
    if len(labels)==2 and len(set(y))==2:
        result.update(auroc=float(roc_auc_score(y,p[:,1])),auprc=float(average_precision_score(y,p[:,1])))
    return result

def entropy(p):
    p=np.asarray(p,dtype=np.float64)
    return -np.sum(p*np.log(np.clip(p,1e-300,1)),axis=-1)

def mc_summary(draws):
    a=validate_probabilities(draws)
    if a.ndim!=3 or a.shape[1]<2: raise ValueError("Expected [record,draw,class] array")
    p=a.mean(1); v=a.var(1,ddof=0); h=entropy(p); eh=entropy(a).mean(1)
    return p,v,h,eh,h-eh

def reliability(y,p,bins=15):
    p=validate_probabilities(p); y=np.asarray(y)
    c=p.max(1); ok=p.argmax(1)==y; idx=np.minimum((c*bins).astype(int),bins-1)
    rows=[]; ece=0.
    for b in range(bins):
        mask=idx==b; n=int(mask.sum())
        conf=float(c[mask].mean()) if n else None; acc=float(ok[mask].mean()) if n else None
        if n: ece+=n/len(y)*abs(acc-conf)
        rows.append(dict(bin=b,lower=b/bins,upper=(b+1)/bins,count=n,mean_confidence=conf,accuracy=acc))
    return float(ece),rows

def risk_coverage(err,u):
    err=np.asarray(err); u=np.asarray(u)
    if not len(err) or len(err)!=len(u) or not np.isfinite(u).all(): raise ValueError("Invalid error scores")
    order=np.argsort(u,kind="stable"); s=u[order]; e=err[order]
    ends=np.r_[np.flatnonzero(s[:-1]!=s[1:])+1,len(s)]
    cov=ends/len(s); risk=np.cumsum(e)[ends-1]/ends
    return cov,risk,float(np.dot(np.diff(np.r_[0,cov]),risk))

def error_scores(err,u):
    from sklearn.metrics import roc_auc_score,average_precision_score
    cov,risk,aurc=risk_coverage(err,u)
    two=len(np.unique(err))==2
    return dict(error_prevalence=float(np.mean(err)),auroc=float(roc_auc_score(err,u)) if two else None,
                auprc=float(average_precision_score(err,u)) if two else None,aurc=aurc),cov,risk

def cutoff(p,target=.90):
    if not 0<target<=1: raise ValueError("Invalid coverage target")
    return float(np.sort(p.max(1))[-math.ceil(target*len(p))])

def selective(y,p,t):
    keep=p.max(1)>=t; ok=p.argmax(1)==y
    return dict(threshold=t,coverage=float(keep.mean()),retained=int(keep.sum()),rejected=int((~keep).sum()),
                retained_accuracy=float(ok[keep].mean()) if keep.any() else None,
                rejected_error_rate=float((~ok[~keep]).mean()) if (~keep).any() else None,
                retained_errors=int((~ok[keep]).sum()),rejected_errors=int((~ok[~keep]).sum()))
