"""CPU arithmetic and artifact smoke tests; no real model or benchmark access."""
import tempfile
from pathlib import Path
import numpy as np
import e6
q,v,h,eh,mi=e6.summary(np.array([[[1.,0.],[0.,1.]]]))
assert np.allclose(q,.5) and np.allclose(v,.25) and np.allclose(h,np.log(2)) and np.allclose(eh,0) and np.allclose(mi,np.log(2))
ece,_=e6.reliability(np.array([0,1]),np.array([[.8,.2],[.8,.2]])); assert np.isclose(ece,.3)
c,r,a=e6.rc(np.array([0,1]),np.array([.5,.5])); assert a==.5 and c.tolist()==[1.]
assert np.isclose(e6.threshold(np.arange(10)/10),.1)
rng=np.random.default_rng(10); n=120; y=rng.integers(0,2,n); x=rng.random((n,100)); mc=np.stack([1-x,x],-1).astype('float32'); x=rng.random(n); det=np.stack([1-x,x],-1).astype('float32'); rr=[dict(sequence_id=str(i),label=e6.NAMES[y[i]]) for i in range(n)]
with tempfile.TemporaryDirectory() as tmp:
    d=Path(tmp); th=e6.analysis(d,rr,y,det,mc,stability=True); assert len(e6.rows(d/'predictions.tsv'))==n; assert (d/'risk_coverage.png').is_file() and (d/'stability.json').is_file(); assert e6.read(d/'metrics.json')['mcd']['selective']['coverage']>=.9
print('PASS: synthetic arithmetic, threshold, and analysis output tests (no GPU/model inference)')
