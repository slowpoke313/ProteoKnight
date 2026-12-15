import numpy as np
from proteoknight.metrics import mc_summary,reliability,risk_coverage,classification,cutoff

def test_population_variance():
    draws=np.array([[[.2,.8],[.6,.4]]])
    p,v,h,eh,mi=mc_summary(draws)
    assert np.allclose(p,[[.4,.6]]) and np.allclose(v,[[.04,.04]])
    assert np.allclose(h-eh,mi) and mi[0]>0

def test_metrics_and_ties():
    y=np.array([0,1,1,0]); p=np.array([[.9,.1],[.2,.8],[.9,.1],[.7,.3]])
    m=classification(y,p,["a","b"])
    assert m["accuracy"]==.75 and m["confusion_raw"]==[[2,0],[1,1]]
    ece,r=reliability(y,p); assert sum(x["count"] for x in r)==4 and 0<=ece<=1
    cov,risk,area=risk_coverage([False,True,False],[.1,.1,.2])
    assert np.allclose(cov,[2/3,1]) and np.allclose(risk,[.5,1/3])
    assert cutoff(p,.5)==.9
