"""Cross-validation of the L2 penalty lambda of model A (leave-one-season-out on 2014-2019, metric: pair accuracy
of the strength order). Usage: python -m f1duel.tune_lambda -> results/forest/cv_lambda.json"""
import numpy as np, pandas as pd, json
from f1duel.data import build
from f1duel.model import CarProfile
from f1duel.montecarlo import OrderModel, FEAT_A
from f1duel.forest import race_scores
d=build(); res={}
for lam in (0.01,0.1,1,10,100,1000):
    right=pairs=0
    for y in range(2014,2020):
        tr=d[(d.year<=2019)&(d.year!=y)&(d.year>=2010)]; te=d[d.year==y].reset_index(drop=True)
        prof=CarProfile().fit(tr); trt=prof.transform(tr); tet=prof.transform(te)
        m=OrderModel().fit(trt,FEAT_A,l2=lam)
        s=race_scores(tet,-m.strength(tet))
        right+=s.right.sum(); pairs+=s.pairs.sum()
    res[lam]=right/pairs; print(lam, round(right/pairs,4), flush=True)
json.dump(res,open('results/forest/cv_lambda.json','w'),indent=1)
