"""Audit the compact finalist on a second split, then frozen final inference."""
import json,hashlib
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
from .round2 import OUT,REPORT,PROTECTED
from .round2_sparse import cv,ShrinkLogistic
from .data import *
from .delivery import load_frozen

def run():
    t=load_training();split=joblib.load(ROOT/'artifacts/split.joblib');X=t.iloc[split['development']];y=X.target.to_numpy()
    rows=joblib.load(OUT/'sparse_results.joblib');best=max(rows,key=lambda r:r['mean']);audit=cv(best['spec'],seed=137)
    old=joblib.load(ROOT/'artifacts/improvement/all_results.joblib')
    base42=.25*next(r['p'] for r in old if r['spec']['name']=='xgb_f0_d2_n500')+.75*next(r['p'] for r in old if r['spec']['name']=='gam2_True_0_0.1_False')
    base137=.25*joblib.load(ROOT/'artifacts/improvement/audit_xgb_f0_d2_n500.joblib')['p']+.75*joblib.load(ROOT/'artifacts/improvement/audit_gam2_True_0_0.1_False.joblib')['p']
    blends=[]
    for w in [0,.25,.5,.75,1]:
        p=(1-w)*base42+w*best['p'];q=(1-w)*base137+w*audit['p']
        aa=roc_auc_score(y,p);bb=roc_auc_score(y,q);blends.append(dict(compact_weight=w,cv42=aa,cv137=bb,average=(aa+bb)/2))
    blends.sort(key=lambda r:r['average'],reverse=True)
    params={k:v for k,v in best['spec'].items() if k!='name'}
    with threadpool_limits(limits=4):m=ShrinkLogistic(**params).fit(t,t.target)
    joblib.dump(m,OUT/'compact_final.joblib');baseline,manifest=load_frozen()
    # Test is first opened here, after the configuration and blend weights are fixed.
    x,s=load_inference_data();p=m.predict_proba(x)[:,1];base=baseline.predict_proba(x)[:,1]
    assert x.id.is_unique and set(x.columns)==set(['id',*FEATURES])
    candidates=[]
    weights=sorted(set([1,blends[0]['compact_weight']]))
    for w in weights:
        if w==0:continue
        pred=(1-w)*base+w*p
        name='round2_compact.csv' if w==1 else f'round2_compact_blend_{int(w*100)}.csv'
        frame=s[['id']].merge(pd.DataFrame(dict(id=x.id,target=pred)),on='id',how='left',validate='one_to_one',sort=False);validate_submission(frame,s);frame.to_csv(ROOT/'submissions'/name,index=False)
        candidates.append(dict(filename=name,compact_weight=w,sha256=hashlib.sha256((ROOT/'submissions'/name).read_bytes()).hexdigest()))
    mini=x.iloc[:7].copy();mini.id=-99
    assert np.allclose(m.predict_proba(mini)[:,1],p[:7],rtol=0,atol=1e-12)
    assert hashlib.sha256((ROOT/'submission.csv').read_bytes()).hexdigest()==PROTECTED
    report=dict(best={k:v for k,v in best.items() if k!='p'},audit={k:v for k,v in audit.items() if k!='p'},blends=blends,candidates=candidates,baseline_manifest=manifest,protected_submission_unchanged=True)
    dump_json(REPORT/'finalist.json',report);print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':run()
