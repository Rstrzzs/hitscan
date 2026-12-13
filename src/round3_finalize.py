"""Independent fold-seed checks and fixed candidates, preserving blend_75."""
import json,joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from .data import *
from .delivery import load_frozen,sha256
from .round3 import OUT,REPORT,PROTECTED,cv as missing_cv,make as missing_make
from .round3_shapes import cv as shape_cv
from .round3_shape import ShapeLogit
from .round3_classical import cv as classical_cv,Classical
from .round2_sparse import cv as old_cv,ShrinkLogistic

def make(spec):
    family=spec['family']
    if family=='round2':return ShrinkLogistic(**spec['params'])
    if family=='shape':return ShapeLogit(**spec['params'])
    if family=='classical':return Classical(**spec['params'])
    return missing_make(spec)

def audit(spec):
    family=spec['family']
    if family=='round2':return old_cv(dict(name=spec['name'],**spec['params']),seed=137)
    if family=='shape':return shape_cv(spec,seed=137)
    if family=='classical':return classical_cv(spec,seed=137)
    return missing_cv(spec,seed=137)

def run():
    assert sha256(ROOT/'submission.csv')==PROTECTED
    train=load_training();split=joblib.load(ROOT/'artifacts/split.joblib');y=train.iloc[split['development']].target.to_numpy()
    old=joblib.load(ROOT/'artifacts/improvement/all_results.joblib');xgb=next(r for r in old if r['spec']['name']=='xgb_f0_d2_n500');gam=next(r for r in old if r['spec']['name']=='gam2_True_0_0.1_False')
    p42=[.25*xgb['p']+.75*gam['p']];p137=[.25*joblib.load(ROOT/'artifacts/improvement/audit_xgb_f0_d2_n500.joblib')['p']+.75*joblib.load(ROOT/'artifacts/improvement/audit_gam2_True_0_0.1_False.joblib')['p']]
    full=next(r.copy() for r in joblib.load(ROOT/'artifacts/round2/sparse_results.joblib') if r['spec']['name']=='compact_full_C0.1')
    full['spec']=dict(name='compact_full_C0.1',family='round2',params=dict(mode='full',C=.1))
    selected=[full,next(r for r in joblib.load(OUT/'shapes.joblib') if r['spec']['name']=='shape_minimal_mixed_1'),next(r for r in joblib.load(OUT/'classical.joblib') if r['spec']['name']=='linear_svm_C1'),next(r for r in joblib.load(OUT/'missing.joblib') if r['spec']['name']=='cat_impute_full')]
    audits=[]
    for r in selected:
        check=audit(r['spec']);audits.append(check);p42.append(r['p']);p137.append(check['p']);print('AUDIT',r['spec']['name'],r['mean'],check['mean'],flush=True)
    p42=np.column_stack(p42);p137=np.column_stack(p137)
    proposals=[np.array([1.,0,0,0,0])]
    for i in range(1,5):
        for w in [.25,.5,.75,1]:
            weights=np.zeros(5);weights[0]=1-w;weights[i]=w;proposals.append(weights)
    proposals.extend([np.array([0,.5,0,0,.5]),np.array([0,.25,.25,.25,.25]),np.array([.25,.25,.25,.25,0]),np.array([0,.5,.5,0,0])])
    scores=[]
    for weights in proposals:
        aa=roc_auc_score(y,p42@weights);bb=roc_auc_score(y,p137@weights);scores.append(dict(weights=weights.tolist(),cv42=aa,cv137=bb,average=(aa+bb)/2))
    scores.sort(key=lambda r:r['average'],reverse=True);print('BLENDS',scores[:5],flush=True)
    full_options=[r for r in scores if all(r['weights'][i]==0 for i in [0,2,3])]
    full_best=max(full_options,key=lambda r:r['average'])
    svm=next(r for r in scores if r['weights']==[0,0,0,1,0])
    chosen=[]
    for label,r in [('consensus',scores[0]),('full',full_best),('margin',svm)]:
        if r['average']<=next(r['average'] for r in scores if r['weights']==[1,0,0,0,0]):continue
        if any(c['weights']==r['weights'] for c in chosen):continue
        chosen.append(dict(label=label,**r))
    # Configuration and candidates are fixed above, before test.csv is opened.
    models=[]
    for r in selected:
        with threadpool_limits(limits=4):m=make(r['spec']).fit(train,train.target)
        models.append(m)
    baseline,manifest=load_frozen();test,sample=load_inference_data()
    assert set(test.columns)==set(['id',*FEATURES]) and test.id.is_unique
    component_p=np.column_stack([baseline.predict_proba(test)[:,1]]+[m.predict_proba(test)[:,1] for m in models])
    for candidate in chosen:
        p=component_p@candidate['weights'];frame=sample[['id']].merge(pd.DataFrame(dict(id=test.id,target=p)),on='id',how='left',validate='one_to_one',sort=False);validate_submission(frame,sample)
        name=f"round3_{candidate['label']}.csv";frame.to_csv(ROOT/'submissions'/name,index=False);candidate.update(filename=name,sha256=sha256(ROOT/'submissions'/name))
    joblib.dump(models,OUT/'finalist_models.joblib')
    changed=test.iloc[:7].copy();changed['id']=-7
    for i,m in enumerate(models):np.testing.assert_allclose(m.predict_proba(changed)[:,1],component_p[:7,i+1],rtol=0,atol=1e-12)
    assert sha256(ROOT/'submission.csv')==PROTECTED and sha256(ROOT/manifest['model_path'])==manifest['model_sha256']
    report=dict(selected=[r['spec'] for r in selected],audits=[{k:v for k,v in r.items() if k!='p'} for r in audits],proposals=scores,candidates=chosen,protected_submission_sha256=PROTECTED)
    dump_json(REPORT/'finalist.json',report);print('CANDIDATES',chosen,flush=True)

if __name__=='__main__':run()
