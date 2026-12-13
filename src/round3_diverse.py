"""One validated candidate per distinct family, without leaderboard-driven row edits."""
import json,joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .data import *
from .delivery import sha256,load_frozen
from .round3 import OUT,REPORT,PROTECTED,cv as density_cv,make as density_make
from .round2 import EBM,cv as ebm_cv
from .round2_rankboost import PairBoost,cv as pair_cv
from .round3_primitives import PrimitiveLogit,cv as primitive_cv
from .round3_direct_auc import DirectAUC,cv as auc_cv

def run():
    assert sha256(ROOT/'submission.csv')==PROTECTED
    ebm=max(joblib.load(ROOT/'artifacts/round2/results.joblib'),key=lambda r:r['mean'])
    pair=max([r for r in joblib.load(ROOT/'artifacts/round2/rankboost_results.joblib') if r['spec'].get('family')=='cat'],key=lambda r:r['mean'])
    density=max(joblib.load(OUT/'generative.joblib'),key=lambda r:r['mean'])
    primitive=max(joblib.load(OUT/'primitives.joblib'),key=lambda r:r['mean'])
    auc=max(joblib.load(OUT/'direct_auc.joblib'),key=lambda r:r['mean'])
    rows=[];models=[];t=load_training()
    candidates=[('ebm',ebm,ebm_cv),('pair_cat',pair,pair_cv),('density',density,density_cv),('free_price',primitive,primitive_cv),('direct_auc',auc,auc_cv)]
    for label,r,cvfunc in candidates:
        check=cvfunc(r['spec'],seed=137)
        print('AUDIT',label,r['mean'],check['mean'],flush=True)
        if min(r['mean'],check['mean'])<.88:continue
        spec=r['spec'];params={k:v for k,v in spec.items() if k!='name'}
        if label=='ebm':model=EBM(**params)
        elif label=='pair_cat':model=PairBoost(**params)
        elif label=='density':model=density_make(spec)
        elif label=='free_price':model=PrimitiveLogit(**spec['params'])
        else:model=DirectAUC(**spec['params'])
        with threadpool_limits(limits=4):model.fit(t,t.target)
        rows.append(dict(label=label,spec=spec,cv42={k:v for k,v in r.items() if k!='p'},cv137={k:v for k,v in check.items() if k!='p'}));models.append(model)
        dump_json(REPORT/'diverse_audits.json',rows)
    # All family representatives and parameters were selected above using train only.
    x,sample=load_inference_data();assert set(x.columns)==set(['id',*FEATURES]) and x.id.is_unique
    for record,model in zip(rows,models):
        p=model.predict_proba(x)[:,1];out=sample[['id']].merge(pd.DataFrame(dict(id=x.id,target=p)),on='id',how='left',validate='one_to_one',sort=False);validate_submission(out,sample)
        name=f"round3_{record['label']}.csv";out.to_csv(ROOT/'submissions'/name,index=False);record.update(filename=name,sha256=sha256(ROOT/'submissions'/name))
        mini=x.iloc[:7].copy();mini.id=-999;np.testing.assert_allclose(model.predict_proba(mini)[:,1],p[:7],rtol=0,atol=1e-12)
    joblib.dump(models,OUT/'diverse_models.joblib');loaded=joblib.load(OUT/'diverse_models.joblib')
    for a,b in zip(models,loaded):np.testing.assert_allclose(a.predict_proba(x.iloc[:7]),b.predict_proba(x.iloc[:7]),rtol=0,atol=1e-12)
    _,manifest=load_frozen();assert sha256(ROOT/'submission.csv')==PROTECTED and sha256(ROOT/manifest['model_path'])==manifest['model_sha256']
    dump_json(REPORT/'diverse_finalist.json',rows);print('CANDIDATES',[r['filename'] for r in rows],flush=True)

if __name__=='__main__':run()
