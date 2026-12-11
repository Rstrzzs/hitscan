"""Independent fold-seed audit and reproducible final candidates."""
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score,log_loss
from threadpoolctl import threadpool_limits
from .competitive import make,OUT
from .data import ROOT,load_data,dump_json,validate_submission

def run():
    train,test,sample=load_data();spl=joblib.load(ROOT/'artifacts/split.joblib')
    dev=train.iloc[spl['development']];y=dev.target.to_numpy()
    rows=joblib.load(OUT/'all_results.joblib');rows=sorted(rows,key=lambda r:r['mean'],reverse=True)
    baseline=next(r for r in rows if r['spec']['name']=='xgb_f0_d2_n500')
    gam=next(r for r in rows if r['spec']['family']=='gam')
    selected=[baseline,gam];audit=[]
    for r in selected:
        spec=r['spec'];path=OUT/('audit_'+spec['name']+'.joblib')
        if path.exists():result=joblib.load(path)
        else:
            p=np.zeros(len(y));folds=[]
            for a,b in StratifiedKFold(5,shuffle=True,random_state=137).split(dev,y):
                with threadpool_limits(limits=4):m=make(spec).fit(dev.iloc[a],y[a]);p[b]=m.predict_proba(dev.iloc[b])[:,1]
                folds.append(roc_auc_score(y[b],p[b]))
            result=dict(spec=spec,p=p,folds=folds,mean=float(np.mean(folds)),auc=roc_auc_score(y,p));joblib.dump(result,path)
        audit.append(result);print('AUDIT',spec['name'],result['mean'],flush=True)
    summary=[]
    for w in [0,.25,.5,.75,1]:
        weights=np.array([1-w,w]);p=sum(r['p']*q for r,q in zip(selected,weights));q=sum(r['p']*v for r,v in zip(audit,weights))
        summary.append(dict(weights=weights.tolist(),cv42=roc_auc_score(y,p),cv137=roc_auc_score(y,q),average=(roc_auc_score(y,p)+roc_auc_score(y,q))/2))
    summary.sort(key=lambda r:r['average'],reverse=True);print('BLENDS',summary,flush=True)
    weights=summary[0]['weights'];hold=train.iloc[spl['holdout']];ph=np.zeros(len(hold));pt=np.zeros(len(test));models=[]
    for r,w in zip(selected,weights):
        if not w:continue
        with threadpool_limits(limits=4):
            model=make(r['spec']).fit(dev,y);ph+=w*model.predict_proba(hold)[:,1]
            final=make(r['spec']).fit(train,train.target);pt+=w*final.predict_proba(test)[:,1]
        models.append((w,final))
    submission=pd.DataFrame({'id':test.id,'target':pt});submission=sample[['id']].merge(submission,on='id',how='left',validate='one_to_one');validate_submission(submission,sample)
    submission.to_csv(ROOT/'submissions/submission_competitive_blend.csv',index=False)
    joblib.dump(models,OUT/'candidate_models.joblib')
    report=dict(selected=[r['spec'] for r in selected],audit=[{k:v for k,v in r.items() if k!='p'} for r in audit],blends=summary,holdout_auc=roc_auc_score(hold.target,ph),holdout_logloss=log_loss(hold.target,ph),submission='submissions/submission_competitive_blend.csv')
    dump_json(ROOT/'reports/improvement/candidate.json',report);print('FINAL',report,flush=True)

if __name__=='__main__':run()
