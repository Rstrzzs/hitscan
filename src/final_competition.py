"""Compare distinct finalists on two fold assignments and train one submission."""
import itertools
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score,log_loss
from threadpoolctl import threadpool_limits
from .competitive import OUT,make
from .data import ROOT,load_data,dump_json,validate_submission

def run():
    t,x,s=load_data();spl=joblib.load(ROOT/'artifacts/split.joblib');dev=t.iloc[spl['development']];y=dev.target.to_numpy()
    rows=sorted(joblib.load(OUT/'all_results.joblib'),key=lambda r:r['mean'],reverse=True)
    selected=[next(r for r in rows if r['spec']['family']==f) for f in ['gam','probit','rank']]
    baseline=next(r for r in rows if r['spec']['name']=='xgb_f0_d2_n500');selected.append(baseline)
    audited=[]
    for r in selected:
        spec=r['spec'];path=OUT/('audit_'+spec['name']+'.joblib')
        if path.exists():a=joblib.load(path)
        else:
            p=np.zeros(len(y));folds=[]
            for ii,jj in StratifiedKFold(5,shuffle=True,random_state=137).split(dev,y):
                with threadpool_limits(limits=4):m=make(spec).fit(dev.iloc[ii],y[ii]);p[jj]=m.predict_proba(dev.iloc[jj])[:,1]
                folds.append(roc_auc_score(y[jj],p[jj]))
            a=dict(spec=spec,p=p,folds=folds,mean=float(np.mean(folds)),auc=roc_auc_score(y,p));joblib.dump(a,path)
        audited.append(a);print('AUDIT',spec['name'],a['mean'],flush=True)
    blends=[]
    for counts in itertools.product(range(5),repeat=4):
        if sum(counts)!=4:continue
        w=np.array(counts)/4
        pp=sum(r['p']*q for r,q in zip(selected,w));qq=sum(r['p']*q for r,q in zip(audited,w))
        score42=roc_auc_score(y,pp);score137=roc_auc_score(y,qq)
        blends.append(dict(weights=w.tolist(),cv42=score42,cv137=score137,average=(score42+score137)/2))
    blends.sort(key=lambda r:r['average'],reverse=True);print('BEST',blends[:5],flush=True)
    weights=blends[0]['weights'];pt=np.zeros(len(x));ph=np.zeros(len(spl['holdout']));hold=t.iloc[spl['holdout']];models=[]
    for r,w in zip(selected,weights):
        if not w:continue
        with threadpool_limits(limits=4):
            m=make(r['spec']).fit(dev,y);ph+=w*m.predict_proba(hold)[:,1]
            m=make(r['spec']).fit(t,t.target);pt+=w*m.predict_proba(x)[:,1]
        models.append((w,m))
    result=s[['id']].merge(pd.DataFrame(dict(id=x.id,target=pt)),on='id',how='left',validate='one_to_one');validate_submission(result,s)
    filename='submission_finalist.csv';result.to_csv(ROOT/'submissions'/filename,index=False);joblib.dump(models,OUT/'finalist_models.joblib')
    # Check serialization and invariance to ID and batch size.
    loaded=joblib.load(OUT/'finalist_models.joblib');mini=x.iloc[:7].copy();mini.id=-100
    assert np.allclose(pt[:7],sum(w*m.predict_proba(mini)[:,1] for w,m in loaded),atol=1e-12)
    report=dict(selected=[r['spec'] for r in selected],audit=[{k:v for k,v in r.items() if k!='p'} for r in audited],blends=blends,holdout_auc=roc_auc_score(hold.target,ph),holdout_logloss=log_loss(hold.target,ph),submission=filename)
    dump_json(ROOT/'reports/improvement/finalist.json',report);print('FINAL',report,flush=True)

if __name__=='__main__':run()
