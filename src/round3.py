"""Third research round, isolated from the frozen delivery."""
import hashlib,json,time,argparse
from pathlib import Path
import joblib
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score,log_loss
from threadpoolctl import threadpool_limits
from .data import *
from .delivery import sha256
from .round3_generative import GenerativeGame
from .round3_missing import GroupLogit,PatternExperts

OUT=ROOT/'artifacts/round3';OUT.mkdir(exist_ok=True,parents=True)
REPORT=ROOT/'reports/round3';REPORT.mkdir(exist_ok=True,parents=True)
PROTECTED='267363f8740d3cadf9ab2b51d57a6a57850691ba6a7115c78aaabec5d8b58ea3'

def make(spec):
    family=spec['family'];params=spec['params']
    return {'generative':GenerativeGame,'group':GroupLogit,'patterns':PatternExperts}[family](**params)

def specs(family):
    if family=='generative':
        for k in [1,2]:
            for wide in [False,True]:
                for shrink in [.05,.2]:yield dict(name=f'gmm_k{k}_wide{wide}_shrink{shrink}',family=family,params=dict(k=k,wide=wide,shrink=shrink))
        yield dict(name='gmm_k3_narrow',family=family,params=dict(k=3,wide=False,shrink=.1))
    else:
        for mode in ['full','minimal']:
            for group in ['indie','genre','indie_genre']:
                yield dict(name=f'group_{group}_{mode}',family='group',params=dict(mode=mode,group=group,C=.1))
            yield dict(name=f'cat_impute_{mode}',family='group',params=dict(mode=mode,cat_impute=True,C=.1))
            for complete in [True,False]:
                for C in [.1,1]:yield dict(name=f'pattern_{mode}_complete{complete}_C{C}',family='patterns',params=dict(mode=mode,C=C,complete=complete))

def cv(spec,seed=42):
    t=load_training();X=t.iloc[joblib.load(ROOT/'artifacts/split.joblib')['development']];y=X.target.to_numpy()
    source=b''.join((ROOT/f'src/{n}.py').read_bytes() for n in ['round3','round3_missing','round3_generative'])
    key=hashlib.sha256(json.dumps([spec,seed,hashlib.sha256(source).hexdigest(),sha256(locate_data()/'train.csv')],sort_keys=True).encode()).hexdigest()[:18];path=OUT/f'cv_{key}.joblib'
    if path.exists():return joblib.load(path)
    start=time.time();p=np.zeros(len(y));folds=[]
    for fold,(a,b) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(X,y)):
        with threadpool_limits(limits=4):m=make(spec).fit(X.iloc[a],y[a]);p[b]=m.predict_proba(X.iloc[b])[:,1]
        folds.append(roc_auc_score(y[b],p[b]));print(spec['name'],'fold',fold+1,round(folds[-1],6),flush=True)
    assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
    result=dict(spec=spec,seed=seed,p=p,folds=folds,mean=float(np.mean(folds)),auc=roc_auc_score(y,p),logloss=log_loss(y,p),seconds=time.time()-start);joblib.dump(result,path);return result

def run(family):
    assert sha256(ROOT/'submission.csv')==PROTECTED
    rows=[]
    for spec in specs(family):
        r=cv(spec);rows.append(r);print('RESULT',spec['name'],r['mean'],r['seconds'],flush=True)
        dump_json(REPORT/f'{family}.json',[{k:v for k,v in row.items() if k!='p'} for row in rows]);joblib.dump(rows,OUT/f'{family}.joblib')
    assert sha256(ROOT/'submission.csv')==PROTECTED

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--family',choices=['generative','missing'],required=True);run(p.parse_args().family)
