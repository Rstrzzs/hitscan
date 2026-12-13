"""Additional isolated shape experiments; imports the shared train-only CV protocol."""
import hashlib,json,time
import joblib
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score,log_loss
from threadpoolctl import threadpool_limits
from .data import *
from .delivery import sha256
from .round3 import OUT,REPORT,PROTECTED
from .round3_shape import ShapeLogit

def configurations():
    for mode in ['full','minimal']:
        for basis in ['mixed','audience_square','audience_spline','audience_ratios','mixed_audience']:
            for strength in [.25,1]:yield dict(name=f'shape_{mode}_{basis}_{strength}',family='shape',params=dict(mode=mode,basis=basis,strength=strength))

def cv(spec,seed=42):
    train=load_training();X=train.iloc[joblib.load(ROOT/'artifacts/split.joblib')['development']];y=X.target.to_numpy()
    source=b''.join((ROOT/f'src/{n}.py').read_bytes() for n in ['round3_shapes','round3_shape','round3_missing'])
    key=hashlib.sha256(json.dumps([spec,seed,hashlib.sha256(source).hexdigest()],sort_keys=True).encode()).hexdigest()[:18];path=OUT/f'shape_{key}.joblib'
    if path.exists():return joblib.load(path)
    start=time.time();p=np.zeros(len(y));folds=[]
    for a,b in StratifiedKFold(5,shuffle=True,random_state=seed).split(X,y):
        with threadpool_limits(limits=4):m=ShapeLogit(**spec['params']).fit(X.iloc[a],y[a]);p[b]=m.predict_proba(X.iloc[b])[:,1]
        folds.append(roc_auc_score(y[b],p[b]))
    result=dict(spec=spec,seed=seed,p=p,folds=folds,mean=float(np.mean(folds)),auc=roc_auc_score(y,p),logloss=log_loss(y,p),seconds=time.time()-start);joblib.dump(result,path);return result

if __name__=='__main__':
    assert sha256(ROOT/'submission.csv')==PROTECTED
    results=[]
    for spec in configurations():
        r=cv(spec);results.append(r);print('RESULT',spec['name'],r['mean'],r['auc'],flush=True)
        dump_json(REPORT/'shapes.json',[{k:v for k,v in row.items() if k!='p'} for row in results]);joblib.dump(results,OUT/'shapes.joblib')
