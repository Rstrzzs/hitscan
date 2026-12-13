"""Fresh five-fold audit on all train rows; keeps competition test entirely closed."""
import argparse,hashlib,json,time
import joblib
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score,log_loss,brier_score_loss
from threadpoolctl import threadpool_limits
from .data import *
from .delivery import sha256
from .round3 import OUT,REPORT,PROTECTED
from .competitive import make as original_make
from .round2_sparse import ShrinkLogistic
from .round2 import EBM
from .round2_rankboost import PairBoost
from .round3_shape import ShapeLogit
from .round3_primitives import PrimitiveLogit
from .round3_direct_auc import DirectAUC

class ResearchMix:
    def __init__(self,recipes,weights):self.recipes=recipes;self.weights=np.asarray(weights)
    def fit(self,X,y):
        assert np.isclose(self.weights.sum(),1)
        self.models=[make(r).fit(X,y) for r in self.recipes];return self
    def predict_proba(self,X):return sum(w*m.predict_proba(X) for w,m in zip(self.weights,self.models))

class Subbag:
    def __init__(self,recipe):self.recipe=recipe
    def fit(self,X,y):
        y=np.asarray(y);self.models=[]
        for a,b in StratifiedKFold(5,shuffle=True,random_state=42).split(X,y):self.models.append(make(self.recipe).fit(X.iloc[a],y[a]))
        return self
    def predict_proba(self,X):return sum(m.predict_proba(X) for m in self.models)/len(self.models)

def make(r):
    family=r['family'];params=r.get('params',{})
    if family=='mix':return ResearchMix(**params)
    if family=='bag':return Subbag(**params)
    cls={'full':ShrinkLogistic,'shape':ShapeLogit,'primitive':PrimitiveLogit,'direct_auc':DirectAUC,'ebm':EBM,'pair_cat':PairBoost}.get(family)
    return cls(**params) if cls else original_make(r)

def recipes():
    fixed=json.loads((ROOT/'reports/improvement/candidate.json').read_text(encoding='utf-8'))
    core=dict(name='full_core',family='full',params=dict(mode='full',C=.1))
    shape=dict(name='compact_shape',family='shape',params=dict(mode='minimal',basis='mixed',strength=1))
    primitive=dict(name='free_price',family='primitive',params=dict(mode='minimal',price='log',language='log',free=True))
    return [dict(name='baseline_blend75_refit',family='mix',params=dict(recipes=fixed['selected'],weights=[.25,.75])),core,shape,
            dict(name='consensus',family='mix',params=dict(recipes=[core,shape],weights=[.5,.5])),primitive,
            dict(name='direct_auc',family='direct_auc',params=dict(mode='minimal',temperature=.5,penalty=.1)),
            dict(name='ebm',family='ebm',params=dict(impute=True,interactions=0)),
            dict(name='pair_cat',family='pair_cat',params=dict(family='cat',depth=4,trees=300)),
            dict(name='subbag_full',family='bag',params=dict(recipe=core)),dict(name='subbag_free_price',family='bag',params=dict(recipe=primitive))]

def cv(recipe,seed=2026):
    t=load_training();y=t.target.to_numpy();source=(ROOT/'src/round3_fullcv.py').read_bytes()
    key=hashlib.sha256(json.dumps([recipe,seed,sha256(locate_data()/'train.csv'),hashlib.sha256(source).hexdigest()],sort_keys=True).encode()).hexdigest()[:18]
    path=OUT/f'fullcv_{key}.joblib'
    if path.exists():return joblib.load(path)
    p=np.zeros(len(y));folds=[];start=time.time();models=[]
    for f,(a,b) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(t,y)):
        with threadpool_limits(limits=4):m=make(recipe).fit(t.iloc[a],y[a]);p[b]=m.predict_proba(t.iloc[b])[:,1]
        models.append(m);folds.append(roc_auc_score(y[b],p[b]));print('FULLCV',recipe['name'],'fold',f+1,folds[-1],flush=True)
    result=dict(spec=recipe,seed=seed,protocol='5-fold on all 6400 train rows; competition test closed',p=p,folds=folds,mean=float(np.mean(folds)),std=float(np.std(folds)),auc=roc_auc_score(y,p),logloss=log_loss(y,p),brier=brier_score_loss(y,p),seconds=time.time()-start)
    joblib.dump(result,path);joblib.dump(models,OUT/f'fullcv_models_{key}.joblib');return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--start',type=int,default=0);p.add_argument('--stop',type=int,default=10);a=p.parse_args()
    assert sha256(ROOT/'submission.csv')==PROTECTED
    rows=[]
    for r in recipes()[a.start:a.stop]:
        result=cv(r);rows.append(result);dump_json(REPORT/f'fullcv_{a.start}_{a.stop}.json',[{k:v for k,v in x.items() if k!='p'} for x in rows]);joblib.dump(rows,OUT/f'fullcv_{a.start}_{a.stop}.joblib')
