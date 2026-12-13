"""Residual boosting anchored to the fold-trained log-linear baseline."""
import hashlib,json,time
import joblib
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score,log_loss
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier
from .data import *
from .delivery import sha256
from .round3 import OUT,REPORT,PROTECTED
from .round3_missing import GroupLogit,clean_frame

class ResidualBoost:
    def __init__(self,mode='full',depth=2,trees=80,monotone=False):self.mode=mode;self.depth=depth;self.trees=trees;self.monotone=monotone
    def fit(self,X,y):
        self.pre=GroupLogit(mode=self.mode,C=.1).fit(X,y);a=self.pre.matrix(X);base=self.pre.model.decision_function(a)
        _,nums,_=clean_frame(X,self.mode);constraints=[0]*a.shape[1]
        if self.monotone:
            for col in [WISH,VIEWS]:constraints[nums.index(col)]=1
        self.model=XGBClassifier(n_estimators=self.trees,max_depth=self.depth,learning_rate=.03,min_child_weight=20,reg_lambda=30,reg_alpha=.1,gamma=.5,subsample=.85,colsample_bytree=1,max_bin=64,monotone_constraints=tuple(constraints),objective='binary:logistic',n_jobs=4,random_state=42)
        self.model.fit(a,y,base_margin=base);return self
    def predict_proba(self,X):
        a=self.pre.matrix(X);base=self.pre.model.decision_function(a)
        return self.model.predict_proba(a,base_margin=base)

def configurations():
    for mode in ['full','minimal']:
        for depth,trees in [(1,80),(2,80),(2,240)]:
            for monotone in [False,True]:yield dict(name=f'residual_{mode}_d{depth}_n{trees}_mono{monotone}',family='residual',params=dict(mode=mode,depth=depth,trees=trees,monotone=monotone))

def cv(spec,seed=42):
    train=load_training();X=train.iloc[joblib.load(ROOT/'artifacts/split.joblib')['development']];y=X.target.to_numpy()
    source=(ROOT/'src/round3_residual.py').read_bytes()+(ROOT/'src/round3_missing.py').read_bytes()
    key=hashlib.sha256(json.dumps([spec,seed,hashlib.sha256(source).hexdigest()],sort_keys=True).encode()).hexdigest()[:18];path=OUT/f'residual_{key}.joblib'
    if path.exists():return joblib.load(path)
    start=time.time();p=np.zeros(len(y));folds=[]
    for a,b in StratifiedKFold(5,shuffle=True,random_state=seed).split(X,y):
        with threadpool_limits(limits=4):m=ResidualBoost(**spec['params']).fit(X.iloc[a],y[a]);p[b]=m.predict_proba(X.iloc[b])[:,1]
        folds.append(roc_auc_score(y[b],p[b]))
    result=dict(spec=spec,seed=seed,p=p,folds=folds,mean=float(np.mean(folds)),auc=roc_auc_score(y,p),logloss=log_loss(y,p),seconds=time.time()-start);joblib.dump(result,path);return result

if __name__=='__main__':
    assert sha256(ROOT/'submission.csv')==PROTECTED
    results=[]
    for spec in configurations():
        r=cv(spec);results.append(r);print('RESULT',spec['name'],r['mean'],r['auc'],flush=True)
        dump_json(REPORT/'residual.json',[{k:v for k,v in row.items() if k!='p'} for row in results]);joblib.dump(results,OUT/'residual.joblib')
