"""Hierarchically shrunk audience effects by game type/genre, after imputation."""
import hashlib,json,time
import joblib
import numpy as np
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score,log_loss
from threadpoolctl import threadpool_limits
from .data import *
from .delivery import sha256
from .round3 import OUT,REPORT,PROTECTED
from .round3_missing import GroupLogit,clean_frame

class ContextLogit:
    def __init__(self,mode='full',context='indie',strength=.25):self.mode=mode;self.context=context;self.strength=strength
    def matrix(self,X,fit=False):
        if fit:self.pre=GroupLogit(mode=self.mode,C=.1)
        a=self.pre.matrix(X,fit);_,nums,_=clean_frame(X,self.mode)
        raw=a*self.pre.scale.scale_+self.pre.scale.mean_
        audience=a[:,[nums.index(c) for c in [PRICE,WISH,VIEWS]]]
        if self.context=='indie':extra=audience*(raw[:,nums.index(INDIE)]-.5)[:,None]
        else:
            columns=[GENRE] if self.context=='genre' else [AGE,YEAR]
            labels=X[columns].fillna('Unknown').astype(str)
            if fit:self.encoder=OneHotEncoder(handle_unknown='ignore',sparse_output=False).fit(labels)
            gate=self.encoder.transform(labels)
            extra=(audience[:,:,None]*gate[:,None,:]).reshape(len(X),-1) if self.context=='genre' else gate
        if fit:self.extra_scale=StandardScaler().fit(extra)
        return np.column_stack([a,self.extra_scale.transform(extra)*self.strength])
    def fit(self,X,y):
        a=self.matrix(X,True);self.model=LogisticRegression(alpha=10,max_iter=2500,random_state=42).fit(a,y);return self
    def predict_proba(self,X):return self.model.predict_proba(self.matrix(X))

def configurations():
    for mode in ['full','minimal']:
        for context in ['indie','genre','discrete']:
            for strength in [.25,1]:yield dict(name=f'context_{mode}_{context}_{strength}',family='context',params=dict(mode=mode,context=context,strength=strength))

def cv(spec,seed=42):
    t=load_training();X=t.iloc[joblib.load(ROOT/'artifacts/split.joblib')['development']];y=X.target.to_numpy()
    source=(ROOT/'src/round3_context.py').read_bytes()+(ROOT/'src/round3_missing.py').read_bytes()
    key=hashlib.sha256(json.dumps([spec,seed,hashlib.sha256(source).hexdigest()],sort_keys=True).encode()).hexdigest()[:18];path=OUT/f'context_{key}.joblib'
    if path.exists():return joblib.load(path)
    start=time.time();p=np.zeros(len(y));folds=[]
    for a,b in StratifiedKFold(5,shuffle=True,random_state=seed).split(X,y):
        with threadpool_limits(limits=4):m=ContextLogit(**spec['params']).fit(X.iloc[a],y[a]);p[b]=m.predict_proba(X.iloc[b])[:,1]
        folds.append(roc_auc_score(y[b],p[b]))
    r=dict(spec=spec,seed=seed,p=p,folds=folds,mean=float(np.mean(folds)),auc=roc_auc_score(y,p),logloss=log_loss(y,p),seconds=time.time()-start);joblib.dump(r,path);return r

if __name__=='__main__':
    assert sha256(ROOT/'submission.csv')==PROTECTED
    results=[]
    for spec in configurations():
        r=cv(spec);results.append(r);print('RESULT',spec['name'],r['mean'],r['auc'],flush=True)
        dump_json(REPORT/'context.json',[{k:v for k,v in row.items() if k!='p'} for row in results]);joblib.dump(results,OUT/'context.joblib')
