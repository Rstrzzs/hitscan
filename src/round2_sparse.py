"""Fold-local sparse feature selection and compact log-linear models."""
import json,hashlib,time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score,log_loss
from threadpoolctl import threadpool_limits
from .round2 import EBM,OUT,REPORT,PROTECTED
from .data import *

class CompactPrep(EBM):
    def __init__(self,mode='full',budget=False):super().__init__(impute=True);self.mode=mode;self.budget=budget
    def clean(self,X):
        z=super().clean(X)
        if self.mode in ['compact','minimal']:
            for c,value in [(YEAR,2020),(SIZE,1),(AGE,12),(CONTROL,0)]:z[c]=value
        if self.mode=='minimal':
            for c in [TEAM,LANG]:z[c]=1
            z[ENGINE]='Unknown'
        if self.budget:
            v=pd.to_numeric(X[BUDGET],errors='coerce');lo,hi=BOUNDS[BUDGET];z[BUDGET]=np.log1p(v.mask(~v.between(lo,hi)))
        return z

class ShrinkLogistic:
    def __init__(self,mode='full',budget=False,C=.1,l1_ratio=0):self.mode=mode;self.budget=budget;self.C=C;self.l1_ratio=l1_ratio
    def matrix(self,X,fit=False):
        z=self.pre.matrix(X,fit);nums=[c for c in z if c in NUMERIC];flags=[c for c in z if c.endswith(' missing')]
        if fit:
            self.scale=StandardScaler();self.cat=OneHotEncoder(handle_unknown='ignore',sparse_output=False)
            a=self.scale.fit_transform(z[nums]);b=self.cat.fit_transform(z[[GENRE,ENGINE]])
        else:a=self.scale.transform(z[nums]);b=self.cat.transform(z[[GENRE,ENGINE]])
        return np.column_stack([a,b,z[flags].to_numpy()])
    def fit(self,X,y):
        self.pre=CompactPrep(self.mode,self.budget);a=self.matrix(X,True)
        self.model=LogisticRegression(alpha=1/self.C,l1_ratio=self.l1_ratio,solver='saga' if self.l1_ratio else 'lbfgs',max_iter=5000,random_state=42)
        self.model.fit(a,y);return self
    def predict_proba(self,X):return self.model.predict_proba(self.matrix(X))

def configurations():
    for mode in ['full','compact','minimal']:
        for C in [.1,1]:yield dict(name=f'compact_{mode}_C{C}',mode=mode,C=C)
    for ratio in [.5,1]:
        for C in [.03,.1,1]:yield dict(name=f'elastic_{ratio}_C{C}',l1_ratio=ratio,C=C)
    for C in [.1,1]:yield dict(name=f'budget_C{C}',budget=True,C=C)

def cv(spec,seed=42):
    train=load_training();split=joblib.load(ROOT/'artifacts/split.joblib');X=train.iloc[split['development']];y=X.target.to_numpy()
    key=hashlib.sha256(json.dumps([spec,seed,hashlib.sha256(Path(__file__).read_bytes()).hexdigest()],sort_keys=True).encode()).hexdigest()[:16];path=OUT/f'sparse_{key}.joblib'
    if path.exists():return joblib.load(path)
    p=np.zeros(len(y));folds=[];start=time.time();params={k:v for k,v in spec.items() if k!='name'}
    for a,b in StratifiedKFold(5,shuffle=True,random_state=seed).split(X,y):
        with threadpool_limits(limits=4):m=ShrinkLogistic(**params).fit(X.iloc[a],y[a]);p[b]=m.predict_proba(X.iloc[b])[:,1]
        folds.append(roc_auc_score(y[b],p[b]))
    r=dict(spec=spec,seed=seed,p=p,folds=folds,mean=float(np.mean(folds)),auc=roc_auc_score(y,p),logloss=log_loss(y,p),seconds=time.time()-start);joblib.dump(r,path);return r

if __name__=='__main__':
    results=[]
    for spec in configurations():
        r=cv(spec);results.append(r);print('RESULT',spec['name'],r['mean'],r['auc'],r['seconds'],flush=True)
        dump_json(REPORT/'sparse_results.json',[{k:v for k,v in row.items() if k!='p'} for row in results])
    joblib.dump(results,OUT/'sparse_results.joblib')
