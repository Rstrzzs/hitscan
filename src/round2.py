"""Independent second round; preserves the frozen delivery and validated CSV."""
import json,hashlib,time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import IterativeImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score,log_loss
from interpret.glassbox import ExplainableBoostingClassifier
from threadpoolctl import threadpool_limits
from .data import *

OUT=ROOT/'artifacts/round2';OUT.mkdir(exist_ok=True,parents=True)
REPORT=ROOT/'reports/round2';REPORT.mkdir(exist_ok=True,parents=True)
PROTECTED='267363f8740d3cadf9ab2b51d57a6a57850691ba6a7115c78aaabec5d8b58ea3'

class EBM:
    def __init__(self,impute=False,interactions=0,bins=128,bags=8,seed=42,rounds=4000):
        self.impute=impute;self.interactions=interactions;self.bins=bins;self.bags=bags;self.seed=seed;self.rounds=rounds
    def clean(self,X):
        z=X[[YEAR,TEAM,PRICE,LANG,SIZE,WISH,VIEWS,AGE,*BINARY,GENRE,ENGINE]].copy()
        for c in z:
            if c in NUMERIC:
                z[c]=pd.to_numeric(z[c],errors='coerce');lo,hi=BOUNDS[c];z[c]=z[c].mask(~z[c].between(lo,hi))
                if c in [TEAM,PRICE,LANG,SIZE,WISH,VIEWS]:z[c]=np.log1p(z[c])
            else:z[c]=z[c].fillna('Unknown').astype(str)
        return z
    def matrix(self,X,fit=False):
        z=self.clean(X)
        if self.impute:
            nums=[c for c in z if c in NUMERIC]
            if fit:
                self.cats=OneHotEncoder(handle_unknown='ignore',sparse_output=False)
                cats=self.cats.fit_transform(z[[GENRE,ENGINE]])
                self.imputer=IterativeImputer(max_iter=15,random_state=self.seed,skip_complete=True)
                values=self.imputer.fit_transform(np.column_stack([z[nums],cats]))[:,:len(nums)]
            else:values=self.imputer.transform(np.column_stack([z[nums],self.cats.transform(z[[GENRE,ENGINE]])]))[:,:len(nums)]
            for c in nums:z[c+' missing']=z[c].isna().astype(float)
            z[nums]=values
        return z
    def fit(self,X,y):
        z=self.matrix(X,True)
        self.model=ExplainableBoostingClassifier(interactions=self.interactions,max_bins=self.bins,max_interaction_bins=32,outer_bags=self.bags,learning_rate=.025,smoothing_rounds=200,interaction_smoothing_rounds=200,max_rounds=self.rounds,early_stopping_rounds=100,min_samples_leaf=8,reg_lambda=5,n_jobs=4,random_state=self.seed)
        self.model.fit(z,y);return self
    def predict_proba(self,X):return self.model.predict_proba(self.matrix(X))

def configurations():
    for impute in [False,True]:
        for interactions in [0,5]:
            yield dict(name=f'ebm_impute{impute}_interactions{interactions}',impute=impute,interactions=interactions)

def cv(spec,seed=42):
    data=load_training();split=joblib.load(ROOT/'artifacts/split.joblib');X=data.iloc[split['development']];y=X.target.to_numpy()
    source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    key=hashlib.sha256(json.dumps([spec,seed,source,hashlib.sha256((locate_data()/'train.csv').read_bytes()).hexdigest()],sort_keys=True).encode()).hexdigest()[:16]
    path=OUT/f'cv_{key}.joblib'
    if path.exists():return joblib.load(path)
    params={k:v for k,v in spec.items() if k!='name'};p=np.zeros(len(y));folds=[];start=time.time()
    for fold,(a,b) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(X,y)):
        with threadpool_limits(limits=4):m=EBM(**params).fit(X.iloc[a],y[a]);p[b]=m.predict_proba(X.iloc[b])[:,1]
        folds.append(roc_auc_score(y[b],p[b]));print(spec['name'],'seed',seed,'fold',fold+1,round(folds[-1],6),flush=True)
    result=dict(spec=spec,seed=seed,p=p,folds=folds,mean=float(np.mean(folds)),auc=roc_auc_score(y,p),logloss=log_loss(y,p),seconds=time.time()-start)
    joblib.dump(result,path);return result

def run():
    assert hashlib.sha256((ROOT/'submission.csv').read_bytes()).hexdigest()==PROTECTED
    results=[]
    for spec in configurations():
        r=cv(spec);results.append(r);print('RESULT',spec['name'],r['mean'],r['seconds'],flush=True)
        dump_json(REPORT/'results.json',[{k:v for k,v in row.items() if k!='p'} for row in results])
    joblib.dump(results,OUT/'results.joblib')
    assert hashlib.sha256((ROOT/'submission.csv').read_bytes()).hexdigest()==PROTECTED

if __name__=='__main__':run()
