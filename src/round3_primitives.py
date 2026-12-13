"""Separate physical-unit and log effects, with an explicit free-to-play indicator."""
import hashlib,json,time
import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score,log_loss
from threadpoolctl import threadpool_limits
from .data import *
from .delivery import sha256
from .round3 import OUT,REPORT,PROTECTED
from .round3_missing import GroupLogit,clean_frame

class PrimitiveLogit:
    def __init__(self,mode='full',price='linear',language='linear',free=True):self.mode=mode;self.price=price;self.language=language;self.free=free
    def matrix(self,X,fit=False):
        if fit:self.pre=GroupLogit(mode=self.mode,C=.1)
        a=self.pre.matrix(X,fit);_,nums,_=clean_frame(X,self.mode);raw=a*self.pre.scale.scale_+self.pre.scale.mean_;numeric=raw[:,:len(nums)].copy()
        for col,kind in [(PRICE,self.price),(LANG,self.language)]:
            if col not in nums:continue
            j=nums.index(col)
            if kind=='linear':numeric[:,j]=np.expm1(numeric[:,j])
            elif kind=='sqrt':numeric[:,j]=np.sqrt(np.maximum(np.expm1(numeric[:,j]),0))
        if fit:self.scale=StandardScaler().fit(numeric)
        extra=X[PRICE].eq(0).to_numpy(float)[:,None] if self.free else np.empty((len(X),0))
        return np.column_stack([self.scale.transform(numeric),raw[:,len(nums):],extra])
    def fit(self,X,y):
        a=self.matrix(X,True);self.model=LogisticRegression(alpha=10,max_iter=2000,random_state=42).fit(a,y);return self
    def predict_proba(self,X):return self.model.predict_proba(self.matrix(X))

def configurations():
    for mode in ['full','minimal']:
        for price in ['linear','log','sqrt']:
            for language in (['linear','log'] if mode=='full' else ['log']):
                for free in [False,True]:yield dict(name=f'primitive_{mode}_price{price}_lang{language}_free{free}',family='primitive',params=dict(mode=mode,price=price,language=language,free=free))

def cv(spec,seed=42):
    t=load_training();X=t.iloc[joblib.load(ROOT/'artifacts/split.joblib')['development']];y=X.target.to_numpy()
    source=(ROOT/'src/round3_primitives.py').read_bytes()+(ROOT/'src/round3_missing.py').read_bytes()
    key=hashlib.sha256(json.dumps([spec,seed,hashlib.sha256(source).hexdigest()],sort_keys=True).encode()).hexdigest()[:18];path=OUT/f'primitive_{key}.joblib'
    if path.exists():return joblib.load(path)
    start=time.time();p=np.zeros(len(y));folds=[]
    for a,b in StratifiedKFold(5,shuffle=True,random_state=seed).split(X,y):
        with threadpool_limits(limits=4):m=PrimitiveLogit(**spec['params']).fit(X.iloc[a],y[a]);p[b]=m.predict_proba(X.iloc[b])[:,1]
        folds.append(roc_auc_score(y[b],p[b]))
    r=dict(spec=spec,seed=seed,p=p,folds=folds,mean=float(np.mean(folds)),auc=roc_auc_score(y,p),logloss=log_loss(y,p),seconds=time.time()-start);joblib.dump(r,path);return r

if __name__=='__main__':
    assert sha256(ROOT/'submission.csv')==PROTECTED
    results=[]
    for spec in configurations():
        r=cv(spec);results.append(r);print('RESULT',spec['name'],r['mean'],r['auc'],flush=True)
        dump_json(REPORT/'primitives.json',[{k:v for k,v in row.items() if k!='p'} for row in results]);joblib.dump(results,OUT/'primitives.joblib')
