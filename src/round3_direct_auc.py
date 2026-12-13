"""Bounded smooth-AUC objective, anchored to regularized logistic coefficients."""
import hashlib,json,time
import joblib
import numpy as np
from scipy.special import ndtr
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score,log_loss
from threadpoolctl import threadpool_limits
from .data import *
from .delivery import sha256
from .round3 import OUT,REPORT,PROTECTED
from .round3_primitives import PrimitiveLogit
from .round3_missing import clean_frame

def smooth_auc_objective(delta,differences,reference,temperature,penalty):
    margin=differences@(reference+delta)/temperature
    loss=np.mean(ndtr(-margin))+.5*penalty*np.dot(delta,delta)
    density=np.exp(-.5*margin**2)/np.sqrt(2*np.pi)
    gradient=-(differences.T@density)/(temperature*len(differences))+penalty*delta
    return loss,gradient

class DirectAUC:
    def __init__(self,mode='full',temperature=1,penalty=.01):self.mode=mode;self.temperature=temperature;self.penalty=penalty
    def fit(self,X,y):
        self.pre=PrimitiveLogit(mode=self.mode,price='log',language='log',free=True)
        a=self.pre.matrix(X,True);y=np.asarray(y);base=LogisticRegression(alpha=10,max_iter=2000).fit(a,y);reference=base.coef_[0]
        rng=np.random.default_rng(42);positive=rng.choice(np.flatnonzero(y==1),100000);negative=rng.choice(np.flatnonzero(y==0),100000);differences=a[positive]-a[negative]
        bounds=[(-3,3)]*len(reference);_,nums,_=clean_frame(X,self.mode)
        for col in [WISH,VIEWS]:bounds[nums.index(col)]=(-reference[nums.index(col)],3)
        result=minimize(lambda d:smooth_auc_objective(d,differences,reference,self.temperature,self.penalty),np.zeros(len(reference)),jac=True,method='L-BFGS-B',bounds=bounds,options=dict(maxiter=120,ftol=1e-10))
        if not result.success:raise RuntimeError(result.message)
        self.coef=reference+result.x;score=a@self.coef
        self.cal=LogisticRegression(alpha=.1,max_iter=1000).fit(score[:,None],y)
        assert self.cal.coef_[0,0]>0
        return self
    def predict_proba(self,X):return self.cal.predict_proba((self.pre.matrix(X)@self.coef)[:,None])

def configurations():
    for mode in ['full','minimal']:
        for temperature in [.5,1]:
            for penalty in [.01,.1]:yield dict(name=f'directauc_{mode}_temp{temperature}_reg{penalty}',family='direct_auc',params=dict(mode=mode,temperature=temperature,penalty=penalty))

def cv(spec,seed=42):
    t=load_training();X=t.iloc[joblib.load(ROOT/'artifacts/split.joblib')['development']];y=X.target.to_numpy()
    source=(ROOT/'src/round3_direct_auc.py').read_bytes()+(ROOT/'src/round3_primitives.py').read_bytes()+(ROOT/'src/round3_missing.py').read_bytes()
    key=hashlib.sha256(json.dumps([spec,seed,hashlib.sha256(source).hexdigest()],sort_keys=True).encode()).hexdigest()[:18];path=OUT/f'directauc_{key}.joblib'
    if path.exists():return joblib.load(path)
    start=time.time();p=np.zeros(len(y));folds=[]
    for f,(a,b) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(X,y)):
        with threadpool_limits(limits=4):m=DirectAUC(**spec['params']).fit(X.iloc[a],y[a]);p[b]=m.predict_proba(X.iloc[b])[:,1]
        folds.append(roc_auc_score(y[b],p[b]));print(spec['name'],'fold',f+1,round(folds[-1],6),flush=True)
    r=dict(spec=spec,seed=seed,p=p,folds=folds,mean=float(np.mean(folds)),auc=roc_auc_score(y,p),logloss=log_loss(y,p),seconds=time.time()-start);joblib.dump(r,path);return r

if __name__=='__main__':
    assert sha256(ROOT/'submission.csv')==PROTECTED
    results=[]
    for spec in configurations():
        r=cv(spec);results.append(r);print('RESULT',spec['name'],r['mean'],r['auc'],flush=True)
        dump_json(REPORT/'direct_auc.json',[{k:v for k,v in row.items() if k!='p'} for row in results]);joblib.dump(results,OUT/'direct_auc.joblib')
