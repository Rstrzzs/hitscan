"""Empirical-Bayes logistic regression with feature/group-specific shrinkage."""
import hashlib,json,time
import joblib
import numpy as np
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score,log_loss
from threadpoolctl import threadpool_limits
from .data import *
from .delivery import sha256
from .round3 import OUT,REPORT,PROTECTED
from .round3_missing import GroupLogit,clean_frame

def ridge_objective(beta,a,y,alpha):
    s=a@beta;p=expit(s)
    loss=np.sum(np.logaddexp(0,s)-y*s)+.5*np.dot(alpha*beta,beta)
    gradient=a.T@(p-y)+alpha*beta
    hessian=a.T@((p*(1-p))[:,None]*a)+np.diag(alpha)
    return loss,gradient,hessian

class ARDLogit:
    def __init__(self,mode='full',grouped=True,posterior=False):self.mode=mode;self.grouped=grouped;self.posterior=posterior
    def fit(self,X,y):
        self.pre=GroupLogit(mode=self.mode);z=self.pre.matrix(X,True);a=np.column_stack([np.ones(len(z)),z]);y=np.asarray(y)
        _,nums,cats=clean_frame(X,self.mode);groups=[]
        if self.grouped:
            groups=[np.array([j+1]) for j in range(len(nums))];offset=1+len(nums)
            for levels in self.pre.cat.categories_:
                groups.append(np.arange(offset,offset+len(levels)));offset+=len(levels)
            groups.append(np.arange(offset,a.shape[1]))
        else:groups=[np.array([j]) for j in range(1,a.shape[1])]
        alpha=np.full(a.shape[1],10.);alpha[0]=1e-6;beta=np.zeros(a.shape[1])
        for update in range(20):
            for step in range(20):
                loss,gradient,hessian=ridge_objective(beta,a,y,alpha);delta=np.linalg.solve(hessian,gradient);rate=1
                while rate>1e-6:
                    trial=beta-rate*delta
                    if ridge_objective(trial,a,y,alpha)[0]<=loss:break
                    rate*=.5
                beta=trial
                if np.max(np.abs(rate*delta))<1e-6:break
            _,_,hessian=ridge_objective(beta,a,y,alpha);cov=np.linalg.inv(hessian);old=alpha.copy()
            for group in groups:
                if not len(group):continue
                prior=float(alpha[group[0]]);gamma=max(1e-8,len(group)-prior*float(np.diag(cov)[group].sum()))
                proposed=np.clip(gamma/(float(np.sum(beta[group]**2))+1e-10),.01,1e5)
                alpha[group]=np.sqrt(prior*proposed)
            if np.max(np.abs(np.log(alpha[1:]/old[1:])))<.02:break
        # Final MAP fit under the final prior, so posterior and coefficients agree.
        for step in range(20):
            loss,g,h=ridge_objective(beta,a,y,alpha);delta=np.linalg.solve(h,g);rate=1
            while rate>1e-6 and ridge_objective(beta-rate*delta,a,y,alpha)[0]>loss:rate*=.5
            beta-=rate*delta
            if np.max(np.abs(rate*delta))<1e-6:break
        self.beta=beta;self.alpha=alpha;self.cov=np.linalg.inv(ridge_objective(beta,a,y,alpha)[2]);return self
    def predict_proba(self,X):
        z=self.pre.matrix(X);a=np.column_stack([np.ones(len(z)),z]);s=a@self.beta
        if self.posterior:s/=np.sqrt(1+np.pi*np.maximum(np.einsum('ni,ij,nj->n',a,self.cov,a),0)/8)
        p=expit(s);return np.column_stack([1-p,p])

def configurations():
    for mode in ['full','minimal']:
        for grouped in [True,False]:
            for posterior in [False,True]:yield dict(name=f'ard_{mode}_group{grouped}_post{posterior}',family='ard',params=dict(mode=mode,grouped=grouped,posterior=posterior))

def cv(spec,seed=42):
    t=load_training();X=t.iloc[joblib.load(ROOT/'artifacts/split.joblib')['development']];y=X.target.to_numpy()
    source=(ROOT/'src/round3_ard.py').read_bytes()+(ROOT/'src/round3_missing.py').read_bytes()
    key=hashlib.sha256(json.dumps([spec,seed,hashlib.sha256(source).hexdigest()],sort_keys=True).encode()).hexdigest()[:18];path=OUT/f'ard_{key}.joblib'
    if path.exists():return joblib.load(path)
    start=time.time();p=np.zeros(len(y));folds=[]
    for a,b in StratifiedKFold(5,shuffle=True,random_state=seed).split(X,y):
        with threadpool_limits(limits=4):m=ARDLogit(**spec['params']).fit(X.iloc[a],y[a]);p[b]=m.predict_proba(X.iloc[b])[:,1]
        folds.append(roc_auc_score(y[b],p[b]))
    r=dict(spec=spec,seed=seed,p=p,folds=folds,mean=float(np.mean(folds)),auc=roc_auc_score(y,p),logloss=log_loss(y,p),seconds=time.time()-start);joblib.dump(r,path);return r

if __name__=='__main__':
    assert sha256(ROOT/'submission.csv')==PROTECTED
    results=[]
    for spec in configurations():
        r=cv(spec);results.append(r);print('RESULT',spec['name'],r['mean'],r['auc'],flush=True)
        dump_json(REPORT/'ard.json',[{k:v for k,v in row.items() if k!='p'} for row in results]);joblib.dump(results,OUT/'ard.joblib')
