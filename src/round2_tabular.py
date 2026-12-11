"""Smooth nonlinear alternatives, fitted and selected using train only."""
import json,hashlib,time
from pathlib import Path
import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler,OneHotEncoder,PolynomialFeatures
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from lightgbm import LGBMClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score,log_loss
from threadpoolctl import threadpool_limits
from .round2 import EBM,OUT,REPORT,PROTECTED
from .data import *

class SmoothTabular:
    def __init__(self,family='svm',C=1,gamma=.01,leaves=3,trees=150,linear_lambda=10):
        self.family=family;self.C=C;self.gamma=gamma;self.leaves=leaves;self.trees=trees;self.linear_lambda=linear_lambda
    def matrix(self,X,fit=False):
        z=self.pre.matrix(X,fit);nums=[c for c in z if c in NUMERIC];flags=[c for c in z if c.endswith(' missing')]
        if fit:
            self.scale=StandardScaler();self.onehot=OneHotEncoder(handle_unknown='ignore',sparse_output=False)
            a=self.scale.fit_transform(z[nums]);b=self.onehot.fit_transform(z[[GENRE,ENGINE]])
        else:a=self.scale.transform(z[nums]);b=self.onehot.transform(z[[GENRE,ENGINE]])
        if self.family=='quadratic':
            if fit:
                self.poly=PolynomialFeatures(2,include_bias=False);self.polyscale=StandardScaler();a=self.polyscale.fit_transform(self.poly.fit_transform(a))
            else:a=self.polyscale.transform(self.poly.transform(a))
        return np.column_stack([a,b,z[flags].to_numpy()])
    def fit(self,X,y):
        self.pre=EBM(impute=True);a=self.matrix(X,True)
        if self.family=='svm':self.model=SVC(C=self.C,gamma=self.gamma,probability=True,random_state=42,cache_size=512)
        elif self.family=='quadratic':self.model=LogisticRegression(alpha=1/self.C,max_iter=2000)
        else:self.model=LGBMClassifier(linear_tree=True,linear_lambda=self.linear_lambda,n_estimators=self.trees,num_leaves=self.leaves,min_child_samples=100,learning_rate=.03,reg_lambda=10,verbosity=-1,n_jobs=4,random_state=42)
        self.model.fit(a,y);return self
    def predict_proba(self,X):return self.model.predict_proba(self.matrix(X))

def configurations():
    for C,gamma in [(1,.01),(10,.01),(10,.05),(30,.005)]:yield dict(name=f'svm_C{C}_gamma{gamma}',family='svm',C=C,gamma=gamma)
    for C in [.01,.1,1]:yield dict(name=f'quadratic_C{C}',family='quadratic',C=C)
    for leaves,trees in [(2,100),(3,150),(4,100),(3,300)]:yield dict(name=f'linear_tree_l{leaves}_n{trees}',family='linear_tree',leaves=leaves,trees=trees)

def cv(spec,seed=42):
    train=load_training();split=joblib.load(ROOT/'artifacts/split.joblib');X=train.iloc[split['development']];y=X.target.to_numpy()
    source=hashlib.sha256(Path(__file__).read_bytes()+(ROOT/'src/round2.py').read_bytes()).hexdigest()
    key=hashlib.sha256(json.dumps([spec,seed,source],sort_keys=True).encode()).hexdigest()[:16];path=OUT/f'smooth_{key}.joblib'
    if path.exists():return joblib.load(path)
    p=np.zeros(len(y));folds=[];start=time.time();params={k:v for k,v in spec.items() if k!='name'}
    for f,(a,b) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(X,y)):
        with threadpool_limits(limits=4):m=SmoothTabular(**params).fit(X.iloc[a],y[a]);p[b]=m.predict_proba(X.iloc[b])[:,1]
        folds.append(roc_auc_score(y[b],p[b]));print(spec['name'],'seed',seed,'fold',f+1,round(folds[-1],6),flush=True)
    r=dict(spec=spec,seed=seed,p=p,folds=folds,mean=float(np.mean(folds)),auc=roc_auc_score(y,p),logloss=log_loss(y,p),seconds=time.time()-start);joblib.dump(r,path);return r

if __name__=='__main__':
    assert hashlib.sha256((ROOT/'submission.csv').read_bytes()).hexdigest()==PROTECTED
    results=[]
    for spec in configurations():
        r=cv(spec);results.append(r);print('RESULT',spec['name'],r['mean'],r['seconds'],flush=True)
        dump_json(REPORT/'smooth_results.json',[{k:v for k,v in row.items() if k!='p'} for row in results])
    joblib.dump(results,OUT/'smooth_results.joblib')
