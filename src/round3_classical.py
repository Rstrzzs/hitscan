"""Low-variance discriminant and margin methods on the compact feature space."""
import hashlib,json,time
import joblib
import numpy as np
from scipy.special import expit
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis,QuadraticDiscriminantAnalysis
from sklearn.svm import SVC,LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score,log_loss
from threadpoolctl import threadpool_limits
from .data import *
from .delivery import sha256
from .round3 import OUT,REPORT,PROTECTED
from .round3_missing import GroupLogit,clean_frame

class Classical:
    def __init__(self,mode='minimal',family='lda',shrinkage='auto',C=1,gamma=.01,variance_weight=1):self.mode=mode;self.family=family;self.shrinkage=shrinkage;self.C=C;self.gamma=gamma;self.variance_weight=variance_weight
    def matrix(self,X,fit=False):
        if fit:self.pre=GroupLogit(mode=self.mode,C=.1)
        a=self.pre.matrix(X,fit)
        if self.family in ['svm','linear_svm']:
            _,nums,_=clean_frame(X,self.mode);n=len(nums)
            a[:,n:]=a[:,n:]*self.pre.scale.scale_[n:]+self.pre.scale.mean_[n:]
        return a
    def fit(self,X,y):
        a=self.matrix(X,True)
        if self.family=='lda':self.model=LinearDiscriminantAnalysis(solver='lsqr',shrinkage=self.shrinkage)
        elif self.family=='qda':self.model=QuadraticDiscriminantAnalysis(reg_param=float(self.shrinkage))
        elif self.family=='svm':self.model=SVC(C=self.C,gamma=self.gamma,probability=True,random_state=42,cache_size=512)
        elif self.family=='linear_svm':self.model=CalibratedClassifierCV(LinearSVC(C=self.C,max_iter=5000,random_state=42),cv=3,ensemble=False)
        else:self.model=LogisticRegression(alpha=10,max_iter=2000,random_state=42)
        self.model.fit(a,y)
        if self.family=='bayes':
            design=np.column_stack([np.ones(len(a)),a]);p=self.model.predict_proba(a)[:,1];penalty=np.eye(design.shape[1])*10;penalty[0,0]=1e-8
            self.cov=np.linalg.inv(design.T@((p*(1-p))[:,None]*design)+penalty)
        return self
    def predict_proba(self,X):
        a=self.matrix(X)
        if self.family!='bayes':return self.model.predict_proba(a)
        design=np.column_stack([np.ones(len(a)),a]);variance=np.einsum('ni,ij,nj->n',design,self.cov,design)*self.variance_weight
        p=expit(self.model.decision_function(a)/np.sqrt(1+np.pi*np.maximum(variance,0)/8));return np.column_stack([1-p,p])

def configurations():
    for mode in ['full','minimal']:
        for shrink in ['auto',.1,.5]:yield dict(name=f'lda_{mode}_{shrink}',family='classical',params=dict(mode=mode,shrinkage=shrink))
        for weight in [1,4]:yield dict(name=f'bayes_{mode}_{weight}',family='classical',params=dict(mode=mode,family='bayes',variance_weight=weight))
    for shrink in [.1,.5]:yield dict(name=f'qda_minimal_{shrink}',family='classical',params=dict(family='qda',shrinkage=shrink))
    for C,gamma in [(.3,.01),(1,.003),(1,.01),(1,.03),(3,.003)]:yield dict(name=f'svm_minimal_C{C}_g{gamma}',family='classical',params=dict(family='svm',C=C,gamma=gamma))
    for C in [.01,.1,1]:yield dict(name=f'linear_svm_C{C}',family='classical',params=dict(family='linear_svm',C=C))

def cv(spec,seed=42):
    train=load_training();X=train.iloc[joblib.load(ROOT/'artifacts/split.joblib')['development']];y=X.target.to_numpy()
    source=(ROOT/'src/round3_classical.py').read_bytes()+(ROOT/'src/round3_missing.py').read_bytes()
    key=hashlib.sha256(json.dumps([spec,seed,hashlib.sha256(source).hexdigest()],sort_keys=True).encode()).hexdigest()[:18];path=OUT/f'classic_{key}.joblib'
    if path.exists():return joblib.load(path)
    start=time.time();p=np.zeros(len(y));folds=[]
    for a,b in StratifiedKFold(5,shuffle=True,random_state=seed).split(X,y):
        with threadpool_limits(limits=4):m=Classical(**spec['params']).fit(X.iloc[a],y[a]);p[b]=m.predict_proba(X.iloc[b])[:,1]
        folds.append(roc_auc_score(y[b],p[b]))
    result=dict(spec=spec,seed=seed,p=p,folds=folds,mean=float(np.mean(folds)),auc=roc_auc_score(y,p),logloss=log_loss(y,p),seconds=time.time()-start);joblib.dump(result,path);return result

if __name__=='__main__':
    assert sha256(ROOT/'submission.csv')==PROTECTED
    results=[]
    for spec in configurations():
        r=cv(spec);results.append(r);print('RESULT',spec['name'],r['mean'],r['auc'],flush=True)
        dump_json(REPORT/'classical.json',[{k:v for k,v in row.items() if k!='p'} for row in results]);joblib.dump(results,OUT/'classical.joblib')
