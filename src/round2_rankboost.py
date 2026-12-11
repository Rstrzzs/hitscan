"""Nonlinear pairwise boosting with one training query: global hit ranking."""
import json,hashlib,time
from pathlib import Path
import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score,log_loss
from xgboost import XGBRanker
from catboost import CatBoostRanker,Pool
from threadpoolctl import threadpool_limits
from .round2_sparse import CompactPrep
from .round2 import OUT,REPORT,PROTECTED
from .data import *

class PairBoost:
    def __init__(self,family='xgb',depth=2,trees=400,mode='full'):
        self.family=family;self.depth=depth;self.trees=trees;self.mode=mode
    def matrix(self,X,fit=False):
        z=self.pre.matrix(X,fit);nums=[c for c in z if c in NUMERIC];flags=[c for c in z if c.endswith(' missing')]
        if fit:
            self.scale=StandardScaler();self.cat=OneHotEncoder(handle_unknown='ignore',sparse_output=False)
            a=self.scale.fit_transform(z[nums]);b=self.cat.fit_transform(z[[GENRE,ENGINE]])
        else:a=self.scale.transform(z[nums]);b=self.cat.transform(z[[GENRE,ENGINE]])
        return np.column_stack([a,b,z[flags].to_numpy()])
    def fit(self,X,y):
        self.pre=CompactPrep(mode=self.mode);a=self.matrix(X,True);group=np.zeros(len(y),dtype=int)
        if self.family=='xgb':
            self.model=XGBRanker(objective='rank:pairwise',n_estimators=self.trees,max_depth=self.depth,learning_rate=.03,min_child_weight=10,reg_lambda=15,subsample=.85,colsample_bytree=.9,lambdarank_pair_method='mean',lambdarank_num_pair_per_sample=32,n_jobs=4,random_state=42)
            self.model.fit(a,y,qid=group)
        else:
            self.model=CatBoostRanker(loss_function='PairLogit:max_pairs=30000',iterations=self.trees,depth=self.depth,learning_rate=.03,l2_leaf_reg=12,verbose=False,thread_count=4,random_seed=42,allow_writing_files=False)
            self.model.fit(Pool(a,y,group_id=group))
        scores=self.model.predict(a)
        self.cal=LogisticRegression(alpha=10,max_iter=1000).fit(scores.reshape(-1,1),y)
        return self
    def predict_proba(self,X):return self.cal.predict_proba(self.model.predict(self.matrix(X)).reshape(-1,1))

def configurations():
    for mode in ['full','minimal']:
        for depth,trees in [(1,600),(2,250),(2,600)]:yield dict(name=f'pair_xgb_{mode}_d{depth}_n{trees}',mode=mode,depth=depth,trees=trees)
    for depth,trees in [(2,600),(3,400),(4,300)]:yield dict(name=f'pair_cat_d{depth}_n{trees}',family='cat',depth=depth,trees=trees)

def cv(spec,seed=42):
    t=load_training();X=t.iloc[joblib.load(ROOT/'artifacts/split.joblib')['development']];y=X.target.to_numpy()
    key=hashlib.sha256(json.dumps([spec,seed,hashlib.sha256(Path(__file__).read_bytes()).hexdigest()],sort_keys=True).encode()).hexdigest()[:16];path=OUT/f'pairboost_{key}.joblib'
    if path.exists():return joblib.load(path)
    p=np.zeros(len(y));folds=[];start=time.time();params={k:v for k,v in spec.items() if k!='name'}
    for f,(a,b) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(X,y)):
        with threadpool_limits(limits=4):m=PairBoost(**params).fit(X.iloc[a],y[a]);p[b]=m.predict_proba(X.iloc[b])[:,1]
        folds.append(roc_auc_score(y[b],p[b]));print(spec['name'],'fold',f+1,round(folds[-1],6),flush=True)
    r=dict(spec=spec,seed=seed,p=p,folds=folds,mean=float(np.mean(folds)),auc=roc_auc_score(y,p),logloss=log_loss(y,p),seconds=time.time()-start);joblib.dump(r,path);return r

if __name__=='__main__':
    results=[]
    for spec in configurations():
        r=cv(spec);results.append(r);print('RESULT',spec['name'],r['mean'],r['seconds'],flush=True)
        dump_json(REPORT/'rankboost_results.json',[{k:v for k,v in row.items() if k!='p'} for row in results])
    joblib.dump(results,OUT/'rankboost_results.joblib')
