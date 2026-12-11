"""Isolated, cached competition experiments; never overwrite the deployed model."""
import json, hashlib, time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.impute import IterativeImputer
from sklearn.preprocessing import SplineTransformer, StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, log_loss
from threadpoolctl import threadpool_limits
from .data import *
from .models import Predictor

OUT=ROOT/'artifacts/improvement'; OUT.mkdir(exist_ok=True,parents=True)

class Additive:
    def __init__(self, knots=5, C=.1, mode='log', reduced=False, conditional=False, interactions=False, missing_effects=False, conditional_cats=False, offset=1):
        self.knots=knots;self.C=C;self.mode=mode;self.reduced=reduced;self.conditional=conditional;self.interactions=interactions;self.missing_effects=missing_effects;self.conditional_cats=conditional_cats;self.offset=offset
    def frame(self,X):
        cols=[YEAR,TEAM,PRICE,LANG,SIZE,WISH,VIEWS,AGE,*BINARY]
        if self.reduced:cols=[PRICE,WISH,VIEWS,TEAM,LANG,*BINARY]
        z=X[cols].apply(pd.to_numeric,errors='coerce').copy()
        for c in cols:
            lo,hi=BOUNDS[c];z[c]=z[c].mask((z[c]<lo)|(z[c]>hi))
            if self.mode=='log' and c in [TEAM,PRICE,LANG,SIZE,WISH,VIEWS]:
                offset=getattr(self,'offset',1)
                z[c]=np.log1p(z[c]) if offset==1 else np.log(z[c]+offset)
        if self.interactions:
            for c in [WISH,VIEWS,PRICE,TEAM]:
                z[c+' * indie']=z[c]*z[INDIE]
            z['wish * views']=z[WISH]*z[VIEWS]
        for c in [GENRE,ENGINE]:z[c]=X[c].fillna('Unknown').astype(str)
        return z
    def fit(self,X,y):
        z=self.frame(X); nums=[c for c in z if c not in [GENRE,ENGINE,*BINARY]]
        if self.conditional:
            self.imputer=IterativeImputer(max_iter=15,random_state=42,skip_complete=True)
            self.numcols=[c for c in z if c not in [GENRE,ENGINE]]
            self.missingcols=[c for c in self.numcols if z[c].isna().any()]
            for c in self.missingcols:z[c+' missing']=z[c].isna().astype(float)
            if self.conditional_cats:
                self.catimp=OneHotEncoder(handle_unknown='ignore',sparse_output=False)
                extra=self.catimp.fit_transform(z[[GENRE,ENGINE]])
                z[self.numcols]=self.imputer.fit_transform(np.column_stack([z[self.numcols],extra]))[:,:len(self.numcols)]
            else:z[self.numcols]=self.imputer.fit_transform(z[self.numcols])
            if self.missing_effects:z=self.effects(z)
        smooth=make_pipeline(SimpleImputer(strategy='median'),SplineTransformer(n_knots=self.knots,degree=3,knots='quantile',extrapolation='linear'),StandardScaler()) if self.knots else SimpleImputer(strategy='median')
        self.enc=ColumnTransformer([
            ('smooth',smooth,nums),
            ('missing',SimpleImputer(strategy='median',add_indicator=True),[c for c in z if c not in [GENRE,ENGINE]]),
            ('cats',OneHotEncoder(handle_unknown='ignore',sparse_output=False),[GENRE,ENGINE])])
        a=self.enc.fit_transform(z)
        # Standardize the linear and missing components as well.
        self.scale=StandardScaler();a=self.scale.fit_transform(a)
        self.model=LogisticRegression(alpha=1/self.C,max_iter=2000)
        self.model.fit(a,y);return self
    def effects(self,z):
        for flag in [WISH,VIEWS]:
            for c in [WISH,VIEWS,PRICE,TEAM,INDIE]:z[flag+' missing x '+c]=z[flag+' missing']*z[c]
        return z
    def predict_proba(self,X):
        z=self.frame(X)
        if self.conditional:
            for c in self.missingcols:z[c+' missing']=z[c].isna().astype(float)
            if getattr(self,'conditional_cats',False):z[self.numcols]=self.imputer.transform(np.column_stack([z[self.numcols],self.catimp.transform(z[[GENRE,ENGINE]])]))[:,:len(self.numcols)]
            else:z[self.numcols]=self.imputer.transform(z[self.numcols])
            if self.missing_effects:z=self.effects(z)
        return self.model.predict_proba(self.scale.transform(self.enc.transform(z)))

def make(spec):
    if spec['family']=='gam':return Additive(**spec['params'])
    if spec['family']=='probit':
        from .probit import MarginalProbit
        return MarginalProbit(**spec['params'])
    if spec['family']=='imputed_xgb':
        from .advanced import ImputedBoost
        return ImputedBoost(**spec['params'])
    if spec['family']=='rank':
        from .rank_model import RankLinear
        return RankLinear(**spec['params'])
    return Predictor(spec['family'],feature_config=spec.get('features',{}),params=spec['params'],iterations=spec.get('iterations',500))

def specs():
    for C in [.01,.1,1,10]:
        yield dict(name=f'conditional_missing_effects_{C}',family='gam',params=dict(knots=0,C=C,conditional=True,missing_effects=True))
    for conditional in [False,True]:
        for knots in [0,3,5]:
            for C in [.001,.01,.1,1]:
                for interactions in [False,True]:
                    yield dict(name=f'gam2_{conditional}_{knots}_{C}_{interactions}',family='gam',params=dict(knots=knots,C=C,mode='log',conditional=conditional,interactions=interactions))
    for mode in ['log','raw']:
        for knots in [3,5,8]:
            for C in [.01,.1,1]:
                yield dict(name=f'gam_{mode}_{knots}_{C}',family='gam',params=dict(knots=knots,C=C,mode=mode))
    base=dict(max_depth=2,learning_rate=.026715241372652056,reg_lambda=8.283072221077193,min_child_weight=9.206955354200199,subsample=.7873687420594125)
    configs=[{},dict(engineered=False,title=False,budget='exclude'),dict(title=False,budget='exclude'),dict(engineered=False,title=False,budget='exclude',indicators=False)]
    for i,features in enumerate(configs):
        for depth,n in [(1,1000),(2,500),(2,1000),(3,500)]:
            yield dict(name=f'xgb_f{i}_d{depth}_n{n}',family='XGBoost',features=features,iterations=n,params=dict(base,max_depth=depth))
    for depth,n in [(3,600),(4,400),(3,1200)]:
        yield dict(name=f'cat_d{depth}_n{n}',family='CatBoost',features=dict(engineered=False,title=False,budget='exclude'),iterations=n,params=dict(depth=depth,learning_rate=.025,l2_leaf_reg=12))

def run():
    train,test,sample=load_data();split=joblib.load(ROOT/'artifacts/split.joblib');print('split keys',list(split),flush=True)
    dev=split['development'] if 'development' in split else split['dev']
    X=train.iloc[dev];y=X.target.to_numpy();rows=[]
    for spec in specs():
        key=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:14];path=OUT/f'cv_{key}.joblib'
        if path.exists():result=joblib.load(path)
        else:
            start=time.time();p=np.zeros(len(y));folds=[]
            for a,b in StratifiedKFold(5,shuffle=True,random_state=42).split(X,y):
                with threadpool_limits(limits=4):m=make(spec).fit(X.iloc[a],y[a]);p[b]=m.predict_proba(X.iloc[b])[:,1]
                folds.append(roc_auc_score(y[b],p[b]))
            result=dict(spec=spec,p=p,auc=roc_auc_score(y,p),folds=folds,mean=float(np.mean(folds)),logloss=log_loss(y,p),seconds=time.time()-start)
            joblib.dump(result,path)
        rows.append(result);print(spec['name'],round(result['mean'],6),round(result['auc'],6),round(result['seconds'],1),flush=True)
        dump_json(ROOT/'reports/improvement/results.json',[{k:v for k,v in r.items() if k!='p'} for r in sorted(rows,key=lambda r:r['mean'],reverse=True)])
    joblib.dump(rows,OUT/'all_results.joblib')

if __name__=='__main__':run()
