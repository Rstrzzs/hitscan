"""Group-specific imputation and missingness-pattern experts. Train-only fitting."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.impute import IterativeImputer
from sklearn.linear_model import LogisticRegression
from catboost import CatBoostRegressor
from .data import *

def clean_frame(X,mode='full',omit=()):
    nums=[YEAR,TEAM,PRICE,LANG,SIZE,WISH,VIEWS,AGE,*BINARY]
    cats=[GENRE,ENGINE]
    if mode=='minimal':nums=[PRICE,WISH,VIEWS,INDIE,MULTI,EARLY];cats=[GENRE]
    if mode=='compact':nums=[TEAM,PRICE,LANG,WISH,VIEWS,INDIE,MULTI,EARLY];cats=[GENRE,ENGINE]
    nums=[c for c in nums if c not in omit]
    z=X[nums+cats].copy()
    for c in nums:
        z[c]=pd.to_numeric(z[c],errors='coerce');lo,hi=BOUNDS[c];z[c]=z[c].mask(~z[c].between(lo,hi))
        if c in [TEAM,PRICE,LANG,SIZE,WISH,VIEWS]:z[c]=np.log1p(z[c])
    for c in cats:z[c]=z[c].fillna('Unknown').astype(str)
    return z,nums,cats

class GroupLogit:
    def __init__(self,mode='full',group='none',C=.1,cat_impute=False,omit=()):self.mode=mode;self.group=group;self.C=C;self.cat_impute=cat_impute;self.omit=omit
    def keys(self,X):
        if self.group=='indie':return X[INDIE].fillna(-1).astype(str).to_numpy()
        if self.group=='genre':return X[GENRE].fillna('Unknown').astype(str).to_numpy()
        if self.group=='indie_genre':return (X[INDIE].fillna(-1).astype(str)+'|'+X[GENRE].fillna('Unknown').astype(str)).to_numpy()
        return np.full(len(X),'all')
    def matrix(self,X,fit=False):
        z,nums,cats=clean_frame(X,self.mode,self.omit);raw=z[nums].to_numpy(float);missing=np.isnan(raw)
        if fit:
            self.cat=OneHotEncoder(handle_unknown='ignore',sparse_output=False);cc=self.cat.fit_transform(z[cats])
            self.fallback=IterativeImputer(max_iter=10,random_state=42,skip_complete=True,keep_empty_features=True)
            full=self.fallback.fit_transform(np.column_stack([raw,cc]))[:,:len(nums)];self.imputers={}
            if self.group!='none':
                keys=self.keys(X)
                for key in np.unique(keys):
                    ii=np.flatnonzero(keys==key)
                    if len(ii)<100:continue
                    imp=IterativeImputer(max_iter=10,random_state=42,skip_complete=True,keep_empty_features=True)
                    full[ii]=imp.fit_transform(np.column_stack([raw[ii],cc[ii]]))[:,:len(nums)];self.imputers[key]=imp
        else:
            cc=self.cat.transform(z[cats]);full=self.fallback.transform(np.column_stack([raw,cc]))[:,:len(nums)]
            keys=self.keys(X)
            for key,imp in self.imputers.items():
                ii=np.flatnonzero(keys==key)
                if len(ii):full[ii]=imp.transform(np.column_stack([raw[ii],cc[ii]]))[:,:len(nums)]
        if self.cat_impute:
            # Auxiliary regressions predict covariates, never target. The output column is excluded.
            if fit:self.regressors={}
            for col in [WISH,VIEWS]:
                if col not in nums:continue
                j=nums.index(col);other=[i for i in range(len(nums)) if i!=j];a=np.column_stack([full[:,other],cc,missing[:,other]])
                if fit:
                    seen=~missing[:,j];reg=CatBoostRegressor(iterations=180,depth=3,learning_rate=.04,l2_leaf_reg=12,verbose=False,thread_count=4,random_seed=42,allow_writing_files=False)
                    reg.fit(a[seen],raw[seen,j]);self.regressors[col]=reg
                absent=missing[:,j]
                if absent.any():full[absent,j]=self.regressors[col].predict(a[absent])
        a=np.column_stack([full,cc,missing.astype(float)])
        if fit:self.scale=StandardScaler().fit(a)
        return self.scale.transform(a)
    def fit(self,X,y):
        a=self.matrix(X,True);self.model=LogisticRegression(alpha=1/self.C,max_iter=2000,random_state=42).fit(a,y);return self
    def predict_proba(self,X):return self.model.predict_proba(self.matrix(X))

class PatternExperts:
    def __init__(self,mode='full',C=.1,complete=True,group='none'):self.mode=mode;self.C=C;self.complete=complete;self.group=group
    @staticmethod
    def pattern(X):
        z,_,_=clean_frame(X)
        return z[WISH].isna().astype(int).to_numpy()+2*z[VIEWS].isna().astype(int).to_numpy()
    def fit(self,X,y):
        z,_,_=clean_frame(X);self.models={};y=np.asarray(y)
        for pattern in range(4):
            omit=tuple(c for bit,c in [(1,WISH),(2,VIEWS)] if pattern&bit)
            required=[c for c in [WISH,VIEWS] if c not in omit]
            keep=z[required].notna().all(axis=1).to_numpy() if self.complete else np.ones(len(X),dtype=bool)
            self.models[pattern]=GroupLogit(self.mode,self.group,self.C,omit=omit).fit(X.iloc[np.flatnonzero(keep)],y[keep])
        return self
    def predict_proba(self,X):
        pattern=self.pattern(X);p=np.zeros(len(X))
        for key,m in self.models.items():
            ii=np.flatnonzero(pattern==key)
            if len(ii):p[ii]=m.predict_proba(X.iloc[ii])[:,1]
        return np.column_stack([1-p,p])
