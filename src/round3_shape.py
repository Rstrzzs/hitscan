"""Low-dimensional response shapes after conditional imputation."""
import numpy as np
from sklearn.preprocessing import StandardScaler,SplineTransformer
from sklearn.linear_model import LogisticRegression
from .round3_missing import GroupLogit,clean_frame
from .data import *

class ShapeLogit:
    def __init__(self,mode='full',basis='mixed',strength=.5,C=.1):self.mode=mode;self.basis=basis;self.strength=strength;self.C=C
    def matrix(self,X,fit=False):
        if fit:self.pre=GroupLogit(mode=self.mode,C=self.C)
        a=self.pre.matrix(X,fit);_,nums,_=clean_frame(X,self.mode)
        raw=a*self.pre.scale.scale_+self.pre.scale.mean_;extra=[]
        if self.basis in ['mixed','mixed_audience']:
            for col in [PRICE,TEAM,LANG,SIZE]:
                if col in nums:extra.append(np.expm1(raw[:,nums.index(col)]))
        audience=np.column_stack([raw[:,nums.index(WISH)],raw[:,nums.index(VIEWS)]])
        if self.basis in ['audience_square','mixed_audience']:
            extra.extend([audience[:,0]**2,audience[:,1]**2,audience[:,0]*audience[:,1]])
        if self.basis=='audience_spline':
            if fit:self.spline=SplineTransformer(n_knots=3,degree=2,extrapolation='linear').fit(audience)
            extra.extend(self.spline.transform(audience).T)
        if self.basis=='audience_ratios':
            price=np.expm1(raw[:,nums.index(PRICE)]);wish=np.expm1(audience[:,0]);views=np.expm1(audience[:,1])
            extra.extend([wish/(np.maximum(views,0)+1),wish/(np.maximum(price,0)+1),views/(np.maximum(price,0)+1)])
        extra=np.column_stack(extra)
        if fit:
            self.low=np.quantile(extra,.005,axis=0);self.high=np.quantile(extra,.995,axis=0)
            self.extra_scale=StandardScaler().fit(np.clip(extra,self.low,self.high))
        extra=self.extra_scale.transform(np.clip(extra,self.low,self.high))*self.strength
        return np.column_stack([a,extra])
    def fit(self,X,y):
        a=self.matrix(X,True);self.model=LogisticRegression(alpha=1/self.C,max_iter=2500,random_state=42).fit(a,y);return self
    def predict_proba(self,X):return self.model.predict_proba(self.matrix(X))
