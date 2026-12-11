"""Probit with conditional Gaussian integration over missing predictors."""
import numpy as np
import pandas as pd
from scipy.special import log_ndtr,ndtr
from scipy.optimize import minimize
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.impute import IterativeImputer
from sklearn.linear_model import Ridge
from .competitive import Additive
from .data import GENRE,ENGINE

def probit_objective(b,a,v,sign,penalty):
    d=v.shape[1];beta=b[1:1+d];vb=np.einsum('nij,j->ni',v,beta);s=np.sqrt(1+vb@beta);linear=a@b;eta=linear/s
    terms=log_ndtr(sign*eta);dl=-sign*np.exp(-.5*eta**2-.5*np.log(2*np.pi)-terms)
    grad=a.T@(dl/s);grad[1:1+d]-=vb.T@(dl*linear/s**3)
    return -terms.sum()+.5*penalty*np.dot(b[1:],b[1:]),grad+np.r_[0,penalty*b[1:]]

class MarginalProbit:
    def __init__(self,penalty=1,offset=1,integrate=True):self.penalty=penalty;self.offset=offset;self.integrate=integrate
    def raw(self,X):return Additive(offset=self.offset).frame(X)
    def prepare(self,X,fit=False):
        z=self.raw(X);raw=z.drop(columns=[GENRE,ENGINE]).to_numpy(float);mask=np.isnan(raw)
        if fit:
            self.cat=OneHotEncoder(handle_unknown='ignore',sparse_output=False)
            cats=self.cat.fit_transform(z[[GENRE,ENGINE]])
            self.imp=IterativeImputer(max_iter=15,random_state=42,skip_complete=True)
            full=self.imp.fit_transform(np.column_stack([raw,cats]))[:,:raw.shape[1]]
            self.scale=StandardScaler().fit(full)
            # Remove category and binary-group means before estimating residual covariance.
            means=np.zeros_like(raw)
            conditioning=np.column_stack([cats,full[:,-4:]])
            for j in range(raw.shape[1]):
                seen=~mask[:,j];reg=Ridge(alpha=10).fit(conditioning[seen],raw[seen,j]);means[:,j]=reg.predict(conditioning)
            residual=(raw-means)/self.scale.scale_
            cov=pd.DataFrame(residual).cov().fillna(0).to_numpy()
            cov=.9*cov+.1*np.diag(np.maximum(np.diag(cov),1e-4))
            val,vec=np.linalg.eigh(cov);self.precision=np.linalg.inv((vec*np.maximum(val,1e-4))@vec.T)
        else:
            cats=self.cat.transform(z[[GENRE,ENGINE]])
            full=self.imp.transform(np.column_stack([raw,cats]))[:,:raw.shape[1]]
        a=self.scale.transform(full);self.d=a.shape[1]
        design=np.column_stack([np.ones(len(a)),a,cats,mask.astype(float)])
        variances=np.zeros((len(a),self.d,self.d))
        if self.integrate:
            for pattern in np.unique(mask,axis=0):
                idx=np.flatnonzero(pattern)
                if not len(idx):continue
                rows=np.flatnonzero((mask==pattern).all(axis=1));v=np.linalg.inv(self.precision[np.ix_(idx,idx)])
                variances[rows[:,None,None],idx[None,:,None],idx[None,None,:]]=v
        return design,variances
    def fit(self,X,y):
        a,v=self.prepare(X,True);sign=np.asarray(y)*2-1;d=self.d;n=len(y)
        def loss(b):return probit_objective(b,a,v,sign,self.penalty)
        result=minimize(loss,np.zeros(a.shape[1]),jac=True,method='L-BFGS-B',options=dict(maxiter=400,ftol=1e-10))
        if not result.success:raise RuntimeError(result.message)
        self.coef=result.x;return self
    def predict_proba(self,X):
        a,v=self.prepare(X);b=self.coef[1:1+self.d];s=np.sqrt(1+np.einsum('i,nij,j->n',b,v,b));p=ndtr((a@self.coef)/s)
        return np.column_stack([1-p,p])
