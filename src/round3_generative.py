"""Class-conditional Gaussian mixtures with exact missing-feature marginalization."""
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.cluster import KMeans
from .data import *

def conditional_moments(a,mu,cov,observed):
    n,d=a.shape;o=np.flatnonzero(observed);m=np.flatnonzero(~observed)
    ex=np.broadcast_to(mu,(n,d)).copy();conditional=np.zeros((d,d))
    if not len(o):return ex,cov.copy(),np.zeros(n)
    sub=cov[np.ix_(o,o)];inv=np.linalg.inv(sub);delta=a[:,o]-mu[o]
    sign,logdet=np.linalg.slogdet(sub)
    if sign<=0:raise ValueError('Non-positive covariance')
    logpdf=-.5*(len(o)*np.log(2*np.pi)+logdet+np.einsum('ni,ij,nj->n',delta,inv,delta))
    ex[:,o]=a[:,o]
    if len(m):
        cross=cov[np.ix_(m,o)]@inv;ex[:,m]=mu[m]+delta@cross.T
        conditional[np.ix_(m,m)]=cov[np.ix_(m,m)]-cross@cov[np.ix_(o,m)]
    return ex,conditional,logpdf

class MissingGMM:
    def __init__(self,k=2,shrink=.05,iterations=50):self.k=k;self.shrink=shrink;self.iterations=iterations
    def fit(self,a):
        n,d=a.shape;filled=np.where(np.isnan(a),np.nanmean(a,axis=0),a)
        labels=KMeans(n_clusters=self.k,n_init=3,random_state=42).fit_predict(filled)
        global_cov=np.cov(filled,rowvar=False)+np.eye(d)*.05
        self.weights=np.array([max((labels==k).mean(),1e-6) for k in range(self.k)])
        self.means=np.array([filled[labels==k].mean(axis=0) for k in range(self.k)])
        self.covs=np.array([global_cov.copy() for _ in range(self.k)])
        masks=~np.isnan(a);patterns=[(p,np.flatnonzero((masks==p).all(axis=1))) for p in np.unique(masks,axis=0)]
        previous=-np.inf
        for iteration in range(self.iterations):
            mass=np.zeros(self.k);sx=np.zeros((self.k,d));sxx=np.zeros((self.k,d,d));ll=0
            for pattern,idx in patterns:
                moments=[conditional_moments(a[idx],self.means[k],self.covs[k],pattern) for k in range(self.k)]
                logp=np.column_stack([moments[k][2]+np.log(self.weights[k]) for k in range(self.k)])
                norm=logsumexp(logp,axis=1);ll+=norm.sum();responsibility=np.exp(logp-norm[:,None])
                for k,(ex,var,_) in enumerate(moments):
                    r=responsibility[:,k];weight=r.sum();mass[k]+=weight;sx[k]+=r@ex;sxx[k]+=ex.T@(r[:,None]*ex)+weight*var
            mass=np.maximum(mass,1e-8);self.weights=mass/mass.sum();self.means=sx/mass[:,None]
            for k in range(self.k):
                cov=sxx[k]/mass[k]-np.outer(self.means[k],self.means[k]);cov=(1-self.shrink)*cov+self.shrink*np.diag(np.diag(global_cov))
                val,vec=np.linalg.eigh((cov+cov.T)/2);self.covs[k]=(vec*np.maximum(val,1e-4))@vec.T
            if abs(ll-previous)/n<1e-5:break
            previous=ll
        self.n_iter_=iteration+1;return self
    def score_samples(self,a):
        masks=~np.isnan(a);result=np.zeros(len(a))
        for pattern in np.unique(masks,axis=0):
            idx=np.flatnonzero((masks==pattern).all(axis=1))
            scores=np.column_stack([conditional_moments(a[idx],self.means[k],self.covs[k],pattern)[2]+np.log(self.weights[k]) for k in range(self.k)])
            result[idx]=logsumexp(scores,axis=1)
        return result

class GenerativeGame:
    def __init__(self,k=2,shrink=.05,wide=False,cat_weight=.5):self.k=k;self.shrink=shrink;self.wide=wide;self.cat_weight=cat_weight
    def frame(self,X):
        cols=[WISH,VIEWS,PRICE]+([TEAM,LANG,SIZE] if self.wide else [])
        z=X[cols].apply(pd.to_numeric,errors='coerce').copy()
        for c in cols:
            lo,hi=BOUNDS[c];z[c]=np.log1p(z[c].mask(~z[c].between(lo,hi)))
        return z.to_numpy(float)
    def fit(self,X,y):
        raw=self.frame(X);self.mean=np.nanmean(raw,axis=0);self.std=np.maximum(np.nanstd(raw,axis=0),1e-6);a=(raw-self.mean)/self.std;y=np.asarray(y)
        self.models={};self.priors={};self.tables={};self.categories=[GENRE,MULTI,EARLY]
        self.levels={c:sorted(X[c].fillna('Unknown').astype(str).unique()) for c in self.categories}
        for target in [0,1]:
            for indie in [0,1]:
                keep=(y==target)&(X[INDIE].to_numpy()==indie);self.priors[target,indie]=(keep.sum()+1)/(len(X)+4)
                self.models[target,indie]=MissingGMM(self.k,self.shrink).fit(a[keep])
                self.tables[target,indie]={}
                for c in self.categories:
                    counts=X.loc[keep,c].fillna('Unknown').astype(str).value_counts();alpha=5
                    self.tables[target,indie][c]={value:np.log((counts.get(value,0)+alpha)/(keep.sum()+alpha*(len(self.levels[c])+1))) for value in self.levels[c]}
                    self.tables[target,indie][c]['__unknown__']=np.log(alpha/(keep.sum()+alpha*(len(self.levels[c])+1)))
        return self
    def predict_proba(self,X):
        a=(self.frame(X)-self.mean)/self.std;output=[]
        for target in [0,1]:
            components=[]
            for indie in [0,1]:
                score=self.models[target,indie].score_samples(a)+np.log(self.priors[target,indie])
                for c in self.categories:
                    table=self.tables[target,indie][c];score+=self.cat_weight*X[c].fillna('Unknown').astype(str).map(lambda value:table.get(value,table['__unknown__'])).to_numpy()
                score=np.where(X[INDIE].notna()&(X[INDIE]!=indie),-np.inf,score);components.append(score)
            output.append(logsumexp(np.column_stack(components),axis=1))
        scores=np.column_stack(output);return np.exp(scores-logsumexp(scores,axis=1)[:,None])
