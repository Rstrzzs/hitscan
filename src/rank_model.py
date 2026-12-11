"""Linear pairwise logistic ranking, optimized directly for positive/negative ordering."""
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize,brentq
from .advanced import ImputedBoost
from .competitive import Additive

def pairwise_objective(b,xp,xn,penalty):
    pos=xp@b;neg=xn@b;delta=neg[None,:]-pos[:,None]
    value=np.logaddexp(0,delta).mean()+.5*penalty*np.dot(b,b)
    d=expit(delta);grad=xn.T@d.mean(axis=0)/len(xn)-xp.T@d.mean(axis=1)/len(xp)+penalty*b
    return value,grad

class RankLinear(ImputedBoost):
    def __init__(self,penalty=.001):self.penalty=penalty
    def fit(self,X,y):
        self.pre=Additive(knots=0,C=.1,conditional=True,conditional_cats=True,offset=.1).fit(X,y)
        a=self.matrix(X);y=np.asarray(y)
        def loss(b):return pairwise_objective(b,a[y==1],a[y==0],self.penalty)
        result=minimize(loss,np.zeros(a.shape[1]),jac=True,method='L-BFGS-B',options=dict(maxiter=150,ftol=1e-9))
        if not result.success:raise RuntimeError(result.message)
        self.coef=result.x;s=a@self.coef
        self.intercept=brentq(lambda t:expit(s+t).mean()-y.mean(),-100,100)
        return self
    def predict_proba(self,X):
        p=expit(self.matrix(X)@self.coef+self.intercept);return np.column_stack([1-p,p])
