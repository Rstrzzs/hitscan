import joblib
import numpy as np
from xgboost import XGBClassifier
from . import competitive as c

class ImputedBoost:
    def __init__(self,depth=2,n=400):self.depth=depth;self.n=n
    def fit(self,X,y):
        self.pre=c.Additive(knots=0,C=.1,conditional=True,conditional_cats=True).fit(X,y)
        self.pre.model=XGBClassifier(n_estimators=self.n,max_depth=self.depth,learning_rate=.03,min_child_weight=15,reg_lambda=15,n_jobs=4,random_state=42)
        # Reuse the exact fitted conditional preprocessing, replacing only the classifier.
        self.pre.model.fit(self.matrix(X),y);return self
    def matrix(self,X):
        z=self.pre.frame(X)
        for col in self.pre.missingcols:z[col+' missing']=z[col].isna().astype(float)
        z[self.pre.numcols]=self.pre.imputer.transform(np.column_stack([z[self.pre.numcols],self.pre.catimp.transform(z[[c.GENRE,c.ENGINE]])]))[:,:len(self.pre.numcols)]
        return self.pre.scale.transform(self.pre.enc.transform(z))
    def predict_proba(self,X):return self.pre.model.predict_proba(self.matrix(X))

def specs():
    for offset in [.1,1,5]:
        for C in [.1,1]:
            yield dict(name=f'conditional_categories_offset{offset}_C{C}',family='gam',params=dict(knots=0,C=C,conditional=True,conditional_cats=True,offset=offset))
    for integrate in [False,True]:
        for penalty in [.1,1,10]:
            yield dict(name=f'probit_integrate{integrate}_p{penalty}',family='probit',params=dict(integrate=integrate,penalty=penalty))
    for depth in [1,2,3]:
        for n in [250,600]:
            yield dict(name=f'imputed_xgb_d{depth}_n{n}',family='imputed_xgb',params=dict(depth=depth,n=n))

if __name__=='__main__':
    old=list(c.specs());c.specs=lambda:iter([*specs(),*old]);c.run()
