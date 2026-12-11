import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from .data import *

class FeatureBuilder(BaseEstimator,TransformerMixin):
    """Все обучаемые статистики вычисляются только в fit обучающего фолда."""
    def __init__(self,strategy='clean',engineered=True,title=True,budget='native',currencies=False,indicators=True,drop_group=None,correlation=False,selection='none'):
        self.strategy=strategy;self.engineered=engineered;self.title=title
        self.budget=budget;self.currencies=currencies;self.indicators=indicators
        self.drop_group=drop_group;self.correlation=correlation;self.selection=selection

    def _base(self,X):
        d=X.reindex(columns=FEATURES).copy()
        for col in NUMERIC:
            d[col]=pd.to_numeric(d[col],errors='coerce').replace([np.inf,-np.inf],np.nan)
        return d

    def fit(self,X,y=None):
        d=self._base(X)
        self.quantiles_={c:tuple(d[c].quantile([.005,.995])) for c in NUMERIC}
        self.medians_=d[NUMERIC].median().to_dict()
        self.genre_price_=d.groupby(GENRE)[PRICE].median().to_dict()
        self.indie_price_=d.groupby(INDIE)[PRICE].median().to_dict()
        self.drop_correlated_=[]
        if self.correlation:
            z=self._transform(X); nums=z.select_dtypes('number');corr=nums.corr().abs()
            self.drop_correlated_=[c for i,c in enumerate(corr) if (corr.iloc[:i,i]>.98).any()]
        self.selected_=None
        if self.selection!='none':
            from catboost import CatBoostClassifier,Pool
            from sklearn.model_selection import train_test_split
            from sklearn.metrics import roc_auc_score
            z=cat_frame(self._transform(X).drop(columns=self.drop_correlated_,errors='ignore'))
            a,b=train_test_split(np.arange(len(z)),test_size=.2,stratify=y,random_state=42)
            cats=list(z.select_dtypes(include=['object','string']).columns)
            m=CatBoostClassifier(iterations=120,depth=4,verbose=False,random_seed=42,thread_count=4,allow_writing_files=False)
            m.fit(z.iloc[a],np.asarray(y)[a],cat_features=cats)
            if self.selection=='shap':
                score=np.abs(m.get_feature_importance(Pool(z.iloc[b],cat_features=cats),type='ShapValues')[:,:-1]).mean(axis=0)
            elif self.selection=='permutation':
                base=roc_auc_score(np.asarray(y)[b],m.predict_proba(z.iloc[b])[:,1]);score=[];rng=np.random.default_rng(42)
                for c in z:
                    zz=z.iloc[b].copy();zz[c]=rng.permutation(zz[c].to_numpy());score.append(base-roc_auc_score(np.asarray(y)[b],m.predict_proba(zz)[:,1]))
                score=np.asarray(score)
            else:score=m.feature_importances_
            order=np.argsort(score)[::-1][:max(15,int(len(z.columns)*.6))]
            self.selected_=[c for i,c in enumerate(z.columns) if i in order]
        return self

    def _transform(self,X):
        d=self._base(X);out=pd.DataFrame(index=d.index);invalid={}
        count_excluded={
            'audience':[WISH,VIEWS], 'pricing':[PRICE,EUR,GBP], 'production':[TEAM,SIZE,LANG], 'budget':[BUDGET], 'title':[TITLE]
        }.get(self.drop_group,[])
        count_excluded=list(set(count_excluded+[PLATFORM]+([TITLE] if not self.title else [])))
        if self.budget=='exclude':count_excluded=list(set(count_excluded+[BUDGET]))
        for c in NUMERIC:
            v=d[c];lo,hi=BOUNDS[c];bad=(v<lo)|(v>hi)
            if c in BINARY: bad=bad|(~v.isin([0,1])&v.notna())
            invalid[c]=bad.astype(float)
            if self.indicators:
                out[c+' · пропуск']=v.isna().astype(float)
                out[c+' · аномалия']=bad.astype(float)
            if self.strategy in ['clean','combined']: v=v.mask(bad)
            if self.strategy=='clip': v=v.clip(*self.quantiles_[c])
            if c==BUDGET:
                if self.budget=='exclude': continue
                if self.budget=='indicator': continue
                if self.budget=='impute': v=v.fillna(self.medians_[c])
                if self.budget=='log': v=np.log1p(v.clip(lower=0))
            if c in [EUR,GBP] and not self.currencies: continue
            out[c]=v
        for c in CATEGORICAL: out[c]=d[c].fillna('Неизвестно').astype(str)
        if self.indicators:
            out['Количество пропусков']=d[[c for c in FEATURES if c not in count_excluded]].isna().sum(axis=1).astype(float)
            out['Количество аномалий']=sum(v for c,v in invalid.items() if c not in count_excluded)
        if self.budget=='exclude':
            out=out.drop(columns=[c for c in out if c.startswith(BUDGET)],errors='ignore')
        if self.engineered:
            def pos(c):return out[c].clip(lower=0)
            def ratio(a,b):return a / b.replace(0,np.nan)
            for c in [WISH,VIEWS,TEAM,PRICE,SIZE,LANG]: out['Логарифм · '+c]=np.log1p(pos(c))
            w,v,t,p=pos(WISH),pos(VIEWS),pos(TEAM),pos(PRICE)
            out['Желания / просмотры']=ratio(w,v)
            out['Суммарный интерес']=np.log1p(w)+np.log1p(v)
            out['Разница интереса']=w-v
            out['Интерес на разработчика']=ratio(w,t)
            out['Желания / цена']=ratio(w,p+1)
            out['Просмотры / цена']=ratio(v,p+1)
            out['Бесплатная игра']=(p==0).astype(float)
            out['Цена к медиане жанра']=ratio(p,d[GENRE].map(self.genre_price_).fillna(self.medians_[PRICE])+1)
            out['Цена к медиане инди']=ratio(p,d[INDIE].map(self.indie_price_).fillna(self.medians_[PRICE])+1)
            out['Команда × цена']=t*p
            out['ГБ на разработчика']=ratio(pos(SIZE),t)
            out['Языки на разработчика']=ratio(pos(LANG),t)
            segment=pd.cut(p,[-1,0,10,30,60,np.inf],labels=['Бесплатно','До 10','10–30','30–60','Более 60']).astype(str)
            out['Ценовой сегмент']=segment
            out['Масштаб команды']=pd.cut(t,[0,5,20,100,np.inf],labels=['До 5','6–20','21–100','Более 100']).astype(str)
            def interaction_value(c):
                if c in BINARY:return d[c].map(lambda v:'Неизвестно' if pd.isna(v) else format(float(v),'.12g'))
                return d[c].fillna('Неизвестно').astype(str)
            for a,b in [(GENRE,INDIE),(GENRE,ENGINE),(GENRE,MULTI),(ENGINE,INDIE),(EARLY,MULTI)]:
                out[a+' × '+b]=interaction_value(a)+' / '+interaction_value(b)
            out['Жанр × цена']=out[GENRE]+' / '+segment
            if self.budget not in ['exclude','indicator']:
                out['Бюджет на разработчика']=ratio(pos(BUDGET),t)
                out['Бюджет / интерес']=ratio(pos(BUDGET),w+1)
        if self.title:
            s=d[TITLE].fillna('').astype(str)
            out['Длина названия']=s.str.len().astype(float)
            out['Слов в названии']=s.str.split().str.len().astype(float)
            out['Подзаголовок']=s.str.contains(':').astype(float)
            out['Пунктуация']=s.str.count(r'[^\w\s]').astype(float)
        if self.drop_group:
            keys={'audience':[WISH,VIEWS,'интерес','Интерес','Желания','Просмотры'], 'pricing':['Цена','цена','Ценовой','Бесплатная'], 'production':[TEAM,SIZE,LANG,'разработчика','команды','Масштаб','Языки','ГБ'], 'interactions':[' × '], 'budget':[BUDGET,'Бюджет'], 'missingness':['пропуск','пропусков','аномал'], 'title':['названи','Подзаголовок','Пунктуация'], 'engineered':[]}
            tokens=keys.get(self.drop_group,[])
            if self.drop_group=='production':tokens=tokens+['Команда']
            out=out.drop(columns=[c for c in out if any(tk in c for tk in tokens)],errors='ignore')
        return out.replace([np.inf,-np.inf],np.nan)

    def transform(self,X):
        z=self._transform(X).drop(columns=self.drop_correlated_,errors='ignore')
        return z if getattr(self,'selected_',None) is None else z[self.selected_]

def cat_frame(frame):
    d=frame.copy()
    for c in d:
        if d[c].dtype=='object' or isinstance(d[c].dtype,pd.StringDtype): d[c]=d[c].fillna('Неизвестно').astype(str)
        else: d[c]=pd.to_numeric(d[c],errors='coerce').astype(float)
    return d
