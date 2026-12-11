import copy
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier,ExtraTreesClassifier,HistGradientBoostingClassifier
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from .features import FeatureBuilder,cat_frame

THREADS=4

def encoder(frame):
    cats=list(frame.select_dtypes(include=['object','string']).columns)
    nums=[c for c in frame if c not in cats]
    return ColumnTransformer([
        ('num',Pipeline([('impute',SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True)),('scale',StandardScaler())]),nums),
        ('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),cats),
    ])

class TorchMLP:
    """Нейросеть с внутренней стратифицированной валидацией для ранней остановки."""
    def __init__(self,seed=42,epochs=80,width=96,dropout=.25,weight_decay=.01):
        self.seed=seed;self.epochs=epochs;self.width=width;self.dropout=dropout;self.weight_decay=weight_decay
    def fit(self,X,y):
        torch.manual_seed(self.seed);torch.set_num_threads(THREADS)
        X=np.asarray(X,dtype=np.float32);y=np.asarray(y,dtype=np.float32)
        a,b=train_test_split(np.arange(len(y)),test_size=.15,random_state=self.seed,stratify=y)
        self.net_=nn.Sequential(nn.Linear(X.shape[1],self.width),nn.BatchNorm1d(self.width),nn.ReLU(),nn.Dropout(self.dropout),nn.Linear(self.width,self.width//2),nn.ReLU(),nn.Dropout(self.dropout),nn.Linear(self.width//2,1))
        opt=torch.optim.AdamW(self.net_.parameters(),lr=.002,weight_decay=self.weight_decay)
        sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,patience=4,factor=.5)
        loss_fn=nn.BCEWithLogitsLoss();best=float('inf');stale=0;state=copy.deepcopy(self.net_.state_dict())
        xa=torch.tensor(X[a]);ya=torch.tensor(y[a,None]);xb=torch.tensor(X[b]);yb=torch.tensor(y[b,None])
        gen=np.random.default_rng(self.seed)
        for epoch in range(self.epochs):
            self.net_.train()
            for idx in np.array_split(gen.permutation(len(a)),max(1,len(a)//128)):
                opt.zero_grad();loss=loss_fn(self.net_(xa[idx]),ya[idx]);loss.backward();opt.step()
            self.net_.eval()
            with torch.no_grad(): val=float(loss_fn(self.net_(xb),yb))
            sched.step(val)
            if val<best-1e-4: best=val;state=copy.deepcopy(self.net_.state_dict());stale=0;self.best_epoch_=epoch+1
            else: stale+=1
            if stale>=12:break
        self.net_.load_state_dict(state);self.net_.eval();return self
    def predict_proba(self,X):
        self.net_.eval()
        with torch.no_grad():p=torch.sigmoid(self.net_(torch.tensor(np.asarray(X,dtype=np.float32)))).numpy().ravel()
        return np.column_stack([1-p,p])

def make_model(name,seed=42,iterations=400,params=None):
    params=params or {}
    if name=='Dummy':return DummyClassifier(strategy='prior')
    if name=='LogisticRegression':return LogisticRegression(C=.1,max_iter=1500,random_state=seed,**params)
    if name=='RandomForest':return RandomForestClassifier(n_estimators=250,min_samples_leaf=4,max_features=.8,n_jobs=THREADS,random_state=seed,**params)
    if name=='ExtraTrees':return ExtraTreesClassifier(n_estimators=300,min_samples_leaf=3,max_features=.9,n_jobs=THREADS,random_state=seed,**params)
    if name=='HistGradientBoosting':return HistGradientBoostingClassifier(max_iter=iterations,max_leaf_nodes=15,l2_regularization=3,random_state=seed,**params)
    if name=='CatBoost':return CatBoostClassifier(**dict(dict(iterations=iterations,depth=5,learning_rate=.045,l2_leaf_reg=5,loss_function='Logloss',verbose=False,thread_count=THREADS,random_seed=seed,allow_writing_files=False),**params))
    if name=='LightGBM':return LGBMClassifier(n_estimators=iterations,max_depth=5,num_leaves=20,learning_rate=.035,reg_lambda=5,verbosity=-1,n_jobs=THREADS,random_state=seed,**params)
    if name=='XGBoost':return XGBClassifier(**dict(dict(n_estimators=iterations,max_depth=3,learning_rate=.04,reg_lambda=5,colsample_bytree=.9,n_jobs=THREADS,random_state=seed),**params))
    if name=='PyTorch MLP':return TorchMLP(seed=seed,epochs=80 if iterations>150 else 35,**params)
    raise ValueError(name)

class Predictor:
    def __init__(self,name='CatBoost',feature_config=None,params=None,seed=42,iterations=400):
        self.name=name;self.feature_config=feature_config or {};self.params=params or {};self.seed=seed;self.iterations=iterations
    def fit(self,X,y):
        fit_params=self.params.copy()
        if fit_params.pop('balanced_sampling',False):
            yy=np.asarray(y);rng=np.random.default_rng(self.seed)
            pos=np.flatnonzero(yy==1);neg=rng.choice(np.flatnonzero(yy==0),size=len(pos),replace=False);indices=np.r_[pos,neg]
            X=X.iloc[indices];y=yy[indices]
        self.features=FeatureBuilder(**self.feature_config)
        z=cat_frame(self.features.fit_transform(X,y))
        self.feature_names=list(z.columns)
        self.cats=list(z.select_dtypes(include=['object','string']).columns)
        self.model=make_model(self.name,self.seed,self.iterations,fit_params)
        if self.name=='CatBoost':self.model.fit(z,y,cat_features=self.cats)
        else:
            self.encoder=encoder(z);zz=self.encoder.fit_transform(z)
            self.model.fit(zz,y)
        return self
    def matrix(self,X):
        z=cat_frame(self.features.transform(X))
        return z if self.name=='CatBoost' else self.encoder.transform(z)
    def predict_proba(self,X):return self.model.predict_proba(self.matrix(X))
    def explain(self,X):
        if self.name=='CatBoost':
            from catboost import Pool
            values=self.model.get_feature_importance(Pool(self.matrix(X),cat_features=self.cats),type='ShapValues')
            return values[:,:-1],values[:,-1],self.feature_names
        if self.name in ['XGBoost','LightGBM']:
            zz=self.matrix(X)
            if self.name=='XGBoost':
                from xgboost import DMatrix
                values=self.model.get_booster().predict(DMatrix(zz),pred_contribs=True)
            else:values=self.model.booster_.predict(zz,pred_contrib=True)
            names=[c.split('__',1)[-1].replace('missingindicator_','Пропуск · ') for c in self.encoder.get_feature_names_out()]
            return values[:,:-1],values[:,-1],names
        # Интервенционные вклады замены признака медианой/модой; не SHAP.
        raise ValueError('SHAP доступен для CatBoost; используйте объяснение замены признаков в сервисе.')

class ModelBundle:
    def __init__(self,models,weights,calibrator=None,business_calibrator=None,stacker=None):
        self.models=models;self.weights=None if weights is None else np.asarray(weights);self.calibrator=calibrator;self.business_calibrator=business_calibrator;self.stacker=stacker
    def predict_proba(self,X,business=False):
        from .train import calibrate
        component_predictions=np.column_stack([m.predict_proba(X)[:,1] for m in self.models])
        if getattr(self,'stacker',None) is not None:p=self.stacker.predict_proba(component_predictions)[:,1]
        else:p=component_predictions@self.weights
        p=calibrate(self.business_calibrator if business else self.calibrator,p)
        return np.column_stack([1-p,p])
