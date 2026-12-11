"""python -m src.train --mode quick; все эксперименты возобновляются из кэша."""
import argparse,hashlib,json,time,os,platform
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import optuna
import psutil
import torch
from scipy.optimize import minimize
from scipy.special import logit
from sklearn.model_selection import StratifiedKFold,train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.inspection import permutation_importance
from .data import *
from .models import Predictor,ModelBundle
from .evaluation import *

def signature(value):return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()[:14]

def fit_fold(name,X,y,a,b,features,params,seed,iterations):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=4):
        if name=='Title TF-IDF':
            m=make_pipeline(TfidfVectorizer(analyzer='char',ngram_range=(2,4),min_df=3,max_features=7000),LogisticRegression(C=.1,max_iter=600))
            m.fit(X.iloc[a][TITLE],y[a]);p=m.predict_proba(X.iloc[b][TITLE])[:,1]
        else:
            m=Predictor(name,features,params,seed,iterations).fit(X.iloc[a],y[a]);p=m.predict_proba(X.iloc[b])[:,1]
    return b,p,evaluate(y[b],p)

def cross_validate(name,X,y,config,features=None,params=None,seed=42,tag=None):
    code_version='v4-counts' if features and (features.get('drop_group') in ['audience','pricing','production','budget','title'] or features.get('budget')=='exclude') else 'v3'
    key=signature([name,features,params,config['iterations'],seed,config['primary_metric'],X.index.tolist(),code_version])
    cache=ROOT/'artifacts/experiments'/f'{key}.joblib';cache.parent.mkdir(parents=True,exist_ok=True)
    data_fingerprint=hashlib.sha256(pd.util.hash_pandas_object(X,index=True).values.tobytes()+np.asarray(y).tobytes()).hexdigest()
    if cache.exists():
        existing=joblib.load(cache)
        if existing.get('data_fingerprint')==data_fingerprint:return {**existing,'name':tag or existing['name']}
    skf=StratifiedKFold(5,shuffle=True,random_state=42)
    oof=np.zeros(len(y));folds=[];start=time.perf_counter()
    # Потоки не создают memmap/resource_tracker-процессы, нестабильные в Windows Jupyter.
    # PyTorch и алгоритмы с глобальным OpenMP-контекстом выполняются по фолдам последовательно.
    jobs=1 if name in ['Dummy','LogisticRegression','HistGradientBoosting','PyTorch MLP','Title TF-IDF'] else 2
    fold_results=joblib.Parallel(n_jobs=jobs,backend='threading',max_nbytes=None)(joblib.delayed(fit_fold)(name,X,y,a,b,features,params,seed,config['iterations']) for a,b in skf.split(X,y))
    for b,p,metrics in fold_results:oof[b]=p;folds.append(metrics)
    metrics={k:float(np.mean([f[k] for f in folds])) for k in METRICS}
    result={'name':tag or name,'base_model':name,'feature_config':features or {},'params':params or {},'seed':seed,'metrics':metrics,'std':{k:float(np.std([f[k] for f in folds],ddof=1)) for k in METRICS},'seconds':time.perf_counter()-start,'folds':folds,'oof':oof,'data_fingerprint':data_fingerprint,'iterations':config['iterations']}
    joblib.dump(result,cache)
    print(f"{result['name']}: AUC={metrics['roc_auc']:.5f} ± {result['std']['roc_auc']:.5f}, LL={metrics['log_loss']:.5f}, {result['seconds']:.1f} с",flush=True)
    return result

def fit_calibrator(kind,y,p):
    if kind=='platt':return LogisticRegression(C=100,max_iter=1000).fit(logit(np.clip(p,1e-6,1-1e-6)).reshape(-1,1),y)
    if kind=='isotonic':return IsotonicRegression(out_of_bounds='clip').fit(p,y)
    return None

def calibrate(cal,p):
    if cal is None:return p
    if isinstance(cal,IsotonicRegression):return cal.predict(p)
    return cal.predict_proba(logit(np.clip(p,1e-6,1-1e-6)).reshape(-1,1))[:,1]

def train(mode='quick',primary=None):
    config=json.loads((ROOT/f'configs/{mode}.json').read_text())
    if primary:config['primary_metric']=primary
    np.random.seed(42)
    train_df=load_training();verification={"train_rows":len(train_df),"positive":int(train_df.target.sum())}
    dump_json(ROOT/'reports/data_verification.json',verification)
    X=train_df.drop(columns='target');y=train_df.target.to_numpy()
    dev,hold=train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=42)
    joblib.dump({'development':dev,'holdout':hold},ROOT/'artifacts/split.joblib')
    xd=X.iloc[dev];yd=y[dev]
    hardware={'cpu_cores':os.cpu_count(),'ram_gb':round(psutil.virtual_memory().total/2**30,1),'cuda':torch.cuda.is_available(),'python':platform.python_version(),'threads_per_model':4,'parallel_folds':2}
    dump_json(ROOT/'reports/hardware.json',hardware)
    results=[]
    for name in ['Dummy','LogisticRegression','RandomForest','ExtraTrees','HistGradientBoosting','CatBoost','LightGBM','XGBoost','PyTorch MLP','Title TF-IDF']:
        results.append(cross_validate(name,xd,yd,config))
    if config['iterations']!=160:
        short_config={**config,'iterations':160}
        for name in ['CatBoost','XGBoost','LightGBM','HistGradientBoosting']:
            r=cross_validate(name,xd,yd,short_config,tag=f'{name} / 160 итераций');results.append(r)
    # Сопоставимые абляции на одних и тех же фолдах и числе деревьев.
    variants=[('Сырые значения',{'strategy':'raw','indicators':False}),('Невозможные → пропуски',{'strategy':'clean','indicators':False}),('Квантили 0,5–99,5%',{'strategy':'clip'}),('Аномалии с индикаторами',{'strategy':'raw'}),('Очистка + индикаторы',{'strategy':'combined'}),('Без бюджета',{'budget':'exclude'}),('Только доступность бюджета',{'budget':'indicator'}),('Медиана бюджета',{'budget':'impute'}),('Логарифм бюджета',{'budget':'log'}),('С валютами',{'currencies':True}),('Фильтр корреляций',{'currencies':True,'correlation':True}),('Без генерации',{'engineered':False}),('Без названия',{'title':False})]
    for group in ['audience','pricing','production','interactions','missingness']:
        variants.append(('Без группы: '+group,{'drop_group':group}))
    for method in ['catboost','shap','permutation']:
        variants.append(('Отбор внутри фолда: '+method,{'selection':method}))
    ablations=[]
    for label,features in variants:
        r=cross_validate('CatBoost',xd,yd,config,features,tag=label)
        ablations.append(r)
        results.append(r)
    # Балансировка сравнивается по качеству вероятностей, а не только полноте.
    for label,params in [('Веса классов',{'auto_class_weights':'Balanced'}),('Вес положительного класса',{'scale_pos_weight':4.0}),('Балансированная подвыборка',{'balanced_sampling':True})]:
        r=cross_validate('CatBoost',xd,yd,config,params=params,tag=label);results.append(r);ablations.append(r)
    rank=lambda r:primary_value(r['metrics'],config['primary_metric'])
    strongest=max([r for r in results if r['base_model']=='CatBoost'],key=rank)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study=optuna.create_study(study_name=f"catboost-{mode}-{config['primary_metric']}-v3",storage=f"sqlite:///{(ROOT/'artifacts/optuna.db').as_posix()}",direction='maximize',sampler=optuna.samplers.TPESampler(seed=42),load_if_exists=True)
    def objective(trial):
        params={'depth':trial.suggest_int('depth',3,7),'learning_rate':trial.suggest_float('learning_rate',.02,.12,log=True),'l2_leaf_reg':trial.suggest_float('l2_leaf_reg',2,20,log=True),'random_strength':trial.suggest_float('random_strength',0,2)}
        r=cross_validate('CatBoost',xd,yd,config,strongest['feature_config'],params,tag=f'Optuna {trial.number}')
        results.append(r);return rank(r)
    remaining=max(0,config['optuna_trials']-len(study.trials))
    study.optimize(objective,n_trials=remaining)
    optimized=cross_validate('CatBoost',xd,yd,config,strongest['feature_config'],study.best_params,tag='CatBoost Optuna')
    results.append(optimized)
    # Второй сильный кандидат: отдельный воспроизводимый поиск XGBoost.
    xstudy=optuna.create_study(study_name=f"xgboost-{mode}-{config['primary_metric']}-v1",storage=f"sqlite:///{(ROOT/'artifacts/optuna.db').as_posix()}",direction='maximize',sampler=optuna.samplers.TPESampler(seed=42),load_if_exists=True)
    def xobjective(trial):
        params={'max_depth':trial.suggest_int('max_depth',2,5),'learning_rate':trial.suggest_float('learning_rate',.015,.1,log=True),'reg_lambda':trial.suggest_float('reg_lambda',2,30,log=True),'min_child_weight':trial.suggest_float('min_child_weight',1,20),'subsample':trial.suggest_float('subsample',.7,1)}
        r=cross_validate('XGBoost',xd,yd,config,params=params,tag=f'XGBoost Optuna {trial.number}');results.append(r);return rank(r)
    xstudy.optimize(xobjective,n_trials=max(0,config['optuna_trials']-len(xstudy.trials)))
    results.append(cross_validate('XGBoost',xd,yd,config,params=xstudy.best_params,tag='XGBoost Optuna'))
    singles=[r for r in results if r['base_model'] not in ['Title TF-IDF','Dummy']]
    best=max(singles,key=rank)
    # Многосидовое усреднение на одинаковых внешних фолдах.
    seeds=[best]
    for seed in ([17,73] if mode!='competition' else [17,73,123,2026]):
        seeds.append(cross_validate(best['base_model'],xd,yd,{**config,'iterations':best.get('iterations',config['iterations'])},best['feature_config'],best['params'],seed,tag=f"{best['name']} seed={seed}"))
    multi_p=np.mean([r['oof'] for r in seeds],axis=0);multi_metrics=evaluate(yd,multi_p)
    # Весовые смеси и stacking проверяются cross-fit метауровня.
    top=[]
    for r in sorted(singles,key=rank,reverse=True):
        if r['base_model'] not in [q['base_model'] for q in top]:top.append(r)
        if len(top)==3:break
    mat=np.column_stack([r['oof'] for r in top]);meta_splits=list(StratifiedKFold(5,shuffle=True,random_state=123).split(mat,yd))
    weighted=np.zeros(len(yd));stacked=np.zeros(len(yd));blend=np.zeros(len(yd))
    def weights(a):
        grid=[np.array([i,j,10-i-j])/10 for i in range(11) for j in range(11-i)] if mat.shape[1]==3 else [np.ones(mat.shape[1])/mat.shape[1]]
        return max(grid,key=lambda w:primary_value(evaluate(yd[a],mat[a]@w),config['primary_metric']))
    for a,b in meta_splits:
        weighted[b]=mat[b]@weights(a)
        stacked[b]=LogisticRegression(C=.1,max_iter=1000).fit(mat[a],yd[a]).predict_proba(mat[b])[:,1]
        # Простое смешивание с равными весами не обучается на метках.
        blend[b]=mat[b].mean(axis=1)
    ensemble_report={'single':best['metrics'],'multi_seed':multi_metrics,'weighted_crossfit':evaluate(yd,weighted),'stacking_crossfit':evaluate(yd,stacked),'equal_blend':evaluate(yd,blend),'note':'Метаоценка cross-fit на OOF; базовые OOF-фолды пересекаются по обучающим наблюдениям. Полностью независимая оценка — holdout.'}
    # Сложность оправдана только при приросте >=0,001 и улучшении в 4 из 5 фолдов.
    selected=[best];selected_weights=[1.0];selected_p=best['oof'];selection='single';selected_stacker=None
    candidates=[('multi_seed',multi_p,seeds,np.ones(len(seeds))/len(seeds)),('weighted_crossfit',weighted,top,weights(np.arange(len(yd)))),('equal_blend',blend,top,np.ones(len(top))/len(top))]
    candidates.append(('stacking_crossfit',stacked,top,None))
    for label,p,components,w in candidates:
        delta=primary_value(evaluate(yd,p),config['primary_metric'])-primary_value(evaluate(yd,selected_p),config['primary_metric'])
        wins=sum(primary_value(evaluate(yd[b],p[b]),config['primary_metric'])>primary_value(evaluate(yd[b],selected_p[b]),config['primary_metric']) for _,b in meta_splits)
        if delta>=.001 and wins>=4:
            selected=components;selected_weights=w;selected_p=p;selection=label
            selected_stacker=LogisticRegression(C=.1,max_iter=1000).fit(mat,yd) if label=='stacking_crossfit' else None
    # Калибровка только на development OOF, оценка каждого калибратора cross-fit.
    cal_results={};cal_predictions={'none':selected_p}
    for kind in ['platt','isotonic']:
        pp=np.zeros(len(yd))
        for a,b in meta_splits:pp[b]=calibrate(fit_calibrator(kind,yd[a],selected_p[a]),selected_p[b])
        cal_predictions[kind]=pp
    for kind,p in cal_predictions.items():cal_results[kind]=evaluate(yd,p)
    business_kind=min(cal_results,key=lambda k:cal_results[k]['log_loss'])
    competition_kind=max(cal_results,key=lambda k:(primary_value(cal_results[k],config['primary_metric']),-cal_results[k]['log_loss']))
    business_cal=fit_calibrator(business_kind,yd,selected_p)
    competition_cal=fit_calibrator(competition_kind,yd,selected_p)
    chosen_oof=cal_predictions[competition_kind];business_oof=cal_predictions[business_kind]
    threshold=threshold_from_oof(yd,business_oof)
    # После всех решений holdout открывается один раз. Влияние на выбор запрещено.
    hold_models=[Predictor(r['base_model'],r['feature_config'],r['params'],r['seed'],r.get('iterations',config['iterations'])).fit(xd,yd) for r in selected]
    hold_bundle=ModelBundle(hold_models,selected_weights,competition_cal,business_cal,selected_stacker)
    hp=hold_bundle.predict_proba(X.iloc[hold])[:,1]
    hb=hold_bundle.predict_proba(X.iloc[hold],business=True)[:,1]
    hold_metrics=evaluate(y[hold],hp);hold_business=evaluate(y[hold],hb,threshold)
    joblib.dump(hold_bundle,ROOT/'artifacts/holdout_model.joblib')
    pd.DataFrame({'index':dev,'target':yd,'probability':chosen_oof,'business_probability':business_oof}).to_csv(ROOT/'reports/oof_predictions.csv',index=False)
    errors=X.iloc[hold].copy();errors['target']=y[hold];errors['probability']=hp;errors['prediction']=hb>=threshold
    errors['incorrect']=errors.prediction!=errors.target
    errors.to_csv(ROOT/'reports/holdout_predictions.csv',index=False)
    # Проверка хронологии и устойчивости выполняется после фиксации модели.
    years=pd.to_numeric(X[YEAR],errors='coerce');valid=years.between(1970,2035)
    cut=years[valid].quantile(.8);older=valid&(years<cut);newer=valid&(years>=cut)
    temporal=Predictor(best['base_model'],best['feature_config'],best['params'],42,best.get('iterations',config['iterations'])).fit(X[older],y[older])
    temporal_metrics=evaluate(y[newer],temporal.predict_proba(X[newer])[:,1])
    # Финальное обучение на всех 6400 строках, без test в fit.
    final_models=[Predictor(r['base_model'],r['feature_config'],r['params'],r['seed'],r.get('iterations',config['iterations'])).fit(X,y) for r in selected]
    bundle=ModelBundle(final_models,selected_weights,competition_cal,business_cal,selected_stacker)
    joblib.dump(bundle,ROOT/'artifacts/model.joblib')
    test,sample=load_inference_data()
    pred=pd.DataFrame({'id':test.id,'target':bundle.predict_proba(test)[:,1]})
    submission=sample[['id']].merge(pred,on='id',how='left',validate='one_to_one',sort=False)
    validate_submission(submission,sample)
    submission.to_csv(ROOT/'submission.csv',index=False);submission.to_csv(ROOT/'submissions/submission.csv',index=False)
    def compact(r):return {k:v for k,v in r.items() if k!='oof'}
    version=signature([config,[(r['name'],r['params'],r['feature_config'],r['seed']) for r in selected],selection,competition_kind,business_kind])
    report={'version':version,'model':selection+' / '+' + '.join(r['base_model'] for r in selected),'metric_status':'Официальная метрика не подтверждена: в архиве нет регламента и идентификатора Kaggle. Временная основная метрика — '+config['primary_metric'], 'primary_metric':config['primary_metric'],'validation':'20% независимый stratified holdout (1280 игр); 5-fold StratifiedKFold на development (5120 игр). Все решения до открытия holdout. Seed 42.', 'config':config,'hardware':hardware,'leaderboard':sorted([compact(r) for r in results],key=lambda r:primary_value(r['metrics'],config['primary_metric']),reverse=True),'ablations':[compact(r) for r in ablations],'ensemble':ensemble_report,'calibration':cal_results,'competition_calibration':competition_kind,'business_calibration':business_kind,'metrics':hold_metrics,'business_metrics':hold_business,'oof_metrics':evaluate(yd,chosen_oof),'threshold':threshold,'business_costs':{'fp':1,'fn':4},'temporal':{'cut_year':float(cut),'train_rows':int(older.sum()),'test_rows':int(newer.sum()),'metrics':temporal_metrics},'components':[compact(r) for r in selected],'weights':None if selected_weights is None else list(map(float,selected_weights)),'submission_valid':True,'limitations':['Данные предоставлены организаторами; происхождение и метод определения хита не описаны.','Исторические корреляции не доказывают причинность.','OOF-калибровка переносится на модель, дообученную на всех данных; её качество в продакшене требует мониторинга.','Официальная метрика, правила публикации данных и разрешённость внешних данных не подтверждены.','quick — ограниченный поиск; competition расширяет число итераций и испытаний.']}
    selection_names={'single':'Одна модель','multi_seed':'Усреднение инициализаций','weighted_crossfit':'Взвешенный ансамбль','equal_blend':'Равная смесь','stacking_crossfit':'OOF-стекинг'}
    report['stacking_coefficients']=selected_stacker.coef_.tolist() if selected_stacker is not None else None
    report['model']=selection_names[selection]+' / '+' + '.join(r['base_model'] for r in selected)
    dump_json(ROOT/'reports/metrics.json',report)
    dump_json(ROOT/'artifacts/metadata.json',{'version':version,'features':FEATURES,'primary_metric':config['primary_metric'],'model':report['model'],'artifact_sha256':hashlib.sha256((ROOT/'artifacts/model.joblib').read_bytes()).hexdigest(),'training_data_sha256':hashlib.sha256((locate_data()/'train.csv').read_bytes()).hexdigest()})
    print('Итоговый holdout:',hold_metrics,flush=True)
    from .reporting import generate_reports
    generate_reports(train_df,report,hold_bundle,dev,hold)
    return report

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=['quick','standard','competition'],default='quick');parser.add_argument('--metric',choices=['roc_auc','log_loss','pr_auc','brier'])
    args=parser.parse_args();train(args.mode,args.metric)

