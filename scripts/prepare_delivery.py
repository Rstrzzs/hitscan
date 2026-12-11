"""Prepare delivery reports from train only and the already fixed blend_75."""
import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from src.data import *
from src.delivery import freeze_existing,FrozenBlend,sha256
from src.competitive import make
from src.evaluation import evaluate,curves

def prepare():
    manifest=freeze_existing();train=load_training();split=joblib.load(ROOT/'artifacts/split.joblib');dev=split['development'];hold=split['holdout']
    fixed=json.loads((ROOT/'reports/improvement/candidate.json').read_text(encoding='utf-8'));weights=fixed['blends'][0]['weights'];components=[]
    # Audit the frozen settings on the existing train split. No model selection or tuning.
    for spec,w in zip(fixed['selected'],weights):
        with threadpool_limits(limits=4):m=make(spec).fit(train.iloc[dev],train.iloc[dev].target)
        components.append((w,m))
    audit=FrozenBlend(components);joblib.dump(audit,ROOT/'artifacts/delivery/holdout_blend_75.joblib')
    p=audit.predict_proba(train.iloc[hold])[:,1];yh=train.iloc[hold].target.to_numpy()
    archive=joblib.load(ROOT/'artifacts/improvement/all_results.joblib');oof=np.zeros(len(dev))
    for spec,w in zip(fixed['selected'],weights):oof+=w*next(r['p'] for r in archive if r['spec']==spec)
    oof_frame=pd.DataFrame(dict(row=dev,target=train.iloc[dev].target.to_numpy(),probability=oof))
    (ROOT/'reports/delivery').mkdir(exist_ok=True,parents=True);oof_frame.to_csv(ROOT/'reports/delivery/oof_predictions.csv',index=False)
    report=json.loads((ROOT/'reports/metrics.json').read_text(encoding='utf-8'))
    report.update(version='blend_75',model='blend_75 · 75% лог-линейная модель + 25% XGBoost',metric_status='Официальная метрика Kaggle: ROC-AUC. Подтверждена на странице Evaluation.',metrics=evaluate(yh,p),business_metrics=evaluate(yh,p,.2),oof_metrics=evaluate(train.iloc[dev].target,oof),threshold=.2,components=fixed['selected'],weights=weights,business_calibration='none',competition_calibration='none',validation='Фиксированные 5-fold OOF (seed 42), проверка разбиения seed 137; контроль 1280 строк из train. Контроль уже использовался ранее и не является новым слепым подтверждением.',limitations=['Исторические связи не доказывают причинность.','Вероятность хита не прогнозирует выручку или окупаемость.','Калибровка blend_75 дополнительно не обучалась; порог 20% — выбранная пользователем политика затрат FP:FN=1:4.','Public использует примерно половину теста; private-оценка неизвестна.'],delivery=manifest)
    directory=ROOT/'reports/delivery';directory.mkdir(exist_ok=True,parents=True);dump_json(directory/'metrics.json',report)
    errors=train.iloc[hold].copy();errors['probability']=p;errors['prediction']=p>=.2;errors['incorrect']=errors.prediction!=errors.target;errors.to_csv(directory/'holdout_predictions.csv',index=False)
    analytics=json.loads((ROOT/'reports/analytics.json').read_text(encoding='utf-8'))
    analytics.pop('shift',None);analytics['version']='blend_75';analytics['source']='train.csv';analytics['curves']=curves(yh,p,.2)
    for row in analytics['anomalies']:row.pop('test',None)
    analytics['conclusions']=[r for r in analytics['conclusions'] if r['figure']!='shift']
    analytics['subgroups']={c:[dict(name=str(name),count=len(g),metrics=evaluate(g.target,g.probability) if g.target.nunique()==2 else None) for name,g in errors.groupby(c,dropna=False)] for c in [GENRE,INDIE]}
    # Existing permutation/SHAP figures concern the historical component, not the frozen blend.
    analytics['explanation_scope']='Архивная важность исходного XGBoost-компонента; форма объясняет полный blend_75 заменой признаков.'
    dump_json(directory/'analytics.json',analytics);dump_json(ROOT/'reports/analytics.json',analytics)
    dump_json(directory/'train_eda.json',dict(source='train.csv',rows=len(train),target_counts=train.target.value_counts().to_dict(),missing=train.isna().sum().to_dict(),anomalies=analytics['anomalies']))
    dump_json(directory/'provenance.json',dict(submission_sha256=manifest['submission_sha256'],model_sha256=manifest['model_sha256'],source_sha256={str(p.relative_to(ROOT)):sha256(p) for p in (ROOT/'src').glob('*.py')},team='ace',kaggle_uploader='rstrzzs',organizer_access='Отложено пользователем; приватный репозиторий.'))
    # Replace the old mixed-data narrative and remove the obsolete comparison figure.
    conclusions=analytics['conclusions'];(ROOT/'reports/figure_conclusions.md').write_text('# Описательный анализ train.csv\n\nВсе распределения, пропуски и аномалии рассчитаны только по train.csv. Графики контрольных метрик относятся к архивному компоненту; актуальные метрики blend_75 находятся в reports/delivery/metrics.json.\n\n'+'\n\n'.join(f"## {r['title']}\n\n![{r['title']}](figures/{r['figure']}.png)\n\n{r['conclusion']}" for r in conclusions),encoding='utf-8')
    obsolete=ROOT/'reports/figures/shift.png'
    if obsolete.exists():obsolete.unlink()
    print('Prepared frozen blend_75; train-only EDA. CSV unchanged:',sha256(ROOT/'submission.csv'),flush=True)
    print('Holdout metrics:',report['metrics'],flush=True)

if __name__=='__main__':prepare()
