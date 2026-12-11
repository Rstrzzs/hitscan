"""EDA, графики и материалы защиты из реально вычисленных данных."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import mannwhitneyu,chi2_contingency
from sklearn.metrics import roc_curve,precision_recall_curve,confusion_matrix,roc_auc_score
from sklearn.calibration import calibration_curve
from .data import *
from .evaluation import evaluate,curves

plt.rcParams.update({'font.family':'DejaVu Sans','figure.dpi':120,'savefig.dpi':220,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','axes.labelsize':10})
sns.set_palette(['#51762d','#c46b3c','#4f7f96','#a58b40'])

def grouped(df,col):
    out=[]
    for name,g in df.groupby(col,dropna=False):
        n=len(g);p=float(g.target.mean());z=1.96;den=1+z*z/n
        center=(p+z*z/(2*n))/den;half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
        out.append({'name':'Неизвестно' if pd.isna(name) else str(name),'count':n,'hit_rate':p,'lower':center-half,'upper':center+half})
    return sorted(out,key=lambda r:r['count'],reverse=True)

def generate_reports(train,report,hold_bundle,dev,hold):
    figdir=ROOT/'reports/figures';figdir.mkdir(parents=True,exist_ok=True)
    conclusions=[]
    def save(name,title,conclusion):
        plt.gcf().suptitle(title,fontsize=15,y=1.02)
        plt.tight_layout();plt.savefig(figdir/f'{name}.png',bbox_inches='tight');plt.close()
        conclusions.append({'figure':name,'title':title,'conclusion':conclusion})
    plt.figure(figsize=(7,4));train.target.value_counts().sort_index().plot.bar(color=['#9caaa8','#51762d']);plt.xticks([0,1],['Не стал хитом','Хит'],rotation=0);plt.ylabel('Количество игр')
    save('target','Каждая пятая игра стала хитом','1280 из 6400 игр относятся к положительному классу (20%). Accuracy большинства 80% не отражает качество поиска хитов.')
    missing=train[FEATURES].isna().mean().sort_values(ascending=True)*100
    plt.figure(figsize=(10,6));missing[missing>0].plot.barh(color='#51762d');plt.xlabel('Доля пропусков, %')
    save('missing','Бюджет почти всегда неизвестен',f'Бюджет отсутствует в {train[BUDGET].isna().sum()} строках ({train[BUDGET].isna().mean():.2%}). Пропуск нельзя считать нулём.')
    cols=[TEAM,PRICE,LANG,SIZE,WISH,VIEWS]
    fig,axes=plt.subplots(2,3,figsize=(14,7))
    for c,ax in zip(cols,axes.ravel()):
        for y in [0,1]:ax.hist(np.log1p(train.loc[train.target==y,c].clip(lower=0).dropna()),bins=35,alpha=.55,density=True,label=['Не хит','Хит'][y])
        ax.set_title(c,fontsize=9);ax.set_xlabel('log(1 + значение)');ax.legend(fontsize=8)
    save('distributions','Распределения признаков по исходу','Логарифмическая шкала показывает основную массу наблюдений без удаления экстремальных строк. Разделение классов оценивается на валидации.')
    fig,axes=plt.subplots(2,3,figsize=(14,7))
    for c,ax in zip(cols,axes.ravel()):
        sns.boxplot(data=train,x='target',y=c,ax=ax);ax.set_yscale('symlog');ax.set_title(c,fontsize=9);ax.set_xlabel('Исход');ax.set_ylabel('Значение, symlog')
    save('anomalies','Экстремальные значения сохранены для анализа','Боксплоты используют symlog, включая отрицательные значения. Аномальные строки сохраняются; стратегии очистки сравниваются в одинаковых фолдах.')
    plt.figure(figsize=(12,10));corr=train[NUMERIC+['target']].corr(method='spearman');sns.heatmap(corr,cmap='RdYlGn',center=0,vmin=-1,vmax=1,yticklabels=True,xticklabels=True);plt.xticks(fontsize=8);plt.yticks(fontsize=8)
    save('correlation','Ранговые корреляции числовых признаков',f'Корреляция Спирмена между USD и EUR: {corr.loc[PRICE,EUR]:.4f}; между USD и GBP: {corr.loc[PRICE,GBP]:.4f}. Решение об исключении валют проверяется абляцией.')
    groups={c:grouped(train,c) for c in [GENRE,ENGINE,INDIE,MULTI,EARLY,CONTROL,YEAR,AGE]}
    for col,name in [(GENRE,'genres'),(ENGINE,'engines')]:
        rows=groups[col];labels=[f"{r['name']} (n={r['count']})" for r in rows];p=np.array([r['hit_rate'] for r in rows]);lo=np.array([r['lower'] for r in rows]);hi=np.array([r['upper'] for r in rows])
        plt.figure(figsize=(11,6));plt.barh(labels,p,color='#51762d');plt.errorbar(p,np.arange(len(rows)),xerr=[p-lo,hi-p],fmt='none',ecolor='#243a32',capsize=3);plt.xlabel('Доля хитов и 95% интервал Уилсона')
        top=max(rows,key=lambda r:r['hit_rate'])
        save(name,'Историческая доля хитов: '+col,f"Максимальная наблюдаемая доля: {top['name']} — {top['hit_rate']:.1%}, n={top['count']}. Интервалы показывают неопределённость малых групп; это не причинный эффект.")
    plt.figure(figsize=(9,6))
    for y in [0,1]:
        d=train[train.target==y];plt.scatter(np.log1p(d[WISH].clip(lower=0)),np.log1p(d[VIEWS].clip(lower=0)),s=8,alpha=.25,label=['Не хит','Хит'][y])
    plt.xlabel('log(1 + желания, тыс.)');plt.ylabel('log(1 + просмотры, тыс.)');plt.legend()
    save('engagement','Интерес аудитории перед релизом',f"Медиана желаний у хитов: {train.loc[train.target==1,WISH].median():.1f} тыс.; у остальных: {train.loc[train.target==0,WISH].median():.1f} тыс. Использовать эту связь можно только при наличии показателя до релиза.")
    price_data=train.copy();price_data['Ценовой сегмент']=pd.cut(price_data[PRICE],[-.001,0,10,30,60,1000],labels=['Бесплатно','До $10','$10–30','$30–60','Более $60'])
    price_groups=grouped(price_data,'Ценовой сегмент')
    plt.figure(figsize=(9,5));plt.bar([r['name']+'\nn='+str(r['count']) for r in price_groups],[r['hit_rate'] for r in price_groups],color='#51762d');plt.ylabel('Доля хитов')
    peak=max(price_groups,key=lambda r:r['hit_rate'])
    save('price','Цена и историческая доля хитов',f"Максимальная наблюдаемая доля в сегменте «{peak['name']}»: {peak['hit_rate']:.1%}, n={peak['count']}. Цена связана с масштабом проекта и интересом аудитории; изменение цены не гарантирует изменение вероятности успеха.")
    errors=pd.read_csv(ROOT/'reports/holdout_predictions.csv');yh=errors.target.to_numpy();p=errors.probability.to_numpy()
    fpr,tpr,_=roc_curve(yh,p);plt.figure(figsize=(6,5));plt.plot(fpr,tpr,label=f"ROC-AUC {report['metrics']['roc_auc']:.4f}");plt.plot([0,1],[0,1],'--',color='gray');plt.xlabel('Доля ложных срабатываний');plt.ylabel('Доля найденных хитов');plt.legend()
    save('roc','ROC на независимой контрольной выборке',f"Итоговый ROC-AUC: {report['metrics']['roc_auc']:.4f}. Контрольная выборка не использовалась для выбора признаков, модели или порога.")
    precision,recall,_=precision_recall_curve(yh,p);plt.figure(figsize=(6,5));plt.plot(recall,precision);plt.axhline(.2,ls='--',color='gray');plt.xlabel('Полнота');plt.ylabel('Точность')
    save('pr','Точность поиска редкого положительного класса',f"Average Precision: {report['metrics']['pr_auc']:.4f}; базовая доля хитов — 0.20.")
    obs,prob=calibration_curve(yh,p,n_bins=10,strategy='quantile');plt.figure(figsize=(6,5));plt.plot(prob,obs,'o-');plt.plot([0,1],[0,1],'--',color='gray');plt.xlabel('Средний прогноз');plt.ylabel('Наблюдаемая доля хитов')
    save('calibration','Проверка калибровки вероятностей',f"Holdout Log Loss: {report['metrics']['log_loss']:.4f}; Brier Score: {report['metrics']['brier']:.4f}. Вероятности не являются гарантией прибыльности.")
    cm=confusion_matrix(yh,errors.prediction);plt.figure(figsize=(6,5));sns.heatmap(cm,annot=True,fmt='d',cmap='Greens',xticklabels=['Не хит','Хит'],yticklabels=['Не хит','Хит']);plt.xlabel('Решение');plt.ylabel('Факт')
    save('confusion','Ошибки при пороге, выбранном по OOF',f"Порог {report['threshold']:.2f} выбран на development OOF с затратами FP:FN = 1:4. На holdout FP={cm[0,1]}, FN={cm[1,0]}.")
    baseline=[r for r in report['leaderboard'] if r['name']==r['base_model']]
    plt.figure(figsize=(10,6));plt.barh([r['name'] for r in baseline],[r['metrics']['roc_auc'] for r in baseline],xerr=[r['std']['roc_auc'] for r in baseline],color='#51762d');plt.xlabel('Средний ROC-AUC ± SD пяти фолдов');plt.xlim(.4,1)
    save('models','Сравнение моделей на одинаковых фолдах',f"Лучший базовый алгоритм: {max(baseline,key=lambda r:r['metrics']['roc_auc'])['name']}. Выбор итоговой конфигурации учитывает все сохранённые эксперименты, ансамбли и калибровку.")
    # Перестановочная важность исходных признаков: только для объяснения, без повторного выбора модели по holdout.
    rng=np.random.default_rng(42);xh=train.iloc[hold].drop(columns='target');base=roc_auc_score(yh,hold_bundle.predict_proba(xh)[:,1]);importance=[]
    for c in FEATURES:
        if c==PLATFORM:continue
        vals=[]
        for _ in range(3):
            zz=xh.copy();zz[c]=rng.permutation(zz[c].to_numpy());vals.append(base-roc_auc_score(yh,hold_bundle.predict_proba(zz)[:,1]))
        importance.append({'feature':c,'value':float(np.mean(vals)),'std':float(np.std(vals))})
    importance.sort(key=lambda r:r['value'],reverse=True)
    plt.figure(figsize=(11,7));plt.barh([r['feature'] for r in importance[::-1]],[r['value'] for r in importance[::-1]],color='#51762d');plt.xlabel('Снижение ROC-AUC при перестановке')
    save('importance','Важность признаков итогового прогноза','Перестановочная важность измерена на holdout после фиксации модели. Она не используется для дополнительной настройки и не доказывает причинность.')
    dump_json(ROOT/'reports/permutation_importance.json',importance)
    shap_importance=[];cat_importance=[]
    for model in hold_bundle.models:
        if model.name in ['CatBoost','XGBoost','LightGBM']:
            sv,expected,names=model.explain(xh.iloc[:256]);shap_importance=[{'feature':c,'value':float(v)} for c,v in zip(names,np.abs(sv).mean(axis=0))];shap_importance.sort(key=lambda r:r['value'],reverse=True)
            if model.name=='CatBoost':
                cat_importance=[{'feature':c,'value':float(v)} for c,v in zip(names,model.model.feature_importances_)];cat_importance.sort(key=lambda r:r['value'],reverse=True)
            break
    if not cat_importance:
        from .models import Predictor
        reference=Predictor('CatBoost',iterations=160).fit(train.iloc[dev],train.iloc[dev].target)
        cat_importance=[{'feature':c,'value':float(v)} for c,v in zip(reference.feature_names,reference.model.feature_importances_)]
        cat_importance.sort(key=lambda r:r['value'],reverse=True)
    dump_json(ROOT/'reports/shap_importance.json',shap_importance);dump_json(ROOT/'reports/catboost_importance.json',cat_importance)
    stats=[]
    for c in NUMERIC:
        a=train.loc[train.target==0,c].dropna();b=train.loc[train.target==1,c].dropna();u=mannwhitneyu(a,b,alternative='two-sided')
        stats.append({'feature':c,'test':'Mann–Whitney','p_value':float(u.pvalue),'median_nonhit':float(a.median()),'median_hit':float(b.median()),'n_nonhit':len(a),'n_hit':len(b)})
    for c in [GENRE,ENGINE,INDIE,MULTI,EARLY,CONTROL]:
        table=pd.crosstab(train[c].fillna('Неизвестно'),train.target);chi=chi2_contingency(table);stats.append({'feature':c,'test':'χ²','p_value':float(chi.pvalue)})
    # Поправка Бонферрони указана явно, EDA не является подтверждением гипотез.
    for r in stats:r['p_bonferroni']=min(1,r['p_value']*len(stats))
    dump_json(ROOT/'reports/statistical_tests.json',stats)
    subgroup={}
    for c in [GENRE,INDIE]:
        subgroup[c]=[]
        for name,g in errors.groupby(c,dropna=False):
            m=evaluate(g.target,g.probability) if g.target.nunique()==2 else None
            subgroup[c].append({'name':str(name),'count':len(g),'metrics':m})
    anomalies=[]
    for c,(lo,hi) in BOUNDS.items():
        a=pd.to_numeric(train[c],errors='coerce')
        anomalies.append({'feature':c,'train':int((~a.between(lo,hi)&a.notna()).sum()),'min':float(a.min()),'max':float(a.max()),'valid_min':lo,'valid_max':hi})
    currency=[]
    for c in [EUR,GBP]:
        ratio=train.loc[train[PRICE]>0,c]/train.loc[train[PRICE]>0,PRICE]
        currency.append({'currency':c,'median_ratio':float(ratio.median()),'ratio_std':float(ratio.std()),'spearman':float(corr.loc[PRICE,c])})
    analytics={'rows':len(train),'hit_rate':float(train.target.mean()),'genres':groups[GENRE],'engines':groups[ENGINE],'groups':groups,'missing':[{'name':c,'percent':float(v)} for c,v in missing.sort_values(ascending=False).items()],'anomalies':anomalies,'currency':currency,'statistics':stats,'price_segments':price_groups,'subgroups':subgroup,'feature_importance':importance,'shap_importance':shap_importance,'catboost_importance':cat_importance,'curves':curves(yh,p,report['threshold']),'conclusions':conclusions,'engagement':[{'wishlist':None if pd.isna(r[WISH]) else float(r[WISH]),'views':None if pd.isna(r[VIEWS]) else float(r[VIEWS]),'target':int(r.target)} for _,r in train.sample(400,random_state=42).iterrows()]}
    analytics['curves']['confusion']=cm.tolist()
    analytics['version']=report['version']
    dump_json(ROOT/'reports/analytics.json',analytics)
    (ROOT/'reports/figure_conclusions.md').write_text('# Выводы по графикам\n\n'+'\n\n'.join(f"## {r['title']}\n\n![{r['title']}](figures/{r['figure']}.png)\n\n{r['conclusion']}" for r in conclusions),encoding='utf-8')
    _write_materials(train,report,importance,anomalies)
    from .documentation import write_readme
    write_readme(report)

def _write_materials(train,report,importance,anomalies):
    best=report['leaderboard'][0];dummy=next(r for r in report['leaderboard'] if r['name']=='Dummy')
    model_card=f"""# Карточка модели HITSCAN

Версия: {report['version']}. Итог: {report['model']}.

## Назначение
Оценка вероятности класса «хит» перед релизом по предоставленным признакам. Данные не позволяют оценивать выручку, прибыль или окупаемость. Определение target и происхождение данных организаторами не раскрыты в архиве.

## Данные и валидация
6400 обучающих игр; 1280 положительных исходов. ID исключён из всех признаков. Платформа константна и исключена. {report['validation']}

{report['metric_status']}

## Результаты
Лучший эксперимент CV: {best['name']}, ROC-AUC {best['metrics']['roc_auc']:.5f} ± {best['std']['roc_auc']:.5f}. Dummy CV ROC-AUC: {dummy['metrics']['roc_auc']:.5f}.

Независимый holdout: ROC-AUC {report['metrics']['roc_auc']:.5f}; PR-AUC {report['metrics']['pr_auc']:.5f}; Log Loss {report['metrics']['log_loss']:.5f}; Brier {report['metrics']['brier']:.5f}. Полные метрики и длительности: metrics.json.

## Преобразования
Настройки компонентов: {json.dumps([r['feature_config'] for r in report['components']],ensure_ascii=False)}. Статистики и кодирование обучаются внутри фолдов. Бюджет не приравнивается к нулю. Аномальные строки не удаляются.

Калибровка соревнования: {report['competition_calibration']}; бизнес-калибровка: {report['business_calibration']}. Выбор по cross-fit OOF, до просмотра holdout. Бизнес-порог по OOF: {report['threshold']:.2f}; для пользовательских стоимостей применяется FP/(FP+FN) к калиброванной вероятности.

## Ограничения
"""+'\n'.join('- '+s for s in report['limitations'])+'\n\nSHAP объясняет логиты указанного древесного компонента, а не калиброванную вероятность всего ансамбля. Альтернативный метод замены признака оценивает разность реальных прогнозов.\n'
    (ROOT/'reports/model_card.md').write_text(model_card,encoding='utf-8')
    findings='# Основные результаты\n\n'+f"Историческая доля хитов: {train.target.mean():.1%}. Пропусков бюджета: {train[BUDGET].isna().sum()}.\n\n"+f"Контрольный ROC-AUC {report['metrics']['roc_auc']:.5f}; разница с Dummy AUC: {report['metrics']['roc_auc']-.5:+.5f}.\n\n"+'Важнейшие исходные признаки по перестановочному анализу: '+', '.join(r['feature'] for r in importance[:5])+'.\n\n'+'\n'.join(f"- {r['feature']}: {r['train']} аномалий, диапазон {r['min']} … {r['max']}." for r in anomalies if r['train'])
    (ROOT/'reports/key_findings.md').write_text(findings,encoding='utf-8')
    lines=['Задача издателя и цена двух типов ошибок','Данные: дисбаланс, пропуски бюджета, невозможные значения','Dummy, Logistic Regression и Random Forest','Генерация признаков и честные абляции','Сравнение бустингов и реальной PyTorch MLP',f"Итог: {report['model']}; holdout AUC {report['metrics']['roc_auc']:.4f}",'Прогноз игры из формы','Сценарий изменения цены и интереса аудитории','Объяснение и адресные рекомендации','Ограничения, неизвестная метрика, дальнейшие проверки']
    (ROOT/'reports/defense_outline.md').write_text('# План защиты\n\n'+'\n\n'.join(f'{i+1}. {s}.' for i,s in enumerate(lines)),encoding='utf-8')
    (ROOT/'reports/demo_script.md').write_text('# Сценарий демонстрации\n\n'+'\n\n'.join(f'{i+1}. {s}.' for i,s in enumerate(lines))+'\n\nОткройте обзор, затем «Новый прогноз» → «Заполнить пример» → «Рассчитать прогноз». В лаборатории сценариев измените желания, дождитесь ответа API и сравните процентные пункты. В портфеле загрузите подготовленный пример из train.csv, отсортируйте вероятность и экспортируйте CSV. Завершите лабораторией моделей и независимыми метриками.\n',encoding='utf-8')
    registry=[]
    for r in report['ablations']:
        registry.append({'experiment':r['name'],'purpose':'Измерить вклад преобразования или группы на одинаковых фолдах','config':r['feature_config'],'roc_auc':r['metrics']['roc_auc'],'log_loss':r['metrics']['log_loss'],'retained':any(r['feature_config']==c['feature_config'] for c in report['components'])})
    dump_json(ROOT/'reports/feature_registry.json',registry)
    import joblib
    from .features import FeatureBuilder
    feature_names=FeatureBuilder().fit(train.iloc[:10]).transform(train.iloc[:10]).columns
    final_bundle=joblib.load(ROOT/'artifacts/model.joblib')
    retained=set(c for model in final_bundle.models for c in model.feature_names)
    shap_rows=json.loads((ROOT/'reports/shap_importance.json').read_text(encoding='utf-8'))
    def description(c):
        if 'пропуск' in c or 'аномал' in c:return 'Качество данных','Отметить неизвестные, невозможные или экстремальные исходные значения.'
        if 'названи' in c or c in ['Подзаголовок','Пунктуация']:return 'Название','Проверить структуру названия без запоминания уникального текста.'
        if c.startswith('Логарифм'):return 'Генерация','Сжать тяжёлый правый хвост неотрицательного показателя.'
        if ' × ' in c:return 'Взаимодействия','Проверить совместную связь двух характеристик с исходом.'
        if 'медиане' in c:return 'Цены','Сравнить цену с медианой группы, обученной внутри фолда.'
        if 'разработчика' in c or c in [TEAM,SIZE,LANG,'Масштаб команды']:return 'Производство','Сопоставить масштаб команды, объём игры или локализацию с ресурсами.'
        if 'Бюджет' in c:return 'Бюджет','Отразить доступность инвестиционных ресурсов без подмены пропуска нулём.'
        if any(s in c for s in [WISH,VIEWS,'интерес','Интерес','Желания','Просмотры']):return 'Аудитория','Измерить предрелизный интерес аудитории и его отношения к другим характеристикам.'
        if any(s in c for s in ['Цена','цена','Ценовой','Бесплатная']):return 'Цены','Описать коммерческое позиционирование и ценовой сегмент.'
        return 'Исходные признаки','Сохранить доступную до релиза характеристику проекта.'
    feature_registry=[]
    group_codes={'Аудитория':'audience','Цены':'pricing','Производство':'production','Взаимодействия':'interactions','Качество данных':'missingness'}
    for c in feature_names:
        group,purpose=description(c)
        experiments=[r for r in report['ablations'] if r['feature_config'].get('drop_group')==group_codes.get(group,'__none') or (group=='Название' and r['feature_config'].get('title') is False) or (group=='Бюджет' and r['feature_config'].get('budget')=='exclude') or (group=='Генерация' and r['feature_config'].get('engineered') is False)]
        feature_registry.append({'feature':c,'group':group,'purpose':purpose,'retained':c in retained,'mean_abs_shap':sum(r['value'] for r in shap_rows if r['feature']==c or r['feature'].startswith(c+'_')),'group_validation':[{'experiment':r['name'],'roc_auc':r['metrics']['roc_auc'],'log_loss':r['metrics']['log_loss']} for r in experiments],'validation_scope':'Абляция группы на CV; индивидуальный причинный эффект не оценён.'})
    dump_json(ROOT/'reports/engineered_features.json',feature_registry)

