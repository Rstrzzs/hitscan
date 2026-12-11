from functools import lru_cache
import json
import joblib
import numpy as np
import pandas as pd
from src.data import *

@lru_cache(maxsize=1)
def resources():
    from src.delivery import load_frozen
    bundle,_=load_frozen();train=load_training()
    report=json.loads((ROOT/'reports/delivery/metrics.json').read_text(encoding='utf-8'))
    return bundle,train,report

def clean_record(row):
    return {k:None if pd.isna(v) else v.item() if isinstance(v,np.generic) else v for k,v in row.items()}

@lru_cache(maxsize=1)
def benchmarks():
    df=resources()[1]
    return {c:tuple(df[c].quantile([.005,.995])) for c in NUMERIC}

@lru_cache(maxsize=1)
def recommendation_benchmarks():
    df=resources()[1]
    def summary(g):return {'count':len(g),'medians':g[NUMERIC].median().to_dict(),'price75':float(g[PRICE].quantile(.75))}
    return {'all':summary(df),'genres':{str(k):summary(g) for k,g in df.groupby(GENRE) if len(g)>=30},'currency':{c:float((df.loc[df[PRICE]>0,c]/df.loc[df[PRICE]>0,PRICE]).median()) for c in [EUR,GBP]}}

def schema():
    _,df,_=resources();fields=[]
    for c in FEATURES:
        if c in [TITLE,GENRE,ENGINE,PLATFORM,YEAR,INDIE,AGE]:group='Общая информация'
        elif c in [TEAM,SIZE]:group='Разработка и производство'
        elif c in [PRICE,EUR,GBP]:group='Цены'
        elif c in [WISH,VIEWS]:group='Интерес аудитории'
        elif c==BUDGET:group='Инвестиции издателя'
        else:group='Технические характеристики'
        field={'name':c,'type':'number' if c in NUMERIC else 'text' if c==TITLE else 'category','group':group,'optional':True}
        if c in NUMERIC:
            field.update(median=float(df[c].median()),min=BOUNDS[c][0],max=BOUNDS[c][1])
            if c in BINARY:field.update(type='category',options=[0,1])
        elif c!=TITLE:field['options']=sorted(df[c].dropna().unique().tolist())
        units={YEAR:'год',TEAM:'чел.',PRICE:'USD',EUR:'EUR',GBP:'GBP',LANG:'языков',SIZE:'ГБ',WISH:'тыс. добавлений — 1 означает 1 000',VIEWS:'тыс. просмотров — 1 означает 1 000',BUDGET:'тыс. денежных единиц; валюта не указана',AGE:'лет'}
        field['unit']=units.get(c,'Да / Нет' if c in BINARY else '')
        fields.append(field)
    return {'fields':fields,'target':'Вероятность класса «хит»','id_is_feature':False,'currency_derivation':None}

def warnings_for(game,df):
    warnings=[]
    for c in NUMERIC:
        value=game.get(c)
        if value is None or value=='':continue
        lo,hi=BOUNDS[c]
        if not lo<=float(value)<=hi:warnings.append(f'«{c}»: значение вне предметного диапазона {lo}–{hi}; прогноз менее надёжен.')
        elif float(value)<benchmarks()[c][0] or float(value)>benchmarks()[c][1]:warnings.append(f'«{c}»: редкое значение относительно обучающей выборки.')
    for c in [GENRE,ENGINE,PLATFORM]:
        if game.get(c) and game[c] not in df[c].dropna().unique():warnings.append(f'«{c}»: категория отсутствовала в обучении.')
    price=game.get(PRICE)
    if price is not None and float(price)>0:
        for c in [EUR,GBP]:
            v=game.get(c)
            if v is not None:
                typical=recommendation_benchmarks()['currency'][c]
                if abs(float(v)/float(price)-typical)>.1:warnings.append(f'«{c}»: соотношение с USD отличается от типичного в данных. В сценарии цены разных валют изменяются независимо.')
    if not game.get(BUDGET) and game.get(BUDGET)!=0:warnings.append('Бюджет неизвестен; он не приравнивается к нулю.')
    return warnings

def recommend(game,df):
    all_bench=recommendation_benchmarks();bench=all_bench['genres'].get(game.get(GENRE),all_bench['all'])
    rec=[]
    for c,label in [(WISH,'Интерес аудитории'),(VIEWS,'Просмотры трейлера'),(LANG,'Локализация')]:
        v=game.get(c);median=bench['medians'][c]
        if v is None or v=='':rec.append(f'Уточните показатель «{c}»: сейчас модель учитывает пропуск.')
        elif float(v)<median:
            unit={WISH:'тыс. добавлений',VIEWS:'тыс. просмотров',LANG:'языков'}[c]
            rec.append(f"{label} ниже медианы сопоставимой группы ({median:.1f} {unit}, n={bench['count']}). Проверьте спрос и качество исходных данных.")
    price=game.get(PRICE)
    if price is not None and price!='' and float(price)>bench['price75']:rec.append(f"Цена выше 75-го перцентиля группы (${bench['price75']:.2f}). Проверьте позиционирование и чувствительность спроса в сценариях.")
    if game.get(BUDGET) is None or game.get(BUDGET)=='':rec.append('Уточните бюджет издателя перед инвестиционным решением; данных о выручке для расчёта окупаемости нет.')
    if not rec:rec.append(f"Ключевые показатели не ниже медиан сопоставимой группы (n={bench['count']}). Проверьте несколько сценариев спроса перед решением.")
    return rec+['Рекомендации основаны на исторических связях; изменение признака не гарантирует коммерческий успех.']

def predict_games(games,fp=1,fn=4,details=True):
    bundle,df,report=resources()
    normalized=[{c:None if g.get(c)=='' else g.get(c) for c in FEATURES} for g in games]
    X=pd.DataFrame(normalized)
    for c in NUMERIC:X[c]=pd.to_numeric(X[c],errors='coerce')
    business=bundle.predict_proba(X,business=True)[:,1];competition=bundle.predict_proba(X)[:,1]
    threshold=fp/(fp+fn)
    shap_model=None if getattr(bundle,'frozen',False) else next((m for m in bundle.models if getattr(m,'name',None) in ['CatBoost','XGBoost','LightGBM']),None)
    shap_data=shap_model.explain(X) if shap_model is not None and details else None
    output=[]
    for i,game in enumerate(normalized):
        p=float(business[i]);explanation=[];base=None;explained_output=None
        method='Нет подробного объяснения в пакетном режиме';explained_model=report['model']
        if shap_data is not None:
            sv,ev,names=shap_data;transformed=shap_model.features.transform(X.iloc[[i]])
            explanation=[{'feature':c,'value':float(v),'input':None if c not in transformed or pd.isna(transformed.iloc[0][c]) else str(transformed.iloc[0][c])} for c,v in zip(names,sv[i])]
            explanation=sorted(explanation,key=lambda r:abs(r['value']),reverse=True)
            base=float(ev[i]);explained_output=float(ev[i]+sv[i].sum());method='SHAP: аддитивные вклады в логит компонента. Калибровка и другие компоненты не объясняются.';explained_model=f'{shap_model.name}, seed {shap_model.seed}'
        elif details:
            # Контрольная замена одного исходного признака: проверяемая альтернатива SHAP для любой модели.
            changed=[];names=[]
            for c in FEATURES:
                if c in [TITLE,PLATFORM]:continue
                row=game.copy();row[c]=float(df[c].median()) if c in NUMERIC else str(df[c].mode().iloc[0]);changed.append(row);names.append(c)
            alt=bundle.predict_proba(pd.DataFrame(changed),business=True)[:,1]
            explanation=sorted([{'feature':c,'value':float(p-v),'input':game[c]} for c,v in zip(names,alt)],key=lambda r:abs(r['value']),reverse=True)
            method='Замена одного признака медианой/модой обучения: разность вероятностей. Вклады не аддитивны и не являются SHAP.'
        comparable=[]
        if details:
            candidates=df[(df[GENRE]==game.get(GENRE))&(df[TITLE]!=game.get(TITLE))].copy()
            if len(candidates)<3:candidates=df[df[TITLE]!=game.get(TITLE)].copy()
            distance=np.zeros(len(candidates));used=0
            for c in [PRICE,WISH,VIEWS,TEAM,LANG]:
                if game.get(c) is not None:
                    scale=float(df[c].quantile(.75)-df[c].quantile(.25)) or 1
                    distance+=((candidates[c].fillna(df[c].median())-float(game[c]))/scale).abs().clip(upper=10).to_numpy();used+=1
            candidates=candidates.assign(distance=distance/max(used,1)).nsmallest(3,'distance')
            comparable=[{'title':str(r[TITLE]),'genre':str(r[GENRE]),'target':int(r.target),'distance':float(r.distance),'source':'Обучающая выборка, расстояние по признакам; это не независимая оценка.'} for _,r in candidates.iterrows()]
        warnings=warnings_for(game,df)
        missing=sum(v is None for v in game.values())
        if missing>8:warnings.append('Отсутствует более восьми характеристик. Уточните данные перед принятием решения.')
        recommendations=recommend(game,df)
        if explanation:
            positive=next((r for r in explanation if r['value']>0),None)
            negative=next((r for r in explanation if r['value']<0),None)
            if positive:recommendations.insert(0,f"Наиболее сильный положительный вклад: «{positive['feature']}». Проверьте достоверность исходного показателя; это объяснение модели, а не причинный эффект.")
            if negative:recommendations.insert(0,f"Наиболее сильный отрицательный вклад: «{negative['feature']}». Уточните связанные данные и проверьте альтернативный сценарий.")
        recommendations.insert(0,'Рассмотрите поэтапную поддержку: сначала проверьте спрос на небольшой аудитории и уточните бюджет.' if p>=threshold else 'До крупного вложения проверьте спрос: протестируйте трейлер и уточните число добавлений в желаемое.')
        output.append({'probability':p,'competition_probability':float(competition[i]),'decision':p>=threshold,'threshold':threshold,'recommendations':recommendations,'explanation':explanation,'explanation_method':method,'explanation_model':explained_model,'explanation_base':base,'explanation_output':explained_output,'comparables':comparable,'warnings':warnings,'model_version':report['version'],'missing_count':missing,'expected_cost':{'invest':float(fp*(1-p)),'reject':float(fn*p)},'title':str(game.get(TITLE) or 'Без названия')})
    return output
