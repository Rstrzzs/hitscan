"""Build the fixed-seed delivery notebook; no model search and no CSV overwrite."""
import sys,json,os
from pathlib import Path
import nbformat as nbf
ROOT=Path(__file__).resolve().parents[1]

def build():
    nb=nbf.v4.new_notebook();cells=[]
    def md(s):cells.append(nbf.v4.new_markdown_cell(s))
    def code(s):cells.append(nbf.v4.new_code_cell(s))
    md('# HITSCAN — «Увидеть успех до релиза»\n\nКоманда **ace**. Загрузчик Kaggle: **rstrzzs**. Режим сдачи: **blend_75**, фиксированные веса 25% XGBoost и 75% лог-линейной модели. Официальная метрика — ROC-AUC. Поиск моделей и автоматическая отправка отключены. Исходный submission.csv не перезаписывается. Все EDA используют только train.csv; test.csv открывается один раз в финальном инференсе.')
    md('## 0. Окружение и воспроизводимость\n\nФиксированный seed 42. Версии закреплены в requirements.lock.txt. Загружается уже обученный замороженный конвейер; fit и подбор параметров в этом ноутбуке не выполняются.')
    code("from pathlib import Path\nimport os,sys,json,random\nROOT=Path.cwd() if (Path.cwd()/'src').exists() else Path.cwd().parent\nsys.path.insert(0,str(ROOT));os.chdir(ROOT)\nimport numpy as np,pandas as pd,matplotlib.pyplot as plt\nfrom IPython.display import display,Markdown\nfrom src.data import *\nfrom src.delivery import load_frozen,infer_submission,sha256\nrandom.seed(42);np.random.seed(42)\noriginal_hash=sha256(ROOT/'submission.csv')\nbundle,manifest=load_frozen()\nassert manifest['name']=='blend_75' and manifest['weights']==[.25,.75]\nprint('Версия:',manifest['name'],'Команда:',manifest['team'],'Kaggle:',manifest['kaggle_uploader'])\nprint('SHA256 проверенного CSV:',original_hash)")
    md('## 1. Обучающие данные\n\nЧитаем только train.csv. Цель: 0 — не хит, 1 — хит. Идентификатор не используется как признак.')
    code("training=load_training()\nassert sha256(ROOT/'data/raw/train.csv')==manifest['train_sha256']\nassert set(training.columns)==set(['id',*FEATURES,'target'])\nassert training.shape==(6400,21) and training.id.is_unique\nassert training.target.value_counts().to_dict()=={0:5120,1:1280}\ndisplay(training.dtypes.to_frame('Тип'));display(training.head())\nprint('Полных дублей:',training.duplicated().sum())")
    md('## 2. Train-only EDA: цель и пропуски')
    code("display(training.describe(include='all').T)\ndisplay((training.isna().mean()*100).sort_values(ascending=False).to_frame('Пропуски, %'))\nfig,axes=plt.subplots(1,2,figsize=(12,4))\ntraining.target.value_counts().sort_index().rename(index={0:'Не хит',1:'Хит'}).plot.bar(ax=axes[0],rot=0,title='Исторический исход, train.csv')\n(training[FEATURES].isna().mean()*100).sort_values().tail(8).plot.barh(ax=axes[1],title='Пропуски в train.csv, %')\nplt.tight_layout();plt.show()")
    md('## 3. Аномалии в train.csv\n\nНевозможные значения заменяются пропусками внутри обученного конвейера. Строки не удаляются, отсутствующий бюджет не означает нулевой.')
    code("anomalies=pd.DataFrame([{'Признак':c,'Невозможных':int((~training[c].between(lo,hi)&training[c].notna()).sum()),'Допустимо от':lo,'Допустимо до':hi} for c,(lo,hi) in BOUNDS.items()])\ndisplay(anomalies)")
    md('## 4. Распределения признаков — только train\n\nИнтерес аудитории измеряется в тысячах, стоимость в USD, размер команды в людях. Шкала log(1+x) делает видимой основную массу наблюдений.')
    code("fig,axes=plt.subplots(2,2,figsize=(12,8))\nfor c,ax in zip([WISH,VIEWS,PRICE,TEAM],axes.ravel()):\n    for target,label in [(0,'Не хит'),(1,'Хит')]:\n        np.log1p(training.loc[training.target==target,c].clip(lower=0).dropna()).plot.hist(ax=ax,bins=35,alpha=.5,density=True,label=label)\n    ax.set_title(c);ax.set_xlabel('log(1 + значение)');ax.legend()\nplt.tight_layout();plt.show()")
    md('## 5. Жанры и движки — только train\n\nНаблюдаемые доли не доказывают причинность. Учитывайте размер группы.')
    code("for c in [GENRE,ENGINE,INDIE,MULTI,EARLY]:\n    display(training.groupby(c,dropna=False).target.agg(['count','mean']).rename(columns={'count':'Игр','mean':'Доля хитов'}))")
    md('## 6. Корреляции и признаки\n\nВалютные цены избыточны; ID, исходное название и константная платформа не используются как идентификаторы для прогнозирования. XGBoost использует ранее зафиксированные производные признаки; второй компонент — логарифмы и условное восстановление пропусков.')
    code("display(training[NUMERIC+['target']].corr(method='spearman').round(3))\ndisplay(bundle.models[0].features.transform(training.iloc[:3]))\nexample=training.iloc[:3].copy();changed=example.copy();changed['id']=-12345\nassert np.allclose(bundle.predict_proba(example),bundle.predict_proba(changed),rtol=0,atol=1e-12)")
    md('## 7. Зафиксированная схема валидации\n\nDevelopment: 5120 строк, контроль: 1280 строк из train. Seed 42. Статистики и импутация обучались внутри фолдов. Контроль уже использовался ранее; здесь он не выдаётся за новый слепой эксперимент. Настройка по нему запрещена.')
    code("import joblib\nsplit=joblib.load(ROOT/'artifacts/split.joblib');dev=split['development'];hold=split['holdout']\nassert len(dev)==5120 and len(hold)==1280 and not set(dev)&set(hold)\nprint('Development:',len(dev),'Контроль:',len(hold))")
    md('## 8. Архив проведённых экспериментов\n\nСравнения выполнены ранее на train. Следующая ячейка читает результаты и не запускает обучение или поиск.')
    code("historical=json.loads((ROOT/'reports/improvement/results.json').read_text(encoding='utf-8'))\ndisplay(pd.DataFrame([{'Эксперимент':r['spec']['name'],'Средний AUC':r['mean'],'OOF AUC':r['auc'],'Log Loss':r['logloss']} for r in historical]).head(15))\nfixed=json.loads((ROOT/'reports/improvement/candidate.json').read_text(encoding='utf-8'))\ndisplay(pd.DataFrame(fixed['blends']))")
    md('## 9. Фиксированный blend_75\n\nВеса 0,25 / 0,75 и параметры не изменяются. Восстановление пропусков обучено на train. Калибровка дополнительно не подбиралась.')
    code("display(pd.Series(manifest,name='Паспорт замороженного конвейера'))\nfor spec in fixed['selected']:display(spec)\nassert np.allclose(bundle.weights,[.25,.75])")
    md('## 10. Проверка метрик на train holdout\n\nЗагружаем отдельно сохранённый аудитный blend_75, обученный только на development. Финальный конвейер, обученный на всех train, для оценки holdout не используется.')
    code("from src.evaluation import evaluate\naudit=joblib.load(ROOT/'artifacts/delivery/holdout_blend_75.joblib')\nhold_probability=audit.predict_proba(training.iloc[hold])[:,1]\nhold_metrics=evaluate(training.iloc[hold].target,hold_probability)\nreport=json.loads((ROOT/'reports/delivery/metrics.json').read_text(encoding='utf-8'))\nassert abs(hold_metrics['roc_auc']-report['metrics']['roc_auc'])<1e-12\ndisplay(pd.Series(hold_metrics,name='Контроль из train'))")
    md('## 11. Ошибки и ограничения\n\nРазберите пропуски хитов и ложные срабатывания. Вероятность хита не равна ожидаемой прибыли.')
    code("errors=training.iloc[hold].copy();errors['probability']=hold_probability\nerrors['incorrect']=(hold_probability>=.2)!=errors.target\ndisplay(errors.loc[errors.incorrect,[TITLE,GENRE,'target','probability']].head(10))\nprint(*report['limitations'],sep=chr(10))")
    md('## 12. Объяснение и рекомендации издателю\n\nФорма объясняет полный ансамбль заменой одного признака медианой или модой train. Это разности вероятностей, а не SHAP и не причинные эффекты. Пример берётся из train, не из соревнования test.')
    code("from backend.service import clean_record,predict_games\nexample=clean_record(training[FEATURES].sample(1,random_state=42).iloc[0].to_dict())\nresult=predict_games([example])[0]\nprint('Вероятность:',round(result['probability']*100,1),'%')\nprint(result['explanation_method']);display(pd.DataFrame(result['explanation']).head(6))\nprint('Рекомендация издателю:',result['recommendations'][0])")
    md('## 13. Замороженный артефакт\n\nКонвейер уже обучен на всех 6400 строках train. Перед инференсом проверяются SHA256 модели, исходного train и защищённого submission.csv. Поиск и повторный выбор модели отсутствуют.')
    code("assert sha256(ROOT/manifest['model_path'])==manifest['model_sha256']\nassert sha256(ROOT/'submission.csv')==original_hash\nprint('Артефакт и исходный CSV не изменены.')")
    md('## 14. Финальный инференс test.csv\n\nЭто единственная ячейка, открывающая test.csv: только predict_proba замороженного конвейера и проверка CSV по предоставленному шаблону. Никаких описательных статистик test или сопоставления распределений.')
    code("verification=infer_submission(ROOT/'submissions/notebook_reproduced.csv')\ndisplay(pd.Series(verification,name='Проверка итогового CSV'))\nassert verification['rows']==1600 and verification['max_absolute_difference']<1e-12")
    md('## 15. Сохранность проверенного submission.csv\n\nИсходный файл сохраняется без изменения байтов. Воспроизведённый CSV записан отдельно; проверены схема, уникальность и порядок ID, конечность вероятностей и диапазон [0,1].')
    code("assert sha256(ROOT/'submission.csv')==original_hash==manifest['submission_sha256']\nprint('SHA256 исходного CSV:',original_hash)\nprint('Исходный submission.csv сохранён.')")
    md('## 16. Smoke-test русского предиктора\n\nОдин корректный пример из train и один некорректный ввод. Единицы: желания и просмотры — тыс.; цены — USD/EUR/GBP; команда — чел.; размер игры — ГБ. Для бюджета валюта в данных не указана.')
    code("from fastapi.testclient import TestClient\nfrom backend.main import app\nwith TestClient(app) as client:\n    valid=client.post('/api/predict',json={'game':example})\n    invalid=client.post('/api/predict',json={'game':{'Цена в долларах':'не число'}})\n    assert valid.status_code==200 and invalid.status_code==422\n    print('Корректный ввод:',valid.status_code,'Некорректный:',invalid.status_code)\n    print('Рекомендация:',valid.json()['recommendations'][0])\n    print('Ошибка:',invalid.json()['detail'])")
    md('## 17. Передача решения\n\nКоманда: **ace**. Kaggle login загрузчика: **rstrzzs**. Проверенный public ROC-AUC blend_75: **0,87063**. Цель >0,88 не достигнута. Итоговый private score неизвестен. GitHub-репозиторий приватный; доступ организаторов отложен по указанию пользователя. Развёртывание, авторизация, база данных и автоматическая отправка не используются. Пакет сдачи: HANDOFF.md, README.md, исходники, замороженные артефакты, этот исполненный ноутбук и неизменённый submission.csv.')
    nb.cells=cells;nb.metadata={'kernelspec':{'display_name':'Python HITSCAN','language':'python','name':'hitscan'},'language_info':{'name':'python','version':'3.12'}}
    path=ROOT/'notebooks/game_hit_prediction.ipynb';nbf.write(nb,path);return path

def execute(path):
    if sys.platform=='win32':
        import asyncio
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    from nbclient import NotebookClient
    kernel=ROOT/'artifacts/jupyter/kernels/hitscan';kernel.mkdir(parents=True,exist_ok=True)
    (kernel/'kernel.json').write_text(json.dumps({'argv':[sys.executable,'-X','utf8','-m','ipykernel_launcher','--HistoryManager.enabled=False','-f','{connection_file}'],'display_name':'Python HITSCAN','language':'python'}),encoding='utf-8')
    os.environ['JUPYTER_PATH']=str(ROOT/'artifacts/jupyter')
    os.environ['IPYTHONDIR']=str(ROOT/'artifacts/ipython')
    nb=nbf.read(path,as_version=4);NotebookClient(nb,timeout=600,kernel_name='hitscan',resources={'metadata':{'path':str(ROOT)}},allow_errors=False).execute();nbf.write(nb,path)
    print('Ноутбук blend_75 исполнен сверху вниз без ошибок:',path)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--execute',action='store_true');args=p.parse_args();path=build()
    if args.execute:execute(path)
