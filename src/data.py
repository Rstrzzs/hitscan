from pathlib import Path
import json
import zipfile
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TITLE = 'Название игры'
GENRE = 'Жанр'
ENGINE = 'Игровой движок'
YEAR = 'Год выпуска'
TEAM = 'Размер команды'
PRICE = 'Цена в долларах'
WISH = 'Добавления в список желаемого (тыс.)'
VIEWS = 'Просмотры трейлера (тыс.)'
BUDGET = 'Бюджет издателя (тыс.)'
LANG = 'Количество поддерживаемых языков'
SIZE = 'Размер игры (ГБ)'
INDIE = 'Инди-игра'
MULTI = 'Многопользовательский режим'
EARLY = 'Ранний доступ'
CONTROL = 'Поддержка контроллеров'
EUR = 'Цена в евро'
GBP = 'Цена в фунтах'
AGE = 'Возрастное ограничение'
PLATFORM = 'Платформа'
BINARY = [INDIE, MULTI, EARLY, CONTROL]
CATEGORICAL = [GENRE, ENGINE]
NUMERIC = [YEAR,INDIE,TEAM,PRICE,MULTI,EARLY,CONTROL,LANG,SIZE,WISH,VIEWS,AGE,EUR,GBP,BUDGET]
FEATURES = [TITLE,GENRE,YEAR,INDIE,TEAM,PRICE,MULTI,EARLY,CONTROL,LANG,SIZE,WISH,VIEWS,PLATFORM,ENGINE,AGE,EUR,GBP,BUDGET]
# Границы предметной области заданы заранее; квантильные границы обучаются в fit.
BOUNDS = {YEAR:(1970,2035), TEAM:(1,10000), PRICE:(0,1000), LANG:(1,200), SIZE:(0,1000), WISH:(0,100000),VIEWS:(0,1000000),BUDGET:(0,10000000), EUR:(0,1000), GBP:(0,1000), AGE:(0,21), **{x:(0,1) for x in BINARY}}

def dump_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)),encoding='utf-8')

def locate_data(root=ROOT):
    root = Path(root)
    for folder in [root/'data/raw',root/'data',root]:
        if all((folder/n).exists() for n in ['train.csv','test.csv','sample_submission_05.csv']):
            return folder
    archives = list(root.glob('case3-game*.zip')) + list((root/'data').rglob('case3-game*.zip'))
    for archive in archives:
        with zipfile.ZipFile(archive) as z:
            names={Path(n).name:n for n in z.namelist()}
            if all(n in names for n in ['train.csv','test.csv','sample_submission_05.csv']):
                dest=root/'data/raw';dest.mkdir(parents=True,exist_ok=True)
                for n in ['train.csv','test.csv','sample_submission_05.csv']:
                    if not (dest/n).exists(): (dest/n).write_bytes(z.read(names[n]))
                return dest
    raise FileNotFoundError('Поместите case3-game.zip или три CSV в data/raw.')

def load_data(root=ROOT):
    folder=locate_data(root)
    return tuple(pd.read_csv(folder/n) for n in ['train.csv','test.csv','sample_submission_05.csv'])

def load_training(root=ROOT):
    """Only train.csv is opened for analysis, validation, and local examples."""
    return pd.read_csv(locate_data(root)/'train.csv')

def load_inference_data(root=ROOT):
    """Open competition inputs only at the final frozen inference stage."""
    folder=locate_data(root)
    return pd.read_csv(folder/'test.csv'),pd.read_csv(folder/'sample_submission_05.csv')

def validate_data(train,test,sample):
    assert set(train.columns)==set(['id',*FEATURES,'target']), 'Несовместимая схема train'
    assert set(test.columns)==set(['id',*FEATURES]), 'Несовместимая схема test'
    assert list(sample.columns)==['id','target']
    assert train.shape==(6400,21) and test.shape==(1600,20)
    assert train.target.value_counts().to_dict()=={0:5120,1:1280}
    for frame in [train,test,sample]: assert frame.id.is_unique
    assert sample.id.equals(test.id) and len(sample)==1600
    assert sample.target.eq(.5).all() and pd.api.types.is_float_dtype(sample.target)
    assert train[BUDGET].isna().sum()==6006
    assert train[PLATFORM].nunique()==1
    assert train[TITLE].is_unique
    return {'train_rows':len(train),'inference_rows':len(test),'train_columns':len(train.columns),'positive':1280,'negative':5120,'prevalence':.2,'ids_unique':True,'sample_order_matches':True,'train_budget_missing':6006,'constant_platform':str(train[PLATFORM].iloc[0]),'duplicate_rows':int(train.duplicated().sum())}

def validate_submission(frame,sample):
    assert list(frame.columns)==['id','target']
    assert len(frame)==1600 and frame.id.is_unique and frame.id.equals(sample.id)
    assert np.isfinite(frame.target).all() and frame.target.between(0,1).all()
    return True
