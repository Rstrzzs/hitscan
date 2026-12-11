import json
import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from src.data import *
from src.features import FeatureBuilder
from src.predict import predict_frame
from backend.main import app
from backend.service import resources

@pytest.fixture(scope='module')
def data():return load_training(),None,pd.read_csv(locate_data()/'sample_submission_05.csv')

@pytest.fixture(scope='module')
def client():return TestClient(app)

@pytest.fixture(scope='module')
def game(client):return client.get('/api/examples').json()[0]

def test_dataset(data):
    train,_,sample=data
    assert train.target.mean()==.2 and train.shape==(6400,21)
    assert train.id.is_unique and list(sample.columns)==['id','target']

def test_feature_ids_excluded(data):
    train=data[0].head(100);f=FeatureBuilder().fit(train)
    a=f.transform(train);modified=train.copy();modified.id='SECRET-ID'
    pd.testing.assert_frame_equal(a,f.transform(modified))
    assert not any('id'==c.lower() for c in a)
    assert PLATFORM not in a and TITLE not in a and 'target' not in a

def test_fold_statistics(data):
    train=data[0];a=train.iloc[:100];b=train.iloc[100:120].copy();b[PRICE]=999999999
    f=FeatureBuilder(strategy='clip').fit(a)
    original=f.quantiles_.copy();f.transform(b)
    assert f.quantiles_==original
    assert f.quantiles_[PRICE][1]==a[PRICE].quantile(.995)

def test_impossible_missing_and_unknown(data):
    a=data[0].head(100);f=FeatureBuilder().fit(a)
    sample=a.iloc[:1].copy();sample[YEAR]=2200;sample[TEAM]=-15;sample[BUDGET]=np.nan;sample[GENRE]='Неизвестный жанр';sample[WISH]=0;sample[VIEWS]=0
    z=f.transform(sample)
    assert pd.isna(z.iloc[0][YEAR]) and pd.isna(z.iloc[0][TEAM])
    assert z.iloc[0][TEAM+' · аномалия']==1
    assert pd.isna(z.iloc[0][BUDGET])
    assert not np.isinf(z.select_dtypes('number').to_numpy()).any()
    model=resources()[0];p=model.predict_proba(sample)[0,1]
    assert 0<=p<=1

def test_artifact_schema_sync(data):
    bundle=resources()[0];metadata=json.loads((ROOT/'artifacts/delivery/manifest.json').read_text(encoding='utf-8'))
    assert metadata['name']==resources()[2]['version']=='blend_75'
    for model in bundle.models:
        if hasattr(model,'features'):assert model.feature_names==list(model.features.transform(data[0].head(1)).columns)

def test_executed_notebook_is_current():
    nb=json.loads((ROOT/'notebooks/game_hit_prediction.ipynb').read_text(encoding='utf-8'))
    cells=[c for c in nb['cells'] if c['cell_type']=='code']
    assert cells and all(c['execution_count'] is not None for c in cells)
    assert not any(o.get('output_type')=='error' for c in cells for o in c['outputs'])
    text=''.join(''.join(o.get('text',[])) for c in cells for o in c['outputs'])
    assert resources()[2]['version'] in text

def test_submission(data):
    out=pd.read_csv(ROOT/'submission.csv');assert validate_submission(out,data[2])
    test,sample=load_inference_data()
    expected=predict_frame(test.head(7));assert np.allclose(out.target.head(7),expected,rtol=0,atol=1e-12)

@pytest.mark.parametrize('endpoint',['health','model-info','schema','analytics','examples'])
def test_get_endpoints(client,endpoint):assert client.get('/api/'+endpoint).status_code==200

def test_api_cli_batch_consistency(client,game):
    one=client.post('/api/predict',json={'game':game});assert one.status_code==200,one.text
    single=one.json();batch=client.post('/api/predict-batch',json={'games':[game,game]}).json()
    assert single['probability']==pytest.approx(batch['predictions'][0]['probability'],abs=1e-12)
    assert batch['predictions'][0]['probability']==batch['predictions'][1]['probability']
    assert single['competition_probability']==pytest.approx(predict_frame(pd.DataFrame([game]))[0],abs=1e-12)
    assert single['probability']==pytest.approx(predict_frame(pd.DataFrame([game]),business=True)[0],abs=1e-12)
    assert single['explanation'] and single['recommendations'] and len(single['comparables'])==3
    assert 0<=single['probability']<=1 and single['threshold']==.2

def test_mixed_missing_batch_consistency(client,game):
    modified={**game,INDIE:None,MULTI:None,EARLY:None}
    single=client.post('/api/predict',json={'game':game}).json()
    batch=client.post('/api/predict-batch',json={'games':[game,modified]}).json()
    assert single['probability']==pytest.approx(batch['predictions'][0]['probability'],abs=1e-12)

def test_binary_canonicalization(data):
    f=FeatureBuilder().fit(data[0].head(100));row=data[0].iloc[:1].copy()
    a=f.transform(row)
    for c in BINARY:row[c]=row[c].astype(float)
    b=f.transform(row)
    pd.testing.assert_frame_equal(a,b,check_dtype=False)

def test_group_ablation_removes_indirect_information(data):
    raw=data[0].head(100);row=raw.iloc[:1].copy();row[BUDGET]=1000.0
    for config,columns in [({'budget':'exclude'},[BUDGET]),({'drop_group':'audience'},[WISH,VIEWS]),({'drop_group':'production'},[TEAM,SIZE,LANG]),({'drop_group':'pricing'},[PRICE,EUR,GBP])]:
        builder=FeatureBuilder(**config).fit(raw)
        before=builder.transform(row)
        changed=row.copy()
        for c in columns:changed[c]=np.nan
        pd.testing.assert_frame_equal(before,builder.transform(changed))

def test_shap_additivity(client,game):
    bundle=resources()[0]
    for model in bundle.models:
        if getattr(model,'name',None) in ['CatBoost','XGBoost','LightGBM']:
            v,b,n=model.explain(pd.DataFrame([game]));prob=1/(1+np.exp(-(v[0].sum()+b[0])))
            assert prob==pytest.approx(model.predict_proba(pd.DataFrame([game]))[0,1],abs=2e-6)

def test_scenario_real_inference(client,game):
    change={WISH:float(game.get(WISH) or 10)*1.5+10}
    response=client.post('/api/scenario',json={'game':game,'changes':change});assert response.status_code==200,response.text
    r=response.json();expected=client.post('/api/predict',json={'game':{**game,**change}}).json()
    assert r['scenario']['probability']==pytest.approx(expected['probability'])
    assert r['delta']==pytest.approx(r['scenario']['probability']-r['baseline']['probability'])
    unchanged=client.post('/api/scenario',json={'game':game,'changes':{}}).json()
    assert unchanged['delta']==0

def test_compare_and_threshold(client,game):
    r=client.post('/api/compare',json={'games':[game,game]});assert r.status_code==200
    p=client.post('/api/predict',json={'game':game,'false_positive_cost':4,'false_negative_cost':1}).json()
    assert p['threshold']==.8
    assert p['decision']==(p['probability']>=.8)

@pytest.mark.parametrize('payload',[{}, {'game':{}},{'game':{PRICE:'abc'}},{'game':{INDIE:3}}, {'game':{PRICE:1},'false_positive_cost':0},{'game':{'target':1}},{'game':{TITLE:'x'*301}}])
def test_api_rejects_invalid(client,payload):assert client.post('/api/predict',json=payload).status_code==422

def test_missing_and_anomaly_warning(client):
    r=client.post('/api/predict',json={'game':{YEAR:2200,TEAM:-15,GENRE:'Новая категория'}})
    assert r.status_code==200,r.text
    assert len(r.json()['warnings'])>=3
    assert r.json()['missing_count']>8

def test_batch_limits(client,game):
    assert client.post('/api/predict-batch',json={'games':[]}).status_code==422
    assert client.post('/api/compare',json={'games':[game]*13}).status_code==422
    assert client.post('/api/scenario',json={'game':game,'changes':{YEAR:2027}}).status_code==422
