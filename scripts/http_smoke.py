"""Проверка работающего локального сервера по настоящему HTTP."""
import sys,argparse,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import httpx,numpy as np,pandas as pd
from src.data import ROOT,load_training,FEATURES
from src.predict import predict_frame

def main(url):
    with httpx.Client(base_url=url,timeout=120,trust_env=False) as c:
        for endpoint in ['health','model-info','schema','analytics','examples']:
            response=c.get('/api/'+endpoint);response.raise_for_status();print('GET',endpoint,response.status_code)
        examples=c.get('/api/examples').json();game=examples[0]
        result=c.post('/api/predict',json={'game':game});result.raise_for_status();one=result.json()
        assert np.isclose(one['competition_probability'],predict_frame(pd.DataFrame([game]))[0],rtol=0,atol=1e-12)
        assert one['explanation'] and one['recommendations']
        scenario=c.post('/api/scenario',json={'game':game,'changes':{}});scenario.raise_for_status();assert scenario.json()['delta']==0
        compare=c.post('/api/compare',json={'games':examples[:2]});compare.raise_for_status();assert len(compare.json()['predictions'])==2
        frame=load_training()[FEATURES].sample(30,random_state=42);games=frame.astype(object).where(pd.notna(frame),None).to_dict(orient='records')
        started=time.perf_counter();batch=c.post('/api/predict-batch',json={'games':games});batch.raise_for_status();predictions=batch.json()['predictions']
        assert len(predictions)==30
        assert all(0<=r['probability']<=1 for r in predictions)
        assert np.allclose([r['competition_probability'] for r in predictions],predict_frame(frame),atol=1e-12,rtol=0)
        print('POST predict/scenario/compare: успешно. Batch 30 примеров из train:',round(time.perf_counter()-started,2),'с')
        invalid=c.post('/api/predict',json={'game':{'Цена в долларах':'ошибка'}});assert invalid.status_code==422
        assert invalid.json()['detail']=='Проверьте входные данные.'
        print('Валидация API: 422. Версия:',one['model_version'])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--url',default='http://127.0.0.1:8000');main(p.parse_args().url)
