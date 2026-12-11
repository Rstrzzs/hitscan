"""One valid and one invalid Russian predictor request, without competition test data."""
import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from fastapi.testclient import TestClient
from backend.main import app
from src.data import dump_json

def run():
    with TestClient(app) as client:
        game=client.get('/api/examples').json()[0]
        valid=client.post('/api/predict',json={'game':game})
        invalid=client.post('/api/predict',json={'game':{'Цена в долларах':'не число'}})
        schema=client.get('/api/schema').json()
        assert valid.status_code==200,valid.text
        assert invalid.status_code==422,invalid.text
        result=valid.json();assert result['model_version']=='blend_75'
        assert 0<=result['probability']<=1 and result['recommendations']
        assert all(f.get('unit') for f in schema['fields'] if f['type']=='number')
        report=dict(valid_input=game,valid_status=valid.status_code,valid_output=result,invalid_input={'Цена в долларах':'не число'},invalid_status=invalid.status_code,invalid_output=invalid.json(),units={f['name']:f['unit'] for f in schema['fields'] if f['unit']})
        dump_json(ROOT/'reports/delivery/smoke.json',report)
        print('Valid:',valid.status_code,'probability:',result['probability'],'model:',result['model_version'])
        print('Recommendation:',result['recommendations'][0]);print('Invalid:',invalid.status_code,invalid.json())
    return report

if __name__=='__main__':run()
