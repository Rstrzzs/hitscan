"""Reproduce the fixed round2 candidate, without rerunning model selection."""
import json,hashlib
from pathlib import Path
import pandas as pd
import numpy as np
from threadpoolctl import threadpool_limits
from .data import *
from .delivery import load_frozen
from .round2_sparse import ShrinkLogistic

def run(output):
    output=Path(output);assert output.resolve()!=(ROOT/'submission.csv').resolve()
    report=json.loads((ROOT/'reports/round2/finalist.json').read_text(encoding='utf-8'));spec=report['best']['spec'];weight=report['blends'][0]['compact_weight']
    train=load_training()
    with threadpool_limits(limits=4):model=ShrinkLogistic(**{k:v for k,v in spec.items() if k!='name'}).fit(train,train.target)
    baseline,manifest=load_frozen();test,sample=load_inference_data()
    probabilities=weight*model.predict_proba(test)[:,1]+(1-weight)*baseline.predict_proba(test)[:,1]
    result=sample[['id']].merge(pd.DataFrame(dict(id=test.id,target=probabilities)),on='id',how='left',validate='one_to_one',sort=False);validate_submission(result,sample)
    output.parent.mkdir(exist_ok=True,parents=True);result.to_csv(output,index=False)
    expected=next(r['sha256'] for r in report['candidates'] if r['compact_weight']==weight)
    actual=hashlib.sha256(output.read_bytes()).hexdigest();assert expected==actual
    assert hashlib.sha256((ROOT/'submission.csv').read_bytes()).hexdigest()==manifest['submission_sha256']
    print('Reproduced 1600-row candidate, byte-identical:',actual)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',default='submissions/round2_reproduced.csv');run(p.parse_args().output)
