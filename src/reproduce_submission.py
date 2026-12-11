"""Re-fit a frozen candidate specification without repeating model selection."""
import argparse,json
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
from threadpoolctl import threadpool_limits
from .competitive import make
from .data import load_data,validate_submission

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--report',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();report=json.loads(Path(args.report).read_text(encoding='utf-8-sig'))
    train,test,sample=load_data();weights=report['blends'][0]['weights'];p=np.zeros(len(test));models=[]
    for spec,w in zip(report['selected'],weights):
        if not w:continue
        with threadpool_limits(limits=4):m=make(spec).fit(train,train.target);p+=w*m.predict_proba(test)[:,1]
        models.append((w,m))
    result=sample[['id']].merge(pd.DataFrame(dict(id=test.id,target=p)),on='id',how='left',validate='one_to_one');validate_submission(result,sample)
    path=Path(args.output);path.parent.mkdir(parents=True,exist_ok=True);result.to_csv(path,index=False);joblib.dump(models,path.with_suffix('.joblib'))
    print(f'Validated {len(result)} rows: {path}')

if __name__=='__main__':main()
