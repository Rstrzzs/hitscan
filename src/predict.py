import argparse,json
from pathlib import Path
import joblib
import pandas as pd
from .data import ROOT

def predict_frame(frame,business=False):
    from .delivery import load_frozen
    model,_=load_frozen()
    return model.predict_proba(frame,business=business)[:,1]

def main():
    p=argparse.ArgumentParser(description='Прогноз HITSCAN на реальной модели');p.add_argument('--input',required=True);p.add_argument('--output',default='predictions.csv');p.add_argument('--business',action='store_true');args=p.parse_args()
    file=Path(args.input)
    if file.suffix.lower()=='.json':
        value=json.loads(file.read_text(encoding='utf-8-sig'));frame=pd.DataFrame(value if isinstance(value,list) else [value])
    else:frame=pd.read_csv(file)
    out=pd.DataFrame({'id':frame.id if 'id' in frame else range(len(frame)),'target':predict_frame(frame,args.business)})
    out.to_csv(args.output,index=False);print(f'Сохранено прогнозов: {len(out)}. Файл: {args.output}')

if __name__=='__main__':main()
