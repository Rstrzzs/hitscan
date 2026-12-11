from pathlib import Path
import sys,joblib,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.data import ROOT
for path in sorted((ROOT/'artifacts/experiments').glob('*.joblib'),key=lambda p:p.stat().st_mtime):
    r=joblib.load(path)
    if r['name']==r['base_model']:
        print(r['name'],round(r['metrics']['roc_auc'],5),round(r['metrics']['log_loss'],5),round(r['seconds'],1))
