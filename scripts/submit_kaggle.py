"""Явная отправка через официальный CLI только при включённой конфигурации."""
import os,subprocess,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.data import *
if __name__=='__main__':
    if os.environ.get('KAGGLE_SUBMIT_ENABLED','false').lower()!='true':
        raise SystemExit('Отправка выключена. Проверьте регламент и лимиты; затем явно задайте KAGGLE_SUBMIT_ENABLED=true.')
    competition=os.environ.get('KAGGLE_COMPETITION','')
    if not competition:raise SystemExit('Укажите подтверждённый идентификатор KAGGLE_COMPETITION.')
    sample=pd.read_csv(locate_data()/'sample_submission_05.csv');validate_submission(pd.read_csv(ROOT/'submission.csv'),sample)
    result=subprocess.run([sys.executable,'-m','kaggle','competitions','submit','-c',competition,'-f',str(ROOT/'submission.csv'),'-m','HITSCAN: validated local model'],check=False)
    raise SystemExit(result.returncode)
