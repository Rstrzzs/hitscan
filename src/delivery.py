"""Frozen delivery path. No search, tuning, leaderboard access, or submission."""
import hashlib,json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from .data import ROOT,load_training,load_inference_data,validate_submission,dump_json,FEATURES

DIRECTORY=ROOT/'artifacts/delivery'
MANIFEST=DIRECTORY/'manifest.json'

def sha256(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

class FrozenBlend:
    frozen=True
    def __init__(self,components):
        self.weights=np.array([w for w,_ in components]);self.models=[m for _,m in components]
        assert np.allclose(self.weights,[.25,.75]),'Only the validated blend_75 is allowed.'
    def predict_proba(self,X,business=False):
        p=sum(w*m.predict_proba(X)[:,1] for w,m in zip(self.weights,self.models))
        return np.column_stack([1-p,p])

def load_frozen():
    manifest=json.loads(MANIFEST.read_text(encoding='utf-8'))
    path=ROOT/manifest['model_path']
    assert sha256(path)==manifest['model_sha256'],'Frozen model checksum mismatch.'
    return joblib.load(path),manifest

def infer_submission(output):
    """The only delivery operation that opens test.csv. Never fits on test."""
    bundle,manifest=load_frozen()
    test,sample=load_inference_data()
    assert set(test.columns)==set(['id',*FEATURES])
    assert test.id.is_unique
    p=bundle.predict_proba(test)[:,1]
    result=sample[['id']].merge(pd.DataFrame(dict(id=test.id,target=p)),on='id',how='left',validate='one_to_one',sort=False)
    validate_submission(result,sample)
    reference=pd.read_csv(ROOT/'submission.csv');validate_submission(reference,sample)
    assert np.allclose(result.target,reference.target,rtol=0,atol=1e-12),'Predictions differ from the validated CSV.'
    assert sha256(ROOT/'submission.csv')==manifest['submission_sha256'],'Validated submission was modified.'
    output=Path(output)
    assert output.resolve()!=(ROOT/'submission.csv').resolve(),'Never overwrite the validated submission.'
    output.parent.mkdir(exist_ok=True,parents=True);result.to_csv(output,index=False)
    return dict(rows=len(result),max_absolute_difference=float(np.max(np.abs(result.target-reference.target))),submission_sha256=manifest['submission_sha256'],output=str(output))

def freeze_existing():
    """Package the existing trained components; this function never calls fit."""
    expected='267363f8740d3cadf9ab2b51d57a6a57850691ba6a7115c78aaabec5d8b58ea3'
    assert sha256(ROOT/'submission.csv')==expected,'Unexpected submission: stop before changing artifacts.'
    DIRECTORY.mkdir(parents=True,exist_ok=True)
    source=ROOT/'artifacts/improvement/candidate_models.joblib'
    from .delivery import FrozenBlend as StableBlend
    model=StableBlend(joblib.load(source));path=DIRECTORY/'blend_75.joblib';joblib.dump(model,path)
    manifest=dict(name='blend_75',seed=42,weights=[.25,.75],team='ace',kaggle_uploader='rstrzzs',public_roc_auc=.87063,model_path='artifacts/delivery/blend_75.joblib',model_sha256=sha256(path),submission_sha256=expected,train_sha256=sha256(ROOT/'data/raw/train.csv'),specification='reports/improvement/candidate.json',inference_only=True,calibration='none')
    dump_json(MANIFEST,manifest)
    return manifest

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--freeze-existing',action='store_true');p.add_argument('--output',default='submissions/delivery_reproduced.csv');args=p.parse_args()
    if args.freeze_existing:print(freeze_existing())
    else:print(infer_submission(ROOT/args.output))
