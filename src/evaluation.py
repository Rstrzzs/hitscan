import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score,log_loss,brier_score_loss,accuracy_score,balanced_accuracy_score,precision_score,recall_score,f1_score,roc_curve,precision_recall_curve,confusion_matrix
from sklearn.calibration import calibration_curve

METRICS=['roc_auc','pr_auc','log_loss','brier','accuracy','balanced_accuracy','precision','recall','f1']
def evaluate(y,p,threshold=.5):
    p=np.clip(np.asarray(p),1e-7,1-1e-7);pred=p>=threshold
    return {'roc_auc':float(roc_auc_score(y,p)),'pr_auc':float(average_precision_score(y,p)),'log_loss':float(log_loss(y,p)),'brier':float(brier_score_loss(y,p)), 'accuracy':float(accuracy_score(y,pred)), 'balanced_accuracy':float(balanced_accuracy_score(y,pred)), 'precision':float(precision_score(y,pred,zero_division=0)), 'recall':float(recall_score(y,pred,zero_division=0)), 'f1':float(f1_score(y,pred,zero_division=0))}

def curves(y,p,threshold=.5):
    fpr,tpr,_=roc_curve(y,p);prec,rec,_=precision_recall_curve(y,p)
    obs,prob=calibration_curve(y,p,n_bins=10,strategy='quantile')
    def small(x):return np.asarray(x)[::max(1,len(x)//150)].tolist()
    return {'roc':{'x':small(fpr),'y':small(tpr)},'pr':{'x':small(rec),'y':small(prec)},'calibration':{'x':prob.tolist(),'y':obs.tolist()},'confusion':confusion_matrix(y,np.asarray(p)>=threshold).tolist()}

def primary_value(metrics,primary):
    return -metrics[primary] if primary in ['log_loss','brier'] else metrics[primary]

def threshold_from_oof(y,p,fp=1,fn=4):
    grid=np.linspace(.01,.99,99)
    costs=[np.mean(fp*((p>=t)&(y==0))+fn*((p<t)&(y==1))) for t in grid]
    return float(grid[np.argmin(costs)])
