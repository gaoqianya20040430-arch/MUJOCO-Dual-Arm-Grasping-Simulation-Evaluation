"""Pilot grasp ranking from observed geometry, evaluated with leave-one-object-out folds.

This is a small supervised random-forest baseline, not a pretrained point-cloud network.
Success labels are used only as targets; all features come from sensed point clouds and
candidate poses. No held-out object's candidates are used for fitting its predictor.
"""
from pathlib import Path
import argparse
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import LeaveOneGroupOut

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from bimanual_grasp.perception.surface_geometry import pair_geometry_features


def estimator():
    return RandomForestClassifier(n_estimators=200,max_depth=5,min_samples_leaf=5,
                                  class_weight='balanced_subsample',n_jobs=1,random_state=0)


def pose(row,side):
    p=np.array([row[f'{side}_{axis}_w'] for axis in 'xyz'])
    j=np.array([row[f'{side}_j{axis}_w'] for axis in 'xyz'])
    a=np.array([row[f'{side}_a{axis}_w'] for axis in 'xyz'])
    return p,np.column_stack([np.cross(j,a),j,a])


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--runs',nargs='+',required=True)
    ap.add_argument('--perception',required=True)
    ap.add_argument('--out',default='results/scanned_objects/expanded/geometry_learning')
    a=ap.parse_args()
    frames=[]
    for run in a.runs:
        for f in sorted(Path(run).glob('scene_*.csv')):
            if not f.stem.endswith('_stage_metrics'):
                df=pd.read_csv(f)
                if len(df):
                    df['source_csv']=str(f)
                    frames.append(df)
    df=pd.concat(frames,ignore_index=True)
    if df.duplicated(['object','candidate_id','repeat_id']).any():
        raise ValueError('Duplicate object/candidate labels: use one fixed execution configuration')
    matrices=[];objects=[]
    for scene,g in df.groupby('scene',sort=False):
        with np.load(Path(a.perception)/f'cloud_{scene}.npz',allow_pickle=False) as z:
            points,normals,descriptors=z['points'],z['normals'],z['geometry_features']
        for index,row in g.iterrows():
            lp,lR=pose(row,'left');rp,rR=pose(row,'right')
            matrices.append((index,pair_geometry_features(points,normals,descriptors,lp,lR,rp,rR)))
    X=np.stack([features for _,features in sorted(matrices)])
    y=df.success.to_numpy(dtype=int)
    groups=df.object.to_numpy()
    oof=np.full(len(df),np.nan)
    folds=[]
    for train,test in LeaveOneGroupOut().split(X,y,groups):
        assert set(groups[train]).isdisjoint(set(groups[test]))
        if len(np.unique(y[train]))<2:
            oof[test]=y[train].mean()
        else:
            model=estimator().fit(X[train],y[train])
            oof[test]=model.predict_proba(X[test])[:,1]
        folds.append(dict(test_object=str(groups[test][0]),train_objects=sorted(set(groups[train])),
                          train_trials=len(train),test_trials=len(test)))
    assert np.isfinite(oof).all()
    df['oof_geometry_score']=oof
    rows=[]
    for obj,g in df.groupby('object'):
        k=min(5,len(g))
        heuristic=g.sort_values('candidate_id',kind='stable').head(k)
        learned=g.sort_values(['oof_geometry_score','candidate_id'],ascending=[False,True],kind='stable').head(k)
        rows.append(dict(object=obj,trials=len(g),all_successes=int(g.success.sum()),top_k=k,
                         heuristic_topk_successes=int(heuristic.success.sum()),
                         learned_topk_successes=int(learned.success.sum()),
                         heuristic_precision=heuristic.success.mean(),learned_precision=learned.success.mean()))
    table=pd.DataFrame(rows)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    df.to_csv(out/'out_of_object_predictions.csv',index=False)
    table.to_csv(out/'top5_by_heldout_object.csv',index=False)
    np.savez_compressed(out/'geometry_training_features.npz',X=X,y=y,objects=groups.astype(str))
    report=dict(method='RandomForest on observed multiscale PCA geometry and grasp pose',
                validation='LeaveOneGroupOut by object; no same-object train/test candidates',
                n_objects=len(np.unique(groups)),n_trials=len(y),n_positive=int(y.sum()),n_features=X.shape[1],
                oof_auc=float(roc_auc_score(y,oof)) if len(np.unique(y))>1 else None,
                oof_average_precision=float(average_precision_score(y,oof)) if y.sum() else None,
                heuristic_macro_precision_at5=float(table.heuristic_precision.mean()),
                learned_macro_precision_at5=float(table.learned_precision.mean()),
                folds=folds,
                limitations=['Pilot on a small fixed candidate pool, not pretrained semantic geometry',
                             'Ten scanned shapes are not enough to establish broad generalization',
                             'Frozen candidates were already selected by the geometric heuristic',
                             'Final fitted model has no independent test beyond the object-wise cross-validation'])
    (out/'validation.json').write_text(json.dumps(report,indent=2))
    if len(np.unique(y))>1:
        joblib.dump(dict(model=estimator().fit(X,y),n_features=X.shape[1],training_objects=sorted(set(groups))),
                    out/'geometry_ranker.joblib')
    print(table.to_string(index=False))
    print(json.dumps({k:v for k,v in report.items() if k not in ('folds','limitations')},indent=2))


if __name__=='__main__':
    main()
