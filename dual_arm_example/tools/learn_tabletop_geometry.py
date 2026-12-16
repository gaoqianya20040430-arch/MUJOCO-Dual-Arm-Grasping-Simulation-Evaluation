"""Predeclared development LOPO geometry head; waits for immutable source data.

Features read only candidate/cloud/support files. Each model trains on seed1
from OTHER objects; all OOF predictions are checkpointed before seed2 labels.
This is development cross-validation, not M6 heldout-object testing.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from run_pair_feasibility import digest
from analyze_pair_feasibility import cluster_ci


def features(dataset,scene):
    dataset=Path(dataset)
    with np.load(dataset/f'candidates_{scene}.npz',allow_pickle=False) as z:
        n=len(z['left_pos_obj']);meta=json.loads(str(z['meta']))
        if n==0:return np.empty((0,0)),[]
        pos=np.array(meta['obj_pos']);rot=np.array(meta['obj_rot'])
        pl=z['left_pos_obj']@rot.T+pos;pr=z['right_pos_obj']@rot.T+pos
        rl=np.einsum('ij,njk->nik',rot,z['left_rot_obj']);rr=np.einsum('ij,njk->nik',rot,z['right_rot_obj'])
        width_l=z['width_l'];width_r=z['width_r'];score_l=z['score_l'];score_r=z['score_r']
    with np.load(dataset/f'cloud_{scene}.npz',allow_pickle=False) as cloud:
        points=cloud['points'];desc=cloud['geometry_features'];names=cloud['geometry_feature_names'].tolist()
    f=pd.read_csv(dataset/f'features_{scene}.csv').sort_values('candidate_id')
    if f.candidate_id.tolist()!=list(range(n)):raise ValueError('Feature identity mismatch')
    u=pr-pl;distance=np.linalg.norm(u,axis=1);u=u/np.maximum(distance[:,None],1e-9)
    mid=(pl+pr)/2;center=points.mean(0);extent=np.ptp(points,axis=0)
    normal=np.array(meta['support_normal']);d=float(meta['support_d'])
    base=np.column_stack([distance,width_l,width_r,score_l,score_r,pl@normal+d,pr@normal+d,
        -rl[:,2,2],-rr[:,2,2],rl[:,2,1],rr[:,2,1],
        np.abs(np.einsum('ni,ni->n',rl[:,:,1],u)),np.abs(np.einsum('ni,ni->n',rr[:,:,1],u)),
        np.einsum('ni,ni->n',rl[:,:,2],rr[:,:,2]),u[:,2],np.linalg.norm((mid-center)[:,:2],axis=1),mid[:,2]-center[2],
        np.tile(extent,(n,1)),f.support_accept.to_numpy(float),f.pair_accept.to_numpy(float)])
    base_names=['pair_distance','width_l','width_r','score_l','score_r','support_height_l','support_height_r',
        'approach_down_l','approach_down_r','jaw_z_l','jaw_z_r','jaw_hinge_alignment_l','jaw_hinge_alignment_r',
        'approach_dot','hinge_z','cloud_center_xy_offset','cloud_center_z_offset','extent_x','extent_y','extent_z','support_accept','pair_accept']
    tree=cKDTree(points);local=[];local_names=[]
    for side,p in (('left',pl),('right',pr)):
        _,idx=tree.query(p,k=min(16,len(points)))
        if idx.ndim==1:idx=idx[:,None]
        local.append(desc[idx].mean(1));local_names.extend(f'{side}_{name}' for name in names)
    x=np.column_stack([base]+local);all_names=base_names+local_names
    if x.shape[1]!=len(all_names) or not np.isfinite(x).all():raise ValueError('Invalid geometry features')
    return x,all_names


def fit_fold(x,y,groups,leftout):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    keep=np.asarray(groups)!=leftout
    if not keep.any():raise ValueError('No other development objects for training')
    labels=np.asarray(y)[keep]
    if len(np.unique(labels))<2:
        return None,dict(constant_probability=float(labels.mean()),training_objects=sorted(set(np.asarray(groups)[keep])),n_train=int(keep.sum()))
    model=make_pipeline(StandardScaler(),LogisticRegression(C=1.,class_weight='balanced',max_iter=1000,random_state=0))
    model.fit(np.asarray(x)[keep],labels)
    scaler=model.steps[0][1];lr=model.steps[1][1]
    return model,dict(training_objects=sorted(set(np.asarray(groups)[keep])),n_train=int(keep.sum()),
        train_success=int(labels.sum()),scaler_mean=scaler.mean_.tolist(),scaler_scale=scaler.scale_.tolist(),
        coefficient=lr.coef_[0].tolist(),intercept=float(lr.intercept_[0]))


def run(source,out,wait=False):
    source,out=Path(source).resolve(),Path(out).resolve()
    if out.exists():raise FileExistsError('Output must be new')
    cfg=json.loads((source/'run_config.json').read_text())
    if cfg['phase']=='SMOKE' or cfg['seeds']!=[1,2]:raise ValueError('Requires complete two-seed development campaign')
    from run_pair_feasibility import SCENES
    if not set(cfg['scenes'])<=set(SCENES):raise ValueError('Only known development objects allowed')
    ds=source/'dataset';generation=json.loads((ds/'manifest.json').read_text())
    frozen_files={str(p):digest(p) for p in ds.iterdir() if p.is_file()}
    protocol=dict(phase='DEVELOPMENT_LOPO_GEOMETRY_HEAD',source_campaign=str(source),source_config_sha256=digest(source/'run_config.json'),
        source_files_sha256=frozen_files,candidate_sha256={r['scene']:r['candidate_sha256'] for r in generation},
        command='python tools/learn_tabletop_geometry.py '+' '.join(sys.argv[1:]),code_sha256=digest(__file__),
        reason='Hard geometric filters can reject real successes. Evaluate one fixed soft-ranking head without changing the running physics experiment.',
        features='22 pair/quality/support features plus 2x18 frozen local multiscale PCA descriptors; no force, outcome, scene identity or failure-stage features.',
        model='StandardScaler fit on training fold + LogisticRegression C1, balanced classes, max_iter1000, random_state0. No hyperparameter search.',
        folds='Leave one DEVELOPMENT object out. Train seed1 of other objects only. Save all left-out predictions before reading seed2 labels.',
        primary='Development seed2 macro fixed-budget P@5 vs raw, paired object-bootstrap5000 seed0; P@10 nondecrease.',
        comparisons=['raw','support','geometry_lr'],k=[5,10,40],no_test='No M6 objects or seeds4001-4005; this is exploratory development modeling.',
        caveat='Feature design informed by earlier development failures; no unseen benchmark or pretrained neural encoder claim.')
    out.mkdir(parents=True);(out/'run_config.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    started=time.monotonic()
    while True:
        if (source/'STOP.json').exists():raise RuntimeError('Source campaign stopped; do not train on partial labels')
        if time.monotonic()-started>6600:raise RuntimeError('Waiting budget exhausted')
        try:progress=json.loads((source/'progress.json').read_text())
        except json.JSONDecodeError:
            time.sleep(1);continue
        if progress['phase']=='COMPLETE':break
        if not wait or time.monotonic()-started>6600:raise RuntimeError('Source not complete')
        time.sleep(10)
    for p,h in frozen_files.items():
        if digest(p)!=h:raise ValueError('Source geometry data changed')
    if digest(__file__)!=protocol['code_sha256']:raise ValueError('Frozen model code changed while waiting')
    label_hashes={}
    for seed in (1,2):
        integrity=json.loads((source/f'seed{seed}/integrity.json').read_text())
        if not integrity['complete']:raise ValueError('Incomplete source execution')
        for scene in cfg['scenes']:
            path=source/f'seed{seed}/{scene}.csv';label_hashes[str(path)]=digest(path)
    (out/'label_checkpoint.json').write_text(json.dumps(label_hashes,indent=2),encoding='utf-8')
    matrices={};names=None;train=[]
    for scene in cfg['scenes']:
        x,n=features(ds,scene)
        if len(x):
            if names is None:names=n
            elif n!=names:raise ValueError('Geometry schema mismatch')
        matrices[scene]=x
        d=pd.read_csv(source/f'seed1/{scene}.csv').sort_values('candidate_id')
        if len(d)!=len(x):raise ValueError('Incomplete seed1 labels')
        if len(x):train.extend((scene,i,int(y)) for i,y in enumerate(d.success))
    train=pd.DataFrame(train,columns=['scene','candidate_id','success'])
    x=np.vstack([matrices[s] for s in cfg['scenes'] if len(matrices[s])]);y=train.success.to_numpy(int);groups=train.scene.to_numpy()
    predictions=[];models={}
    for scene in cfg['scenes']:
        if not len(matrices[scene]):continue
        model,audit=fit_fold(x,y,groups,scene)
        if scene in audit['training_objects']:raise ValueError('Object leakage')
        probabilities=model.predict_proba(matrices[scene])[:,1] if model is not None else np.full(len(matrices[scene]),audit['constant_probability'])
        predictions.extend(dict(scene=scene,candidate_id=i,probability=float(p)) for i,p in enumerate(probabilities));models[scene]=audit
    pd.DataFrame(predictions).to_csv(out/'oof_predictions.csv',index=False)
    (out/'models.json').write_text(json.dumps(dict(feature_names=names,folds=models),indent=2),encoding='utf-8')
    checkpoint=digest(out/'oof_predictions.csv')
    (out/'prediction_checkpoint.json').write_text(json.dumps(dict(sha256=checkpoint,phase='All LOPO predictions saved before loading seed2 labels'),indent=2),encoding='utf-8')
    # Only now are the primary evaluation labels read.
    pred=pd.DataFrame(predictions);rows=[]
    for scene in cfg['scenes']:
        d=pd.read_csv(source/f'seed2/{scene}.csv');f=pd.read_csv(ds/f'features_{scene}.csv')
        if len(d)!=len(matrices[scene]) or set(d.candidate_id)!=set(range(len(d))):raise ValueError('Incomplete primary labels')
        if len(d):d=d.merge(pred,on=['scene','candidate_id'],validate='one_to_one').merge(f,on=['scene','candidate_id'],validate='one_to_one')
        for policy in protocol['comparisons']:
            records=d.to_dict('records')
            if policy=='geometry_lr':records=sorted(records,key=lambda r:(-r['probability'],r['candidate_id']))
            else:
                records=sorted(records,key=lambda r:r['candidate_id'])
                if policy=='support':records=[r for r in records if r['support_accept']]
            for k in protocol['k']:
                hits=sum(int(r['success']) for r in records[:k]);rows.append(dict(scene=scene,policy=policy,k=k,success=hits,available=min(k,len(records)),precision=hits/k))
    per=pd.DataFrame(rows);scenes=cfg['scenes'];draws=np.random.default_rng(0).integers(0,len(scenes),(5000,len(scenes)));summary=[]
    for policy in protocol['comparisons']:
        for k in protocol['k']:
            g=per[(per.policy==policy)&(per.k==k)].set_index('scene').loc[scenes];b=per[(per.policy=='raw')&(per.k==k)].set_index('scene').loc[scenes]
            v=g.precision.to_numpy();diff=v-b.precision.to_numpy()
            summary.append(dict(policy=policy,k=k,success=int(g.success.sum()),fixed_slots=k*len(scenes),precision=float(v.mean()),ci95=cluster_ci(v,draws),delta=float(diff.mean()),delta_ci95=cluster_ci(diff,draws)))
    primary={r['k']:r for r in summary if r['policy']=='geometry_lr'}
    supported=primary[5]['delta_ci95'][0]>0 and primary[10]['delta']>=0
    if digest(out/'oof_predictions.csv')!=checkpoint:raise ValueError('OOF predictions changed after primary labels')
    for path,h in label_hashes.items():
        if digest(path)!=h:raise ValueError('Source labels changed during model evaluation')
    report=dict(status='COMPLETE_DEVELOPMENT_LOPO',summary=summary,primary_supported=supported,
        conclusion='supported_on_development_LOPO_only' if supported else 'support_threshold_not_met',
        n_folds=len(models),n_training_rows=len(train),feature_count=len(names),prediction_sha256=checkpoint,
        caveat='Known development objects; cross-fitted small head, not M6 or a pretrained neural geometry model.')
    (out/'analysis.json').write_text(json.dumps(report,indent=2),encoding='utf-8');per.to_csv(out/'per_object.csv',index=False)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--campaign',required=True);p.add_argument('--out',required=True);p.add_argument('--wait',action='store_true');a=p.parse_args()
    from offline_guard import require_host_optout,check_event
    import os
    require_host_optout(os.environ);sys.addaudithook(check_event)
    run(a.campaign,a.out,a.wait)
