"""Exploratory LOPO small head over a frozen local pretrained encoder.

All scalers and PCA fit only on other objects; no hyperparameter search.
"""
import argparse
import json
from pathlib import Path
import sys
import warnings
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

def fit_fold(matrices,embeddings,labels,leftout,max_iter=300):
    import numpy as np
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    from sklearn.neural_network import MLPClassifier
    train=sorted(set(matrices)-{leftout})
    if len(train)<2:raise ValueError('At least two other training objects required')
    pca=PCA(n_components=min(8,len(train)-1),svd_solver='full')
    pca.fit(np.vstack([embeddings[s] for s in train]))
    def transform(scene):
        return np.column_stack([matrices[scene],np.tile(pca.transform(embeddings[scene]),(len(matrices[scene]),1))])
    x=np.vstack([transform(s) for s in train]);y=np.concatenate([labels[s] for s in train]);test=transform(leftout)
    scaler=StandardScaler().fit(x);x=scaler.transform(x);test=scaler.transform(test)
    state=dict(training_objects=train,n_train=len(y),scaler_mean=scaler.mean_.tolist(),scaler_scale=scaler.scale_.tolist(),pca_mean=pca.mean_.tolist(),pca_components=pca.components_.tolist())
    if len(np.unique(y))<2:
        state['constant_probability']=float(y.mean());return np.full(len(test),y.mean()),state
    model=MLPClassifier(hidden_layer_sizes=(16,),activation='relu',solver='lbfgs',alpha=1.,max_iter=max_iter,random_state=0)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter('always');model.fit(x,y)
    state.update(coefficients=[c.tolist() for c in model.coefs_],intercepts=[c.tolist() for c in model.intercepts_],n_iter=int(model.n_iter_),warnings=[str(w.message) for w in seen])
    return model.predict_proba(test)[:,1],state

def run(source,neural,replication,out,max_iter=300):
    import numpy as np
    import pandas as pd
    from learn_tabletop_geometry import features
    from replicate_tabletop_geometry import summarize
    from run_pair_feasibility import SCENES,digest
    source,neural,replication,out=map(lambda p:Path(p).resolve(),(source,neural,replication,out))
    if out.exists():raise FileExistsError('Output must be new')
    cp=json.loads((source/'run_config.json').read_text());nc=json.loads((neural/'run_config.json').read_text());nm=json.loads((neural/'manifest.json').read_text())
    if set(cp['scenes'])!=set(SCENES) or nc['phase']!='FROZEN_PRETRAINED_DISCRIMINATOR_FEATURES':raise ValueError('Known development geometry/features only')
    if Path(nc['source_campaign']).resolve()!=source:raise ValueError('Source mismatch')
    if nm['status']!='COMPLETE_FROZEN_PRETRAINED_FEATURES' or not json.loads((replication/'integrity.json').read_text())['complete']:raise ValueError('Incomplete source')
    frozen={str(p):digest(p) for p in [Path(__file__).resolve(),source/'run_config.json',neural/'manifest.json',neural/'run_config.json']}
    for p,h in nc['inputs_sha256'].items():
        if digest(p)!=h:raise ValueError('Frozen encoder/source changed')
    for directory in (source/'dataset',neural):
        frozen.update({str(p):digest(p) for p in directory.iterdir() if p.is_file()})
    out.mkdir(parents=True)
    protocol=dict(phase='EXPLORATORY_FROZEN_ENCODER_LOPO_MLP',command='python tools/learn_pretrained_tabletop_head.py '+' '.join(sys.argv[1:]),inputs_sha256=frozen,
        candidate_sha256={r['scene']:r['candidate_sha256'] for r in nm['records']},
        feature_schema='58 analytic/local PCA features + left/right frozen discriminator logits +8 PCA components of512d frozen object embedding (PCA fit to9 OTHER unique objects in each fold).',
        model=f'Training-row StandardScaler -> MLP hidden16 ReLU, LBFGS alpha1 maxiter{max_iter} random_state0, natural class frequency. No architecture/hyperparameter search.',
        numerical_budget=max_iter,numerical_revision_reason='If increased from300: all10 v1 folds reported iteration-limit nonconvergence. Increase numerical solve budget only, not selected by evaluation scores.',
        training='Only other objects seed1 labels. Current object excluded from PCA/scaler/model. Save complete OOF predictions before reading evaluation labels in this tool.',
        evaluation='Known development seeds2/3; P@5/10/40 and object-bootstrap. No hyperparameter selection from evaluation.',
        caveat='Architecture selected after development negative results. Exploratory reused data; small object sample, unknown pretrained overlap, no M6/generalization claim.')
    (out/'run_config.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8');matrices={};embeddings={};labels={};label_hashes={}
    for r in nm['records']:
        scene=r['scene'];path=neural/f'scores_{scene}.npz'
        if digest(path)!=r['scores_sha256']:raise ValueError('Neural output changed')
        x,names=features(source/'dataset',scene)
        with np.load(path,allow_pickle=False) as z:
            matrices[scene]=np.column_stack([x,z['left_logit'],z['right_logit']]);embeddings[scene]=z['object_embedding'].copy()
        path=source/f'seed1/{scene}.csv';label_hashes[str(path)]=digest(path);d=pd.read_csv(path).sort_values('candidate_id')
        if len(d)!=len(x) or d.candidate_id.tolist()!=list(range(len(x))):raise ValueError('Training label mismatch')
        labels[scene]=d.success.to_numpy(int)
    predictions=[];models={}
    for scene in SCENES:
        probabilities,state=fit_fold(matrices,embeddings,labels,scene,max_iter);models[scene]=state
        if scene in state['training_objects']:raise ValueError('Object leakage')
        predictions.extend(dict(scene=scene,candidate_id=i,probability=float(p)) for i,p in enumerate(probabilities))
        print('MLP fold',scene,'n_train',state['n_train'],'iterations',state.get('n_iter',0),'warnings',len(state.get('warnings',[])),flush=True)
    pred=pd.DataFrame(predictions);pred.to_csv(out/'oof_predictions.csv',index=False);predhash=digest(out/'oof_predictions.csv')
    (out/'models.json').write_text(json.dumps(dict(analytic_feature_names=names,folds=models),indent=2),encoding='utf-8')
    (out/'prediction_checkpoint.json').write_text(json.dumps(dict(sha256=predhash,phase='Complete cross-fitted predictions saved before evaluation labels read by this tool'),indent=2),encoding='utf-8')
    reports={}
    for seed in (2,3):
        root=source/'seed2' if seed==2 else replication;frames=[]
        for scene in SCENES:
            path=root/f'{scene}.csv';label_hashes[str(path)]=digest(path);d=pd.read_csv(path);f=pd.read_csv(source/f'dataset/features_{scene}.csv')
            if len(d)!=len(matrices[scene]) or set(d.candidate_id)!=set(range(len(d))):raise ValueError('Incomplete evaluation labels')
            frames.append(d.merge(f,on=['scene','candidate_id'],validate='one_to_one').merge(pred,on=['scene','candidate_id'],validate='one_to_one'))
        report,per,selected=summarize(pd.concat(frames,ignore_index=True),list(SCENES));report['status']='EXPLORATORY_LOPO_PRETRAINED_MLP_SEED'+str(seed)
        for row in report['summary']:
            if row['policy']=='geometry_lr':row['policy']='pretrained_mlp'
        report.pop('primary_supported',None);reports[str(seed)]=report;per.policy=per.policy.replace({'geometry_lr':'pretrained_mlp'});per.to_csv(out/f'per_object_seed{seed}.csv',index=False)
    for path,h in {**frozen,**label_hashes}.items():
        if digest(path)!=h:raise ValueError('Input changed')
    if digest(out/'oof_predictions.csv')!=predhash:raise ValueError('Predictions changed')
    final=dict(status='COMPLETE_EXPLORATORY_LOPO_PRETRAINED_MLP',n_folds=len(models),feature_count=len(next(iter(models.values()))['scaler_mean']),
        seed_reports=reports,label_sha256=label_hashes,prediction_sha256=predhash,conclusion='Exploratory only; no preregistered superiority claim.')
    (out/'analysis.json').write_text(json.dumps(final,indent=2),encoding='utf-8');print(json.dumps(dict(status=final['status'],summary={s:r['summary'] for s,r in reports.items()}),indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--campaign',required=True);p.add_argument('--neural',required=True);p.add_argument('--replication',required=True);p.add_argument('--out',required=True);p.add_argument('--max-iter',type=int,default=300);a=p.parse_args()
    if not 1<=a.max_iter<=3000:p.error('Numerical budget must be1..3000')
    from offline_guard import require_host_optout,check_event
    import os
    require_host_optout(os.environ);sys.addaudithook(check_event);run(a.campaign,a.neural,a.replication,a.out,a.max_iter)
