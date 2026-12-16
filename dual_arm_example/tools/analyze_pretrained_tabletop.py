"""Exploratory fixed pretrained ranking on known development seed labels."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def run(source,scores,replication,out):
    import numpy as np
    import pandas as pd
    from analyze_pair_feasibility import cluster_ci
    from analyze_tabletop_sensing import selected_records
    from run_pair_feasibility import SCENES
    source,scores,replication,out=map(lambda p:Path(p).resolve(),(source,scores,replication,out))
    if out.exists():raise FileExistsError('Output must be new')
    sp=json.loads((scores/'run_config.json').read_text());manifest=json.loads((scores/'manifest.json').read_text())
    if sp['phase']!='FROZEN_PRETRAINED_DISCRIMINATOR_FEATURES' or manifest['status']!='COMPLETE_FROZEN_PRETRAINED_FEATURES':raise ValueError('Formal frozen scores required')
    if set(sp['scenes'])!=set(SCENES) or Path(sp['source_campaign']).resolve()!=source:raise ValueError('Source/scope mismatch')
    if json.loads((replication/'integrity.json').read_text())['complete'] is not True:raise ValueError('Seed3 incomplete')
    frozen={str(p):digest(p) for p in [source/'run_config.json',scores/'run_config.json',scores/'manifest.json',replication/'run_config.json',Path(__file__).resolve()]}
    predictions=[]
    for r in manifest['records']:
        scene=r['scene'];path=scores/f'scores_{scene}.npz';candidate=source/f'dataset/candidates_{scene}.npz'
        if digest(path)!=r['scores_sha256'] or digest(candidate)!=r['candidate_sha256']:raise ValueError('Frozen score/candidate changed')
        frozen[str(path)]=digest(path);frozen[str(candidate)]=digest(candidate)
        with np.load(path,allow_pickle=False) as z:
            n=r['n_candidates']
            if z['candidate_id'].tolist()!=list(range(n)):raise ValueError('Identity mismatch')
            predictions.extend(dict(scene=scene,candidate_id=i,probability=float(p)) for i,p in enumerate(z['pair_confidence']))
    out.mkdir(parents=True)
    protocol=dict(phase='EXPLORATORY_PRETRAINED_MIN_SCORE_DEVELOPMENT_EVALUATION',inputs_sha256=frozen,command='python tools/analyze_pretrained_tabletop.py '+' '.join(sys.argv[1:]),
        source_score_protocol=sp,selection='Descending minimum of pretrained left/right single scores; tie original candidate ID, no rejection or fitting.',
        metrics='Fixed-budget P@5/10/40, average seeds within each of10 objects, object-bootstrap5000 seed0; seed-specific summaries.',
        caveat='Designed after PCA head failed on development labels. These known objects/initializations are exploratory reused data, no new heldout or M6 claims; pretrained object training overlap unknown.')
    (out/'run_config.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    pred=pd.DataFrame(predictions);pred.to_csv(out/'frozen_predictions.csv',index=False)
    predhash=digest(out/'frozen_predictions.csv');(out/'prediction_checkpoint.json').write_text(json.dumps(dict(sha256=predhash,phase='Before this analyzer reads outcome values'),indent=2),encoding='utf-8')
    frames=[];label_hashes={}
    for seed in (1,2,3):
        root=source/f'seed{seed}' if seed<3 else replication
        for scene in SCENES:
            path=root/f'{scene}.csv';label_hashes[str(path)]=digest(path);d=pd.read_csv(path);fpath=source/f'dataset/features_{scene}.csv';f=pd.read_csv(fpath);frozen[str(fpath)]=digest(fpath)
            if len(d)!=len(pred[pred.scene==scene]) or set(d.candidate_id)!=set(range(len(d))):raise ValueError('Incomplete labels')
            d=d.merge(f,on=['scene','candidate_id'],validate='one_to_one').merge(pred,on=['scene','candidate_id'],validate='one_to_one');d['seed']=seed;frames.append(d)
    all_data=pd.concat(frames,ignore_index=True);per=[];chosen_rows=[]
    for (seed,scene),g in all_data.groupby(['seed','scene'],sort=False):
        records=g.to_dict('records')
        for policy in ('raw','support','pretrained_min'):
            for k in (5,10,40):
                chosen=sorted(records,key=lambda r:(-r['probability'],r['candidate_id']))[:k] if policy=='pretrained_min' else selected_records(records,policy,k)
                hits=sum(int(r['success']) for r in chosen);per.append(dict(scene=scene,seed=int(seed),policy=policy,k=k,success=hits,available=len(chosen),precision=hits/k))
                chosen_rows.extend(dict(scene=scene,seed=int(seed),policy=policy,k=k,rank=i+1,candidate_id=r['candidate_id'],probability=r['probability'],success=int(r['success'])) for i,r in enumerate(chosen))
    per=pd.DataFrame(per);draws=np.random.default_rng(0).integers(0,len(SCENES),(5000,len(SCENES)));summary=[];byseed=[]
    for policy in ('raw','support','pretrained_min'):
        for k in (5,10,40):
            g=per[(per.policy==policy)&(per.k==k)];b=per[(per.policy=='raw')&(per.k==k)]
            v=g.groupby('scene').precision.mean().reindex(SCENES).to_numpy();base=b.groupby('scene').precision.mean().reindex(SCENES).to_numpy();delta=v-base
            summary.append(dict(policy=policy,k=k,success=int(g.success.sum()),fixed_slots=k*len(SCENES)*3,precision=float(v.mean()),ci95=cluster_ci(v,draws),delta=float(delta.mean()),delta_ci95=cluster_ci(delta,draws)))
            for seed in (1,2,3):
                s=g[g.seed==seed];raw=b[b.seed==seed];diff=s.set_index('scene').loc[list(SCENES)].precision.to_numpy()-raw.set_index('scene').loc[list(SCENES)].precision.to_numpy()
                byseed.append(dict(policy=policy,k=k,seed=seed,success=int(s.success.sum()),fixed_slots=k*len(SCENES),delta=float(diff.mean()),delta_ci95=cluster_ci(diff,draws)))
    for path,h in {**frozen,**label_hashes}.items():
        if digest(path)!=h:raise ValueError('Input changed')
    if digest(out/'frozen_predictions.csv')!=predhash:raise ValueError('Predictions changed')
    report=dict(status='COMPLETE_EXPLORATORY_PRETRAINED_EVALUATION',n_trials=len(all_data),summary=summary,per_seed=byseed,
        conclusion='Exploratory development comparison only, no preregistered confirmatory success claim.',label_sha256=label_hashes,prediction_sha256=predhash)
    (out/'analysis.json').write_text(json.dumps(report,indent=2),encoding='utf-8');per.to_csv(out/'per_object_seed.csv',index=False);pd.DataFrame(chosen_rows).to_csv(out/'selections.csv',index=False)
    print(json.dumps(dict(summary=summary,per_seed=byseed),indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--campaign',required=True);p.add_argument('--scores',required=True);p.add_argument('--replication',required=True);p.add_argument('--out',required=True);a=p.parse_args();run(a.campaign,a.scores,a.replication,a.out)
