"""Read-only completeness checkpoint and same-development comparison figure."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

def run(out):
    import numpy as np
    import pandas as pd
    from bimanual_grasp.config import PROJECT_ROOT
    from run_pair_feasibility import digest,SCENES
    from analyze_pair_feasibility import cluster_ci
    out=Path(out).resolve()
    if out.exists():raise FileExistsError('Output must be new')
    base=PROJECT_ROOT/'results';campaign=base/'tabletop_sensing_v1_campaign';rep=base/'tabletop_seed3_v1/formal';neural=base/'tabletop_pretrained_v2'
    sources=[campaign/'analysis/analysis.json',base/'tabletop_geometry_head_v1/analysis.json',rep/'analysis.json',base/'tabletop_pretrained_v2_analysis/analysis.json',base/'tabletop_pretrained_mlp_v2/analysis.json']
    for root in (campaign,rep):
        if json.loads((root/'progress.json').read_text())['phase']!='COMPLETE':raise ValueError('Incomplete physical campaign')
    cp=json.loads((campaign/'run_config.json').read_text())
    for path,h in {**cp['inputs_sha256'],**cp['code_sha256']}.items():
        if digest(path)!=h:raise ValueError('Frozen source mismatch: '+path)
    frames=[];stages=0
    for seed in (1,2,3):
        root=campaign/f'seed{seed}' if seed<3 else rep;rc=json.loads((root/'run_config.json').read_text());integrity=json.loads((root/'integrity.json').read_text())
        if not integrity['complete'] or integrity['n_trials']!=646:raise ValueError('Incomplete seed')
        for scene in SCENES:
            candidate=campaign/f'dataset/candidates_{scene}.npz'
            if digest(candidate)!=rc['candidate_sha256'][scene]:raise ValueError('Candidate changed')
            d=pd.read_csv(root/f'{scene}.csv');s=pd.read_csv(root/f'{scene}_stage_metrics.csv')
            if d.candidate_id.tolist()!=list(range(len(d))) or len(s)!=5*len(d):raise ValueError('Trial identity/stages invalid')
            for i in range(len(d)):
                if s[s.candidate_id==i].stage_idx.tolist()!=[1,2,3,4,5]:raise ValueError('Skipped stage packet')
            d['seed']=seed;frames.append(d);stages+=len(s)
    physical=pd.concat(frames,ignore_index=True)
    if physical.duplicated(['seed','scene','candidate_id']).any() or len(physical)!=1938:raise ValueError('Invalid trials')
    for head in (base/'tabletop_geometry_head_v1',base/'tabletop_pretrained_mlp_v2'):
        a=json.loads((head/'analysis.json').read_text());m=json.loads((head/'models.json').read_text())
        if digest(head/'oof_predictions.csv')!=a['prediction_sha256']:raise ValueError('Model predictions changed')
        if set(m['folds'])!=set(SCENES):raise ValueError('Fold missing')
        for scene,fold in m['folds'].items():
            if set(fold['training_objects'])!=set(SCENES)-{scene}:raise ValueError('Object leakage')
    nm=json.loads((neural/'manifest.json').read_text());nc=json.loads((neural/'run_config.json').read_text())
    if sum(r['n_candidates'] for r in nm['records'])!=646:raise ValueError('Missing neural scores')
    for path,h in nc['inputs_sha256'].items():
        if digest(path)!=h:raise ValueError('Neural provenance changed')
    for r in nm['records']:
        if digest(neural/f'scores_{r["scene"]}.npz')!=r['scores_sha256']:raise ValueError('Neural score changed')
    # Verify preserved source snapshots for the failed/earlier implementation.
    old=json.loads((base/'tabletop_pretrained_mlp_v1/run_config.json').read_text())['inputs_sha256']
    oldcode=PROJECT_ROOT/'tools/learn_pretrained_tabletop_head.py'
    if digest(oldcode.with_name('learn_pretrained_tabletop_head_v1_snapshot.py'))!=old[str(oldcode)]:raise ValueError('v1 model code snapshot mismatch')
    failed=json.loads((base/'tabletop_pretrained_v1_smoke/run_config.json').read_text())['inputs_sha256']
    oldcode=PROJECT_ROOT/'tools/score_tabletop_pretrained.py'
    if digest(oldcode.with_name('score_tabletop_pretrained_v1_failed.py'))!=failed[str(oldcode)]:raise ValueError('Failed scorer snapshot mismatch')
    split=json.loads((PROJECT_ROOT/'config/object_split.json').read_text())
    if split['test_execution_allowed'] or split['test_objects']:raise ValueError('Unexpected test scope')
    rows=[]
    for seed in (2,3):
        d=pd.read_csv(campaign/'analysis/per_object_seed.csv') if seed==2 else pd.read_csv(rep/'per_object.csv')
        if seed==2:d=d[d.seed==2]
        for policy in ('raw','support'):
            for r in d[d.policy==policy].to_dict('records'):rows.append(dict(scene=r['scene'],seed=seed,policy=policy,k=r['k'],success=r['success'],precision=r['precision']))
        lr=json.loads((base/'tabletop_geometry_head_v1/analysis.json' if seed==2 else rep/'analysis.json').read_text())
        # Per-object data needed for object clusters.
        d=pd.read_csv(base/'tabletop_geometry_head_v1/per_object.csv') if seed==2 else pd.read_csv(rep/'per_object.csv')
        for r in d[d.policy=='geometry_lr'].to_dict('records'):rows.append(dict(scene=r['scene'],seed=seed,policy='pca_lr',k=r['k'],success=r['success'],precision=r['precision']))
        d=pd.read_csv(base/'tabletop_pretrained_v2_analysis/per_object_seed.csv');d=d[(d.seed==seed)&(d.policy=='pretrained_min')]
        rows.extend(dict(scene=r['scene'],seed=seed,policy=r['policy'],k=r['k'],success=r['success'],precision=r['precision']) for r in d.to_dict('records'))
        d=pd.read_csv(base/f'tabletop_pretrained_mlp_v2/per_object_seed{seed}.csv');d=d[d.policy=='pretrained_mlp']
        rows.extend(dict(scene=r['scene'],seed=seed,policy=r['policy'],k=r['k'],success=r['success'],precision=r['precision']) for r in d.to_dict('records'))
    per=pd.DataFrame(rows);draws=np.random.default_rng(0).integers(0,10,(5000,10));summary=[]
    policies=('raw','support','pca_lr','pretrained_min','pretrained_mlp')
    for policy in policies:
        for k in (5,10,40):
            g=per[(per.policy==policy)&(per.k==k)];b=per[(per.policy=='raw')&(per.k==k)]
            v=g.groupby('scene').precision.mean().reindex(SCENES).to_numpy();bv=b.groupby('scene').precision.mean().reindex(SCENES).to_numpy()
            summary.append(dict(policy=policy,k=k,success=int(g.success.sum()),fixed_slots=k*20,precision=float(v.mean()),delta=float((v-bv).mean()),delta_ci95=cluster_ci(v-bv,draws)))
    models=json.loads((base/'tabletop_pretrained_mlp_v2/models.json').read_text())['folds']
    shortlist=json.loads((base/'gso_shortlist_v1/shortlist.json').read_text())
    if len(shortlist['new_shortlist'])!=70 or len({r['name'] for r in shortlist['new_shortlist']})!=70:raise ValueError('Invalid shortlist')
    report=dict(status='COMPLETE_WORKFLOW_CHECKPOINT',n_formal_trials=len(physical),n_stage_rows=stages,success=int(physical.success.sum()),
        unique_candidates=646,development_seeds=[1,2,3],objects=10,objects_with_success=int((physical.groupby('scene').success.sum()>0).sum()),
        same_seed2_3_summary=summary,neural_candidates=646,neural_single_grasp_scores=1292,frozen_encoder_dim=512,
        model_v2_unconverged_folds=[s for s,m in models.items() if m['warnings']],
        tests=dict(passed=61,evidence='Successful exits observed in this session; this checkpoint does not rerun tests.'),
        m2='Draft only.70 new metadata selections not downloaded/qualified/split; M6 untouched.',
        caveat='Model designs reuse known development data; figure is descriptive comparison, not model selection on an untouched benchmark.')
    out.mkdir(parents=True);(out/'run_config.json').write_text(json.dumps(dict(command='python tools/finalize_tabletop_campaign.py --out '+str(out),phase='READ_ONLY_COMPLETENESS_CHECKPOINT',
        source_sha256={str(p):digest(p) for p in sources},code_sha256=digest(__file__),candidate_generation_command=cp['command'],candidate_sha256={r['scene']:r['candidate_sha256'] for r in nm['records']}),indent=2),encoding='utf-8')
    (out/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8');pd.DataFrame(summary).to_csv(out/'comparison.csv',index=False);per.to_csv(out/'per_object_seed.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4.8))
    for ax,k in zip(axes,(5,10)):
        entries=[r for r in summary if r['k']==k];values=[r['precision'] for r in entries]
        bars=ax.bar(range(5),values,color=['#547da6','#b88b4a','#679b86','#9871a0','#bb6262'])
        for bar,r in zip(bars,entries):ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+.008,f"{r['success']}/{r['fixed_slots']}",ha='center',fontsize=9)
        ax.set(xticks=range(5),xticklabels=['raw','support','PCA+LR','frozen min','frozen+MLP'],ylim=(0,.5),ylabel=f'Fixed-budget P@{k}');ax.tick_params(axis='x',rotation=28)
    fig.suptitle('Known development seeds2/3; same fixed pool\nExploratory comparison, not heldout validation');fig.tight_layout();fig.savefig(out/'method_comparison.png',dpi=180);plt.close(fig)
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True);a=p.parse_args();run(a.out)
