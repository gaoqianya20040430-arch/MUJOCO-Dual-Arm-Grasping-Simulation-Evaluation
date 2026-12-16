"""Freeze and summarize V2 development replication across seeds 1 and 2.

Prepare before launching any runs. Seeds are repeated initializations within
each object, never additional independent objects for bootstrap inference.
"""
from __future__ import annotations
import argparse
import itertools
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bimanual_grasp.perception.pair_feasibility import priority_ranking_key
from run_pair_feasibility import CONFIG, POOL, SCENES, PROJECT_ROOT, SCENE_DIR, digest
from analyze_pair_feasibility import cluster_ci, exact_mcnemar

SEEDS=(1,2)
POLICIES=('original','pads','reach_gate','combined_gate')


def prepare(out):
    out=Path(out).resolve()
    if out.exists():raise FileExistsError(f'Output must be new: {out}')
    inputs={str(CONFIG):digest(CONFIG)}
    counts={}
    for scene in SCENES:
        p=POOL/f'candidates_{scene}.npz'
        with np.load(p,allow_pickle=False) as z:counts[scene]=min(40,len(z['left_pos_obj']))
        for f in (p,SCENE_DIR/f'{scene}.xml'):inputs[str(f)]=digest(f)
    code=[PROJECT_ROOT/'tools/run_pair_feasibility.py',Path(__file__).resolve(),
          PROJECT_ROOT/'bimanual_grasp/perception/pair_feasibility.py']
    config=dict(phase='FROZEN_V2_DEVELOPMENT_REPLICATION',seeds=list(SEEDS),scenes=list(SCENES),
        policies=list(POLICIES),k=[5,10],candidate_counts=counts,n_trials=sum(counts.values())*len(SEEDS),
        candidate_sha256={s:inputs[str(POOL/f'candidates_{s}.npz')] for s in SCENES},
        inputs_sha256=inputs,code_sha256={str(p):digest(p) for p in code},
        command='python tools/validate_pair_priority.py '+' '.join(sys.argv[1:]),
        generation_command='Reuse original hybrid_soft first min(40,N); no new candidates or replenishment.',
        execution_commands=[f'python tools/run_pair_feasibility.py --seed {s} --priority-gates --out {out / ("seed"+str(s))}' for s in SEEDS],
        rule='V2 unchanged: pass gate first, original candidate_id second. No IK residual ranking.',
        primary='combined_gate minus original macro fixed-budget P@5; P@10 nondecrease.',
        secondary='Pads and reach_gate ablations, per-seed n/N, false rejected successes, observed collision/reach rejection, coverage.',
        inference='Average seed1/2 scores within object first; 5000 paired object-bootstrap draws seed0 over ten objects. Missing slots count as failure.',
        support='Aggregate P@5 difference CI lower bound >0 AND aggregate P@10 difference >=0 AND combined_gate P@5 and P@10 differences >=0 in EACH seed.',
        mcnemar='Same-candidate hard-screen-and-success labels only; raw exact p is descriptive due to object and initialization dependence.',
        checkpoint='Each seed writes all predictions before any execution; execute every candidate including predicted rejects.',
        smoke='First three mug/bowl/hammer candidates for each seed, separate directories; exclude smoke repetitions from all formal counts.',
        interpretation='Previously inspected development objects and historically used development seeds. Frozen-rule replication, NOT blind testing or unseen-object confirmation.',
        unchanged='Same ground scenes, same 0.005rad joint noise, same strict reach preset and stage thresholds as V1; no new dependency/assets.',
        budget='About 2x486 seconds plus smoke, <2h even sequentially. Separate processes may run seeds concurrently; no shared mutable simulator state.',
        no_test='Never run heldout objects or seeds4001-4005. Do not combine exploratory seed3 in primary estimates.',
        next_gate='No model/threshold/ranking changes based on partial replication results. Report inconclusive/negative outcomes without selecting seeds.')
    out.mkdir(parents=True)
    (out/'run_config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    print(f'Frozen {config["n_trials"]} trials: {out}',flush=True)
    return config


def object_values(per,scenes,policy,k):
    """Each object contributes one mean across its repeated seeds."""
    g=per[(per.policy==policy)&(per.k==k)]
    return g.groupby('scene').fixed_precision.mean().reindex(scenes).to_numpy(float)


def summarize(root,out):
    root,out=Path(root).resolve(),Path(out).resolve()
    if out.exists():raise FileExistsError(f'Output must be new: {out}')
    cfg=json.loads((root/'run_config.json').read_text(encoding='utf-8'))
    for p,h in cfg['inputs_sha256'].items():
        if digest(p)!=h:raise ValueError(f'Frozen input changed: {p}')
    for p,h in cfg['code_sha256'].items():
        if digest(p)!=h:raise ValueError(f'Frozen code changed: {p}')
    frames=[];checkpoints={}
    for seed in cfg['seeds']:
        run=root/f'seed{seed}'
        rc=json.loads((run/'run_config.json').read_text(encoding='utf-8'))
        cp=json.loads((run/'prediction_checkpoint.json').read_text(encoding='utf-8'))
        integrity=json.loads((run/'integrity.json').read_text(encoding='utf-8'))
        if rc['seed']!=seed or not rc.get('priority_gates') or rc['policies']!=cfg['policies']:
            raise ValueError('Wrong seed or ranking protocol')
        if rc['inputs_sha256']!=cfg['inputs_sha256']:raise ValueError('Input manifest differs across seeds')
        if digest(run/'predictions.csv')!=cp['sha256']:raise ValueError('Prediction checkpoint changed')
        if not all(integrity[k] for k in ('inputs_unchanged','predictions_unchanged')):raise ValueError('Failed integrity')
        pred=pd.read_csv(run/'predictions.csv')
        tables=[]
        for scene in cfg['scenes']:
            table=pd.read_csv(run/f'{scene}.csv')
            st=pd.read_csv(run/f'{scene}_stage_metrics.csv')
            n=cfg['candidate_counts'][scene]
            if len(table)!=n or set(table.candidate_id)!=set(range(n)) or len(st)!=5*n:
                raise ValueError(f'Incomplete execution: {scene} seed {seed}')
            for i in range(n):
                if st[st.candidate_id==i].stage_idx.tolist()!=[1,2,3,4,5]:raise ValueError('Incomplete stages')
            tables.append(table)
        trials=pd.concat(tables,ignore_index=True)
        if len(pred)!=len(trials) or pred.duplicated(['scene','candidate_id']).any():raise ValueError('Duplicate/missing predictions')
        d=pred.merge(trials,on=['scene','candidate_id'],validate='one_to_one')
        if len(d)!=len(trials):raise ValueError('Mismatched prediction identities')
        d['seed']=seed;frames.append(d);checkpoints[str(seed)]=cp
    d=pd.concat(frames,ignore_index=True)
    if len(d)!=cfg['n_trials']:raise ValueError('Wrong total')
    d['fail_reason']=d.fail_reason.fillna('')
    d['collision']=d.fail_reason.str.contains('collision')
    d['reach_failure']=d.fail_reason.str.match(r'^(unreachable|approach_blocked)')
    d['combined_accept']=d.pad_accept&d.reach_accept&d.path_clear
    rows=[];selected=[]
    for seed,scene in itertools.product(cfg['seeds'],cfg['scenes']):
        records=d[(d.seed==seed)&(d.scene==scene)].to_dict('records')
        for policy in cfg['policies']:
            ordered=sorted(records,key=lambda r:priority_ranking_key(r,policy))
            for k in cfg['k']:
                chosen=ordered[:k];hits=sum(int(r['success']) for r in chosen)
                rows.append(dict(seed=seed,scene=scene,policy=policy,k=k,success=hits,available=len(chosen),fixed_precision=hits/k))
                selected.extend(dict(seed=seed,scene=scene,policy=policy,k=k,rank=j+1,candidate_id=r['candidate_id'],success=int(r['success'])) for j,r in enumerate(chosen))
    per=pd.DataFrame(rows)
    scenes=cfg['scenes'];nobj=len(scenes);nseed=len(cfg['seeds'])
    draws=np.random.default_rng(0).integers(0,nobj,(5000,nobj))
    summaries=[];per_seed=[]
    for policy,k in itertools.product(cfg['policies'],cfg['k']):
        vals=object_values(per,scenes,policy,k);base=object_values(per,scenes,'original',k)
        g=per[(per.policy==policy)&(per.k==k)]
        summaries.append(dict(policy=policy,k=k,success=int(g.success.sum()),fixed_slots=k*nobj*nseed,
            available_slots=int(g.available.sum()),precision=float(vals.mean()),ci95=cluster_ci(vals,draws),
            delta=float((vals-base).mean()),delta_ci95=cluster_ci(vals-base,draws),n_object_clusters=nobj))
        for seed in cfg['seeds']:
            s=g[g.seed==seed];b=per[(per.policy=='original')&(per.k==k)&(per.seed==seed)]
            per_seed.append(dict(seed=seed,policy=policy,k=k,success=int(s.success.sum()),fixed_slots=k*nobj,
                delta=float(s.fixed_precision.mean()-b.fixed_precision.mean())))
    hard=[];success=d.success.to_numpy(bool)
    masks=dict(original=np.ones(len(d),bool),pads=d.pad_accept.to_numpy(bool),reach_gate=d.reach_accept.to_numpy(bool),combined_gate=d.combined_accept.to_numpy(bool))
    for policy,a in masks.items():
        hard.append(dict(policy=policy,accepted=int(a.sum()),n=len(d),retained_success=int((a&success).sum()),
            all_success=int(success.sum()),false_rejected_success=int((~a&success).sum()),
            rejected_collision=int((~a&d.collision).sum()),all_collision=int(d.collision.sum()),
            rejected_reach_failure=int((~a&d.reach_failure).sum()),all_reach_failure=int(d.reach_failure.sum())))
    combined={r['k']:r for r in summaries if r['policy']=='combined_gate'}
    each_seed_ok=all(r['delta']>=-1e-12 for r in per_seed if r['policy']=='combined_gate')
    supported=combined[5]['delta_ci95'][0]>0 and combined[10]['delta']>=0 and each_seed_ok
    report=dict(summary=summaries,per_seed=per_seed,hard_screen=hard,
        raw_descriptive_mcnemar={p:exact_mcnemar(success,success&a) for p,a in masks.items() if p!='original'},
        primary_supported=supported,each_seed_nonnegative=each_seed_ok,
        conclusion='supported_within_development_replication' if supported else 'support_threshold_not_met',
        n_trials=len(d),success=int(success.sum()),n_stage_rows=5*len(d),n_objects=nobj,n_seeds=nseed,
        preview_errors=int(d.preview_error.notna().sum()),
        preview_wall_s=float(d.preview_wall_s.sum()),
        success_by_seed_object=d.groupby(['seed','scene']).success.agg(['sum','count']).reset_index().to_dict('records'),
        checkpoints=checkpoints,
        limitations=['Known development objects and historically used development seeds, not blind/unseen tests.',
            'Seeds averaged within object before inference; ten object clusters, not twenty objects or 656 independent environments.',
            'Same candidate executions are reused by each ranking; effects concern selection only.',
            'Primary is combined_gate, reach_gate remains a secondary ablation even if it performs better.',
            'No wall-clock speedup claim; full-pool preview is additional cost.'])
    out.mkdir(parents=True)
    (out/'run_config.json').write_text(json.dumps(dict(parent_protocol=cfg,parent_config_sha256=digest(root/'run_config.json'),
        candidate_sha256=cfg['candidate_sha256'],analysis_code_sha256=digest(__file__),
        command='python tools/validate_pair_priority.py '+' '.join(sys.argv[1:])),indent=2),encoding='utf-8')
    (out/'analysis.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    d.to_csv(out/'all_trials.csv',index=False);per.to_csv(out/'per_object_seed.csv',index=False)
    pd.DataFrame(selected).to_csv(out/'selections.csv',index=False)
    d[(d.success==1)&~d.combined_accept].to_csv(out/'false_rejected_successes.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,4.8))
    for j,k in enumerate(cfg['k']):
        rs=[r for r in summaries if r['k']==k];y=np.array([r['precision'] for r in rs]);ci=np.array([r['ci95'] for r in rs])
        x=np.arange(len(cfg['policies']))+(j-.5)*.16
        ax.errorbar(x,y,yerr=np.maximum(0,np.vstack([y-ci[:,0],ci[:,1]-y])),fmt='o',capsize=4,label=f'P@{k}')
        for xx,yy,r in zip(x,y,rs):ax.annotate(f"{r['success']}/{r['fixed_slots']}",(xx,yy),xytext=(0,10 if j==0 else -18),textcoords='offset points',ha='center',fontsize=9)
    ax.set(xticks=range(len(cfg['policies'])),xticklabels=cfg['policies'],ylabel='Macro fixed-budget precision',ylim=(-.05,1.1),title='Frozen V2 development replication: seeds 1 and 2\n95% bootstrap over 10 objects; seeds averaged within object')
    ax.legend();fig.tight_layout();fig.savefig(out/'precision_at_k.png',dpi=180);plt.close(fig)
    print(json.dumps({k:report[k] for k in ('summary','per_seed','hard_screen','conclusion')},indent=2))
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True);mode.add_argument('--prepare',action='store_true');mode.add_argument('--summarize',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();prepare(a.out) if a.prepare else summarize(a.summarize,a.out)
