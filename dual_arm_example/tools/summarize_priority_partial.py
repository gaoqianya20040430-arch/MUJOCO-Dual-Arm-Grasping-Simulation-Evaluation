"""Report one completed seed after external approval blocks a batch member.

Never calls the blocked runner. The two-seed primary result stays unavailable.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bimanual_grasp.perception.pair_feasibility import priority_ranking_key
from analyze_pair_feasibility import cluster_ci
from run_pair_feasibility import digest


def analyze(root,out,seed):
    root,out=Path(root).resolve(),Path(out).resolve()
    if out.exists():raise FileExistsError(f'Output must be new: {out}')
    frozen=json.loads((root/'run_config.json').read_text(encoding='utf-8'))
    if seed not in frozen['seeds']:raise ValueError('Seed outside frozen development protocol')
    if any((root/f'seed{s}'/'integrity.json').exists() for s in frozen['seeds'] if s!=seed):
        raise ValueError('Another seed is complete: use full frozen summarizer, do not select a favorable subset')
    run=root/f'seed{seed}'
    cfg=json.loads((run/'run_config.json').read_text(encoding='utf-8'))
    integrity=json.loads((run/'integrity.json').read_text(encoding='utf-8'))
    cp=json.loads((run/'prediction_checkpoint.json').read_text(encoding='utf-8'))
    for p,h in frozen['inputs_sha256'].items():
        if digest(p)!=h:raise ValueError(f'Input changed: {p}')
    for p,h in frozen['code_sha256'].items():
        if digest(p)!=h:raise ValueError(f'Frozen rule/code changed: {p}')
    if cfg['seed']!=seed or not cfg.get('priority_gates'):raise ValueError('Wrong protocol')
    if cfg['inputs_sha256']!=frozen['inputs_sha256']:raise ValueError('Candidate/config mismatch')
    if digest(run/'predictions.csv')!=cp['sha256']:raise ValueError('Predictions changed')
    if not integrity['inputs_unchanged'] or not integrity['predictions_unchanged']:raise ValueError('Incomplete integrity')
    pred=pd.read_csv(run/'predictions.csv');tables=[]
    for scene in frozen['scenes']:
        d=pd.read_csv(run/f'{scene}.csv');st=pd.read_csv(run/f'{scene}_stage_metrics.csv')
        n=frozen['candidate_counts'][scene]
        if len(d)!=n or len(st)!=n*5 or set(d.candidate_id)!=set(range(n)):raise ValueError('Incomplete execution')
        for i in range(n):
            if st[st.candidate_id==i].stage_idx.tolist()!=[1,2,3,4,5]:raise ValueError('Wrong stage rows')
        tables.append(d)
    trials=pd.concat(tables,ignore_index=True)
    if pred.duplicated(['scene','candidate_id']).any() or len(pred)!=len(trials):raise ValueError('Missing/duplicate predictions')
    d=pred.merge(trials,on=['scene','candidate_id'],validate='one_to_one')
    if len(d)!=len(trials):raise ValueError('Identity mismatch')
    rows=[];selected=[]
    for scene in frozen['scenes']:
        records=d[d.scene==scene].to_dict('records')
        for policy in frozen['policies']:
            ordered=sorted(records,key=lambda r:priority_ranking_key(r,policy))
            for k in frozen['k']:
                chosen=ordered[:k];hits=sum(int(r['success']) for r in chosen)
                rows.append(dict(scene=scene,seed=seed,policy=policy,k=k,success=hits,available=len(chosen),fixed_precision=hits/k))
                selected.extend(dict(scene=scene,seed=seed,policy=policy,k=k,rank=j+1,candidate_id=r['candidate_id'],success=int(r['success'])) for j,r in enumerate(chosen))
    per=pd.DataFrame(rows);scenes=frozen['scenes'];nobj=len(scenes)
    draws=np.random.default_rng(0).integers(0,nobj,(5000,nobj));summary=[]
    for policy in frozen['policies']:
        for k in frozen['k']:
            g=per[(per.policy==policy)&(per.k==k)].set_index('scene').loc[scenes]
            b=per[(per.policy=='original')&(per.k==k)].set_index('scene').loc[scenes]
            vals=g.fixed_precision.to_numpy();diff=vals-b.fixed_precision.to_numpy()
            summary.append(dict(policy=policy,k=k,success=int(g.success.sum()),fixed_slots=k*nobj,
                available_slots=int(g.available.sum()),precision=float(vals.mean()),ci95=cluster_ci(vals,draws),
                delta=float(diff.mean()),delta_ci95=cluster_ci(diff,draws)))
    d['collision']=d.fail_reason.fillna('').str.contains('collision')
    accept=d.pad_accept&d.reach_accept&d.path_clear
    report=dict(status='INCOMPLETE_TWO_SEED_REPLICATION',completed_seed=seed,
        missing_seeds=[s for s in frozen['seeds'] if s!=seed],primary_two_seed_result=None,
        blocked_reason='Automatic approval review blocked the missing batch member due to external telemetry to an unverified Visual Studio endpoint with unknown payload. No blocked run retried.',
        n_trials=len(d),n_stage_rows=len(d)*5,success=int(d.success.sum()),n_object_clusters=nobj,
        summary=summary,hard_combined=dict(accepted=int(accept.sum()),retained_success=int((accept&(d.success==1)).sum()),
            all_success=int(d.success.sum()),false_rejected_success=int((~accept&(d.success==1)).sum()),
            rejected_collision=int((~accept&d.collision).sum()),all_collision=int(d.collision.sum())),
        caveats=['Single completed development initialization only. Do not infer two-seed robustness.',
          'Object-cluster intervals describe the available seed, not the pre-registered pooled primary.',
          'Missing seed is not imputed and is not counted as failure. Smoke repetitions are excluded.',
          'All objects and seeds are development data; no heldout evaluation.'])
    out.mkdir(parents=True)
    (out/'run_config.json').write_text(json.dumps(dict(parent_protocol=frozen,parent_config_sha256=digest(root/'run_config.json'),
        candidate_sha256=frozen['candidate_sha256'],prediction_sha256=cp['sha256'],
        command='python tools/summarize_priority_partial.py '+' '.join(sys.argv[1:]),
        phase='PARTIAL_REPORT_AFTER_AUTO_REVIEW_BLOCK',code_sha256=digest(__file__)),indent=2),encoding='utf-8')
    (out/'analysis.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    d.to_csv(out/'all_trials.csv',index=False);per.to_csv(out/'per_object.csv',index=False)
    pd.DataFrame(selected).to_csv(out/'selections.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,4.8))
    for j,k in enumerate(frozen['k']):
        rs=[r for r in summary if r['k']==k];y=np.array([r['precision'] for r in rs]);ci=np.array([r['ci95'] for r in rs]);x=np.arange(len(rs))+(j-.5)*.16
        ax.errorbar(x,y,yerr=np.maximum(0,np.vstack([y-ci[:,0],ci[:,1]-y])),fmt='o',capsize=4,label=f'P@{k}')
        for xx,yy,r in zip(x,y,rs):ax.annotate(f"{r['success']}/{r['fixed_slots']}",(xx,yy),xytext=(0,10 if j==0 else -18),textcoords='offset points',ha='center',fontsize=9)
    ax.set(xticks=range(len(frozen['policies'])),xticklabels=frozen['policies'],ylabel='Macro fixed-budget precision',ylim=(-.05,1.1),title=f'PARTIAL development replication: seed {seed} only\nSeed 2 blocked; pooled two-seed result unavailable')
    ax.legend();fig.tight_layout();fig.savefig(out/'partial_precision_at_k.png',dpi=180);plt.close(fig)
    print(json.dumps({k:report[k] for k in ('status','summary','hard_combined')},indent=2))
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True);p.add_argument('--out',required=True);p.add_argument('--seed',type=int,choices=(1,2),required=True)
    a=p.parse_args();analyze(a.root,a.out,a.seed)
