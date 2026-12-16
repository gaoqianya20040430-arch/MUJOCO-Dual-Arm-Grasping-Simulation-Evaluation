"""Matched fixed-pool ranking analysis; writes a new directory, never alters runs."""
from __future__ import annotations
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bimanual_grasp.perception.pair_feasibility import ranking_key
from run_pair_feasibility import POLICIES


def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def cluster_ci(values,draws):
    values=np.asarray(values,float)
    return np.quantile(values[draws].mean(axis=1),[.025,.975]).tolist()


def topk(rows,policy,k):
    return sorted(rows,key=lambda r:ranking_key(r,policy))[:k]


def exact_mcnemar(a,b):
    a,b=np.asarray(a,bool),np.asarray(b,bool)
    ab,ba=int((a&~b).sum()),int((~a&b).sum())
    return dict(n=len(a),a_only=ab,b_only=ba,p=float(binomtest(ba,ab+ba).pvalue) if ab+ba else 1.)


def analyze(run,out):
    run,out=Path(run).resolve(),Path(out).resolve()
    if out.exists():raise FileExistsError(f'Output must be new: {out}')
    cfg=json.loads((run/'run_config.json').read_text(encoding='utf-8'))
    integrity=json.loads((run/'integrity.json').read_text(encoding='utf-8'))
    checkpoint=json.loads((run/'prediction_checkpoint.json').read_text(encoding='utf-8'))
    if digest(run/'predictions.csv')!=checkpoint['sha256']:raise ValueError('Prediction checkpoint mismatch')
    pred=pd.read_csv(run/'predictions.csv')
    scenes=cfg['scenes']
    trials=pd.concat([pd.read_csv(run/f'{s}.csv') for s in scenes],ignore_index=True)
    if pred.duplicated(['scene','candidate_id']).any() or trials.duplicated(['scene','candidate_id']).any():
        raise ValueError('Duplicate candidate identity')
    if len(pred)!=len(trials) or len(pred)!=checkpoint['n']:raise ValueError('Incomplete candidate execution')
    d=pred.merge(trials,on=['scene','candidate_id'],validate='one_to_one')
    if len(d)!=len(pred):raise ValueError('Mismatched identities')
    d['fail_reason']=d.fail_reason.fillna('')
    d['fail_stage']=d.fail_stage.fillna('')
    d['collision']=d.fail_reason.str.contains('collision')
    d['actual_reach_failure']=d.fail_reason.str.match(r'^(unreachable|approach_blocked)')
    d['combined_accept']=d.pad_accept&d.reach_accept&d.path_clear
    masks=dict(original=np.ones(len(d),bool),pads=d.pad_accept.to_numpy(bool),
               reach=d.reach_accept.to_numpy(bool),combined=d.combined_accept.to_numpy(bool))
    success=d.success.to_numpy(bool)
    hard=[]
    for policy,accept in masks.items():
        hard.append(dict(policy=policy,n=len(d),accepted=int(accept.sum()),
            retained_success=int((accept&success).sum()),all_success=int(success.sum()),
            false_rejected_success=int((~accept&success).sum()),
            accepted_failure=int((accept&~success).sum()),rejected_failure=int((~accept&~success).sum()),
            rejected_collision=int((~accept&d.collision).sum()),all_collision=int(d.collision.sum()),
            rejected_reach_failure=int((~accept&d.actual_reach_failure).sum()),
            all_reach_failure=int(d.actual_reach_failure.sum())))
    hard_pairs={a+'__vs__'+b:exact_mcnemar(masks[a]&success,masks[b]&success)
                for a,b in itertools.combinations(POLICIES,2)}
    per_object,selection=[],[]
    for scene in scenes:
        records=d[d.scene==scene].to_dict('records')
        for policy in POLICIES:
            for k in cfg['k']:
                chosen=topk(records,policy,k)
                hits=sum(int(r['success']) for r in chosen)
                per_object.append(dict(scene=scene,policy=policy,k=k,success=hits,available=len(chosen),
                    fixed_denominator=k,fixed_precision=hits/k,
                    available_precision=hits/len(chosen) if chosen else None,any_success=int(hits>0),
                    pool_size=len(records),execution_wall_s=sum(float(r['wall_time_s']) for r in chosen)))
                selection.extend(dict(scene=scene,policy=policy,k=k,rank=j+1,candidate_id=r['candidate_id'],
                    success=int(r['success']),fail_reason=r['fail_reason']) for j,r in enumerate(chosen))
    per=pd.DataFrame(per_object)
    rng=np.random.default_rng(0)
    draws=rng.integers(0,len(scenes),size=(2000,len(scenes)))
    summary=[]
    for policy in POLICIES:
        for k in cfg['k']:
            g=per[(per.policy==policy)&(per.k==k)].set_index('scene').loc[scenes]
            base=per[(per.policy=='original')&(per.k==k)].set_index('scene').loc[scenes]
            v=g.fixed_precision.to_numpy()
            diff=v-base.fixed_precision.to_numpy()
            summary.append(dict(policy=policy,k=k,success=int(g.success.sum()),fixed_slots=k*len(scenes),
                available_slots=int(g.available.sum()),macro_fixed_precision=float(v.mean()),
                object_cluster_ci95=cluster_ci(v,draws),delta_vs_original=float(diff.mean()),
                delta_object_cluster_ci95=cluster_ci(diff,draws),
                objects_with_topk_success=int(g.any_success.sum()),objects=len(scenes),
                selected_execution_wall_s=float(g.execution_wall_s.sum())))
    combined={s['k']:s for s in summary if s['policy']=='combined'}
    support=combined[5]['delta_object_cluster_ci95'][0]>0 and combined[10]['delta_vs_original']>=0
    report=dict(summary=summary,hard_screen=hard,hard_screen_mcnemar=hard_pairs,
        n_trials=len(d),success=int(d.success.sum()),n_objects=len(scenes),
        pool_objects_with_success=int(d.groupby('scene').success.max().sum()),
        n_collision=int(d.collision.sum()),n_reach_failure=int(d.actual_reach_failure.sum()),
        preview_errors=d.preview_error.fillna('').value_counts().to_dict(),
        preview_total_wall_s=float(d.preview_wall_s.sum()),
        actual_failure_breakdown=d[d.success==0].groupby('fail_stage').size().to_dict(),
        conclusion='supported_on_development_only' if support else 'not_supported_on_development_pilot',
        integrity=integrity,
        limitations=['Ten previously inspected development objects; seed3 is a development initialization, not heldout testing.',
          'Shared initialization within object; object bootstrap is primary. Raw same-candidate McNemar is descriptive with dependence limitations.',
          'Hard-screen success retention cannot demonstrate conversion of failed grasps into successful grasps.',
          'Every physical trial is reused across rankings, so this evaluates selection, not changed controller success.',
          'Local IK preview can produce false rejection and can miss physical tracking/closure collisions.',
          'Prediction overhead is additional; no end-to-end wall-clock speedup is asserted.'])
    out.mkdir(parents=True)
    provenance=dict(source_run=str(run),candidate_sha256=cfg['candidate_sha256'],
        command='python tools/analyze_pair_feasibility.py '+' '.join(sys.argv[1:]),
        source_config_sha256=digest(run/'run_config.json'),prediction_sha256=checkpoint['sha256'],
        analysis_code_sha256=digest(__file__),protocol=cfg['preregistration'])
    (out/'run_config.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
    (out/'analysis.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    d.to_csv(out/'all_trials.csv',index=False)
    d[(d.success==1)&~d.combined_accept].to_csv(out/'false_rejected_successes.csv',index=False)
    d[d.collision&d.combined_accept].to_csv(out/'missed_collision_failures.csv',index=False)
    per.to_csv(out/'per_object.csv',index=False)
    pd.DataFrame(selection).to_csv(out/'selections.csv',index=False)
    pd.DataFrame(hard).to_csv(out/'hard_screen.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,4.8))
    for j,k in enumerate(cfg['k']):
        rows=[r for r in summary if r['k']==k]
        y=np.array([r['macro_fixed_precision'] for r in rows]);ci=np.array([r['object_cluster_ci95'] for r in rows])
        x=np.arange(len(POLICIES))+(j-.5)*.16
        ax.errorbar(x,y,yerr=np.maximum(0,np.vstack([y-ci[:,0],ci[:,1]-y])),fmt='o',capsize=4,label=f'P@{k}')
        for xx,yy,r in zip(x,y,rows):
            ax.annotate(f"{r['success']}/{r['fixed_slots']}",(xx,yy),xytext=(0,10 if j==0 else -18),textcoords='offset points',ha='center',fontsize=9)
    ax.set(xticks=range(len(POLICIES)),xticklabels=POLICIES,ylabel='Macro fixed-budget precision',ylim=(-.04,1.08),
           title='Development pilot: 10 objects, seed 3\n95% object-cluster bootstrap CI; empty slots count as failure')
    ax.legend();fig.tight_layout();fig.savefig(out/'precision_at_k.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4.5))
    for j,policy in enumerate(('original','combined')):
        g=per[(per.policy==policy)&(per.k==5)].set_index('scene').loc[scenes]
        ax.bar(np.arange(len(scenes))+(j-.5)*.36,g.success,width=.36,label=policy)
    ax.set(xticks=range(len(scenes)),xticklabels=[s.removeprefix('scene_gso_') for s in scenes],
           ylabel='Successful selections out of budget 5',ylim=(0,5.8),title='P@5 paired by development object')
    ax.tick_params(axis='x',rotation=30);ax.legend();fig.tight_layout();fig.savefig(out/'per_object_top5.png',dpi=180);plt.close(fig)
    print(json.dumps({k:report[k] for k in ('summary','hard_screen','conclusion')},indent=2))
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True);p.add_argument('--out',required=True)
    a=p.parse_args();analyze(a.run,a.out)
