"""New tabletop baseline statistics; ground results are never pooled here."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from run_pair_feasibility import digest,POOL
from bimanual_grasp.perception.pair_feasibility import priority_ranking_key
from analyze_pair_feasibility import cluster_ci,exact_mcnemar


def ratio_cluster_ci(success,counts,draws):
    success,counts=np.asarray(success,float),np.asarray(counts,float)
    numerator=success[draws].sum(1);denominator=counts[draws].sum(1)
    values=np.divide(numerator,denominator,out=np.full(len(draws),np.nan),where=denominator>0)
    return np.nanquantile(values,[.025,.975]).tolist()


def analyze(run,out):
    run,out=Path(run).resolve(),Path(out).resolve()
    if out.exists():raise FileExistsError(f'Output must be new: {out}')
    cfg=json.loads((run/'run_config.json').read_text(encoding='utf-8'))
    cp=json.loads((run/'prediction_checkpoint.json').read_text(encoding='utf-8'))
    integrity=json.loads((run/'integrity.json').read_text(encoding='utf-8'))
    if cfg['environment']['support']!='tabletop':raise ValueError('Not a tabletop run')
    if not all(integrity[k] for k in ('inputs_unchanged','predictions_unchanged','code_unchanged')):raise ValueError('Incomplete integrity')
    for section in ('inputs_sha256','code_sha256'):
        for path,h in cfg[section].items():
            if digest(path)!=h:raise ValueError(f'Frozen source changed: {path}')
    if digest(run/'predictions.csv')!=cp['sha256']:raise ValueError('Prediction checkpoint mismatch')
    pred=pd.read_csv(run/'predictions.csv');tables=[];stage_tables=[]
    for scene in cfg['scenes']:
        d=pd.read_csv(run/f'{scene}.csv');st=pd.read_csv(run/f'{scene}_stage_metrics.csv')
        with np.load(POOL/f'candidates_{scene}.npz',allow_pickle=False) as z:
            n=min(cfg['limit'],len(z['left_pos_obj']))
            if len(d)!=n or set(d.candidate_id)!=set(range(n)) or len(st)!=5*n:raise ValueError('Incomplete execution')
            for side in ('left','right'):
                if n:np.testing.assert_allclose(d.sort_values('candidate_id')[[f'{side}_{a}_obj' for a in 'xyz']],z[f'{side}_pos_obj'][:n],atol=1e-12)
        for i in range(n):
            if st[st.candidate_id==i].stage_idx.tolist()!=[1,2,3,4,5]:raise ValueError('Incomplete stage sequence')
        tables.append(d);stage_tables.append(st)
    trials=pd.concat(tables,ignore_index=True);stages=pd.concat(stage_tables,ignore_index=True)
    if len(pred)!=len(trials) or pred.duplicated(['scene','candidate_id']).any():raise ValueError('Missing/duplicate predictions')
    d=pred.merge(trials,on=['scene','candidate_id'],validate='one_to_one')
    if len(d)!=len(trials):raise ValueError('Candidate identity mismatch')
    d['fail_reason']=d.fail_reason.fillna('');d['fail_stage']=d.fail_stage.fillna('')
    close=stages[stages.stage_idx==3][['scene','candidate_id','stage_ok']].rename(columns={'stage_ok':'entered_lift'})
    d=d.merge(close,on=['scene','candidate_id'],validate='one_to_one')
    d['drop']=d.fail_stage.isin(['Stage4_lift','Stage5_hold'])&d.fail_reason.str.match(r'^(dropped|lost_contact)')
    d['collision']=d.fail_reason.str.contains('collision');d['table_collision']=d.fail_reason.str.contains('work_table')
    d['combined_accept']=d.pad_accept&d.reach_accept&d.path_clear
    scenes=cfg['scenes'];policies=cfg['policies'];per_object=[];selections=[];counts=[]
    for scene in scenes:
        g=d[d.scene==scene];counts.append(dict(scene=scene,n=len(g),success=int(g.success.sum()),
            entered_lift=int(g.entered_lift.sum()),dropped=int(g['drop'].sum()),collision=int(g.collision.sum()),table_collision=int(g.table_collision.sum())))
        records=g.to_dict('records')
        for policy in policies:
            ordered=sorted(records,key=lambda r:priority_ranking_key(r,policy))
            for k in cfg['k']:
                selected=ordered[:k];hits=sum(int(r['success']) for r in selected)
                per_object.append(dict(scene=scene,policy=policy,k=k,success=hits,available=len(selected),fixed_precision=hits/k))
                selections.extend(dict(scene=scene,policy=policy,k=k,rank=j+1,candidate_id=r['candidate_id'],success=int(r['success'])) for j,r in enumerate(selected))
    per=pd.DataFrame(per_object);nobj=len(scenes)
    draws=np.random.default_rng(0).integers(0,nobj,(5000,nobj));summary=[]
    for policy in policies:
        for k in cfg['k']:
            g=per[(per.policy==policy)&(per.k==k)].set_index('scene').loc[scenes]
            b=per[(per.policy=='original')&(per.k==k)].set_index('scene').loc[scenes]
            v=g.fixed_precision.to_numpy();diff=v-b.fixed_precision.to_numpy()
            summary.append(dict(policy=policy,k=k,success=int(g.success.sum()),fixed_slots=k*nobj,available_slots=int(g.available.sum()),
                precision=float(v.mean()),ci95=cluster_ci(v,draws),delta=float(diff.mean()),delta_ci95=cluster_ci(diff,draws)))
    hard=[];success=d.success.to_numpy(bool)
    masks=dict(original=np.ones(len(d),bool),pads=d.pad_accept.to_numpy(bool),reach_gate=d.reach_accept.to_numpy(bool),combined_gate=d.combined_accept.to_numpy(bool))
    for policy,a in masks.items():
        hard.append(dict(policy=policy,n=len(d),accepted=int(a.sum()),retained_success=int((a&success).sum()),
            all_success=int(success.sum()),false_rejected_success=int((~a&success).sum()),
            rejected_collision=int((~a&d.collision).sum()),all_collision=int(d.collision.sum())))
    combined={r['k']:r for r in summary if r['policy']=='combined_gate'}
    support=combined[5]['delta_ci95'][0]>0 and combined[10]['delta']>=0
    c=pd.DataFrame(counts)
    report=dict(environment=cfg['environment'],seed=cfg['seed'],n_objects=nobj,n_trials=len(d),success=int(d.success.sum()),
        physical_success_ci95=ratio_cluster_ci(c.success,c.n,draws),objects_with_candidates=int((c.n>0).sum()),
        objects_with_success=int((c.success>0).sum()),entered_lift=int(d.entered_lift.sum()),dropped=int(d['drop'].sum()),
        collision=int(d.collision.sum()),table_collision=int(d.table_collision.sum()),per_object=counts,
        summary=summary,hard_screen=hard,descriptive_mcnemar={p:exact_mcnemar(success,success&a) for p,a in masks.items() if p!='original'},
        failure_stages=d[d.success==0].groupby('fail_stage').size().to_dict(),
        failure_reasons=d[d.success==0].fail_reason.str.split(':').str[0].value_counts().to_dict(),
        gate_support=support,gate_conclusion='supported_on_tabletop_development_pilot' if support else 'support_threshold_not_met',
        baseline_status='COMPLETE_TRANSFER_BASELINE',n_stage_rows=len(stages),preview_error_count=int(d.preview_error.notna().sum()),
        preview_wall_s=float(d.preview_wall_s.sum()),
        limitations=['Ten seen development objects, one shared seed1 initialization per object; not the full M2 benchmark.',
            'Object-frame candidates transferred from ground; no fresh tabletop perception or learned geometry training.',
            'Ground and tabletop results are not pooled. Environment changes do not demonstrate method improvement.',
            'Bootstrap over objects; candidate trials are not independent environment replications.',
            'Python audit guard is not OS-level native network isolation.'])
    out.mkdir(parents=True)
    (out/'run_config.json').write_text(json.dumps(dict(source_run=str(run),source_config_sha256=digest(run/'run_config.json'),
        candidate_sha256=cfg['candidate_sha256'],geometry_sha256=cfg['geometry_sha256'],
        command='python tools/analyze_tabletop_baseline.py '+' '.join(sys.argv[1:]),code_sha256=digest(__file__),protocol=cfg['preregistration']),indent=2),encoding='utf-8')
    (out/'analysis.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    d.to_csv(out/'all_trials.csv',index=False);per.to_csv(out/'per_object_topk.csv',index=False)
    c.to_csv(out/'object_outcomes.csv',index=False);pd.DataFrame(selections).to_csv(out/'selections.csv',index=False)
    d[(d.success==1)&~d.combined_accept].to_csv(out/'false_rejected_successes.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,4.7))
    for j,k in enumerate(cfg['k']):
        rs=[r for r in summary if r['k']==k];y=np.array([r['precision'] for r in rs]);ci=np.array([r['ci95'] for r in rs]);x=np.arange(len(rs))+(j-.5)*.16
        ax.errorbar(x,y,yerr=np.maximum(0,np.vstack([y-ci[:,0],ci[:,1]-y])),fmt='o',capsize=4,label=f'P@{k}')
        for xx,yy,r in zip(x,y,rs):ax.annotate(f"{r['success']}/{r['fixed_slots']}",(xx,yy),xytext=(0,10 if j==0 else -18),textcoords='offset points',ha='center',fontsize=9)
    ax.set(xticks=range(len(policies)),xticklabels=policies,ylabel='Macro fixed-budget precision',ylim=(-.05,1.1),title='Tabletop candidate-transfer baseline: development seed1\n95% object-cluster bootstrap; ground results excluded')
    ax.legend();fig.tight_layout();fig.savefig(out/'precision_at_k.png',dpi=180);plt.close(fig)
    print(json.dumps({k:report[k] for k in ('n_trials','success','physical_success_ci95','objects_with_success','per_object','summary','gate_conclusion')},indent=2))
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True);p.add_argument('--out',required=True)
    a=p.parse_args();analyze(a.run,a.out)
