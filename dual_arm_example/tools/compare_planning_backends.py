"""Summarize fixed-candidate planning experiments and verify paired identifiers."""
from pathlib import Path
import hashlib
import importlib.metadata
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/scanned_objects/planning_comparison'
EXPERIMENTS={
    'minjerk_audit':'planning_final_minjerk_audit',
    'ruckig_audit':'planning_v2_ruckig_audit',
    'minjerk_avoid':'planning_final_minjerk_avoid',
    'ruckig_avoid':'planning_v2_ruckig_avoid',
}


def main():
    frames=[]
    configs={}
    for label,folder in EXPERIMENTS.items():
        path=ROOT/'results/scanned_objects'/folder
        configs[label]=json.loads((path/'run_config.json').read_text())
        for f in sorted(path.glob('scene_*.csv')):
            if f.stem.endswith('_stage_metrics'):
                continue
            df=pd.read_csv(f)
            stages=pd.read_csv(f.with_name(f.stem+'_stage_metrics.csv'))
            assert len(stages)==5*len(df),f
            assert stages.groupby('trial_id').size().eq(5).all(),f
            reasons=df.fail_reason.fillna('')
            assert not (reasons.str.startswith('ik_fail') & reasons.ne('ik_fail:NoSolutionFound')).any(),f
            assert not df.fail_stage.eq('exception').any(),f
            df['variant']=label
            df['audited_clear']=(df.collision_samples.eq(0)&df.predicted_collision_samples.eq(0))
            df['audited_success']=df.success.eq(1)&df.audited_clear
            if label.endswith('_avoid'):
                assert df[df.success.eq(1)].audited_clear.all(),f
            frames.append(df)
    data=pd.concat(frames,ignore_index=True)
    # Match by object/candidate, and assert that both object-frame positions and grasp axes agree.
    key=['object','candidate_id','repeat_id']
    base=data[data.variant.eq('minjerk_audit')].set_index(key).sort_index()
    coords=[c for c in data if c.endswith('_w') or c.endswith('_obj')]
    for label in EXPERIMENTS:
        test=data[data.variant.eq(label)].set_index(key).sort_index()
        assert test.index.equals(base.index),label
        assert np.allclose(test[coords],base[coords],equal_nan=True),label
    rows=[]
    for (label,obj),g in data.groupby(['variant','object']):
        ok=g[g.success.eq(1)]
        rows.append(dict(variant=label,object=obj,trials=len(g),successes=int(g.success.sum()),
            success_rate=g.success.mean(),audited_successes=int(g.audited_success.sum()),
            trials_with_actual_collision=int(g.collision_samples.gt(0).sum()),
            trials_with_predicted_collision=int(g.predicted_collision_samples.gt(0).sum()),
            max_penetration_m=g.max_collision_penetration.max(),
            success_mean_sim_time_s=ok.execution_time.mean(),
            mean_grasp_error_m=g.reach_err_grasp.mean()))
    summary=pd.DataFrame(rows)
    OUT.mkdir(parents=True,exist_ok=True)
    summary.to_csv(OUT/'summary.csv',index=False)
    data.to_csv(OUT/'paired_trials.csv',index=False)
    failure=data[data.success.eq(0)].assign(failure=lambda d:d.fail_reason.fillna('').str.split(':').str[0])
    failure.groupby(['variant','object','fail_stage','failure']).size().rename('count').reset_index().to_csv(OUT/'failures.csv',index=False)
    # Compare time only on the SAME candidates that succeeded under both profiles.
    times=[]
    for left,right in [('minjerk_audit','ruckig_audit'),('minjerk_avoid','ruckig_avoid')]:
        a=data[data.variant.eq(left)].set_index(key)
        b=data[data.variant.eq(right)].set_index(key)
        for obj in data.object.unique():
            index=a.index[(a.index.get_level_values('object')==obj)&a.success.eq(1)&b.success.eq(1)]
            av=a.loc[index,'execution_time'].mean();bv=b.loc[index,'execution_time'].mean()
            times.append(dict(baseline=left,new=right,object=obj,common_successes=len(index),
                              baseline_mean_sim_time_s=av,new_mean_sim_time_s=bv,
                              relative_time_change=(bv/av-1) if len(index) else np.nan))
    pd.DataFrame(times).to_csv(OUT/'paired_success_times.csv',index=False)
    # Audit regression: merely observing collisions must preserve original outcomes.
    for obj,g in data[data.variant.eq('minjerk_audit')].groupby('object'):
        original=pd.read_csv(ROOT/'results/scanned_objects/visual'/f'scene_{obj}.csv')
        assert g.sort_values('candidate_id').success.tolist()==original.sort_values('candidate_id').success.tolist(),obj
    manifest=dict(configs=configs,ruckig_source=json.loads((ROOT/'third_party/ruckig/SOURCE.json').read_text()),
        packages={name:importlib.metadata.version(name) for name in ('mujoco','mink','daqp','numpy')},
        candidate_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in (ROOT/'results/scanned_objects/perception').glob('candidates_scene_gso_*.npz')},
        audit_regression='Original minjerk success/failure labels reproduced for every candidate')
    (OUT/'experiment_manifest.json').write_text(json.dumps(manifest,indent=2))
    fig,ax=plt.subplots(figsize=(10,5.2))
    objects=['gso_mug','gso_bowl','gso_mouse']
    labels=['Min-jerk (audit)','Ruckig (audit)','Min-jerk + avoid/guard','Ruckig + avoid/guard']
    for i,(variant,title) in enumerate(zip(EXPERIMENTS,labels)):
        rows=summary[summary.variant.eq(variant)].set_index('object').loc[objects]
        xs=np.arange(3)+(i-1.5)*.2
        bars=ax.bar(xs,rows.success_rate*100,width=.19,label=title)
        for bar,row in zip(bars,rows.itertuples()):
            ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+1,f'{row.successes}/{row.trials}',ha='center',fontsize=8)
    ax.set_xticks(range(3),['Scanned mug','Scanned bowl','Scanned mouse'])
    ax.set_ylim(0,108)
    ax.set_ylabel('Grasp success (%)')
    ax.set_title('Fixed visual candidates: timing and collision-avoidance comparison')
    ax.legend(fontsize=9)
    ax.grid(axis='y',alpha=.2)
    fig.tight_layout()
    fig.savefig(OUT/'success_comparison.png',dpi=160)
    print(summary.to_string(index=False))
    print('\nPaired successful-trial times:')
    print(pd.DataFrame(times).to_string(index=False))
    print(f'\nValidated {len(data)} paired trials, {5*len(data)} stage rows; audit regression passed.')


if __name__=='__main__':
    main()
