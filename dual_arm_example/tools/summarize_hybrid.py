"""Audit equal-budget hybrid validation under shared, seeded robot initialization noise."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from bimanual_grasp.runner import paired_noise_rng


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--runs',type=Path,default=ROOT/'results/scanned_objects/hybrid_validation')
    ap.add_argument('--out',type=Path,default=ROOT/'results/scanned_objects/hybrid_validation/comparison')
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    rows=[];configs=[];all_trials=[]
    for seed in (1,2):
        for method in ('rule','balanced','soft'):
            folder=a.runs/f'{method}_seed{seed}'
            cfg=json.loads((folder/'run_config.json').read_text());configs.append(cfg)
            assert cfg['run']['restore_integration_state'] and cfg['run']['seed']==seed
            assert cfg['sampling']['noise_mode']=='scene_repeat' and cfg['sampling']['qpos_noise_std']==.005
            assert len(json.loads((folder/'summary_all.json').read_text()))==10
            for path in sorted(folder.glob('scene_gso_*.csv')):
                if 'stage_metrics' in path.stem:continue
                d=pd.read_csv(path);s=pd.read_csv(path.with_name(path.stem+'_stage_metrics.csv'))
                assert len(s)==5*len(d) and len(d)<=40
                assert not d.fail_reason.fillna('').str.contains('exception',case=False).any()
                ok=d[d.success.eq(1)]
                assert (ok.max_collision_penetration<=.001).all()
                assert (ok.lift_height>=.24).all() and (ok.hold_duration>=1.9).all()
                rows.append(dict(seed=seed,method=method,object=path.stem.removeprefix('scene_'),trials=len(d),
                    successes=int(d.success.sum()),collision_failures=int(d.fail_reason.fillna('').str.contains('collision').sum()),
                    network_trials=int(d.source.eq('hybrid_network').sum()),
                    network_successes=int(d.loc[d.source.eq('hybrid_network'),'success'].sum()),
                    success_rate=float(d.success.mean()) if len(d) else None))
                all_trials.append(d.assign(validation_seed=seed,validation_method=method))
    for cfg in configs[1:]:
        for section in ('robot','control','planning','stage','quality'):
            assert cfg[section]==configs[0][section]
        assert cfg['mujoco_version']==configs[0]['mujoco_version']
    table=pd.DataFrame(rows)
    assert len(table)==60
    n=table.pivot(index=['seed','object'],columns='method',values='trials')
    assert n.rule.equals(n.balanced) and n.rule.equals(n.soft)
    table.to_csv(a.out/'per_seed_object.csv',index=False)
    total=table.groupby('method')[['trials','successes','collision_failures','network_trials','network_successes']].sum()
    total['success_rate']=total.successes/total.trials
    total.to_csv(a.out/'totals.csv')
    per_object=table.groupby(['object','method'])[['trials','successes','collision_failures']].sum().reset_index()
    per_object['success_rate']=per_object.successes/per_object.trials.replace(0,np.nan)
    per_object.to_csv(a.out/'object_summary.csv',index=False)
    pd.concat(all_trials,ignore_index=True).to_csv(a.out/'all_trials.csv',index=False)
    perturbations={f'{seed}:{obj}':(.005*paired_noise_rng(seed,'scene_'+obj,0).normal(size=12)).tolist()
                   for seed in (1,2) for obj in table.object.unique()}
    (a.out/'initial_joint_perturbations.json').write_text(json.dumps(dict(units='rad',joint_order='left then right robot chain joints',
        shared_across_methods_and_candidates=True,conditions=perturbations),indent=2))
    pivot=per_object.pivot(index='object',columns='method',values='successes')
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    pivot[['rule','balanced','soft']].plot.bar(ax=axes[0],rot=45)
    total.loc[['rule','balanced','soft'],'success_rate'].mul(100).plot.bar(ax=axes[1],rot=0,color=['C0','C1','C2'])
    axes[0].set_ylabel('Successful candidates, seeds 1 and 2');axes[0].set_xlabel('')
    axes[1].set_ylabel('Success / executed candidates [%]');axes[1].set_ylim(0,100)
    fig.suptitle('Equal budgets; shared initial joint noise 0.005 rad; existing sensed scenes')
    fig.tight_layout();fig.savefig(a.out/'comparison.png',dpi=150);plt.close(fig)
    print(total.to_string());print(per_object.to_string(index=False))


if __name__=='__main__':main()
