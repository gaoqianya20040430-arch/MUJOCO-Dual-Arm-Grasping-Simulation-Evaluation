"""OBB augmentation ablation: paired common budgets plus separately reported extras."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'results/scanned_objects'


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=BASE/'graspmoe_validation/comparison')
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True);rows=[];allrows=[];settings=[]
    for seed in (1,2):
        control_dir=BASE/f'hybrid_validation/soft_seed{seed}'
        reference=json.loads((control_dir/'run_config.json').read_text())
        for name in ('baseline','sparse','dense'):
            folder=control_dir if name=='baseline' else BASE/f'graspmoe_validation/{name}_seed{seed}'
            cfg=json.loads((folder/'run_config.json').read_text())
            for key in ('robot','planning','control','stage','quality'):
                assert cfg[key]==reference[key], key
            assert cfg['run']['seed']==seed and cfg['run']['restore_integration_state']
            assert cfg['sampling']['qpos_noise_std']==.005 and cfg['sampling']['noise_mode']=='scene_repeat'
            assert cfg['mujoco_version']==reference['mujoco_version']
            assert len(json.loads((folder/'summary_all.json').read_text()))==10
            for path in sorted(folder.glob('scene_gso_*.csv')):
                if 'stage_metrics' in path.stem:continue
                d=pd.read_csv(path);r=pd.read_csv(control_dir/path.name)
                assert len(d)>=len(r) and len(d)<=40
                s=pd.read_csv(path.with_name(path.stem+'_stage_metrics.csv'))
                assert len(s)==5*len(d)
                assert not d.fail_reason.fillna('').str.contains('exception',case=False).any()
                ok=d[d.success.eq(1)]
                assert (ok.max_collision_penetration<=.001).all()
                assert (ok.lift_height>=.24).all() and (ok.hold_duration>=1.9).all()
                common=d.iloc[:len(r)];extra=d.iloc[len(r):]
                rows.append(dict(seed=seed,method=name,object=path.stem.removeprefix('scene_'),
                    common_trials=len(common),common_successes=int(common.success.sum()),
                    common_collisions=int(common.fail_reason.fillna('').str.contains('collision').sum()),
                    total_trials=len(d),total_successes=int(d.success.sum()),extra_trials=len(extra),extra_successes=int(extra.success.sum())))
                allrows.append(d.assign(ablation_method=name,ablation_seed=seed,
                    common_budget=np.arange(len(d))<len(r)))
            settings.append(dict(seed=seed,method=name,path=str(folder),restore_integration_state=True,
                qpos_noise_std=.005,noise_mode='scene_repeat'))
    table=pd.DataFrame(rows);assert len(table)==60
    totals=table.groupby('method').sum(numeric_only=True).drop(columns='seed')
    assert (totals.common_trials==656).all()
    totals['common_success_rate']=totals.common_successes/totals.common_trials
    totals.to_csv(a.out/'totals.csv')
    table.to_csv(a.out/'per_seed_object.csv',index=False)
    obj=table.groupby(['object','method']).sum(numeric_only=True).drop(columns='seed').reset_index()
    obj.to_csv(a.out/'object_summary.csv',index=False)
    pd.concat(allrows,ignore_index=True).to_csv(a.out/'all_trials.csv',index=False)
    (a.out/'evaluation_setup.json').write_text(json.dumps(settings,indent=2))
    census=[]
    for label,folder in [('baseline',BASE/'graspgenx_expanded_control'),('sparse',BASE/'graspmoe_candidates'),('dense',BASE/'graspmoe_dense_candidates')]:
        for scene in json.loads((folder/'manifest.json').read_text())['scenes']:
            census.append(dict(method=label,object=scene['scene'].removeprefix('scene_'),
                predictions=scene['predictions'],singles=scene['singles'],pairs=scene['pairs'],
                obb_singles=scene.get('accepted_singles_by_branch',{}).get('obb',0)))
    pd.DataFrame(census).to_csv(a.out/'candidate_coverage.csv',index=False)
    pivot=obj.pivot(index='object',columns='method',values='common_successes')
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    pivot[['baseline','sparse','dense']].plot.bar(ax=axes[0],rot=45)
    totals.loc[['baseline','sparse','dense'],'common_success_rate'].mul(100).plot.bar(ax=axes[1],rot=0,color=['C0','C1','C2'])
    axes[0].set_ylabel('Successes in shared execution budgets');axes[0].set_xlabel('')
    axes[1].set_ylabel('Success / shared-budget trials [%]');axes[1].set_ylim(0,100)
    fig.suptitle('Saved diffusion unchanged; OBB branch added; same fusion and seeded initial conditions')
    fig.tight_layout();fig.savefig(a.out/'comparison.png',dpi=150);plt.close(fig)
    print(totals.to_string());print(obj.to_string(index=False))


if __name__=='__main__':main()
