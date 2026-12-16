"""Validate the ten-object pilot, retaining scenes with zero generated grasp pairs."""
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'results/scanned_objects/expanded'


def main():
    perception=json.loads((BASE/'perception/perception_summary.json').read_text())['scenes']
    rows=[];trials=[]
    for scene,sensing in sorted(perception.items()):
        if 'error' in sensing:
            raise RuntimeError((scene,sensing['error']))
        paths=[d/f'{scene}.csv' for d in (BASE/'eval_a',BASE/'eval_b',BASE/'eval_c') if (d/f'{scene}.csv').exists()]
        assert len(paths)==1,scene
        df=pd.read_csv(paths[0]);stages=pd.read_csv(paths[0].with_name(scene+'_stage_metrics.csv'))
        assert len(stages)==5*len(df),scene
        assert len(df)==min(40,sensing['n_candidates']),scene
        if len(df):
            assert stages.groupby('trial_id').size().eq(5).all(),scene
            assert not df.fail_reason.fillna('').str.startswith('ik_fail').any(),scene
            assert not df.fail_stage.eq('exception').any(),scene
            good=df[df.success.eq(1)]
            assert good.collision_samples.eq(0).all() and good.predicted_collision_samples.eq(0).all()
            assert good.lift_height.ge(.24-1e-8).all() and good.hold_duration.ge(1.9-1e-8).all()
            trials.append(df)
        rows.append(dict(object=scene.removeprefix('scene_'),single_grasps=sensing['n_single_grasps'],
             generated_pairs=sensing['n_candidates'],trials=len(df),successes=int(df.success.sum()),
             success_rate=float(df.success.mean()) if len(df) else None,
             status='evaluated' if len(df) else 'no_bimanual_candidates',
             point_count=sensing['filter_log']['cluster'],shape_class=sensing['shape_class']))
    summary=pd.DataFrame(rows)
    all_trials=pd.concat(trials,ignore_index=True)
    summary.to_csv(BASE/'object_summary.csv',index=False)
    all_trials.to_csv(BASE/'all_trials.csv',index=False)
    failures=all_trials[all_trials.success.eq(0)].assign(reason=lambda d:d.fail_reason.str.split(':').str[0])
    failures.groupby(['object','fail_stage','reason']).size().rename('count').reset_index().to_csv(BASE/'failures.csv',index=False)
    fig,ax=plt.subplots(figsize=(10,5.4))
    display=summary.sort_values('success_rate',ascending=False,na_position='last')
    rates=display.success_rate.fillna(0)*100
    bars=ax.bar(display.object.str.removeprefix('gso_'),rates,color=['#3b82b6' if n else '#aaaaaa' for n in display.trials])
    for bar,row in zip(bars,display.itertuples()):
        label=f'{row.successes}/{row.trials}' if row.trials else 'No pairs'
        ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+1.5,label,ha='center',fontsize=9)
    ax.set_ylim(0,112);ax.set_ylabel('Grasp success (%)')
    ax.set_title('Ten scanned objects: fixed min-jerk + collision-aware IK')
    ax.tick_params(axis='x',rotation=30);ax.grid(axis='y',alpha=.2)
    fig.tight_layout();fig.savefig(BASE/'success_rates.png',dpi=160)
    print(summary.to_string(index=False))
    print(f'Validated {len(summary)} objects, {len(all_trials)} trials, {5*len(all_trials)} stage rows.')
    print('Successes:',int(all_trials.success.sum()))


if __name__=='__main__':
    main()
