"""Validate and summarize the scanned-object pilot runs without padding visual candidates."""
from pathlib import Path
import json
import math

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results/scanned_objects'


def wilson(k, n):
    z = 1.96
    p = k/n
    c = (p + z*z/(2*n))/(1+z*z/n)
    h = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return c-h, c+h


def main():
    frames, summary, fail = [], [], []
    for method in ('aabb', 'visual'):
        for f in sorted((OUT/method).glob('scene_*.csv')):
            if f.stem.endswith('_stage_metrics'):
                continue
            df = pd.read_csv(f)
            stages = pd.read_csv(f.with_name(f.stem+'_stage_metrics.csv'))
            assert not df.empty
            assert df.trial_id.is_unique
            assert len(stages) == 5*len(df), f
            assert stages.groupby('trial_id').size().eq(5).all(), f
            assert not df.fail_stage.eq('exception').any(), f
            good = df[df.success.eq(1)]
            assert good.lift_height.ge(0.24-1e-8).all()
            assert good.hold_duration.ge(1.9-1e-8).all()
            k, n = int(df.success.sum()), len(df)
            lo, hi = wilson(k, n)
            summary.append(dict(object=df.object.iloc[0], method=method, trials=n, successes=k,
                                success_rate=k/n, wilson95_low=lo, wilson95_high=hi,
                                mean_quality=df.quality_score.mean(),
                                successful_mean_lift_m=good.lift_height.mean(),
                                successful_mean_hold_s=good.hold_duration.mean(),
                                successful_mean_slip_m=good.max_slip.mean(),
                                successful_mean_contact_ratio=good.contact_ratio.mean()))
            df['run'] = method
            frames.append(df)
            for (stage, reason), g in df[df.success.eq(0)].groupby(['fail_stage','fail_reason'], dropna=False):
                fail.append(dict(object=df.object.iloc[0], method=method, stage=stage, reason=reason, count=len(g)))
    table = pd.DataFrame(summary)
    table.to_csv(OUT/'success_summary.csv', index=False)
    pd.DataFrame(fail).to_csv(OUT/'failure_summary.csv', index=False)
    data = pd.concat(frames, ignore_index=True)
    data.to_csv(OUT/'all_trials.csv', index=False)
    # Compare equal numbers within each object, using candidate order, never trial outcomes.
    matched = []
    for obj, group in data.groupby('object'):
        n = min(len(g) for _, g in group.groupby('run'))
        for method, g in group.groupby('run'):
            subset = g.sort_values(['candidate_id','repeat_id']).head(n)
            matched.append(dict(object=obj, method=method, trials=n, successes=int(subset.success.sum()),
                                success_rate=subset.success.mean()))
    pd.DataFrame(matched).to_csv(OUT/'matched_count_summary.csv', index=False)
    fig, ax = plt.subplots(figsize=(8,4.8))
    objects = ['gso_mug','gso_bowl','gso_mouse']
    for j, method in enumerate(('aabb','visual')):
        rows = table[table.method.eq(method)].set_index('object').loc[objects]
        xs = [i + (j-.5)*.34 for i in range(len(objects))]
        bars = ax.bar(xs, rows.success_rate*100, width=.32, label=method.upper() if j==0 else 'Visual')
        for bar, row in zip(bars, rows.itertuples()):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1.3,
                    f'{row.successes}/{row.trials}\n{row.success_rate:.1%}', ha='center', fontsize=10)
    ax.set_xticks(range(3), ['Scanned mug','Scanned bowl','Scanned mouse'])
    ax.set_ylabel('Grasp success rate (%)')
    ax.set_ylim(0, max(55, table.success_rate.max()*100+18))
    ax.set_title('Dual UR5 + Robotiq: Google Scanned Objects pilot')
    ax.legend()
    ax.grid(axis='y', alpha=.2)
    fig.text(.5,.01,'Native mesh scale; assumed mass 0.20 kg; seed 0. Mouse: only 8 valid visual pairs.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0,.04,1,1))
    fig.savefig(OUT/'success_rates.png', dpi=170)
    plt.close(fig)
    print(table[['object','method','trials','successes','success_rate']].to_string(index=False))
    print('\nFailure reasons:')
    print(pd.DataFrame(fail).to_string(index=False))
    print(f'\nValidated {len(data)} candidate trials / {len(data)*5} stage rows; no exception failures.')


if __name__ == '__main__':
    main()
