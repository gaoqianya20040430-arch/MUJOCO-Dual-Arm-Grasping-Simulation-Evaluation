"""Aggregate ten-object network pair-screen development evaluation.

Reports absolute successes and candidate coverage as well as conditional rates.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'results/scanned_objects'


def trial_metrics(folder, scene, expected):
    path = folder/f'{scene}.csv'
    if not path.exists():
        if expected:
            raise ValueError(f'Missing trials: {path}')
        return dict(trials=0, successes=0, success_rate=None, collision_failures=0)
    d = pd.read_csv(path)
    assert len(d) == expected, (path, len(d), expected)
    if len(d):
        stages = pd.read_csv(folder/f'{scene}_stage_metrics.csv')
        assert len(stages) == 5*len(d)
        assert not d.fail_reason.fillna('').str.contains('exception', case=False).any()
        ok = d[d.success == 1]
        assert (ok.max_collision_penetration <= .001).all()
        assert (ok.lift_height >= .24).all() and (ok.hold_duration >= 1.9).all()
    return dict(trials=len(d), successes=int(d.success.sum()), success_rate=float(d.success.mean()) if len(d) else None,
                collision_failures=int(d.fail_reason.fillna('').str.contains('collision').sum()))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--raw', type=Path, default=BASE/'graspgenx_expanded_control')
    ap.add_argument('--screened', type=Path, default=BASE/'graspgenx_expanded_screened')
    ap.add_argument('--raw-run', type=Path, default=BASE/'graspgenx_expanded_control_eval')
    ap.add_argument('--screened-run', type=Path, default=BASE/'graspgenx_expanded_screened_eval')
    ap.add_argument('--rule-run', type=Path, help='optional matched evaluation of existing rule candidates')
    ap.add_argument('--out', type=Path, default=BASE/'graspgenx_expanded_comparison')
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    configs = [json.loads((p/'run_config.json').read_text()) for p in
               [a.raw_run, a.screened_run]+([a.rule_run] if a.rule_run else [])]
    for cfg in configs[1:]:
        for section in ('planning', 'stage', 'control', 'robot', 'quality'):
            assert cfg[section] == configs[0][section], f'Unmatched execution {section}'
        for key in ('seed', 'restore_integration_state'):
            assert cfg['run'].get(key, False) == configs[0]['run'].get(key, False)
        assert cfg['mujoco_version'] == configs[0]['mujoco_version']
    (a.out/'evaluation_setup.json').write_text(json.dumps(dict(mujoco_version=configs[0]['mujoco_version'],
        restore_integration_state=configs[0]['run'].get('restore_integration_state', False),
        seed=configs[0]['run']['seed'], raw_run=str(a.raw_run), screened_run=str(a.screened_run),
        rule_run=str(a.rule_run) if a.rule_run else 'historical rule evaluation'), indent=2))
    raw = json.loads((a.raw/'manifest.json').read_text())['scenes']
    screened = {r['scene']: r for r in json.loads((a.screened/'manifest.json').read_text())['scenes']}
    assert len(raw) == len(screened) == 10
    rule = pd.read_csv(BASE/'expanded/object_summary.csv').set_index('object')
    rows = []
    for r in raw:
        scene = r['scene']; s = screened[scene]
        assert r['status'] in ('inferred', 'inference_imported') and s['status'] == 'inference_imported'
        assert r['point_cloud_sha256'] == s['point_cloud_sha256']
        row = dict(object=scene.removeprefix('scene_'), predictions=r['predictions'], singles=r['singles'],
                   raw_pairs=r['pairs'], screened_pairs=s['pairs'])
        for prefix, folder, expected in [('raw', a.raw_run, r['pairs']), ('screened', a.screened_run, s['pairs'])]:
            row.update({prefix+'_'+k: v for k, v in trial_metrics(folder, scene, expected).items()})
        old = rule.loc[row['object']]
        row.update(rule_trials=int(old.trials), rule_successes=int(old.successes),
                   rule_success_rate=float(old.success_rate) if int(old.trials) else None)
        if a.rule_run:
            row.update({'rule_'+k: v for k, v in trial_metrics(a.rule_run, scene, int(old.trials)).items()})
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(a.out/'object_summary.csv', index=False)
    totals = {}
    for prefix in ('rule', 'raw', 'screened'):
        n, k = int(table[prefix+'_trials'].sum()), int(table[prefix+'_successes'].sum())
        totals[prefix] = dict(trials=n, successes=k, success_rate=k/n if n else None,
            objects_with_candidates=int((table[prefix+'_trials'] > 0).sum()),
            objects_with_success=int((table[prefix+'_successes'] > 0).sum()))
        if prefix != 'rule':
            totals[prefix]['collision_failures'] = int(table[prefix+'_collision_failures'].sum())
    (a.out/'totals.json').write_text(json.dumps(totals, indent=2))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    x = np.arange(len(table))
    for j, (prefix, label) in enumerate([('rule','Rule'),('raw','Network'),('screened','Network + screen')]):
        axes[0].bar(x+(j-1)*.25, table[prefix+'_successes'], .25, label=label)
        axes[1].bar(x+(j-1)*.25, table[prefix+'_success_rate']*100, .25, label=label)
    for ax in axes:
        ax.set_xticks(x, table.object.str.removeprefix('gso_'), rotation=45, ha='right')
        ax.legend(fontsize=8); ax.grid(axis='y', alpha=.2)
    axes[0].set_ylabel('Successful candidates (unequal candidate counts)')
    axes[1].set_ylabel('Success / executed candidates [%]')
    axes[1].set_ylim(0, 105)
    fig.suptitle('Development comparison: ten scanned objects; zero candidates have undefined success rate')
    fig.tight_layout(); fig.savefig(a.out/'comparison.png', dpi=150); plt.close(fig)
    print(table.to_string(index=False)); print(json.dumps(totals, indent=2))


if __name__ == '__main__':
    main()
