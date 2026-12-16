"""Analyze frozen M1 outputs into a separate, new analysis directory."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analyze_hinge_torque import add_features
from make_com_variants import sha256


def wilson(k, n):
    if not n:
        return [None, None]
    z, p = 1.959963984540054, k/n
    center = (p+z*z/(2*n))/(1+z*z/n)
    half = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return [max(0., center-half), min(1., center+half)]


def mcnemar(a, b, alternative='two-sided'):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    if len(a) == 0:
        return dict(n=0, a_only=0, b_only=0, p=None)
    a_only, b_only = int((a & ~b).sum()), int((~a & b).sum())
    n = a_only+b_only
    return dict(n=len(a), a_only=a_only, b_only=b_only,
                p=float(binomtest(b_only, n, .5, alternative=alternative).pvalue) if n else 1.)


def analyze(run, out):
    run, out = Path(run).resolve(), Path(out).resolve()
    if out.exists():
        raise FileExistsError(f'Output must be new: {out}')
    frozen = json.loads((run/'run_config.json').read_text(encoding='utf-8'))
    manifest = json.loads((run/'variants/manifest.json').read_text(encoding='utf-8'))
    raw_states = json.loads((run/'settled_states.json').read_text(encoding='utf-8'))
    states = {k: {f: np.array(v[f]) if f in ('pos','rot','com') else v[f] for f in v} for k,v in raw_states.items()}
    d = pd.concat([pd.read_csv(run/f'{name}.csv') for name in states], ignore_index=True)
    d = add_features(d, states)
    d['fail_reason'] = d.fail_reason.fillna('')
    d['fail_stage'] = d.fail_stage.fillna('')
    d['drop'] = d.fail_stage.isin(['Stage4_lift','Stage5_hold']) & d.fail_reason.str.match(r'^(dropped|lost_contact)')
    d['lift_collision'] = d.entered_lift.astype(bool) & ~d.success.astype(bool) & ~d['drop']
    d['jaw_bin'] = pd.cut(d.jaw_along_axis, [0,1/3,2/3,1.000001], include_lowest=True,
                          labels=['0 to 1/3','1/3 to 2/3','2/3 to 1'])
    d['h_bin'] = pd.cut(d.hinge_arm_m, [0,.01,.02,.04,.06,.08,1], include_lowest=True,
                        labels=['0-10','10-20','20-40','40-60','60-80','80+'])
    # Two deliberately rough S3 diagnostics; neither is trained on the outcome.
    d['legacy_resist_proxy_nm'] = 1.2*d.s3_force_magnitude_mean_n*d.min_width/2
    d['normal_resist_proxy_nm'] = d.s3_mu_min*(d.s3_normal_left_n+d.s3_normal_right_n)*d.min_width/2
    d['torque_to_normal_proxy'] = d.hinge_torque_nm/d.normal_resist_proxy_nm.replace(0,np.nan)
    zero = states['scene_com_yminus_000']
    summaries = []
    for name, g in d.groupby('scene', sort=False):
        s = states[name]
        n, k, entered = len(g), int(g.success.sum()), int(g.entered_lift.sum())
        angle = float(np.degrees(Rotation.from_matrix(np.array(s['rot'])@np.array(zero['rot']).T).magnitude()))
        summaries.append(dict(scene=name, offset_mm=None if name=='original' else float(g.offset_mm.iloc[0]),
            success=k, n=n, success_ci95=wilson(k,n), entered_lift=entered, dropped=int(g['drop'].sum()),
            drop_ci95=wilson(int(g['drop'].sum()),entered), competing_lift_failures=int(g.lift_collision.sum()),
            early_failures=n-entered, pose_translation_mm=float(np.linalg.norm(s['pos']-zero['pos'])*1000),
            pose_rotation_deg=angle, h_range_mm=(g.hinge_arm_m.agg(['min','max'])*1000).tolist(),
            failure_reasons=g[g.success==0].groupby(['fail_stage','fail_reason']).size().to_dict()))
    # JSON keys cannot be tuple-valued; preserve explicit stage/reason/count records.
    for s in summaries:
        s['failure_reasons'] = [dict(stage=k[0],reason=k[1],n=int(v)) for k,v in s['failure_reasons'].items()]
    z = d[d.scene=='scene_com_yminus_000'].set_index('candidate_id')
    hi = d[d.scene=='scene_com_yminus_080'].set_index('candidate_id')
    paired = z.join(hi, lsuffix='_zero', rsuffix='_80', how='inner')
    joint = paired[(paired.entered_lift_zero==1)&(paired.entered_lift_80==1)]
    comparisons = dict(success=mcnemar(paired.success_zero, paired.success_80),
                       drop_joint_lift=mcnemar(joint.drop_zero, joint.drop_80, 'greater'),
                       n_h_increase_20mm=int(((joint.hinge_arm_m_80-joint.hinge_arm_m_zero)>=.02).sum()))
    # Candidate-ID resampling preserves all offsets and shared initial conditions.
    rng = np.random.default_rng(0)
    weights = np.array([np.bincount(rng.integers(0,40,40), minlength=40) for _ in range(2000)])
    curve = []
    for (jaw, hb), g in d[(d.scene!='original') & (d.entered_lift==1)].groupby(['jaw_bin','h_bin'], observed=True):
        ids, y = g.candidate_id.to_numpy(int), g['drop'].to_numpy(float)
        w = weights[:,ids]
        den = w.sum(axis=1)
        vals = np.divide(w@y, den, out=np.full(len(w), np.nan), where=den>0)
        curve.append(dict(jaw_bin=str(jaw), h_bin=str(hb), mean_h_mm=float(g.hinge_arm_m.mean()*1000),
            dropped=int(y.sum()), n=len(g), unique_candidates=int(g.candidate_id.nunique()),
            rate=float(y.mean()), ci95=np.nanquantile(vals,[.025,.975]).tolist()))
    # No positive/negative hinge decision is identifiable if the high COM group tips before grasping.
    extreme = next(s for s in summaries if s['scene']=='scene_com_yminus_080')
    identifiable = extreme['pose_translation_mm']<=1 and extreme['pose_rotation_deg']<=1 and len(joint)>=20
    delta = float(joint.drop_80.mean()-joint.drop_zero.mean()) if len(joint) else None
    p = comparisons['drop_joint_lift']['p']
    supported = identifiable and delta is not None and delta>=.1 and p<=.05 and comparisons['n_h_increase_20mm']>=20
    conclusion = 'supported' if supported else ('not_supported' if identifiable and delta is not None and delta<=0 else 'inconclusive_confounded')
    report = dict(conditions=summaries, comparisons_80_vs_zero=comparisons, delta_drop_joint_lift=delta,
        conclusion=conclusion, expand_mass_friction=False,
        caveats=['One development object, one shared initialization; no object-level generalization.',
                 'Mass redistribution changes COM and inertia.',
                 'Condition Wilson intervals are descriptive fixed-pool intervals; not independent environment replications.',
                 'Candidate bootstrap boundary groups with no observed drops can have zero-width intervals; this does not prove zero risk.',
                 'Jaw orientation bins are descriptive, not a controlled H2 manipulation.',
                 'S3 force proxies omit pad geometry, load allocation, torsional friction and dynamics.'],
        force_observed=d[['s3_mu_min','s3_mu_max','s3_normal_left_n','s3_normal_right_n','s3_force_magnitude_mean_n']].describe().to_dict(),
        candidate_sha256=frozen['candidate_sha256'], source_manifest=manifest)
    out.mkdir(parents=True)
    cfg = dict(frozen, analysis_command='python tools/analyze_hinge_controlled.py '+' '.join(sys.argv[1:]),
               input_run=str(run), input_config_sha256=sha256(run/'run_config.json'))
    (out/'run_config.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    (out/'analysis.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    d.to_csv(out/'all_trials.csv',index=False)
    pd.DataFrame(curve).to_csv(out/'drop_h_orientation.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8,4.5))
    v = [s for s in summaries if s['offset_mm'] is not None]
    xx = np.array([s['offset_mm'] for s in v]); yy = np.array([s['success']/s['n'] for s in v])
    intervals = np.array([s['success_ci95'] for s in v])
    ax.errorbar(xx,yy,yerr=np.vstack([yy-intervals[:,0], intervals[:,1]-yy]),fmt='o-',capsize=4,label='Success / all attempts')
    for x,y,s in zip(xx,yy,v):
        ax.annotate(f"{s['success']}/{s['n']}", (x,y), xytext=(0,10), textcoords='offset points',ha='center')
    ax.plot(xx,[s['early_failures']/s['n'] for s in v],'s--',label='Failure before lift')
    ax.set(xlabel='COM shift along negative object y (mm)',ylabel='Fraction',ylim=(-.05,1.15),
           title='M1: same 40 candidates, one shared development initialization')
    ax.legend(); fig.tight_layout(); fig.savefig(out/'outcomes_by_offset.png',dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8,4.5))
    if curve:
        cf = pd.DataFrame(curve)
        for group_idx,(jaw,g) in enumerate(cf.groupby('jaw_bin',sort=False)):
            g=g.sort_values('mean_h_mm'); y=g.rate.to_numpy(); ci=np.array(g.ci95.tolist())
            ax.errorbar(g.mean_h_mm,y,yerr=np.maximum(0,np.vstack([y-ci[:,0],ci[:,1]-y])),fmt='o-',capsize=4,label=f'|j.u| {jaw}')
            for r in g.itertuples():
                ax.annotate(f'{r.dropped}/{r.n}',(r.mean_h_mm,r.rate),
                            xytext=(0,12 if group_idx % 2 == 0 else -20),
                            textcoords='offset points',fontsize=8,ha='center')
        ax.legend()
    ax.set(xlabel='Gravity hinge lever h (mm), fixed bins',ylabel='Post-close drop fraction',ylim=(-.15,1.1),
           title='Lift entrants only; paired candidate bootstrap 95% CI')
    fig.tight_layout(); fig.savefig(out/'drop_vs_h_by_jaw.png',dpi=180); plt.close(fig)
    print(json.dumps({k:v for k,v in report.items() if k in ['conditions','comparisons_80_vs_zero','conclusion']},indent=2))
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',required=True); p.add_argument('--out',required=True)
    a=p.parse_args(); analyze(a.run,a.out)
