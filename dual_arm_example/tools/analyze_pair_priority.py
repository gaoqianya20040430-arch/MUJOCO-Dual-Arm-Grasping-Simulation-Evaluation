"""Explicit post-hoc development analysis, preserving upstream candidate ordering."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bimanual_grasp.perception.pair_feasibility import priority_ranking_key
from analyze_pair_feasibility import cluster_ci, digest


def analyze(source,out):
    source,out=Path(source).resolve(),Path(out).resolve()
    if out.exists():raise FileExistsError(f'Output must be new: {out}')
    frozen=json.loads((source/'run_config.json').read_text(encoding='utf-8'))
    original_run=Path(frozen['source_run'])
    original_cfg=json.loads((original_run/'run_config.json').read_text(encoding='utf-8'))
    policies=['original','pads','reach_gate','combined_gate']
    # Save the changed rule and its reason before calculating its performance.
    out.mkdir(parents=True)
    protocol=dict(phase='POST_HOC_DEVELOPMENT_ONLY',source_analysis=str(source),
        source_trials_sha256=digest(source/'all_trials.csv'),candidate_sha256=frozen['candidate_sha256'],
        command='python tools/analyze_pair_priority.py '+' '.join(sys.argv[1:]),
        code_sha256=digest(__file__),seed=3,k=[5,10],policies=policies,
        reason='V1 residual-based ordering lowered P@5/P@10. New hypothesis: feasibility is a gate, not a grasp-quality score.',
        ordering='Accepted first then ORIGINAL candidate_id; no residual tie-break, no failed-component-count tie-break.',
        inference='2000 paired object bootstrap draws seed0; this reuses already observed v1 outcomes and is NOT independent validation.',
        source_eval_config=original_cfg['config'],next_validation='Freeze this rule and evaluate fresh development initializations before any confirmatory claim.')
    (out/'run_config.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    d=pd.read_csv(source/'all_trials.csv')
    scenes=original_cfg['scenes']
    rows=[];selections=[]
    for scene in scenes:
        records=d[d.scene==scene].to_dict('records')
        for policy in policies:
            ordered=sorted(records,key=lambda r:priority_ranking_key(r,policy))
            for k in (5,10):
                selected=ordered[:k]
                n=sum(int(r['success']) for r in selected)
                rows.append(dict(scene=scene,policy=policy,k=k,success=n,available=len(selected),fixed_precision=n/k))
                selections.extend(dict(scene=scene,policy=policy,k=k,rank=j+1,candidate_id=r['candidate_id'],success=int(r['success'])) for j,r in enumerate(selected))
    per=pd.DataFrame(rows)
    draws=np.random.default_rng(0).integers(0,len(scenes),(2000,len(scenes)))
    summary=[]
    for policy in policies:
        for k in (5,10):
            g=per[(per.policy==policy)&(per.k==k)].set_index('scene').loc[scenes]
            b=per[(per.policy=='original')&(per.k==k)].set_index('scene').loc[scenes]
            v=g.fixed_precision.to_numpy();diff=v-b.fixed_precision.to_numpy()
            summary.append(dict(policy=policy,k=k,success=int(g.success.sum()),fixed_slots=k*len(scenes),
                precision=float(v.mean()),ci95=cluster_ci(v,draws),delta=float(diff.mean()),
                delta_ci95=cluster_ci(diff,draws),available_slots=int(g.available.sum())))
    report=dict(summary=summary,status='EXPLORATORY_NOT_VALIDATED',
        caution='Rules were changed after seeing seed3 v1 outcomes; intervals do not correct for this adaptive choice. No fresh physical trials were run.')
    (out/'analysis.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    per.to_csv(out/'per_object.csv',index=False)
    pd.DataFrame(selections).to_csv(out/'selections.csv',index=False)
    print(json.dumps(report,indent=2))
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source-analysis',required=True);p.add_argument('--out',required=True)
    a=p.parse_args();analyze(a.source_analysis,a.out)
