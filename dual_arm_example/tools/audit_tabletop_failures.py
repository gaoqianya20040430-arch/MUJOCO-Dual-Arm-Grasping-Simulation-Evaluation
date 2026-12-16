"""Descriptive failure localization; never changes ranking or thresholds."""
import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def audit(source,out):
    source,out=Path(source).resolve(),Path(out).resolve()
    if out.exists():raise FileExistsError('Output must be new')
    if json.loads((source/'progress.json').read_text())['phase']!='COMPLETE':raise ValueError('Source incomplete')
    csv=source/'analysis/all_trials.csv';config=source/'run_config.json'
    hashes={str(p):digest(p) for p in [csv,config,Path(__file__).resolve()]}
    d=pd.read_csv(csv)
    if d.duplicated(['seed','scene','candidate_id']).any():raise ValueError('Duplicate trials')
    d['table_collision']=d.fail_reason.fillna('').str.contains('work_table')
    d['collision']=d.fail_reason.fillna('').str.contains('collision')
    d['failure_family']=d.fail_reason.fillna('success').str.split(':').str[0]
    per=[]
    for scene,g in d.groupby('scene',sort=False):
        per.append(dict(scene=scene,n=len(g),success=int(g.success.sum()),table_collision=int(g.table_collision.sum()),
            failure_families=g.failure_family.value_counts().to_dict(),failure_stages={str(k):int(v) for k,v in g[g.success==0].fail_stage.value_counts().items()},
            accepted_table_collision=int((g.support_accept&g.table_collision).sum()),false_rejected_success=int((~g.support_accept&(g.success==1)).sum())))
    cols=['seed','scene','candidate_id','success','support_accept','support_stage','pair_accept','pair_stage','fail_stage','fail_reason','lift_height','hold_duration']
    examples=d[(d.support_accept&d.table_collision)|(~d.support_accept&(d.success==1))][cols]
    out.mkdir(parents=True)
    (out/'run_config.json').write_text(json.dumps(dict(command='python tools/audit_tabletop_failures.py --campaign '+str(source)+' --out '+str(out),
        phase='DESCRIPTIVE_POSTHOC_FAILURE_AUDIT',inputs_sha256=hashes,candidate_sha256=json.loads((source/'seed1/run_config.json').read_text())['candidate_sha256'],
        limitations='Selected counterexamples and failure counts only; no fitted thresholds, new hypotheses or performance significance claims.'),indent=2),encoding='utf-8')
    report=dict(n_trials=len(d),success=int(d.success.sum()),table_collision=int(d.table_collision.sum()),collision=int(d.collision.sum()),
        support_accepted_table_collision=int((d.support_accept&d.table_collision).sum()),support_false_rejected_success=int((~d.support_accept&(d.success==1)).sum()),
        per_object=per,failure_family=d.failure_family.value_counts().to_dict(),failure_stage={str(k):int(v) for k,v in d[d.success==0].fail_stage.value_counts().items()})
    (out/'audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8');examples.to_csv(out/'counterexamples.csv',index=False)
    pd.DataFrame(per).drop(columns=['failure_families','failure_stages']).to_csv(out/'per_object.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9,5))
    names=[r['scene'].removeprefix('scene_gso_') for r in per];success=[r['success'] for r in per];collisions=[r['table_collision'] for r in per];other=[r['n']-r['success']-r['table_collision'] for r in per]
    ax.bar(names,success,label='success');ax.bar(names,collisions,bottom=success,label='table collision')
    ax.bar(names,other,bottom=[a+b for a,b in zip(success,collisions)],label='other failure')
    ax.set(ylabel='Physical trials (two development seeds)',title='Fresh tabletop pool: where execution fails');ax.tick_params(axis='x',rotation=35);ax.legend();fig.tight_layout();fig.savefig(out/'failure_counts.png',dpi=180);plt.close(fig)
    for p,h in hashes.items():
        if digest(p)!=h:raise ValueError('Source changed')
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--campaign',required=True);p.add_argument('--out',required=True);a=p.parse_args();audit(a.campaign,a.out)
