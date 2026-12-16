"""Object-cluster analysis for the frozen fresh RGB-D support campaign."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from run_pair_feasibility import digest
from analyze_pair_feasibility import cluster_ci,exact_mcnemar
from analyze_tabletop_baseline import ratio_cluster_ci


def selected_records(records,policy,k):
    ordered=sorted(records,key=lambda r:int(r['candidate_id']))
    if policy=='support':ordered=[r for r in ordered if r['support_accept']]
    elif policy=='pair_support':ordered=[r for r in ordered if r['support_accept'] and r['pair_accept']]
    elif policy!='raw':raise ValueError('Unknown policy')
    return ordered[:k]


def analyze(root,out):
    root,out=Path(root).resolve(),Path(out).resolve()
    if out.exists():raise FileExistsError('Output must be new')
    cfg=json.loads((root/'run_config.json').read_text(encoding='utf-8'))
    scenes,seeds=cfg['scenes'],cfg['seeds'];frames=[];generation=json.loads((root/'dataset/manifest.json').read_text())
    expected={r['scene']:min(3 if cfg['phase']=='SMOKE' else cfg['generation']['fixed_pool'],r['n_candidates']) for r in generation}
    for seed in seeds:
        run=root/f'seed{seed}';rc=json.loads((run/'run_config.json').read_text());integrity=json.loads((run/'integrity.json').read_text())
        if not integrity['complete']:raise ValueError('Incomplete seed')
        for p,h in rc['dataset_sha256'].items():
            if digest(p)!=h:raise ValueError('Candidate/features changed after execution')
        for scene in scenes:
            d=pd.read_csv(run/f'{scene}.csv');st=pd.read_csv(run/f'{scene}_stage_metrics.csv');f=pd.read_csv(root/f'dataset/features_{scene}.csv')
            if len(d)!=expected[scene] or set(d.candidate_id)!=set(range(expected[scene])) or len(st)!=5*len(d):raise ValueError('Incomplete/duplicate execution')
            for i in range(len(d)):
                if st[st.candidate_id==i].stage_idx.tolist()!=[1,2,3,4,5]:raise ValueError('Incomplete stages')
            merged=d.merge(f,on=['scene','candidate_id'],validate='one_to_one')
            if len(merged)!=len(d):raise ValueError('Feature identity mismatch')
            merged['seed']=seed;frames.append(merged)
    data=pd.concat(frames,ignore_index=True)
    if data.duplicated(['seed','scene','candidate_id']).any():raise ValueError('Duplicate physical trial')
    data['collision']=data.fail_reason.fillna('').str.contains('collision');data['table_collision']=data.fail_reason.fillna('').str.contains('work_table')
    per=[];selections=[];counts=[]
    for scene in scenes:
        g=data[data.scene==scene];counts.append(dict(scene=scene,n=len(g),success=int(g.success.sum()),collision=int(g.collision.sum()),table_collision=int(g.table_collision.sum())))
        for seed in seeds:
            records=g[g.seed==seed].to_dict('records')
            for policy in ('raw','support','pair_support'):
                for k in (5,10,40):
                    chosen=selected_records(records,policy,k);hits=sum(int(r['success']) for r in chosen)
                    per.append(dict(scene=scene,seed=seed,policy=policy,k=k,success=hits,available=len(chosen),precision=hits/k))
                    selections.extend(dict(scene=scene,seed=seed,policy=policy,k=k,rank=i+1,candidate_id=r['candidate_id'],success=int(r['success'])) for i,r in enumerate(chosen))
    per=pd.DataFrame(per);nobj=len(scenes);draws=np.random.default_rng(0).integers(0,nobj,(5000,nobj));summary=[];byseed=[]
    for policy in ('raw','support','pair_support'):
        for k in (5,10,40):
            g=per[(per.policy==policy)&(per.k==k)];b=per[(per.policy=='raw')&(per.k==k)]
            v=g.groupby('scene').precision.mean().reindex(scenes).to_numpy();base=b.groupby('scene').precision.mean().reindex(scenes).to_numpy()
            summary.append(dict(policy=policy,k=k,success=int(g.success.sum()),fixed_slots=k*nobj*len(seeds),available=int(g.available.sum()),
                precision=float(v.mean()),ci95=cluster_ci(v,draws),delta=float((v-base).mean()),delta_ci95=cluster_ci(v-base,draws)))
            for seed in seeds:
                gs=g[g.seed==seed];bs=b[b.seed==seed]
                byseed.append(dict(seed=seed,policy=policy,k=k,success=int(gs.success.sum()),fixed_slots=k*nobj,delta=float(gs.precision.mean()-bs.precision.mean())))
    hard=[];success=data.success.to_numpy(bool)
    masks=dict(raw=np.ones(len(data),bool),support=data.support_accept.to_numpy(bool),pair_support=(data.support_accept&data.pair_accept).to_numpy(bool))
    for policy,a in masks.items():
        hard.append(dict(policy=policy,n=len(data),accepted=int(a.sum()),retained_success=int((a&success).sum()),all_success=int(success.sum()),
            false_rejected_success=int((~a&success).sum()),rejected_collision=int((~a&data.collision).sum()),all_collision=int(data.collision.sum())))
    primary={r['k']:r for r in summary if r['policy']=='support'}
    each_seed=all(r['delta']>=-1e-12 for r in byseed if r['policy']=='support' and r['k'] in (5,10))
    support=primary[5]['delta_ci95'][0]>0 and primary[10]['delta']>=0 and each_seed
    c=pd.DataFrame(counts)
    report=dict(phase=cfg['phase'],n_trials=len(data),n_stage_rows=len(data)*5,n_objects=nobj,seeds=seeds,
        pool_success=int(success.sum()),pool_success_ci95=ratio_cluster_ci(c.success,c.n,draws),
        objects_with_candidates=sum(r['n_candidates']>0 for r in generation),objects_with_success=int((c.success>0).sum()),
        generation=generation,per_object=counts,summary=summary,per_seed=byseed,hard_screen=hard,
        descriptive_mcnemar={p:exact_mcnemar(success,success&a) for p,a in masks.items() if p!='raw'},
        primary_supported=bool(support),conclusion='supported_on_development_campaign' if support else 'support_threshold_not_met',
        limitations=['Known development objects; segmentation masks privileged; table dimensions calibrated, support pose fitted from depth.',
            'Only fingertip boxes, discrete sampled closure, no full palms/arms/actuation dynamics or table legs in screen.',
            'All fixed-pool candidates executed. Filter rejections can reduce available budget; no fallback to fill quotas.',
            'Seeds averaged within object; bootstrap uses object clusters, not independent candidate rows.',
            'Legacy transfer results are not pooled; new raw and support variants share the same newly sensed pool.'])
    out.mkdir(parents=True)
    (out/'run_config.json').write_text(json.dumps(dict(parent_config_sha256=digest(root/'run_config.json'),protocol=cfg,
        candidate_sha256={r['scene']:r['candidate_sha256'] for r in generation},command='Automatic analyze_tabletop_sensing.analyze at campaign completion',code_sha256=digest(__file__)),indent=2),encoding='utf-8')
    (out/'analysis.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    data.to_csv(out/'all_trials.csv',index=False);per.to_csv(out/'per_object_seed.csv',index=False);pd.DataFrame(selections).to_csv(out/'selections.csv',index=False)
    data[(data.success==1)&~data.support_accept].to_csv(out/'support_false_rejections.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,4.8))
    for j,k in enumerate((5,10)):
        rows=[r for r in summary if r['k']==k];y=np.array([r['precision'] for r in rows]);ci=np.array([r['ci95'] for r in rows]);x=np.arange(3)+(j-.5)*.16
        ax.errorbar(x,y,yerr=np.maximum(0,np.vstack([y-ci[:,0],ci[:,1]-y])),fmt='o',capsize=4,label=f'P@{k}')
        for xx,yy,r in zip(x,y,rows):ax.annotate(f"{r['success']}/{r['fixed_slots']}",(xx,yy),xytext=(0,10 if j==0 else -18),textcoords='offset points',ha='center',fontsize=9)
    ax.set(xticks=range(3),xticklabels=['raw','support','pair_support'],ylim=(-.05,1.1),ylabel='Macro fixed-budget precision',title='Fresh tabletop RGB-D candidate pool\nObject-bootstrap CI; shared candidates and fixed evaluation budget')
    ax.legend();fig.tight_layout();fig.savefig(out/'precision_at_k.png',dpi=180);plt.close(fig)
    print(json.dumps(dict(n_trials=len(data),pool_success=int(success.sum()),summary=summary,conclusion=report['conclusion']),indent=2),flush=True)
    return report
