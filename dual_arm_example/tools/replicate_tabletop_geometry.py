"""Fixed-prediction development seed3 replication; never refits the model."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def validate(source,head,out):
    from run_pair_feasibility import SCENES,digest
    if out.exists():raise FileExistsError('Output must be new')
    cfg=json.loads((source/'run_config.json').read_text())
    if cfg['seeds']!=[1,2] or set(cfg['scenes'])!=set(SCENES):raise ValueError('Only known development objects and seeds allowed')
    if json.loads((source/'progress.json').read_text())['phase']!='COMPLETE':raise ValueError('Source incomplete')
    report=json.loads((head/'analysis.json').read_text())
    if report['status']!='COMPLETE_DEVELOPMENT_LOPO' or report['n_folds']!=10:raise ValueError('Model incomplete')
    hp=json.loads((head/'run_config.json').read_text())
    if Path(hp['source_campaign']).resolve()!=source:raise ValueError('Model/source mismatch')
    if digest(source/'run_config.json')!=hp['source_config_sha256']:raise ValueError('Source protocol changed')
    for p,h in hp['source_files_sha256'].items():
        if digest(p)!=h:raise ValueError('Geometry data changed')
    if digest(head/'oof_predictions.csv')!=report['prediction_sha256']:raise ValueError('Predictions changed')
    models=json.loads((head/'models.json').read_text())
    for scene,audit in models['folds'].items():
        if set(audit['training_objects'])!=set(SCENES)-{scene}:raise ValueError('Training object leakage')
    for p,h in {**cfg['inputs_sha256'],**cfg['code_sha256']}.items():
        if digest(p)!=h:raise ValueError('Source code/assets changed')
    return cfg


def summarize(data,scenes):
    import numpy as np
    import pandas as pd
    from analyze_pair_feasibility import cluster_ci
    from analyze_tabletop_sensing import selected_records
    rows=[];selections=[]
    for scene in scenes:
        records=data[data.scene==scene].to_dict('records')
        for policy in ('raw','support','pair_support','geometry_lr'):
            for k in (5,10,40):
                chosen=sorted(records,key=lambda r:(-r['probability'],r['candidate_id']))[:k] if policy=='geometry_lr' else selected_records(records,policy,k)
                hits=sum(int(r['success']) for r in chosen)
                rows.append(dict(scene=scene,policy=policy,k=k,success=hits,available=len(chosen),precision=hits/k))
                selections.extend(dict(scene=scene,policy=policy,k=k,rank=i+1,candidate_id=r['candidate_id'],success=int(r['success'])) for i,r in enumerate(chosen))
    per=pd.DataFrame(rows);draws=np.random.default_rng(0).integers(0,len(scenes),(5000,len(scenes)));summary=[]
    for policy in ('raw','support','pair_support','geometry_lr'):
        for k in (5,10,40):
            g=per[(per.policy==policy)&(per.k==k)].set_index('scene').loc[scenes]
            b=per[(per.policy=='raw')&(per.k==k)].set_index('scene').loc[scenes]
            v=g.precision.to_numpy();delta=v-b.precision.to_numpy()
            summary.append(dict(policy=policy,k=k,success=int(g.success.sum()),fixed_slots=k*len(scenes),precision=float(v.mean()),ci95=cluster_ci(v,draws),delta=float(delta.mean()),delta_ci95=cluster_ci(delta,draws)))
    primary={r['k']:r for r in summary if r['policy']=='geometry_lr'}
    return dict(status='COMPLETE_DEVELOPMENT_SEED3_REPLICATION',n_trials=len(data),n_stage_rows=5*len(data),pool_success=int(data.success.sum()),summary=summary,
        primary_supported=bool(primary[5]['delta_ci95'][0]>0 and primary[10]['delta']>=0),
        caveat='Same known development objects/candidate pool, new initialization seed only. No refitting, no M6 claim.'),per,selections


def run(source,head,out,smoke=False):
    from offline_guard import require_host_optout
    require_host_optout(os.environ)
    import numpy as np
    import pandas as pd
    from run_pair_feasibility import digest
    from bimanual_grasp.config import load_config
    from bimanual_grasp.sim import SimContext
    from bimanual_grasp.scene import discover_freejoint_object,object_pose,object_aabb_world
    from bimanual_grasp.candidates import load_candidates
    from bimanual_grasp.evaluator import CandidateEvaluator
    from bimanual_grasp.results import ResultLogger,StageRecorder,CANDIDATE_FIELDS,STAGE_FIELDS
    from bimanual_grasp.runner import paired_noise_rng
    source,head,out=Path(source).resolve(),Path(head).resolve(),Path(out).resolve()
    cp=validate(source,head,out)
    gm=json.loads(Path(cp['geometry']).read_text());mapping={r['scene']:r['scene_path'] for r in gm['scenes']}
    scenes=['scene_gso_box'] if smoke else cp['scenes'];limit=2 if smoke else 80
    config_path=next(p for p in cp['inputs_sha256'] if p.endswith('pair_feasibility_eval.yaml'))
    cfg=load_config(config_path);cfg.run.seed=3;cfg.run.headless=True
    frozen={str(p):digest(p) for p in (source/'dataset').iterdir() if p.is_file()}
    frozen.update({str(p):digest(p) for p in [head/'oof_predictions.csv',head/'models.json',head/'run_config.json',head/'analysis.json',Path(__file__).resolve()]})
    frozen.update(cp['inputs_sha256']);frozen.update(cp['code_sha256'])
    prediction=pd.read_csv(head/'oof_predictions.csv')
    if prediction.duplicated(['scene','candidate_id']).any() or not np.isfinite(prediction.probability).all():raise ValueError('Invalid predictions')
    protocol=dict(phase='SMOKE' if smoke else 'FROZEN_DEVELOPMENT_SEED3_REPLICATION',seed=3,scenes=scenes,source_campaign=str(source),source_head=str(head),
        reason='Check fixed LOPO ranking under another permitted development initialization; no training or threshold change after seed2.',
        command='python tools/replicate_tabletop_geometry.py '+' '.join(sys.argv[1:]),
        candidate_sha256=json.loads((head/'run_config.json').read_text())['candidate_sha256'],inputs_sha256=frozen,
        candidate_generation_command=cp['command'],config=cfg.to_dict(),
        primary='geometry_lr minus raw fixed-budget P@5: object-bootstrap5000 seed0 CI lower>0; P@10 delta>=0.',
        secondary=['support','pair_support'],k=[5,10,40],max_trials=2 if smoke else 800,budget_seconds=1800,
        no_test='Known ten development objects and seed3 only. No neural encoder or unseen-object claim.')
    out.mkdir(parents=True);(out/'run_config.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    prediction.to_csv(out/'frozen_predictions.csv',index=False)
    frozen[str(out/'frozen_predictions.csv')]=digest(out/'frozen_predictions.csv')
    (out/'prediction_checkpoint.json').write_text(json.dumps(dict(sha256=frozen[str(out/'frozen_predictions.csv')],phase='Before seed3 physical trials'),indent=2),encoding='utf-8')
    start=time.monotonic();logger=ResultLogger(out);counts={};frames=[]
    try:
        for scene in scenes:
            ctx=SimContext(mapping[scene],cfg);obj=discover_freejoint_object(ctx.model);ctx.settle(cfg.stage.settle_steps)
            pos,rot=object_pose(ctx.data,obj.body_id);lo,hi,center,_=object_aabb_world(ctx.model,ctx.data,obj.collision_geom_ids)
            cands,_=load_candidates(source/f'dataset/candidates_{scene}.npz',pos,rot,center);cands=cands[:limit]
            initial=ctx.save_state();evaluator=CandidateEvaluator(ctx,obj,cfg,(lo,hi));rows=[]
            sink=logger.open_csv(scene,CANDIDATE_FIELDS);stages=logger.open_csv(scene+'_stage_metrics',STAGE_FIELDS)
            for i,c in enumerate(cands):
                if time.monotonic()-start>1800:raise RuntimeError('Replication time budget exhausted')
                (out/'progress.json').write_text(json.dumps(dict(phase='execution',scene=scene,candidate=i,elapsed_s=time.monotonic()-start)),encoding='utf-8')
                ctx.load_state(initial);ctx.apply_qpos_noise(cfg.sampling.qpos_noise_std,paired_noise_rng(3,scene,0))
                ident=dict(scene=scene,object=scene.removeprefix('scene_'),object_body=obj.body_name,method='fixed_tabletop_pool_seed3',candidate_id=i,repeat_id=0,trial_id=i)
                recorder=StageRecorder(stages,ident,ctx.data,obj.body_id);t=time.perf_counter();metrics=evaluator.evaluate(c,recorder)
                row=dict(ident,**c.to_row(),**metrics,wall_time_s=time.perf_counter()-t);sink.write(row);rows.append(row)
                if 'OfflineViolation' in str(metrics.get('fail_reason','')):raise RuntimeError('Guard violation')
                if i==0 or (i+1)%20==0:print(f'seed3 {scene} {i+1}/{len(cands)} success={sum(r["success"] for r in rows)} elapsed={time.monotonic()-start:.0f}s',flush=True)
            sink.close();stages.close();counts[scene]=dict(n=len(rows),success=sum(r['success'] for r in rows));logger.save_json('summary',counts)
            d=pd.read_csv(out/f'{scene}.csv');st=pd.read_csv(out/f'{scene}_stage_metrics.csv')
            if len(st)!=5*len(d) or set(d.candidate_id)!=set(range(len(cands))):raise ValueError('Incomplete execution')
            for i in range(len(d)):
                if st[st.candidate_id==i].stage_idx.tolist()!=[1,2,3,4,5]:raise ValueError('Incomplete stages')
            f=pd.read_csv(source/f'dataset/features_{scene}.csv')
            d=d.merge(f,on=['scene','candidate_id'],validate='one_to_one').merge(prediction,on=['scene','candidate_id'],validate='one_to_one')
            if len(d)!=len(cands):raise ValueError('Prediction/feature identity mismatch')
            frames.append(d)
        for p,h in frozen.items():
            if digest(p)!=h:raise ValueError('Frozen input changed: '+p)
        data=pd.concat(frames,ignore_index=True);report,per,selections=summarize(data,scenes)
        report['phase']=protocol['phase'];report['per_object']=counts
        logger.save_json('analysis',report);logger.save_json('integrity',dict(complete=True,n_trials=len(data),inputs_unchanged=True))
        data.to_csv(out/'all_trials.csv',index=False);per.to_csv(out/'per_object.csv',index=False);pd.DataFrame(selections).to_csv(out/'selections.csv',index=False)
        logger.save_json('progress',dict(phase='COMPLETE',elapsed_s=time.monotonic()-start,n_trials=len(data)))
        print(json.dumps(report,indent=2),flush=True)
    finally:logger.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--campaign',required=True);p.add_argument('--head',required=True);p.add_argument('--out',required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args()
    from offline_guard import require_host_optout,check_event
    require_host_optout(os.environ);sys.addaudithook(check_event)
    existed=Path(a.out).exists()
    try:run(a.campaign,a.head,a.out,a.smoke)
    except Exception as exc:
        if not existed and Path(a.out).exists():(Path(a.out)/'STOP.json').write_text(json.dumps(dict(complete=False,reason=f'{type(exc).__name__}: {exc}')),encoding='utf-8')
        raise
