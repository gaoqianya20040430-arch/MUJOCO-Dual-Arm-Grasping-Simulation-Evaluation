"""Frozen tabletop transfer baseline, using existing object-frame candidates.

No source assets or existing runs are modified. Python network/subprocess guard
is installed by the CLI before scientific dependencies are imported.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from offline_guard import require_host_optout,check_event


def run(geometry,out,smoke=False,seed=1):
    if seed not in (1,2,3):raise ValueError('Development seeds only')
    out,geometry=Path(out).resolve(),Path(geometry).resolve()
    if out.exists():raise FileExistsError(f'Output must be new: {out}')
    require_host_optout(os.environ)
    import numpy as np
    import pandas as pd
    import mujoco
    from run_pair_feasibility import CONFIG,POOL,SCENES,digest
    from bimanual_grasp.config import load_config,PROJECT_ROOT
    from bimanual_grasp.sim import SimContext
    from bimanual_grasp.scene import discover_freejoint_object,object_pose,object_aabb_world
    from bimanual_grasp.candidates import load_candidates
    from bimanual_grasp.runner import paired_noise_rng
    from bimanual_grasp.perception.pair_feasibility import PairFeasibilityPreview
    from bimanual_grasp.evaluator import CandidateEvaluator
    from bimanual_grasp.results import ResultLogger,StageRecorder,CANDIDATE_FIELDS,STAGE_FIELDS

    manifest=json.loads(geometry.read_text(encoding='utf-8'))
    if not manifest['all_qualified']:raise ValueError('Tabletop geometry not qualified')
    scene_paths={r['scene']:Path(r['scene_path']) for r in manifest['scenes']}
    if set(scene_paths)!=set(SCENES):raise ValueError('Expected all ten development objects, including empty pools')
    for r in manifest['scenes']:
        for field in ('scene','object'):
            if digest(r[field+'_path'])!=r[field+'_sha256']:raise ValueError('Generated XML changed since qualification')
    inputs=dict(manifest['protocol']['inputs_sha256'])
    for path in geometry.parent.glob('*.xml'):inputs[str(path)]=digest(path)
    inputs[str(geometry)]=digest(geometry)
    for path,h in inputs.items():
        if digest(path)!=h:raise ValueError(f'Geometry/source input changed: {path}')
    cfg=load_config(CONFIG);cfg.run.seed=seed;cfg.run.headless=True
    scenes=('scene_gso_box','scene_gso_mug','scene_gso_bowl') if smoke else tuple(SCENES)
    limit=3 if smoke else 40
    codes=[Path(__file__).resolve(),Path(__file__).with_name('offline_guard.py').resolve(),
           PROJECT_ROOT/'bimanual_grasp/perception/pair_feasibility.py']
    frozen=dict(phase='TABLETOP_SMOKE' if smoke else 'TABLETOP_TRANSFER_BASELINE_DEVELOPMENT',
        command='python tools/run_tabletop_baseline.py '+' '.join(sys.argv[1:]),config=cfg.to_dict(),
        geometry_manifest=str(geometry),geometry_sha256=digest(geometry),inputs_sha256=inputs,
        code_sha256={str(p):digest(p) for p in codes},
        candidate_sha256={s:digest(POOL/f'candidates_{s}.npz') for s in scenes},
        generation='Existing hybrid_soft first min(40,N), rebased from object frame to new settled tabletop pose; no perception regeneration.',
        scenes=list(scenes),seed=seed,repeat=0,limit=limit,policies=['original','pads','reach_gate','combined_gate'],k=[5,10],
        environment=dict(support='tabletop',height_m=.20,size_m=[.80,.70],center_xy=[0,.65]),
        preregistration=dict(
            primary='Establish all-candidate physical success n/N and per-object coverage for the new tabletop task.',
            secondary='Fixed-budget P@5/P@10 for unchanged source-preserving V2 gates; paired bootstrap over ten objects, 5000 draws seed0.',
            support='Combined-gate P@5 difference CI lower bound >0 and P@10 difference>=0 on this development pilot only.',
            label_protocol='All predictions saved before any executions; execute rejects too; keep every failure.',
            baseline='Same strict reach/collision controller as ground, no default changes. Do not mix tabletop and ground results or call environment changes a method improvement.',
            caveats='Ten seen objects; seed1 development only; legacy object-frame grasps reused, not a newly sensed tabletop candidate pipeline.',
            no_test='No heldout objects or seeds4001-4005. Full M2 object catalog/split is not frozen.',
            smoke='First three candidates of box,mug,bowl, separate output; smoke excluded from formal totals.',
            budget='Stop if total forecast exceeds2h; no outcome-driven threshold or scene tuning.'),
        inherited_shell_telemetry_optout=os.environ['POWERSHELL_TELEMETRY_OPTOUT'],mujoco_version=mujoco.__version__)
    out.mkdir(parents=True);(out/'run_config.json').write_text(json.dumps(frozen,indent=2),encoding='utf-8')
    def fresh(scene):
        ctx=SimContext(scene_paths[scene],cfg);obj=discover_freejoint_object(ctx.model)
        ctx.settle(cfg.stage.settle_steps)
        p,r=object_pose(ctx.data,obj.body_id)
        lo,hi,center,_=object_aabb_world(ctx.model,ctx.data,obj.collision_geom_ids)
        cands,_=load_candidates(POOL/f'candidates_{scene}.npz',p,r,center)
        return ctx,obj,cands[:limit],(lo,hi)
    started=time.perf_counter();predictions=[]
    for scene in scenes:
        ctx,obj,cands,aabb=fresh(scene)
        ctx.apply_qpos_noise(cfg.sampling.qpos_noise_std,paired_noise_rng(seed,scene,0))
        state=ctx.save_state();preview=PairFeasibilityPreview(ctx,obj,aabb)
        for i,c in enumerate(cands):
            predictions.append(dict(scene=scene,candidate_id=i,**preview.check(c)))
            np.testing.assert_array_equal(state,ctx.save_state())
            if i==0 or (i+1)%10==0:print(f'preview {scene} {i+1}/{len(cands)} total={time.perf_counter()-started:.1f}s',flush=True)
            if len(predictions)>=3 and (time.perf_counter()-started)/len(predictions)*(9 if smoke else 328)+2*(9 if smoke else 328)>7200:
                raise RuntimeError('Budget forecast exceeds2h; stop for human decision')
    if any(any(tag in r['preview_error'] for tag in ('OfflineViolation','ModuleNotFoundError','ImportError','FileNotFoundError')) for r in predictions):
        pd.DataFrame(predictions).to_csv(out/'predictions_failed.csv',index=False)
        raise RuntimeError('Environment/guard errors: do not count them as grasp outcomes')
    pd.DataFrame(predictions).to_csv(out/'predictions.csv',index=False)
    checkpoint=digest(out/'predictions.csv')
    (out/'prediction_checkpoint.json').write_text(json.dumps(dict(sha256=checkpoint,n=len(predictions),
        elapsed_s=time.perf_counter()-started,phase='All predictions frozen before grasp execution'),indent=2),encoding='utf-8')
    logger=ResultLogger(out);summaries={}
    try:
        for scene in scenes:
            ctx,obj,cands,aabb=fresh(scene);initial=ctx.save_state();ev=CandidateEvaluator(ctx,obj,cfg,aabb)
            sink=logger.open_csv(scene,CANDIDATE_FIELDS);stages=logger.open_csv(scene+'_stage_metrics',STAGE_FIELDS)
            rows=[]
            for i,c in enumerate(cands):
                ctx.load_state(initial);ctx.apply_qpos_noise(cfg.sampling.qpos_noise_std,paired_noise_rng(seed,scene,0))
                ident=dict(scene=scene,object=scene.removeprefix('scene_'),object_body=obj.body_name,
                           method='tabletop_frozen_hybrid',candidate_id=i,repeat_id=0,trial_id=i)
                rec=StageRecorder(stages,ident,ctx.data,obj.body_id);t=time.perf_counter()
                metrics=ev.evaluate(c,rec)
                row=dict(ident,**c.to_row(),**metrics,wall_time_s=time.perf_counter()-t)
                sink.write(row);rows.append(row)
                if i==0 or (i+1)%10==0:print(f'execute {scene} {i+1}/{len(cands)} success={sum(r["success"] for r in rows)} total={time.perf_counter()-started:.1f}s',flush=True)
                if metrics.get('fail_stage')=='exception' or 'OfflineViolation' in str(metrics.get('fail_reason','')):
                    raise RuntimeError('Runtime/guard exception; stop without reporting a complete baseline')
            sink.close();stages.close();summaries[scene]=dict(n=len(rows),success=sum(r['success'] for r in rows))
            logger.save_json('summary',summaries)
        for path,h in inputs.items():
            if digest(path)!=h:raise ValueError('Input changed during baseline')
        for path,h in frozen['code_sha256'].items():
            if digest(path)!=h:raise ValueError('Code changed during baseline')
        if digest(out/'predictions.csv')!=checkpoint:raise ValueError('Prediction changed after outcome')
        logger.save_json('integrity',dict(inputs_unchanged=True,predictions_unchanged=True,code_unchanged=True,
            n_predictions=len(predictions),elapsed_s=time.perf_counter()-started))
    finally:logger.close()
    print(f'DONE {out}',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--geometry',required=True);p.add_argument('--out',required=True)
    p.add_argument('--seed',type=int,choices=(1,2,3),default=1);p.add_argument('--smoke',action='store_true');args=p.parse_args()
    require_host_optout(os.environ);sys.addaudithook(check_event)
    run(args.geometry,args.out,args.smoke,args.seed)
