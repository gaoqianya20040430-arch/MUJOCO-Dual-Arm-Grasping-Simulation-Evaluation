"""Frozen development pilot: predict every candidate first, then execute every one."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import mujoco
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bimanual_grasp.config import PROJECT_ROOT, SCENE_DIR, load_config
from bimanual_grasp.candidates import load_candidates
from bimanual_grasp.evaluator import CandidateEvaluator
from bimanual_grasp.perception.pair_feasibility import PairFeasibilityPreview
from bimanual_grasp.results import ResultLogger, StageRecorder, CANDIDATE_FIELDS, STAGE_FIELDS
from bimanual_grasp.runner import paired_noise_rng
from bimanual_grasp.scene import discover_freejoint_object, object_aabb_world, object_pose
from bimanual_grasp.sim import SimContext

CONFIG=PROJECT_ROOT/'config/pair_feasibility_eval.yaml'
POOL=PROJECT_ROOT/'results/scanned_objects/hybrid_soft'
SCENES=tuple('scene_gso_'+s for s in ('airplane','bottle','bowl','box','frypan','hammer','mouse','mug','rhino','scissors'))
POLICIES=('original','pads','reach','combined')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fresh_scene(scene,cfg,count):
    ctx=SimContext(SCENE_DIR/f'{scene}.xml',cfg)
    obj=discover_freejoint_object(ctx.model)
    ctx.settle(cfg.stage.settle_steps)
    p,r=object_pose(ctx.data,obj.body_id)
    lo,hi,center,_=object_aabb_world(ctx.model,ctx.data,obj.collision_geom_ids)
    cands,_=load_candidates(POOL/f'candidates_{scene}.npz',p,r,center)
    return ctx,obj,cands[:count],(lo,hi)


def run(out,smoke=False,seed=3,priority=False):
    if seed not in (1,2,3):
        raise ValueError('Only development seeds 1,2,3 are authorized by this tool')
    out=Path(out).resolve()
    if out.exists():
        raise FileExistsError(f'Output must be new: {out}')
    cfg=load_config(CONFIG)
    cfg.run.seed,cfg.run.headless=seed,True
    scenes=('scene_gso_mug','scene_gso_bowl','scene_gso_hammer') if smoke else SCENES
    count=3 if smoke else 40
    inputs={str(CONFIG):digest(CONFIG)}
    for scene in scenes:
        for p in (POOL/f'candidates_{scene}.npz',SCENE_DIR/f'{scene}.xml'):
            inputs[str(p)]=digest(p)
    code_files=[PROJECT_ROOT/'bimanual_grasp/perception/pair_feasibility.py',Path(__file__).resolve()]
    frozen=dict(phase='smoke' if smoke else 'development_pilot',milestone='M5 feasibility pilot after M1',
        command='python tools/run_pair_feasibility.py '+' '.join(sys.argv[1:]), config=cfg.to_dict(),
        inputs_sha256=inputs, code_sha256={str(p):digest(p) for p in code_files},
        candidate_sha256={s:inputs[str(POOL/f'candidates_{s}.npz')] for s in scenes},
        candidate_generation='Reuse first min(40,N) in each existing hybrid_soft NPZ; no generation, replenishment or outcome filtering.',
        scenes=list(scenes),seed=seed,repeat=0,max_candidates_per_scene=count,
        policies=['original','pads','reach_gate','combined_gate'] if priority else list(POLICIES),
        priority_gates=priority,k=[5,10],preview_timestep=cfg.control.control_freq**-1,
        ground='Original ground scenes unchanged; not a frozen M2 paper protocol.',
        preregistration=dict(
            primary='Macro fixed-budget Precision@5 and @10; missing candidate slots count as unsuccessful attempts; paired object bootstrap of policy-minus-original.',
            secondary='Available-slot precision, all-candidate hard-screen success retention/false rejection, collision rejection recall, reach rejection; all denominators included.',
            ranking='original ID; pads accepted first then ID; reach accepted first then normalized residual then ID; combined all 3 pass first, fewer failed components, residual, ID.',
            inference='2000 object-cluster bootstrap draws seed0 including zero-candidate objects; raw exact McNemar on same candidate hard-screen-and-success labels is descriptive with shared-init limitations.',
            support='Combined improves macro fixed-budget P@5 with paired object-bootstrap lower bound >0 and does not reduce P@10; exploratory development evidence only.',
            features='Only candidate poses,widths,robot geometry,initial joint state,planned trajectory and IK. No force/contact-success/execution outcomes.',
            completion='Save all predicted features before executing any trial. Execute even predicted rejects; never select evaluation samples by screen.',
            no_test='These ten objects were previously inspected; all are development objects. No heldout objects/seeds4001-4005.',
            scope='No lift/closure dynamics, no exact continuous full-arm sweep, no neural training, no 60-100 object benchmark claim.',
            budget='Stop if conservative forecast exceeds two hours; preserve partial run.'),
        mujoco_version=mujoco.__version__)
    out.mkdir(parents=True)
    if priority:
        frozen['phase']='smoke_priority' if smoke else 'frozen_priority_development_replication'
        frozen['preregistration']['ranking']='Accepted first then original candidate_id. No residual or failed-component-count tie-break.'
        frozen['preregistration']['support']='See parent replication protocol for pooled-by-object inference; do not choose a winning gate after observing outcomes.'
    (out/'run_config.json').write_text(json.dumps(frozen,indent=2),encoding='utf-8')
    predictions=[]
    t0=time.perf_counter()
    for scene in scenes:
        ctx,obj,cands,aabb=fresh_scene(scene,cfg,count)
        ctx.apply_qpos_noise(cfg.sampling.qpos_noise_std,paired_noise_rng(seed,scene,0))
        preview=PairFeasibilityPreview(ctx,obj,aabb)
        state=ctx.save_state()
        for i,c in enumerate(cands):
            row=dict(scene=scene,candidate_id=i,**preview.check(c))
            np.testing.assert_array_equal(ctx.save_state(),state)
            predictions.append(row)
            if (i+1)%10==0 or i==0:
                print(f'preview {scene} {i+1}/{len(cands)} {time.perf_counter()-t0:.1f}s',flush=True)
            if len(predictions)>=3:
                forecast=(time.perf_counter()-t0)/len(predictions)*(9 if smoke else 328)+2*(9 if smoke else 328)
                if forecast>7200:
                    raise RuntimeError('Estimated budget >2h; stop and request human decision')
    import pandas as pd
    pd.DataFrame(predictions).to_csv(out/'predictions.csv',index=False)
    # Prediction checkpoint is immutable once outcomes begin.
    prediction_hash=digest(out/'predictions.csv')
    (out/'prediction_checkpoint.json').write_text(json.dumps(dict(sha256=prediction_hash,n=len(predictions),
        elapsed_s=time.perf_counter()-t0,phase='All predictions saved; no trial outcomes observed yet.'),indent=2),encoding='utf-8')
    logger=ResultLogger(out)
    summaries={}
    try:
        for scene in scenes:
            ctx,obj,cands,aabb=fresh_scene(scene,cfg,count)
            initial=ctx.save_state()
            ev=CandidateEvaluator(ctx,obj,cfg,aabb)
            sink=logger.open_csv(scene,CANDIDATE_FIELDS)
            stages=logger.open_csv(scene+'_stage_metrics',STAGE_FIELDS)
            rows=[]
            for i,c in enumerate(cands):
                ctx.load_state(initial)
                ctx.apply_qpos_noise(cfg.sampling.qpos_noise_std,paired_noise_rng(seed,scene,0))
                ident=dict(scene=scene,object=scene.removeprefix('scene_'),object_body=obj.body_name,
                           method='feasibility_frozen_pool',candidate_id=i,repeat_id=0,trial_id=i)
                rec=StageRecorder(stages,ident,ctx.data,obj.body_id)
                started=time.perf_counter()
                metrics=ev.evaluate(c,rec)
                row=dict(ident,**c.to_row(),**metrics,wall_time_s=time.perf_counter()-started)
                sink.write(row); rows.append(row)
                if i==0 or (i+1)%10==0:
                    print(f'execute {scene} {i+1}/{len(cands)} success={sum(x["success"] for x in rows)} total={time.perf_counter()-t0:.1f}s',flush=True)
            sink.close(); stages.close()
            summaries[scene]=dict(n=len(rows),success=sum(x['success'] for x in rows))
            logger.save_json('summary',summaries)
        for p,h in inputs.items():
            if digest(p)!=h: raise RuntimeError(f'Input changed: {p}')
        if digest(out/'predictions.csv')!=prediction_hash: raise RuntimeError('Predictions changed after observing outcomes')
        logger.save_json('integrity',dict(inputs_unchanged=True,predictions_unchanged=True,
            n_predictions=len(predictions),elapsed_s=time.perf_counter()-t0))
    finally:
        logger.close()
    print(f'DONE {out}',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',required=True);p.add_argument('--smoke',action='store_true')
    p.add_argument('--seed',type=int,choices=(1,2,3),default=3)
    p.add_argument('--priority-gates',action='store_true')
    a=p.parse_args();run(a.out,a.smoke,a.seed,a.priority_gates)
