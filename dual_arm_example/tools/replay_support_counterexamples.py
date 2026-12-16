"""Posthoc diagnostic replays of deterministic support-screen counterexamples.

Read-only tracing and rendering; original evaluator, guards, and settings remain.
These selected replays are not new independent performance observations.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def run(source,out):
    import mujoco
    import numpy as np
    import pandas as pd
    from run_pair_feasibility import CONFIG,digest
    from bimanual_grasp.config import load_config
    from bimanual_grasp.sim import SimContext
    from bimanual_grasp.scene import discover_freejoint_object,object_pose,object_aabb_world
    from bimanual_grasp.candidates import load_candidates
    from bimanual_grasp.evaluator import CandidateEvaluator
    from bimanual_grasp.results import StageRecorder
    from bimanual_grasp.runner import paired_noise_rng
    from bimanual_grasp.geometry import rotation_angle
    from bimanual_grasp.perception.support_surface import SupportSurfaceScreen,support_box
    from types import SimpleNamespace
    source,out=Path(source).resolve(),Path(out).resolve()
    if out.exists():raise FileExistsError('Output must be new')
    if json.loads((source/'progress.json').read_text())['phase']!='COMPLETE':raise ValueError('Source incomplete')
    cp=json.loads((source/'run_config.json').read_text());gm=json.loads(Path(cp['geometry']).read_text());mapping={r['scene']:r['scene_path'] for r in gm['scenes']}
    all_data=pd.read_csv(source/'analysis/all_trials.csv');data=all_data[all_data.seed==1].sort_values(['scene','candidate_id'])
    chosen=[]
    rejected=data[(data.success==1)&~data.support_accept]
    for _,g in rejected.groupby('scene'):chosen.append(dict(g.iloc[0],diagnostic='false_rejected_success'))
    missed=data[data.support_accept&data.fail_reason.fillna('').str.contains('work_table')]
    if len(missed):chosen.append(dict(missed.iloc[0],diagnostic='accepted_table_collision'))
    frozen={str(p):digest(p) for p in [source/'analysis/all_trials.csv',source/'run_config.json',CONFIG,Path(__file__).resolve()]}
    frozen.update(cp['inputs_sha256']);frozen.update(cp['code_sha256'])
    frozen.update({str(p):digest(p) for p in (source/'dataset').iterdir() if p.is_file()})
    out.mkdir(parents=True)
    protocol=dict(phase='POSTHOC_COUNTEREXAMPLE_REPLAY',command='python tools/replay_support_counterexamples.py '+' '.join(sys.argv[1:]),inputs_sha256=frozen,
        selection='Seed1 first candidate ID in each false-rejected-success object; plus first accepted-table-collision globally. No cherry-picked rendering or threshold adjustment.',
        selected=[dict(scene=r['scene'],candidate_id=int(r['candidate_id']),seed=1,diagnostic=r['diagnostic']) for r in chosen],
        candidate_sha256=json.loads((source/'seed1/run_config.json').read_text())['candidate_sha256'],
        limitation='Read-only control-tick tracing, not every physics substep. Selected descriptive replays excluded from performance counts.')
    (out/'run_config.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8');summaries=[];pictures=[]
    def render(ctx):
        cam=mujoco.MjvCamera();cam.lookat[:]=[0,.65,.26];cam.distance=1.15;cam.azimuth=90;cam.elevation=-30
        with mujoco.Renderer(ctx.model,height=360,width=600) as renderer:
            renderer.update_scene(ctx.data,camera=cam);return renderer.render().copy()
    for selected in chosen:
        scene=selected['scene'];i=int(selected['candidate_id']);cfg=load_config(CONFIG);cfg.run.seed=1;cfg.run.headless=True
        ctx=SimContext(mapping[scene],cfg);ctx.settle(cfg.stage.settle_steps);obj=discover_freejoint_object(ctx.model)
        pos,rot=object_pose(ctx.data,obj.body_id);lo,hi,center,_=object_aabb_world(ctx.model,ctx.data,obj.collision_geom_ids)
        cands,meta=load_candidates(source/f'dataset/candidates_{scene}.npz',pos,rot,center);cand=cands[i]
        ctx.apply_qpos_noise(cfg.sampling.qpos_noise_std,paired_noise_rng(1,scene,0));evaluator=CandidateEvaluator(ctx,obj,cfg,(lo,hi));trace=[];snapshots={}
        table=int(ctx.model.geom('work_table_top').id);pads=np.concatenate([ctx.left.fingertip_ids,ctx.right.fingertip_ids])
        initial=render(ctx);original_step=ctx.step
        def traced_step(tasks,gripper):
            try:return original_step(tasks,gripper)
            finally:
                d,m=ctx.data,ctx.model
                row=dict(stage=evaluator._stage_name,sim_time=float(d.time),gripper_command=float(gripper),
                    min_pad_table_distance=min(float(mujoco.mj_geomDistance(m,d,int(g),table,1.,None)) for g in pads),
                    object_z=float(d.xpos[obj.body_id,2]))
                for side,arm,target,R in [('left',ctx.left,cand.left_pos_w,cand.left_rot_w),('right',ctx.right,cand.right_pos_w,cand.right_rot_w)]:
                    p,r=arm.site_pose(d);row[side+'_final_target_position_error_m']=float(np.linalg.norm(p-target));row[side+'_final_target_angle_error_deg']=float(np.degrees(rotation_angle(r,R)))
                    for stem in ('left_outer_knuckle','right_outer_knuckle'):
                        j=m.joint(stem+'_joint_ur5'+side);row[side+'_'+stem+'_rad']=float(d.qpos[j.qposadr[0]])
                trace.append(row)
        ctx.step=traced_step
        class DiagnosticRecorder(StageRecorder):
            def record(self,idx,name,ok,reason='',**fields):
                super().record(idx,name,ok,reason,**fields)
                if idx in (2,3):snapshots[idx]=render(ctx)
        start=time.monotonic();metrics=evaluator.evaluate(cand,DiagnosticRecorder(None,{},ctx.data,obj.body_id));elapsed=time.monotonic()-start
        if int(metrics['success'])!=int(selected['success']) or str(metrics['fail_reason'] or '')!=str(selected['fail_reason'] if pd.notna(selected['fail_reason']) else ''):raise ValueError('Replay outcome differs from source')
        f=pd.DataFrame(trace);f.to_csv(out/f'{scene}_id{i}_trace.csv',index=False)
        per=[]
        for stage,g in f.groupby('stage',sort=False):
            per.append(dict(stage=stage,n_ticks=len(g),min_pad_table_distance=float(g.min_pad_table_distance.min()),
                end_position_error_m=max(float(g.iloc[-1][s+'_final_target_position_error_m']) for s in ('left','right')),
                end_rotation_error_deg=max(float(g.iloc[-1][s+'_final_target_angle_error_deg']) for s in ('left','right'))))
        record=dict(scene=scene,candidate_id=i,seed=1,diagnostic=selected['diagnostic'],predicted_stage=selected['support_stage'],
            success=int(metrics['success']),fail_reason=metrics['fail_reason'],lift_height=float(metrics['lift_height']),hold_duration=float(metrics['hold_duration']),
            source_outcome_reproduced=True,elapsed_s=elapsed,stages=per)
        summaries.append(record);pictures.append((record,initial,snapshots.get(2,render(ctx)),render(ctx)))
        print(json.dumps(record,indent=2),flush=True)
    for p,h in frozen.items():
        if digest(p)!=h:raise ValueError('Source changed')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(len(pictures),3,figsize=(12,3*len(pictures)),squeeze=False)
    for row,(r,*frames) in enumerate(pictures):
        for col,(frame,label) in enumerate(zip(frames,['initial','approach checkpoint','final'])):
            axes[row,col].imshow(frame);axes[row,col].axis('off');axes[row,col].set_title(f"{r['scene'].removeprefix('scene_gso_')} #{r['candidate_id']} {label}",fontsize=10)
    fig.suptitle('Selected support-screen counterexamples; original guarded execution',fontsize=12);fig.tight_layout();fig.savefig(out/'counterexample_replays.png',dpi=160);plt.close(fig)
    (out/'analysis.json').write_text(json.dumps(dict(status='COMPLETE_DIAGNOSTIC_REPLAY',n_replays=len(summaries),replays=summaries,
        caveat='Posthoc selected diagnostics, not independent new trials or causal proof.'),indent=2),encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--campaign',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    from offline_guard import require_host_optout,check_event
    require_host_optout(os.environ);sys.addaudithook(check_event)
    run(a.campaign,a.out)
