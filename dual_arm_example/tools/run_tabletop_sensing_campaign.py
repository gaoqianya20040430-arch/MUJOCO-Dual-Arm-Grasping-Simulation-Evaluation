"""Bounded autonomous development campaign: fresh RGB-D -> support gates -> trials.

No downloads, installation, heldout testing, changed defaults or git operations.
Every candidate in a fixed pool is executed, including predicted rejects.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from offline_guard import require_host_optout,check_event


def campaign(geometry,out,smoke=False):
    out,geometry=Path(out).resolve(),Path(geometry).resolve()
    if out.exists():raise FileExistsError('Output must be new')
    require_host_optout(os.environ)
    import numpy as np
    import pandas as pd
    import mujoco
    from run_pair_feasibility import CONFIG,SCENES,digest
    from bimanual_grasp.config import PROJECT_ROOT,load_config
    from bimanual_grasp.sim import SimContext
    from bimanual_grasp.scene import discover_freejoint_object,object_pose,object_aabb_world
    from bimanual_grasp.candidates import GraspCandidate,save_candidates,load_candidates
    from bimanual_grasp.perception.camera import render_views,DEFAULT_VIEWS
    from bimanual_grasp.perception.pointcloud import fuse_views
    from bimanual_grasp.perception.preprocess import crop_box,ransac_plane,process_object_cloud
    from bimanual_grasp.perception.shape_model import build_shape_model
    from bimanual_grasp.perception.grasp_sampler import GripperGeometry,SamplerParams,sample_single_grasps
    from bimanual_grasp.perception.pairing import PairParams,pair_grasps
    from bimanual_grasp.perception.pair_collision import PadPairScreen
    from bimanual_grasp.perception.support_surface import SupportSurfaceScreen,support_box
    from bimanual_grasp.perception.surface_geometry import multiscale_geometry
    from bimanual_grasp.evaluator import CandidateEvaluator
    from bimanual_grasp.results import ResultLogger,StageRecorder,CANDIDATE_FIELDS,STAGE_FIELDS
    from bimanual_grasp.runner import paired_noise_rng
    from analyze_pair_feasibility import cluster_ci,exact_mcnemar

    gm=json.loads(geometry.read_text(encoding='utf-8'))
    if not gm['all_qualified']:raise ValueError('Geometry unqualified')
    mapping={r['scene']:Path(r['scene_path']) for r in gm['scenes']}
    if set(mapping)!=set(SCENES):raise ValueError('Only the ten seen development objects are allowed')
    scenes=('scene_gso_box','scene_gso_mug','scene_gso_bowl') if smoke else tuple(SCENES)
    seeds=(1,) if smoke else (1,2)
    pool_size=80;budget=40;limit=3 if smoke else pool_size
    policies=('raw','support','pair_support')
    cfg=load_config(CONFIG);cfg.run.headless=True
    inputs={str(geometry):digest(geometry),str(CONFIG):digest(CONFIG)}
    inputs.update(gm['protocol']['inputs_sha256'])
    for p in geometry.parent.glob('*.xml'):inputs[str(p)]=digest(p)
    for p,h in inputs.items():
        if digest(p)!=h:raise ValueError('Geometry/source input changed')
    code_paths=[Path(__file__).resolve(),PROJECT_ROOT/'bimanual_grasp/perception/support_surface.py',Path(__file__).with_name('offline_guard.py'),Path(__file__).with_name('analyze_tabletop_sensing.py')]
    codes={str(p):digest(p) for p in code_paths}
    protocol=dict(phase='SMOKE' if smoke else 'FROZEN_TABLETOP_SENSING_CAMPAIGN',
        command='python tools/run_tabletop_sensing_campaign.py '+' '.join(sys.argv[1:]),
        geometry=str(geometry),inputs_sha256=inputs,code_sha256=codes,seeds=list(seeds),scenes=list(scenes),config=cfg.to_dict(),
        sensing=dict(lookat=[0,.6,.24],distance=.6,width=640,height=480,views=DEFAULT_VIEWS,
            object_mask='Simulator segmentation, privileged best-case; not learned segmentation',voxel_m=.003,
            object_roi=[[-.35,.25,.197],[.35,.95,.60]],normal_and_shape='Existing PCA/patch pipeline, 40 patches',
            sampler_seed=0,n_single_sampling_seeds=800,support_plane_seed=123,
            support_fit='Unmasked RGB-D cloud, voxel5mm, ROI x[-.4,.4],y[.3,1.0],z[.14,.26], RANSAC4mm/200 iterations',
            support_gate='nz>=.95, >=100 inliers, fraction>=.3, fitted height within30mm of calibration .2m; no fallback',
            support_dimensions='Calibrated .8x.7m, thickness.04m; plane pose is fitted from depth',
            screen='Enabled FK fingertip boxes, synchronous straight approach sweep plus nine sampled closure states truncated by sensed width; SAT margin1mm',
            limitations='No palms/arms/table legs, no continuous rotating sweep, no actuator dynamics; execution guards unchanged'),
        generation=dict(fixed_pool=pool_size,selection_budget=budget,no_replenishment=True,
            variants='raw first40; support accepted first40; pair_support table+inter-pad accepted first40, all preserve upstream order',
            evaluate='Every fixed-pool candidate, including rejects, for BOTH seeds; smoke first3 only',
            empty_scenes='Retain zero candidates without relaxing thresholds; budget slots remain in aggregate denominators'),
        inference=dict(primary='support minus raw fixed-budget P@5; P@10 nondecrease',
            support_condition='P@5 paired object-bootstrap CI lower>0, P@10 difference>=0, each seed nonnegative on both metrics',
            bootstrap='5000 draws seed0; average seeds within object before resampling10 objects',
            hard_screen='Same-candidate success retention and false rejection; exact McNemar descriptive only due to dependence',
            no_test='Known development objects and seeds1/2 only; never seeds4001-4005',
            legacy='Do not pool with legacy transferred candidates or attribute sensing changes solely to support filter'),
        budget_seconds=6600,max_new_trials=9 if smoke else 1600,usage_limit_reading='Unavailable; no claim to exhaust account quota')
    out.mkdir(parents=True);(out/'run_config.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    dataset=out/'dataset';dataset.mkdir();start=time.monotonic()
    def checkpoint(phase,**details):
        (out/'progress.json').write_text(json.dumps(dict(phase=phase,elapsed_s=time.monotonic()-start,**details),indent=2),encoding='utf-8')
        if time.monotonic()-start>6600:raise RuntimeError('Pre-registered budget exhausted; preserve partial results')
    generation=[]
    for scene in scenes:
        checkpoint('generation',scene=scene)
        ctx=SimContext(mapping[scene],cfg);ctx.settle(cfg.stage.settle_steps)
        model,data=ctx.model,ctx.data;obj=discover_freejoint_object(model);pos,rot=object_pose(data,obj.body_id)
        views=render_views(model,data,np.array([0.,.6,.24]),.6,DEFAULT_VIEWS,640,480)
        masks=[np.isin(v.seg_geom,obj.geom_ids) for v in views]
        full,_,_=fuse_views(views,None,.005)
        support_pts,_=crop_box(full,np.array([-.4,.3,.14]),np.array([.4,1.,.26]))
        n,d,inliers=ransac_plane(support_pts,thresh=.004,iters=200,rng=np.random.default_rng(123))
        if n is None:raise RuntimeError(f'No support plane: {scene}')
        if n[2]<0:n,d=-n,-d
        fitted_height=float(-(n[0]*0+n[1]*.65+d)/n[2])
        if n[2]<.95 or int(inliers.sum())<100 or inliers.mean()<.3 or abs(fitted_height-.2)>.03:
            raise RuntimeError(f'Support-plane qualification failed: {scene}; do not tune thresholds')
        fused,colors,raw_n=fuse_views(views,masks,.003)
        rng=np.random.default_rng(0)
        points,normals,curvature,plog=process_object_cloud(fused,dict(roi_lo=np.array([-.35,.25,.197]),roi_hi=np.array([.35,.95,.6]),ground_z=fitted_height,ransac=False,cluster=True),rng)
        np.savez_compressed(dataset/f'observations_{scene}.npz',rgb=np.stack([v.rgb for v in views]),depth=np.stack([v.depth for v in views]),
            K=np.stack([v.K for v in views]),T_wc=np.stack([v.T_wc for v in views]),object_masks=np.stack(masks))
        cands=[];decisions=[];singles=[];pstats={};shape=None
        if len(points)>=30:
            shape=build_shape_model(points,normals,40,rng=rng)
            sp=SamplerParams(n_seeds=800,ground_z=fitted_height)
            singles=sample_single_grasps(points,normals,shape,GripperGeometry(),sp,rng)
            pp=PairParams(n_pairs=pool_size,pregrasp_offset=cfg.stage.pregrasp_offset,ground_clearance=fitted_height+.01)
            left=model.body('base_link_ur5left').id;right=model.body('base_link_ur5right').id
            pairs,pstats=pair_grasps(singles,shape.centroid,shape.extent,data.xpos[left],data.xpos[right],pp)
            center=(shape.lo+shape.hi)/2
            cands=[GraspCandidate.from_world(g.left.pos,g.left.rot,g.right.pos,g.right.rot,center,pos,rot,
                width_l=g.left.width,width_r=g.right.width,score_l=g.left.score,score_r=g.right.score,source='fresh_tabletop_rule',meta={'pair_score':g.score}) for g in pairs]
            support=SupportSurfaceScreen(model,[support_box(n,d,[0,.65],[.8,.7])],pregrasp_offset=cfg.stage.pregrasp_offset)
            pads=PadPairScreen(model,pregrasp_offset=cfg.stage.pregrasp_offset,margin=.001,closing_policy='estimated_width')
            for i,g in enumerate(pairs):
                s=support.check(g.left,g.right);p=pads.check(g.left,g.right)
                decisions.append(dict(scene=scene,candidate_id=i,support_accept=s['accepted'],support_stage=s['stage'],pair_accept=p['accepted'],pair_stage=p['stage']))
        meta=dict(scene=scene,obj_pos=pos.tolist(),obj_rot=rot.tolist(),generation='Fresh tabletop RGB-D, fixed unscreened80-pair pool',
                  support_normal=n.tolist(),support_d=float(d),support_height_m=fitted_height)
        file=save_candidates(dataset/f'candidates_{scene}.npz',cands,meta)
        desc,names=multiscale_geometry(points,normals) if len(points)>=30 else (np.empty((len(points),0)),[])
        np.savez_compressed(dataset/f'cloud_{scene}.npz',points=points,normals=normals,geometry_features=desc,geometry_feature_names=np.array(names))
        pd.DataFrame(decisions,columns=['scene','candidate_id','support_accept','support_stage','pair_accept','pair_stage']).to_csv(dataset/f'features_{scene}.csv',index=False)
        record=dict(scene=scene,n_candidates=len(cands),n_singles=len(singles),cloud_points=len(points),raw_points=int(raw_n),filter_log=plog,
            pair_stats=pstats,support_height_m=fitted_height,support_inliers=int(inliers.sum()),support_total=len(support_pts),
            candidate_sha256=digest(file),features_sha256=digest(dataset/f'features_{scene}.csv'),
            zero_reason='object_cloud_too_small' if len(points)<30 else ('no_feasible_pairs' if not cands else None))
        generation.append(record);(dataset/'manifest.json').write_text(json.dumps(generation,indent=2),encoding='utf-8')
        print(f'generated {scene}: points={len(points)} singles={len(singles)} pool={len(cands)} support_z={fitted_height:.4f} total={time.monotonic()-start:.0f}s',flush=True)
    dataset_hashes={str(p):digest(p) for p in dataset.iterdir() if p.is_file()}
    for seed in seeds:
        cfg.run.seed=seed
        run=out/f'seed{seed}';run.mkdir()
        (run/'run_config.json').write_text(json.dumps(dict(parent_protocol=protocol,dataset_sha256=dataset_hashes,seed=seed,
            config=cfg.to_dict(),candidate_sha256={r['scene']:r['candidate_sha256'] for r in generation},command=protocol['command']),indent=2),encoding='utf-8')
        logger=ResultLogger(run);summaries={}
        try:
            for scene in scenes:
                checkpoint('execution',seed=seed,scene=scene)
                ctx=SimContext(mapping[scene],cfg);obj=discover_freejoint_object(ctx.model);ctx.settle(cfg.stage.settle_steps)
                pos,rot=object_pose(ctx.data,obj.body_id);lo,hi,center,_=object_aabb_world(ctx.model,ctx.data,obj.collision_geom_ids)
                cands,_=load_candidates(dataset/f'candidates_{scene}.npz',pos,rot,center);cands=cands[:limit]
                initial=ctx.save_state();evaluator=CandidateEvaluator(ctx,obj,cfg,(lo,hi))
                sink=logger.open_csv(scene,CANDIDATE_FIELDS);stages=logger.open_csv(scene+'_stage_metrics',STAGE_FIELDS);rows=[]
                for i,c in enumerate(cands):
                    checkpoint('execution',seed=seed,scene=scene,candidate=i)
                    ctx.load_state(initial);ctx.apply_qpos_noise(cfg.sampling.qpos_noise_std,paired_noise_rng(seed,scene,0))
                    ident=dict(scene=scene,object=scene.removeprefix('scene_'),object_body=obj.body_name,method='fresh_tabletop_pool',candidate_id=i,repeat_id=0,trial_id=i)
                    rec=StageRecorder(stages,ident,ctx.data,obj.body_id);t=time.perf_counter();metrics=evaluator.evaluate(c,rec)
                    row=dict(ident,**c.to_row(),**metrics,wall_time_s=time.perf_counter()-t);sink.write(row);rows.append(row)
                    if 'OfflineViolation' in str(metrics.get('fail_reason','')):raise RuntimeError('Guard violation: stop without complete labels')
                    if i==0 or (i+1)%20==0:print(f'execute seed{seed} {scene} {i+1}/{len(cands)} success={sum(r["success"] for r in rows)} total={time.monotonic()-start:.0f}s',flush=True)
                sink.close();stages.close();summaries[scene]=dict(n=len(rows),success=sum(r['success'] for r in rows));logger.save_json('summary',summaries)
            logger.save_json('integrity',dict(complete=True,n_trials=sum(r['n'] for r in summaries.values())))
        finally:logger.close()
    # Immutable candidate/feature files and frozen code must still match before analysis.
    for section in (inputs,codes,dataset_hashes):
        for p,h in section.items():
            if digest(p)!=h:raise RuntimeError(f'Frozen input changed: {p}')
    checkpoint('analysis')
    from analyze_tabletop_sensing import analyze
    analyze(out,out/'analysis')
    checkpoint('COMPLETE',n_new_trials=sum(json.loads((out/f'seed{s}'/'integrity.json').read_text())['n_trials'] for s in seeds))
    print(f'COMPLETE {out}',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--geometry',required=True);p.add_argument('--out',required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args()
    require_host_optout(os.environ);sys.addaudithook(check_event)
    existed=Path(a.out).exists()
    try:campaign(a.geometry,a.out,a.smoke)
    except Exception as exc:
        if not existed and Path(a.out).exists():
            (Path(a.out)/'STOP.json').write_text(json.dumps(dict(reason=f'{type(exc).__name__}: {exc}',complete=False),indent=2),encoding='utf-8')
        raise
