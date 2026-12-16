"""Compare selected nominal pad-plane gaps with already recorded replay traces."""
import argparse
import json
import os
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

def run(source,replay,out):
    import numpy as np
    import pandas as pd
    from types import SimpleNamespace
    from run_pair_feasibility import CONFIG,digest
    from bimanual_grasp.config import load_config
    from bimanual_grasp.sim import SimContext
    from bimanual_grasp.candidates import load_candidates
    from bimanual_grasp.scene import discover_freejoint_object,object_pose,object_aabb_world
    from bimanual_grasp.perception.pair_collision import PadPairScreen
    source,replay,out=Path(source).resolve(),Path(replay).resolve(),Path(out).resolve()
    if out.exists():raise FileExistsError('Output must be new')
    records=json.loads((replay/'analysis.json').read_text())['replays'];cp=json.loads((source/'run_config.json').read_text())
    mapping={r['scene']:r['scene_path'] for r in json.loads(Path(cp['geometry']).read_text())['scenes']}
    frozen={str(p):digest(p) for p in [source/'run_config.json',replay/'analysis.json',Path(__file__).resolve()]}
    frozen.update(cp['inputs_sha256']);frozen.update(cp['code_sha256']);rows=[]
    for r in records:
        scene=r['scene'];i=r['candidate_id'];cfg=load_config(CONFIG);ctx=SimContext(mapping[scene],cfg);ctx.settle(cfg.stage.settle_steps)
        obj=discover_freejoint_object(ctx.model);pos,rot=object_pose(ctx.data,obj.body_id);_,_,center,_=object_aabb_world(ctx.model,ctx.data,obj.collision_geom_ids)
        file=source/f'dataset/candidates_{scene}.npz';frozen[str(file)]=digest(file);cands,meta=load_candidates(file,pos,rot,center);c=cands[i]
        normal=np.array(meta['support_normal']);d=meta['support_d'];pads=PadPairScreen(ctx.model,closing_policy='estimated_width')
        gaps=[]
        for side in ('left','right'):
            g=SimpleNamespace(pos=getattr(c,side+'_pos_w'),rot=getattr(c,side+'_rot_w'),width=getattr(c,'width_'+side[0]))
            states=pads._world(g,side)
            plane_gap=lambda pad:float(normal@pad[0]+d-np.abs(normal@pad[1])@pad[2])
            open_end=min(plane_gap(pad) for pad in states[0]);open_start=min(plane_gap((p[0]-cfg.stage.pregrasp_offset*g.rot[:,2],p[1],p[2])) for p in states[0])
            gaps.append(dict(side=side,nominal_open_approach_min_plane_gap_m=min(open_start,open_end),nominal_closure_min_plane_gap_m=min(plane_gap(p) for s in states for p in s),nominal_closure_last_angle_rad=float(pads.angles[len(states)-1])))
        path=replay/f'{scene}_id{i}_trace.csv';frozen[str(path)]=digest(path);trace=pd.read_csv(path);actual=[]
        for stage in ('Stage2_grasp','Stage3_close'):
            t=trace[trace.stage==stage]
            if not len(t):continue
            actual.append(dict(stage=stage,measured_min_pad_table_distance_m=float(t.min_pad_table_distance.min()),
                end_target_position_error_m=max(float(t.iloc[-1][s+'_final_target_position_error_m']) for s in ('left','right')),
                end_target_angle_error_deg=max(float(t.iloc[-1][s+'_final_target_angle_error_deg']) for s in ('left','right')),
                observed_outer_knuckle_range_rad={col:[float(t[col].min()),float(t[col].max())] for col in t if col.endswith('_rad')}))
        rows.append(dict(scene=scene,candidate_id=i,source_replay_outcome_reproduced=r['source_outcome_reproduced'],diagnostic=r['diagnostic'],nominal=gaps,actual=actual))
    for p,h in frozen.items():
        if digest(p)!=h:raise ValueError('Source changed')
    out.mkdir(parents=True)
    (out/'run_config.json').write_text(json.dumps(dict(phase='POSTHOC_NOMINAL_VS_REPLAY_GAP_AUDIT',command='python tools/audit_nominal_support_gap.py '+' '.join(sys.argv[1:]),inputs_sha256=frozen,
        candidate_files='Selected original source candidate files, SHA256 above',limitations='Nominal signed gap is to the infinite fitted plane, actual gap is to finite true box. Selected diagnostics only, no new executions or tuning.'),indent=2),encoding='utf-8')
    (out/'audit.json').write_text(json.dumps(dict(status='COMPLETE_READ_ONLY_NOMINAL_AUDIT',rows=rows),indent=2),encoding='utf-8');print(json.dumps(rows,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--campaign',required=True);p.add_argument('--replay',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    from offline_guard import require_host_optout,check_event
    require_host_optout(os.environ);sys.addaudithook(check_event);run(a.campaign,a.replay,a.out)
