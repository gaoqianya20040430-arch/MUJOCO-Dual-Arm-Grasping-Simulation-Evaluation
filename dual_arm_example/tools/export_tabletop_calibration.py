"""Export current MuJoCo calibration for an independently versioned neural runtime."""
import argparse
import json
import os
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--campaign',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    from offline_guard import require_host_optout,check_event
    require_host_optout(os.environ);sys.addaudithook(check_event)
    import mujoco
    import numpy as np
    from run_pair_feasibility import SCENES,digest
    from bimanual_grasp.perception.graspgenx_bridge import calibrate_gripper
    source,out=Path(a.campaign).resolve(),Path(a.out).resolve()
    if out.exists():raise FileExistsError('Output must be new')
    cp=json.loads((source/'run_config.json').read_text());gm=json.loads(Path(cp['geometry']).read_text())
    if set(cp['scenes'])!=set(SCENES):raise ValueError('Known development scenes only')
    frozen={str(p):digest(p) for p in [source/'run_config.json',Path(__file__).resolve()]};frozen.update(cp['inputs_sha256'])
    out.mkdir(parents=True)
    (out/'run_config.json').write_text(json.dumps(dict(phase='VERSIONED_TABLETOP_GRIPPER_CALIBRATION',command='python tools/export_tabletop_calibration.py '+' '.join(sys.argv[1:]),
        mujoco=mujoco.__version__,inputs_sha256=frozen,candidate_sha256={r['scene']:r['candidate_sha256'] for r in json.loads((source/'dataset/manifest.json').read_text())},
        reason='MuJoCo4 scene XML solmix attribute unsupported in existing neural MuJoCo runtime. Export calibration with simulation runtime, exchange JSON; no XML/dependency changes.'),indent=2),encoding='utf-8')
    records=[]
    for scene in gm['scenes']:
        m=mujoco.MjModel.from_xml_path(str(scene['scene_path']));left=calibrate_gripper(m,'left');right=calibrate_gripper(m,'right')
        if not np.allclose(left['T_network_tcp'],right['T_network_tcp']):raise ValueError('TCP differs')
        for key in ('extents_open','offset_open','extents_mid','offset_mid'):
            if not np.allclose(left['sweep_volume_params'][key],right['sweep_volume_params'][key]):raise ValueError('Sweep differs')
        path=out/f'calibration_{scene["scene"]}.json';path.write_text(json.dumps(left,indent=2),encoding='utf-8')
        records.append(dict(scene=scene['scene'],calibration_sha256=digest(path),scene_sha256=digest(scene['scene_path'])))
    for path,h in frozen.items():
        if digest(path)!=h:raise ValueError('Source changed')
    (out/'manifest.json').write_text(json.dumps(dict(status='COMPLETE_CALIBRATION_EXPORT',records=records),indent=2),encoding='utf-8');print('Calibrated',len(records),'scenes with MuJoCo',mujoco.__version__)
