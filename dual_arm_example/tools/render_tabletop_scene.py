"""Render a qualified initial tabletop scene, without executing a grasp."""
import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from offline_guard import require_host_optout,check_event


def render(geometry,out):
    out=Path(out).resolve();geometry=Path(geometry).resolve()
    if out.exists():raise FileExistsError('Output must be new')
    import mujoco
    import matplotlib.image
    from run_pair_feasibility import digest,CONFIG
    from bimanual_grasp.config import load_config
    from bimanual_grasp.sim import SimContext
    manifest=json.loads(geometry.read_text(encoding='utf-8'))
    if not manifest['all_qualified']:raise ValueError('Unqualified geometry')
    record=next(r for r in manifest['scenes'] if r['scene']=='scene_gso_box')
    out.mkdir(parents=True)
    (out/'run_config.json').write_text(json.dumps(dict(command='python tools/render_tabletop_scene.py '+' '.join(sys.argv[1:]),
        geometry_sha256=digest(geometry),candidate_sha256=manifest['protocol']['candidate_sha256'],
        scene=record['scene_path'],scene_sha256=record['scene_sha256'],phase='Initial scene visualization, no grasp labels'),indent=2),encoding='utf-8')
    ctx=SimContext(record['scene_path'],load_config(CONFIG));ctx.settle(ctx.cfg.stage.settle_steps)
    camera=mujoco.MjvCamera();camera.lookat[:]=[0,.47,.37];camera.distance=1.5;camera.azimuth=125;camera.elevation=-23
    option=mujoco.MjvOption();option.geomgroup[3:]=0
    with mujoco.Renderer(ctx.model,height=800,width=1200) as renderer:
        renderer.update_scene(ctx.data,camera=camera,scene_option=option)
        matplotlib.image.imsave(out/'tabletop_initial.png',renderer.render())
    print(out/'tabletop_initial.png')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--geometry',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    require_host_optout(os.environ);sys.addaudithook(check_event);render(a.geometry,a.out)
