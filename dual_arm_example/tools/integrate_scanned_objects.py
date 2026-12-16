"""Adapt the selected GSO assets to the existing dual-UR5 evaluation scenes.

Original model.xml, meshes and texture remain unchanged; object.xml is generated.
Run from any directory: python tools/integrate_scanned_objects.py
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bimanual_grasp.scene import discover_freejoint_object, object_aabb_world


def mesh_vertices_world(model, data, geoms):
    vertices = []
    for g in geoms:
        mesh = model.geom_dataid[g]
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        vertices.append(model.mesh_vert[start:start+count] @ data.geom_xmat[g].reshape(3,3).T + data.geom_xpos[g])
    return np.vstack(vertices)


def integrate(spec, mass):
    name = spec['name']
    folder = ROOT / 'assets/dual_arm_and_single_arm/objects/scanned' / name
    original = ET.parse(folder / 'model.xml').getroot()
    # Compile a temporary model using absolute asset paths to estimate volume and bounds.
    probe = copy.deepcopy(original)
    for asset in probe.find('asset'):
        if 'file' in asset.attrib:
            asset.set('file', str(folder / asset.get('file')))
    for geom in probe.findall('.//geom'):
        if geom.get('contype') == '0' and geom.get('conaffinity') == '0':
            geom.set('mass', '0')
        else:
            geom.set('density', '1000')
    pm = mujoco.MjModel.from_xml_string(ET.tostring(probe, encoding='unicode'))
    pd = mujoco.MjData(pm)
    mujoco.mj_forward(pm, pd)
    lo, hi, _, _ = object_aabb_world(pm, pd, np.arange(pm.ngeom))
    native_vertices = mesh_vertices_world(pm, pd, np.arange(pm.ngeom))
    extent = np.ptp(native_vertices, axis=0)
    density = 1000 * mass / float(pm.body_mass.sum())
    obj = copy.deepcopy(original)
    # Namespaces prevent generic upstream names from conflicting with robot assets.
    for node in obj.iter():
        for key in ('name', 'mesh', 'material', 'texture'):
            if key in node.attrib:
                node.set(key, name + '_' + node.get(key))
    for asset in obj.find('asset'):
        if 'file' in asset.attrib:
            # Both scene and mesh directories are one level below the asset root.
            asset.set('file', f'../objects/scanned/{name}/{asset.get("file")}')
    body = obj.find('worldbody/body')
    body.set('name', name)
    body.set('pos', f'{-float((lo[0]+hi[0])/2):.9g} {0.6-float((lo[1]+hi[1])/2):.9g} {0.015-float(lo[2]):.9g}')
    ET.SubElement(body, 'freejoint', name=name + '_joint')
    for i, geom in enumerate(body.findall('.//geom')):
        geom.set('name', f'{name}_geom_{i}')
        if geom.get('contype') == '0' and geom.get('conaffinity') == '0':
            geom.set('mass', '0')
        else:
            geom.set('density', f'{density:.12g}')
            geom.set('friction', '1.2 0.02 0.002')
            geom.set('condim', '4')
    ET.indent(obj)
    ET.ElementTree(obj).write(folder / 'object.xml', encoding='unicode')
    scene = ROOT / 'assets/dual_arm_and_single_arm/scenes' / f'scene_{name}.xml'
    scene.write_text(f'<mujoco>\n  <compiler angle="radian" meshdir="../meshes"/>\n  <include file="../quad_dual.xml"/>\n  <include file="../objects/scanned/{name}/object.xml"/>\n</mujoco>\n')
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    info = discover_freejoint_object(model)
    for _ in range(1000):
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)
    mins, maxs, center, settled_extent = object_aabb_world(model, data, info.collision_geom_ids)
    joint = next(j for j in range(model.njnt) if model.jnt_bodyid[j] == info.body_id)
    adr = model.jnt_dofadr[joint]
    speed = float(np.linalg.norm(data.qvel[adr:adr+6]))
    # Rotated local bounding boxes overestimate mesh bounds; check actual vertices for grounding.
    vertices = mesh_vertices_world(model, data, info.collision_geom_ids)
    mesh_bottom = float(vertices[:,2].min())
    result = dict(name=name, upstream_name=spec['upstream_name'], scene=str(scene.relative_to(ROOT)),
                  native_extent_m=extent.tolist(), settled_extent_m=np.ptp(vertices, axis=0).tolist(),
                  candidate_aabb_extent_m=settled_extent.tolist(),
                  assumed_mass_kg=float(model.body_mass[info.body_id]), friction=[1.2, 0.02, 0.002],
                  scale=1.0, collision_geoms=len(info.collision_geom_ids),
                  settled_bottom_m=mesh_bottom, settled_aabb_bottom_m=float(mins[2]),
                  settled_center_m=center.tolist(), settled_speed=speed,
                  physics_parameters='Controlled assumptions, not measured real-object properties',
                  assets_license='CC-BY-4.0', xml_license='MIT',
                  source='https://github.com/kevinzakka/mujoco_scanned_objects/tree/main/models/'+spec['upstream_name'])
    if not np.isfinite(data.qpos).all() or speed > 0.05 or mesh_bottom < -0.005:
        raise RuntimeError(f'Unstable settling: {result}')
    (folder / 'provenance.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mass', type=float, default=0.20, help='assumed mass of each object, kg')
    parser.add_argument('--scenes', nargs='*', help='selected gso object names; default all manifest entries')
    parser.add_argument('--validation-out', default='results/scanned_objects/asset_validation.json')
    args = parser.parse_args()
    if args.mass <= 0:
        parser.error('--mass must be positive')
    manifest = json.loads((ROOT/'config/scanned_objects.json').read_text())
    specs = [s for s in manifest['objects'] if not args.scenes or s['name'] in args.scenes]
    if args.scenes and set(args.scenes) != {s['name'] for s in specs}:
        parser.error('Unknown scene in --scenes')
    results = [integrate(spec, args.mass) for spec in specs]
    out = ROOT/args.validation_out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
