"""Build new mass-distribution interventions; never edit source assets or reuse outputs."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial import ConvexHull

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / 'assets/dual_arm_and_single_arm'
SOURCE_SCENE = ASSETS / 'scenes/scene_gso_box.xml'
SOURCE_OBJECT = ASSETS / 'objects/scanned/gso_box/object.xml'
OFFSETS_MM = (0, 10, 20, 40, 60, 80)
BALLAST_FRACTION = .99
BALLAST_HALF_SIZE = np.array([.032, .002, .020])


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_geometry(model):
    b = model.body('gso_box').id
    points = []
    for g in np.flatnonzero(model.geom_bodyid == b):
        k = model.geom_dataid[g]
        if k < 0:
            continue
        vertices = model.mesh_vert[model.mesh_vertadr[k]:model.mesh_vertadr[k]+model.mesh_vertnum[k]]
        r = np.empty(9)
        mujoco.mju_quat2Mat(r, model.geom_quat[g])
        points.append(vertices @ r.reshape(3, 3).T + model.geom_pos[g])
    return ConvexHull(np.vstack(points))


def build_variants(out, mass=.20, friction=1.2):
    out = Path(out).resolve()
    if out.exists():
        raise FileExistsError(f'Output must be new: {out}')
    if mass <= 0 or friction <= 0:
        raise ValueError('Mass and sliding friction must be positive')
    base = mujoco.MjModel.from_xml_path(str(SOURCE_SCENE))
    b = base.body('gso_box').id
    c0, m0 = base.body_ipos[b].copy(), float(base.body_mass[b])
    hull = source_geometry(base)
    signs = np.array(list(itertools.product((-1, 1), repeat=3)))
    plans = []
    for offset in OFFSETS_MM:
        shift = np.array([0., -offset/1000., 0.])
        ballast_pos = c0 + shift / BALLAST_FRACTION
        corners = ballast_pos + signs * BALLAST_HALF_SIZE
        violation = float(np.max(corners @ hull.equations[:, :3].T + hull.equations[:, 3]))
        if violation > 1e-7:
            raise ValueError(f'{offset} mm ballast exceeds outer convex hull by {violation} m')
        plans.append((offset, shift, ballast_pos, violation))
    out.mkdir(parents=True)
    # Included compiler declarations override the scene declaration. Keep the
    # original robot byte-for-byte unchanged and make a relocatable wrapper copy.
    robot = ET.parse(ASSETS/'quad_dual.xml')
    for compiler in robot.getroot().findall('compiler'):
        compiler.set('meshdir', str(ASSETS/'meshes'))
    for include in robot.getroot().findall('include'):
        include.set('file', str(ASSETS/include.get('file')))
    robot_path = out/'robot_wrapper.xml'
    robot.write(robot_path, encoding='utf-8', xml_declaration=True)
    variants = []
    for offset, shift, ballast_pos, violation in plans:
        name = f'scene_com_yminus_{offset:03d}'
        obj_path, scene_path = out/f'{name}_object.xml', out/f'{name}.xml'
        tree = ET.parse(SOURCE_OBJECT)
        for elem in tree.getroot().findall('./asset/*'):
            if 'file' in elem.attrib:
                elem.set('file', str(SOURCE_OBJECT.parent / Path(elem.get('file')).name))
        body = tree.getroot().find(".//body[@name='gso_box']")
        for geom in body.findall('geom'):
            if 'density' in geom.attrib:
                geom.set('density', format(float(geom.get('density')) * mass/m0 * (1-BALLAST_FRACTION), '.17g'))
                old = geom.get('friction', '1.2 .02 .002').split()
                geom.set('friction', f'{friction} {old[1]} {old[2]}')
        ET.SubElement(body, 'geom', name='m1_internal_ballast', type='box',
                      size=' '.join(map(str, BALLAST_HALF_SIZE)),
                      pos=' '.join(map(str, ballast_pos)), mass=str(mass*BALLAST_FRACTION),
                      contype='0', conaffinity='0', group='5', rgba='0 0 0 0')
        tree.write(obj_path, encoding='utf-8', xml_declaration=True)
        root = ET.Element('mujoco')
        ET.SubElement(root, 'compiler', angle='radian', meshdir=str(ASSETS/'meshes'))
        ET.SubElement(root, 'include', file=str(robot_path))
        ET.SubElement(root, 'include', file=str(obj_path))
        ET.SubElement(root, 'compiler', angle='radian', meshdir=str(ASSETS/'meshes'))
        ET.ElementTree(root).write(scene_path, encoding='utf-8', xml_declaration=True)
        model = mujoco.MjModel.from_xml_path(str(scene_path))
        bb = model.body('gso_box').id
        np.testing.assert_allclose(model.body_mass[bb], mass, rtol=1e-9)
        np.testing.assert_allclose(model.body_ipos[bb], c0+shift, atol=1e-10)
        np.testing.assert_allclose(model.geom_friction[:base.ngeom], np.where(
            (base.geom_bodyid == b)[:, None] & (base.geom_contype != 0)[:, None],
            np.column_stack([np.full(base.ngeom, friction), base.geom_friction[:, 1:]]),
            base.geom_friction), atol=1e-12)
        variants.append(dict(name=name, offset_mm=offset, scene_path=str(scene_path),
                             object_path=str(obj_path), mass_kg=float(model.body_mass[bb]),
                             com_body_m=model.body_ipos[bb].tolist(),
                             inertia_principal_kg_m2=model.body_inertia[bb].tolist(),
                             inertia_quat=model.body_iquat[bb].tolist(),
                             ballast_hull_margin_m=-violation, scene_sha256=sha256(scene_path),
                             object_sha256=sha256(obj_path)))
    manifest = dict(source_scene=str(SOURCE_SCENE), source_object=str(SOURCE_OBJECT),
                    source_scene_sha256=sha256(SOURCE_SCENE), source_object_sha256=sha256(SOURCE_OBJECT),
                    axis='negative object y', mass_kg=mass, object_sliding_friction=friction,
                    ballast_fraction=BALLAST_FRACTION, ballast_half_size_m=BALLAST_HALF_SIZE.tolist(),
                    ballast_density_kg_m3=mass*BALLAST_FRACTION/(8*np.prod(BALLAST_HALF_SIZE)),
                    variants=variants)
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return manifest


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', required=True)
    p.add_argument('--mass', type=float, default=.2)
    p.add_argument('--friction', type=float, default=1.2)
    a = p.parse_args()
    print(json.dumps(build_variants(a.out, a.mass, a.friction), indent=2))
