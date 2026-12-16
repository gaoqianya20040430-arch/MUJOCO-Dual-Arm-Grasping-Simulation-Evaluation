"""Fuse saved rule/network candidate pools; no trial labels or model inference."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import mujoco

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bimanual_grasp.candidates import load_candidates, save_candidates
from bimanual_grasp.config import SCENE_DIR
from bimanual_grasp.perception.hybrid import fuse
from bimanual_grasp.perception.pair_collision import PadPairScreen
from bimanual_grasp.perception.grasp_sampler import SingleGrasp


def read(path):
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z['meta']))
    c, _ = load_candidates(path, np.asarray(meta['obj_pos']), np.asarray(meta['obj_rot']), np.zeros(3))
    return c, meta


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    base = ROOT/'results/scanned_objects'
    ap.add_argument('--rule', type=Path, default=base/'expanded/perception')
    ap.add_argument('--network', type=Path, default=base/'graspgenx_expanded_control')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--soft-risk', action='store_true')
    ap.add_argument('--budget', type=int, default=40)
    a = ap.parse_args()
    if a.budget < 1:
        ap.error('budget must be positive')
    a.out.mkdir(parents=True, exist_ok=True)
    if any(a.out.glob('candidates_*.npz')):
        ap.error('Choose a fresh output directory')
    manifest = []
    for path in sorted(a.rule.glob('candidates_scene_gso_*.npz')):
        scene = path.stem.removeprefix('candidates_')
        rule, meta = read(path)
        npath = a.network/path.name
        network, nmeta = read(npath)
        for key in ('obj_pos', 'obj_rot'):
            if not np.allclose(meta[key], nmeta[key], rtol=0, atol=1e-8):
                raise ValueError('Candidate object frames differ: '+scene)
        model = mujoco.MjModel.from_xml_path(str(SCENE_DIR/f'{scene}.xml'))
        screen = PadPairScreen(model, closing_policy='estimated_width')
        def risk(c):
            def grasp(side):
                return SingleGrasp(getattr(c, side+'_pos_w'), getattr(c, side+'_rot_w'),
                    getattr(c, 'width_'+side[0]), .8, 0, 0, 0., -1, -1)
            return screen.check(grasp('left'), grasp('right'))
        rows = fuse(rule, network, risk=risk if a.soft_risk else None)
        candidates = []
        provenance = []
        for row in rows:
            c = row['candidate']
            c.source = 'hybrid_'+row['source']
            candidates.append(c)
            provenance.append({k: v for k, v in row.items() if k != 'candidate'})
        # Do not carry a rule-only pair_scores array into the fused ordering.
        meta = {k: meta[k] for k in ('scene', 'obj_pos', 'obj_rot')}
        meta.update(hybrid=dict(rule_weight=3, soft_risk=a.soft_risk, budget=a.budget,
            dedup_position_m=.003, dedup_angle_deg=5,
            rule_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            network_sha256=hashlib.sha256(npath.read_bytes()).hexdigest(),
            ranking='within-source risk tiers then original rank; weighted source cycle 3:1',
            provenance=provenance, screen=screen.description() if a.soft_risk else None))
        save_candidates(a.out/path.name, candidates, meta)
        selected = rows[:a.budget]
        record = dict(scene=scene, rule=len(rule), network=len(network), pool=len(rows),
            selected=len(selected), selected_rule=sum(r['source']=='rule' for r in selected),
            selected_network=sum(r['source']=='network' for r in selected),
            selected_risky=sum(r['tier']>0 for r in selected), reserve=max(0,len(rows)-a.budget))
        manifest.append(record); print(json.dumps(record), flush=True)
    (a.out/'manifest.json').write_text(json.dumps(dict(soft_risk=a.soft_risk, budget=a.budget, scenes=manifest), indent=2))


if __name__ == '__main__':
    main()
