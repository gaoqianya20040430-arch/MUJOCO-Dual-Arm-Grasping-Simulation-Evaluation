"""Compare saved candidate identities and executions, including discarded successes.

Outcome labels are used here for evaluation only, never by the pair screen.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import mujoco

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bimanual_grasp.candidates import load_candidates
from bimanual_grasp.config import SCENE_DIR
from bimanual_grasp.perception.pair_collision import PadPairScreen
from bimanual_grasp.perception.grasp_sampler import SingleGrasp


def load(path):
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z['meta']))
    cands, _ = load_candidates(path, np.array(meta['obj_pos']), np.array(meta['obj_rot']), np.zeros(3))
    return cands, meta


def identity(c):
    return np.concatenate([c.left_pos_obj, c.right_pos_obj, c.left_rot_obj.ravel(), c.right_rot_obj.ravel()])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--baseline-candidates', type=Path, required=True)
    ap.add_argument('--screened-candidates', type=Path, required=True)
    ap.add_argument('--baseline-run', type=Path, required=True)
    ap.add_argument('--screened-run', type=Path)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--scene', default='scene_gso_mug')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    base, _ = load(a.baseline_candidates/f'candidates_{a.scene}.npz')
    new, meta = load(a.screened_candidates/f'candidates_{a.scene}.npz')
    model = mujoco.MjModel.from_xml_path(str(SCENE_DIR/f'{a.scene}.xml'))
    screen = PadPairScreen(model, margin=meta['pair_screen']['margin_m'],
                           closing_policy=meta['pair_screen'].get('closing_policy', 'full'))
    bdata = pd.read_csv(a.baseline_run/f'{a.scene}.csv').set_index('candidate_id')
    ndata = pd.read_csv(a.screened_run/f'{a.scene}.csv').set_index('candidate_id') if a.screened_run else None
    rows = []
    for i, candidate in enumerate(base):
        def grasp(side):
            return SingleGrasp(getattr(candidate, side+'_pos_w'), getattr(candidate, side+'_rot_w'),
                              getattr(candidate, 'width_'+side[0]), .8, 0, 0, 0., -1, -1)
        decision = screen.check(grasp('left'), grasp('right'))
        matches = [j for j, c in enumerate(new) if np.allclose(identity(candidate), identity(c), atol=1e-10, rtol=0)]
        j = matches[0] if matches else None
        rows.append(dict(baseline_id=i, baseline_success=int(bdata.loc[i, 'success']),
            baseline_failure=str(bdata.loc[i, 'fail_reason']), screen_accept=decision['accepted'],
            rejection_stage=decision['stage'], retained=j is not None, screened_id=j,
            screened_success=int(ndata.loc[j, 'success']) if ndata is not None and j is not None else None))
    frame = pd.DataFrame(rows)
    frame.to_csv(a.out/'candidate_retention.csv', index=False)
    collision = frame.baseline_failure.str.contains('collision')
    result = dict(baseline_trials=len(base), baseline_successes=int(frame.baseline_success.sum()),
        screened_candidates=len(new), original_candidates_retained=int(frame.retained.sum()),
        original_successes_screen_rejected=int(((frame.baseline_success == 1)&~frame.screen_accept).sum()),
        original_successes_retained=int(((frame.baseline_success == 1)&frame.retained).sum()),
        original_collision_failures=int(collision.sum()),
        original_collision_failures_screen_rejected=int((collision&~frame.screen_accept).sum()),
        original_collision_failures_still_accepted=int((collision&frame.screen_accept).sum()),
        replenished_candidates=len(new)-int(frame.retained.sum()), geometry=screen.description(),
        rejection_stages=frame.loc[~frame.screen_accept, 'rejection_stage'].value_counts().to_dict())
    if ndata is not None:
        assert len(ndata) == len(new)
        result.update(screened_successes=int(ndata.success.sum()), screened_trials=len(ndata),
                      screened_success_rate=float(ndata.success.mean()) if len(ndata) else None,
                      screened_collision_failures=int(ndata.fail_reason.fillna('').str.contains('collision').sum()),
                      retained_label_changes=int((frame.loc[frame.retained, 'baseline_success'] !=
                                                  frame.loc[frame.retained, 'screened_success']).sum()))
    (a.out/'comparison.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
