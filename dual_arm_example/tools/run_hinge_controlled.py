"""Frozen M1 nominal experiment, one development object/seed, new output only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from make_com_variants import build_variants, sha256, SOURCE_SCENE, SOURCE_OBJECT, OFFSETS_MM
from bimanual_grasp.candidates import load_candidates
from bimanual_grasp.config import load_config, PROJECT_ROOT
from bimanual_grasp.contacts import _pair_mask
from bimanual_grasp.evaluator import CandidateEvaluator
from bimanual_grasp.results import ResultLogger, StageRecorder, CANDIDATE_FIELDS, STAGE_FIELDS
from bimanual_grasp.runner import paired_noise_rng
from bimanual_grasp.scene import discover_freejoint_object, object_aabb_world, object_pose
from bimanual_grasp.sim import SimContext

CONFIG = PROJECT_ROOT/'config/hybrid_eval.yaml'
CANDIDATES = PROJECT_ROOT/'results/scanned_objects/hybrid_soft/candidates_scene_gso_box.npz'
EXTRA = ['offset_mm', 'entered_lift', 's3_normal_left_n', 's3_normal_right_n',
         's3_mu_min', 's3_mu_max', 's3_force_magnitude_mean_n', 's3_force_count']


class ForceRecorder(StageRecorder):
    """Read-only S3 snapshot, before any lift outcome is observed."""
    def __init__(self, sink, ident, ctx, obj):
        super().__init__(sink, ident, ctx.data, obj.body_id)
        self.ctx, self.obj, self.diagnostics = ctx, obj, dict(entered_lift=0)

    def record(self, idx, name, ok, reason='', **fields):
        if idx == 3 and not reason.startswith('skipped_'):
            m, d, coeff = self.ctx.model, self.data, []
            for side in ('left', 'right'):
                ids = getattr(self.ctx, side).fingertip_ids
                mask = _pair_mask(d, ids, self.obj.collision_geom_ids)
                force, total = np.zeros(6), 0.
                for k in np.flatnonzero(mask):
                    mujoco.mj_contactForce(m, d, int(k), force)
                    total += max(0., float(force[0]))
                    coeff.append(float(d.contact[k].friction[0]))
                self.diagnostics[f's3_normal_{side}_n'] = total
            self.diagnostics.update(entered_lift=int(ok),
                s3_mu_min=min(coeff) if coeff else None, s3_mu_max=max(coeff) if coeff else None,
                s3_force_magnitude_mean_n=fields.get('contact_force_n_mean'),
                s3_force_count=fields.get('contact_force_n_count'))
        super().record(idx, name, ok, reason, **fields)


def protocol(cfg, count, command):
    return dict(milestone='M1', phase='smoke' if count else 'nominal',
        config=cfg.to_dict(), config_path=str(CONFIG), config_sha256=sha256(CONFIG),
        candidate_path=str(CANDIDATES), candidate_sha256=sha256(CANDIDATES),
        source_scene_sha256=sha256(SOURCE_SCENE), source_object_sha256=sha256(SOURCE_OBJECT),
        command=command, seed=1, noise_scene_key='scene_gso_box', repeat_id=0,
        candidate_ids=list(range(count or 40)), offsets_mm=list(OFFSETS_MM), axis='negative object y',
        conditions=['original']+list(OFFSETS_MM), mass_kg=.2, object_sliding_friction=1.2,
        preregistration={
            'zero_gate': 'Original >=38/40 AND zero >=38/40; stop expansion otherwise.',
            'primary': 'Drop/lost_contact in S4/S5 among trials entering lift; lift collisions reported separately.',
            'all_trial': 'All-trial success, n/N and fixed-candidate conditional Wilson intervals.',
            'paired': 'Exact two-sided McNemar success; one-sided drop increase at 80 vs zero among joint lift entrants.',
            'support': 'Drop increase >=0.10 at 80 vs zero, one-sided p<=0.05, >=20 joint entrants with h increase >=.02m; settled pose <=1mm and 1deg from zero.',
            'partial': 'Positive drop increase below support thresholds or material pose/inertia confounding.',
            'unsupported': 'No positive drop increase; stop mass/friction expansion and request direction decision.',
            'h_bins_m': [0,.01,.02,.04,.06,.08,1], 'jaw_bins': [0,1/3,2/3,1],
            'bootstrap': '2000 paired candidate-ID resamples, seed 0; conditional on single object and single scene perturbation.',
            'scope': 'H1 internal mass distribution intervention also changes inertia; H2 orientation bins descriptive only.',
            'no_test': 'No heldout objects or seeds4001-4005.',
            'budget': 'Smoke then nominal280 trials, stop if estimated total >2h; no grid unless positive gate.',
            'force': 'S3 true summed normal force and measured mixed friction; legacy CSV force is mean vector magnitude, not total clamp force.'},
        mujoco_version=mujoco.__version__)


def run(out, smoke=0):
    out = Path(out).resolve()
    if out.exists():
        raise FileExistsError(f'Output must be new: {out}')
    cfg = load_config(CONFIG)
    cfg.run.seed, cfg.run.headless = 1, True
    cfg.sampling.num_candidates = 40
    out.mkdir(parents=True)
    frozen = protocol(cfg, smoke, 'python tools/run_hinge_controlled.py '+' '.join(sys.argv[1:]))
    (out/'run_config.json').write_text(json.dumps(frozen, indent=2), encoding='utf-8')
    manifest = build_variants(out/'variants')
    logger = ResultLogger(out)
    states, summaries = {}, {}
    conditions = [dict(name='original', offset_mm=None, scene_path=str(SOURCE_SCENE))]+manifest['variants']
    if smoke:
        conditions = [conditions[0], conditions[1], conditions[-1]]
    t_all = time.perf_counter()
    try:
        for condition in conditions:
            name = condition['name']
            ctx = SimContext(Path(condition['scene_path']), cfg)
            obj = discover_freejoint_object(ctx.model)
            ctx.settle(cfg.stage.settle_steps)
            p, r = object_pose(ctx.data, obj.body_id)
            states[name] = dict(pos=p.tolist(), rot=r.tolist(), com=ctx.data.subtree_com[obj.body_id].tolist(),
                mass=float(ctx.model.body_subtreemass[obj.body_id]),
                settled_qpos=ctx.data.qpos.tolist(), inertia=ctx.model.body_inertia[obj.body_id].tolist())
            logger.save_json('settled_states', states)
            initial = ctx.save_state()
            mins, maxs, center, _ = object_aabb_world(ctx.model, ctx.data, obj.collision_geom_ids)
            candidates, _ = load_candidates(CANDIDATES, p, r, center)
            if len(candidates) != 40:
                raise ValueError('Frozen source candidate count changed')
            evaluator = CandidateEvaluator(ctx, obj, cfg, (mins, maxs))
            sink = logger.open_csv(name, CANDIDATE_FIELDS+EXTRA)
            stage_sink = logger.open_csv(name+'_stage_metrics', STAGE_FIELDS)
            rows = []
            for i, cand in enumerate(candidates[:smoke or 40]):
                ctx.load_state(initial)
                ctx.apply_qpos_noise(cfg.sampling.qpos_noise_std, paired_noise_rng(1, 'scene_gso_box', 0))
                ident = dict(scene=name, object='gso_box', object_body=obj.body_name, method='frozen_hybrid_soft',
                             candidate_id=i, repeat_id=0, trial_id=i)
                rec = ForceRecorder(stage_sink, ident, ctx, obj)
                start = time.perf_counter()
                metrics = evaluator.evaluate(cand, rec)
                row = dict(ident, **cand.to_row(), **metrics, **rec.diagnostics,
                           offset_mm=condition['offset_mm'], wall_time_s=time.perf_counter()-start)
                sink.write(row)
                rows.append(row)
                elapsed = time.perf_counter()-t_all
                if i == 0 or (i+1) % 10 == 0:
                    print(f'{name}: {i+1}/{smoke or 40}, success={sum(x["success"] for x in rows)}, elapsed={elapsed:.1f}s', flush=True)
                # Conservative remaining-budget check after the first three measured trials.
                completed = sum(s['n'] for s in summaries.values())+len(rows)
                if completed >= 3 and elapsed/completed*(9 if smoke else 280) > 7200:
                    raise RuntimeError('Estimated experiment budget exceeds two hours; approval needed')
            sink.close()
            stage_sink.close()
            summaries[name] = dict(n=len(rows), success=sum(x['success'] for x in rows))
            logger.save_json('summary', summaries)
            if not smoke and name in ('original', 'scene_com_yminus_000') and summaries[name]['success'] < 38:
                logger.save_json('stop', dict(reason='Zero/reference reproduction gate failed; no offset expansion.'))
                break
        for key, path in [('candidate_sha256', CANDIDATES), ('config_sha256', CONFIG),
                          ('source_scene_sha256', SOURCE_SCENE), ('source_object_sha256', SOURCE_OBJECT)]:
            if sha256(path) != frozen[key]:
                raise RuntimeError(f'Input changed during experiment: {path}')
    finally:
        logger.close()
    print(f'Completed in {time.perf_counter()-t_all:.1f}s: {out}', flush=True)
    return summaries


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', required=True)
    p.add_argument('--smoke', type=int, choices=(2,3), default=0)
    a = p.parse_args()
    run(a.out, a.smoke)
