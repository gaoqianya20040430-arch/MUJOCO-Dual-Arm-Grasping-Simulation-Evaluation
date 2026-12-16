"""Outcome-free source-balanced fusion; uncertain geometry risks are ranked, not deleted."""
import numpy as np
from ..geometry import rotation_angle


def same_pair(a, b, position_tol=.003, angle_tol=np.deg2rad(5)):
    return all(np.linalg.norm(getattr(a, side+'_pos_obj')-getattr(b, side+'_pos_obj')) < position_tol
               and rotation_angle(getattr(a, side+'_rot_obj'), getattr(b, side+'_rot_obj')) < angle_tol
               for side in ('left', 'right'))


def fuse(rule, network, risk=None, rule_weight=3):
    """Return the complete ordered pool; evaluation budget is applied afterward.

    Original source ranks are retained. Scores from different models are never
    compared. A 3:1 rule/network cycle conserves rule coverage; if a source runs
    out, the other fills remaining slots. No risk tier removes a candidate.
    """
    if rule_weight < 1:
        raise ValueError('rule_weight must be positive')
    pools = {'rule': [], 'network': []}
    unique = []
    for source, candidates in [('rule', rule), ('network', network)]:
        for index, candidate in enumerate(candidates):
            duplicate = next((row for row in unique if same_pair(candidate, row['candidate'])), None)
            provenance = dict(source=source, index=index)
            if duplicate is not None:
                duplicate['origins'].append(provenance)
                continue
            decision = risk(candidate) if risk else dict(accepted=True, stage='not_checked')
            tier = 0 if decision['accepted'] else (1 if decision['stage'] == 'closing_grid' else 2)
            row = dict(candidate=candidate, origins=[provenance], source=source, original_index=index,
                       risk=decision, tier=tier)
            unique.append(row); pools[source].append(row)
    if risk:
        for rows in pools.values():
            rows.sort(key=lambda r: (r['tier'], r['original_index']))
    ordered = []
    offsets = dict(rule=0, network=0)
    while len(ordered) < len(unique):
        for source in ['rule']*rule_weight+['network']:
            if offsets[source] < len(pools[source]):
                ordered.append(pools[source][offsets[source]])
                offsets[source] += 1
    return ordered
