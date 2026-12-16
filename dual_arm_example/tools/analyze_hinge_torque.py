#!/usr/bin/env python3
"""Hinge-torque hypothesis for bimanual parallel-jaw grasps (paper direction A, first check).

Two parallel-jaw grasps on one rigid body act roughly like a hinge about the line through the two
TCPs. During lift, gravity produces a moment about that line of  m*g*h, with h the lever arm of the
centre of mass about the line; it is resisted only by friction at the pads. Pad friction resists
rotation about the line with lever ~w/2 when the jaw axis is perpendicular to the line, but only by
(small) torsional friction when the jaw axis is parallel to it.

Hypotheses, tested only on trials that closed successfully and entered the lift (Stage 4):
  H1  larger hinge lever arm h            -> more drop / loss of contact in lift + hold
  H2  jaw axes aligned with the hinge line -> more drop / loss of contact

Inputs are existing trial tables (no new simulation). The object's centre of mass is read from the
settled scene, exactly as the evaluator settles it. Usage (from dual_arm_example/):

    python tools/analyze_hinge_torque.py --out results/scanned_objects/hinge_analysis
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bimanual_grasp.config import PROJECT_ROOT, SCENE_DIR, load_config  # noqa: E402
from bimanual_grasp.scene import discover_freejoint_object  # noqa: E402

SO = PROJECT_ROOT / "results" / "scanned_objects"
DEFAULT_TABLES = {
    # hybrid validation: rule / balanced / soft, seeds 1-2 (all executed with hybrid_eval.yaml)
    "hybrid": (SO / "hybrid_validation" / "comparison" / "all_trials.csv", "validation_method", "validation_seed"),
    # GraspMoE ablation: its "baseline" rows are the hybrid "soft" rows re-used, so drop them
    "graspmoe": (SO / "graspmoe_validation" / "comparison" / "all_trials.csv", "ablation_method", "ablation_seed"),
}
LIFT_STAGES = ("Stage4_lift", "Stage5_hold")
G = 9.81


def settled_object_state(scene: str, cfg):
    from bimanual_grasp.sim import SimContext
    ctx = SimContext(SCENE_DIR / f"{scene}.xml", cfg)
    ctx.settle(cfg.stage.settle_steps)
    obj = discover_freejoint_object(ctx.model)
    b = obj.body_id
    d = ctx.data
    return dict(pos=d.xpos[b].copy(), rot=d.xmat[b].reshape(3, 3).copy(), com=d.subtree_com[b].copy(),
                mass=float(ctx.model.body_subtreemass[b]))


def load_trials(tables):
    frames = []
    for name, (path, mcol, scol) in tables.items():
        d = pd.read_csv(path, low_memory=False)
        d = d.rename(columns={mcol: "variant", scol: "seed"})
        if name == "graspmoe":
            d = d[d["variant"] != "baseline"]
        d["table"] = name
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    d["fail_stage"] = d["fail_stage"].fillna("").astype(str)
    d["reason"] = d["fail_reason"].fillna("").astype(str).str.split("(").str[0]
    return d


def add_features(d, states):
    P = lambda side, fr: d[[f"{side}_{a}_{fr}" for a in "xyz"]].to_numpy(float)  # noqa: E731
    pl, pr = P("left", "w"), P("right", "w")
    jl = d[[f"left_j{a}_w" for a in "xyz"]].to_numpy(float)
    jr = d[[f"right_j{a}_w" for a in "xyz"]].to_numpy(float)
    al = d[[f"left_a{a}_w" for a in "xyz"]].to_numpy(float)
    ar = d[[f"right_a{a}_w" for a in "xyz"]].to_numpy(float)
    com = np.stack([states[s]["com"] for s in d["scene"]])
    mass = np.array([states[s]["mass"] for s in d["scene"]])
    # consistency: world TCP == settled object pose applied to the object-frame TCP
    po = np.stack([states[s]["pos"] for s in d["scene"]])
    Ro = np.stack([states[s]["rot"] for s in d["scene"]])
    recon = po + np.einsum("nij,nj->ni", Ro, P("left", "obj"))
    d["pose_check_err_m"] = np.linalg.norm(recon - pl, axis=1)

    u = pr - pl
    L = np.linalg.norm(u, axis=1, keepdims=True)
    u = u / np.maximum(L, 1e-9)
    z = np.array([0.0, 0.0, 1.0])
    r = com - pl
    # moment of gravity about the hinge line: ((c - p) x (-m g z)) . u
    tau_axis = np.einsum("ni,ni->n", np.cross(r, -z[None, :]), u)
    d["hinge_arm_m"] = np.abs(tau_axis)                      # lever arm h (moment per unit weight)
    d["hinge_torque_nm"] = mass * G * d["hinge_arm_m"]
    d["hinge_arm_rel"] = d["hinge_arm_m"] / L[:, 0]
    d["jaw_along_axis"] = 0.5 * (np.abs(np.einsum("ni,ni->n", jl, u)) + np.abs(np.einsum("ni,ni->n", jr, u)))
    d["hinge_line_tilt"] = np.abs(u[:, 2])                    # 0 = horizontal hinge
    mid = 0.5 * (pl + pr)
    d["com_mid_dist_xy"] = np.linalg.norm((com - mid)[:, :2], axis=1)
    d["grasp_above_com"] = mid[:, 2] - com[:, 2]
    d["approach_down"] = 0.5 * (-al[:, 2] - ar[:, 2])         # 1 = both top-down
    d["pair_dist_m"] = L[:, 0]
    d["min_width"] = d[["width_l", "width_r"]].min(axis=1)
    return d


def auc(y, s):
    """Mann-Whitney AUC; s higher should mean failure more likely (y=1)."""
    y = np.asarray(y, bool)
    s = np.asarray(s, float)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    ranks = pd.Series(s).rank().to_numpy()
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def cluster_bootstrap_auc(df, feat, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    objs = df["object"].unique()
    groups = {o: df[df["object"] == o] for o in objs}
    vals = []
    for _ in range(n):
        pick = rng.choice(objs, len(objs), replace=True)
        g = pd.concat([groups[o] for o in pick])
        vals.append(auc(g["y"], g[feat]))
    vals = np.array(vals, float)
    return np.nanpercentile(vals, [2.5, 97.5]).tolist()


def within_object_auc(df, feat, min_each=3):
    rows = []
    for o, g in df.groupby("object"):
        if g["y"].sum() >= min_each and (1 - g["y"]).sum() >= min_each:
            rows.append((o, auc(g["y"], g[feat]), len(g)))
    if not rows:
        return np.nan, []
    w = np.array([r[2] for r in rows], float)
    a = np.array([r[1] for r in rows], float)
    return float(np.sum(w * a) / w.sum()), rows


def logo_logistic(df, feats):
    """Leave-one-object-out logistic regression; returns pooled out-of-fold AUC."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    oof = np.full(len(df), np.nan)
    X, y, obj = df[feats].to_numpy(float), df["y"].to_numpy(int), df["object"].to_numpy()
    for o in np.unique(obj):
        tr, te = obj != o, obj == o
        if y[tr].min() == y[tr].max():
            continue
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
        m.fit(X[tr], y[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]
    ok = ~np.isnan(oof)
    return auc(y[ok], oof[ok])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(PROJECT_ROOT / "config" / "hybrid_eval.yaml"))
    ap.add_argument("--out", default=str(SO / "hinge_analysis"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(a.config)

    d = load_trials(DEFAULT_TABLES)
    states = {s: settled_object_state(s, cfg) for s in sorted(d["scene"].unique())}
    d = add_features(d, states)

    # unit of analysis: one executed candidate pose per (scene, seed); identical poses executed by
    # several variants of the study collapse into one row (their labels are audited to agree)
    key_cols = ["scene", "seed"] + [c for c in d.columns if c.endswith("_obj") or c.endswith(("_ax_w", "_ay_w", "_az_w", "_jx_w", "_jy_w", "_jz_w"))]
    d["pose_key"] = d[key_cols].round(5).astype(str).agg("|".join, axis=1)
    # collisions during lift/hold are a different failure mechanism: keep only drop / loss of contact
    slip_fail = d["fail_stage"].isin(LIFT_STAGES) & d["reason"].str.match(r"^(dropped|lost_contact)")
    lift = d[d["success"].astype(bool) | slip_fail].copy()
    excluded_lift_collisions = int((d["fail_stage"].isin(LIFT_STAGES) & ~slip_fail).sum())
    lift["y"] = (~lift["success"].astype(bool)).astype(int)    # 1 = dropped / lost contact after closing
    agree = lift.groupby("pose_key")["y"].nunique()
    uniq = lift.drop_duplicates("pose_key").copy()

    feats = ["hinge_arm_m", "hinge_arm_rel", "jaw_along_axis", "com_mid_dist_xy", "pair_dist_m",
             "grasp_above_com", "approach_down", "hinge_line_tilt", "min_width"]
    rows = []
    for f in feats:
        w_auc, per_obj = within_object_auc(uniq, f)
        rows.append(dict(feature=f, pooled_auc=auc(uniq["y"], uniq[f]),
                         pooled_auc_ci95_objboot=cluster_bootstrap_auc(uniq, f),
                         within_object_auc=w_auc, n_objects_within=len(per_obj)))
    res = pd.DataFrame(rows)

    base = ["pair_dist_m", "min_width", "approach_down", "grasp_above_com"]
    hinge = ["hinge_arm_m", "jaw_along_axis"]
    logo = {"base": logo_logistic(uniq, base), "hinge_only": logo_logistic(uniq, hinge),
            "base+hinge": logo_logistic(uniq, base + hinge)}

    # failure rate by hinge-arm quartile
    uniq["arm_bin"] = pd.qcut(uniq["hinge_arm_m"], 4, labels=["Q1 low", "Q2", "Q3", "Q4 high"])
    by_bin = uniq.groupby("arm_bin", observed=True).agg(n=("y", "size"), fail_rate=("y", "mean"),
                                                        arm_lo=("hinge_arm_m", "min"), arm_hi=("hinge_arm_m", "max"))
    per_obj = uniq.groupby("object").agg(n=("y", "size"), fails=("y", "sum"),
                                         median_arm_mm=("hinge_arm_m", lambda x: 1000 * x.median()),
                                         median_jaw_along=("jaw_along_axis", "median"))

    def _robust(g):
        g = g.copy()
        q = pd.qcut(g["hinge_arm_m"].rank(method="first"), 4, labels=False)
        return {"n": int(len(g)), "fails": int(g["y"].sum()),
                "pooled_auc_hinge_arm": auc(g["y"], g["hinge_arm_m"]),
                "within_object_auc_hinge_arm": within_object_auc(g, "hinge_arm_m")[0],
                "within_object_auc_jaw_along": within_object_auc(g, "jaw_along_axis")[0],
                "fail_rate_by_arm_quartile": g.groupby(q)["y"].mean().round(4).tolist(),
                "logo_auc": {"base": logo_logistic(g, base), "base+hinge": logo_logistic(g, base + hinge)}}

    top = uniq.groupby("object")["y"].sum().idxmax()
    robustness = {"all": _robust(uniq), f"without_{top}": _robust(uniq[uniq["object"] != top])}
    summary = {
        "n_trials_all": int(len(d)), "n_trials_reached_lift": int(len(lift)),
        "n_unique_poses_reached_lift": int(len(uniq)), "n_fail_after_close": int(uniq["y"].sum()),
        "label_disagreements_same_pose": int((agree > 1).sum()),
        "excluded_lift_hold_collision_trials": excluded_lift_collisions,
        "pose_check_max_err_m": float(d["pose_check_err_m"].max()),
        "object_mass_kg": {k: round(v["mass"], 4) for k, v in states.items()},
        "logo_logistic_auc": logo,
        "robustness": robustness,
        "corr_hinge_arm_vs_com_mid_dist": float(np.corrcoef(uniq["hinge_arm_m"], uniq["com_mid_dist_xy"])[0, 1]),
        "failure_mix_all_trials": d.loc[~d["success"].astype(bool), "reason"]
                                   .str.replace(r"^(command|execution)_collision:.*ground.*", "ground_collision", regex=True)
                                   .str.replace(r"^(command|execution)_collision:.*", "gripper/arm_collision", regex=True)
                                   .value_counts().to_dict(),
    }
    res.to_csv(out / "feature_auc.csv", index=False)
    by_bin.to_csv(out / "fail_rate_by_hinge_arm_quartile.csv")
    per_obj.to_csv(out / "per_object.csv")
    uniq.drop(columns=["pose_key"]).to_csv(out / "lift_trials_with_features.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    _figure(uniq, by_bin, out)

    pd.set_option("display.width", 160)
    print(json.dumps(summary, indent=1, default=float))
    print(res.round(3).to_string(index=False))
    print(by_bin.round(4))
    print(per_obj.round(3))
    return summary


def _figure(uniq, by_bin, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    ax = axs[0]
    ax.bar(range(len(by_bin)), by_bin["fail_rate"], color="#257de0", width=0.6)
    for i, (n, f) in enumerate(zip(by_bin["n"], by_bin["fail_rate"])):
        ax.text(i, f, f"{f:.0%}\nn={n}", ha="center", va="bottom", fontsize=8, color="#666666")
    ax.set_xticks(range(len(by_bin)), [f"{b}\n{1000*lo:.0f}-{1000*hi:.0f} mm" for b, lo, hi in
                                       zip(by_bin.index, by_bin["arm_lo"], by_bin["arm_hi"])], fontsize=8)
    ax.set_ylabel("drop / loss-of-contact rate")
    ax.set_title("Failure after closing vs hinge lever arm", loc="left", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax = axs[1]
    for y, c, lab in ((0, "#257de0", "held"), (1, "#f47230", "dropped / lost contact")):
        g = uniq[uniq["y"] == y]
        ax.scatter(1000 * g["hinge_arm_m"], g["jaw_along_axis"], s=10, alpha=0.6, color=c, label=lab,
                   edgecolors="white", linewidths=0.3)
    ax.set_xlabel("hinge lever arm h [mm]")
    ax.set_ylabel("|jaw axis . hinge line| (mean of arms)")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Trials that entered the lift", loc="left", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "hinge_torque.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
