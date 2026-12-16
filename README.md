# Scanned-object geometry sensing pilot

GraspMoE OBB augmentation has also been tested while preserving the saved
diffusion predictions exactly. Under shared execution budgets, sparse augmentation
gave 326/656 (49.7%) versus the prior hybrid's 318/656; dense top-and-side sampling
gave 319/656 but increased objects with a successful grasp from 5/10 to 8/10.
Mouse and scissors remain unsolved, and dense sampling regressed some easy objects.
See the [geometry augmentation ablation and real simulation replays](docs/graspmoe_geometry_augmentation.md).

Optional source-balanced hybrid candidates and soft collision-risk ranking are
now available. On the existing ten objects with two new shared initial-joint
perturbations (0.005 rad), equal-budget evaluation gave rule 301/656 (45.9%),
simple fusion 287/656 (43.8%), and fusion + soft ranking 318/656 (48.5%). The
default rule method is retained: bowls regressed and difficult-object coverage
did not improve. See [the protocol, results and commands](docs/hybrid_candidates_validation.md).

The project now contains ten Google Scanned Objects models. The perception module
exports 18-D multi-scale PCA surface features and optionally saves raw five-view
RGB-D/calibration/masks with `run_perception.py --save-rgbd`. A local random-forest
grasp-ranking pilot is evaluated with leave-one-object-out folds; it did not beat
the existing top-five ranking and is not enabled by default. Pretrained grasp/point
encoders have been researched. A first pretrained GraspGen-X mug run is now complete.

See [expanded-object results and geometry-learning notes](docs/expanded_objects_and_geometry_learning.md).

GraspGen-X now has an optional server adapter with explicit MuJoCo TCP calibration,
point-cloud SHA256 binding, geometric filtering and bimanual pairing. CUDA PyTorch
and official weights are installed. In-process inference avoids a localhost ZMQ
timeout: 100 predictions produced 29 mug pairs, with 15/29 successful executions
(51.7%, versus the earlier rule method's 32/40). This first run does not show an
improvement; 11 of 14 failures involved inter-gripper collisions. The rule method
remains the default. See [setup, results and comparison commands](docs/graspgenx_integration.md).

An optional `--pair-screen` now checks the real fingertip collision boxes during
straight approach and sampled closing before pair ranking/NMS. In a ten-object
paired development run, network successes changed from 69/139 to 70/121 and
collision failures from 62 to 36. Candidate coverage stayed at six objects; this
does not establish a general improvement over the rule method. The comparison
preset also restores MuJoCo solver warm-start state between trials. See the
[screening report](docs/pair_collision_screening.md) for discarded successes,
limitations and full reproducible results. Existing default behavior is unchanged.

# Optional collision-aware trajectory planning

The original min-jerk timing remains the default. Two explicit presets are available:

```powershell
cd dual_arm_example
# Original timing + robot/environment collision avoidance and command rejection
python run_eval.py --config config/collision_aware.yaml --method visual --scenes gso_mug gso_bowl gso_mouse --candidates-dir results/scanned_objects/perception --headless

# Ruckig timing + the same collision constraints (install ruckig, or build the vendored Windows bridge)
python tools/build_ruckig.py
python run_eval.py --config config/ruckig_collision.yaml --method visual --scenes gso_mug gso_bowl gso_mouse --candidates-dir results/scanned_objects/perception --headless
```

Ruckig time-parameterizes the existing Cartesian segments; it does not impose joint
acceleration/jerk limits after IK or provide global obstacle search. Collision checks
cover enabled model collision geoms at control ticks and before issuing commands;
they are not continuous swept-volume guarantees. Normal finger/object grasp contacts
are allowed. See [the experiment report](docs/planning_optimization_evaluation.md).

# v2 quick start (refactored pipeline)

> The sections further down describe the original v1 script. Since v2 the code lives in the
> `dual_arm_example/bimanual_grasp/` package; the v1 script is preserved in `dual_arm_example/legacy/`.
> Full change report (Chinese): [docs/work_report.md](docs/work_report.md).

```bash
cd dual_arm_example
pip install -r requirements.txt

# 1) visual 6-DoF candidates: 5-view RGB-D -> point cloud -> single-arm grasps -> bimanual pairs
python run_perception.py --figures                    # -> results/visual_candidates/

# 2) closed-loop evaluation (5 stages, min-jerk point-to-point planning between stages)
python run_eval.py --method visual --headless         # or --method aabb (baseline)
python run_eval.py --method aabb --scenes cup mug     # with the MuJoCo viewer
python run_eval.py --no-planning ...                  # v1 behaviour (hold target, fixed time)
python run_eval.py --set stage.lift_height=0.2 --repeat 5 --qpos-noise 0.01

# 3) figures, tables, dataset
python run_analysis.py results/<run_a> results/<run_b> --out results/analysis

# tests (pytest optional)
python tests/test_core.py
```

| package module | role |
|---|---|
| `config.py` + `config/default.yaml` | every parameter in one place (dataclasses, `--set key=value`) |
| `sim.py` | MuJoCo/mink context, arm handles, IK step, gravity compensation |
| `planning.py` | min-jerk SE(3) point-to-point planner, via-point obstacle avoidance, dual-arm sync |
| `evaluator.py` | 5-stage grasp evaluation, failure reasons, quality score |
| `candidates.py` | candidate data type, AABB baseline sampler, npz save/load in the object frame |
| `perception/` | rendering, fusion, filtering, shape model, 6-DoF sampling, bimanual pairing |
| `analysis/` | aggregation, report figures/tables, dataset export |
| `tools/` | primitive object/scene generator, scene sanity check |

---

# 📘 README (English Version)
  
# Dual-Arm Grasp Pair Evaluation System (Scheme B)

This project provides a complete evaluation pipeline for **dual UR5 robot arms** performing **ground grasping (Scheme B)** using **MuJoCo + Mink**.  
It samples grasp-pair candidates, runs multi-stage simulations, and outputs success rate, slip metrics, contact statistics, and relative pose errors.

***

## 📂 Project Structure

The project is organized as follows:

    ├── assets/dual_arm_and_single_arm      # Robot models, meshes, scenes
    ├── data                                 # Auto-generated trajectory data
    ├── EnvironmentAndObjects                # Robot and object classes
    ├── utils                                # Utilities (visualization, conversions)
    ├── tools                                # Scene generation scripts
    ├── results                              # Evaluation outputs
    ├── batch_grasp_pair_eval_schemeB.py     # ★ Main program
    └── trans_single_arm_2_dual.py           # Single → dual arm demo

### assets/

Contains:

*   Dual UR5 model XML files
*   All meshes (UR5, Robotiq gripper, base stand, Panda model, etc.)
*   Scene XMLs
*   Object XML files

### EnvironmentAndObjects/

Core components:

*   `robot_arm.py` — UR5 control helper for Mink & MuJoCo
*   `scene_object.py` — Object class

### utils/

Reusable tools:

*   trajectory visualization
*   trajectory scaling
*   common utilities

### tools/

Scene generation & path patching tools.

***

## 🚀 Main Program: batch\_grasp\_pair\_eval\_schemeB.py

This script implements full **dual-arm ground grasp evaluation (Scheme B)**.

### Main features:

### 1. Automatic scene loading

From `assets/.../scenes/scene_*.xml`.

### 2. Automatic object discovery

Finds the **single freejoint object** in the scene.

### 3. Adaptive grasp-pair sampling

Based on the object AABB:

*   sample two grasp points
*   compute approach direction
*   convert to world / center / object coordinates

### 4. Five-stage evaluation

| Stage | Meaning                             |
| ----- | ----------------------------------- |
| 1     | Pregrasp pose                       |
| 2     | Grasp pose alignment                |
| 3     | Close gripper and establish contact |
| 4     | Lift the object                     |
| 5     | Hold and measure slip/stability     |

### 5. Per-candidate metrics:

*   success / failure reasons
*   lift height
*   slip amount
*   RMS linear & angular velocity
*   closed-chain relative pose error
*   contact ratio
*   minimum finger–object distance
*   contact force stats

Results are written into:

    results/20260126_xxxxxx/
        ├── scene_xxx.csv
        ├── scene_xxx_stage_metrics.csv
        ├── top5_scene_xxx.json
        └── summary_all.json

***

## ▶️ Run the Evaluation

```bash
python batch_grasp_pair_eval_schemeB.py
```

### Keyboard Controls (MuJoCo Viewer)

| Key   | Description          |
| ----- | -------------------- |
| q     | Quit                 |
| space | Pause / resume       |
| .     | Step forward         |
| n     | Skip candidate       |
| v     | Toggle grasp markers |

***

## ▶️ Single-arm / Dual-arm Execution Demo

To visualize single-arm or dual-arm trajectory playback:

```bash
python trans_single_arm_2_dual.py
```

Functions:

*   `execute_trajectory_general` → single-arm
*   `execute_object_centric_trajectory` → dual-arm coordinated motion

***

## 🔨 Generate Scene Files Automatically

```bash
python tools/generate_scenes.py
```
# 📘 README (English)

# Dual-Arm Grasp Pair Evaluation System (Scheme B)

This project provides a complete evaluation pipeline for **dual UR5 robot arms** performing **ground grasping (Scheme B)** using **MuJoCo + Mink**.  
It samples grasp-pair candidates, runs multi-stage simulations, and outputs success rate, slip metrics, contact statistics, and relative pose errors.

***

## 📂 Project Structure

The project is organized as follows:

    ├── assets/dual_arm_and_single_arm      # Robot models, meshes, scenes
    ├── data                                 # Auto-generated trajectory data
    ├── EnvironmentAndObjects                # Robot and object classes
    ├── utils                                # Utilities (visualization, conversions)
    ├── tools                                # Scene generation scripts
    ├── results                              # Evaluation outputs
    ├── batch_grasp_pair_eval_schemeB.py     # ★ Main program
    └── trans_single_arm_2_dual.py           # Single → dual arm demo

### assets/

Contains:

*   Dual UR5 model XML files
*   All meshes (UR5, Robotiq gripper, base stand, Panda model, etc.)
*   Scene XMLs
*   Object XML files

### EnvironmentAndObjects/

Core components:

*   `robot_arm.py` — UR5 control helper for Mink & MuJoCo
*   `scene_object.py` — Object class

### utils/

Reusable tools:

*   trajectory visualization
*   trajectory scaling
*   common utilities

### tools/

Scene generation & path patching tools.

***

## 🚀 Main Program: batch\_grasp\_pair\_eval\_schemeB.py

This script implements full **dual-arm ground grasp evaluation (Scheme B)**.

### Main features:

### 1. Automatic scene loading

From `assets/.../scenes/scene_*.xml`.

### 2. Automatic object discovery

Finds the **single freejoint object** in the scene.

### 3. Adaptive grasp-pair sampling

Based on the object AABB:

*   sample two grasp points
*   compute approach direction
*   convert to world / center / object coordinates

### 4. Five-stage evaluation

| Stage | Meaning                             |
| ----- | ----------------------------------- |
| 1     | Pregrasp pose                       |
| 2     | Grasp pose alignment                |
| 3     | Close gripper and establish contact |
| 4     | Lift the object                     |
| 5     | Hold and measure slip/stability     |

### 5. Per-candidate metrics:

*   success / failure reasons
*   lift height
*   slip amount
*   RMS linear & angular velocity
*   closed-chain relative pose error
*   contact ratio
*   minimum finger–object distance
*   contact force stats

Results are written into:

    results/20260126_xxxxxx/
        ├── scene_xxx.csv
        ├── scene_xxx_stage_metrics.csv
        ├── top5_scene_xxx.json
        └── summary_all.json

***

## ▶️ Run the Evaluation

```bash
python batch_grasp_pair_eval_schemeB.py
```

### Keyboard Controls (MuJoCo Viewer)

| Key   | Description          |
| ----- | -------------------- |
| q     | Quit                 |
| space | Pause / resume       |
| .     | Step forward         |
| n     | Skip candidate       |
| v     | Toggle grasp markers |

***

## ▶️ Single-arm / Dual-arm Execution Demo

To visualize single-arm or dual-arm trajectory playback:

```bash
python trans_single_arm_2_dual.py
```

Functions:

*   `execute_trajectory_general` → single-arm
*   `execute_object_centric_trajectory` → dual-arm coordinated motion

***

## 🔨 Generate Scene Files Automatically

```bash
python tools/generate_scenes.py
```
# What the CSV logs contain (field meanings)

Each run writes results into `results/<timestamp>/` and produces **two CSV files per scene**:

1.  **Candidate-level CSV**: `<scene_name>.csv`
    *   **One row per grasp candidate** (one left/right grasp pair).
    *   Contains grasp-point data + final metrics.

2.  **Stage-level CSV**: `<scene_name>_stage_metrics.csv`
    *   **Exactly 5 rows per candidate** (Stage1\~Stage5).
    *   If a stage fails, the remaining stages are still written and marked as `skipped_due_to_failure(...)`.

***

## 1) `<scene_name>.csv` (candidate-level) field meanings

### A. Identifiers

*   **scene**: scene name (typically the `scene_*.xml` filename without extension)
*   **object\_body**: the object body name (the freejoint object body)
*   **candidate\_id**: candidate index (starts at 0)
*   **pair\_dist**: distance between left/right grasp points in **world frame** (meters)

***

### B. Grasp point positions (world frame)

Positions of the grasp points in world coordinates (meters):

*   **left\_x\_w, left\_y\_w, left\_z\_w**
*   **right\_x\_w, right\_y\_w, right\_z\_w**

***

### C. Grasp point offsets relative to the AABB center

Offsets from the object AABB geometric center (meters):

*   **left\_x\_center, left\_y\_center, left\_z\_center**
*   **right\_x\_center, right\_y\_center, right\_z\_center**

> Computed as `*_center = *_w - center_w`, where `center_w` is the AABB center in world frame.

***

### D. Grasp point positions in the object/body frame

World-to-object transformed grasp points (meters):

*   **left\_x\_obj, left\_y\_obj, left\_z\_obj**
*   **right\_x\_obj, right\_y\_obj, right\_z\_obj**

> These coordinates are more stable across object motion (useful for reproducibility).

***

### E. Approach direction (world frame)

The code uses the grasp frame rotation matrix **Z-axis** as the approach direction (unitless direction vector):

*   **left\_ax\_w, left\_ay\_w, left\_az\_w**
*   **right\_ax\_w, right\_ay\_w, right\_az\_w**

***

### F. Final evaluation metrics

Returned by `evaluate_candidate()` as `metrics`:

*   **success**: success flag (1=success, 0=failure)

*   **has\_contact**: whether fingertip–object contact exists after closing (1/0)

*   **lift\_height**: lifted height (m), typically Δz from the initial object height

*   **hold\_duration**: hold duration (s)

*   **max\_slip**: maximum slip distance (m)
    > Computed from the change of object-to-gripper relative transforms over time (max of left/right).

*   **obj\_v\_rms**: RMS linear velocity of the object (m/s)

*   **obj\_w\_rms**: RMS angular velocity of the object (rad/s)
    > From MuJoCo `data.cvel`, aggregated over the hold phase.

*   **contact\_ratio**: fraction of hold frames with fingertip–object contact (0\~1)

*   **min\_contact\_dist**: minimum contact distance (m)
    > From MuJoCo contact `c.dist` (near 0 or negative when in contact/penetration).

*   **rel\_pos\_err**: relative position error between the two end-effectors (m)

*   **rel\_rot\_err\_deg**: relative rotation error between the two end-effectors (degrees)
    > The target relative transform is captured at the “grasped” moment (closed-chain reference).

*   **contact\_force\_n\_mean**: mean norm of contact force (Newtons, N)

*   **contact\_force\_n\_count**: number of valid samples used for the force average
    > Force extracted via `mj_contactForce` and averaged per stage.

*   **fail\_stage**: stage name where the failure occurred (e.g., `Stage3_close`, `Stage4_lift`, `exception`)

*   **fail\_reason**: failure reason string (e.g., `no_contact`, `dropped`, `ik_fail:...`, `viewer_closed`)

***

## 2) `<scene_name>_stage_metrics.csv` (stage-level) field meanings

This CSV logs **5 rows per candidate** for:

1.  `Stage1_pregrasp`
2.  `Stage2_grasp`
3.  `Stage3_close`
4.  `Stage4_lift`
5.  `Stage5_hold`

### A. Identifiers & stage info

*   **scene**: scene name
*   **object\_body**: object body name
*   **candidate\_id**: candidate index
*   **stage\_idx**: stage index (1\~5)
*   **stage**: stage name string
*   **stage\_ok**: stage success flag (1=ok, 0=failure/skipped)
*   **fail\_reason**: reason string
    *   For auto-filled remaining stages after failure: `skipped_due_to_failure(StageX:reason)`

***

### B. Time and object pose snapshot

*   **sim\_time**: simulation time at the moment the row is written (s)
*   **obj\_x, obj\_y, obj\_z**: object position in world frame (m)

***

### C. Stage metrics (may be NaN depending on stage)

These match the candidate-level metrics, but are **stage-specific snapshots/statistics**. If a metric is not applicable for a stage, it is written as `NaN` (per your defaults):

*   **lift\_height** (m)
*   **hold\_duration** (s)
*   **max\_slip** (m)
*   **obj\_v\_rms** (m/s)
*   **obj\_w\_rms** (rad/s)
*   **contact\_ratio** (0\~1)
*   **min\_contact\_dist** (m)
*   **rel\_pos\_err** (m)
*   **rel\_rot\_err\_deg** (deg)
*   **contact\_force\_n\_mean** (N)
*   **contact\_force\_n\_count** (count)

***

