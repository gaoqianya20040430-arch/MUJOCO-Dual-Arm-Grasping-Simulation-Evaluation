# Google Scanned Objects for dual-arm grasping

Scanned mesh/texture assets by the Google Scanned Objects contributors, distributed
by Kevin Zakka's [mujoco_scanned_objects](https://github.com/kevinzakka/mujoco_scanned_objects).
Original dataset: Laura Downs et al., *Google Scanned Objects: A High-Quality Dataset
of 3D Scanned Household Items*, 2022, https://arxiv.org/abs/2204.11918.

- Original OBJ and PNG assets: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- Original MJCF XML: MIT; see `LICENSE-MJCF.txt`.
- File identities (Git blob SHA-1) and source object names: `config/scanned_objects.json`.

Each folder preserves the original `model.xml`, `model.obj`, 32 convex collision
meshes and `texture.png`. Generated `object.xml` namespaces asset/geom names, adds
one freejoint, places the object in the dual-UR5 workspace, sets visual mass to
zero, and rescales collision density to a total mass of 0.20 kg. Mesh scale is 1.
Friction is `1.2 0.02 0.002` and `condim=4`, matching the project's existing objects.
Mass/friction are controlled assumptions, not measured properties of the scanned items.
Per-object `provenance.json` records dimensions and settling checks.

Regenerate wrappers and validate 1000-step settling from `dual_arm_example`:

```powershell
python tools/integrate_scanned_objects.py
```

Run evaluation with `--scenes gso_mug gso_bowl gso_mouse`; keep this explicit scene
list to separate scanned assets from the procedural stand-ins.
