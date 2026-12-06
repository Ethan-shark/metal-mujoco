"""Gate for per-world model fields (domain randomization) in the fused engine, against the FP64 reference run on one
MuJoCo model per world.

Per-world fields come from mjlab (task_reference_export.py dr.npz + meta.json, indexed by mjlab's compiled model):
geom_friction and body_ipos are mapped onto the exported model by name; body/dof_invweight0 are recomputed per world
with mj_setConst (stat.meaninertia restored: mujoco_warp's set_const does not touch it) and compared with mjlab's
values. Reference: mjm_step.Engine on each world's model. Engine: mjb_step.Engine (fused kernels, C++ via kshim on
NumPy or Metal on MLX) with set_dr. Negative control: the same engine without set_dr must fail.

  python gate_mjb_dr.py MODEL.xml DR_DIR [--fp32] [--backend mlx] [--steps 20]
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from metal_mujoco import mjb_step as BE
from metal_mujoco import mjb_xp
from metal_mujoco import mjm_step as E
import gate_mjw_oracle as O


def world_models(mj, xml, dr_dir):
    dr = np.load(Path(dr_dir)/"dr.npz")
    meta = json.loads((Path(dr_dir)/"meta.json").read_text())
    base = mj.MjModel.from_xml_path(xml)
    gname = [mj.mj_id2name(base, mj.mjtObj.mjOBJ_GEOM, i) for i in range(base.ngeom)]
    bname = [mj.mj_id2name(base, mj.mjtObj.mjOBJ_BODY, i) or "world" for i in range(base.nbody)]
    gmap = [meta["geoms"].index(n) for n in gname]
    bmap = [meta["bodies"].index(n) for n in bname]
    W = dr["geom_friction"].shape[0]
    models, worst = [], dict(dof_invweight0=0., body_invweight0=0.)
    for w in range(W):
        m = mj.MjModel.from_xml_path(xml)
        mi = m.stat.meaninertia
        m.geom_friction[:] = dr["geom_friction"][w][gmap]
        m.body_ipos[:] = dr["body_ipos"][w][bmap]
        mj.mj_setConst(m, mj.MjData(m))
        m.stat.meaninertia = mi
        worst["dof_invweight0"] = max(worst["dof_invweight0"], float(
            np.abs(m.dof_invweight0-dr["dof_invweight0"][w]).max()/np.abs(dr["dof_invweight0"][w]).max()))
        worst["body_invweight0"] = max(worst["body_invweight0"], float(
            np.abs(m.body_invweight0-dr["body_invweight0"][w][bmap]).max()/np.abs(dr["body_invweight0"][w]).max()))
        models.append(m)
    fields = {k: np.stack([getattr(m, k) for m in models]) for k in
              ("geom_friction", "body_ipos", "body_invweight0", "dof_invweight0")}
    return base, models, fields, worst


def main():
    import mujoco as mj
    ap = argparse.ArgumentParser()
    ap.add_argument("xml")
    ap.add_argument("dr_dir")
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--backend", default="numpy")
    ap.add_argument("--steps", type=int, default=20)
    a = ap.parse_args()
    base, models, fields, worst = world_models(mj, a.xml, a.dr_dir)
    W = len(models)
    qpos, qvel, ctrl, _ = O.states(mj, base, W, 3, settle=40, kick=1.)
    fp32 = a.fp32 or a.backend == "mlx"
    if fp32:
        qpos, qvel, ctrl = (v.astype(np.float32).astype(np.float64) for v in (qpos, qvel, ctrl))
    # reference: one FP64 engine per world model
    ref = []
    for w, m in enumerate(models):
        e = E.Engine(m)
        st = e.reset(qpos[w:w+1], qvel[w:w+1])
        tr = []
        for _ in range(a.steps):
            st, _ = e.step(st, ctrl[w:w+1])
            tr.append(st["qpos"][0])
        ref.append(np.stack(tr))
    ref = np.stack(ref, 1)                                           # (T, W, nq)
    xp = mjb_xp.XP(a.backend, np.float32 if (fp32 and a.backend == "numpy") else None)

    def run(dr):
        eng = BE.Engine(base, xp, fused_solver=True, fused_constraint=True, fused_smooth=True)
        if dr is not None:
            eng.set_dr(dr)
        st = eng.reset(qpos, qvel)
        c = xp.asarray(ctrl)
        tr, nc = [], []
        for _ in range(a.steps):
            st, info = eng.step(st, c)
            tr.append(xp.to_numpy(st["qpos"]))
            nc.append(xp.to_numpy(info["ncon"]))
        return np.stack(tr), np.stack(nc)
    ours, ncon = run(fields)
    static, _ = run(None)
    # ablation: each field alone left at the model value must also be detected
    ablation = {}
    for k in fields:
        tr, _ = run({f: v for f, v in fields.items() if f != k})
        ablation[k] = float(np.abs(tr-ref).max())
    err = np.abs(ours-ref).max((1, 2))
    err_static = np.abs(static-ref).max((1, 2))
    marks = [s for s in (1, 5, 10, 20, 50) if s <= a.steps]
    lim1, lim10 = (1e-5, 1e-3) if fp32 else (1e-12, 1e-9)
    k10 = min(9, a.steps-1)
    ok_dr = err[0] < lim1 and err[k10] < lim10
    # a left-out field must move the trajectory clearly beyond the error actually measured with all fields (FP32:
    # the invweight0 fields change it by ~2e-4, below the 1e-3 FP32 trajectory tolerance but ~9x the measured error)
    floor = float(err.max())
    neg_caught = not (err_static[0] < lim1 and err_static[k10] < lim10) and all(
        v > 3*max(floor, 1e-12) for v in ablation.values())
    ok_set = all(v < 1e-4 for v in worst.values())
    spread = {k: float(np.abs(v-v[:1]).max()) for k, v in fields.items()}
    ok = ok_dr and neg_caught and ok_set
    print("MJB_DR_OK" if ok else "MJB_DR_FAILED", json.dumps(dict(
        model=a.xml, backend=a.backend, fp32=fp32, worlds=W, field_spread=spread, setconst_vs_mjlab=worst,
        traj_qpos={s: float(f"{err[s-1]:.2e}") for s in marks},
        without_dr={s: float(f"{err_static[s-1]:.2e}") for s in marks}, ablation_max_err={k: float(f"{v:.2e}") for k, v in ablation.items()},
        negative_control_caught=neg_caught,
        ncon_last=ncon[-1].astype(int).tolist())), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
