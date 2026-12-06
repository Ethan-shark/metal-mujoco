"""Gate for the fused smooth-dynamics kernel (mjb_kernels.SMOOTH_SOURCE via mjb_smooth.FusedSmooth) and the fused
integrator (INTEGRATE_SOURCE via FusedIntegrate): compares every output with the op versions
mjb_smooth.forward_smooth / integrate (NumPy) on the same states.

  python gate_mjb_smooth.py MODEL.xml [--fp64] [--mlx] [--states S.npz]

Default: kernel as C++ on the CPU (kshim), FP32; --fp64 both in double; --mlx (Mac) kernel as Metal vs NumPy FP32.
"""
import argparse
import json
import sys

import numpy as np

from metal_mujoco import mjb_smooth as BS
from metal_mujoco import mjb_xp
import gate_mjw_oracle as O

KEYS = ["xpos", "xquat", "xmat", "xipos", "ximat", "xanchor", "xaxis", "subtree_com", "cinert", "cdof", "M", "cvel",
        "cdof_dot", "qfrc_bias", "qfrc_passive", "qfrc_actuator", "actuator_force", "qfrc_smooth", "qacc_smooth"]


def compare(mjm, qpos, qvel, ctrl, fp64, mlx):
    dt = np.float64 if fp64 else np.float32
    xr = mjb_xp.XP("numpy", dt)
    dr = BS.DeviceModel(mjm, xr)
    ref = BS.forward_smooth(xr, dr, xr.asarray(qpos), xr.asarray(qvel), xr.asarray(ctrl))
    xk = mjb_xp.XP("mlx") if mlx else xr
    dk = BS.DeviceModel(mjm, xk) if mlx else dr
    out = BS.FusedSmooth(dk)(xk.asarray(qpos), xk.asarray(qvel), xk.asarray(ctrl))
    rel = {}
    for k in KEYS:
        a, b = np.asarray(xk.to_numpy(out[k]), np.float64), np.asarray(ref[k], np.float64)
        if a.shape != b.shape:
            rel[k] = f"shape {a.shape} vs {b.shape}"
            continue
        rel[k] = float(np.abs(a-b).max()/max(1., np.abs(b).max())) if b.size else 0.
    # integration (mjb_kernels.INTEGRATE_SOURCE) from the reference forward pass and a perturbed acceleration
    rng = np.random.default_rng(0)
    qacc = np.asarray(ref["qacc_smooth"], np.float64)*1.1+rng.normal(0, 1., (qpos.shape[0], mjm.nv))
    qacc = qacc.astype(dt)
    rq, rv = BS.integrate(xr, dr, xr.asarray(qpos), xr.asarray(qvel), ref, BS.mv_ref(xr, ref["M"], qacc))
    kf = {k: xk.asarray(np.asarray(ref[k])) for k in ("M", "actuator_force")}
    kq, kv = BS.FusedIntegrate(dk)(xk.asarray(qpos), xk.asarray(qvel), kf["M"], xk.asarray(qacc), kf["actuator_force"])
    for k, a, b in (("int_qpos", kq, rq), ("int_qvel", kv, rv)):
        a, b = np.asarray(xk.to_numpy(a), np.float64), np.asarray(b, np.float64)
        rel[k] = float(np.abs(a-b).max()/max(1., np.abs(b).max()))
    tol = 1e-12 if fp64 else 1e-4
    ok = all(isinstance(v, float) and v < tol for v in rel.values())
    return ok, {k: (float(f"{v:.2e}") if isinstance(v, float) else v) for k, v in rel.items()}


def main():
    import mujoco as mj
    ap = argparse.ArgumentParser()
    ap.add_argument("xml")
    ap.add_argument("--fp64", action="store_true")
    ap.add_argument("--mlx", action="store_true")
    ap.add_argument("--states", default="")
    a = ap.parse_args()
    mjm = mj.MjModel.from_xml_path(a.xml)
    if a.states:
        z = np.load(a.states)
        qpos, qvel, ctrl = z["qpos"], z["qvel"], z["ctrl"]
    else:
        q1, v1, c1, _ = O.states(mj, mjm, 8, 2, settle=40)
        q2, v2, c2, _ = O.states(mj, mjm, 8, 4, settle=40, kick=2.)
        qpos, qvel, ctrl = (np.concatenate(p) for p in ((q1, q2), (v1, v2), (c1, c2)))
        ctrl = ctrl*4.                 # also drive actuators into their ctrl / force clamps
    if not a.fp64:
        qpos, qvel, ctrl = (v.astype(np.float32).astype(np.float64) for v in (qpos, qvel, ctrl))
    ok, rel = compare(mjm, qpos, qvel, ctrl, a.fp64, a.mlx)
    eng = "metal" if a.mlx else ("cpu-shim-fp64" if a.fp64 else "cpu-shim")
    print("MJB_SMOOTH_OK" if ok else "MJB_SMOOTH_FAILED", json.dumps(dict(engine=eng, worlds=int(qpos.shape[0]), rel=rel)),
          flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
