"""Replay gate for the engine + task sensors against mjlab's own physics substeps (task_reference_export.py).

Every recorded substep (qpos/qvel/ctrl/warm start before mjw.step, per-world randomized model fields) is replayed
through Engine.forward + TaskSensors.sensordata and Engine.step; the results are compared with what mjlab recorded:
sensordata computed inside that mjw.step (pre-integration state), the solver acceleration and the state after it.

  python gate_task_sensors.py MODEL.xml TASK_DIR [--steps 40] [--fp32] [--backend mlx]
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from metal_mujoco import mjb_step as BE
from metal_mujoco import mjb_task_sensors as TS
from metal_mujoco import mjb_xp
import gate_mjb_dr as D


def main():
    import mujoco as mj
    ap = argparse.ArgumentParser()
    ap.add_argument("xml")
    ap.add_argument("task_dir")
    ap.add_argument("--steps", type=int, default=40, help="control steps replayed (x decimation substeps)")
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--backend", default="numpy")
    a = ap.parse_args()
    z = np.load(Path(a.task_dir)/"task_reference.npz")
    base, models, fields, _ = D.world_models(mj, a.xml, a.task_dir)
    N = len(models)
    T = min(a.steps, z["sub_qpos_in"].shape[0])
    K = z["sub_qpos_in"].shape[1]
    flat = lambda k: z[k][:T].reshape((T*K*N,)+z[k].shape[3:])  # noqa: E731   world index fastest
    qpos, qvel, ctrl, ws = (flat(k).astype(np.float64) for k in ("sub_qpos_in", "sub_qvel_in", "sub_ctrl",
                                                                 "sub_qacc_warmstart_in"))
    ref_sd, ref_qacc, ref_qpos = flat("sub_sensordata"), flat("sub_qacc"), flat("sub_qpos_out")
    WT = qpos.shape[0]
    dr = {k: np.tile(v, (WT//N,)+(1,)*(v.ndim-1)) for k, v in fields.items()}
    fp32 = a.fp32 or a.backend == "mlx"
    xp = mjb_xp.XP(a.backend, np.float32 if (fp32 and a.backend == "numpy") else None)
    eng = BE.Engine(base, xp, fused_solver=True, fused_constraint=True, fused_smooth=True)
    eng.set_dr(dr)
    sens = TS.TaskSensors(base, eng)
    st = dict(qpos=xp.asarray(qpos), qvel=xp.asarray(qvel), qacc_warmstart=xp.asarray(ws))
    f = eng.forward(st, ctrl)
    sd = np.asarray(xp.to_numpy(sens.sensordata(f)), np.float64)
    st2, _ = eng.step(st, ctrl)
    qpos2 = np.asarray(xp.to_numpy(st2["qpos"]))
    qacc = np.asarray(xp.to_numpy(f["qacc"]))
    ncon = np.asarray(xp.to_numpy(f["ncon"]))
    rep = dict(model=a.xml, backend=a.backend, fp32=fp32, replayed=WT, sensors={})
    ok = True
    for s in sens.sensors:
        sl = slice(s["adr"], s["adr"]+s["dim"])
        r, o = ref_sd[:, sl], sd[:, sl]
        if np.isnan(o).all():
            rep["sensors"][s["name"]] = "not computed"
            continue
        if s["type"] == TS.SENS_CONTACT and s["dataspec"] == 1:
            mis = int((r != o).any(1).sum())
            rep["sensors"][s["name"]] = dict(found_mismatch=mis, nonzero=int((r != 0).any(1).sum()))
            ok &= mis <= max(2, int(0.005*WT))
            continue
        err = np.abs(o-r).max(1)
        scale = np.maximum(1., np.abs(r).max(1))
        rel = err/scale
        e = dict(max_rel=float(rel.max()), p99_rel=float(np.quantile(rel, .99)), median_rel=float(np.median(rel)),
                 max_abs=float(err.max()), ref_max=float(np.abs(r).max()))
        rep["sensors"][s["name"]] = {k: float(f"{v:.3e}") for k, v in e.items()}
        # kinematic sensors: FP32 level; contact forces depend on the 10-iteration Newton solve (unconverged under
        # impacts; mujoco_warp itself moves by ~1e-2 relative on 1e-7 input changes, gate_mjw_oracle)
        lim = (1e-4, 1e-4) if s["type"] != TS.SENS_CONTACT else (5e-2, 1e-2)
        ok &= e["max_rel"] < lim[0] or e["p99_rel"] < lim[1]
    qerr = np.abs(qpos2-ref_qpos).max(1)
    aerr = np.abs(qacc-ref_qacc).max(1)/np.maximum(1., np.abs(ref_qacc).max(1))
    rep["qacc_rel"] = dict(max=float(f"{aerr.max():.3e}"), p99=float(f"{np.quantile(aerr, .99):.3e}"),
                           median=float(f"{np.median(aerr):.3e}"))
    rep["qpos_after_step"] = dict(max=float(f"{qerr.max():.3e}"), p99=float(f"{np.quantile(qerr, .99):.3e}"))
    rep["ncon_mean"] = float(ncon.mean())
    ok &= rep["qpos_after_step"]["p99"] < 1e-4
    print("TASK_SENSORS_OK" if ok else "TASK_SENSORS_FAILED", json.dumps(rep), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
