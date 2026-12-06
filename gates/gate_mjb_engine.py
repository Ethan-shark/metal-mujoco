"""Gate for the batched engine (mjb_*): against the FP64 reference (mjm_step) on the same backend semantics.

  NumPy FP64: every stage and 50-step trajectories must equal the reference to rounding (row order differs).
  NumPy FP32 / MLX FP32: one-step quantities at FP32 level; trajectories within the FP32 divergence envelope.

  python gate_mjb_engine.py MODEL.xml [--backend numpy|mlx] [--fp32]
"""
import argparse
import json
import sys
import time

import numpy as np

from metal_mujoco import mjb_step as BE
from metal_mujoco import mjb_xp
from metal_mujoco import mjm_step as E
import gate_mjw_oracle as O


def profile(eng, st, ctrl, xp, reps=5, tg=()):
    """Milliseconds per stage, each stage evaluated on its own (includes per-stage launch overhead)."""
    from metal_mujoco import mjb_smooth as BS
    from metal_mujoco import mjb_solver as BV
    tm = {}

    def t(name, fn):
        def leaves(o):
            if isinstance(o, dict):
                return [v for x in o.values() for v in leaves(x)]
            if isinstance(o, (tuple, list)):
                return [v for x in o for v in leaves(x)]
            return [o] if hasattr(o, "shape") else []
        t0 = time.perf_counter()
        for _ in range(reps):
            out = fn()
            xp.eval(*leaves(out))
        tm[name] = round((time.perf_counter()-t0)/reps*1e3, 2)
        return out
    fwd = t("smooth", lambda: BS.forward_smooth(xp, eng.d, st["qpos"], st["qvel"], ctrl))
    if eng.fs is not None:
        fwd = t("smooth_fused", lambda: eng.fs(st["qpos"], st["qvel"], ctrl))
    if eng.fc is not None:
        t("contact_fused", lambda: eng.fc(st["qpos"], st["qvel"], fwd))
    con = t("collision", lambda: eng.col(fwd["xpos"], fwd["xmat"]))
    efc = t("constraint", lambda: eng.con.make(st["qpos"], st["qvel"], fwd["cdof"], fwd["subtree_com"], con))
    if eng.fused_solver:
        t("solve_fused", lambda: BV.solve_fused(eng.con, fwd["M"], fwd["qfrc_smooth"], fwd["qacc_smooth"],
                                                st["qacc_warmstart"], efc))
        t("solve_fused_serial", lambda: BV.solve_fused(eng.con, fwd["M"], fwd["qfrc_smooth"], fwd["qacc_smooth"],
                                                       st["qacc_warmstart"], efc, simd=False))
        for n in tg:
            t(f"solve_simd_tg{n}", lambda n=n: BV.solve_fused(eng.con, fwd["M"], fwd["qfrc_smooth"], fwd["qacc_smooth"],
                                                             st["qacc_warmstart"], efc, tg_rows=n))
    if eng.fi is not None:
        t("integrate_fused", lambda: eng.fi(st["qpos"], st["qvel"], fwd["M"], st["qacc_warmstart"], fwd["actuator_force"]))
    if eng.fs is not None and eng.fc is not None and eng.fi is not None:
        def chain():
            f = eng.fs(st["qpos"], st["qvel"], ctrl)
            e, _ = eng.fc(st["qpos"], st["qvel"], f)
            qacc = BV.solve_fused(eng.con, f["M"], f["qfrc_smooth"], f["qacc_smooth"], st["qacc_warmstart"], e)[0]
            return eng.fi(st["qpos"], st["qvel"], f["M"], qacc, f["actuator_force"])
        t("chain_fused", chain)                       # the four kernels back to back, outside Engine.step
    t("engine_step_all_outputs", lambda: eng.step(st, ctrl))
    t("solve_ops", lambda: BV.solve(eng.con, fwd["M"], fwd["qfrc_smooth"], fwd["qacc_smooth"], st["qacc_warmstart"], efc))
    return tm


def main():
    import mujoco as mj
    ap = argparse.ArgumentParser()
    ap.add_argument("xml")
    ap.add_argument("--backend", default="numpy")
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--worlds", type=int, default=8)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--tg", type=str, default="", help="bench: also time the SIMD solver with these on-chip J row counts")
    ap.add_argument("--fused", action="store_true", help="fused kernels on NumPy too (C++ via kshim)")
    ap.add_argument("--bench", type=str, default="", help="comma list of world counts to time (MLX)")
    a = ap.parse_args()
    mjm = mj.MjModel.from_xml_path(a.xml)
    qpos, qvel, ctrl, _ = O.states(mj, mjm, a.worlds, 2, settle=40)
    qpos2, qvel2, ctrl2, _ = O.states(mj, mjm, a.worlds, 4, settle=40, kick=2.)
    qpos, qvel, ctrl = (np.concatenate(p) for p in ((qpos, qpos2), (qvel, qvel2), (ctrl, ctrl2)))
    W = qpos.shape[0]
    fp32 = a.fp32 or a.backend == "mlx"
    if fp32:
        qpos, qvel, ctrl = (v.astype(np.float32).astype(np.float64) for v in (qpos, qvel, ctrl))
    xp = mjb_xp.XP(a.backend, np.float32 if (a.fp32 and a.backend == "numpy") else None)
    ref = E.Engine(mjm)
    fz = dict(fused_solver=True, fused_constraint=True, fused_smooth=True) if a.fused else {}
    eng = BE.Engine(mjm, xp, **fz)
    # one step, stage by stage
    rst = ref.reset(qpos, qvel)
    rf = ref.forward(rst, ctrl)
    bst = eng.reset(qpos, qvel)
    t0 = time.perf_counter()
    bst1, info = eng.step(bst, ctrl)
    xp.eval(bst1["qpos"])
    first_s = time.perf_counter()-t0
    bf = info["fwd"]
    T = xp.to_numpy
    rel = lambda a_, b_: float(np.abs(a_-b_).max()/max(1., np.abs(b_).max()))  # noqa: E731
    stage = dict(xpos=rel(T(bf["xpos"]), rf["xpos"]), cdof=rel(T(bf["cdof"]), rf["cdof"]), M=rel(T(bf["M"]), rf["M"]),
                 qfrc_bias=rel(T(bf["qfrc_bias"]), rf["qfrc_bias"]), qfrc_smooth=rel(T(bf["qfrc_smooth"]), rf["qfrc_smooth"]),
                 qacc_smooth=rel(T(bf["qacc_smooth"]), rf["qacc_smooth"]))
    ncon_b = T(info["ncon"]).tolist()
    ncon_r = [len(c) for c in rf["contacts"]]
    nefc_b = T(info["efc"]["mask"]).sum(1).tolist()
    nefc_r = rf["efc"]["nefc"].tolist()
    # trajectories
    rq, bq = [], []
    for _ in range(a.steps):
        rst, _ = ref.step(rst, ctrl)
        bst, inf = eng.step(bst, ctrl)
        rq.append(rst["qpos"])
        bq.append(T(bst["qpos"]))
    dq = np.abs(np.stack(bq)-np.stack(rq)).max((1, 2))
    marks = [s for s in (1, 5, 10, 20, 50) if s <= a.steps]
    lim_stage = 1e-4 if fp32 else 1e-9
    ok = (ncon_b == ncon_r and nefc_b == nefc_r and all(v < lim_stage for v in stage.values())
          and dq[0] < (1e-5 if fp32 else 1e-12) and dq[min(9, a.steps-1)] < (1e-3 if fp32 else 1e-9))
    rep = dict(model=a.xml, backend=a.backend, fp32=fp32, worlds=W, stage={k: float(f"{v:.2e}") for k, v in stage.items()},
               ncon=ncon_b, nefc=nefc_b, traj_qpos={s: float(f"{dq[s-1]:.2e}") for s in marks},
               first_step_s=round(first_s, 3), overflow=int(T(inf["overflow"]).max()))
    if a.bench:
        rep["bench"] = {}
        for nw in map(int, a.bench.split(",")):
            idx = np.arange(nw) % W
            e2 = BE.Engine(mjm, xp, sync_done=True)
            s2 = e2.reset(qpos[idx], qvel[idx])
            c2 = xp.asarray(ctrl[idx])
            for _ in range(3):
                s2, _ = e2.step(s2, c2)
            xp.eval(s2["qpos"])
            def loop(n=30):
                nonlocal s2
                t0 = time.perf_counter()
                for _ in range(n):
                    s2, _ = e2.step(s2, c2)
                    xp.eval(s2["qpos"])
                return (time.perf_counter()-t0)/n
            dt = loop()
            stages = profile(e2, s2, c2, xp, tg=[int(v) for v in a.tg.split(",") if v])
            dt_after = loop()                  # same loop after the stage timings (GPU clock ramp vs loop cost)
            rep["bench"][nw] = dict(ms_per_step=round(dt*1e3, 2), ms_per_step_after=round(dt_after*1e3, 2),
                                    world_steps_per_s=int(nw/min(dt, dt_after)), stages_ms=stages)
    print("MJB_ENGINE_OK" if ok else "MJB_ENGINE_FAILED", json.dumps(rep), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
