"""Multi-step gate: mjm_step.Engine (NumPy FP64) vs mujoco_warp 3.8.1 step on CPU (FP32), same start, same controls.

Contact-rich rollouts diverge chaotically between FP32 and FP64, so the gate is a short horizon: per step the max
|qpos| / |qvel| difference, and the step at which it first exceeds a threshold. A control run (mujoco_warp vs itself
with a 1e-7 input perturbation) gives the divergence that FP32 rounding alone produces, as the reference envelope.

  python gate_mjw_steps.py MODEL.xml [--steps 50]
"""
import argparse
import json
import sys

import numpy as np

from metal_mujoco import mjm_step as E
import gate_mjw_oracle as O


def mjw_rollout(mj, mjw, wp, mjm, qpos, qvel, ctrl, steps):
    W = qpos.shape[0]
    m = mjw.put_model(mjm)
    d = mjw.make_data(mjm, nworld=W, nconmax=256, njmax=1024)
    for name, val in (("qpos", qpos), ("qvel", qvel), ("ctrl", ctrl), ("qacc_warmstart", np.zeros_like(qvel))):
        getattr(d, name).assign(wp.array(val.astype(np.float32)))
    qs, vs = [], []
    for _ in range(steps):
        mjw.step(m, d)
        qs.append(d.qpos.numpy().astype(np.float64))
        vs.append(d.qvel.numpy().astype(np.float64))
    return np.stack(qs), np.stack(vs)


def main():
    import mujoco as mj
    import warp as wp
    import mujoco_warp as mjw
    wp.config.quiet = True
    ap = argparse.ArgumentParser()
    ap.add_argument("xml")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--worlds", type=int, default=6)
    a = ap.parse_args()
    mjm = mj.MjModel.from_xml_path(a.xml)
    qpos, qvel, ctrl, _ = O.states(mj, mjm, a.worlds, 2, settle=40)
    qpos, qvel, ctrl = (x.astype(np.float32).astype(np.float64) for x in (qpos, qvel, ctrl))
    ref_q, ref_v = mjw_rollout(mj, mjw, wp, mjm, qpos, qvel, ctrl, a.steps)
    rng = np.random.default_rng(9)
    ctl_q, ctl_v = mjw_rollout(mj, mjw, wp, mjm, qpos, qvel*(1+rng.normal(0, 1e-7, qvel.shape)), ctrl, a.steps)
    eng = E.Engine(mjm)
    st = eng.reset(qpos, qvel)
    ours_q, ours_v, niter = [], [], []
    for _ in range(a.steps):
        st, fwd = eng.step(st, ctrl)
        ours_q.append(st["qpos"])
        ours_v.append(st["qvel"])
        niter.append(fwd["niter"])
    ours_q, ours_v = np.stack(ours_q), np.stack(ours_v)
    dq = np.abs(ours_q-ref_q).max((1, 2))
    dv = np.abs(ours_v-ref_v).max((1, 2))
    cq = np.abs(ctl_q-ref_q).max((1, 2))
    cv = np.abs(ctl_v-ref_v).max((1, 2))
    marks = [s for s in (1, 2, 5, 10, 20, 30, 50, 100) if s <= a.steps]
    rep = dict(model=a.xml, steps=a.steps, worlds=a.worlds,
               ours_vs_mjw={s: dict(qpos=float(f"{dq[s-1]:.2e}"), qvel=float(f"{dv[s-1]:.2e}")) for s in marks},
               mjw_perturbed_vs_mjw={s: dict(qpos=float(f"{cq[s-1]:.2e}"), qvel=float(f"{cv[s-1]:.2e}")) for s in marks},
               niter_mean=float(np.mean(niter)))
    # pass: the first 10 steps stay within 10x the FP32 self-divergence envelope (floor 1e-4)
    k = min(10, a.steps)
    ok = bool(np.all(dq[:k] <= np.maximum(10*cq[:k], 1e-4)) and np.all(dv[:k] <= np.maximum(10*cv[:k], 1e-3)))
    print("MJW_STEPS_OK" if ok else "MJW_STEPS_FAILED", json.dumps(rep), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
