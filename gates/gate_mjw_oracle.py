"""Per-iteration gate: mjm_smooth + mjm_solver (NumPy float64) vs mujoco_warp 3.8.1 on CPU (float32, the engine mjlab
trains with), on contact-rich states, for solver iteration budgets k = 1..K with the same warm start.

For each k: both sides run forward with opt.iterations = k; mujoco_warp's own contacts are fed to mjm_solver, so this
gate covers smooth dynamics, constraint rows and every Newton iteration (incl. the linesearch), not collision.

  python gate_mjw_oracle.py MODEL.xml [--iters 10]
"""
import argparse
import json
import sys

import numpy as np

from metal_mujoco import mjm_smooth as S
from metal_mujoco import mjm_solver as V


def states(mj, mjm, W, seed, settle=60, kick=0.):
    """Contact-rich states: settle from a perturbed keyframe; kick > 0 adds random joint / root velocities after
    settling (impacts that the 10-iteration solver does not converge on)."""
    rng = np.random.default_rng(seed)
    d = mj.MjData(mjm)
    out = []
    for w in range(W):
        mj.mj_resetDataKeyframe(mjm, d, 0) if mjm.nkey else mj.mj_resetData(mjm, d)
        if mjm.jnt_type[0] == 0:
            d.qpos[7:] += rng.normal(0, .3, mjm.nq-7)
            d.qpos[2] += rng.uniform(-.05, .05)
        d.ctrl[:] = rng.uniform(-1, 1, mjm.nu)*.3
        for _ in range(settle+w*10):
            mj.mj_step(mjm, d)
        if kick:
            d.qvel[:] += rng.normal(0, kick, mjm.nv)
            if mjm.jnt_type[0] == 0:
                d.qvel[2] -= abs(rng.normal(0, kick))     # push into the ground
        out.append((d.qpos.copy(), d.qvel.copy(), d.ctrl.copy(), d.qacc_warmstart.copy()))
    return [np.stack(x) for x in zip(*out)]


def mjw_forward(mj, mjw, wp, mjm, qpos, qvel, ctrl, qws):
    W = qpos.shape[0]
    m = mjw.put_model(mjm)
    d = mjw.make_data(mjm, nworld=W, nconmax=256, njmax=1024)
    for name, val in (("qpos", qpos), ("qvel", qvel), ("ctrl", ctrl), ("qacc_warmstart", qws)):
        getattr(d, name).assign(wp.array(val.astype(np.float32)))
    mjw.forward(m, d)
    wp.synchronize()
    n = int(d.nacon.numpy()[0])
    c = d.contact
    cons = [[] for _ in range(W)]
    world = c.worldid.numpy()[:n]
    geom, pos, frame = c.geom.numpy()[:n], c.pos.numpy()[:n], c.frame.numpy()[:n]
    dist, inc, fr = c.dist.numpy()[:n], c.includemargin.numpy()[:n], c.friction.numpy()[:n]
    sr, si, dim = c.solref.numpy()[:n], c.solimp.numpy()[:n], c.dim.numpy()[:n]
    for i in range(n):
        cons[world[i]].append(dict(geom=tuple(int(x) for x in geom[i]), pos=pos[i].astype(np.float64),
                                   frame=frame[i].astype(np.float64).reshape(3, 3), dist=float(dist[i]),
                                   includemargin=float(inc[i]), friction=fr[i].astype(np.float64),
                                   solref=sr[i].astype(np.float64), solimp=si[i].astype(np.float64), dim=int(dim[i])))
    return dict(qacc=d.qacc.numpy().astype(np.float64), qacc_smooth=d.qacc_smooth.numpy().astype(np.float64),
                qfrc_smooth=d.qfrc_smooth.numpy().astype(np.float64), nefc=d.nefc.numpy().copy(),
                niter=d.solver_niter.numpy().copy(), contacts=cons)


def main():
    import mujoco as mj
    import warp as wp
    import mujoco_warp as mjw
    wp.config.quiet = True
    ap = argparse.ArgumentParser()
    ap.add_argument("xml", nargs="+")
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--worlds", type=int, default=6)
    ap.add_argument("--kick", type=float, default=2.)
    a = ap.parse_args()
    all_ok = True
    for path in a.xml:
        for kick in (0., a.kick):
            all_ok &= run_case(mj, mjw, wp, path, a, kick)
    return 0 if all_ok else 1


def run_case(mj, mjw, wp, path, a, kick):
    """kick = 0: settled contact states, strict: equal row and iteration counts, and every iterate within
    max(2e-3, 1.5 x mujoco_warp's own spread under 1e-7 joint perturbations) per world, iteration counts among those
    mujoco_warp itself produced on the same and the perturbed states (it is not run-to-run deterministic on CUDA). kick > 0: impacts; FP64 vs FP32
    iterates legitimately part ways inside the bracketing linesearch (a 1e-7 input change moves our own k=2..4
    iterates by up to 2.7%) and the FP32 solver cannot reach the gradient tolerance, so it stops 0-2 iterations later
    on zero cost improvement; there only the final solution and that iteration offset are checked."""
    mjm = mj.MjModel.from_xml_path(path)
    qpos, qvel, ctrl, qws = states(mj, mjm, a.worlds, 0, kick=kick)
    # the float32 oracle sees float32 inputs; use the same rounded state on our side
    qpos, qvel, ctrl, qws = (x.astype(np.float32).astype(np.float64) for x in (qpos, qvel, ctrl, qws))
    sm = S.Model(mjm)
    fwd = S.forward_smooth(np, sm, qpos, qvel, ctrl)
    rows = []
    for k in range(1, a.iters+1):
        mjm.opt.iterations = k
        ref = mjw_forward(mj, mjw, wp, mjm, qpos, qvel, ctrl, qws)
        cm = V.ConstraintModel(mjm)
        efc = V.make_constraint(cm, fwd, qpos, qvel, ref["contacts"])
        qacc, force, qfrc_c, niter = V.solve(cm, fwd["M"], fwd["qfrc_smooth"], fwd["qacc_smooth"], qws, efc)
        scale = np.maximum(1., np.abs(ref["qacc"]).max(1))
        err_w = np.abs(qacc-ref["qacc"]).max(1)/scale
        env_w = np.zeros(len(err_w))
        niter_seen = [{int(n)} for n in ref["niter"]]
        if kick == 0:
            # mujoco_warp's own spread on 1e-7 joint perturbations of the same states (8 draws): settled states
            # with many rows (real G1) put intermediate iterates on different linesearch branches
            for sd in range(8):
                qp2 = qpos.copy()
                off = 7 if mjm.jnt_type[0] == 0 else 0
                qp2[:, off:] += np.random.default_rng(100+sd).normal(0, 1e-7, qp2[:, off:].shape)
                r2 = mjw_forward(mj, mjw, wp, mjm, qp2, qvel, ctrl, qws)
                env_w = np.maximum(env_w, np.abs(r2["qacc"]-ref["qacc"]).max(1)/scale)
                for w_, n_ in enumerate(r2["niter"]):
                    niter_seen[w_].add(int(n_))
        rows.append(dict(k=k, nefc_ours=[int(x) for x in efc["nefc"]], nefc_mjw=[int(x) for x in ref["nefc"]],
                         niter_ours=[int(x) for x in niter], niter_mjw=[int(x) for x in ref["niter"]],
                         within_env=bool(np.all(err_w <= np.maximum(2e-3, 1.5*env_w))),
                         niter_in_env=all(int(n) in sn for n, sn in zip(niter, niter_seen)),
                         env=float(env_w.max()),
                         qacc_rel=float((np.abs(qacc-ref["qacc"]).max(1)/scale).max()),
                         qacc_smooth_rel=float((np.abs(fwd["qacc_smooth"]-ref["qacc_smooth"]).max(1)/
                                                np.maximum(1., np.abs(ref["qacc_smooth"]).max(1))).max())))
    if kick == 0:
        ok = all(r["nefc_ours"] == r["nefc_mjw"] and r["niter_in_env"] and r["within_env"] for r in rows)
    else:
        last = rows[-1]
        off = [m_-o for o, m_ in zip(last["niter_ours"], last["niter_mjw"])]
        ok = (all(r["nefc_ours"] == r["nefc_mjw"] for r in rows) and all(0 <= x <= 2 for x in off)
              and last["qacc_rel"] < 2e-3 and all(n < a.iters for n in last["niter_ours"]))
    print("MJW_ORACLE_OK" if ok else "MJW_ORACLE_FAILED",
          json.dumps(dict(model=path, kick=kick, nv=mjm.nv,
                          rows=[{k: float(f"{r[k]:.3e}") if k != "k" else r[k] for k in ("k", "qacc_rel", "env")}
                                | dict(within=r["within_env"], niter_eq=r["niter_ours"] == r["niter_mjw"], niter_in_env=r["niter_in_env"],
                                       nefc_eq=r["nefc_ours"] == r["nefc_mjw"]) for r in rows],
                          nefc=rows[-1]["nefc_mjw"], niter_ours=rows[-1]["niter_ours"],
                          niter_mjw=rows[-1]["niter_mjw"])), flush=True)
    return ok


if __name__ == "__main__":
    sys.exit(main())
