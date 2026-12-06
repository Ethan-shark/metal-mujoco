"""Gate for mjm_solver: constraint rows and converged Newton solution vs native MuJoCo 3.10 on contact states.

Rows (J, D, aref, type) are compared one to one (same order: friction, limits, contacts). The solution is compared
after tightening tolerance and raising iterations on both sides: the problem is strictly convex, so both converge
to the same qacc regardless of their warm-start rules (MuJoCo C picks the better of warmstart/smooth, mujoco_warp
always uses the warmstart).

  python gate_mjm_solver.py MODEL.xml [...]
"""
import json
import sys

import numpy as np

from metal_mujoco import mjm_smooth as S
from metal_mujoco import mjm_solver as V


def contacts_of(mj, mjm, d):
    out = []
    for c in d.contact[:d.ncon]:
        out.append(dict(geom=(int(c.geom1), int(c.geom2)), pos=np.array(c.pos), frame=np.array(c.frame).reshape(3, 3),
                        dist=float(c.dist), includemargin=float(c.includemargin), friction=np.array(c.friction),
                        solref=np.array(c.solref), solimp=np.array(c.solimp), dim=int(c.dim)))
    return out


def check(path, W=6, seed=0, settle=60):
    import mujoco as mj
    mjm = mj.MjModel.from_xml_path(path)
    mjm.opt.iterations, mjm.opt.tolerance, mjm.opt.ls_iterations = 500, 1e-14, 100
    sm, cm = S.Model(mjm), V.ConstraintModel(mjm)
    rng = np.random.default_rng(seed)
    d = mj.MjData(mjm)
    states = []
    for w in range(W):
        mj.mj_resetDataKeyframe(mjm, d, 0) if mjm.nkey else mj.mj_resetData(mjm, d)
        d.qpos[:] += np.r_[0, 0, 0, np.zeros(4), rng.normal(0, .3, mjm.nq-7)] if mjm.jnt_type[0] == 0 else 0
        if mjm.jnt_type[0] == 0:
            d.qpos[2] += rng.uniform(-.05, .05)
        d.ctrl[:] = rng.uniform(-1, 1, mjm.nu)*.3
        for _ in range(settle+w*10):    # let it fall / press into the ground: contacts, limits active
            mj.mj_step(mjm, d)
        states.append((d.qpos.copy(), d.qvel.copy(), d.ctrl.copy(), d.qacc_warmstart.copy()))
    qpos, qvel, ctrl, qws = (np.stack(x) for x in zip(*states))
    fwd = S.forward_smooth(np, sm, qpos, qvel, ctrl)
    cons, ref = [], []
    for w in range(W):
        d.qpos[:], d.qvel[:], d.ctrl[:], d.qacc_warmstart[:] = qpos[w], qvel[w], ctrl[w], qws[w]
        mj.mj_forward(mjm, d)
        cons.append(contacts_of(mj, mjm, d))
        nefc = d.nefc
        Jd = np.zeros((nefc, mjm.nv))
        if nefc:
            if mj.mj_isSparse(mjm):
                mj.mju_sparse2dense(Jd, d.efc_J, d.efc_J_rownnz, d.efc_J_rowadr, d.efc_J_colind)
            else:
                Jd = d.efc_J[:nefc*mjm.nv].reshape(nefc, mjm.nv).copy()
        ref.append(dict(nefc=nefc, J=Jd, D=d.efc_D[:nefc].copy(), aref=d.efc_aref[:nefc].copy(),
                        type=d.efc_type[:nefc].copy(), qacc=d.qacc.copy(), force=d.efc_force[:nefc].copy()))
    efc = V.make_constraint(cm, fwd, qpos, qvel, cons)
    qacc, force, qfrc_c, niter = V.solve(cm, fwd["M"], fwd["qfrc_smooth"], fwd["qacc_smooth"], qws, efc)
    worst = dict(nefc=0, J=0., D_rel=0., aref=0., qacc_rel=0., force_rel=0.)
    types = {}
    for w in range(W):
        r, n = ref[w], int(efc["nefc"][w])
        if n != r["nefc"]:
            worst["nefc"] = max(worst["nefc"], abs(n-r["nefc"]))
            continue
        for t in r["type"]:
            types[int(t)] = types.get(int(t), 0)+1
        if n:
            worst["J"] = max(worst["J"], float(np.abs(efc["J"][w, :n]-r["J"]).max()))
            worst["D_rel"] = max(worst["D_rel"], float((np.abs(efc["D"][w, :n]-r["D"])/np.maximum(1., np.abs(r["D"]))).max()))
            worst["aref"] = max(worst["aref"], float((np.abs(efc["aref"][w, :n]-r["aref"])/np.maximum(1., np.abs(r["aref"]))).max()))
            worst["force_rel"] = max(worst["force_rel"], float(np.abs(force[w, :n]-r["force"]).max()/max(1., np.abs(r["force"]).max())))
        worst["qacc_rel"] = max(worst["qacc_rel"], float(np.abs(qacc[w]-r["qacc"]).max()/max(1., np.abs(r["qacc"]).max())))
    ok = (worst["nefc"] == 0 and worst["J"] < 1e-9 and worst["D_rel"] < 1e-9 and worst["aref"] < 1e-9
          and worst["qacc_rel"] < 1e-6 and worst["force_rel"] < 1e-6)
    rep = dict(model=path, nefc=[int(x) for x in efc["nefc"]], efc_types=types, niter=[int(x) for x in niter],
               worst={k: float(f"{v:.3e}") for k, v in worst.items()})
    print("MJM_SOLVER_OK" if ok else "MJM_SOLVER_FAILED", json.dumps(rep), flush=True)
    return ok


if __name__ == "__main__":
    sys.exit(0 if all([check(p) for p in sys.argv[1:]]) else 1)
