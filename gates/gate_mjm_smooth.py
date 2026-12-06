"""Gate for mjm_smooth against native MuJoCo (constraints disabled): one-step quantities and short trajectories.

  python gate_mjm_smooth.py MODEL.xml [...]        # prints MJM_SMOOTH_OK / MJM_SMOOTH_FAILED per model
"""
import json
import sys

import numpy as np

from metal_mujoco import mjm_smooth as S


def random_state(mj, mjm, rng, W):
    qpos = np.tile(mjm.qpos0, (W, 1)).astype(np.float64)
    qvel = rng.normal(0, .5, (W, mjm.nv))
    for j in range(mjm.njnt):
        qa = mjm.jnt_qposadr[j]
        if mjm.jnt_type[j] == S.FREE:
            qpos[:, qa:qa+3] += rng.normal(0, .3, (W, 3))
            q = rng.normal(0, 1, (W, 4))
            qpos[:, qa+3:qa+7] = q/np.linalg.norm(q, axis=1, keepdims=True)
        else:
            lo, hi = (mjm.jnt_range[j] if mjm.jnt_limited[j] else (-1., 1.))
            qpos[:, qa] = rng.uniform(lo, hi, W)
    lo = np.where(mjm.actuator_ctrllimited, mjm.actuator_ctrlrange[:, 0], -1.)
    hi = np.where(mjm.actuator_ctrllimited, mjm.actuator_ctrlrange[:, 1], 1.)
    ctrl = rng.uniform(lo*1.2, hi*1.2, (W, mjm.nu))      # some outside ctrlrange to exercise clamping
    # torque motors (no bias) without constraints spin up without bound; keep them small but clamp-tested in world 0
    motor = mjm.actuator_biastype == mj.mjtBias.mjBIAS_NONE
    ctrl[1:, motor] *= .05
    return qpos, qvel, ctrl


def check(path, W=6, steps=200, seed=0):
    import mujoco as mj
    mjm = mj.MjModel.from_xml_path(path)
    mjm.opt.disableflags |= int(mj.mjtDisableBit.mjDSBL_CONSTRAINT)
    m = S.Model(mjm)
    rng = np.random.default_rng(seed)
    qpos, qvel, ctrl = random_state(mj, mjm, rng, W)
    fwd = S.forward_smooth(np, m, qpos, qvel, ctrl)
    worst = {}

    def note(k, a, b):
        worst[k] = max(worst.get(k, 0.), float(np.max(np.abs(np.asarray(a)-np.asarray(b)))))
    d = mj.MjData(mjm)
    for w in range(W):
        d.qpos[:], d.qvel[:], d.ctrl[:] = qpos[w], qvel[w], ctrl[w]
        mj.mj_forward(mjm, d)
        Mf = np.zeros((mjm.nv, mjm.nv))
        mj.mj_fullM(mjm, d, Mf) if mj.__version__ >= "3.10" else mj.mj_fullM(mjm, Mf, d.qM)
        note("xpos", fwd["xpos"][w], d.xpos)
        note("xquat", fwd["xquat"][w], d.xquat)
        note("xipos", fwd["xipos"][w], d.xipos)
        note("subtree_com", fwd["subtree_com"][w], d.subtree_com)
        note("cinert", fwd["cinert"][w], d.cinert)
        note("cdof", fwd["cdof"][w], d.cdof)
        note("M", fwd["M"][w], Mf)
        note("cvel", fwd["cvel"][w], d.cvel)
        note("cdof_dot", fwd["cdof_dot"][w], d.cdof_dot)
        note("qfrc_bias", fwd["qfrc_bias"][w], d.qfrc_bias)
        note("qfrc_passive", fwd["qfrc_passive"][w], d.qfrc_passive)
        note("qfrc_actuator", fwd["qfrc_actuator"][w], d.qfrc_actuator)
        note("actuator_force", fwd["actuator_force"][w], d.actuator_force)
        note("qacc_smooth", fwd["qacc_smooth"][w], d.qacc_smooth)
    # trajectories (worlds 1.., world 0 has full-range motor torques and is only used for the one-step checks)
    ref_q, ref_v = qpos[1:].copy(), qvel[1:].copy()
    q, v, ctrl = qpos[1:].copy(), qvel[1:].copy(), ctrl[1:]
    traj = {}
    for t in range(1, steps+1):
        q, v, _ = S.step(np, m, q, v, ctrl)
        for w in range(W-1):
            d.qpos[:], d.qvel[:], d.ctrl[:] = ref_q[w], ref_v[w], ctrl[w]
            d.time = 0.
            mj.mj_step(mjm, d)
            ref_q[w], ref_v[w] = d.qpos, d.qvel
        if t in (1, 10, 50, 100, 200, steps):
            traj[t] = dict(qpos=float(np.abs(q-ref_q).max()), qvel=float(np.abs(v-ref_v).max()))
    tol_step = 1e-9
    ok = all(v < tol_step*max(1., 1e3) for k, v in worst.items()) and traj[1]["qpos"] < 1e-10 and traj[1]["qvel"] < 1e-8
    rep = dict(model=path, nv=mjm.nv, nu=mjm.nu, integrator=mj.mjtIntegrator(mjm.opt.integrator).name,
               worst={k: float(f"{v:.3e}") for k, v in worst.items()},
               trajectory={k: {kk: float(f"{vv:.3e}") for kk, vv in v.items()} for k, v in traj.items()})
    print("MJM_SMOOTH_OK" if ok else "MJM_SMOOTH_FAILED", json.dumps(rep), flush=True)
    return ok


if __name__ == "__main__":
    sys.exit(0 if all([check(p) for p in sys.argv[1:]]) else 1)
