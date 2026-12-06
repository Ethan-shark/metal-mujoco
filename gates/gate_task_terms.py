"""Replay gate for the velocity task layer (mjb_task.py) against mjlab's own recordings (task_reference_export.py).

Physics (forward + task sensors) runs on the chosen backend over every recorded substep and every post-step state;
the task terms then run in NumPy FP64 on those results and are compared with what mjlab computed in the same step:
the 14 weighted reward terms and the total, both terminations, the actor/critic observations, the contact air-time
buffers (per substep) and the actuator targets. Negative controls break one timing rule each and must be caught.

  python gate_task_terms.py MODEL.xml TASK_DIR [--backend mlx]
"""
import argparse
import json
from pathlib import Path
import sys
import types

import numpy as np

from metal_mujoco import mjb_step as BE
from metal_mujoco import mjb_task as TK
from metal_mujoco import mjb_task_sensors as TS
from metal_mujoco import mjb_xp
import gate_mjb_dr as D


def physics(base, fields, xp, qpos, qvel, ctrl, ws):
    """Engine.forward + task sensordata for a flat batch whose world index runs fastest over the N task worlds."""
    N = next(iter(fields.values())).shape[0]
    W = qpos.shape[0]
    eng = BE.Engine(base, xp, fused_solver=True, fused_constraint=True, fused_smooth=True)
    eng.set_dr({k: np.tile(v, (W//N,)+(1,)*(v.ndim-1)) for k, v in fields.items()})
    sens = TS.TaskSensors(base, eng)
    st = dict(qpos=xp.asarray(qpos), qvel=xp.asarray(qvel), qacc_warmstart=xp.asarray(ws))
    f = eng.forward(st, ctrl)
    sd = np.asarray(xp.to_numpy(sens.sensordata(f)), np.float64)
    keep = {k: np.asarray(xp.to_numpy(f["fwd"][k]), np.float64) for k in ("xpos", "xmat", "cvel", "subtree_com")}
    return keep, sd


def stats(o, r):
    err = np.abs(np.asarray(o, np.float64)-np.asarray(r, np.float64))
    err = err.reshape(err.shape[0], -1).max(1) if err.ndim > 1 else err
    scale = np.maximum(1., np.abs(np.asarray(r, np.float64)).reshape(len(err), -1).max(1))
    rel = err/scale
    return dict(max=float(f"{rel.max():.3e}"), p99=float(f"{np.quantile(rel, .99):.3e}"),
                bad=int((rel > 1e-3).sum()), n=int(len(rel)))


def main():
    import mujoco as mj
    ap = argparse.ArgumentParser()
    ap.add_argument("xml")
    ap.add_argument("task_dir")
    ap.add_argument("--backend", default="numpy")
    ap.add_argument("--dump", default="")
    a = ap.parse_args()
    z = np.load(Path(a.task_dir)/"task_reference.npz")
    meta = TK.load_meta(Path(a.task_dir)/"meta.json")
    base, models, fields, _ = D.world_models(mj, a.xml, a.task_dir)
    T, K, N = z["sub_qpos_in"].shape[:3]
    fp32 = a.backend == "mlx"
    xp = mjb_xp.XP(a.backend)
    flat = lambda k: z[k].reshape((-1,)+z[k].shape[3:]).astype(np.float64)  # noqa: E731
    fs, sds = physics(base, fields, xp, flat("sub_qpos_in"), flat("sub_qvel_in"), flat("sub_ctrl"),
                      flat("sub_qacc_warmstart_in"))
    fs = {k: v.reshape((T, K, N)+v.shape[1:]) for k, v in fs.items()}
    sds = sds.reshape(T, K, N, -1)
    f2 = lambda k: z[k].reshape((-1,)+z[k].shape[2:]).astype(np.float64)  # noqa: E731
    # the post-step forward runs before the interval push event writes the root velocity: observations see
    # qvel_phys, or the reset state (zero velocity in this config) for worlds reset in this step
    qvel_obs = np.where(z["reset"][..., None], 0., z["qvel_phys"]).astype(np.float64)
    pushed = (np.abs(qvel_obs-z["qvel_post"]).max(-1) > 0)
    fp, sdp = physics(base, fields, xp, f2("qpos_post"), qvel_obs.reshape(T*N, -1), f2("post_ctrl"),
                      f2("post_qacc_warmstart"))
    fp = {k: v.reshape((T, N)+v.shape[1:]) for k, v in fp.items()}
    sdp = sdp.reshape(T, N, -1)

    xn = mjb_xp.XP("numpy", np.float64)
    sens = TS.TaskSensors(base, types.SimpleNamespace(xp=xn))
    task = TK.VelocityTask(base, xn, meta, sens)
    rep = dict(model=a.xml, backend=a.backend, fp32=fp32, steps=T, worlds=N, resets=int(z["reset"].sum()),
               pushes=int(pushed.sum()), push_only_root=bool(
                   (np.abs(qvel_obs-z["qvel_post"])[..., 6:] == 0).all()))
    ok = True

    # actions -> actuator targets (all substeps of a step use the same ctrl)
    enc = np.load(Path(a.task_dir)/"dr.npz")["encoder_bias"].astype(np.float64)
    ctrl = np.stack([task.ctrl(z["action"][t].astype(np.float64), enc) for t in range(T)])
    rep["ctrl"] = stats(ctrl.reshape(T*N, -1), z["sub_ctrl"][:, 0].reshape(T*N, -1))
    ok &= rep["ctrl"]["max"] < 1e-5
    rep["qpos_pre_is_sub0"] = bool(np.array_equal(z["qpos_pre"], z["sub_qpos_in"][:, 0]))

    # contact air-time buffers, per substep from the replayed found flags
    feet = task._feet_bodies()
    fadr = [task.sensors_adr(f"feet_ground_contact_{n}_found").start for n in feet]
    at = TK.AirTime(xn, N, len(feet), task.physics_dt)
    keys = ("current_air_time", "last_air_time", "current_contact_time", "last_contact_time")
    attr = dict(zip(keys, ("cur_air", "last_air", "cur_con", "last_con")))
    sub_buf = {k: np.zeros((T, K, N, len(feet))) for k in keys}
    post_buf = {k: np.zeros((T, N, len(feet))) for k in keys}
    first_c = np.zeros((T, N, len(feet)), bool)
    for t in range(T):
        for k in range(K):
            at.update(sds[t, k][:, fadr])
            for q in keys:
                sub_buf[q][t, k] = getattr(at, attr[q])
        assert at.cur_con.dtype == np.float32
        first_c[t] = at.first_contact(task.step_dt)
        at.reset(z["reset"][t])
        for q in keys:
            post_buf[q][t] = getattr(at, attr[q])
    rep["air_time"] = {}
    for q in keys:
        o = sub_buf[q].reshape(-1, len(feet))
        r = z[f"sub_sensor_feet_ground_contact_{q}"].reshape(-1, len(feet))
        e = np.abs(o-r).max(1)
        rep["air_time"][q] = dict(max_abs=float(f"{e.max():.3e}"), n_gt_1ms=int((e > 1e-3).sum()),
                                  post_max_abs=float(f"{np.abs(post_buf[q]-z[f'sensor_feet_ground_contact_{q}']).max():.3e}"))
        ok &= rep["air_time"][q]["n_gt_1ms"] <= max(2, int(0.005*len(e)))
    ref_fc = task.first_contact_from(z["sub_sensor_feet_ground_contact_current_contact_time"][:, -1])
    rep["first_contact_mismatch"] = int((first_c != ref_fc).any(-1).sum())

    # rewards and terminations
    hpre = np.stack([task.foot_heights({k: v[t, 0] for k, v in fs.items()}) for t in range(T)])
    hpost = np.stack([task.foot_heights({k: v[t] for k, v in fp.items()}) for t in range(T)])
    sc = task.sensors_adr("self_collision_pelvis_force")
    swing = dict(peak=np.zeros((N, len(feet))))
    names = list(meta["rewards"])
    out = {n: np.zeros((T, N)) for n in names}
    term = {n: np.zeros((T, N), bool) for n in ("time_out", "fell_over")}
    for t in range(T):
        last = {k: v[t, -1] for k, v in fs.items()}
        prev = np.zeros((N, task.nj)) if t == 0 else np.where(z["reset"][t-1][:, None], 0., z["action"][t-1])
        cmd = z["cmd_twist"][max(t-1, 0)].astype(np.float64)
        s = dict(fwd=last, sd=sds[t, -1], cmd=cmd, qpos=z["qpos_phys"][t].astype(np.float64),
                 qvel=z["qvel_phys"][t].astype(np.float64), action=z["action"][t].astype(np.float64),
                 prev_action=prev, heights=hpre[t], first_contact=first_c[t],
                 force_history=np.stack([sds[t, K-1-h][:, sc] for h in range(K)], 1)[:, None], swing=swing)
        r = task.rewards(s)
        for n in names:
            out[n][t] = r[n]
        tr = task.terminations(last, z["ep_len"][t])
        for n in term:
            term[n][t] = tr[n]
    rep["rewards"] = {}
    for n in names:
        rep["rewards"][n] = stats(out[n][1:].ravel(), z[f"rew_{n}"][1:].ravel())
    total = sum(out[n] for n in names)*task.step_dt
    rep["rewards"]["total"] = stats(total[1:].ravel(), z["rew_total"][1:].ravel())
    for n, v in rep["rewards"].items():
        # contact-driven terms inherit the 0-distance found flips of FP32 replays (gate_task_sensors)
        ok &= v["bad"] <= max(2, int(0.01*v["n"]))
    rep["terminations"] = {n: int((term[n] != z[f"done_{n}"]).sum()) for n in term}
    ok &= sum(rep["terminations"].values()) <= 1

    # observations
    obs_a, obs_c = [], []
    for t in range(T):
        rs = z["reset"][t]
        anyr = bool(rs.any())
        s = dict(fwd={k: v[t] for k, v in fp.items()}, sd=sdp[t], qpos=z["qpos_post"][t].astype(np.float64),
                 qvel=z["qvel_post"][t].astype(np.float64),
                 action=np.where(rs[:, None], 0., z["action"][t].astype(np.float64)),
                 cmd=z["cmd_twist"][t].astype(np.float64), heights=hpost[t] if anyr else hpre[t],
                 contact_sd=sdp[t] if anyr else sds[t, -1], air_time=post_buf["current_air_time"][t])
        o = task.observations(s)
        obs_a.append(o["actor"]), obs_c.append(o["critic"])
    oa, oc = np.stack(obs_a), np.stack(obs_c)
    ra, rc = z["obs_actor"].astype(np.float64), z["obs_critic"].astype(np.float64)
    groups = dict(lin_vel=(0, 3), ang_vel=(3, 6), gravity=(6, 9), joint_pos=(9, 38), joint_vel=(38, 67),
                  action=(67, 96), command=(96, 99), foot_height=(99, 101), air_time=(101, 103),
                  foot_contact=(103, 105), contact_forces=(105, 111))
    rep["obs"] = {}
    for g, (i, j) in groups.items():
        o, r = (oa, ra) if j <= 99 else (oc, rc)
        rep["obs"][g] = stats(o[..., i:j].reshape(T*N, -1), r[..., i:j].reshape(T*N, -1))
        if g == "contact_forces":
            # sign*log1p|f|: absolute error = relative force error; solver-limited (gate_task_sensors)
            e = np.abs(o[..., i:j]-r[..., i:j]).max(-1)
            rep["obs"][g].update(log_p99=float(f"{np.quantile(e, .99):.3e}"), log_gt_0p05=int((e > .05).sum()))
            ok &= rep["obs"][g]["log_gt_0p05"] <= max(2, int(0.01*T*N))
            continue
        ok &= rep["obs"][g]["bad"] <= max(2, int(0.01*T*N))
    rep["obs"]["critic_prefix_equals_actor"] = bool(np.array_equal(rc[..., :99], ra))

    # negative controls: each breaks one verified timing rule and must move a compared quantity
    neg = {}
    alt = np.stack([task.foot_heights({k: v[t, -1] for k, v in fs.items()}) for t in range(T)])
    neg["heights_from_last_substep"] = int((np.abs(alt-hpre) > 1e-3).any(-1).sum())
    bad_cmd = np.stack([np.exp(-(((z["cmd_twist"][t, :, :2]-z["cmd_twist"][max(t-1, 0), :, :2])**2).sum(1)))
                        for t in range(T)])
    neg["cmd_changes"] = int((bad_cmd[1:] < 1-1e-6).sum())
    neg["post_vs_last_substep_imu"] = int((np.abs(sdp[..., :6]-sds[:, -1, :, :6]) > 1e-3).any(-1).sum())
    _, sdq = physics(base, fields, xp, f2("qpos_post"), f2("qvel_post"), f2("post_ctrl"), f2("post_qacc_warmstart"))
    neg["imu_from_pushed_qvel"] = int((np.abs(sdq.reshape(T, N, -1)[..., :6]-ra[..., [3, 4, 5, 0, 1, 2]]).max(-1)
                                       > 1e-3).sum())
    cur, fc64 = np.zeros((N, len(feet))), np.zeros((T, N, len(feet)), bool)
    for t in range(T):
        for k in range(K):
            cur = np.where(sds[t, k][:, fadr] > 0, cur+task.physics_dt, 0.)
        fc64[t] = task.first_contact_from(cur)
        cur = np.where(z["reset"][t][:, None], 0., cur)
    neg["first_contact_fp64_clock"] = int((fc64 != ref_fc).any(-1).sum())
    rep["negative_controls"] = neg
    ok &= all(v > 0 for v in neg.values())
    if a.dump:
        np.savez(a.dump, ctrl=ctrl, enc=enc, first_c=first_c, ref_fc=ref_fc, oa=oa, oc=oc, sdp=sdp, sds=sds,
                 hpre=hpre, hpost=hpost, **{f"out_{n}": v for n, v in out.items()},
                 **{f"post_{k}": v for k, v in post_buf.items()}, **{f"sub_{k}": v for k, v in sub_buf.items()})
    print("TASK_TERMS_OK" if ok else "TASK_TERMS_FAILED", json.dumps(rep), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
