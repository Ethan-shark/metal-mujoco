"""Replay gate for the full environment step (mjb_env.VelocityEnv.step) against mjlab recordings.

Each control step t starts from mjlab's recorded state (qpos/qvel/warm start, previous action, episode length,
command state, push timer, air-time buffers); the random draws mjlab made in that step (reset poses, command
resamples, push timers and velocities) are recovered from the recording and injected through a replay sampler.
env.step(action[t]) must then reproduce the step's outputs: rewards (14 terms + total), resets, observations,
post-step state including pushes, command state, push timers, air-time buffers and episode length.

Also: statistics of the training sampler (Sampler, sample_startup_dr) against the configured distributions and the
recorded startup DR, and negative controls (wrong event order).

  python gate_env_step.py MODEL.xml TASK_DIR [--backend mlx]
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from metal_mujoco import mjb_env as EV
from metal_mujoco import mjb_task as TK
from metal_mujoco import mjb_xp
import gate_mjb_dr as D


class ReplaySampler:
    """Draws mjlab made in step t, recovered from the recording; calls inside a step come in the order the env makes
    them (reset first, then command compute / push), which decides the timer offsets."""

    def __init__(self, xp, z, meta, live):
        self.x, self.z, self.live, self.t = xp, z, live, None
        self.dt = float(meta["step_dt"])
        self.root_pos0 = np.asarray(meta["default_root_state"][:3])
        self.calls = {}

    def begin(self, t):
        self.t, self.calls = t, {}

    def _n(self, k):
        self.calls[k] = self.calls.get(k, 0)+1
        return self.calls[k]

    def reset_root(self, W):
        if self.t is None:
            return self.live.reset_root(W)
        q = self.z["qpos_post"][self.t].astype(np.float64)
        yaw = 2*np.arctan2(q[:, 6], q[:, 3])
        return self.x.asarray(q[:, :3]-self.root_pos0), self.x.asarray(yaw)

    def command(self, W):
        if self.t is None:
            return self.live.command(W)
        z, t = self.z, self.t
        first = self._n("command") == 1 and self.calls.get("in_reset", False)
        tl = z["cmd_twist_time_left"][t].astype(np.float64)+(self.dt if first else 0.)
        x = self.x
        return dict(vel=x.asarray(z["cmd_twist_vel_command_b"][t].astype(np.float64)),
                    heading=x.asarray(z["cmd_twist_heading_target"][t].astype(np.float64)),
                    is_heading=x.asarray(z["cmd_twist_is_heading_env"][t]),
                    is_standing=x.asarray(z["cmd_twist_is_standing_env"][t]),
                    is_forward=x.asarray(np.zeros(W, bool)), time_left=x.asarray(tl))

    def push_interval(self, W):
        if self.t is None:
            return self.live.push_interval(W)
        first = self._n("push_interval") == 1 and self.calls.get("in_reset", False)
        return self.x.asarray(self.z["ev_push_robot_time_left"][self.t].astype(np.float64)+(self.dt if first else 0.))

    def push_vel(self, W, vel_w=None, R=None):
        if self.t is None:
            return self.live.push_vel(W)
        x = self.x
        qv = self.z["qvel_post"][self.t].astype(np.float64)
        Rn = np.asarray(x.to_numpy(R), np.float64)
        tgt = np.concatenate((qv[:, :3], np.einsum("wij,wj->wi", Rn, qv[:, 3:6])), 1)
        return x.asarray(tgt-np.asarray(x.to_numpy(vel_w), np.float64))


def stats(o, r, tol=1e-3):
    o, r = np.asarray(o, np.float64).reshape(len(o), -1), np.asarray(r, np.float64).reshape(len(r), -1)
    rel = np.abs(o-r).max(1)/np.maximum(1., np.abs(r).max(1))
    return dict(max=float(f"{rel.max():.3e}"), p99=float(f"{np.quantile(rel, .99):.3e}"), bad=int((rel > tol).sum()),
                n=len(rel))


def sampler_stats(xp, meta, W=200000):
    """Training sampler vs configured distributions: ranges, means, Bernoulli fractions (5 sigma)."""
    s = EV.Sampler(xp, meta, seed=3)
    n = lambda v: np.asarray(xp.to_numpy(v), np.float64)  # noqa: E731
    out, ok = {}, True

    def uni(name, v, lo, hi):
        nonlocal ok
        m, sd = v.mean(), (hi-lo)/np.sqrt(12)
        good = v.min() >= lo and v.max() <= hi and abs(m-(lo+hi)/2) < 5*sd/np.sqrt(len(v)) and \
            abs(v.std()-sd) < 0.01*sd
        out[name] = bool(good)
        ok &= good
    off, yaw = s.reset_root(W)
    pr = meta["events"]["reset_base"]["params"]["pose_range"]
    for i, k in enumerate("xyz"):
        uni(f"reset_{k}", n(off)[:, i], *pr[k])
    uni("reset_yaw", n(yaw), *pr["yaw"])
    uni("push_interval", n(s.push_interval(W)), *meta["events"]["push_robot"]["interval_range_s"])
    pv = n(s.push_vel(W))
    vr = meta["events"]["push_robot"]["params"]["velocity_range"]
    for i, k in enumerate(("x", "y", "z", "roll", "pitch", "yaw")):
        uni(f"push_{k}", pv[:, i], *vr[k])
    c = s.command(W)
    cc = meta["commands"]["twist"]
    r = cc["ranges"]
    for i, k in enumerate(("lin_vel_x", "lin_vel_y", "ang_vel_z")):
        uni(f"cmd_{k}", n(c["vel"])[:, i], *r[k])
    uni("cmd_heading", n(c["heading"]), *r["heading"])
    uni("cmd_time", n(c["time_left"]), *cc["resampling_time_range"])
    for k, p in (("is_heading", cc["rel_heading_envs"]), ("is_standing", cc["rel_standing_envs"]),
                 ("is_forward", cc["rel_forward_envs"])):
        f = n(c[k]).mean()
        good = abs(f-p) < 5*np.sqrt(p*(1-p)/W)
        out[k] = bool(good)
        ok &= good
    return ok, out


MUTATIONS = ("push_before_forward", "command_before_reset", "keep_action_on_reset")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("xml")
    ap.add_argument("task_dir")
    ap.add_argument("--backend", default="numpy")
    ap.add_argument("--dump", default="")
    a = ap.parse_args()
    ok, rep = run(a)
    rep["negative_controls"] = {}
    for m in MUTATIONS:
        mok, mrep = run(a, m)
        failed = [k for k, v in mrep["checks"].items() if v["bad"] > max(2, int(0.01*mrep["steps"]*mrep["worlds"]))]
        rep["negative_controls"][m] = failed or "NOT CAUGHT"
        ok &= not mok
    print("ENV_STEP_OK" if ok else "ENV_STEP_FAILED", json.dumps(rep), flush=True)
    return 0 if ok else 1


def run(a, mutation=None):
    import mujoco as mj
    z = np.load(Path(a.task_dir)/"task_reference.npz")
    meta = TK.load_meta(Path(a.task_dir)/"meta.json")
    base, _, fields, _ = D.world_models(mj, a.xml, a.task_dir)
    enc = np.load(Path(a.task_dir)/"dr.npz")["encoder_bias"].astype(np.float64)
    T, N = z["reset"].shape
    xp = mjb_xp.XP(a.backend)
    n = lambda v: np.asarray(xp.to_numpy(v), np.float64)  # noqa: E731
    live = EV.Sampler(xp, meta, seed=0)
    rs = ReplaySampler(xp, z, meta, live)
    env = EV.VelocityEnv(base, meta, xp, N, dr=fields, encoder_bias=enc, sampler=rs)
    env._mut = mutation
    env.reset()
    s = env.s
    keys = ("current_air_time", "last_air_time", "current_contact_time", "last_contact_time")
    attr = dict(zip(keys, ("cur_air", "last_air", "cur_con", "last_con")))
    # the recording starts right after env.reset(): air-time clocks at 0, swing peaks 0 (as env.reset() left them)
    s["air"].time, s["air"].last_time = xp.zeros((N,), xp.m.float32), xp.zeros((N,), xp.m.float32)
    names = list(meta["rewards"])
    res = {k: [] for k in ("obs_a", "obs_c", "tot", "reset", "qpos", "qvel", "cmd", "cmd_time", "push_t", "ep_len")}
    res.update({f"rew_{k}": [] for k in names})
    res.update({f"air_{k}": [] for k in keys})
    f32 = lambda v: xp.asarray(np.asarray(v, np.float64))  # noqa: E731
    for t in range(T):
        # mjlab's state at the start of step t
        s["qpos"], s["qvel"] = f32(z["qpos_pre"][t]), f32(z["qvel_pre"][t])
        s["ws"] = f32(z["sub_qacc_warmstart_in"][t, 0])
        if t > 0:
            prev = np.where(z["reset"][t-1][:, None], 0., z["action"][t-1])
            s["action"] = f32(prev)
            s["ep_len"] = xp.asarray(z["ep_len"][t-1], xp.idtype)
            s["cmd"] = f32(z["cmd_twist"][t-1])
            s["heading_t"] = f32(z["cmd_twist_heading_target"][t-1])
            s["is_heading"] = xp.asarray(z["cmd_twist_is_heading_env"][t-1])
            s["is_standing"] = xp.asarray(z["cmd_twist_is_standing_env"][t-1])
            s["cmd_time"] = f32(z["cmd_twist_time_left"][t-1])
            s["push_t"] = f32(z["ev_push_robot_time_left"][t-1])
            for k in keys:
                setattr(s["air"], attr[k], xp.asarray(z[f"sensor_feet_ground_contact_{k}"][t-1].astype(np.float32)))
        else:
            s["action"] = xp.zeros((N, env.task.nj))
            s["ep_len"] = xp.asarray(z["ep_len"][0]-1, xp.idtype)
            # step 0 follows env.reset(): command / timer state from the recording minus this step's decrement
            s["cmd"] = f32(np.where(z["cmd_twist_is_standing_env"][0][:, None], 0., z["cmd_twist"][0]))
            s["heading_t"] = f32(z["cmd_twist_heading_target"][0])
            s["is_heading"] = xp.asarray(z["cmd_twist_is_heading_env"][0])
            s["is_standing"] = xp.asarray(z["cmd_twist_is_standing_env"][0])
            s["cmd_time"] = f32(z["cmd_twist_time_left"][0]+env.task.step_dt)
            s["push_t"] = f32(z["ev_push_robot_time_left"][0]+env.task.step_dt)
        rs.begin(t)
        orig_reset = env._reset_state

        def reset_hook(mask):
            rs.calls["in_reset"] = True
            orig_reset(mask)
            rs.calls["in_reset_done"] = True
        env._reset_state = reset_hook
        obs, tot, reset, info = env.step(f32(z["action"][t]))
        env._reset_state = orig_reset
        res["obs_a"].append(n(obs["actor"])), res["obs_c"].append(n(obs["critic"]))
        res["tot"].append(n(tot)), res["reset"].append(n(reset))
        res["qpos"].append(n(s["qpos"])), res["qvel"].append(n(s["qvel"]))
        res["cmd"].append(n(s["cmd"])), res["cmd_time"].append(n(s["cmd_time"]))
        res["push_t"].append(n(s["push_t"])), res["ep_len"].append(n(s["ep_len"]))
        for k in names:
            res[f"rew_{k}"].append(n(info["rew_terms"][k]))
        for k in keys:
            res[f"air_{k}"].append(n(getattr(s["air"], attr[k])))
    R = {k: np.stack(v) for k, v in res.items()}
    if a.dump and mutation is None:
        np.savez(a.dump, **R)
    rep = dict(model=a.xml, backend=a.backend, steps=T, worlds=N, resets=int(z["reset"].sum()),
               pushes=int((np.abs(z["qvel_post"]-np.where(z["reset"][..., None], 0., z["qvel_phys"])).max(-1) > 0).sum()))
    ok = True
    lim = max(2, int(0.01*T*N))
    sl = slice(1, None)                      # step 0's reward uses the command before the first compute
    chk = dict(
        reward_total=stats(R["tot"][sl].ravel(), z["rew_total"][sl].ravel()),
        obs_actor=stats(R["obs_a"].reshape(T*N, -1), z["obs_actor"].reshape(T*N, -1)),
        obs_critic_no_forces=stats(R["obs_c"][..., :105].reshape(T*N, -1), z["obs_critic"][..., :105].reshape(T*N, -1)),
        qpos_post=stats(R["qpos"].reshape(T*N, -1), z["qpos_post"].reshape(T*N, -1)),
        qvel_post=stats(R["qvel"].reshape(T*N, -1), z["qvel_post"].reshape(T*N, -1), 1e-2),
        cmd=stats(R["cmd"].reshape(T*N, -1), z["cmd_twist"].reshape(T*N, -1)),
        cmd_time=stats(R["cmd_time"].ravel(), z["cmd_twist_time_left"].ravel(), 1e-5),
        push_time=stats(R["push_t"].ravel(), z["ev_push_robot_time_left"].ravel(), 1e-5))
    for k, v in chk.items():
        ok &= v["bad"] <= lim
    rep["checks"] = chk
    e = np.abs(R["obs_c"][..., 105:]-z["obs_critic"][..., 105:]).max(-1)
    rep["obs_contact_forces"] = dict(log_p99=float(f"{np.quantile(e, .99):.3e}"), log_gt_0p05=int((e > .05).sum()))
    ok &= rep["obs_contact_forces"]["log_gt_0p05"] <= lim
    rep["rewards_bad"] = {k: stats(R[f"rew_{k}"][sl].ravel(), z[f"rew_{k}"][sl].ravel())["bad"] for k in names}
    ok &= all(v <= lim for v in rep["rewards_bad"].values())
    rep["reset_mismatch"] = int((R["reset"] != z["reset"]).sum())
    rep["ep_len_mismatch"] = int((R["ep_len"] != z["ep_len"]).sum())
    rep["air_max_abs"] = {k: float(f"{np.abs(R[f'air_{k}']-z[f'sensor_feet_ground_contact_{k}']).max():.3e}") for k in keys}
    ok &= rep["reset_mismatch"] <= 1 and rep["ep_len_mismatch"] == 0
    ok &= sum(np.abs(R[f"air_{k}"]-z[f"sensor_feet_ground_contact_{k}"]).max(-1).ravel().__gt__(1e-3).sum()
              for k in keys) <= lim
    if mutation is not None:
        return ok, rep
    # sampler statistics + startup DR
    sok, rep["sampler"] = sampler_stats(xp, meta)
    ok &= sok
    dr, enc2 = EV.sample_startup_dr(mj, base, meta, 256, seed=5)
    g = [mj.mj_name2id(base, mj.mjtObj.mjOBJ_GEOM, "robot/"+q)
         for q in meta["events"]["foot_friction"]["params"]["asset_cfg"]["geom_names"]]
    fr = dr["geom_friction"][:, g, 0]
    tb = mj.mj_name2id(base, mj.mjtObj.mjOBJ_BODY, "robot/torso_link")
    dcom = dr["body_ipos"][:, tb]-base.body_ipos[tb]
    rec_g = [meta["geoms"].index("robot/"+q) for q in meta["events"]["foot_friction"]["params"]["asset_cfg"]["geom_names"]]
    rd = np.load(Path(a.task_dir)/"dr.npz")
    rep["startup_dr"] = dict(
        friction_shared=bool((fr == fr[:, :1]).all()), friction_range=[float(fr.min()), float(fr.max())],
        rec_friction_shared=bool((rd["geom_friction"][:, rec_g, 0] == rd["geom_friction"][:, rec_g[:1], 0]).all()),
        rec_friction_range=[float(rd["geom_friction"][:, rec_g, 0].min()), float(rd["geom_friction"][:, rec_g, 0].max())],
        com_absmax=np.abs(dcom).max(0).round(4).tolist(), enc_absmax=float(np.abs(enc2).max()),
        rec_enc_absmax=float(np.abs(rd["encoder_bias"]).max()),
        other_fields_unchanged=bool((np.delete(dr["geom_friction"], g, 1) == np.delete(
            base.geom_friction, g, 0)[None]).all()))
    sd = rep["startup_dr"]
    ok &= sd["friction_shared"] and sd["rec_friction_shared"] and 0.3 <= sd["friction_range"][0] and \
        sd["friction_range"][1] <= 1.2 and sd["com_absmax"][0] <= .025 and sd["com_absmax"][2] <= .03 and \
        sd["enc_absmax"] <= .015 and sd["other_fields_unchanged"]
    return ok, rep


if __name__ == "__main__":
    sys.exit(main())
