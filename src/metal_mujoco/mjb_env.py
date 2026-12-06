"""Batched mjlab 1.3.0 velocity environment (Unitree G1 flat) on the fused engine: ManagerBasedRlEnv.step/reset
orchestration with the task layer (mjb_task), task sensors, startup domain randomization, resets, commands and
interval pushes. Any mjb_xp backend; on MLX everything stays on the GPU (no host sync inside step()).

Step order (manager_based_rl_env.py step(), verified by gate_task_terms / gate_env_step):
  decimation x (ctrl -> mjw.step -> sensors -> air-time update / force history)
  ep_len += 1 -> terminations -> rewards (stale forward of the last substep; command of the previous step)
  reset terminated/timed-out worlds (state, warm start 0, ctrl 0, air time, command resample, push timer)
  forward (post state, pre-push velocity) -> command compute (time_left -= dt, resample, heading control)
  interval push (root velocity) -> sense (foot heights) -> observations

Randomness goes through a sampler (Sampler: uniform draws on the backend) so the replay gate can inject the draws
mjlab made; distributions and ranges come from meta.json (the original task configuration).
"""
import numpy as np

from . import mjb_step as BE
from . import mjb_task as TK
from . import mjb_task_sensors as TS


class Sampler:
    """Uniform draws for every random event, full batch (W, ...); the environment applies them under masks."""

    def __init__(self, xp, meta, seed=0):
        self.x, self.meta = xp, meta
        if xp.name == "mlx":
            self.key = xp.m.random.key(seed)
        else:
            self.rng = np.random.default_rng(seed)

    def u(self, lo, hi, shape):
        x = self.x
        if x.name == "mlx":
            self.key, k = x.m.random.split(self.key)
            return x.m.random.uniform(lo, hi, shape, key=k)
        return self.rng.uniform(lo, hi, shape)

    def uv(self, rng_list, W):
        """per-column ranges [(lo, hi), ...] -> (W, len)"""
        x = self.x
        lo = np.array([r[0] for r in rng_list], np.float64)
        hi = np.array([r[1] for r in rng_list], np.float64)
        return x.asarray(lo)+self.u(0., 1., (W, len(rng_list)))*x.asarray(hi-lo)

    def reset_root(self, W):
        pr = self.meta["events"]["reset_base"]["params"]["pose_range"]
        assert not set(pr) & {"roll", "pitch"}, "roll/pitch reset not ported"
        p = self.uv([pr.get(k, (0., 0.)) for k in ("x", "y", "z", "yaw")], W)
        return p[:, :3], p[:, 3]

    def push_interval(self, W):
        lo, hi = self.meta["events"]["push_robot"]["interval_range_s"]
        return lo+self.u(0., 1., (W,))*(hi-lo)

    def push_vel(self, W, vel_w=None, R=None):
        vr = self.meta["events"]["push_robot"]["params"]["velocity_range"]
        return self.uv([vr.get(k, (0., 0.)) for k in ("x", "y", "z", "roll", "pitch", "yaw")], W)

    def command(self, W):
        c = self.meta["commands"]["twist"]
        r = c["ranges"]
        v = self.uv([r["lin_vel_x"], r["lin_vel_y"], r["ang_vel_z"]], W)
        u = self.u(0., 1., (W, 4))
        lo, hi = c["resampling_time_range"]
        return dict(vel=v, heading=r["heading"][0]+self.u(0., 1., (W,))*(r["heading"][1]-r["heading"][0]),
                    is_heading=u[:, 0] <= c["rel_heading_envs"], is_standing=u[:, 1] <= c["rel_standing_envs"],
                    is_forward=u[:, 2] <= c["rel_forward_envs"], time_left=lo+u[:, 3]*(hi-lo))


def sample_startup_dr(mj, base, meta, W, seed=0):
    """Startup events (foot friction, torso COM offset, encoder bias) + set_const per world (body/dof invweight0),
    as mjlab's EventManager startup mode. Host side, once. Returns per-world fields for Engine.set_dr and the bias."""
    rng = np.random.default_rng(seed)
    ev = meta["events"]
    gid = [mj.mj_name2id(base, mj.mjtObj.mjOBJ_GEOM, "robot/"+n)
           for n in ev["foot_friction"]["params"]["asset_cfg"]["geom_names"]]
    assert ev["foot_friction"]["params"]["operation"] == "abs" and ev["foot_friction"]["params"]["shared_random"]
    lo, hi = ev["foot_friction"]["params"]["ranges"]
    bc = ev["base_com"]["params"]
    assert bc["operation"] == "add"
    bid = [mj.mj_name2id(base, mj.mjtObj.mjOBJ_BODY, "robot/"+n) for n in bc["asset_cfg"]["body_names"]]
    blo, bhi = ev["encoder_bias"]["params"]["bias_range"]
    fric = rng.uniform(lo, hi, W)
    com = np.stack([rng.uniform(*bc["ranges"][str(i)], (W, len(bid))) for i in range(3)], -1)
    enc = rng.uniform(blo, bhi, (W, len(meta["robot_joint_names"])))
    m = mj.MjModel.from_xml_path(base) if isinstance(base, str) else base
    mi = m.stat.meaninertia
    gf0, ip0 = m.geom_friction.copy(), m.body_ipos.copy()
    d = mj.MjData(m)
    out = dict(geom_friction=np.repeat(gf0[None], W, 0), body_ipos=np.repeat(ip0[None], W, 0),
               body_invweight0=np.zeros((W,)+m.body_invweight0.shape), dof_invweight0=np.zeros((W, m.nv)))
    for w in range(W):
        out["geom_friction"][w, gid, 0] = fric[w]
        out["body_ipos"][w, bid] += com[w]
        m.body_ipos[:] = out["body_ipos"][w]
        mj.mj_setConst(m, d)
        m.stat.meaninertia = mi
        out["body_invweight0"][w], out["dof_invweight0"][w] = m.body_invweight0, m.dof_invweight0
    m.geom_friction[:], m.body_ipos[:] = gf0, ip0
    mj.mj_setConst(m, d)
    m.stat.meaninertia = mi
    return out, enc


class VelocityEnv:
    def __init__(self, mjm, meta, xp, W, dr=None, encoder_bias=None, sampler=None, seed=0, origins=None):
        """dr: per-world model fields (sample_startup_dr, or recorded ones with encoder_bias)."""
        import mujoco as mj
        self.x, self.meta, self.W = xp, meta, W
        x = xp
        self.eng = BE.Engine(mjm, xp, fused_solver=True, fused_constraint=True, fused_smooth=True)
        if dr is None:
            dr, encoder_bias = sample_startup_dr(mj, mjm, meta, W, seed)
        self.eng.set_dr(dr)
        self.sens = TS.TaskSensors(mjm, self.eng)
        self.task = TK.VelocityTask(mjm, xp, meta, self.sens)
        t = self.task
        self.enc = x.asarray(np.zeros((W, t.nj)) if encoder_bias is None else encoder_bias)
        self.rng = sampler or Sampler(xp, meta, seed)
        self.K = int(meta["decimation"])
        self.feet = t._feet_bodies()
        self.fadr = x.iarray([t.sensors_adr(f"feet_ground_contact_{n}_found").start for n in self.feet])
        sc = t.sensors_adr("self_collision_pelvis_force")
        self.scadr = x.iarray(list(range(sc.start, sc.stop)))
        self.nu, self.nq, self.nv = mjm.nu, mjm.nq, mjm.nv
        self.qadr = t.qadr
        rs = np.asarray(meta["default_root_state"], np.float64)
        self.root_pos0, self.root_quat0 = rs[:3], rs[3:7]
        jp = np.clip(np.asarray(meta["default_joint_pos"], np.float64), t.soft_lo, t.soft_hi)
        q0 = np.zeros(self.nq)
        q0[t.qadr] = jp
        self.q0 = x.asarray(q0)
        self.origins = x.asarray(np.zeros((W, 3)) if origins is None else origins)
        self.s = None
        self._mut = None             # negative controls in gate_env_step: deliberately wrong event orders

    # ---- helpers ------------------------------------------------------------------------------------------------
    def _w(self, m, a, b):
        x = self.x
        if hasattr(a, "ndim") and a.ndim > 1:
            m = m.reshape((-1,)+(1,)*(a.ndim-1))
        return x.where(m, a, b)

    def _reset_state(self, mask):
        """reset_root_state_uniform + reset_joints_by_offset (zero ranges) + mjw reset_data for worlds in mask."""
        x, s = self.x, self.s
        off, yaw = self.rng.reset_root(self.W)
        pos = x.asarray(self.root_pos0)+off+self.origins
        q0 = [float(v) for v in self.root_quat0]           # Python floats: NumPy scalars do not mix with MLX arrays
        cy, sy = x.cos(yaw/2), x.sin(yaw/2)
        # quat_mul(default_quat, quat_from_euler_xyz(0, 0, yaw)) with dq = (cy, 0, 0, sy)
        quat = x.stack((q0[0]*cy-q0[3]*sy, q0[1]*cy+q0[2]*sy, q0[2]*cy-q0[1]*sy, q0[3]*cy+q0[0]*sy), 1)
        qr = x.concatenate((pos, quat, self.q0[None, 7:]+x.zeros((self.W, self.nq-7))), 1)
        s["qpos"] = self._w(mask, qr, s["qpos"])
        s["qvel"] = self._w(mask, x.zeros((self.W, self.nv)), s["qvel"])
        s["ws"] = self._w(mask, x.zeros((self.W, self.nv)), s["ws"])
        s["ctrl"] = self._w(mask, x.zeros((self.W, self.nu)), s["ctrl"])
        s["air"].reset(mask)
        s["action"] = self._w(mask, x.zeros(s["action"].shape), s["action"])
        s["ep_len"] = x.where(mask, 0, s["ep_len"])
        self._resample_command(mask)
        s["push_t"] = x.where(mask, self.rng.push_interval(self.W), s["push_t"])

    def _resample_command(self, mask):
        x, s = self.x, self.s
        c = self.rng.command(self.W)
        v = c["vel"]
        fwd = c["is_forward"][:, None]
        vf = x.stack((x.maximum(x.abs(v[:, 0]), 0.3), 0.*v[:, 1], 0.*v[:, 2]), 1)
        v = x.where(fwd, vf, v)
        s["cmd"] = self._w(mask, v, s["cmd"])
        s["heading_t"] = x.where(mask, c["heading"], s["heading_t"])
        s["is_heading"] = x.where(mask, c["is_heading"], s["is_heading"])
        s["is_standing"] = x.where(mask, c["is_standing"], s["is_standing"])
        s["cmd_time"] = x.where(mask, c["time_left"], s["cmd_time"])

    def _command_compute(self, fwd, dt):
        s = self.s
        s["cmd_time"] = s["cmd_time"]-dt
        self._resample_command(s["cmd_time"] <= 0.)
        s["cmd"] = self.task.update_command(s["cmd"], s["heading_t"], s["is_heading"], s["is_standing"], fwd)

    def _post(self):
        """sim.forward() of the post state (before the push) + sensordata. The solver runs too: the critic's foot
        contact terms read this forward's contact forces in steps with any reset (mjlab's sensor cache)."""
        s = self.s
        f = self.eng.forward(dict(qpos=s["qpos"], qvel=s["qvel"], qacc_warmstart=s["ws"]), s["ctrl"])
        return f, self.sens.sensordata(f)

    def _push(self, fwd, dt):
        x, s, t = self.x, self.s, self.task
        s["push_t"] = s["push_t"]-dt
        fire = s["push_t"] < 1e-6
        s["push_t"] = x.where(fire, self.rng.push_interval(self.W), s["push_t"])
        b = t.root
        cv = fwd["cvel"][:, b]
        lin_w = cv[:, 3:]-TK._cross(x, cv[:, :3], fwd["subtree_com"][:, b]-fwd["xpos"][:, b])
        R = fwd["xmat"][:, b]                            # root orientation of the (unchanged) post qpos
        vel_w = x.concatenate((lin_w, cv[:, :3]), 1)     # root_link_vel_w
        vel = vel_w+self.rng.push_vel(self.W, vel_w, R)
        root = x.concatenate((vel[:, :3], TK._mT(x, R, vel[:, 3:])), 1)
        qv = x.concatenate((root, s["qvel"][:, 6:]), 1)
        s["qvel"] = self._w(fire, qv, s["qvel"])
        return fire

    # ---- API ----------------------------------------------------------------------------------------------------
    def reset(self):
        x, W, t = self.x, self.W, self.task
        z = lambda *sh: x.zeros(sh)  # noqa: E731
        self.s = dict(qpos=x.zeros((W, self.nq)), qvel=z(W, self.nv), ws=z(W, self.nv), ctrl=z(W, self.nu),
                      action=z(W, t.nj), ep_len=x.zeros((W,), x.idtype), cmd=z(W, 3), heading_t=z(W),
                      is_heading=x.zeros((W,), x.m.bool_), is_standing=x.zeros((W,), x.m.bool_), cmd_time=z(W),
                      push_t=z(W), air=TK.AirTime(x, W, len(self.feet), t.physics_dt),
                      swing=dict(peak=z(W, len(self.feet))))
        allm = x.full((W,), True, x.m.bool_)
        self._reset_state(allm)
        f, sd = self._post()
        self._command_compute(f["fwd"], 0.)
        h = t.foot_heights(f["fwd"])
        self.s["h_prev"] = h
        obs = self._obs(f, sd, sd, h)
        return obs

    def _obs(self, f, sd_imu, contact_sd, heights):
        s = self.s
        return self.task.observations(dict(fwd=f["fwd"], sd=sd_imu, qpos=s["qpos"], qvel=s["qvel"], action=s["action"],
                                           cmd=s["cmd"], heights=heights, contact_sd=contact_sd,
                                           air_time=s["air"].cur_air))

    def step(self, action):
        x, s, t, K = self.x, self.s, self.task, self.K
        action = x.asarray(action)
        ctrl = t.ctrl(action, self.enc)
        st = dict(qpos=s["qpos"], qvel=s["qvel"], qacc_warmstart=s["ws"])
        hist = []
        for _ in range(K):
            st, info = self.eng.step(st, ctrl)
            sd = self.sens.sensordata(info)
            s["air"].update(sd[:, self.fadr])
            hist.insert(0, sd[:, self.scadr])
        fwd_last, sd_last = info["fwd"], sd
        s["qpos"], s["qvel"], s["ws"], s["ctrl"] = st["qpos"], st["qvel"], st["qacc_warmstart"], ctrl
        s["ep_len"] = s["ep_len"]+1
        term = t.terminations(fwd_last, s["ep_len"])
        first_c = s["air"].first_contact(t.step_dt)
        rew = t.rewards(dict(fwd=fwd_last, sd=sd_last, cmd=s["cmd"], qpos=s["qpos"], qvel=s["qvel"], action=action,
                             prev_action=s["action"], heights=s["h_prev"], first_contact=first_c,
                             force_history=x.stack(hist, 1)[:, None], swing=s["swing"]))
        total = sum(rew.values())*t.step_dt
        reset = term["time_out"] | term["fell_over"]
        s["action"] = action
        if self._mut == "push_before_forward":
            self._push(fwd_last, t.step_dt)
        if self._mut == "command_before_reset":
            self._command_compute(fwd_last, t.step_dt)
        keep = s["action"]
        self._reset_state(reset)
        if self._mut == "keep_action_on_reset":
            s["action"] = keep
        f, sd_post = self._post()
        if self._mut != "command_before_reset":
            self._command_compute(f["fwd"], t.step_dt)
        pushed = self._push(f["fwd"], t.step_dt) if self._mut != "push_before_forward" else reset & False
        hpost = t.foot_heights(f["fwd"])
        anyr = reset.any()
        heights = x.where(anyr, hpost, s["h_prev"])
        contact_sd = x.where(anyr, sd_post, sd_last)
        obs = self._obs(f, sd_post, contact_sd, heights)
        s["h_prev"] = hpost
        if x.name == "mlx":          # materialize: the lazy graph must not chain across control steps
            air = s["air"]
            x.eval(obs["actor"], obs["critic"], total, reset, *[v for v in s.values() if not isinstance(v, dict)
                                                                 and hasattr(v, "shape")],
                   air.cur_air, air.last_air, air.cur_con, air.last_con, air.time, air.last_time, s["swing"]["peak"])
        info = dict(rew_terms=rew, time_out=term["time_out"], terminated=term["fell_over"], pushed=pushed,
                    first_contact=first_c, ncon=info["ncon"])
        return obs, total, reset, info
