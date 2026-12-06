"""mjlab 1.3.0 velocity task (Unitree G1 flat config) on the batched engine: actions, commands, rewards,
terminations, observations, contact air-time tracking. Semantics follow the original managers exactly, including the
timing of what each term sees inside a control step (see g1_task_layer_notes.md, verified on recordings):

  rewards / terminations: joint state = after the decimation loop (qpos_phys); body poses / velocities and sensors
  = the last substep's forward (pre-integration); foot heights = clamp(foot site z, 0, 1) of the state at the start
  of the step (computed by the previous step's sense());
  observations: IMU from the post-step forward; foot contact found/force = last substep's (or the post forward's
  when any world reset in this step: the sensor cache is invalidated); foot heights = start-of-step state (or
  post-step when any world reset); air time = buffer after the step; last action zeroed for reset worlds.

Static configuration comes from task_reference_export.py meta.json (term weights and parameters, scales, offsets,
limits) so the port reads the original's settings rather than restating them.

This module is NumPy-shaped (xp ops) and runs on the NumPy backend; the MLX path reuses the same functions.
"""
import json
import re

import numpy as np


def _cross(x, a, b):
    return x.stack((a[..., 1]*b[..., 2]-a[..., 2]*b[..., 1], a[..., 2]*b[..., 0]-a[..., 0]*b[..., 2],
                    a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0]), -1)


def _mT(x, R, v):
    return x.matmul(x.swapaxes(R, -1, -2), v[..., None])[..., 0]


def _resolve(patterns, names):
    """mjlab resolve_matching_names_values: regex fullmatch, one pattern per name."""
    out = []
    for n in names:
        hits = [v for p, v in patterns.items() if re.fullmatch(p, n)]
        if len(hits) != 1:
            raise ValueError(f"{n}: {len(hits)} matching patterns")
        out.append(float(hits[0]))
    return np.asarray(out)


class VelocityTask:
    def __init__(self, mjm, xp, meta, sensors, prefix="robot/"):
        """sensors: a TaskSensors (site frames, sensor layout); its xp may differ from the task's."""
        import mujoco as mj
        self.x, self.meta, self.sensors = xp, meta, sensors
        m = mjm
        jn = meta["robot_joint_names"]
        jid = [mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, prefix+n) for n in jn]
        self.nj = len(jn)
        self.qadr = np.asarray(m.jnt_qposadr[jid])
        self.dadr = np.asarray(m.jnt_dofadr[jid])
        # actuator a drives robot joint act_joint[a]
        jpos = {j: k for k, j in enumerate(jid)}
        self.act_joint = np.asarray([jpos[int(m.actuator_trnid[a, 0])] for a in range(m.nu)])
        # backend index arrays (MLX does not index with NumPy arrays)
        self._iq, self._id, self._ia = (xp.iarray(v) for v in (self.qadr, self.dadr, self.act_joint))
        bid = lambda n: mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, prefix+n)  # noqa: E731
        sid = lambda n: mj.mj_name2id(m, mj.mjtObj.mjOBJ_SITE, prefix+n)  # noqa: E731
        self.root = bid(meta["robot_body_names"][0])
        rw = meta["rewards"]
        self.torso = bid(rw["upright"]["params"]["asset_cfg"]["body_names"][0])
        self.feet_sites = [sid(n) for n in rw["foot_clearance"]["params"]["asset_cfg"]["site_names"]]
        act = meta["actions"]["joint_pos"]
        self.scale = np.asarray(act["scale"], np.float64)
        self.offset = np.asarray(act["offset"], np.float64)
        self.default = np.asarray(meta["default_joint_pos"], np.float64)
        lim = np.asarray(meta["soft_joint_pos_limits"], np.float64)
        self.soft_lo, self.soft_hi = lim[:, 0], lim[:, 1]
        pp = rw["pose"]["params"]
        # variable_posture: asset joints (robot order), all of them selected in this config
        assert sorted(pp["asset_cfg"]["joint_names"]) == sorted(jn)
        self.std = {k: _resolve(pp[f"std_{k}"], jn) for k in ("standing", "walking", "running")}
        self.weights = {k: float(v["weight"]) for k, v in rw.items()}
        self.rw = rw
        self.step_dt, self.physics_dt = float(meta["step_dt"]), float(meta["physics_dt"])
        self.max_len = int(meta["max_episode_length"])
        self.fell_limit = float(meta["terminations"]["fell_over"]["params"]["limit_angle"])
        cmd = meta["commands"]["twist"]
        self.cmd_cfg = cmd

    # ---- kinematic quantities ----------------------------------------------------------------------------------
    def root_lin_vel_b(self, fwd):
        x, b = self.x, self.root
        cv = fwd["cvel"][:, b]
        off = fwd["subtree_com"][:, b]-fwd["xpos"][:, b]       # root body: its own subtree com
        return _mT(x, fwd["xmat"][:, b], cv[:, 3:]-_cross(x, cv[:, :3], off))

    def root_ang_vel_b(self, fwd):
        return _mT(self.x, fwd["xmat"][:, self.root], fwd["cvel"][:, self.root, :3])

    def projected_gravity(self, fwd, body=None):
        x = self.x
        R = fwd["xmat"][:, self.root if body is None else body]
        g = x.zeros(R.shape[:-1])+x.asarray(np.array([0., 0., -1.]))
        return _mT(x, R, g)

    def heading(self, fwd):
        R = fwd["xmat"][:, self.root]
        return self.x.arctan2(R[:, 1, 0], R[:, 0, 0])

    def site_pos_vel(self, fwd, site):
        x = self.x
        b = int(self.sensors.site_body[site])
        pos = self.site_pos(fwd, site)
        cv = fwd["cvel"][:, b]
        off = fwd["subtree_com"][:, int(self.sensors.rootid[b])]-pos
        return pos, cv[:, 3:]-_cross(x, cv[:, :3], off)

    def foot_heights(self, fwd):
        x = self.x
        return x.stack([x.clip(self.site_pos(fwd, s)[:, 2], 0., 1.) for s in self.feet_sites], 1)

    def site_pos(self, fwd, site):
        x = self.x
        b = int(self.sensors.site_body[site])
        return fwd["xpos"][:, b]+x.matmul(fwd["xmat"][:, b], x.asarray(self.sensors.site_pos[site])[:, None])[..., 0]

    def joint_pos(self, qpos):
        return qpos[:, self._iq]

    def joint_vel(self, qvel):
        return qvel[:, self._id]

    # ---- actions ------------------------------------------------------------------------------------------------
    def ctrl(self, action, encoder_bias):
        """JointPositionAction + BuiltinPositionActuator: target = a*scale + default - encoder_bias, actuator order."""
        x = self.x
        tgt = action*x.asarray(self.scale)+x.asarray(self.offset)-encoder_bias
        return tgt[:, self._ia]

    def first_contact_from(self, cur_contact_time):
        return (cur_contact_time > 0) & (cur_contact_time < self.step_dt+1e-8)

    # ---- commands ------------------------------------------------------------------------------------------------
    def update_command(self, vel_cmd, heading_target, is_heading, is_standing, fwd):
        """UniformVelocityCommand._update_command (no world-frame envs: rel_world_envs = 0 in this config)."""
        x = self.x
        c = self.cmd_cfg
        lo, hi = c["ranges"]["ang_vel_z"]
        err = heading_target-self.heading(fwd)
        err = x.arctan2(x.sin(err), x.cos(err))                       # wrap_to_pi
        wz = x.clip(float(c["heading_control_stiffness"])*err, lo, hi)
        if c.get("heading_command"):
            vel_cmd = x.concatenate((vel_cmd[:, :2], x.where(is_heading, wz, vel_cmd[:, 2])[:, None]), 1)
        return x.where(is_standing[:, None], 0., vel_cmd)

    # ---- rewards (values are func * weight, i.e. RewardManager._step_reward) ------------------------------------
    def rewards(self, s):
        """s: fwd (last substep forward), sd (its sensordata), qpos/qvel (after the decimation loop), cmd, action,
        prev_action, heights (start-of-step foot heights), first_contact (W,2), force_history (W,1,H,3),
        swing (dict with 'peak' (W,2), updated in place)."""
        x, rw = self.x, self.rw
        fwd, sd, cmd = s["fwd"], s["sd"], s["cmd"]
        out = {}
        speed = x.sqrt(cmd[:, 0]**2+cmd[:, 1]**2)+x.abs(cmd[:, 2])
        v = self.root_lin_vel_b(fwd)
        w = self.root_ang_vel_b(fwd)
        std = rw["track_linear_velocity"]["params"]["std"]
        out["track_linear_velocity"] = x.exp(-(((cmd[:, :2]-v[:, :2])**2).sum(1)+v[:, 2]**2)/std**2)
        std = rw["track_angular_velocity"]["params"]["std"]
        out["track_angular_velocity"] = x.exp(-((cmd[:, 2]-w[:, 2])**2+(w[:, :2]**2).sum(1))/std**2)
        g = self.projected_gravity(fwd, self.torso)
        out["upright"] = x.exp(-(g[:, :2]**2).sum(1)/rw["upright"]["params"]["std"]**2)
        pp = rw["pose"]["params"]
        walk, run = float(pp["walking_threshold"]), float(pp["running_threshold"])
        st = x.where((speed < walk)[:, None], x.asarray(self.std["standing"]),
                     x.where((speed < run)[:, None], x.asarray(self.std["walking"]), x.asarray(self.std["running"])))
        err = (self.joint_pos(s["qpos"])-x.asarray(self.default))**2
        out["pose"] = x.exp(-(err/st**2).mean(1))
        out["body_ang_vel"] = (fwd["cvel"][:, self.torso, :2]**2).sum(1)
        am = sd[:, self.sensors_adr("robot/root_angmom")]
        out["angular_momentum"] = (am**2).sum(1)
        jp = self.joint_pos(s["qpos"])
        out["dof_pos_limits"] = (x.maximum(x.asarray(self.soft_lo)-jp, 0.)+x.maximum(jp-x.asarray(self.soft_hi), 0.)).sum(1)
        out["action_rate_l2"] = ((s["action"]-s["prev_action"])**2).sum(1)
        out["air_time"] = 0.*speed
        h = s["heights"]
        vel_xy = x.stack([self.site_pos_vel(fwd, si)[1][:, :2] for si in self.feet_sites], 1)
        vnorm = x.sqrt((vel_xy**2).sum(-1))
        p = rw["foot_clearance"]["params"]
        act = (speed > float(p["command_threshold"])).astype(h.dtype)
        out["foot_clearance"] = (x.abs(h-float(p["target_height"]))*vnorm).sum(1)*act
        found = x.stack([sd[:, self.sensors_adr(f"feet_ground_contact_{n}_found")][:, 0] for n in self._feet_bodies()], 1)
        p = rw["foot_swing_height"]["params"]
        sw = s["swing"]
        in_air = found == 0
        sw["peak"] = x.where(in_air, x.maximum(sw["peak"], h), sw["peak"])
        fc = s["first_contact"]
        act = (speed > float(p["command_threshold"])).astype(h.dtype)
        e = sw["peak"]/float(p["target_height"])-1.
        out["foot_swing_height"] = ((e**2)*fc.astype(h.dtype)).sum(1)*act
        sw["peak"] = x.where(fc, 0., sw["peak"])
        p = rw["foot_slip"]["params"]
        act = (speed > float(p["command_threshold"])).astype(h.dtype)
        out["foot_slip"] = ((vnorm**2)*(found > 0).astype(h.dtype)).sum(1)*act
        p = rw["soft_landing"]["params"]
        fz = x.stack([sd[:, self.sensors_adr(f"feet_ground_contact_{n}_force")] for n in self._feet_bodies()], 1)
        act = (speed > float(p["command_threshold"])).astype(h.dtype)
        out["soft_landing"] = (x.sqrt((fz**2).sum(-1))*fc.astype(h.dtype)).sum(1)*act
        p = rw["self_collisions"]["params"]
        fh = s["force_history"]
        hit = (x.sqrt((fh**2).sum(-1)) > float(p["force_threshold"])).astype(h.dtype)   # (W,N,H)
        out["self_collisions"] = hit.max(1).sum(-1) if fh.shape[1] > 1 else hit[:, 0].sum(-1)
        return {k: x.nan_to_num(v*self.weights[k], nan=0., posinf=0., neginf=0.) for k, v in out.items()}

    def _feet_bodies(self):
        return [s.replace("feet_ground_contact_", "").replace("_found", "")
                for s in (q["name"] for q in self.sensors.sensors) if s.startswith("feet_ground_contact_") and s.endswith("_found")]

    def sensors_adr(self, name):
        s = next(q for q in self.sensors.sensors if q["name"] == name)
        return slice(s["adr"], s["adr"]+s["dim"])

    def terminations(self, fwd, ep_len):
        x = self.x
        g = self.projected_gravity(fwd)
        fell = x.abs(x.arccos(x.clip(-g[:, 2], -1., 1.))) > self.fell_limit
        return dict(time_out=ep_len >= self.max_len, fell_over=fell)

    # ---- observations -------------------------------------------------------------------------------------------
    def observations(self, s):
        """s: fwd/sd (post-step forward), qpos/qvel (post), action (zeroed for reset worlds), cmd, encoder_bias,
        heights, contact_sd (sensordata the foot contact terms read), air_time (W,2)."""
        x = self.x
        fwd, sd = s["fwd"], s["sd"]
        lin = sd[:, self.sensors_adr("robot/imu_lin_vel")]
        ang = sd[:, self.sensors_adr("robot/imu_ang_vel")]
        g = self.projected_gravity(fwd)
        jp = self.joint_pos(s["qpos"])-x.asarray(self.default)
        jv = self.joint_vel(s["qvel"])
        actor = x.concatenate((lin, ang, g, jp, jv, s["action"], s["cmd"]), 1)
        csd = s["contact_sd"]
        feet = self._feet_bodies()
        found = x.stack([csd[:, self.sensors_adr(f"feet_ground_contact_{n}_found")][:, 0] for n in feet], 1)
        f = x.concatenate([csd[:, self.sensors_adr(f"feet_ground_contact_{n}_force")] for n in feet], 1)
        critic = x.concatenate((lin, ang, g, jp, jv, s["action"], s["cmd"], s["heights"], s["air_time"],
                                (found > 0).astype(lin.dtype), x.sign(f)*x.log1p(x.abs(f))), 1)
        return dict(actor=actor, critic=critic)


class AirTime:
    """ContactSensor air/contact-time tracking (per substep), bit-for-bit with mjlab: buffers are FP32 and advance by
    elapsed = data.time - last_time, where data.time is mujoco_warp's FP32 per-world clock (time += timestep each
    step, zeroed by reset_data) and the sensor reset sets last_time = time. The FP32 rounding decides
    compute_first_contact at the 4-substep boundary (cur_contact 0.02000001 vs dt + 1e-8)."""

    def __init__(self, x, W, nfeet, dt):
        self.x, self.dt = x, dt
        f32 = x.m.float32
        self.time = x.zeros((W,), f32)
        self.last_time = x.zeros((W,), f32)
        z = x.zeros((W, nfeet), f32)
        self.cur_air, self.last_air, self.cur_con, self.last_con = z, z, z, z

    def update(self, found):
        x = self.x
        self.time = self.time+self.dt
        el = (self.time-self.last_time)[:, None]
        c = found > 0
        first_c = (self.cur_air > 0) & c
        first_d = (self.cur_con > 0) & ~c
        self.last_air = x.where(first_c, self.cur_air+el, self.last_air)
        self.cur_air = x.where(~c, self.cur_air+el, 0.)
        self.last_con = x.where(first_d, self.cur_con+el, self.last_con)
        self.cur_con = x.where(c, self.cur_con+el, 0.)
        self.last_time = self.time

    def first_contact(self, step_dt):
        return (self.cur_con > 0) & (self.cur_con < step_dt+1e-8)

    def reset(self, mask):
        x = self.x
        self.time = x.where(mask, 0., self.time)
        self.last_time = x.where(mask, 0., self.last_time)
        m = mask[:, None]
        self.cur_air, self.last_air = x.where(m, 0., self.cur_air), x.where(m, 0., self.last_air)
        self.cur_con, self.last_con = x.where(m, 0., self.cur_con), x.where(m, 0., self.last_con)


def load_meta(path):
    return json.loads(open(path, encoding="utf-8").read())
