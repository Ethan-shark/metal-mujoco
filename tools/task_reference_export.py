"""Task-level reference data from a registered mjlab task (the installed project, CPU), for the GPU task layer's
replay gate: inputs (state, actions, commands, per-world randomized model fields) and outputs (observation terms,
reward terms, terminations) of every control step, so each term can be recomputed from recorded inputs and compared.

Per step t (arrays (T, N, ...)):
  action              raw policy action fed to env.step
  qpos_pre/qvel_pre   state at the start of the step
  qpos_phys/qvel_phys state after the decimation loop, before terminations / rewards / resets (what they see)
  qpos_post/qvel_post state at the end of the step (after resets, commands, interval events: pushes)
  rew_<term>          reward term value / dt (weighted), as RewardManager._step_reward; rew_total = reward_buf
  done_<term>         termination term; reset, terminated, time_out
  obs_<group>         observation group at the end of the step (actor corruption disabled: deterministic)
  cmd_*               twist command state after the step (vel_command_b, heading_target, is_heading/standing env)
  ep_len              episode_length_buf after the step
  ev_<term>_time_left interval event timers after the step (push)
  sensordata          MuJoCo sensordata after the step; sensor_<name>_<field> scene sensor buffers after the step
  post_qacc, post_qacc_warmstart, post_ctrl   after the final forward of the step
  sub_* (T, decimation, N, ...) per physics substep: sub_qpos_in, sub_qvel_in, sub_ctrl, sub_qacc_warmstart_in
                      before mjw.step; sub_sensordata, sub_qacc, sub_qpos_out, sub_qvel_out after it;
                      sub_sensor_<name>_<field> scene sensor buffers after scene.update of that substep
Static: meta.json (joint/actuator/body/site/geom names, action scale/offset, default joint pos, soft limits, every
manager term with its config, obs term dims) and dr.npz (each expanded per-env model field, encoder bias).

  python task_reference_export.py --task Mjlab-Velocity-Flat-Unitree-G1 --out DIR [--envs 32 --steps 300 --seed 0]
"""
import argparse
import dataclasses
import json
from pathlib import Path
import sys

import numpy as np


def np_(t):
    """Always a copy: env.sim.data fields are mjlab bridge objects (not torch.Tensor) over live simulator memory, so
    np.asarray of them is a view that later steps overwrite."""
    if hasattr(t, "detach"):
        return np.array(t.detach().cpu().numpy(), copy=True)
    return np.array(t, copy=True)


def jsonable(v, depth=0):
    """Best-effort JSON view of a config value (dataclasses, dicts, tuples, callables, tensors)."""
    import torch
    if depth > 6:
        return repr(v)[:200]
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if isinstance(v, torch.Tensor):
        return np_(v).tolist() if v.numel() <= 256 else f"tensor{tuple(v.shape)}"
    if isinstance(v, np.ndarray):
        return v.tolist() if v.size <= 256 else f"array{v.shape}"
    if isinstance(v, dict):
        return {str(k): jsonable(x, depth+1) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [jsonable(x, depth+1) for x in v]
    if callable(v) and hasattr(v, "__name__"):
        return f"{getattr(v, '__module__', '')}.{v.__name__}"
    if dataclasses.is_dataclass(v):
        return {"_type": type(v).__name__, **{f.name: jsonable(getattr(v, f.name), depth+1) for f in dataclasses.fields(v)}}
    return repr(v)[:200]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--envs", type=int, default=32)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--action-std", type=float, default=0.8)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)

    import importlib
    from importlib.metadata import version
    import torch
    importlib.import_module("mjlab.tasks")   # registers the tasks
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg
    errors = []
    cfg = load_env_cfg(a.task)
    cfg.scene.num_envs = a.envs
    cfg.seed = a.seed
    for g in ("actor", "policy"):
        if g in cfg.observations:
            cfg.observations[g].enable_corruption = False     # deterministic observations for the replay gate
    torch.manual_seed(a.seed)
    env = ManagerBasedRlEnv(cfg, device="cpu")
    env.reset()
    m = env.sim.mj_model
    robot = env.scene["robot"]
    import mujoco as mj
    name = lambda t, i: mj.mj_id2name(m, t, i) or ""  # noqa: E731

    # ---- static description -------------------------------------------------------------------------------------
    meta = dict(task=a.task, mjlab=version("mjlab"), mujoco=mj.__version__, envs=a.envs, steps=a.steps,
                seed=a.seed, action_std=a.action_std, decimation=cfg.decimation, step_dt=env.step_dt,
                physics_dt=env.physics_dt, episode_length_s=cfg.episode_length_s,
                max_episode_length=int(env.max_episode_length),
                nq=m.nq, nv=m.nv, nu=m.nu, nbody=m.nbody, ngeom=m.ngeom, nsite=m.nsite, nsensor=m.nsensor,
                joints=[name(mj.mjtObj.mjOBJ_JOINT, i) for i in range(m.njnt)],
                actuators=[name(mj.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)],
                bodies=[name(mj.mjtObj.mjOBJ_BODY, i) for i in range(m.nbody)],
                sites=[name(mj.mjtObj.mjOBJ_SITE, i) for i in range(m.nsite)],
                geoms=[name(mj.mjtObj.mjOBJ_GEOM, i) for i in range(m.ngeom)],
                sensors=[dict(name=name(mj.mjtObj.mjOBJ_SENSOR, i), type=int(m.sensor_type[i]),
                              objtype=int(m.sensor_objtype[i]), objid=int(m.sensor_objid[i]),
                              reftype=int(m.sensor_reftype[i]), refid=int(m.sensor_refid[i]),
                              adr=int(m.sensor_adr[i]), dim=int(m.sensor_dim[i])) for i in range(m.nsensor)],
                errors=errors)
    try:
        meta["robot_joint_names"] = list(robot.joint_names)
        meta["robot_body_names"] = list(robot.body_names)
        meta["robot_site_names"] = list(getattr(robot, "site_names", []))
        meta["robot_geom_names"] = list(getattr(robot, "geom_names", []))
    except Exception as e:
        errors.append(f"robot names: {e!r}")
    for k in ("default_joint_pos", "default_joint_vel", "soft_joint_pos_limits", "joint_pos_limits", "default_root_state"):
        try:
            meta[k] = np_(getattr(robot.data, k))[0].tolist()
        except Exception as e:
            errors.append(f"robot.data.{k}: {e!r}")
    try:
        meta["actions"] = {}
        for tname in env.action_manager.active_terms:
            term = env.action_manager.get_term(tname)
            sc, off = term._scale, term._offset
            meta["actions"][tname] = dict(
                dim=int(term.action_dim), scale=jsonable(np_(sc)[0] if hasattr(sc, "shape") else sc),
                offset=jsonable(np_(off)[0] if hasattr(off, "shape") else off),
                target_ids=jsonable(np_(getattr(term, "_target_ids", []))), cfg=jsonable(term.cfg))
    except Exception as e:
        errors.append(f"actions: {e!r}")
    om = env.observation_manager
    meta["observations"] = {g: dict(terms=om.active_terms[g], dims=[list(d) for d in om.group_obs_term_dim[g]],
                                    cfgs=[jsonable(om.get_term_cfg(g, t)) for t in om.active_terms[g]])
                            for g in om.active_terms}
    meta["rewards"] = {t: jsonable(env.reward_manager.get_term_cfg(t)) for t in env.reward_manager.active_terms}
    meta["terminations"] = {t: jsonable(env.termination_manager.get_term_cfg(t)) for t in env.termination_manager.active_terms}
    meta["commands"] = {t: jsonable(env.command_manager.get_term_cfg(t)) for t in env.command_manager.active_terms}
    meta["events"] = jsonable(cfg.events)
    meta["curriculum"] = jsonable(cfg.curriculum)
    meta["scene_sensors"] = jsonable(cfg.scene.sensors)
    meta["sim_cfg"] = jsonable(cfg.sim)
    try:
        meta["env_origins"] = np_(env.scene.env_origins).tolist()
    except Exception as e:
        errors.append(f"env_origins: {e!r}")

    # ---- per-world randomized model fields (startup DR) ---------------------------------------------------------
    dr = {}
    for f in sorted(getattr(env.sim, "expanded_fields", set())):
        try:
            dr[f] = np_(getattr(env.sim.model, f))
        except Exception as e:
            errors.append(f"expanded field {f}: {e!r}")
    try:
        dr["encoder_bias"] = np_(robot.data.encoder_bias)
    except Exception as e:
        errors.append(f"encoder_bias: {e!r}")
    meta["expanded_fields"] = {k: list(v.shape) for k, v in dr.items()}
    np.savez_compressed(a.out/"dr.npz", **dr)

    # ---- rollout --------------------------------------------------------------------------------------------------
    data = env.sim.data
    sensors = getattr(env.scene, "sensors", {}) or {}
    snap = {}
    tm = env.termination_manager
    orig_compute = tm.compute

    def compute_hook():
        snap["qpos_phys"], snap["qvel_phys"] = np_(data.qpos), np_(data.qvel)
        return orig_compute()
    tm.compute = compute_hook

    def grab(name):
        try:
            return np_(getattr(data, name))
        except Exception as e:                          # noqa: BLE001
            if f"data.{name}" not in str(errors):
                errors.append(f"data.{name}: {e!r}")
            return np.zeros(1)
    subrec = []                                         # per control step: list of per-substep dicts
    orig_step, orig_update = env.sim.step, env.scene.update

    def step_hook():
        d0 = dict(qpos_in=grab("qpos"), qvel_in=grab("qvel"), ctrl=grab("ctrl"), qacc_warmstart_in=grab("qacc_warmstart"))
        orig_step()
        d0.update(sensordata=grab("sensordata"), qacc=grab("qacc"), qpos_out=grab("qpos"), qvel_out=grab("qvel"))
        subrec.append(d0)

    def update_hook(*args, **kw):
        out = orig_update(*args, **kw)
        if subrec:
            for sn, sv in (sensors.items() if hasattr(sensors, "items") else []):
                sd = getattr(sv, "data", None)
                if sd is None:
                    continue
                fields = [f.name for f in dataclasses.fields(sd)] if dataclasses.is_dataclass(sd) else list(vars(sd))
                for f in fields:
                    v = getattr(sd, f, None)
                    if isinstance(v, torch.Tensor):
                        subrec[-1][f"sensor_{sn}_{f}"] = np_(v)
        return out
    env.sim.step = step_hook
    env.scene.update = update_hook

    rng = np.random.default_rng(a.seed)
    rec = {}

    def put(k, v):
        rec.setdefault(k, []).append(np_(v))
    cmd_names = env.command_manager.active_terms
    for t in range(a.steps):
        act = torch.as_tensor(rng.normal(0., a.action_std, (a.envs, env.action_manager.total_action_dim)), dtype=torch.float32)
        put("action", act)
        put("qpos_pre", data.qpos)
        put("qvel_pre", data.qvel)
        subrec.clear()
        obs, rew, term, tout, _ = env.step(act)
        assert len(subrec) == cfg.decimation, len(subrec)
        for k in subrec[0]:
            put(f"sub_{k}", np.stack([d_[k] for d_ in subrec]))
        put("post_qacc", grab("qacc"))
        put("post_qacc_warmstart", grab("qacc_warmstart"))
        put("post_ctrl", grab("ctrl"))
        put("qpos_phys", snap["qpos_phys"])
        put("qvel_phys", snap["qvel_phys"])
        put("qpos_post", data.qpos)
        put("qvel_post", data.qvel)
        put("rew_total", rew)
        for i, n in enumerate(env.reward_manager.active_terms):
            put(f"rew_{n}", env.reward_manager._step_reward[:, i])
        for n in tm.active_terms:
            put(f"done_{n}", tm.get_term(n))
        put("reset", env.reset_buf)
        put("terminated", term)
        put("time_out", tout)
        put("ep_len", env.episode_length_buf)
        for g, v in obs.items():
            if isinstance(v, torch.Tensor):
                put(f"obs_{g}", v)
        for cn in cmd_names:
            ct = env.command_manager.get_term(cn)
            put(f"cmd_{cn}", env.command_manager.get_command(cn))
            for k in ("vel_command_b", "heading_target", "heading_error", "is_heading_env", "is_standing_env",
                      "time_left", "command_counter"):
                if isinstance(getattr(ct, k, None), torch.Tensor):
                    put(f"cmd_{cn}_{k}", getattr(ct, k))
        put("sensordata", data.sensordata)
        em = env.event_manager
        for i, _ in enumerate(getattr(em, "_mode_term_cfgs", {}).get("interval", [])):
            nm = em._mode_term_names["interval"][i] if hasattr(em, "_mode_term_names") else str(i)
            put(f"ev_{nm}_time_left", em._interval_term_time_left[i])
        for sn, s in (sensors.items() if hasattr(sensors, "items") else []):
            sd = getattr(s, "data", None)
            if sd is None:
                continue
            fields = [f.name for f in dataclasses.fields(sd)] if dataclasses.is_dataclass(sd) else list(vars(sd))
            for f in fields:
                v = getattr(sd, f, None)
                if isinstance(v, torch.Tensor):
                    put(f"sensor_{sn}_{f}", v)
        if t == 0:
            meta["recorded_keys"] = sorted(rec)
    out = {k: np.stack(v) for k, v in rec.items()}
    np.savez_compressed(a.out/"task_reference.npz", **out)
    meta["shapes"] = {k: list(v.shape) for k, v in out.items()}
    meta["resets"] = int(out["reset"].sum())
    meta["time_outs"] = int(out["time_out"].sum())
    (a.out/"meta.json").write_text(json.dumps(meta, indent=1))
    finite = all(np.isfinite(v).all() for v in out.values() if v.dtype.kind == "f")
    # recording sanity: state must evolve, and consecutive records must chain
    if float(np.abs(np.diff(out["qpos_post"], axis=0)).max()) == 0.:
        errors.append("qpos_post constant over steps (views instead of copies)")
    if float(np.abs(out["sub_qpos_out"][:, -1]-out["qpos_phys"]).max()) != 0.:
        errors.append("qpos_phys != last substep output")
    if float(np.abs(out["qpos_pre"][1:]-out["qpos_post"][:-1]).max()) != 0.:
        errors.append("qpos_pre[t+1] != qpos_post[t]")
    ok = finite and not errors
    print("TASK_EXPORT_OK" if ok else "TASK_EXPORT_CHECK", json.dumps(dict(
        out=str(a.out), mjlab=meta["mjlab"], envs=a.envs, steps=a.steps, resets=meta["resets"], finite=finite,
        obs={g: sum(int(np.prod(d)) for d in v["dims"]) for g, v in meta["observations"].items()},
        rewards=list(meta["rewards"]), terminations=list(meta["terminations"]), expanded_fields=meta["expanded_fields"],
        errors=errors[:8])), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
