"""Inventory of the MuJoCo features a model needs from a batched GPU physics engine (read-only).

Static part, from the compiled MjModel: sizes, solver options, joint/actuator/equality/tendon/sensor kinds, and the
geom-type pairs the collision filter admits (contype/conaffinity, same-weld and parent filter, <exclude>, explicit
<pair>), split into robot-robot ("self") and world-robot ("env") pairs. Dynamic part (--probe): a few seconds of
random controls from the first keyframe (or qpos0), recording the contact geom-type pairs MuJoCo actually generated and
the largest ncon / nefc, so "admitted but never hit" pairs can be told apart from the ones a task really exercises.

  python feature_inventory.py --mjcf scene.xml [more.xml ...] [--probe 2.0] --out inventory.json
  python feature_inventory.py --mjlab-task Mjlab-Velocity-Flat-Unitree-G1 [...]   # needs an installed mjlab
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np


def enum_names(mj, enum, values):
    out = []
    for v in values:
        try:
            out.append(enum(int(v)).name)
        except ValueError:
            out.append(f"?{int(v)}")
    return out


def flags(mj, enum, value):
    return [n for n, e in enum.__members__.items() if int(e) and int(value) & int(e)]


def geom_type(mj, t):
    return mj.mjtGeom(int(t)).name.replace("mjGEOM_", "").lower()


def pair_key(a, b):
    return "-".join(sorted((a, b)))


def admitted_pairs(mj, m):
    """Geom pairs that pass MuJoCo's broadphase filters (mj_collision.c canCollide/filterBitmask), plus explicit pairs."""
    dsbl_parent = bool(m.opt.disableflags & mj.mjtDisableBit.mjDSBL_FILTERPARENT)
    excl = set(int(s) for s in m.exclude_signature[:m.nexclude])
    weld, parent = m.body_weldid, m.body_parentid
    col = [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]
    self_pairs, env_pairs, n_self, n_env = Counter(), Counter(), 0, 0
    for i, g1 in enumerate(col):
        b1 = int(m.geom_bodyid[g1])
        for g2 in col[i+1:]:
            b2 = int(m.geom_bodyid[g2])
            w1, w2 = int(weld[b1]), int(weld[b2])
            if w1 == w2:
                continue
            if not dsbl_parent and w1 and w2 and (w1 == weld[parent[w2]] or w2 == weld[parent[w1]]):
                continue
            lo, hi = min(b1, b2), max(b1, b2)
            if (lo << 16) + hi in excl or (hi << 16) + lo in excl:
                continue
            if not ((m.geom_contype[g1] & m.geom_conaffinity[g2]) or (m.geom_contype[g2] & m.geom_conaffinity[g1])):
                continue
            k = pair_key(geom_type(mj, m.geom_type[g1]), geom_type(mj, m.geom_type[g2]))
            if w1 == 0 or w2 == 0:
                env_pairs[k] += 1
                n_env += 1
            else:
                self_pairs[k] += 1
                n_self += 1
    explicit = Counter(pair_key(geom_type(mj, m.geom_type[m.pair_geom1[p]]), geom_type(mj, m.geom_type[m.pair_geom2[p]]))
                       for p in range(m.npair))
    return dict(self=dict(self_pairs), env=dict(env_pairs), explicit=dict(explicit), n_self=n_self, n_env=n_env)


def static(mj, m):
    jt = Counter(enum_names(mj, mj.mjtJoint, m.jnt_type))
    act = Counter(f"{d}/{g}/{b}" for d, g, b in zip(enum_names(mj, mj.mjtDyn, m.actuator_dyntype),
                                                 enum_names(mj, mj.mjtGain, m.actuator_gaintype),
                                                 enum_names(mj, mj.mjtBias, m.actuator_biastype)))
    col = [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]
    mesh_v = [int(m.mesh_vertnum[m.geom_dataid[g]]) for g in col if m.geom_type[g] == mj.mjtGeom.mjGEOM_MESH]
    o = m.opt
    return dict(
        sizes=dict(nq=m.nq, nv=m.nv, nu=m.nu, nbody=m.nbody, njnt=m.njnt, ngeom=m.ngeom, ncollide_geom=len(col),
                   nmesh=m.nmesh, nhfield=m.nhfield, neq=m.neq, ntendon=m.ntendon, nsensor=m.nsensor, nsite=m.nsite,
                   npair=m.npair, nexclude=m.nexclude, nkey=m.nkey),
        option=dict(timestep=float(o.timestep), integrator=mj.mjtIntegrator(o.integrator).name,
                    cone=mj.mjtCone(o.cone).name, solver=mj.mjtSolver(o.solver).name,
                    jacobian=mj.mjtJacobian(o.jacobian).name, iterations=int(o.iterations),
                    ls_iterations=int(o.ls_iterations), noslip_iterations=int(o.noslip_iterations),
                    impratio=float(o.impratio), tolerance=float(o.tolerance),
                    disabled=flags(mj, mj.mjtDisableBit, o.disableflags),
                    enabled=flags(mj, mj.mjtEnableBit, o.enableflags)),
        joints=dict(jt), joints_limited=int(np.sum(m.jnt_limited)),
        dof=dict(damping=int(np.sum(m.dof_damping > 0)), frictionloss=int(np.sum(m.dof_frictionloss > 0)),
                 armature=int(np.sum(m.dof_armature > 0)), stiffness=int(np.sum(m.jnt_stiffness > 0))),
        actuators=dict(act), actuator_trn=dict(Counter(enum_names(mj, mj.mjtTrn, m.actuator_trntype))),
        actuator_forcelimited=int(np.sum(m.actuator_forcelimited)),
        collide_geom_types=dict(Counter(geom_type(mj, m.geom_type[g]) for g in col)),
        condim=dict(Counter(int(m.geom_condim[g]) for g in col)),
        geom_margin_nonzero=int(sum(m.geom_margin[g] > 0 for g in col)),
        mesh_vert_max=max(mesh_v, default=0), mesh_vert_total=int(sum(mesh_v)),
        hfield=[dict(nrow=int(m.hfield_nrow[h]), ncol=int(m.hfield_ncol[h])) for h in range(m.nhfield)],
        pairs=admitted_pairs(mj, m),
        equality=dict(Counter(enum_names(mj, mj.mjtEq, m.eq_type))),
        tendon=dict(Counter(enum_names(mj, mj.mjtWrap, m.wrap_type))) if m.ntendon else {},
        sensors=dict(Counter(enum_names(mj, mj.mjtSensor, m.sensor_type))))


def probe(mj, m, seconds, seeds=3):
    """Random controls around the start pose; records contact geom-type pairs and size peaks (MuJoCo CPU)."""
    hit, ncon_max, nefc_max, falls, warn = Counter(), 0, 0, 0, Counter()
    steps = int(round(seconds/m.opt.timestep))
    lo = np.where(m.actuator_ctrllimited, m.actuator_ctrlrange[:, 0], -1.)
    hi = np.where(m.actuator_ctrllimited, m.actuator_ctrlrange[:, 1], 1.)
    for s in range(seeds):
        d = mj.MjData(m)
        if m.nkey:
            mj.mj_resetDataKeyframe(m, d, 0)
        else:
            mj.mj_resetData(m, d)
        mj.mj_forward(m, d)
        ctrl0 = d.ctrl.copy() if np.any(d.ctrl) else None
        if ctrl0 is None and m.nu:
            # position-type actuators: hold the start joint angles
            ctrl0 = np.array([d.qpos[m.jnt_qposadr[m.actuator_trnid[a, 0]]]
                              if m.actuator_trntype[a] == mj.mjtTrn.mjTRN_JOINT and m.actuator_biastype[a] else 0.
                              for a in range(m.nu)])
        rng = np.random.default_rng(s)
        for t in range(steps):
            if m.nu and t % 10 == 0:
                d.ctrl[:] = np.clip(ctrl0+rng.normal(0, .25*(hi-lo)/2, m.nu)*(t > steps//4), lo, hi)
            mj.mj_step(m, d)
            ncon_max, nefc_max = max(ncon_max, d.ncon), max(nefc_max, d.nefc)
            for c in d.contact[:d.ncon]:
                hit[pair_key(geom_type(mj, m.geom_type[c.geom1]), geom_type(mj, m.geom_type[c.geom2]))] += 1
            if not np.all(np.isfinite(d.qpos)):
                falls += 1
                break
        for i, w in enumerate(d.warning):
            if w.number:
                warn[mj.mjtWarning(i).name] += int(w.number)
    return dict(seconds=seconds, seeds=seeds, contact_pairs_hit=dict(hit), ncon_max=int(ncon_max),
                nefc_max=int(nefc_max), diverged=falls, warnings=dict(warn))


def inventory(mj, m, name, seconds):
    r = dict(name=name, mujoco=mj.__version__) | static(mj, m)
    if seconds:
        r["probe"] = probe(mj, m, seconds)
    return r


def mjlab_models(tasks):
    """Build each registered mjlab task's env (1 env, CPU) and yield the MjModel its simulation compiled, i.e. with the
    task's sim options, actuators, collision config and terrain applied."""
    import importlib
    importlib.import_module("mjlab.tasks")   # registers the tasks
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import list_tasks, load_env_cfg
    if tasks == ["all"]:
        tasks = list_tasks()
    for t in tasks:
        try:
            cfg = load_env_cfg(t)
            cfg.scene.num_envs = 1
            env = ManagerBasedRlEnv(cfg, device="cpu")
            yield t, env.sim.mj_model, None
            env.close()
        except Exception as e:  # noqa: BLE001
            yield t, None, f"{type(e).__name__}: {e}"


def main():
    import mujoco as mj
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mjcf", type=Path, nargs="*", default=[])
    p.add_argument("--mjlab-task", nargs="*", default=[])
    p.add_argument("--probe", type=float, default=2.0, help="seconds of random control per seed (0 = static only)")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    rows = []
    for f in a.mjcf:
        try:
            rows.append(inventory(mj, mj.MjModel.from_xml_path(str(f)), str(f), a.probe))
        except Exception as e:  # noqa: BLE001  (report and continue with the other models)
            rows.append(dict(name=str(f), error=f"{type(e).__name__}: {e}"))
        print("INVENTORY", json.dumps({k: rows[-1].get(k) for k in ("name", "error", "sizes", "option")}), flush=True)
    if a.mjlab_task:
        for t, m, err in mjlab_models(a.mjlab_task):
            rows.append(dict(name=t, error=err) if err else inventory(mj, m, t, a.probe))
            print("INVENTORY", json.dumps({k: rows[-1].get(k) for k in ("name", "error", "sizes", "option")}), flush=True)
    a.out.write_text(json.dumps(rows, indent=1))
    print("INVENTORY_DONE", a.out, len(rows), flush=True)
    return 0 if all("error" not in r for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
