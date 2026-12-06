"""Export the physics of a model as a portable, collision-only MJCF plus native-MuJoCo reference rollouts (M1 gate data).

Source: a registered mjlab task (built by the installed project, 1 env, CPU; the model its Simulation compiled, i.e. with
the task's sim options, actuators and collision config) or a plain MJCF file.

Stripping keeps the dynamics: every body gets its compiled inertial written explicitly (so removing geoms cannot change
inferred inertia), then geoms that collide with nothing (contype = conaffinity = 0) are removed, and with them every
mesh, texture and material no remaining geom uses. The stripped model is recompiled and compared field by field with
the source model; the report lists the largest differences.

Reference rollouts run on the stripped model (that is the model the GPU engine will read) with native MuJoCo float64:
from the first keyframe, per episode a random start perturbation (root height/velocity, joint offsets) and random
controls around the keyframe controls, recording qpos, qvel, qacc, ctrl, ncon/nefc and the contact geom pairs per step.

  python model_export.py --mjlab-task Mjlab-Velocity-Flat-Unitree-G1 --out DIR [--episodes 16 --steps 400]
  python model_export.py --mjcf scene.xml --out DIR
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def source_model(a):
    import mujoco as mj
    if a.mjcf:
        spec = mj.MjSpec.from_file(str(a.mjcf))
        return spec, spec.compile(), str(a.mjcf)
    import importlib
    importlib.import_module("mjlab.tasks")   # registers the tasks
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg
    cfg = load_env_cfg(a.mjlab_task)
    cfg.scene.num_envs = 1
    env = ManagerBasedRlEnv(cfg, device="cpu")
    m = env.sim.mj_model
    spec = env.scene.spec.copy() if hasattr(env.scene.spec, "copy") else env.scene.spec
    # The simulation applies the task's MuJoCo options to the compiled model, not necessarily to the spec.
    o = spec.option
    for k in ("timestep", "integrator", "cone", "solver", "jacobian", "iterations", "ls_iterations", "tolerance",
              "ls_tolerance", "noslip_iterations", "impratio", "disableflags", "enableflags", "gravity", "o_margin"):
        if hasattr(o, k) and hasattr(m.opt, k):
            setattr(o, k, getattr(m.opt, k))
    return spec, m, a.mjlab_task


def write_meshes(spec, base_dir, out):
    """Copy every remaining mesh/hfield file next to the exported XML (assets/), from the spec's in-memory assets
    (mjlab) or from disk relative to the source's meshdir."""
    import shutil
    (out/"assets").mkdir(exist_ok=True)
    mem = dict(getattr(spec, "assets", {}) or {})
    meshdir = Path(base_dir)/(spec.meshdir or "")
    for item in list(spec.meshes)+list(spec.hfields):
        f = getattr(item, "file", "")
        if not f:
            continue
        name = Path(f).name
        if f in mem or name in mem:
            (out/"assets"/name).write_bytes(mem.get(f, mem.get(name)))
        else:
            src = Path(f) if Path(f).is_absolute() else meshdir/f
            shutil.copyfile(src, out/"assets"/name)
        item.file = name
    spec.meshdir = "assets"
    spec.assets = {}


def strip(mj, spec, m):
    """Collision-only copy of spec with explicit inertials taken from the compiled model m."""
    for b in spec.bodies:
        if b.name == "world" or not b.name:
            continue
        i = m.body(b.name).id
        b.explicitinertial = True
        b.mass = float(m.body_mass[i])
        b.ipos = m.body_ipos[i].tolist()
        b.iquat = m.body_iquat[i].tolist()
        b.inertia = m.body_inertia[i].tolist()
        if hasattr(b, "fullinertia"):
            b.fullinertia = [np.nan]*6
    removed = 0
    for g in list(spec.geoms):
        if g.contype == 0 and g.conaffinity == 0:
            spec.delete(g)
            removed += 1
    used_mesh = {g.meshname for g in spec.geoms if g.type == mj.mjtGeom.mjGEOM_MESH}
    used_hf = {g.hfieldname for g in spec.geoms if g.type == mj.mjtGeom.mjGEOM_HFIELD}
    for me in list(spec.meshes):
        if me.name not in used_mesh:
            spec.delete(me)
    for h in list(spec.hfields):
        if h.name not in used_hf:
            spec.delete(h)
    # Materials and textures are left alone here: deleting materials after a compile left dangling geom_matid
    # (MuJoCo 3.10), deleting textures after a compile leaves stale references (3.16). scrub_xml drops textures.
    return removed


def scrub_xml(xml):
    """Drop every <texture> and the texture references of materials (mjlab builds some textures from raw pixels,
    which to_xml cannot write back); rendering only, no effect on dynamics."""
    import xml.etree.ElementTree as ET
    root = ET.fromstring(xml)
    for parent in root.iter():
        for child in list(parent):
            if child.tag == "texture" or (parent.tag == "material" and child.tag == "layer"):
                parent.remove(child)
    for mat in root.iter("material"):
        mat.attrib.pop("texture", None)
    # MjSpec.to_xml of an attached (mjlab) spec can leave an empty nested <default/> without a class, which the XML
    # parser rejects ("empty class name"); it carries nothing
    for parent in root.iter("default"):
        for child in list(parent):
            if child.tag == "default" and "class" not in child.attrib and len(child) == 0 and not child.attrib:
                parent.remove(child)
    return ET.tostring(root, encoding="unicode")


FIELDS = ("body_mass", "body_inertia", "body_ipos", "body_iquat", "body_pos", "body_quat", "jnt_range", "jnt_axis",
          "dof_damping", "dof_armature", "dof_frictionloss", "actuator_gainprm", "actuator_biasprm",
          "actuator_ctrlrange", "actuator_forcerange", "actuator_gear", "geom_size", "geom_pos", "geom_quat",
          "geom_friction", "geom_solref", "geom_solimp", "geom_margin", "geom_gap", "qpos0", "key_qpos", "key_ctrl")


def compare(src, dst):
    """Largest relative difference |a-b|/max(1,|a|) per field over the colliding geoms / all bodies, dofs, actuators.
    MjSpec.to_xml writes some attributes with 6 significant digits (e.g. position-actuator kv), so the exported model
    differs from the source at the 1e-6 relative level; the GPU gates compare against MuJoCo on the exported model."""
    out, shape_err = {}, []
    for f in FIELDS:
        a, b = getattr(src, f), getattr(dst, f)
        if f.startswith("geom_"):
            ia = [g for g in range(src.ngeom) if src.geom_contype[g] or src.geom_conaffinity[g]]
            a = a[ia]
        if a.shape != b.shape:
            shape_err.append(f"{f}: {a.shape} vs {b.shape}")
            continue
        out[f] = float(np.max(np.abs(a-b)/np.maximum(1., np.abs(a)))) if a.size else 0.
    scal = dict(nq=(src.nq, dst.nq), nv=(src.nv, dst.nv), nu=(src.nu, dst.nu), nbody=(src.nbody, dst.nbody),
                nsensor=(src.nsensor, dst.nsensor), nkey=(src.nkey, dst.nkey))
    opt = {k: (float(getattr(src.opt, k)), float(getattr(dst.opt, k)))
           for k in ("timestep", "integrator", "cone", "solver", "iterations", "ls_iterations", "impratio",
                     "disableflags", "enableflags")}
    return dict(max_abs=out, shape_mismatch=shape_err, sizes=scal, option=opt,
                options_equal=all(x == y for x, y in opt.values()), sizes_equal=all(x == y for x, y in scal.values()))


def rollouts(mj, m, episodes, steps, seed):
    """Native MuJoCo reference trajectories on model m."""
    rng = np.random.default_rng(seed)
    lo = np.where(m.actuator_ctrllimited, m.actuator_ctrlrange[:, 0], -np.inf)
    hi = np.where(m.actuator_ctrllimited, m.actuator_ctrlrange[:, 1], np.inf)
    rec = {k: [] for k in ("qpos0", "qvel0", "ctrl", "qpos", "qvel", "qacc", "ncon", "nefc")}
    pairs = []
    free = m.njnt and m.jnt_type[0] == mj.mjtJoint.mjJNT_FREE
    for e in range(episodes):
        d = mj.MjData(m)
        mj.mj_resetDataKeyframe(m, d, 0) if m.nkey else mj.mj_resetData(m, d)
        ctrl0 = d.ctrl.copy()
        if m.nu and not np.any(ctrl0):
            for a in range(m.nu):
                if m.actuator_trntype[a] == mj.mjtTrn.mjTRN_JOINT and m.actuator_biastype[a]:
                    ctrl0[a] = d.qpos[m.jnt_qposadr[m.actuator_trnid[a, 0]]]
        # perturbed start: joints +-0.2 rad (within range), root lifted 0-0.1 m, root velocity up to 0.5 m/s, 1 rad/s
        for j in range(m.njnt):
            if m.jnt_type[j] in (mj.mjtJoint.mjJNT_HINGE, mj.mjtJoint.mjJNT_SLIDE):
                q = d.qpos[m.jnt_qposadr[j]]+rng.uniform(-.2, .2)
                if m.jnt_limited[j]:
                    q = np.clip(q, *m.jnt_range[j])
                d.qpos[m.jnt_qposadr[j]] = q
        if free:
            d.qpos[2] += rng.uniform(0, .1)
            d.qvel[:3] = rng.uniform(-.5, .5, 3)
            d.qvel[3:6] = rng.uniform(-1, 1, 3)
        mj.mj_forward(m, d)
        rec["qpos0"].append(d.qpos.copy())
        rec["qvel0"].append(d.qvel.copy())
        amp = rng.uniform(0, .5)
        cs, qs, vs, accs, nc, ne, ep_pairs = [], [], [], [], [], [], []
        u = ctrl0.copy()
        for t in range(steps):
            if t % 4 == 0:
                u = np.clip(ctrl0+amp*rng.normal(0, 1, m.nu), lo, hi)
            d.ctrl[:] = u
            cs.append(u.copy())
            mj.mj_step(m, d)
            qs.append(d.qpos.copy())
            vs.append(d.qvel.copy())
            accs.append(d.qacc.copy())
            nc.append(d.ncon)
            ne.append(d.nefc)
            ep_pairs.append(sorted((int(min(c.geom1, c.geom2)), int(max(c.geom1, c.geom2))) for c in d.contact[:d.ncon]))
        for k, v in (("ctrl", cs), ("qpos", qs), ("qvel", vs), ("qacc", accs), ("ncon", nc), ("nefc", ne)):
            rec[k].append(np.asarray(v))
        pairs.append(ep_pairs)
    out = {k: np.stack(v) for k, v in rec.items()}
    return out, pairs


def main():
    import mujoco as mj
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--mjlab-task")
    src.add_argument("--mjcf", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--episodes", type=int, default=16)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    stage = "source"
    try:
        spec, m_src, name = source_model(a)
        stage = "strip"
        removed = strip(mj, spec, m_src)
        stage = "compile_stripped"
        spec.compile()
        stage = "write_meshes"
        write_meshes(spec, Path(a.mjcf).parent if a.mjcf else Path.cwd(), a.out)
        stage = "to_xml"
        xml = scrub_xml(spec.to_xml())
        (a.out/"model.xml").write_text(xml, encoding="utf-8", newline="\n")     # same bytes on Windows and macOS
        stage = "reload_xml"
        m = mj.MjModel.from_xml_path(str(a.out/"model.xml"))
    except Exception as e:
        print("MODEL_EXPORT_FAILED", json.dumps(dict(stage=stage, error=f"{type(e).__name__}: {e}"[:500])), flush=True)
        raise
    cmp = compare(m_src, m)
    rec, pairs = rollouts(mj, m, a.episodes, a.steps, a.seed)
    np.savez_compressed(a.out/"reference.npz", **rec)
    (a.out/"contacts.json").write_text(json.dumps(pairs))
    hit = {}
    for ep in pairs:
        for step in ep:
            for g1, g2 in step:
                k = "-".join(sorted((mj.mjtGeom(int(m.geom_type[g1])).name[7:].lower(),
                                     mj.mjtGeom(int(m.geom_type[g2])).name[7:].lower())))
                hit[k] = hit.get(k, 0)+1
    report = dict(source=name, mujoco=mj.__version__, removed_geoms=removed,
                  model_sha256=hashlib.sha256(xml.encode()).hexdigest(), compare=cmp,
                  sizes=dict(nq=m.nq, nv=m.nv, nu=m.nu, nbody=m.nbody, ngeom=m.ngeom, nkey=m.nkey),
                  option=dict(timestep=m.opt.timestep, integrator=mj.mjtIntegrator(m.opt.integrator).name,
                              cone=mj.mjtCone(m.opt.cone).name, solver=mj.mjtSolver(m.opt.solver).name,
                              iterations=m.opt.iterations, ls_iterations=m.opt.ls_iterations),
                  rollouts=dict(episodes=a.episodes, steps=a.steps, seed=a.seed, contact_pairs_hit=hit,
                                ncon_max=int(rec["ncon"].max()), nefc_max=int(rec["nefc"].max()),
                                finite=bool(np.isfinite(rec["qpos"]).all())))
    (a.out/"report.json").write_text(json.dumps(report, indent=1))
    ok = cmp["options_equal"] and cmp["sizes_equal"] and not cmp["shape_mismatch"] and \
        max(cmp["max_abs"].values()) < 1e-5 and report["rollouts"]["finite"]
    print("MODEL_EXPORT_OK" if ok else "MODEL_EXPORT_CHECK", json.dumps(dict(
        out=str(a.out), removed_geoms=removed, worst_field=max(cmp["max_abs"].items(), key=lambda kv: kv[1]),
        options_equal=cmp["options_equal"], sizes_equal=cmp["sizes_equal"], shape_mismatch=cmp["shape_mismatch"],
        option=report["option"], rollouts=report["rollouts"])), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
