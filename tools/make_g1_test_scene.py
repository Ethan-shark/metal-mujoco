"""Build a local G1 flat-ground test scene resembling Mjlab-Velocity-Flat-Unitree-G1 from the G1 asset of the
installed mjlab: capsule/sphere collision geoms with self-collision (condim 1) and feet (condim 3, friction 0.6), a
floor plane, position actuators on every hinge, implicitfast, dt 0.005, 10 solver iterations, 20 linesearch
iterations. A development scene for the reference and kernel gates; the task gates use the model exported by
model_export.py.

  python make_g1_test_scene.py OUT.xml [--g1-xml PATH/TO/g1.xml]
"""
import argparse
import re
from pathlib import Path

import mujoco as mj


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--g1-xml", type=Path, help="default: asset_zoo/robots/unitree_g1/xmls/g1.xml of the installed mjlab")
    a = ap.parse_args()
    out, g1 = a.out, a.g1_xml
    if g1 is None:
        import mjlab
        g1 = Path(mjlab.__file__).parent/"asset_zoo/robots/unitree_g1/xmls/g1.xml"
    spec = mj.MjSpec.from_file(str(g1))
    spec.option.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.timestep, spec.option.iterations, spec.option.ls_iterations = .005, 10, 20
    m0 = spec.compile()
    for b in spec.bodies:
        if b.name and b.name != "world":
            i = m0.body(b.name).id
            b.explicitinertial = True
            b.mass, b.ipos, b.iquat, b.inertia = float(m0.body_mass[i]), m0.body_ipos[i].tolist(), m0.body_iquat[i].tolist(), m0.body_inertia[i].tolist()
    for g in list(spec.geoms):
        if not g.name.endswith("_collision"):
            spec.delete(g)
    for me in list(spec.meshes):
        spec.delete(me)
    for g in spec.geoms:
        if g.name.endswith("_collision"):
            foot = re.fullmatch(r"(left|right)_foot[1-7]_collision", g.name) is not None
            g.contype, g.conaffinity = 1, 1
            g.condim = 3 if foot else 1
            if foot:
                g.friction = [.6, .005, .0001]
        else:
            g.contype, g.conaffinity = 0, 0
    spec.worldbody.add_geom(name="floor", type=mj.mjtGeom.mjGEOM_PLANE, size=[0, 0, .05], contype=1, conaffinity=1,
                            condim=3)
    for j in spec.joints:
        if j.type == mj.mjtJoint.mjJNT_HINGE:
            j.armature = .01
            a = spec.add_actuator(name=j.name+"_act", target=j.name, trntype=mj.mjtTrn.mjTRN_JOINT)
            a.set_to_position(kp=80., kv=3.)
            a.ctrllimited = True
            a.ctrlrange = list(j.range) if j.limited else [-1., 1.]
            a.forcelimited = True
            a.forcerange = [-60., 60.]
    m = spec.compile()
    qpos = m.qpos0.copy()
    qpos[2] = .8
    spec.add_key(name="stand", qpos=qpos.tolist(), ctrl=[0.]*m.nu)
    spec.compile()
    out.parent.mkdir(parents=True, exist_ok=True)
    xml = spec.to_xml()
    out.write_text(xml)
    m2 = mj.MjModel.from_xml_path(str(out))
    print("G1_TEST_SCENE", out, "nv", m2.nv, "nu", m2.nu, "ngeom", m2.ngeom)


if __name__ == "__main__":
    main()
