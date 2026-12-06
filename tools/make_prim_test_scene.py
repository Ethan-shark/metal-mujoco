"""Synthetic primitive scene + explicit states covering every collision kind the batched engine supports, for the
contact kernel gate (G1 flat only produces plane-capsule and non-parallel capsule-capsule contacts):
plane-sphere, plane-capsule, sphere-sphere, sphere-capsule, capsule-capsule (general and exactly parallel), condim 1
and 3, geom margin/gap > 0 (contacts that create no live rows), wide solimp (impedance transition region),
a hinge with frictionloss and a limit (both sides); a slide joint (limited, damped) carrying a hinge, driven by a
position actuator with ctrl and force clamps (no collisions: smooth-dynamics coverage).

  python make_prim_test_scene.py OUT_DIR    -> OUT_DIR/prim.xml, OUT_DIR/prim_states.npz (qpos, qvel, ctrl)
"""
from pathlib import Path
import sys

import numpy as np

XML = """<mujoco model="prim">
  <option timestep="0.005" integrator="implicitfast"/>
  <worldbody>
    <geom name="floor" type="plane" size="0 0 1" condim="3"/>
    <body name="s1" pos="0 0 0.5"><freejoint/><geom type="sphere" size="0.1" condim="3" solimp="0.9 0.95 0.05 0.5 2"/></body>
    <body name="s2" pos="0.5 0 0.5"><freejoint/><geom type="sphere" size="0.08" condim="1" margin="0.02" gap="0.01"/></body>
    <body name="c1" pos="0 0.5 0.5"><freejoint/><geom type="capsule" size="0.05 0.2" condim="3"/></body>
    <body name="c2" pos="0.5 0.5 0.5"><freejoint/><geom type="capsule" size="0.05 0.2" condim="3" margin="0.02" gap="0.01"/></body>
    <body name="arm" pos="0 0 0.25">
      <joint name="h" type="hinge" axis="0 1 0" range="-0.5 0.5" limited="true" frictionloss="0.3" solimplimit="0.9 0.95 0.3 0.5 2"/>
      <geom type="capsule" fromto="0 0 0 0.3 0 0.05" size="0.04" condim="3"/>
    </body>
    <body name="slider" pos="2 0 3" quat="0.9 0.1 0.3 0.2">
      <joint name="s" type="slide" axis="1 0.5 0" range="-0.2 0.2" limited="true" damping="0.5"/>
      <geom type="sphere" size="0.05" pos="0.1 0 0" contype="0" conaffinity="0"/>
      <body name="tip" pos="0.2 0 0"><joint name="h2" type="hinge" axis="0 0 1" damping="0.1"/>
        <geom type="capsule" size="0.02 0.05" contype="0" conaffinity="0"/></body>
    </body>
  </worldbody>
  <actuator><motor joint="h" gear="1"/>
    <position joint="s" kp="50" kv="2" ctrlrange="-0.15 0.15" ctrllimited="true" forcerange="-5 5" forcelimited="true" gear="1.5"/>
  </actuator>
</mujoco>
"""


def quat(rng):
    q = rng.normal(size=4)
    return q/np.linalg.norm(q)


def states(mjm, W=64, seed=0):
    rng = np.random.default_rng(seed)
    qpos = np.zeros((W, mjm.nq))
    for w in range(W):
        for b in range(4):                          # free bodies s1, s2, c1, c2 crowded near the arm and floor
            qpos[w, 7*b:7*b+3] = rng.uniform([-.2, -.2, .02], [.3, .2, .3])
            qpos[w, 7*b+3:7*b+7] = quat(rng)
        qpos[w, 28] = rng.uniform(-.8, .8)          # hinge, past both limits in some worlds
        qpos[w, 29] = rng.uniform(-.3, .3)          # slider, past its limits in some worlds
        qpos[w, 30] = rng.uniform(-3, 3)            # tip hinge
        if w % 4 == 3:                              # c1, c2 exactly parallel and overlapping
            q = quat(rng)
            p = rng.uniform([-.1, -.1, .1], [.1, .1, .2])
            R = np.zeros(9)
            import mujoco as mj
            mj.mju_quat2Mat(R, q)
            ax, side = R.reshape(3, 3)[:, 2], R.reshape(3, 3)[:, 0]
            qpos[w, 14:17], qpos[w, 17:21] = p, q
            qpos[w, 21:24], qpos[w, 24:28] = p+side*.07+ax*rng.uniform(-.15, .15), q
    qvel = rng.normal(0, .5, (W, mjm.nv))
    ctrl = rng.uniform(-1, 1, (W, mjm.nu))*np.array([1., .4])    # position target beyond ctrlrange in some worlds
    return qpos, qvel, ctrl


def main():
    import mujoco as mj
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    (out/"prim.xml").write_text(XML)
    # same scene with the Euler integrator (implicit damping branch, mujoco_warp euler semantics)
    (out/"prim_euler.xml").write_text(XML.replace('integrator="implicitfast"', 'integrator="Euler"'))
    mjm = mj.MjModel.from_xml_path(str(out/"prim.xml"))
    qpos, qvel, ctrl = states(mjm)
    np.savez(out/"prim_states.npz", qpos=qpos, qvel=qvel, ctrl=ctrl)
    print("PRIM_SCENE", out/"prim.xml", "nq", mjm.nq, "nv", mjm.nv, "worlds", len(qpos))


if __name__ == "__main__":
    main()
