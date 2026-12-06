"""Full mujoco_warp-style step (NumPy reference): smooth dynamics, primitive collisions, constraints, Newton solver,
Euler / implicitfast integration, warm start carried between steps.

  eng = Engine(mjm); state = eng.reset(qpos, qvel); state = eng.step(state, ctrl)
"""
import numpy as np

from . import mjm_collision as C
from . import mjm_smooth as S
from . import mjm_solver as V


class Engine:
    def __init__(self, mjm):
        self.sm, self.cm, self.vm = S.Model(mjm), C.CollisionModel(mjm), V.ConstraintModel(mjm)

    def reset(self, qpos, qvel):
        return dict(qpos=np.array(qpos, np.float64), qvel=np.array(qvel, np.float64),
                    qacc_warmstart=np.zeros_like(qvel, dtype=np.float64))

    def forward(self, state, ctrl):
        qpos, qvel = state["qpos"], state["qvel"]
        fwd = S.forward_smooth(np, self.sm, qpos, qvel, ctrl)
        contacts = C.collide(self.cm, fwd, qpos.shape[0])
        efc = V.make_constraint(self.vm, fwd, qpos, qvel, contacts)
        qacc, force, qfrc_c, niter = V.solve(self.vm, fwd["M"], fwd["qfrc_smooth"], fwd["qacc_smooth"],
                                             state["qacc_warmstart"], efc)
        fwd.update(contacts=contacts, efc=efc, qacc=qacc, efc_force=force, qfrc_constraint=qfrc_c, niter=niter)
        return fwd

    def step(self, state, ctrl):
        """mujoco_warp forward.step: the integrators solve with right-hand side efc.Ma = M @ qacc (the solver's
        acceleration), not qfrc_smooth + qfrc_constraint as MuJoCo C does; the two differ when the solver stops before
        convergence (mjlab runs 10 iterations)."""
        fwd = self.forward(state, ctrl)
        Ma = np.einsum("wij,wj->wi", fwd["M"], fwd["qacc"])
        qpos, qvel, _ = S.step(np, self.sm, state["qpos"], state["qvel"], ctrl,
                               qfrc_constraint=Ma-fwd["qfrc_smooth"], fwd=fwd)
        return dict(qpos=qpos, qvel=qvel, qacc_warmstart=fwd["qacc"]), fwd
