"""Batched engine step (mujoco_warp 3.8.1 semantics) on any mjb_xp backend: the GPU path when xp is MLX.

  xp = mjb_xp.XP("mlx"); eng = Engine(mjm, xp, nconmax=64)
  st = eng.reset(qpos, qvel); st, info = eng.step(st, ctrl)
"""
from . import mjb_collision as BC
from . import mjb_smooth as BS
from . import mjb_solver as BV


class Engine:
    def __init__(self, mjm, xp, nconmax=64, sync_done=True, fused_solver=None, fused_constraint=None,
                 fused_smooth=None, simd_solver=None):
        self.xp = xp
        self.d = BS.DeviceModel(mjm, xp)
        self.col = BC.BatchedCollision(mjm, xp, nconmax=nconmax)
        self.con = BV.BatchedConstraint(mjm, xp, self.col)
        self.sync_done = sync_done
        self.fused_solver = (xp.name == "mlx") if fused_solver is None else fused_solver
        # SIMD-group solver on Metal; on NumPy (kshim) the serial kernel is the same solve and much faster to emulate
        self.simd_solver = (xp.name == "mlx") if simd_solver is None else simd_solver
        # fused kernels run as Metal on MLX and as the same text compiled to C++ (kshim) on NumPy
        self.fused_constraint = (xp.name == "mlx") if fused_constraint is None else fused_constraint
        self.fc = BV.FusedConstraint(self.con) if self.fused_constraint else None
        self.fused_smooth = (xp.name == "mlx") if fused_smooth is None else fused_smooth
        self.fs = BS.FusedSmooth(self.d) if self.fused_smooth else None
        self.fi = BS.FusedIntegrate(self.d) if self.fused_smooth else None

    def set_dr(self, dr):
        """Per-world model fields (geom_friction, body_invweight0, dof_invweight0, body_ipos), fused kernels only."""
        if self.fc is None or self.fs is None:
            raise NotImplementedError("per-world model fields need the fused smooth and constraint kernels")
        self.fc.set_dr(dr)
        self.fs.set_dr(dr)

    def reset(self, qpos, qvel):
        x = self.xp
        q, v = x.asarray(qpos), x.asarray(qvel)
        return dict(qpos=q, qvel=v, qacc_warmstart=x.zeros(tuple(v.shape)))

    def forward(self, st, ctrl):
        """mj_forward: smooth dynamics, contacts + constraint rows, Newton solve (no integration; the warm start is
        read, not updated). Returns qacc, efc force per row, the contact outputs (fused path) and the smooth dict."""
        x = self.xp
        ctrl = x.asarray(ctrl)
        if self.fs is not None:
            fwd = self.fs(st["qpos"], st["qvel"], ctrl)
        else:
            fwd = BS.forward_smooth(x, self.d, st["qpos"], st["qvel"], ctrl)
        con = None
        if self.fc is not None:
            efc, con = self.fc(st["qpos"], st["qvel"], fwd)
            ncon, overflow = con["cnt"][:, 0], con["cnt"][:, 1]
        else:
            c = self.col(fwd["xpos"], fwd["xmat"])
            efc = self.con.make(st["qpos"], st["qvel"], fwd["cdof"], fwd["subtree_com"], c)
            ncon, overflow = c["nact"], c["overflow"]
        if self.fused_solver:
            qacc, force, qfrc_c, niter = BV.solve_fused(self.con, fwd["M"], fwd["qfrc_smooth"], fwd["qacc_smooth"],
                                                        st["qacc_warmstart"], efc, simd=self.simd_solver)
        else:
            qacc, force, qfrc_c, niter = BV.solve(self.con, fwd["M"], fwd["qfrc_smooth"], fwd["qacc_smooth"],
                                                  st["qacc_warmstart"], efc, sync_done=self.sync_done)
        return dict(qacc=qacc, force=force, qfrc_c=qfrc_c, niter=niter, ncon=ncon, overflow=overflow, fwd=fwd,
                    efc=efc, con=con)

    def step(self, st, ctrl):
        x = self.xp
        f = self.forward(st, ctrl)
        fwd, qacc = f["fwd"], f["qacc"]
        if self.fi is not None:
            qpos, qvel = self.fi(st["qpos"], st["qvel"], fwd["M"], qacc, fwd["actuator_force"])
        else:
            qpos, qvel = BS.integrate(x, self.d, st["qpos"], st["qvel"], fwd, BV.mv_(x, fwd["M"], qacc))
        return dict(qpos=qpos, qvel=qvel, qacc_warmstart=qacc), dict(niter=f["niter"], ncon=f["ncon"],
                                                                      overflow=f["overflow"], fwd=fwd, efc=f["efc"],
                                                                      force=f["force"], con=f["con"])
