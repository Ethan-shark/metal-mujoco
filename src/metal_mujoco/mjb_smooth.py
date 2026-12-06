"""Backend-agnostic smooth dynamics (same algorithm as mjm_smooth, validated against it) for mjb_xp (NumPy or MLX).

All model data are device copies; Python loops run over bodies / dofs (static structure), every operation is
vectorised over worlds. Dense SPD solves use xp.chol_solve.
"""
import numpy as np

from . import mjm_smooth as S

FREE, SLIDE, HINGE = S.FREE, S.SLIDE, S.HINGE


class DeviceModel:
    def __init__(self, mjm, xp):
        r = S.Model(mjm)
        self.r, self.xp = r, xp
        f, i = xp.asarray, xp.iarray
        self.nq, self.nv, self.nu, self.nbody, self.njnt = r.nq, r.nv, r.nu, r.nbody, r.njnt
        self.timestep = r.timestep
        self.body_pos, self.body_quat = [f(v) for v in r.body_pos], [f(v) for v in r.body_quat]
        self.jnt_axis, self.jnt_pos = [f(v) for v in r.jnt_axis], [f(v) for v in r.jnt_pos]
        self.body_ipos, self.body_imat = f(r.body_ipos), f(S.quat2mat(np, r.body_iquat))
        self.body_mass, self.body_inertia = f(r.body_mass), f(r.body_inertia)
        self.rootid = i(r.rootid)
        self.dof_bodyid = i(r.dof_bodyid)
        self.anc = [i(a) for a in r.dof_anc]
        self.dof_armature, self.dof_damping = f(r.dof_armature), f(r.dof_damping)
        self.act_dof, self.act_qadr = i(r.act_dof), i(r.act_qadr)
        self.act_gear = f(r.act_gear)
        self.gaintype, self.biastype = i(r.act_gaintype), i(r.act_biastype)
        self.gainprm, self.biasprm = f(r.gainprm), f(r.biasprm)
        self.ctrllimited, self.ctrlrange = xp.asarray(r.ctrllimited, dtype=bool_(xp)), f(r.ctrlrange)
        self.forcelimited, self.forcerange = xp.asarray(r.forcelimited, dtype=bool_(xp)), f(r.forcerange)
        # actuator -> dof scatter as a dense (nu, nv) gear matrix (joint transmission)
        G = np.zeros((r.nu, r.nv))
        for a in range(r.nu):
            G[a, r.act_dof[a]] = r.act_gear[a]
        self.G = f(G)
        self.unit_quat = f(np.array([1., 0., 0., 0.]))
        self.eye3 = f(np.eye(3))
        self.eye_nv = f(np.eye(r.nv))
        # implicitfast qDeriv diagonal: affine-bias kv * gear^2 (masked per world when the force is clamped)
        kv = np.where(r.act_biastype == 1, r.biasprm[:, 2], 0.) if r.nu else np.zeros(0)
        if r.nu and np.any((r.act_gaintype == 1) & (r.gainprm[:, 2] != 0)):
            raise NotImplementedError("affine gain velocity derivative")
        self.kv_g2 = f(kv*r.act_gear**2) if r.nu else f(np.zeros(0))
        self.Gpat = f((G != 0).astype(np.float64))


def bool_(xp):
    return np.bool_ if xp.name == "numpy" else xp.m.bool_


def _bcast(xp, v, W):
    return xp.zeros((W,)+tuple(v.shape))+v


def kinematics(xp, d, qpos):
    r = d.r
    W = qpos.shape[0]
    xpos = [xp.zeros((W, 3))]
    xquat = [_bcast(xp, d.unit_quat, W)]
    xanchor, xaxis = [None]*r.njnt, [None]*r.njnt
    for b in range(1, r.nbody):
        ja, jn = int(r.body_jntadr[b]), int(r.body_jntnum[b])
        if jn == 1 and r.jnt_type[ja] == FREE:
            qa = int(r.jnt_qposadr[ja])
            p = qpos[:, qa:qa+3]
            q = _qnorm(xp, d, qpos[:, qa+3:qa+7])
            xanchor[ja], xaxis[ja] = p, _bcast(xp, d.jnt_axis[ja], W)
        else:
            pid = int(r.parent[b])
            if pid:
                p = xpos[pid]+_rot(xp, _bcast(xp, d.body_pos[b], W), xquat[pid])
                q = S.quat_mul(xp, xquat[pid], _bcast(xp, d.body_quat[b], W))
            else:
                p, q = _bcast(xp, d.body_pos[b], W), _bcast(xp, d.body_quat[b], W)
            for j in range(ja, ja+jn):
                qa = int(r.jnt_qposadr[j])
                ax = _rot(xp, _bcast(xp, d.jnt_axis[j], W), q)
                anc = _rot(xp, _bcast(xp, d.jnt_pos[j], W), q)+p
                if r.jnt_type[j] == SLIDE:
                    p = p+ax*(qpos[:, qa]-float(r.qpos0[qa]))[:, None]
                elif r.jnt_type[j] == HINGE:
                    ang = qpos[:, qa]-float(r.qpos0[qa])
                    qloc = S.axis_angle_quat(xp, _bcast(xp, d.jnt_axis[j], W), ang)
                    q = S.quat_mul(xp, q, qloc)
                    p = anc-_rot(xp, _bcast(xp, d.jnt_pos[j], W), q)
                else:
                    raise NotImplementedError("joint type")
                xanchor[j], xaxis[j] = anc, ax
            q = _qnorm(xp, d, q)
        xpos.append(p)
        xquat.append(q)
    xpos, xquat = xp.stack(xpos, 1), xp.stack(xquat, 1)
    xmat = S.quat2mat(xp, xquat)
    xipos = xpos+xp.matmul(xmat, d.body_ipos[None, :, :, None])[..., 0]
    ximat = xp.matmul(xmat, d.body_imat[None])
    world = xp.arange(r.nbody)[None, :, None] == 0
    xipos = xp.where(world, 0., xipos)
    ximat = xp.where(world[..., None], d.eye3, ximat)
    return dict(xpos=xpos, xquat=xquat, xmat=xmat, xipos=xipos, ximat=ximat,
                xanchor=xp.stack(xanchor, 1), xaxis=xp.stack(xaxis, 1))


def _rot(xp, v, q):
    return xp.matmul(S.quat2mat(xp, q), v[..., None])[..., 0]


def _qnorm(xp, d, q):
    n = xp.sqrt(xp.sum(q*q, -1, keepdims=True))
    small = n < S.MINVAL
    return xp.where(small, d.unit_quat, q/xp.where(small, 1., n))


def com_pos(xp, d, k):
    r = d.r
    W = k["xpos"].shape[0]
    moment = k["xipos"]*d.body_mass[None, :, None]
    acc = [moment[:, b] for b in range(r.nbody)]
    for b in range(r.nbody-1, 0, -1):
        acc[int(r.parent[b])] = acc[int(r.parent[b])]+acc[b]
    st = r.body_subtreemass
    com = xp.stack([acc[b]/float(st[b]) if st[b] >= S.MINVAL else k["xipos"][:, b] for b in range(r.nbody)], 1)
    croot = com[:, d.rootid]
    cinert = _inert_com(xp, d.body_inertia[None], k["ximat"], k["xipos"]-croot, d.body_mass[None])
    cinert = xp.where((xp.arange(r.nbody) == 0)[None, :, None], 0., cinert)
    rows = [None]*r.nv
    for j in range(r.njnt):
        b = int(np.flatnonzero((r.body_jntadr <= j) & (j < r.body_jntadr+r.body_jntnum))[0])
        da = int(r.jnt_dofadr[j])
        off = com[:, int(r.rootid[b])]-k["xanchor"][:, j]
        if r.jnt_type[j] == FREE:
            for c in range(3):
                e = np.zeros(6)
                e[3+c] = 1.
                rows[da+c] = _bcast(xp, xp.asarray(e), W)
            for c in range(3):
                axis = k["xmat"][:, b, :, c]
                rows[da+3+c] = xp.concatenate((axis, S.cross(xp, axis, off)), -1)
        elif r.jnt_type[j] == SLIDE:
            rows[da] = xp.concatenate((xp.zeros((W, 3)), k["xaxis"][:, j]), -1)
        else:
            ax = k["xaxis"][:, j]
            rows[da] = xp.concatenate((ax, S.cross(xp, ax, off)), -1)
    return dict(subtree_com=com, cinert=cinert, cdof=xp.stack(rows, 1))


def _inert_com(xp, inert, mat, dif, mass):
    rot = xp.matmul(mat*inert[..., None, :], xp.swapaxes(mat, -1, -2))
    dx, dy, dz = dif[..., 0], dif[..., 1], dif[..., 2]
    m = mass+0.*dx
    return xp.stack((rot[..., 0, 0]+m*(dy*dy+dz*dz), rot[..., 1, 1]+m*(dx*dx+dz*dz), rot[..., 2, 2]+m*(dx*dx+dy*dy),
                     rot[..., 0, 1]-m*dx*dy, rot[..., 0, 2]-m*dx*dz, rot[..., 1, 2]-m*dy*dz,
                     m*dx, m*dy, m*dz, m), -1)


def crb(xp, d, cinert, cdof):
    r = d.r
    c = [cinert[:, b] for b in range(r.nbody)]
    for b in range(r.nbody-1, 0, -1):
        p = int(r.parent[b])
        if p > 0:
            c[p] = c[p]+c[b]
    nv = r.nv
    cols = []
    for i in range(nv):
        buf = S.mul_inert_vec(xp, c[int(r.dof_bodyid[i])], cdof[:, i])
        anc = r.dof_anc[i]
        vals = xp.sum(cdof[:, d.anc[i]]*buf[:, None, :], -1)          # (W, len(anc)) = M[i, anc]
        row = np.zeros((len(anc), nv))
        row[np.arange(len(anc)), anc] = 1.
        cols.append(xp.matmul(vals[:, None, :], xp.asarray(row)[None])[:, 0])   # scatter M[i, anc] into (W, nv)
    lower = xp.stack(cols, 1)                                             # (W, nv, nv): row i has entries j <= i
    M = lower+xp.swapaxes(lower, 1, 2)-lower*d.eye_nv
    return M+d.eye_nv*d.dof_armature


def com_vel(xp, d, cdof, qvel):
    r = d.r
    W = qvel.shape[0]
    cvel = [xp.zeros((W, 6))]
    cdd = [None]*r.nv
    for b in range(1, r.nbody):
        v = cvel[int(r.parent[b])]
        da, dn = int(r.body_dofadr[b]), int(r.body_dofnum[b])
        j = 0
        while j < dn:
            dd = da+j
            if r.jnt_type[r.dof_jntid[dd]] == FREE:
                v = v+xp.sum(qvel[:, dd:dd+3, None]*cdof[:, dd:dd+3], 1)
                for c in range(3):
                    cdd[dd+c] = xp.zeros((W, 6))
                for c in range(3):
                    cdd[dd+3+c] = S.cross_motion(xp, v, cdof[:, dd+3+c])
                v = v+xp.sum(qvel[:, dd+3:dd+6, None]*cdof[:, dd+3:dd+6], 1)
                j += 6
            else:
                cdd[dd] = S.cross_motion(xp, v, cdof[:, dd])
                v = v+qvel[:, dd:dd+1]*cdof[:, dd]
                j += 1
        cvel.append(v)
    return xp.stack(cvel, 1), xp.stack(cdd, 1)


def rne(xp, d, cinert, cvel, cdof, cdofdot, qvel):
    r = d.r
    W = qvel.shape[0]
    g = np.zeros(6)
    if not r.dsbl["mjDSBL_GRAVITY"]:
        g[3:] = -r.gravity
    cacc, cfrc = [_bcast(xp, xp.asarray(g), W)], [xp.zeros((W, 6))]
    for b in range(1, r.nbody):
        da, dn = int(r.body_dofadr[b]), int(r.body_dofnum[b])
        a = cacc[int(r.parent[b])]
        if dn:
            a = a+xp.sum(qvel[:, da:da+dn, None]*cdofdot[:, da:da+dn], 1)
        cacc.append(a)
        ci = cinert[:, b]
        cfrc.append(S.mul_inert_vec(xp, ci, a)+S.cross_force(xp, cvel[:, b], S.mul_inert_vec(xp, ci, cvel[:, b])))
    cfrc[0] = xp.zeros((W, 6))
    for b in range(r.nbody-1, 0, -1):
        p = int(r.parent[b])
        if p:
            cfrc[p] = cfrc[p]+cfrc[b]
    cfrc = xp.stack(cfrc, 1)
    return xp.sum(cdof*cfrc[:, d.dof_bodyid], -1)


def actuation(xp, d, qpos, qvel, ctrl):
    r = d.r
    W = qpos.shape[0]
    if not r.nu or r.dsbl["mjDSBL_ACTUATION"]:
        return xp.zeros((W, r.nv)), xp.zeros((W, r.nu))
    u = ctrl
    if not r.dsbl["mjDSBL_CLAMPCTRL"]:
        u = xp.where(d.ctrllimited, xp.clip(u, d.ctrlrange[:, 0], d.ctrlrange[:, 1]), u)
    length = d.act_gear*qpos[:, d.act_qadr]
    vel = d.act_gear*qvel[:, d.act_dof]
    gp, bp = d.gainprm, d.biasprm
    gain = xp.where(d.gaintype == 0, gp[:, 0], gp[:, 0]+gp[:, 1]*length+gp[:, 2]*vel)
    bias = xp.where(d.biastype == 0, 0., bp[:, 0]+bp[:, 1]*length+bp[:, 2]*vel)
    force = gain*u+bias
    force = xp.where(d.forcelimited, xp.clip(force, d.forcerange[:, 0], d.forcerange[:, 1]), force)
    qfrc = xp.matmul(force[:, None, :], d.G[None])[:, 0]
    if np.any(r.jnt_actfrclimited):
        raise NotImplementedError("joint-level actuator force limits")
    return qfrc, force


def passive(xp, d, qpos, qvel):
    r = d.r
    qfrc = xp.zeros(qvel.shape)
    if np.any(r.jnt_stiffness != 0) and not r.dsbl["mjDSBL_SPRING"]:
        raise NotImplementedError("joint stiffness")
    if not r.dsbl["mjDSBL_DAMPER"]:
        qfrc = qfrc-d.dof_damping*qvel
    return qfrc


def qderiv_diag(xp, d, force):
    r = d.r
    W = force.shape[0]
    D = xp.zeros((W, r.nv))
    if r.nu and not r.dsbl["mjDSBL_ACTUATION"]:
        ok = xp.where(d.forcelimited, (force > d.forcerange[:, 0]) & (force < d.forcerange[:, 1]), True)
        D = D+xp.matmul(xp.where(ok, d.kv_g2, 0.)[:, None, :], d.Gpat[None])[:, 0]
    if not r.dsbl["mjDSBL_DAMPER"]:
        D = D-d.dof_damping
    return D


def forward_smooth(xp, d, qpos, qvel, ctrl):
    k = kinematics(xp, d, qpos)
    k.update(com_pos(xp, d, k))
    M = crb(xp, d, k["cinert"], k["cdof"])
    cvel, cdofdot = com_vel(xp, d, k["cdof"], qvel)
    bias = rne(xp, d, k["cinert"], cvel, k["cdof"], cdofdot, qvel)
    pas = passive(xp, d, qpos, qvel)
    act, force = actuation(xp, d, qpos, qvel, ctrl)
    smooth = pas-bias+act
    k.update(M=M, cvel=cvel, cdof_dot=cdofdot, qfrc_bias=bias, qfrc_passive=pas, qfrc_actuator=act,
             actuator_force=force, qfrc_smooth=smooth, qacc_smooth=xp.chol_solve(M, smooth))
    return k


def mv_ref(xp, A, v):
    """A (W, n, n) @ v (W, n), as the engine computes the integrator right-hand side (mjb_solver.mv_)."""
    return xp.matmul(A, v[..., None])[..., 0]


def integrate(xp, d, qpos, qvel, fwd, rhs):
    """mujoco_warp implicit / euler with right-hand side rhs (= M @ qacc of the solver), then integratePos."""
    r = d.r
    h = r.timestep
    if r.integrator == 3:
        H = fwd["M"]-h*(d.eye_nv*qderiv_diag(xp, d, fwd["actuator_force"])[:, None, :])
    elif r.euler_damp:
        H = fwd["M"]+h*(d.eye_nv*d.dof_damping)
    else:
        H = fwd["M"]
    qacc = xp.chol_solve(H, rhs)
    v = qvel+h*qacc
    cols = []
    for j in range(r.njnt):
        qa, da = int(r.jnt_qposadr[j]), int(r.jnt_dofadr[j])
        if r.jnt_type[j] == FREE:
            cols.append(qpos[:, qa:qa+3]+h*v[:, da:da+3])
            w = v[:, da+3:da+6]
            n = xp.sqrt(xp.sum(w*w, -1))
            small = n < S.MINVAL
            ax = w/xp.where(small, 1., n)[:, None]
            ang = h*xp.where(small, 0., n)
            qrot = S.axis_angle_quat(xp, ax, ang)
            qrot = xp.where((ang == 0)[:, None], d.unit_quat, qrot)
            cols.append(S.quat_mul(xp, _qnorm(xp, d, qpos[:, qa+3:qa+7]), qrot))
        else:
            cols.append(qpos[:, qa:qa+1]+h*v[:, da:da+1])
    return xp.concatenate(cols, 1), v


class FusedSmooth:
    """forward_smooth in one kernel (mjb_kernels.SMOOTH_SOURCE): Metal on MLX, the same text as C++ on NumPy."""

    def __init__(self, d):
        from . import mjb_kernels as K
        r, x = d.r, d.xp
        self.d, self.K = d, K
        if np.any(r.jnt_stiffness != 0) and not r.dsbl["mjDSBL_SPRING"]:
            raise NotImplementedError("joint stiffness")
        if r.nu and np.any(r.jnt_actfrclimited):
            raise NotImplementedError("joint-level actuator force limits")
        jbody = np.zeros(r.njnt, np.int64)
        for b in range(r.nbody):
            jbody[r.body_jntadr[b]:r.body_jntadr[b]+r.body_jntnum[b]] = b
        anc_ptr = np.cumsum([0]+[len(a) for a in r.dof_anc])
        anc_idx = np.concatenate(r.dof_anc) if r.nv else np.zeros(0)
        nu = r.nu
        z = lambda *sh: np.zeros(sh)  # noqa: E731
        ints = [r.parent, r.body_jntadr, r.body_jntnum, r.body_dofadr, r.body_dofnum, r.rootid, r.jnt_type, r.jnt_qposadr,
                r.jnt_dofadr, jbody, r.dof_bodyid, r.dof_jntid, anc_ptr, anc_idx,
                r.act_dof if nu else z(0), r.act_qadr if nu else z(0), r.act_gaintype if nu else z(0),
                r.act_biastype if nu else z(0), r.ctrllimited.astype(np.int64) if nu else z(0),
                r.forcelimited.astype(np.int64) if nu else z(0)]
        flts = [r.body_pos, r.body_quat, r.body_ipos, S.quat2mat(np, np.asarray(r.body_iquat, np.float64)).reshape(-1, 9),
                r.body_mass, r.body_inertia, r.body_subtreemass, r.jnt_pos, r.jnt_axis, r.qpos0, r.dof_armature,
                r.dof_damping, r.act_gear if nu else z(0), r.gainprm if nu else z(0), r.biasprm if nu else z(0),
                r.ctrlrange if nu else z(0), r.forcerange if nu else z(0), r.gravity]
        head = [r.nbody, r.njnt, r.nv, r.nq, nu, int(not r.dsbl["mjDSBL_GRAVITY"]),
                int(bool(nu) and not r.dsbl["mjDSBL_ACTUATION"]), int(not r.dsbl["mjDSBL_CLAMPCTRL"]),
                int(not r.dsbl["mjDSBL_DAMPER"])]
        assert len(ints) == len(K.SMOOTH_INT_TABLES) and len(flts) == len(K.SMOOTH_FLT_TABLES)
        sint, sflt = K.pack_tables(K.SMOOTH_SINT_HEADER, head, ints, flts, 16, 40)
        self.sint = x.asarray(sint, dtype=x.idtype if x.name == "numpy" else x.m.int32)
        self.sflt = x.asarray(sflt)
        self.set_dr(None)

    def set_dr(self, dr):
        """Per-world body_ipos (W, nbody, 3) from dr["body_ipos"]; missing -> the model's for every world."""
        r = self.d.r
        ip = np.asarray((dr or {}).get("body_ipos", np.asarray(r.body_ipos)[None]), np.float64)
        assert ip.shape[1:] == (r.nbody, 3)
        self.ipos = self.d.xp.asarray(ip)

    def __call__(self, qpos, qvel, ctrl):
        d, K, x = self.d, self.K, self.d.xp
        r = d.r
        W, nb, nj, nv, nu = qpos.shape[0], r.nbody, r.njnt, r.nv, r.nu
        nua = max(nu, 1)
        if not nu:
            ctrl = x.zeros((W, 1))
        sh = dict(xpos=(W, nb, 3), xquat=(W, nb, 4), xmat=(W, nb, 9), xipos=(W, nb, 3), ximat=(W, nb, 9),
                  xanchor=(W, nj, 3), xaxis=(W, nj, 3), subtree_com=(W, nb, 3), cinert=(W, nb, 10), cdof=(W, nv, 6),
                  M=(W, nv, nv), cvel=(W, nb, 6), cdof_dot=(W, nv, 6), qfrc_bias=(W, nv), qfrc_passive=(W, nv),
                  qfrc_actuator=(W, nv), actuator_force=(W, nua), qfrc_smooth=(W, nv), qacc_smooth=(W, nv),
                  crb=(W, nb, 10), cfrc=(W, nb, 12), chol=(W, nv, nv))
        o = K.run(x, "mjb_smooth", K.SMOOTH_SOURCE, K.SMOOTH_HEADER, K.SMOOTH_INPUTS, [qpos, qvel, ctrl, self.sint, self.sflt, self.ipos],
                  [(n, sh[n], "f") for n in K.SMOOTH_OUTPUTS], W)
        out = {n: o[n] for n in K.SMOOTH_OUTPUTS if n not in ("crb", "cfrc", "chol")}
        out["xmat"] = o["xmat"].reshape(W, nb, 3, 3)
        out["ximat"] = o["ximat"].reshape(W, nb, 3, 3)
        out["actuator_force"] = o["actuator_force"][:, :nu]
        return out


class FusedIntegrate:
    """integrate(..., rhs = M qacc) in one kernel (mjb_kernels.INTEGRATE_SOURCE). Call: qpos, qvel = fi(qpos, qvel,
    M, qacc, actuator_force)."""

    def __init__(self, d):
        from . import mjb_kernels as K
        r, x = d.r, d.xp
        self.d, self.K = d, K
        nu = r.nu
        mode = 0 if r.integrator == 3 else (1 if r.euler_damp else 2)
        if nu and np.any(r.act_gear == 0):
            raise NotImplementedError("zero actuator gear")
        z = np.zeros(0)
        kv = np.where(r.act_biastype == 1, r.biasprm[:, 2], 0.)*r.act_gear**2 if nu else z
        ints = [r.jnt_type, r.jnt_qposadr, r.jnt_dofadr, r.act_dof if nu else z,
                r.forcelimited.astype(np.int64) if nu else z]
        flts = [r.dof_damping, kv, r.forcerange if nu else z]
        head = [r.nq, r.nv, r.njnt, nu, mode, int(bool(nu) and not r.dsbl["mjDSBL_ACTUATION"]),
                int(not r.dsbl["mjDSBL_DAMPER"])]
        assert len(ints) == len(K.INTEGRATE_INT_TABLES) and len(flts) == len(K.INTEGRATE_FLT_TABLES)
        sint, sflt = K.pack_tables(K.INTEGRATE_SINT_HEADER, head, ints, flts, 16, 32, flt_head=[r.timestep])
        self.sint = x.asarray(sint, dtype=x.idtype if x.name == "numpy" else x.m.int32)
        self.sflt = x.asarray(sflt)

    def __call__(self, qpos, qvel, M, qacc, force):
        d, K, x = self.d, self.K, self.d.xp
        r = d.r
        W = qpos.shape[0]
        if not r.nu:
            force = x.zeros((W, 1))
        o = K.run(x, "mjb_integrate", K.INTEGRATE_SOURCE, K.INTEGRATE_HEADER, K.INTEGRATE_INPUTS,
                  [qpos, qvel, M, qacc, force, self.sint, self.sflt],
                  [("qpos_out", (W, r.nq), "f"), ("qvel_out", (W, r.nv), "f"), ("H", (W, r.nv, r.nv), "f"),
                   ("tmp", (W, 2, r.nv), "f")], W)
        return o["qpos_out"], o["qvel_out"]
