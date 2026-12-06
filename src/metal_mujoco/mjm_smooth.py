"""Batched smooth dynamics of MuJoCo 3.10 (reference implementation over worlds, xp = NumPy now, MLX/Metal later).

Mirrors engine_core_smooth.c / engine_forward.c / engine_passive.c / engine_derivative.c of MuJoCo 3.10.0 for the
feature set the M0 inventory found in the target robots:
  joints free / hinge / slide (ball rejected for now), kinematic tree with any depth;
  actuators with joint transmission, dyntype none, gain fixed/affine, bias none/affine, ctrl and force clamping,
  joint-level actuator force limits, actuator-inherited armature and damping;
  passive joint damping (linear) and hinge/slide stiffness;
  Euler (with implicit damping) and implicitfast integration.
Constraints (contacts, limits, friction loss) come later; this module produces qfrc_smooth and integrates
qacc = (M - h*qDeriv)^-1 (qfrc_smooth + qfrc_constraint).

Arrays are world-first: qpos (W, nq), qvel (W, nv), cdof (W, nv, 6), cinert (W, nbody, 10), M (W, nv, nv).
The mass matrix is dense per world (MuJoCo stores the same values in its sparse layout).
"""
import numpy as np

MINVAL = 1e-15
FREE, BALL, SLIDE, HINGE = 0, 1, 2, 3


class Model:
    """Static model data taken from a mujoco.MjModel (validated against the supported feature set)."""

    def __init__(self, mjm, dtype=np.float64):
        import mujoco as mj
        self.dtype = dtype
        f = lambda x: np.asarray(x, dtype)  # noqa: E731
        i = lambda x: np.asarray(x, np.int64)  # noqa: E731
        self.nq, self.nv, self.nu, self.nbody, self.njnt = mjm.nq, mjm.nv, mjm.nu, mjm.nbody, mjm.njnt
        o = mjm.opt
        self.timestep = float(o.timestep)
        self.gravity = f(o.gravity)
        self.integrator = int(o.integrator)
        if self.integrator not in (mj.mjtIntegrator.mjINT_EULER, mj.mjtIntegrator.mjINT_IMPLICITFAST):
            raise NotImplementedError(f"integrator {mj.mjtIntegrator(self.integrator).name}")
        dis = int(o.disableflags)
        self.dsbl = {k: bool(dis & int(getattr(mj.mjtDisableBit, k))) for k in
                     ("mjDSBL_GRAVITY", "mjDSBL_DAMPER", "mjDSBL_SPRING", "mjDSBL_ACTUATION", "mjDSBL_CLAMPCTRL",
                      "mjDSBL_EULERDAMP", "mjDSBL_CONSTRAINT")}
        if o.density or o.viscosity:
            raise NotImplementedError("fluid forces")
        if int(o.enableflags):
            raise NotImplementedError(f"enable flags {int(o.enableflags)}")
        if mjm.ntendon or mjm.nflex or mjm.neq and not self.dsbl["mjDSBL_CONSTRAINT"]:
            pass
        if mjm.ntendon or mjm.nflex:
            raise NotImplementedError("tendons / flex")
        if np.any(mjm.body_mocapid >= 0):
            raise NotImplementedError("mocap bodies")
        if np.any(mjm.body_gravcomp != 0):
            raise NotImplementedError("gravity compensation")
        jt = mjm.jnt_type
        if np.any(jt == BALL):
            raise NotImplementedError("ball joints")
        # tree
        self.parent = i(mjm.body_parentid)
        self.rootid = i(mjm.body_rootid)
        self.body_jntadr, self.body_jntnum = i(mjm.body_jntadr), i(mjm.body_jntnum)
        self.body_dofadr, self.body_dofnum = i(mjm.body_dofadr), i(mjm.body_dofnum)
        self.body_pos, self.body_quat = f(mjm.body_pos), f(mjm.body_quat)
        self.body_ipos, self.body_iquat = f(mjm.body_ipos), f(mjm.body_iquat)
        self.body_mass, self.body_inertia = f(mjm.body_mass), f(mjm.body_inertia)
        self.body_subtreemass = f(mjm.body_subtreemass)
        self.jnt_type, self.jnt_qposadr, self.jnt_dofadr = i(jt), i(mjm.jnt_qposadr), i(mjm.jnt_dofadr)
        self.jnt_pos, self.jnt_axis = f(mjm.jnt_pos), f(mjm.jnt_axis)
        self.qpos0 = f(mjm.qpos0)
        self.dof_bodyid, self.dof_jntid, self.dof_parentid = i(mjm.dof_bodyid), i(mjm.dof_jntid), i(mjm.dof_parentid)
        # ancestors of each dof (including itself), for the dense CRB pass
        self.dof_anc = []
        for d in range(self.nv):
            a, j = [], d
            while j >= 0:
                a.append(j)
                j = int(mjm.dof_parentid[j])
            self.dof_anc.append(np.asarray(a))
        # actuators (joint transmission only) and actuator-inherited joint properties
        nu = self.nu
        if nu:
            if np.any(mjm.actuator_trntype != mj.mjtTrn.mjTRN_JOINT):
                raise NotImplementedError("non-joint actuator transmission")
            if np.any(mjm.actuator_dyntype != mj.mjtDyn.mjDYN_NONE):
                raise NotImplementedError("actuator dynamics")
            if np.any(~np.isin(mjm.actuator_gaintype, (mj.mjtGain.mjGAIN_FIXED, mj.mjtGain.mjGAIN_AFFINE))):
                raise NotImplementedError("actuator gain type")
            if np.any(~np.isin(mjm.actuator_biastype, (mj.mjtBias.mjBIAS_NONE, mj.mjtBias.mjBIAS_AFFINE))):
                raise NotImplementedError("actuator bias type")
            if np.any(mjm.actuator_delay != 0) if hasattr(mjm, "actuator_delay") else False:
                raise NotImplementedError("actuator delay")
        self.act_jnt = i(mjm.actuator_trnid[:, 0]) if nu else np.zeros(0, np.int64)
        self.act_dof = self.jnt_dofadr[self.act_jnt] if nu else np.zeros(0, np.int64)
        self.act_qadr = self.jnt_qposadr[self.act_jnt] if nu else np.zeros(0, np.int64)
        self.act_gear = f(mjm.actuator_gear[:, 0]) if nu else f(np.zeros(0))
        self.act_gaintype = i(mjm.actuator_gaintype)
        self.act_biastype = i(mjm.actuator_biastype)
        self.gainprm, self.biasprm = f(mjm.actuator_gainprm[:, :3]), f(mjm.actuator_biasprm[:, :3])
        self.ctrllimited = np.asarray(mjm.actuator_ctrllimited, bool)
        self.ctrlrange = f(mjm.actuator_ctrlrange)
        self.forcelimited = np.asarray(mjm.actuator_forcelimited, bool)
        self.forcerange = f(mjm.actuator_forcerange)
        self.jnt_actfrclimited = np.asarray(mjm.jnt_actfrclimited, bool)
        self.jnt_actfrcrange = f(mjm.jnt_actfrcrange)
        # dof armature and linear damping, including actuator contributions (mj_actuatorArmature/Damping)
        arm = np.array(mjm.dof_armature, np.float64)
        damp = np.array(mjm.dof_damping, np.float64)
        if np.any(mjm.dof_dampingpoly != 0) or np.any(mjm.jnt_stiffnesspoly != 0):
            raise NotImplementedError("polynomial damping / stiffness")
        act_damp = getattr(mjm, "actuator_damping", np.zeros(nu))
        act_arm = getattr(mjm, "actuator_armature", np.zeros(nu))
        if hasattr(mjm, "actuator_dampingpoly") and np.any(mjm.actuator_dampingpoly != 0):
            raise NotImplementedError("actuator polynomial damping")
        for d in range(self.nv):
            j = int(mjm.dof_jntid[d])
            aid = int(mjm.jnt_actuatorid[j]) if hasattr(mjm, "jnt_actuatorid") else -1
            acts = [aid] if aid >= 0 else ([k for k in range(nu) if mjm.actuator_trnid[k, 0] == j] if aid < -1 else [])
            for k in acts:
                g2 = float(mjm.actuator_gear[k, 0])**2
                arm[d] += float(act_arm[k])*g2
                damp[d] += float(act_damp[k])*g2
        self.dof_armature, self.dof_damping = f(arm), f(damp)
        # implicit damping in Euler: any damped dof or any actuated joint (mj_EulerSkip)
        has_act = (np.asarray(mjm.jnt_actuatorid) != -1) if hasattr(mjm, "jnt_actuatorid") else np.zeros(self.njnt, bool)
        self.euler_damp = (not self.dsbl["mjDSBL_EULERDAMP"] and not self.dsbl["mjDSBL_DAMPER"]
                           and bool(np.any(damp > 0) or np.any(has_act[mjm.dof_jntid])))
        self.jnt_stiffness = f(mjm.jnt_stiffness)
        self.qpos_spring = f(mjm.qpos_spring)
        if np.any((self.jnt_stiffness != 0) & ((jt == FREE) | (jt == BALL))):
            raise NotImplementedError("free/ball joint stiffness")


# --- small batched spatial helpers (MuJoCo conventions; quaternions w, x, y, z) ---------------------------------
def quat_mul(xp, a, b):
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return xp.stack((aw*bw-ax*bx-ay*by-az*bz, aw*bx+ax*bw+ay*bz-az*by,
                     aw*by-ax*bz+ay*bw+az*bx, aw*bz+ax*by-ay*bx+az*bw), -1)


def quat_normalize(xp, q):
    n = xp.sqrt(xp.sum(q*q, -1, keepdims=True))
    unit = xp.zeros_like(q)+xp.asarray(np.array([1., 0, 0, 0], q.dtype))
    return xp.where(n < MINVAL, unit, q/xp.where(n < MINVAL, 1., n))


def quat2mat(xp, q):
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    ww, xx, yy, zz = w*w, x*x, y*y, z*z
    return xp.stack((ww+xx-yy-zz, 2*(x*y-w*z), 2*(x*z+w*y),
                     2*(x*y+w*z), ww-xx+yy-zz, 2*(y*z-w*x),
                     2*(x*z-w*y), 2*(y*z+w*x), ww-xx-yy+zz), -1).reshape(q.shape[:-1]+(3, 3))


def rot_vec_quat(xp, v, q):
    return xp.einsum("...ij,...j->...i", quat2mat(xp, q), v)


def axis_angle_quat(xp, axis, angle):
    s, c = xp.sin(angle*.5), xp.cos(angle*.5)
    return xp.concatenate((c[..., None], axis*s[..., None]), -1)


def cross(xp, a, b):
    return xp.stack((a[..., 1]*b[..., 2]-a[..., 2]*b[..., 1], a[..., 2]*b[..., 0]-a[..., 0]*b[..., 2],
                     a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0]), -1)


def cross_motion(xp, vel, v):
    """mju_crossMotion: vel x v for motion vectors [ang; lin]."""
    w, u = vel[..., :3], vel[..., 3:]
    return xp.concatenate((cross(xp, w, v[..., :3]), cross(xp, w, v[..., 3:])+cross(xp, u, v[..., :3])), -1)


def cross_force(xp, vel, f):
    """mju_crossForce: vel x* f for force vectors [torque; force]."""
    w, u = vel[..., :3], vel[..., 3:]
    return xp.concatenate((cross(xp, w, f[..., :3])+cross(xp, u, f[..., 3:]), cross(xp, w, f[..., 3:])), -1)


def inert_com(xp, inert, mat, dif, mass):
    """mju_inertCom -> (..., 10): [Ixx Iyy Izz Ixy Ixz Iyz, m*dif, m]."""
    rot = xp.einsum("...ik,...k,...jk->...ij", mat, inert, mat)
    dx, dy, dz = dif[..., 0], dif[..., 1], dif[..., 2]
    m = mass
    return xp.stack((rot[..., 0, 0]+m*(dy*dy+dz*dz), rot[..., 1, 1]+m*(dx*dx+dz*dz), rot[..., 2, 2]+m*(dx*dx+dy*dy),
                     rot[..., 0, 1]-m*dx*dy, rot[..., 0, 2]-m*dx*dz, rot[..., 1, 2]-m*dy*dz,
                     m*dx, m*dy, m*dz, m+0*dx), -1)


def mul_inert_vec(xp, i, v):
    """mju_mulInertVec."""
    return xp.stack((i[..., 0]*v[..., 0]+i[..., 3]*v[..., 1]+i[..., 4]*v[..., 2]-i[..., 8]*v[..., 4]+i[..., 7]*v[..., 5],
                     i[..., 3]*v[..., 0]+i[..., 1]*v[..., 1]+i[..., 5]*v[..., 2]+i[..., 8]*v[..., 3]-i[..., 6]*v[..., 5],
                     i[..., 4]*v[..., 0]+i[..., 5]*v[..., 1]+i[..., 2]*v[..., 2]-i[..., 7]*v[..., 3]+i[..., 6]*v[..., 4],
                     i[..., 8]*v[..., 1]-i[..., 7]*v[..., 2]+i[..., 9]*v[..., 3],
                     i[..., 6]*v[..., 2]-i[..., 8]*v[..., 0]+i[..., 9]*v[..., 4],
                     i[..., 7]*v[..., 0]-i[..., 6]*v[..., 1]+i[..., 9]*v[..., 5]), -1)


# --- pipeline stages ---------------------------------------------------------------------------------------------
def kinematics(xp, m, qpos):
    """mj_kinematics1 + body inertial frames. Returns dict of (W, nbody, ...) and joint anchors/axes (W, njnt, 3)."""
    W = qpos.shape[0]
    dt = m.dtype
    xpos = [xp.zeros((W, 3), dt)]
    xquat = [xp.zeros((W, 4), dt)+xp.asarray(np.array([1., 0, 0, 0], dt))]
    xanchor, xaxis = [None]*m.njnt, [None]*m.njnt
    for b in range(1, m.nbody):
        ja, jn = int(m.body_jntadr[b]), int(m.body_jntnum[b])
        if jn == 1 and m.jnt_type[ja] == FREE:
            qa = int(m.jnt_qposadr[ja])
            p = qpos[:, qa:qa+3]
            q = quat_normalize(xp, qpos[:, qa+3:qa+7])
            xanchor[ja] = p
            xaxis[ja] = xp.zeros((W, 3), dt)+xp.asarray(m.jnt_axis[ja])
        else:
            pid = int(m.parent[b])
            bp, bq = xp.asarray(m.body_pos[b]), xp.asarray(m.body_quat[b])
            if pid:
                p = xpos[pid]+rot_vec_quat(xp, xp.zeros((W, 3), dt)+bp, xquat[pid])
                q = quat_mul(xp, xquat[pid], xp.zeros((W, 4), dt)+bq)
            else:
                p = xp.zeros((W, 3), dt)+bp
                q = xp.zeros((W, 4), dt)+bq
            for j in range(ja, ja+jn):
                qa = int(m.jnt_qposadr[j])
                ax = rot_vec_quat(xp, xp.zeros((W, 3), dt)+xp.asarray(m.jnt_axis[j]), q)
                anc = rot_vec_quat(xp, xp.zeros((W, 3), dt)+xp.asarray(m.jnt_pos[j]), q)+p
                if m.jnt_type[j] == SLIDE:
                    p = p+ax*(qpos[:, qa]-m.qpos0[qa])[:, None]
                elif m.jnt_type[j] == HINGE:
                    ang = qpos[:, qa]-m.qpos0[qa]
                    qloc = axis_angle_quat(xp, xp.zeros((W, 3), dt)+xp.asarray(m.jnt_axis[j]), ang)
                    q = quat_mul(xp, q, qloc)
                    p = anc-rot_vec_quat(xp, xp.zeros((W, 3), dt)+xp.asarray(m.jnt_pos[j]), q)
                else:
                    raise NotImplementedError(f"joint type {m.jnt_type[j]}")
                xanchor[j], xaxis[j] = anc, ax
            q = quat_normalize(xp, q)
        xpos.append(p)
        xquat.append(q)
    xpos, xquat = xp.stack(xpos, 1), xp.stack(xquat, 1)
    xmat = quat2mat(xp, xquat)
    xipos = xpos+xp.einsum("wbij,bj->wbi", xmat, xp.asarray(m.body_ipos))
    ximat = xp.einsum("wbij,bjk->wbik", xmat, xp.asarray(quat2mat(np, m.body_iquat)))
    xipos[:, 0], ximat[:, 0] = 0., xp.eye(3, dtype=dt)
    return dict(xpos=xpos, xquat=xquat, xmat=xmat, xipos=xipos, ximat=ximat,
                xanchor=xp.stack(xanchor, 1) if m.njnt else xp.zeros((W, 0, 3), dt),
                xaxis=xp.stack(xaxis, 1) if m.njnt else xp.zeros((W, 0, 3), dt))


def com_pos(xp, m, k):
    """mj_comPos: subtree_com (W, nbody, 3), cinert (W, nbody, 10), cdof (W, nv, 6)."""
    W = k["xpos"].shape[0]
    mass = xp.asarray(m.body_mass)
    moment = k["xipos"]*mass[None, :, None]
    acc = [moment[:, b] for b in range(m.nbody)]
    for b in range(m.nbody-1, 0, -1):
        acc[int(m.parent[b])] = acc[int(m.parent[b])]+acc[b]
    st = m.body_subtreemass
    com = xp.stack([acc[b]/st[b] if st[b] >= MINVAL else k["xipos"][:, b] for b in range(m.nbody)], 1)
    croot = com[:, m.rootid]
    cinert = inert_com(xp, xp.asarray(m.body_inertia)[None], k["ximat"], k["xipos"]-croot, mass[None])
    cinert[:, 0] = 0.
    cdof = xp.zeros((W, m.nv, 6), m.dtype)
    for j in range(m.njnt):
        b = int(np.flatnonzero((m.body_jntadr <= j) & (j < m.body_jntadr+m.body_jntnum))[0])
        da = int(m.jnt_dofadr[j])
        off = com[:, m.rootid[b]]-k["xanchor"][:, j]
        if m.jnt_type[j] == FREE:
            for c in range(3):
                cdof[:, da+c, 3+c] = 1.
            for c in range(3):
                axis = k["xmat"][:, b, :, c]
                cdof[:, da+3+c] = xp.concatenate((axis, cross(xp, axis, off)), -1)
        elif m.jnt_type[j] == SLIDE:
            cdof[:, da, 3:] = k["xaxis"][:, j]
        else:
            ax = k["xaxis"][:, j]
            cdof[:, da] = xp.concatenate((ax, cross(xp, ax, off)), -1)
    return dict(subtree_com=com, cinert=cinert, cdof=cdof)


def crb(xp, m, cinert, cdof):
    """mj_crb, dense: M (W, nv, nv) with armature on the diagonal."""
    c = [cinert[:, b] for b in range(m.nbody)]
    for b in range(m.nbody-1, 0, -1):
        p = int(m.parent[b])
        if p > 0:
            c[p] = c[p]+c[b]
    W = cinert.shape[0]
    M = xp.zeros((W, m.nv, m.nv), m.dtype)
    for i in range(m.nv):
        buf = mul_inert_vec(xp, c[int(m.dof_bodyid[i])], cdof[:, i])
        anc = m.dof_anc[i]
        vals = xp.einsum("wjk,wk->wj", cdof[:, anc], buf)
        M[:, i, anc] = vals
        M[:, anc, i] = vals
        M[:, i, i] = vals[:, 0]+m.dof_armature[i]
    return M


def com_vel(xp, m, cdof, qvel):
    """mj_comVel: cvel (W, nbody, 6), cdof_dot (W, nv, 6)."""
    W = qvel.shape[0]
    cvel = [xp.zeros((W, 6), m.dtype)]
    cdofdot = xp.zeros_like(cdof)
    for b in range(1, m.nbody):
        v = cvel[int(m.parent[b])]
        da, dn = int(m.body_dofadr[b]), int(m.body_dofnum[b])
        j = 0
        while j < dn:
            d = da+j
            if m.jnt_type[m.dof_jntid[d]] == FREE:
                v = v+xp.einsum("wk,wkc->wc", qvel[:, d:d+3], cdof[:, d:d+3])
                for c in range(3):
                    cdofdot[:, d+3+c] = cross_motion(xp, v, cdof[:, d+3+c])
                v = v+xp.einsum("wk,wkc->wc", qvel[:, d+3:d+6], cdof[:, d+3:d+6])
                j += 6
            else:
                cdofdot[:, d] = cross_motion(xp, v, cdof[:, d])
                v = v+qvel[:, d:d+1]*cdof[:, d]
                j += 1
        cvel.append(v)
    return xp.stack(cvel, 1), cdofdot


def rne(xp, m, cinert, cvel, cdof, cdofdot, qvel):
    """mj_rne with flg_acc = 0: qfrc_bias (W, nv)."""
    W = qvel.shape[0]
    g = xp.zeros((W, 6), m.dtype)
    if not m.dsbl["mjDSBL_GRAVITY"]:
        g[:, 3:] = -xp.asarray(m.gravity)
    cacc, cfrc = [g], [xp.zeros((W, 6), m.dtype)]
    for b in range(1, m.nbody):
        da, dn = int(m.body_dofadr[b]), int(m.body_dofnum[b])
        a = cacc[int(m.parent[b])]
        if dn:
            a = a+xp.einsum("wk,wkc->wc", qvel[:, da:da+dn], cdofdot[:, da:da+dn])
        cacc.append(a)
        f = mul_inert_vec(xp, cinert[:, b], a)+cross_force(xp, cvel[:, b], mul_inert_vec(xp, cinert[:, b], cvel[:, b]))
        cfrc.append(f)
    cfrc[0] = xp.zeros((W, 6), m.dtype)
    for b in range(m.nbody-1, 0, -1):
        p = int(m.parent[b])
        if p:
            cfrc[p] = cfrc[p]+cfrc[b]
    cfrc = xp.stack(cfrc, 1)
    return xp.einsum("wvc,wvc->wv", cdof, cfrc[:, m.dof_bodyid])


def actuation(xp, m, qpos, qvel, ctrl):
    """mj_fwdActuation for joint transmissions: (qfrc_actuator (W, nv), actuator_force (W, nu))."""
    W = qpos.shape[0]
    qfrc = xp.zeros((W, m.nv), m.dtype)
    if not m.nu or m.dsbl["mjDSBL_ACTUATION"]:
        return qfrc, xp.zeros((W, m.nu), m.dtype)
    u = ctrl
    if not m.dsbl["mjDSBL_CLAMPCTRL"]:
        u = xp.where(m.ctrllimited, xp.clip(u, m.ctrlrange[:, 0], m.ctrlrange[:, 1]), u)
    length = m.act_gear*qpos[:, m.act_qadr]
    vel = m.act_gear*qvel[:, m.act_dof]
    gp, bp = m.gainprm, m.biasprm
    gain = xp.where(m.act_gaintype == 0, gp[:, 0], gp[:, 0]+gp[:, 1]*length+gp[:, 2]*vel)
    bias = xp.where(m.act_biastype == 0, 0., bp[:, 0]+bp[:, 1]*length+bp[:, 2]*vel)
    force = gain*u+bias
    force = xp.where(m.forcelimited, xp.clip(force, m.forcerange[:, 0], m.forcerange[:, 1]), force)
    for a in range(m.nu):
        qfrc[:, m.act_dof[a]] += m.act_gear[a]*force[:, a]
    for j in np.flatnonzero(m.jnt_actfrclimited):
        d = int(m.jnt_dofadr[j])
        qfrc[:, d] = xp.clip(qfrc[:, d], m.jnt_actfrcrange[j, 0], m.jnt_actfrcrange[j, 1])
    return qfrc, force


def passive(xp, m, qpos, qvel):
    """mj_passive for linear joint damping and hinge/slide stiffness."""
    W = qpos.shape[0]
    qfrc = xp.zeros((W, m.nv), m.dtype)
    if not m.dsbl["mjDSBL_SPRING"]:
        for j in np.flatnonzero(m.jnt_stiffness != 0):
            qa, da = int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])
            qfrc[:, da] -= m.jnt_stiffness[j]*(qpos[:, qa]-m.qpos_spring[qa])
    if not m.dsbl["mjDSBL_DAMPER"]:
        qfrc = qfrc-m.dof_damping*qvel
    return qfrc


def qderiv_diag(xp, m, force):
    """mjd_smooth_vel(flg_bias=0) for this feature set: d(qfrc_actuator + qfrc_passive)/d(qvel), diagonal (W, nv).
    Actuators whose force is clamped by forcerange contribute nothing (mjd_actuator_vel)."""
    W = force.shape[0]
    D = xp.zeros((W, m.nv), m.dtype)
    if m.nu and not m.dsbl["mjDSBL_ACTUATION"]:
        for a in range(m.nu):
            kv = (m.biasprm[a, 2] if m.act_biastype[a] == 1 else 0.)
            if m.act_gaintype[a] == 1 and m.gainprm[a, 2] != 0:
                raise NotImplementedError("affine gain velocity derivative needs ctrl")
            if kv == 0:
                continue
            g2 = m.act_gear[a]**2
            ok = 1.
            if m.forcelimited[a]:
                ok = ((force[:, a] > m.forcerange[a, 0]) & (force[:, a] < m.forcerange[a, 1])).astype(m.dtype)
            D[:, m.act_dof[a]] += kv*g2*ok
    if not m.dsbl["mjDSBL_DAMPER"]:
        D = D-m.dof_damping
    return D


def forward_smooth(xp, m, qpos, qvel, ctrl):
    """Everything up to qacc_smooth: returns a dict with M, qfrc_bias, qfrc_passive, qfrc_actuator, actuator_force,
    qfrc_smooth, qacc_smooth and the kinematic quantities."""
    k = kinematics(xp, m, qpos)
    k.update(com_pos(xp, m, k))
    M = crb(xp, m, k["cinert"], k["cdof"])
    cvel, cdofdot = com_vel(xp, m, k["cdof"], qvel)
    bias = rne(xp, m, k["cinert"], cvel, k["cdof"], cdofdot, qvel)
    pas = passive(xp, m, qpos, qvel)
    act, force = actuation(xp, m, qpos, qvel, ctrl)
    smooth = pas-bias+act
    qacc = xp.linalg.solve(M, smooth[..., None])[..., 0]
    k.update(M=M, cvel=cvel, cdof_dot=cdofdot, qfrc_bias=bias, qfrc_passive=pas, qfrc_actuator=act,
             actuator_force=force, qfrc_smooth=smooth, qacc_smooth=qacc)
    return k


def integrate_pos(xp, m, qpos, qvel, h):
    """mj_integratePos (free: position + local-frame quaternion integration; hinge/slide: scalar)."""
    out = qpos.copy() if hasattr(qpos, "copy") else qpos+0
    for j in range(m.njnt):
        qa, da = int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])
        if m.jnt_type[j] == FREE:
            out[:, qa:qa+3] = qpos[:, qa:qa+3]+h*qvel[:, da:da+3]
            w = qvel[:, da+3:da+6]
            n = xp.sqrt(xp.sum(w*w, -1))
            ax = w/xp.where(n < MINVAL, 1., n)[:, None]
            ang = h*xp.where(n < MINVAL, 0., n)
            qrot = axis_angle_quat(xp, ax, ang)
            qrot = xp.where((ang == 0)[:, None], xp.asarray(np.array([1., 0, 0, 0], m.dtype)), qrot)
            out[:, qa+3:qa+7] = quat_mul(xp, quat_normalize(xp, qpos[:, qa+3:qa+7]), qrot)
        else:
            out[:, qa] = qpos[:, qa]+h*qvel[:, da]
    return out


def step(xp, m, qpos, qvel, ctrl, qfrc_constraint=None, fwd=None):
    """One mj_step without constraints unless qfrc_constraint is given (then qacc = constrained acceleration
    computed by the caller is not needed: the integrator uses qfrc_smooth + qfrc_constraint)."""
    fwd = fwd or forward_smooth(xp, m, qpos, qvel, ctrl)
    h = m.timestep
    qfrc = fwd["qfrc_smooth"] if qfrc_constraint is None else fwd["qfrc_smooth"]+qfrc_constraint
    if m.integrator == 3:      # implicitfast: (M - h*qDeriv) qacc = qfrc
        H = fwd["M"]-h*_diag(xp, qderiv_diag(xp, m, fwd["actuator_force"]))
        qacc = xp.linalg.solve(H, qfrc[..., None])[..., 0]
    elif m.euler_damp:          # Euler with implicit damping: (M + h*diag(damping)) qacc = qfrc
        H = fwd["M"]+h*_diag(xp, xp.zeros_like(qfrc)+m.dof_damping)
        qacc = xp.linalg.solve(H, qfrc[..., None])[..., 0]
    else:
        qacc = xp.linalg.solve(fwd["M"], qfrc[..., None])[..., 0]
    qvel_new = qvel+h*qacc
    return integrate_pos(xp, m, qpos, qvel_new, h), qvel_new, fwd


def _diag(xp, v):
    return v[..., :, None]*xp.eye(v.shape[-1], dtype=v.dtype)
