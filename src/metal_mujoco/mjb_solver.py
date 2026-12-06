"""Batched constraints + Newton solver (mujoco_warp 3.8.1 semantics) for any mjb_xp backend, fixed capacity.

Row layout per world (static positions, mask marks live rows):
  [dof friction rows (one per dof with frictionloss)] [joint limit rows (one per limited hinge/slide)]
  [contact rows: nconmax contacts x rpc rows, rpc = max rows per contact (2*(condim-1), condim 1 -> 1)]
Rows are evaluated in this order; the Newton solution does not depend on row order (only rounding does).
Solver: same iteration logic as mjm_solver (warm start, cost/state update, H = M + J'DJ on QUADRATIC rows,
bracketing linesearch with ls_iterations steps, convergence on rescaled improvement / gradient), run for
opt.iterations with per-world done masks; the linesearch runs its full iteration count under masks so the GPU
never waits for the host inside a solver iteration.
"""
import numpy as np

from . import mjm_solver as V

T_FRICTION, T_LIMIT, T_FRICTIONLESS, T_PYRAMIDAL = V.T_FRICTION, V.T_LIMIT, V.T_FRICTIONLESS, V.T_PYRAMIDAL
QUADRATIC = V.QUADRATIC


class BatchedConstraint:
    def __init__(self, mjm, xp, collision):
        ref = V.ConstraintModel(mjm)
        self.ref, self.xp, self.col = ref, xp, collision
        self.nv = mjm.nv
        self.fric = np.asarray(ref.fric_dofs, np.int64)
        self.lim = np.asarray(ref.lim_jnts, np.int64)
        self.nf, self.nl = len(self.fric), len(self.lim)
        cd = collision.static["condim"]
        ndim = np.where(cd == 1, 1, 2*(cd-1)) if cd.size else np.zeros(0, np.int64)
        if np.any(cd > 3):
            raise NotImplementedError("pyramidal condim > 3 (torsional/rolling) not ported yet")
        self.rpc = int(ndim.max()) if ndim.size else 1
        self.C = collision.nconmax
        self.R = self.nf+self.nl+self.C*self.rpc
        f = xp.asarray
        self.fric_dev, self.f_J = xp.iarray(self.fric), f(np.eye(self.nv)[self.fric].reshape(self.nf, self.nv))
        self.l_J = f(np.eye(self.nv)[np.asarray(ref.jnt_dofadr)[self.lim]].reshape(self.nl, self.nv)) if self.nl else None
        if self.nf:
            self.f_inv, self.f_ref, self.f_imp = f(ref.dof_invweight0[self.fric]), f(ref.dof_solref[self.fric]), f(ref.dof_solimp[self.fric])
            self.f_loss = f(ref.dof_frictionloss[self.fric])
        if self.nl:
            j = self.lim
            self.l_qadr, self.l_dadr = xp.iarray(ref.jnt_qposadr[j]), xp.iarray(ref.jnt_dofadr[j])
            self.l_range, self.l_margin = f(ref.jnt_range[j]), f(ref.jnt_margin[j])
            self.l_ref, self.l_imp = f(ref.jnt_solref[j]), f(ref.jnt_solimp[j])
            self.l_inv = f(ref.dof_invweight0[ref.jnt_dofadr[j]])
        self.geom_bodyid = xp.iarray(ref.geom_bodyid)
        self.body_rootid = xp.iarray(ref.body_rootid)
        self.isdofanc = f(ref.isdofanc.astype(np.float64))
        self.body_invw = f(ref.body_invweight0[:, 0])
        self.eye_nv = f(np.eye(self.nv))
        self.timestep, self.refsafe = ref.timestep, ref.refsafe

    def efc_row(self, pos_aref, pos_imp, invweight, solref, solimp, vel):
        x = self.xp
        timeconst, dampratio = solref[..., 0], solref[..., 1]
        dmin, dmax, width, mid, power = (solimp[..., k] for k in range(5))
        if self.refsafe:
            timeconst = x.maximum(timeconst, 2.*self.timestep)
        dmin = x.clip(dmin, V.MJ_MINIMP, V.MJ_MAXIMP)
        dmax = x.clip(dmax, V.MJ_MINIMP, V.MJ_MAXIMP)
        width = x.maximum(V.MJ_MINVAL, width)
        mid = x.clip(mid, V.MJ_MINIMP, V.MJ_MAXIMP)
        power = x.maximum(1., power)
        dmax_sq = dmax*dmax
        tc = x.where(timeconst == 0, 1., timeconst)
        dr = x.where(dampratio == 0, 1., dampratio)
        k = 1./(dmax_sq*tc*tc*dr*dr)
        b = 2./(dmax*tc)
        k = x.where(solref[..., 0] <= 0, -solref[..., 0]/dmax_sq, k)
        b = x.where(solref[..., 1] <= 0, -solref[..., 1]/dmax, b)
        imp_x = x.abs(pos_imp)/width
        imp_a = (1./x.power(mid, power-1.))*x.power(imp_x, power)
        imp_b = 1.-(1./x.power(1.-mid, power-1.))*x.power(x.maximum(1.-imp_x, 0.), power)
        imp = x.clip(dmin+x.where(imp_x < mid, imp_a, imp_b)*(dmax-dmin), dmin, dmax)
        imp = x.where(imp_x > 1., dmax, imp)
        D = 1./x.maximum(invweight*(1.-imp)/imp, V.MJ_MINVAL)
        return D, -k*imp*pos_aref-b*vel

    def make(self, qpos, qvel, cdof, subtree_com, con):
        """Returns dict J (W,R,nv), D, aref, frictionloss, type, mask (W,R)."""
        x = self.xp
        W, nv = qpos.shape[0], self.nv
        Js, Ds, arefs, fls, types, masks = [], [], [], [], [], []
        if self.nf:
            J = x.zeros((W, self.nf, nv))+self.f_J[None]
            z = x.zeros((W, self.nf))
            D, aref = self.efc_row(z, z, self.f_inv, self.f_ref, self.f_imp, qvel[:, self.fric_dev])
            Js.append(J), Ds.append(D), arefs.append(aref), fls.append(x.zeros((W, self.nf))+self.f_loss)
            types.append(x.full((W, self.nf), T_FRICTION, dtype=x.idtype)), masks.append(x.full((W, self.nf), True, dtype=bool_dtype(x)))
        if self.nl:
            q = qpos[:, self.l_qadr]
            dmin, dmax = q-self.l_range[:, 0], self.l_range[:, 1]-q
            pos = x.minimum(dmin, dmax)-self.l_margin
            sgn = x.where(dmin < dmax, 1., -1.).astype(x.dtype)
            J = self.l_J[None]*sgn[..., None]
            D, aref = self.efc_row(pos, pos, self.l_inv, self.l_ref, self.l_imp, sgn*qvel[:, self.l_dadr])
            Js.append(J), Ds.append(D), arefs.append(aref), fls.append(x.zeros((W, self.nl)))
            types.append(x.full((W, self.nl), T_LIMIT, dtype=x.idtype)), masks.append(pos < 0)
        C, rpc = self.C, self.rpc
        b1, b2 = self.geom_bodyid[con["geom"][..., 0]], self.geom_bodyid[con["geom"][..., 1]]      # (W, C)
        jac = []
        for b in (b1, b2):
            off = con["pos"]-x.take_along_axis(subtree_com, self.body_rootid[b][..., None]*x.ones((1, 1, 3), dtype=x.idtype), 1)
            anc = self.isdofanc[b]                                                                     # (W, C, nv)
            ang = cdof[:, None, :, :3]                                                                 # (W, 1, nv, 3)
            lin = cdof[:, None, :, 3:]+cross(x, ang, off[:, :, None, :])                              # (W, C, nv, 3)
            jac.append((lin*anc[..., None], ang*anc[..., None]))
        jp, jr = jac[1][0]-jac[0][0], jac[1][1]-jac[0][1]                                             # (W, C, nv, 3)
        fr = con["frame"]
        dot = lambda j, k: x.sum(j*fr[:, :, None, k, :], -1)  # noqa: E731
        J0 = dot(jp, 0)
        Ji = [dot(jp, 1), dot(jp, 2), dot(jr, 0), dot(jr, 1), dot(jr, 2)]
        cd = con["condim"]
        ndim = x.where(cd == 1, 1, 2*(cd-1))
        fri0 = con["friction"][..., 0]
        inv = self.body_invw[b1]+self.body_invw[b2]
        isc = float(self.ref.impratio_invsqrt)
        inv = x.where(cd > 1, (inv+fri0*fri0*inv)*2.*fri0*fri0*isc*isc, inv)
        pos = con["dist"]-con["includemargin"]
        live = con["mask"] & (pos < 0)
        ctype = x.where(cd == 1, T_FRICTIONLESS, T_PYRAMIDAL)
        for dimid in range(rpc):
            d2 = dimid//2+1
            if rpc == 1:
                J = J0
            else:
                s = con["friction"][..., d2-1]*(1.-2.*float(dimid & 1))
                J = x.where((cd == 1)[..., None], J0, J0+s[..., None]*Ji[d2-1])
            vel = x.sum(J*qvel[:, None, :], -1)
            D, aref = self.efc_row(pos, pos, inv, con["solref"], con["solimp"], vel)
            Js.append(J), Ds.append(D), arefs.append(aref), fls.append(x.zeros((W, C)))
            types.append(ctype.astype(x.idtype)), masks.append(live & (dimid < ndim))
        # contact rows were appended dim-major (C rows per dim); order does not matter for the solution
        return dict(J=x.concatenate(Js, 1), D=x.concatenate(Ds, 1), aref=x.concatenate(arefs, 1),
                    frictionloss=x.concatenate(fls, 1), type=x.concatenate(types, 1), mask=x.concatenate(masks, 1))


def bool_dtype(x):
    return np.bool_ if x.name == "numpy" else x.m.bool_


def cross(x, a, b):
    return x.stack((a[..., 1]*b[..., 2]-a[..., 2]*b[..., 1], a[..., 2]*b[..., 0]-a[..., 0]*b[..., 2],
                    a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0]), -1)


# --- solver ------------------------------------------------------------------------------------------------------
def mv_(x, A, v):
    """Batched matrix-vector product A (W, m, n) @ v (W, n) -> (W, m)."""
    return x.matmul(A, v[..., None])[..., 0]


def _safe_div(x, a, b):
    return x.where(b != 0, a/x.where(b != 0, b, 1.), 0.)


def _update(x, efc, Jaref):
    D, f, t, mask = efc["D"], efc["frictionloss"], efc["type"], efc["mask"]
    fric = mask & (t == T_FRICTION)
    other = mask & (t != T_FRICTION)
    rf = _safe_div(x, f, D)
    neg = fric & (Jaref <= -rf)
    pos = fric & (Jaref >= rf)
    quad = (fric & ~neg & ~pos) | (other & (Jaref < 0))
    force = x.where(neg, f, x.where(pos, -f, x.where(quad, -D*Jaref, 0.)))
    cost = x.sum(x.where(neg, -f*(.5*rf+Jaref), 0.)+x.where(pos, -f*(.5*rf-Jaref), 0.)
                 + x.where(quad, .5*D*Jaref*Jaref, 0.), 1)
    return force, quad, cost


def _eval(x, efc, Jaref, jv, alpha):
    D, f, t, mask = efc["D"], efc["frictionloss"], efc["type"], efc["mask"]
    a = alpha[:, None]
    xx = Jaref+a*jv
    jvD = jv*D
    q0, q1, q2 = .5*D*xx*xx, jvD*xx, jv*jvD
    act = (mask & (t != T_FRICTION) & (xx < 0)) | (mask & (t == T_FRICTION))
    fric = mask & (t == T_FRICTION)
    rf = _safe_div(x, f, D)
    inside = (xx > -rf) & (xx < rf)
    lneg = fric & ~inside & (xx <= -rf)
    lpos = fric & ~inside & ~lneg
    qd = act & ~lneg & ~lpos
    c = x.where(qd, q0, 0.)+x.where(lneg, f*(-.5*rf-xx), 0.)+x.where(lpos, f*(-.5*rf+xx), 0.)
    g = x.where(qd, q1, 0.)+x.where(lneg, -f*jv, 0.)+x.where(lpos, f*jv, 0.)
    h = x.where(qd, q2, 0.)
    return x.stack((x.sum(c, 1), x.sum(g, 1), x.sum(h, 1)), -1)


def _quad(x, q, a):
    aq2 = a*q[:, 2]
    return x.stack((a*aq2+a*q[:, 1]+q[:, 0], 2.*aq2+q[:, 1], 2.*q[:, 2]+0.*a), -1)


def _bracket(x, p, y):
    return ((p[:, 1] < y[:, 1]) & (y[:, 1] < 0.)) | ((p[:, 1] > y[:, 1]) & (y[:, 1] > 0.))


def _run_kernel(*a, **k):
    from . import mjb_kernels as K
    return K.run(*a, **k)


def solve_fused(bc, M, qfrc_smooth, qacc_smooth, qacc_warmstart, efc, simd=True, tg_rows=None):
    """Same solve as solve(): one SIMD group (32 lanes) per world (mjb_kernels.SOLVER_SIMD_SOURCE), or one thread per
    world (SOLVER_SOURCE) with simd=False."""
    from . import mjb_kernels as K
    x, ref = bc.xp, bc.ref
    W, nv, R = M.shape[0], M.shape[1], efc["J"].shape[1]
    if getattr(bc, "_prm", None) is None:
        bc._prm = x.asarray(np.array([ref.tolerance, ref.ls_tolerance, ref.meaninertia*bc.nv]))
        bc._iprm = x.asarray(np.array([ref.iterations, ref.ls_iterations, int(ref.warmstart)], np.int32), dtype=x.m.int32)
    i32 = (lambda a: a.astype(x.m.int32)) if x.name == "mlx" else (lambda a: a)  # noqa: E731
    ins = [M, qfrc_smooth, qacc_smooth, qacc_warmstart, efc["J"], efc["D"], efc["aref"], efc["frictionloss"],
           i32(efc["type"]), i32(efc["mask"]), bc._prm, bc._iprm]
    if simd and nv > 32*K.SOLVER_SIMD_MAXK:
        raise NotImplementedError(f"nv {nv} > {32*K.SOLVER_SIMD_MAXK} in the SIMD solver")
    if simd:
        rows = K.SOLVER_TG_ROWS if tg_rows is None else tg_rows
        cap = min(nv*nv+rows*nv, K.SOLVER_TG_MAXCAP)
        if nv*nv > cap:
            raise NotImplementedError(f"nv {nv}: H does not fit in threadgroup memory")
        src, hdr, name, lanes = (K.SOLVER_SIMD_SOURCE, K.SOLVER_SIMD_HEADER+f"#define TGCAP {cap}\n",
                                 f"mjb_newton_simd_{cap}", 32)
    else:
        src, hdr, name, lanes = K.SOLVER_SOURCE, "", "mjb_newton", 1
    o = _run_kernel(x, name, src, hdr, K.SOLVER_INPUTS, ins,
                    [("qacc", (W, nv), "f"), ("qfrc_c", (W, nv), "f"), ("force", (W, R), "f"), ("niter", (W,), "i"),
                     ("H", (W, nv, nv), "f"), ("vec", (W, 6, nv), "f"), ("row", (W, 3, R), "f"), ("ridx", (W, R), "i")], W,
                    lanes=lanes)
    return o["qacc"], o["force"], o["qfrc_c"], o["niter"]


class FusedConstraint:
    """Collision narrowphase + all constraint rows in one kernel (mjb_kernels.CONTACT_SOURCE); same efc layout and
    values as BatchedCollision + BatchedConstraint.make. Call: efc, cnt = fc(qpos, qvel, fwd); cnt = (nact, overflow)."""

    def __init__(self, bc, zero_unused=False):
        from . import mjb_kernels as K
        from . import mjm_collision as RC
        self.bc, self.K = bc, K
        x, col, ref = bc.xp, bc.col, bc.ref
        cref = col.ref
        names = {RC.PLANE: "plane", RC.SPHERE: "sphere", RC.CAPSULE: "capsule"}
        st = col.static
        g = st["geom"]
        S = len(g)
        kind = np.array([K.KIND[(names[int(cref.geom_type[a])], names[int(cref.geom_type[b])])] for a, b in g], np.int64)
        cd = st["condim"]
        binv = np.asarray(ref.body_invweight0)[:, 0]
        inv = binv[ref.geom_bodyid[g[:, 0]]]+binv[ref.geom_bodyid[g[:, 1]]] if S else np.zeros(0)
        f0, isc = st["friction"][:, 0], float(ref.impratio_invsqrt)
        inv = np.where(cd > 1, (inv+f0*f0*inv)*2.*f0*f0*isc*isc, inv)
        pr = np.asarray(cref.priority)
        fsrc = (np.where(pr[g[:, 0]] > pr[g[:, 1]], 0, np.where(pr[g[:, 1]] > pr[g[:, 0]], 1, 2)) if S
                else np.zeros(0, np.int64))
        sli = np.stack([g[:, 0], g[:, 1], kind, st["slot"], cd, fsrc], 1) if S else np.zeros((1, 6), np.int64)
        slf = (np.concatenate([col.slot_margin[:, None], st["includemargin"][:, None], st["friction"], st["solref"],
                               st["solimp"], inv[:, None]], 1) if S else np.zeros((1, 15)))
        fd = np.asarray(bc.fric, np.int64)
        fprm = (np.concatenate([ref.dof_invweight0[fd][:, None], ref.dof_solref[fd], ref.dof_solimp[fd],
                                ref.dof_frictionloss[fd][:, None]], 1) if len(fd) else np.zeros((1, 9)))
        lj = np.asarray(bc.lim, np.int64)
        lint = (np.stack([ref.jnt_qposadr[lj], ref.jnt_dofadr[lj]], 1) if len(lj) else np.zeros((1, 2), np.int64))
        lprm = (np.concatenate([ref.jnt_range[lj], ref.jnt_margin[lj][:, None], ref.dof_invweight0[ref.jnt_dofadr[lj]][:, None],
                                ref.jnt_solref[lj], ref.jnt_solimp[lj]], 1) if len(lj) else np.zeros((1, 11)))
        nb, nv = len(ref.body_rootid), bc.nv
        ints = [np.asarray(cref.geom_bodyid), sli, np.asarray(ref.body_rootid), fd if len(fd) else np.zeros(1), lint]
        flts = [cref.geom_pos, cref.geom_mat.reshape(-1, 9), cref.geom_size, slf, ref.isdofanc.astype(np.float64), fprm, lprm]
        ioff, foff = [K.CONTACT_SINT_HEADER], [K.CONTACT_SFLT_HEADER]
        for a_ in ints[:-1]:
            ioff.append(ioff[-1]+np.asarray(a_).size)
        for a_ in flts[:-1]:
            foff.append(foff[-1]+np.asarray(a_).size)
        self._sint_head = [bc.nf, bc.nl, bc.C, bc.rpc, int(zero_unused), int(col.disabled), 0,
                           nv, nb, len(cref.geom_size), S, *ioff, *foff]
        self._ints = np.concatenate([np.asarray(a_, np.int64).ravel() for a_ in ints])
        sflt = np.concatenate([[ref.timestep, float(ref.refsafe), isc]]+[np.asarray(a_, np.float64).ravel() for a_ in flts])
        self.sli_np = np.asarray(sli)
        self.ng, self.nb_, self.nv_ = len(cref.geom_size), nb, nv
        self.set_dr(None)
        self.sflt = x.asarray(sflt)
        self.set_zero_unused(zero_unused)
        self.R, self.C, self.ng = bc.R, bc.C, len(cref.geom_size)

    def set_dr(self, dr):
        """Per-world model fields: dict with any of geom_friction (W,ng,3), body_invweight0 (W,nb,2), dof_invweight0
        (W,nv), indexed like this model; missing fields (or dr None) use the model's values for every world."""
        x, ref, cref = self.bc.xp, self.bc.ref, self.bc.col.ref
        dr = dr or {}
        gf = np.asarray(dr.get("geom_friction", np.asarray(cref.friction)[None]), np.float64)
        bi = np.asarray(dr.get("body_invweight0", np.asarray(ref.body_invweight0)[None]), np.float64)[..., 0]
        di = np.asarray(dr.get("dof_invweight0", np.asarray(ref.dof_invweight0)[None]), np.float64)
        assert gf.shape[1:] == (self.ng, 3) and bi.shape[1:] == (self.nb_,) and di.shape[1:] == (self.nv_,)
        self.gfr, self.binv, self.dinv = x.asarray(gf), x.asarray(bi), x.asarray(di)

    def set_zero_unused(self, on):
        """Zero J of unused contact rows (only needed when something other than the fused solver reads J)."""
        x = self.bc.xp
        head = list(self._sint_head)
        head[4] = int(on)
        assert len(head) <= self.K.CONTACT_SINT_HEADER
        head += [0]*(self.K.CONTACT_SINT_HEADER-len(head))
        sint = np.concatenate([np.asarray(head, np.int64), self._ints]).astype(np.int32)
        self.sint = x.asarray(sint, dtype=x.idtype if x.name == "numpy" else x.m.int32)

    def __call__(self, qpos, qvel, fwd):
        x, K = self.bc.xp, self.K
        W, nv, nb = qpos.shape[0], qvel.shape[1], fwd["xpos"].shape[1]
        R, C = self.R, self.C
        ins = [qpos, qvel, fwd["xpos"], fwd["xmat"].reshape(W, nb, 9), fwd["cdof"], fwd["subtree_com"], self.sint, self.sflt,
               self.gfr, self.binv, self.dinv]
        o = _run_kernel(x, "mjb_contact", K.CONTACT_SOURCE, K.CONTACT_HEADER, K.CONTACT_INPUTS, ins,
                        [("J", (W, R, nv), "f"), ("D", (W, R), "f"), ("aref", (W, R), "f"), ("fl", (W, R), "f"),
                         ("typ", (W, R), "i"), ("msk", (W, R), "i"), ("cnt", (W, 2), "i"), ("cinfo", (W, C, 13), "f"),
                         ("cslot", (W, C), "i"), ("gpose", (W, self.ng, 12), "f")], W)
        efc = dict(J=o["J"], D=o["D"], aref=o["aref"], frictionloss=o["fl"], type=o["typ"], mask=o["msk"])
        return efc, o


def solve(bc, M, qfrc_smooth, qacc_smooth, qacc_warmstart, efc, sync_done=True):
    """mujoco_warp Newton solve over the fixed rows. Returns qacc, efc_force, qfrc_constraint, niter."""
    x, ref = bc.xp, bc.ref
    W, nv = qfrc_smooth.shape
    J = efc["J"]
    qacc = qacc_warmstart if ref.warmstart else qacc_smooth
    Jaref = mv_(x, J, qacc)-efc["aref"]
    Ma = mv_(x, M, qacc)
    scale = ref.meaninertia*nv
    done = x.zeros((W,), dtype=bool_dtype(x))
    niter = x.zeros((W,), dtype=x.idtype)
    cost = x.full((W,), V.MJ_MAXVAL)

    def update():
        force, quad, ccost = _update(x, efc, Jaref)
        qfrc_c = mv_(x, x.swapaxes(J, 1, 2), force)
        gauss = .5*x.sum((Ma-qfrc_smooth)*(qacc-qacc_smooth), 1)
        return force, quad, qfrc_c, gauss, ccost+gauss

    def gradient(quad, qfrc_c):
        grad = Ma-qfrc_smooth-qfrc_c
        H = M+x.matmul(x.swapaxes(J*x.where(quad, efc["D"], 0.)[..., None], 1, 2), J)
        return grad, x.chol_solve(H, grad)

    force, quad, qfrc_c, gauss, cost = update()
    grad, Mgrad = gradient(quad, qfrc_c)
    search = -Mgrad
    # worlds without any live row: qacc stays the warm start, like mujoco_warp (it still iterates; the cost is
    # the Gauss term only and Newton converges in one step)
    for _ in range(ref.iterations):
        if sync_done and bool(x.to_numpy(x.all(done))):
            break
        live = ~done
        mv = mv_(x, M, search)
        jv = mv_(x, J, search)
        snorm = x.sqrt(x.sum(search*search, 1))
        gtol = x.maximum(ref.tolerance*ref.ls_tolerance*snorm*scale, 1e-6)
        qg = x.stack((gauss, x.sum(search*(Ma-qfrc_smooth), 1), .5*x.sum(search*mv, 1)), -1)
        zero = x.zeros((W,))
        p0 = x.stack((qg[:, 0], qg[:, 1], 2.*qg[:, 2]), -1)+_eval(x, efc, Jaref, jv, zero)
        lo_a_in = -_safe_div(x, p0[:, 1], p0[:, 2])
        lo_in = _quad(x, qg, lo_a_in)+_eval(x, efc, Jaref, jv, lo_a_in)
        conv0 = (x.abs(lo_in[:, 1]) < gtol) & (lo_in[:, 0] < p0[:, 0])
        alpha = x.where(conv0, lo_a_in, 0.)
        lo_less = lo_in[:, 1] < p0[:, 1]
        lo = x.where(lo_less[:, None], lo_in, p0)
        lo_a = x.where(lo_less, lo_a_in, 0.)
        hi = x.where(lo_less[:, None], p0, lo_in)
        hi_a = x.where(lo_less, 0., lo_a_in)
        ls_live = ~conv0 & live
        for _ in range(ref.ls_iterations):
            lo_na = lo_a-_safe_div(x, lo[:, 1], lo[:, 2])
            hi_na = hi_a-_safe_div(x, hi[:, 1], hi[:, 2])
            mid_a = .5*(lo_a+hi_a)
            lo_n = _quad(x, qg, lo_na)+_eval(x, efc, Jaref, jv, lo_na)
            hi_n = _quad(x, qg, hi_na)+_eval(x, efc, Jaref, jv, hi_na)
            mid = _quad(x, qg, mid_a)+_eval(x, efc, Jaref, jv, mid_a)
            L, La, Hh, Ha = lo, lo_a, hi, hi_a
            s1 = _bracket(x, L, lo_n)
            L, La = x.where(s1[:, None], lo_n, L), x.where(s1, lo_na, La)
            s2 = _bracket(x, L, mid)
            L, La = x.where(s2[:, None], mid, L), x.where(s2, mid_a, La)
            s3 = _bracket(x, L, hi_n)
            L, La = x.where(s3[:, None], hi_n, L), x.where(s3, hi_na, La)
            t1 = _bracket(x, Hh, hi_n)
            Hh, Ha = x.where(t1[:, None], hi_n, Hh), x.where(t1, hi_na, Ha)
            t2 = _bracket(x, Hh, mid)
            Hh, Ha = x.where(t2[:, None], mid, Hh), x.where(t2, mid_a, Ha)
            t3 = _bracket(x, Hh, lo_n)
            Hh, Ha = x.where(t3[:, None], lo_n, Hh), x.where(t3, lo_na, Ha)
            ls_done = (~(s1 | s2 | s3) & ~(t1 | t2 | t3)) | ((L[:, 1] < 0) & (L[:, 1] > -gtol)) | ((Hh[:, 1] > 0) & (Hh[:, 1] < gtol))
            improved = (L[:, 0] < p0[:, 0]) | (Hh[:, 0] < p0[:, 0])
            lo_better = L[:, 0] < Hh[:, 0]
            new_alpha = x.where(improved & lo_better, La, x.where(improved & ~lo_better, Ha, alpha))
            alpha = x.where(ls_live, new_alpha, alpha)
            lo, lo_a = x.where(ls_live[:, None], L, lo), x.where(ls_live, La, lo_a)
            hi, hi_a = x.where(ls_live[:, None], Hh, hi), x.where(ls_live, Ha, hi_a)
            ls_live = ls_live & ~ls_done
        a = x.where(live, alpha, 0.)
        qacc = qacc+a[:, None]*search
        Ma = Ma+a[:, None]*mv
        Jaref = Jaref+a[:, None]*jv
        prev_cost = cost
        f2, q2_, qc2, g2, c2 = update()
        lv = live[:, None]
        force, quad, qfrc_c = x.where(lv, f2, force), x.where(lv, q2_, quad), x.where(lv, qc2, qfrc_c)
        gauss, cost = x.where(live, g2, gauss), x.where(live, c2, cost)
        gr, Mg = gradient(quad, qfrc_c)
        grad, Mgrad = x.where(lv, gr, grad), x.where(lv, Mg, Mgrad)
        search = x.where(lv, -Mgrad, search)
        niter = niter+live.astype(x.idtype)
        improvement = (prev_cost-cost)/scale
        gnorm = x.sqrt(x.sum(grad*grad, 1))/scale
        done = done | (live & ((improvement < ref.tolerance) | (gnorm < ref.tolerance) | (niter == ref.iterations)))
    return qacc, force, qfrc_c, niter
