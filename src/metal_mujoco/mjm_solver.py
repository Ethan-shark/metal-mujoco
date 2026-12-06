"""Constraints and the Newton solver of mujoco_warp 3.8.1 (dense, pyramidal / frictionless contacts), batched over
worlds in NumPy as the reference for the Metal port.

Follows mujoco_warp/_src/constraint.py (_efc_row, _friction_dof, _limit_slide_hinge, _efc_contact_*) and
solver.py (Newton: warm start from qacc_warmstart, update_constraint_efc, gradient with H = M + J'DJ on QUADRATIC
rows, iterative bracketing linesearch, convergence on rescaled improvement / gradient). Row order: dof friction, joint
limits, contacts (contiguous rows per contact) as the kernel launch order in make_constraint. Equality and elliptic
cones are not ported yet.

Arrays: J (W, R, nv) padded to the largest row count, row_mask (W, R); per-row type, D, aref, frictionloss.
"""
import numpy as np

MJ_MINVAL, MJ_MAXVAL = 1e-15, 1e10
MJ_MINIMP, MJ_MAXIMP = 1e-4, .9999
SATISFIED, QUADRATIC, LINEARNEG, LINEARPOS = 0, 1, 2, 3
T_FRICTION, T_LIMIT, T_FRICTIONLESS, T_PYRAMIDAL = 1, 3, 5, 6


class ConstraintModel:
    def __init__(self, mjm, dtype=np.float64):
        import mujoco as mj
        f = lambda x: np.asarray(x, dtype)  # noqa: E731
        o = mjm.opt
        if o.cone != mj.mjtCone.mjCONE_PYRAMIDAL:
            raise NotImplementedError("elliptic cone")
        if o.solver != mj.mjtSolver.mjSOL_NEWTON:
            raise NotImplementedError("solver other than Newton")
        if mjm.neq:
            raise NotImplementedError("equality constraints")
        self.dtype = dtype
        dis = int(o.disableflags)
        self.disabled = lambda name: bool(dis & int(getattr(mj.mjtDisableBit, name)))  # noqa: E731
        self.refsafe = not self.disabled("mjDSBL_REFSAFE")
        self.warmstart = not self.disabled("mjDSBL_WARMSTART")
        self.timestep, self.iterations, self.ls_iterations = float(o.timestep), int(o.iterations), int(o.ls_iterations)
        self.tolerance, self.ls_tolerance = float(o.tolerance), float(o.ls_tolerance)
        self.impratio_invsqrt = 1./np.sqrt(max(MJ_MINVAL, float(o.impratio)))
        self.meaninertia = float(mjm.stat.meaninertia)
        self.nv = mjm.nv
        self.fric_dofs = np.flatnonzero(mjm.dof_frictionloss > 0) if not self.disabled("mjDSBL_FRICTIONLOSS") else []
        self.dof_frictionloss = f(mjm.dof_frictionloss)
        self.dof_solref, self.dof_solimp = f(mjm.dof_solref), f(mjm.dof_solimp)
        self.dof_invweight0 = f(mjm.dof_invweight0)
        lim = (mjm.jnt_limited.astype(bool) & np.isin(mjm.jnt_type, (mj.mjtJoint.mjJNT_HINGE, mj.mjtJoint.mjJNT_SLIDE)))
        if np.any(mjm.jnt_limited.astype(bool) & np.isin(mjm.jnt_type, (mj.mjtJoint.mjJNT_BALL,))):
            raise NotImplementedError("ball joint limits")
        self.lim_jnts = np.flatnonzero(lim) if not self.disabled("mjDSBL_LIMIT") else []
        self.jnt_range, self.jnt_margin = f(mjm.jnt_range), f(mjm.jnt_margin)
        self.jnt_solref, self.jnt_solimp = f(mjm.jnt_solref), f(mjm.jnt_solimp)
        self.jnt_qposadr, self.jnt_dofadr = np.asarray(mjm.jnt_qposadr), np.asarray(mjm.jnt_dofadr)
        self.body_invweight0 = f(mjm.body_invweight0)
        self.geom_bodyid, self.body_rootid = np.asarray(mjm.geom_bodyid), np.asarray(mjm.body_rootid)
        # body_isdofancestor[b, dof]: dof moves body b
        anc = np.zeros((mjm.nbody, mjm.nv), bool)
        for b in range(mjm.nbody):
            j = b
            while j > 0:
                da, dn = mjm.body_dofadr[j], mjm.body_dofnum[j]
                anc[b, da:da+dn] = True
                j = mjm.body_parentid[j]
        self.isdofanc = anc


def efc_row(cm, pos_aref, pos_imp, invweight, solref, solimp, vel):
    """mujoco_warp constraint._efc_row (vectorised): returns (D, aref)."""
    timeconst, dampratio = solref[..., 0], solref[..., 1]
    dmin, dmax, width, mid, power = (solimp[..., k] for k in range(5))
    if cm.refsafe:
        timeconst = np.maximum(timeconst, 2.*cm.timestep)
    dmin = np.clip(dmin, MJ_MINIMP, MJ_MAXIMP)
    dmax = np.clip(dmax, MJ_MINIMP, MJ_MAXIMP)
    width = np.maximum(MJ_MINVAL, width)
    mid = np.clip(mid, MJ_MINIMP, MJ_MAXIMP)
    power = np.maximum(1., power)
    dmax_sq = dmax*dmax
    with np.errstate(divide="ignore", invalid="ignore"):
        k = 1./(dmax_sq*timeconst*timeconst*dampratio*dampratio)
        b = 2./(dmax*timeconst)
    k = np.where(solref[..., 0] <= 0, -solref[..., 0]/dmax_sq, k)
    b = np.where(solref[..., 1] <= 0, -solref[..., 1]/dmax, b)
    imp_x = np.abs(pos_imp)/width
    imp_a = (1./np.power(mid, power-1.))*np.power(imp_x, power)
    imp_b = 1.-(1./np.power(1.-mid, power-1.))*np.power(np.maximum(1.-imp_x, 0.), power)
    imp_y = np.where(imp_x < mid, imp_a, imp_b)
    imp = np.clip(dmin+imp_y*(dmax-dmin), dmin, dmax)
    imp = np.where(imp_x > 1., dmax, imp)
    D = 1./np.maximum(invweight*(1.-imp)/imp, MJ_MINVAL)
    return D, -k*imp*pos_aref-b*vel


def contact_jac(cm, fwd, w, con):
    """Translational / rotational relative Jacobians (3, nv) each, body2 minus body1, at the contact point."""
    b1, b2 = cm.geom_bodyid[con["geom"][0]], cm.geom_bodyid[con["geom"][1]]
    cdof = fwd["cdof"][w]
    jp, jr = [], []
    for b in (b1, b2):
        off = con["pos"]-fwd["subtree_com"][w, cm.body_rootid[b]]
        a = cm.isdofanc[b][:, None]
        lin = cdof[:, 3:]+np.cross(cdof[:, :3], off)
        jp.append(np.where(a, lin, 0.).T)
        jr.append(np.where(a, cdof[:, :3], 0.).T)
    return jp[1]-jp[0], jr[1]-jr[0], b1, b2


def make_constraint(cm, fwd, qpos, qvel, contacts):
    """Rows for every world. contacts: list (per world) of dicts with geom (2,), pos (3,), frame (3,3), dist,
    includemargin, friction (5,), solref (2,), solimp (5,), dim. Returns dict of padded arrays."""
    W, nv = qpos.shape[0], cm.nv
    rows = []
    for w in range(W):
        R = []
        for dof in cm.fric_dofs:
            J = np.zeros(nv)
            J[dof] = 1.
            D, aref = efc_row(cm, 0., 0., cm.dof_invweight0[dof], cm.dof_solref[dof], cm.dof_solimp[dof], qvel[w, dof])
            R.append((T_FRICTION, J, D, aref, cm.dof_frictionloss[dof], dof))
        for j in cm.lim_jnts:
            q = qpos[w, cm.jnt_qposadr[j]]
            dmin_, dmax_ = q-cm.jnt_range[j, 0], cm.jnt_range[j, 1]-q
            pos = min(dmin_, dmax_)-cm.jnt_margin[j]
            if pos < 0:
                J = np.zeros(nv)
                da = cm.jnt_dofadr[j]
                J[da] = 1. if dmin_ < dmax_ else -1.
                D, aref = efc_row(cm, pos, pos, cm.dof_invweight0[da], cm.jnt_solref[j], cm.jnt_solimp[j], J[da]*qvel[w, da])
                R.append((T_LIMIT, J, D, aref, 0., j))
        for c, con in enumerate(contacts[w]):
            pos = con["dist"]-con["includemargin"]
            if pos >= 0:
                continue
            jp, jr, b1, b2 = contact_jac(cm, fwd, w, con)
            fr = con["frame"]
            J0 = fr[0]@jp
            dim = int(con["dim"])
            inv = cm.body_invweight0[b1, 0]+cm.body_invweight0[b2, 0]
            if dim == 1:
                Js, typ = [J0], T_FRICTIONLESS
            else:
                fri0 = con["friction"][0]
                inv = (inv+fri0*fri0*inv)*2.*fri0*fri0*cm.impratio_invsqrt*cm.impratio_invsqrt
                Ji = [fr[1]@jp, fr[2]@jp, fr[0]@jr, fr[1]@jr, fr[2]@jr]
                Js = []
                for dimid in range(2*(dim-1)):
                    d2 = dimid//2+1
                    s = con["friction"][d2-1]*(1.-2.*float(dimid & 1))
                    Js.append(J0+s*Ji[d2-1])
                typ = T_PYRAMIDAL
            for J in Js:
                D, aref = efc_row(cm, pos, pos, inv, con["solref"], con["solimp"], J@qvel[w])
                R.append((typ, J, D, aref, 0., c))
        rows.append(R)
    Rmax = max(1, max(len(r) for r in rows))
    out = dict(type=np.zeros((W, Rmax), int), J=np.zeros((W, Rmax, nv)), D=np.zeros((W, Rmax)),
               aref=np.zeros((W, Rmax)), frictionloss=np.zeros((W, Rmax)), id=np.full((W, Rmax), -1),
               mask=np.zeros((W, Rmax), bool), nefc=np.array([len(r) for r in rows]))
    for w, R in enumerate(rows):
        for i, (t, J, D, aref, fl, ident) in enumerate(R):
            out["type"][w, i], out["J"][w, i], out["D"][w, i], out["aref"][w, i] = t, J, D, aref
            out["frictionloss"][w, i], out["id"][w, i], out["mask"][w, i] = fl, ident, True
    return out


def _update_constraint(efc, Jaref, done):
    """update_constraint_efc for friction / limit / pyramidal rows: force, state, constraint cost."""
    D, f, t, mask = efc["D"], efc["frictionloss"], efc["type"], efc["mask"]
    fric = mask & (t == T_FRICTION)
    other = mask & (t != T_FRICTION)
    with np.errstate(divide="ignore", invalid="ignore"):
        rf = np.where(D != 0, f/np.where(D != 0, D, 1.), 0.)      # math.safe_div
    force = np.zeros_like(Jaref)
    state = np.full(Jaref.shape, SATISFIED)
    cost = np.zeros(Jaref.shape[0])
    neg, pos = fric & (Jaref <= -rf), fric & (Jaref >= rf)
    quad_f = fric & ~neg & ~pos
    force = np.where(neg, f, force)
    force = np.where(pos, -f, force)
    act = other & (Jaref < 0)
    quad = quad_f | act
    force = np.where(quad, -D*Jaref, force)
    state = np.where(neg, LINEARNEG, np.where(pos, LINEARPOS, np.where(quad, QUADRATIC, SATISFIED)))
    c = np.where(neg, -f*(.5*rf+Jaref), 0.)+np.where(pos, -f*(.5*rf-Jaref), 0.)+np.where(quad, .5*D*Jaref*Jaref, 0.)
    cost = c.sum(1)
    return force, state, cost


def _eval(efc, Jaref, jv, alpha):
    """Sum over rows of (cost, grad, hess) at step alpha (_compute_efc_eval_pt_pyramidal)."""
    D, f, t, mask = efc["D"], efc["frictionloss"], efc["type"], efc["mask"]
    alpha = np.asarray(alpha)[:, None]
    x = Jaref+alpha*jv
    jvD = jv*D
    quad = np.stack((.5*D*x*x, jvD*x, jv*jvD), -1)
    other = mask & (t != T_FRICTION)
    res = np.where((other & (x < 0))[..., None], quad, 0.)
    fric = mask & (t == T_FRICTION)
    with np.errstate(divide="ignore", invalid="ignore"):
        rf = np.where(D != 0, f/np.where(D != 0, D, 1.), 0.)
    inside = fric & (-rf < x) & (x < rf)
    lneg = fric & ~inside & (x <= -rf)
    lpos = fric & ~inside & ~lneg
    res = res+np.where(inside[..., None], quad, 0.)
    res = res+np.where(lneg[..., None], np.stack((f*(-.5*rf-x), -f*jv, 0.*x), -1), 0.)
    res = res+np.where(lpos[..., None], np.stack((f*(-.5*rf+x), f*jv, 0.*x), -1), 0.)
    return res.sum(1)


def _eval_quad(q, alpha):
    a = np.asarray(alpha)
    aq2 = a*q[:, 2]
    return np.stack((a*aq2+a*q[:, 1]+q[:, 0], 2.*aq2+q[:, 1], 2.*q[:, 2]+0.*a), -1)


def _safe_div(a, b):
    return np.where(b != 0, a/np.where(b != 0, b, 1.), 0.)


def solve(cm, M, qfrc_smooth, qacc_smooth, qacc_warmstart, efc):
    """mujoco_warp solver._solve (Newton). Returns qacc, efc_force, qfrc_constraint, niter."""
    W, nv = qfrc_smooth.shape
    J = efc["J"]
    if not np.any(efc["mask"]):
        return qacc_smooth.copy(), np.zeros_like(efc["D"]), np.zeros_like(qfrc_smooth), np.zeros(W, int)
    qacc = qacc_warmstart.copy() if cm.warmstart else qacc_smooth.copy()
    done = np.zeros(W, bool)
    niter = np.zeros(W, int)
    Jaref = np.einsum("wrv,wv->wr", J, qacc)-efc["aref"]
    Ma = np.einsum("wij,wj->wi", M, qacc)
    cost = np.full(W, MJ_MAXVAL)
    scale = cm.meaninertia*nv

    def update(cost, mask_w):
        force, state, ccost = _update_constraint(efc, Jaref, done)
        qfrc_c = np.einsum("wrv,wr->wv", J, force)
        gauss = .5*np.sum((Ma-qfrc_smooth)*(qacc-qacc_smooth), 1)
        new_cost = ccost+gauss
        return force, state, qfrc_c, gauss, np.where(mask_w, new_cost, cost)

    def gradient(state, qfrc_c):
        grad = Ma-qfrc_smooth-qfrc_c
        active = (state == QUADRATIC)*efc["D"]
        H = M+np.einsum("wri,wr,wrj->wij", J, active, J)
        Mgrad = np.linalg.solve(H, grad[..., None])[..., 0]
        return grad, Mgrad

    live = ~done
    prev_cost = cost.copy()
    force, state, qfrc_c, gauss, cost = update(cost, live)
    grad, Mgrad = gradient(state, qfrc_c)
    search = -Mgrad
    for _ in range(cm.iterations):
        live = ~done
        if not live.any():
            break
        # linesearch (iterative)
        mv = np.einsum("wij,wj->wi", M, search)
        jv = np.einsum("wrv,wv->wr", J, search)
        snorm = np.sqrt(np.sum(search*search, 1))
        gtol = np.maximum(cm.tolerance*cm.ls_tolerance*snorm*scale, 1e-6)
        qg = np.stack((gauss, np.sum(search*(Ma-qfrc_smooth), 1), .5*np.sum(search*mv, 1)), -1)
        p0 = np.stack((qg[:, 0], qg[:, 1], 2.*qg[:, 2]), -1)+_eval(efc, Jaref, jv, np.zeros(W))
        lo_alpha_in = -_safe_div(p0[:, 1], p0[:, 2])
        lo_in = _eval_quad(qg, lo_alpha_in)+_eval(efc, Jaref, jv, lo_alpha_in)
        conv0 = (np.abs(lo_in[:, 1]) < gtol) & (lo_in[:, 0] < p0[:, 0])
        alpha = np.where(conv0, lo_alpha_in, 0.)
        lo_less = lo_in[:, 1] < p0[:, 1]
        lo = np.where(lo_less[:, None], lo_in, p0)
        lo_a = np.where(lo_less, lo_alpha_in, 0.)
        hi = np.where(lo_less[:, None], p0, lo_in)
        hi_a = np.where(lo_less, 0., lo_alpha_in)
        ls_live = ~conv0 & live
        for _ in range(cm.ls_iterations):
            if not ls_live.any():
                break
            lo_na = lo_a-_safe_div(lo[:, 1], lo[:, 2])
            hi_na = hi_a-_safe_div(hi[:, 1], hi[:, 2])
            mid_a = .5*(lo_a+hi_a)
            lo_n = _eval_quad(qg, lo_na)+_eval(efc, Jaref, jv, lo_na)
            hi_n = _eval_quad(qg, hi_na)+_eval(efc, Jaref, jv, hi_na)
            mid = _eval_quad(qg, mid_a)+_eval(efc, Jaref, jv, mid_a)

            def in_bracket(x, y):
                return ((x[:, 1] < y[:, 1]) & (y[:, 1] < 0.)) | ((x[:, 1] > y[:, 1]) & (y[:, 1] > 0.))
            L, La, H, Ha = lo.copy(), lo_a.copy(), hi.copy(), hi_a.copy()
            s1 = in_bracket(L, lo_n)
            L, La = np.where(s1[:, None], lo_n, L), np.where(s1, lo_na, La)
            s2 = in_bracket(L, mid)
            L, La = np.where(s2[:, None], mid, L), np.where(s2, mid_a, La)
            s3 = in_bracket(L, hi_n)
            L, La = np.where(s3[:, None], hi_n, L), np.where(s3, hi_na, La)
            swap_lo = s1 | s2 | s3
            t1 = in_bracket(H, hi_n)
            H, Ha = np.where(t1[:, None], hi_n, H), np.where(t1, hi_na, Ha)
            t2 = in_bracket(H, mid)
            H, Ha = np.where(t2[:, None], mid, H), np.where(t2, mid_a, Ha)
            t3 = in_bracket(H, lo_n)
            H, Ha = np.where(t3[:, None], lo_n, H), np.where(t3, lo_na, Ha)
            swap_hi = t1 | t2 | t3
            ls_done = (~swap_lo & ~swap_hi) | ((L[:, 1] < 0) & (L[:, 1] > -gtol)) | ((H[:, 1] > 0) & (H[:, 1] < gtol))
            improved = (L[:, 0] < p0[:, 0]) | (H[:, 0] < p0[:, 0])
            lo_better = L[:, 0] < H[:, 0]
            new_alpha = np.where(improved & lo_better, La, np.where(improved & ~lo_better, Ha, alpha))
            upd = ls_live
            alpha = np.where(upd, new_alpha, alpha)
            lo = np.where(upd[:, None], L, lo)
            lo_a = np.where(upd, La, lo_a)
            hi = np.where(upd[:, None], H, hi)
            hi_a = np.where(upd, Ha, hi_a)
            ls_live = ls_live & ~ls_done
        a = np.where(live, alpha, 0.)[:, None]
        qacc = qacc+a*search
        Ma = Ma+a*mv
        Jaref = Jaref+a*jv
        prev_cost = np.where(live, cost, prev_cost)
        f2, s2_, qc2, g2, cost = update(cost, live)
        force = np.where(live[:, None], f2, force)
        state = np.where(live[:, None], s2_, state)
        qfrc_c = np.where(live[:, None], qc2, qfrc_c)
        gauss = np.where(live, g2, gauss)
        gr, Mg = gradient(state, qfrc_c)
        grad = np.where(live[:, None], gr, grad)
        Mgrad = np.where(live[:, None], Mg, Mgrad)
        search = np.where(live[:, None], -Mgrad, search)
        niter = niter+live
        improvement = (prev_cost-cost)/scale
        gradient_n = np.sqrt(np.sum(grad*grad, 1))/scale
        done = done | (live & ((improvement < cm.tolerance) | (gradient_n < cm.tolerance) | (niter == cm.iterations)))
    return qacc, force, qfrc_c, niter
