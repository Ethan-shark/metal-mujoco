"""Fused Metal kernels for the batched engine (MLX mx.fast.metal_kernel bodies).

SOLVER_SOURCE: the whole mujoco_warp Newton solve of mjb_solver.solve for one world per thread; the live rows
(mask) are compacted into an index list once, and every row loop (cost, H = M + J' D J as rank-1 updates,
linesearch) runs over those only. The body is plain C++ apart from `device`, `metal::` math and thread_position_in_grid, so gate_mjb_kernels.py
compiles the same text as C++ (shim header) and checks it against mjb_solver.solve on NumPy FP32.

Inputs : M (W,nv,nv), qs = qfrc_smooth (W,nv), qas = qacc_smooth (W,nv), ws = warm start (W,nv), J (W,R,nv),
         D, aref, fl (W,R), typ, msk (W,R) int32, prm float[3] = (tolerance, ls_tolerance, scale),
         iprm int[3] = (iterations, ls_iterations, warmstart)
Outputs: qacc (W,nv), qfrc_c (W,nv), force (W,R), niter (W) int32,
         scratch: H (W,nv,nv), vec (W,6,nv) = Ma, grad, Mgrad, search, mv, tmp; row (W,3,R) = Jaref, jv, quad; ridx (W,R) int32 = live row indices
"""

SOLVER_SOURCE = r"""
    uint w = thread_position_in_grid.x;
    const int W = M_shape[0];
    if ((int)w >= W) return;
    const int nv = M_shape[1];
    const int R = J_shape[1];
    const float tol = prm[0], ls_tol = prm[1], scale = prm[2];
    const int iterations = iprm[0], ls_iterations = iprm[1], warm = iprm[2];
    const float MAXVAL = 1e10f;
    const int T_FRICTION = 1;

    const device float* Mw = M + (size_t)w * nv * nv;
    const device float* qsw = qs + (size_t)w * nv;
    const device float* qasw = qas + (size_t)w * nv;
    const device float* wsw = ws + (size_t)w * nv;
    const device float* Jw = J + (size_t)w * R * nv;
    const device float* Dw = D + (size_t)w * R;
    const device float* arw = aref + (size_t)w * R;
    const device float* flw = fl + (size_t)w * R;
    const device int* tw = typ + (size_t)w * R;
    const device int* mw = msk + (size_t)w * R;
    device float* qa = qacc + (size_t)w * nv;
    device float* qc = qfrc_c + (size_t)w * nv;
    device float* fw = force + (size_t)w * R;
    device float* Hw = H + (size_t)w * nv * nv;
    device float* Ma = vec + (size_t)w * 6 * nv;
    device float* grad = Ma + nv;
    device float* Mgrad = grad + nv;
    device float* search = Mgrad + nv;
    device float* mv = search + nv;
    device float* Jaref = row + (size_t)w * 3 * R;
    device float* jv = Jaref + R;
    device float* quad = jv + R;
    device int* ix = ridx + (size_t)w * R;

    // live rows (the mask is fixed during the solve): every row loop below runs over these only
    int nl = 0;
    for (int r = 0; r < R; r++) { fw[r] = 0.f; quad[r] = 0.f; if (mw[r]) ix[nl++] = r; }

    // initial point
    for (int i = 0; i < nv; i++) qa[i] = warm ? wsw[i] : qasw[i];
    for (int k = 0; k < nl; k++) {
        int r = ix[k];
        float s = 0.f;
        for (int i = 0; i < nv; i++) s += Jw[r * nv + i] * qa[i];
        Jaref[r] = s - arw[r];
    }
    for (int i = 0; i < nv; i++) {
        float s = 0.f;
        for (int j = 0; j < nv; j++) s += Mw[i * nv + j] * qa[j];
        Ma[i] = s;
    }

    float cost = MAXVAL, gauss = 0.f;
    int niter_w = 0;

    // ---- update(): force, quad flags, qfrc_c, gauss, cost --------------------------------------------------
    #define UPDATE() { \
        float ccost = 0.f; \
        for (int i = 0; i < nv; i++) qc[i] = 0.f; \
        for (int k = 0; k < nl; k++) { \
            int r = ix[k]; \
            float f = 0.f, q = 0.f; \
            float Dr = Dw[r], x = Jaref[r]; \
            if (tw[r] == T_FRICTION) { \
                float fr = flw[r], rf = (Dr != 0.f) ? fr / Dr : 0.f; \
                if (x <= -rf) { f = fr; ccost += -fr * (0.5f * rf + x); } \
                else if (x >= rf) { f = -fr; ccost += -fr * (0.5f * rf - x); } \
                else { f = -Dr * x; q = 1.f; ccost += 0.5f * Dr * x * x; } \
            } else if (x < 0.f) { f = -Dr * x; q = 1.f; ccost += 0.5f * Dr * x * x; } \
            fw[r] = f; quad[r] = q; \
            if (f != 0.f) for (int i = 0; i < nv; i++) qc[i] += Jw[r * nv + i] * f; \
        } \
        float g = 0.f; \
        for (int i = 0; i < nv; i++) g += (Ma[i] - qsw[i]) * (qa[i] - qasw[i]); \
        gauss = 0.5f * g; \
        cost = ccost + gauss; \
    }

    // ---- gradient(): grad, H = M + J' diag(D quad) J, Cholesky in place, Mgrad = H^-1 grad --------------------
    #define GRADIENT() { \
        for (int i = 0; i < nv; i++) grad[i] = Ma[i] - qsw[i] - qc[i]; \
        for (int i = 0; i < nv; i++) for (int j = 0; j <= i; j++) Hw[i * nv + j] = Mw[i * nv + j]; \
        for (int k = 0; k < nl; k++) { \
            int r = ix[k]; \
            if (quad[r] == 0.f) continue; \
            const device float* Jr = Jw + r * nv; \
            for (int i = 0; i < nv; i++) { \
                float a = Dw[r] * Jr[i]; \
                if (a == 0.f) continue; \
                for (int j = 0; j <= i; j++) Hw[i * nv + j] += a * Jr[j]; \
            } \
        } \
        for (int i = 0; i < nv; i++) for (int j = 0; j <= i; j++) { \
            float s = Hw[i * nv + j]; \
            for (int k = 0; k < j; k++) s -= Hw[i * nv + k] * Hw[j * nv + k]; \
            if (i == j) Hw[i * nv + i] = metal::sqrt(metal::max(s, 1e-15f)); \
            else Hw[i * nv + j] = s / Hw[j * nv + j]; \
        } \
        for (int i = 0; i < nv; i++) { \
            float s = grad[i]; \
            for (int k = 0; k < i; k++) s -= Hw[i * nv + k] * Mgrad[k]; \
            Mgrad[i] = s / Hw[i * nv + i]; \
        } \
        for (int i = nv - 1; i >= 0; i--) { \
            float s = Mgrad[i]; \
            for (int k = i + 1; k < nv; k++) s -= Hw[k * nv + i] * Mgrad[k]; \
            Mgrad[i] = s / Hw[i * nv + i]; \
        } \
    }

    UPDATE();
    GRADIENT();
    for (int i = 0; i < nv; i++) search[i] = -Mgrad[i];

    for (int it = 0; it < iterations; it++) {
        // linesearch setup
        float snorm2 = 0.f, qg1 = 0.f, qg2 = 0.f;
        for (int i = 0; i < nv; i++) {
            float s = 0.f;
            for (int j = 0; j < nv; j++) s += Mw[i * nv + j] * search[j];
            mv[i] = s;
        }
        for (int k = 0; k < nl; k++) {
            int r = ix[k];
            float s = 0.f;
            for (int i = 0; i < nv; i++) s += Jw[r * nv + i] * search[i];
            jv[r] = s;
        }
        for (int i = 0; i < nv; i++) {
            snorm2 += search[i] * search[i];
            qg1 += search[i] * (Ma[i] - qsw[i]);
            qg2 += 0.5f * search[i] * mv[i];
        }
        float gtol = metal::max(tol * ls_tol * metal::sqrt(snorm2) * scale, 1e-6f);
        float qg0 = gauss;

        // eval(alpha) -> (c, g, h) of the constraint rows plus the Gauss quadratic
        #define EVAL(alpha, oc, og, oh) { \
            float c_ = 0.f, g_ = 0.f, h_ = 0.f; \
            for (int k = 0; k < nl; k++) { \
                int r = ix[k]; \
                float Dr = Dw[r], xx = Jaref[r] + (alpha) * jv[r], jvD = jv[r] * Dr; \
                if (tw[r] == T_FRICTION) { \
                    float fr = flw[r], rf = (Dr != 0.f) ? fr / Dr : 0.f; \
                    if (xx > -rf && xx < rf) { c_ += 0.5f * Dr * xx * xx; g_ += jvD * xx; h_ += jv[r] * jvD; } \
                    else if (xx <= -rf) { c_ += fr * (-0.5f * rf - xx); g_ += -fr * jv[r]; } \
                    else { c_ += fr * (-0.5f * rf + xx); g_ += fr * jv[r]; } \
                } else if (xx < 0.f) { c_ += 0.5f * Dr * xx * xx; g_ += jvD * xx; h_ += jv[r] * jvD; } \
            } \
            float aq2 = (alpha) * qg2; \
            oc = (alpha) * aq2 + (alpha) * qg1 + qg0 + c_; \
            og = 2.f * aq2 + qg1 + g_; \
            oh = 2.f * qg2 + h_; \
        }

        float p0c, p0g, p0h;
        EVAL(0.f, p0c, p0g, p0h);
        float lo_a_in = (p0h != 0.f) ? -(p0g / p0h) : 0.f;
        float lic, lig, lih;
        EVAL(lo_a_in, lic, lig, lih);
        float alpha = 0.f;
        bool conv0 = (metal::abs(lig) < gtol) && (lic < p0c);
        if (conv0) {
            alpha = lo_a_in;
        } else {
            bool lo_less = lig < p0g;
            float loc = lo_less ? lic : p0c, log_ = lo_less ? lig : p0g, loh = lo_less ? lih : p0h;
            float lo_a = lo_less ? lo_a_in : 0.f;
            float hic = lo_less ? p0c : lic, hig = lo_less ? p0g : lig, hih = lo_less ? p0h : lih;
            float hi_a = lo_less ? 0.f : lo_a_in;
            for (int ls = 0; ls < ls_iterations; ls++) {
                float lo_na = lo_a - ((loh != 0.f) ? log_ / loh : 0.f);
                float hi_na = hi_a - ((hih != 0.f) ? hig / hih : 0.f);
                float mid_a = 0.5f * (lo_a + hi_a);
                float lnc, lng, lnh, hnc, hng, hnh, mc, mg, mh;
                EVAL(lo_na, lnc, lng, lnh);
                EVAL(hi_na, hnc, hng, hnh);
                EVAL(mid_a, mc, mg, mh);
                #define INB(pg, yg) (((pg) < (yg) && (yg) < 0.f) || ((pg) > (yg) && (yg) > 0.f))
                bool s1 = INB(log_, lng);
                if (s1) { loc = lnc; log_ = lng; loh = lnh; lo_a = lo_na; }
                bool s2 = INB(log_, mg);
                if (s2) { loc = mc; log_ = mg; loh = mh; lo_a = mid_a; }
                bool s3 = INB(log_, hng);
                if (s3) { loc = hnc; log_ = hng; loh = hnh; lo_a = hi_na; }
                bool t1 = INB(hig, hng);
                if (t1) { hic = hnc; hig = hng; hih = hnh; hi_a = hi_na; }
                bool t2 = INB(hig, mg);
                if (t2) { hic = mc; hig = mg; hih = mh; hi_a = mid_a; }
                bool t3 = INB(hig, lng);
                if (t3) { hic = lnc; hig = lng; hih = lnh; hi_a = lo_na; }
                bool ls_done = (!(s1 || s2 || s3) && !(t1 || t2 || t3)) || (log_ < 0.f && log_ > -gtol) || (hig > 0.f && hig < gtol);
                bool improved = (loc < p0c) || (hic < p0c);
                bool lo_better = loc < hic;
                if (improved) alpha = lo_better ? lo_a : hi_a;
                if (ls_done) break;
            }
        }
        // step
        for (int i = 0; i < nv; i++) { qa[i] += alpha * search[i]; Ma[i] += alpha * mv[i]; }
        for (int k = 0; k < nl; k++) Jaref[ix[k]] += alpha * jv[ix[k]];
        float prev_cost = cost;
        UPDATE();
        GRADIENT();
        for (int i = 0; i < nv; i++) search[i] = -Mgrad[i];
        niter_w++;
        float gn = 0.f;
        for (int i = 0; i < nv; i++) gn += grad[i] * grad[i];
        float improvement = (prev_cost - cost) / scale;
        float gnorm = metal::sqrt(gn) / scale;
        if (improvement < tol || gnorm < tol || niter_w == iterations) break;
    }
    niter[w] = niter_w;
"""

SOLVER_INPUTS = ["M", "qs", "qas", "ws", "J", "D", "aref", "fl", "typ", "msk", "prm", "iprm"]
SOLVER_OUTPUTS = ["qacc", "qfrc_c", "force", "niter", "H", "vec", "row", "ridx"]


# ------------------------------------------------------------------------------------------------------------------
# CONTACT_SOURCE: narrowphase over all collision slots + every constraint row (friction loss, joint limits,
# contacts), one world per thread, in exactly the row layout of mjb_solver.BatchedConstraint.make:
#   [nf friction][nl limits][contact rows dim-major: row = nf + nl + dimid * C + c]
# Contacts are kept in slot order up to capacity C (= stable argsort compaction of mjb_collision); nact counts all.
#
# Inputs : qpos (W,nq), qvel (W,nv), xpos (W,nb,3), xmat (W,nb,9), cdof (W,nv,6), scom = subtree_com (W,nb,3),
#          sint / sflt: the static tables below packed into one int32 and one float buffer (see CONTACT_SINT_HEADER),
#          gbody (ng) int, gpos (ng,3), gmat (ng,9), gsize (ng,3),
#          sli (S,6) int = g1, g2, kind, sub, condim, friction source (0 geom1, 1 geom2, 2 max: priority rule);
#          slf (S,15) = margin, includemargin, friction[5], solref[2], solimp[5], invweight,
#          broot (nb) int, anc (nb,nv) = body_isdofancestor,
#          fdof (max(nf,1)) int, fprm (max(nf,1),9) = invweight, solref[2], solimp[5], frictionloss,
#          lint (max(nl,1),2) int = qposadr, dofadr, lprm (max(nl,1),11) = range[2], margin, invweight, solref, solimp,
#          timestep, refsafe, impratio^-1/2; nf, nl, C, rpc, zero_unused, disabled
#          gfr (Wg,ng,3) geom_friction, binv (Wb,nb) body_invweight0[:,0], dinv (Wd,nv) dof_invweight0: per-world
#          model fields (domain randomization), row w % W* (1 row = static); slf friction/invweight and the
#          invweight in fprm/lprm are no longer read
# Outputs: J (W,R,nv), D, aref, fl (W,R), typ, msk (W,R) int32, cnt (W,2) int32 = nact, overflow,
#          cinfo (W,C,13) = dist, pos[3], frame[9]; cslot (W,C) int32; scratch gpose (W,ng,12)
# kind: 0 plane-sphere, 1 plane-capsule, 2 sphere-sphere, 3 sphere-capsule, 4 capsule-capsule; sub = slot of pair.
# Rows of unused contacts get D = aref = 0, msk = 0; their J is only zeroed when zero_unused (the fused solver
# never reads it).
# ------------------------------------------------------------------------------------------------------------------
KIND = {("plane", "sphere"): 0, ("plane", "capsule"): 1, ("sphere", "sphere"): 2, ("sphere", "capsule"): 3,
        ("capsule", "capsule"): 4}

CONTACT_HEADER = r"""
#define FL(v) ((float)(v))
inline float dot3(const thread float* a, const thread float* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
inline void cross3(const thread float* a, const thread float* b, thread float* o) {
    o[0] = a[1] * b[2] - a[2] * b[1]; o[1] = a[2] * b[0] - a[0] * b[2]; o[2] = a[0] * b[1] - a[1] * b[0];
}
inline float normalize0(thread float* a) {
    float n = metal::sqrt(dot3(a, a));
    float d = (n == FL(0)) ? FL(1) : n;
    a[0] = a[0] / d; a[1] = a[1] / d; a[2] = a[2] / d;
    return n;
}
inline void make_frame(const thread float* a_in, thread float* fr) {
    float a[3] = {a_in[0], a_in[1], a_in[2]};
    normalize0(a);
    float b[3] = {FL(0), FL(0), FL(0)};
    if (a[1] > FL(-0.5) && a[1] < FL(0.5)) b[1] = FL(1); else b[2] = FL(1);
    float d = dot3(a, b);
    for (int k = 0; k < 3; k++) b[k] = b[k] - a[k] * d;
    normalize0(b);
    float c[3];
    cross3(a, b, c);
    for (int k = 0; k < 3; k++) { fr[k] = a[k]; fr[3 + k] = b[k]; fr[6 + k] = c[k]; }
}
inline void sphere_sphere(const thread float* p1, float r1, const thread float* p2, float r2,
                          thread float& dist, thread float* pos, thread float* n) {
    float d[3] = {p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]};
    float dd = metal::sqrt(dot3(d, d));
    if (dd == FL(0)) { n[0] = FL(1); n[1] = FL(0); n[2] = FL(0); }
    else { n[0] = d[0] / dd; n[1] = d[1] / dd; n[2] = d[2] / dd; }
    dist = dd - (r1 + r2);
    float h = r1 + FL(0.5) * dist;
    for (int k = 0; k < 3; k++) pos[k] = p1[k] + n[k] * h;
}
inline float clip1(float v, float lo, float hi) { return metal::min(metal::max(v, lo), hi); }

// mujoco_warp primitive narrowphase for one slot -> dist (+inf when the slot is empty), pos, frame
inline void narrow(int kind, int sub, const thread float* P1, const thread float* R1, const thread float* s1,
                   const thread float* P2, const thread float* R2, const thread float* s2, float margin,
                   thread float& dist, thread float* pos, thread float* fr) {
    float z1[3] = {R1[2], R1[5], R1[8]}, z2[3] = {R2[2], R2[5], R2[8]};
    float n[3];
    if (kind == 0) {
        float d[3] = {P2[0] - P1[0], P2[1] - P1[1], P2[2] - P1[2]};
        dist = dot3(d, z1) - s2[0];
        float h = s2[0] + FL(0.5) * dist;
        for (int k = 0; k < 3; k++) pos[k] = P2[k] - z1[k] * h;
        make_frame(z1, fr);
        return;
    }
    if (kind == 1) {
        float da = dot3(z1, z2);
        float b[3] = {z2[0] - z1[0] * da, z2[1] - z1[1] * da, z2[2] - z1[2] * da};
        float bn = normalize0(b);
        if (bn < FL(0.5)) {
            b[0] = FL(0); b[1] = FL(0); b[2] = FL(0);
            if (z1[1] > FL(-0.5) && z1[1] < FL(0.5)) b[1] = FL(1); else b[2] = FL(1);
        }
        float c3[3];
        cross3(z1, b, c3);
        for (int k = 0; k < 3; k++) { fr[k] = z1[k]; fr[3 + k] = b[k]; fr[6 + k] = c3[k]; }
        float sg = (sub == 0) ? FL(1) : FL(-1);
        float c[3], d[3];
        for (int k = 0; k < 3; k++) { c[k] = P2[k] + sg * (z2[k] * s2[1]); d[k] = c[k] - P1[k]; }
        dist = dot3(d, z1) - s2[0];
        float h = s2[0] + FL(0.5) * dist;
        for (int k = 0; k < 3; k++) pos[k] = c[k] - z1[k] * h;
        return;
    }
    if (kind == 2) {
        sphere_sphere(P1, s1[0], P2, s2[0], dist, pos, n);
        make_frame(n, fr);
        return;
    }
    if (kind == 3) {
        float seg[3] = {z2[0] * s2[1], z2[1] * s2[1], z2[2] * s2[1]};
        float a[3] = {P2[0] - seg[0], P2[1] - seg[1], P2[2] - seg[2]};
        float ab[3] = {FL(2) * seg[0], FL(2) * seg[1], FL(2) * seg[2]};
        for (int k = 0; k < 3; k++) ab[k] = (P2[k] + seg[k]) - a[k];
        float pa[3] = {P1[0] - a[0], P1[1] - a[1], P1[2] - a[2]};
        float t = clip1(dot3(pa, ab) / (dot3(ab, ab) + FL(1e-6)), FL(0), FL(1));
        float pt[3] = {a[0] + t * ab[0], a[1] + t * ab[1], a[2] + t * ab[2]};
        sphere_sphere(P1, s1[0], pt, s2[0], dist, pos, n);
        make_frame(n, fr);
        return;
    }
    // capsule-capsule
    float r1 = s1[0], h1 = s1[1], r2 = s2[0], h2 = s2[1];
    float a1[3], a2[3], dif[3];
    for (int k = 0; k < 3; k++) { a1[k] = z1[k] * h1; a2[k] = z2[k] * h2; dif[k] = P1[k] - P2[k]; }
    float ma = dot3(a1, a1), mb = -dot3(a1, a2), mc = dot3(a2, a2);
    float u = -dot3(a1, dif), v = dot3(a2, dif);
    float det = ma * mc - mb * mb;
    // parallel test on |a1 x a2|^2 (= det in exact arithmetic): exactly parallel axes give 0 even when the compiler
    // contracts products into FMA, which leaves a ~1e-9 residual in ma*mc - mb*mb (seen on Metal and on CUDA
    // mujoco_warp: the parallel branch is skipped and contacts are lost)
    float ax[3];
    cross3(a1, a2, ax);
    bool par = dot3(ax, ax) < FL(1e-15);
    float q1[3], q2[3];
    if (!par) {
        float x1 = (mc * u - mb * v) / det, x2 = (ma * v - mb * u) / det;
        bool hi1 = x1 > FL(1), lo1 = x1 < FL(-1);
        x2 = hi1 ? (v - mb) / mc : (lo1 ? (v + mb) / mc : x2);
        x1 = hi1 ? FL(1) : (lo1 ? FL(-1) : x1);
        bool hi2 = x2 > FL(1), lo2 = x2 < FL(-1);
        x1 = hi2 ? clip1((u - mb) / ma, FL(-1), FL(1)) : (lo2 ? clip1((u + mb) / ma, FL(-1), FL(1)) : x1);
        x2 = hi2 ? FL(1) : (lo2 ? FL(-1) : x2);
        if (sub == 0) {
            for (int k = 0; k < 3; k++) { q1[k] = P1[k] + a1[k] * x1; q2[k] = P2[k] + a2[k] * x2; }
            sphere_sphere(q1, r1, q2, r2, dist, pos, n);
            if (!(dist <= margin)) dist = INFINITY;
        } else {
            dist = INFINITY;
        }
    } else {
        // parallel: candidates in mujoco_warp order, slot `sub` is the (sub+1)-th one with dist <= margin
        int cnt = 0;
        dist = INFINITY;
        for (int e = 0; e < 4; e++) {
            if (e < 2) {
                float e1 = (e == 0) ? FL(1) : FL(-1);
                float t2 = clip1((v - mb * e1) / mc, FL(-1), FL(1));
                for (int k = 0; k < 3; k++) { q1[k] = P1[k] + a1[k] * e1; q2[k] = P2[k] + a2[k] * t2; }
            } else {
                float e2 = (e == 2) ? FL(1) : FL(-1);
                float t1 = clip1((u - mb * e2) / ma, FL(-1), FL(1));
                for (int k = 0; k < 3; k++) { q1[k] = P1[k] + a1[k] * t1; q2[k] = P2[k] + a2[k] * e2; }
            }
            float dc, pc[3], nc[3];
            sphere_sphere(q1, r1, q2, r2, dc, pc, nc);
            if (dc <= margin) {
                if (cnt == sub) { dist = dc; for (int k = 0; k < 3; k++) { pos[k] = pc[k]; n[k] = nc[k]; } }
                cnt++;
            }
        }
    }
    if (metal::isinf(dist)) { n[0] = FL(1); n[1] = FL(0); n[2] = FL(0); }
    make_frame(n, fr);
}

// mujoco_warp constraint._efc_row
inline void efc_row(float pos_aref, float pos_imp, float invweight, float sr0, float sr1, const thread float* si,
                    float vel, float timestep, bool refsafe, thread float& D, thread float& aref) {
    const float MINIMP = FL(1e-4), MAXIMP = FL(0.9999), MINVAL = FL(1e-15);
    float timeconst = sr0, dampratio = sr1;
    if (refsafe) timeconst = metal::max(timeconst, FL(2) * timestep);
    float dmin = clip1(si[0], MINIMP, MAXIMP), dmax = clip1(si[1], MINIMP, MAXIMP);
    float width = metal::max(MINVAL, si[2]), mid = clip1(si[3], MINIMP, MAXIMP), power = metal::max(FL(1), si[4]);
    float dmax_sq = dmax * dmax;
    float tc = (timeconst == FL(0)) ? FL(1) : timeconst, dr = (dampratio == FL(0)) ? FL(1) : dampratio;
    float k = FL(1) / (dmax_sq * tc * tc * dr * dr);
    float b = FL(2) / (dmax * tc);
    if (sr0 <= FL(0)) k = -sr0 / dmax_sq;
    if (sr1 <= FL(0)) b = -sr1 / dmax;
    float imp_x = metal::abs(pos_imp) / width;
    float imp_a = (FL(1) / metal::precise::pow(mid, power - FL(1))) * metal::precise::pow(imp_x, power);
    float imp_b = FL(1) - (FL(1) / metal::precise::pow(FL(1) - mid, power - FL(1)))
                  * metal::precise::pow(metal::max(FL(1) - imp_x, FL(0)), power);
    float imp = clip1(dmin + ((imp_x < mid) ? imp_a : imp_b) * (dmax - dmin), dmin, dmax);
    if (imp_x > FL(1)) imp = dmax;
    D = FL(1) / metal::max(invweight * (FL(1) - imp) / imp, MINVAL);
    aref = -k * imp * pos_aref - b * vel;
}
"""

CONTACT_SOURCE = r"""
    uint w = thread_position_in_grid.x;
    const int W = qpos_shape[0];
    if ((int)w >= W) return;
    // static tables packed into sint / sflt (Metal allows at most 31 buffers per kernel); layout: CONTACT_SINT
    const int nf = sint[0], nl = sint[1], C = sint[2], rpc = sint[3], zero_unused = sint[4], disabled = sint[5];
    const int nq = qpos_shape[1], nv = sint[7], nb = sint[8], ng = sint[9], S = sint[10];
    const device int* gbody = sint + sint[11];
    const device int* sli = sint + sint[12];
    const device int* broot = sint + sint[13];
    const device int* fdof = sint + sint[14];
    const device int* lint = sint + sint[15];
    const device float* gpos = sflt + sint[16];
    const device float* gmat = sflt + sint[17];
    const device float* gsize = sflt + sint[18];
    const device float* slf = sflt + sint[19];
    const device float* anc = sflt + sint[20];
    const device float* fprm = sflt + sint[21];
    const device float* lprm = sflt + sint[22];
    const int R = nf + nl + C * rpc;
    const float timestep = sflt[0];
    const bool refsafe = sflt[1] != FL(0);
    const float isc = sflt[2];
    // per-world model fields (domain randomization); one row = shared by all worlds (row = w % rows)
    const device float* gfw = gfr + (size_t)(w % gfr_shape[0]) * ng * 3;
    const device float* biw = binv + (size_t)(w % binv_shape[0]) * nb;
    const device float* diw = dinv + (size_t)(w % dinv_shape[0]) * nv;
    const int T_FRICTION = 1, T_LIMIT = 3, T_FRICTIONLESS = 5, T_PYRAMIDAL = 6;

    const device float* qp = qpos + (size_t)w * nq;
    const device float* qv = qvel + (size_t)w * nv;
    const device float* xp = xpos + (size_t)w * nb * 3;
    const device float* xm = xmat + (size_t)w * nb * 9;
    const device float* cd = cdof + (size_t)w * nv * 6;
    const device float* sc = scom + (size_t)w * nb * 3;
    device float* Jw = J + (size_t)w * R * nv;
    device float* Dw = D + (size_t)w * R;
    device float* arw = aref + (size_t)w * R;
    device float* flw = fl + (size_t)w * R;
    device int* tw = typ + (size_t)w * R;
    device int* mw = msk + (size_t)w * R;
    device float* ci = cinfo + (size_t)w * C * 13;
    device int* cs = cslot + (size_t)w * C;
    device float* gp = gpose + (size_t)w * ng * 12;

    // geom poses: pos = xpos + xmat @ geom_pos, mat = xmat @ geom_mat
    for (int g = 0; g < ng; g++) {
        int b = gbody[g];
        for (int i = 0; i < 3; i++) {
            float e = FL(0);
            for (int j = 0; j < 3; j++) e += xm[b * 9 + i * 3 + j] * gpos[g * 3 + j];
            gp[g * 12 + i] = xp[b * 3 + i] + e;
            for (int k = 0; k < 3; k++) {
                float m = FL(0);
                for (int j = 0; j < 3; j++) m += xm[b * 9 + i * 3 + j] * gmat[g * 9 + j * 3 + k];
                gp[g * 12 + 3 + i * 3 + k] = m;
            }
        }
    }

    // narrowphase over all slots, compacted in slot order
    int ncon = 0, nact = 0;
    for (int s = 0; s < (disabled ? 0 : S); s++) {
        const device int* si = sli + s * 6;
        const device float* sf = slf + s * 15;
        int g1 = si[0], g2 = si[1];
        float P1[3], R1[9], P2[3], R2[9], s1[3], s2[3];
        for (int k = 0; k < 3; k++) {
            P1[k] = gp[g1 * 12 + k]; P2[k] = gp[g2 * 12 + k]; s1[k] = gsize[g1 * 3 + k]; s2[k] = gsize[g2 * 3 + k];
        }
        for (int k = 0; k < 9; k++) { R1[k] = gp[g1 * 12 + 3 + k]; R2[k] = gp[g2 * 12 + 3 + k]; }
        float dist, pos[3], fr[9];
        narrow(si[2], si[3], P1, R1, s1, P2, R2, s2, sf[0], dist, pos, fr);
        if (dist < sf[0]) {
            if (ncon < C) {
                device float* o = ci + ncon * 13;
                o[0] = dist;
                for (int k = 0; k < 3; k++) o[1 + k] = pos[k];
                for (int k = 0; k < 9; k++) o[4 + k] = fr[k];
                cs[ncon] = s;
                ncon++;
            }
            nact++;
        }
    }
    cnt[w * 2] = nact;
    cnt[w * 2 + 1] = (nact > C) ? nact - C : 0;

    // friction loss rows
    for (int k = 0; k < nf; k++) {
        int dof = fdof[k];
        const device float* f = fprm + k * 9;
        for (int i = 0; i < nv; i++) Jw[k * nv + i] = FL(0);
        Jw[k * nv + dof] = FL(1);
        float sim[5] = {f[3], f[4], f[5], f[6], f[7]};
        float Dr, ar;
        efc_row(FL(0), FL(0), diw[dof], f[1], f[2], sim, qv[dof], timestep, refsafe, Dr, ar);
        Dw[k] = Dr; arw[k] = ar; flw[k] = f[8]; tw[k] = T_FRICTION; mw[k] = 1;
    }
    // joint limit rows
    for (int k = 0; k < nl; k++) {
        int r = nf + k, qa = lint[k * 2], da = lint[k * 2 + 1];
        const device float* l = lprm + k * 11;
        float q = qp[qa];
        float dmin = q - l[0], dmax = l[1] - q;
        float pos = metal::min(dmin, dmax) - l[2];
        float sg = (dmin < dmax) ? FL(1) : FL(-1);
        for (int i = 0; i < nv; i++) Jw[r * nv + i] = FL(0);
        Jw[r * nv + da] = sg;
        float sim[5] = {l[6], l[7], l[8], l[9], l[10]};
        float Dr, ar;
        efc_row(pos, pos, diw[da], l[4], l[5], sim, sg * qv[da], timestep, refsafe, Dr, ar);
        Dw[r] = Dr; arw[r] = ar; flw[r] = FL(0); tw[r] = T_LIMIT; mw[r] = (pos < FL(0)) ? 1 : 0;
    }
    // contact rows
    const int base = nf + nl;
    for (int c = 0; c < C; c++) {
        if (c >= ncon) {
            for (int dd = 0; dd < rpc; dd++) {
                int r = base + dd * C + c;
                Dw[r] = FL(0); arw[r] = FL(0); flw[r] = FL(0); tw[r] = 0; mw[r] = 0;
                if (zero_unused) for (int i = 0; i < nv; i++) Jw[r * nv + i] = FL(0);
            }
            continue;
        }
        int s = cs[c];
        const device int* si = sli + s * 6;
        const device float* sf = slf + s * 15;
        int b1 = gbody[si[0]], b2 = gbody[si[1]], cdim = si[4];
        int ndim = (cdim == 1) ? 1 : 2 * (cdim - 1);
        // contact friction (collision_core.contact_params): higher-priority geom, else elementwise max
        float fr3[3];
        for (int k = 0; k < 3; k++) {
            float a = gfw[si[0] * 3 + k], b = gfw[si[1] * 3 + k];
            fr3[k] = (si[5] == 0) ? a : ((si[5] == 1) ? b : metal::max(a, b));
        }
        float fr5[5] = {fr3[0], fr3[0], fr3[1], fr3[2], fr3[2]};
        for (int k = 0; k < 5; k++) fr5[k] = metal::max(fr5[k], FL(1e-5));
        float inv = biw[b1] + biw[b2];
        if (cdim > 1) inv = (inv + fr5[0] * fr5[0] * inv) * FL(2) * fr5[0] * fr5[0] * isc * isc;
        const device float* o = ci + c * 13;
        float off1[3], off2[3], f0[3], f1[3], f2[3];
        int r1 = broot[b1], r2 = broot[b2];
        for (int k = 0; k < 3; k++) {
            off1[k] = o[1 + k] - sc[r1 * 3 + k]; off2[k] = o[1 + k] - sc[r2 * 3 + k];
            f0[k] = o[4 + k]; f1[k] = o[7 + k]; f2[k] = o[10 + k];
        }
        float vel[10];
        for (int dd = 0; dd < 10; dd++) vel[dd] = FL(0);
        for (int i = 0; i < nv; i++) {
            float ang[3] = {cd[i * 6], cd[i * 6 + 1], cd[i * 6 + 2]};
            float x1[3], x2[3];
            cross3(ang, off1, x1);
            cross3(ang, off2, x2);
            float a1 = anc[b1 * nv + i], a2 = anc[b2 * nv + i];
            float jp[3], jr[3];
            for (int k = 0; k < 3; k++) {
                float lin1 = cd[i * 6 + 3 + k] + x1[k], lin2 = cd[i * 6 + 3 + k] + x2[k];
                jp[k] = lin2 * a2 - lin1 * a1;
                jr[k] = ang[k] * a2 - ang[k] * a1;
            }
            float J0 = dot3(jp, f0);
            float Ji[5] = {dot3(jp, f1), dot3(jp, f2), dot3(jr, f0), dot3(jr, f1), dot3(jr, f2)};
            for (int dd = 0; dd < rpc; dd++) {
                float val;
                if (rpc == 1 || cdim == 1) {
                    val = J0;
                } else {
                    int d2 = dd / 2 + 1;
                    float sg = fr5[d2 - 1] * (FL(1) - FL(2) * FL(dd & 1));
                    val = J0 + sg * Ji[d2 - 1];
                }
                Jw[(base + dd * C + c) * nv + i] = val;
                vel[dd] += val * qv[i];
            }
        }
        float pos = o[0] - sf[1];
        float sim[5] = {sf[9], sf[10], sf[11], sf[12], sf[13]};
        for (int dd = 0; dd < rpc; dd++) {
            int r = base + dd * C + c;
            float Dr, ar;
            efc_row(pos, pos, inv, sf[7], sf[8], sim, vel[dd], timestep, refsafe, Dr, ar);
            Dw[r] = Dr; arw[r] = ar; flw[r] = FL(0);
            tw[r] = (cdim == 1) ? T_FRICTIONLESS : T_PYRAMIDAL;
            mw[r] = (pos < FL(0) && dd < ndim) ? 1 : 0;
        }
    }
"""

CONTACT_INPUTS = ["qpos", "qvel", "xpos", "xmat", "cdof", "scom", "sint", "sflt", "gfr", "binv", "dinv"]
# sint header (int32): nf, nl, C, rpc, zero_unused, disabled, (unused), nv, nb, ng, S, then offsets of gbody, sli, broot,
# fdof, lint (into sint) and gpos, gmat, gsize, slf, anc, fprm, lprm (into sflt); sflt[0:2] = timestep, refsafe
CONTACT_SINT_HEADER = 24
CONTACT_SFLT_HEADER = 3


# ------------------------------------------------------------------------------------------------------------------
# SMOOTH_SOURCE: mjb_smooth.forward_smooth for one world per thread: kinematics (free / hinge / slide), comPos,
# cinert, cdof, CRB mass matrix (+ armature), comVel, RNE bias, actuation (fixed/affine gain and bias, ctrl and force
# clamps), passive damping, qfrc_smooth and qacc_smooth = M^-1 qfrc_smooth (dense Cholesky). Same order of
# operations as the op version wherever it matters for rounding.
# Inputs : qpos (W,nq), qvel (W,nv), ctrl (W,max(nu,1)), sint, sflt (static tables, layout SMOOTH_SINT below)
#          ipos (Wi,nb,3) body_ipos per world (row w % Wi; the sflt body_ipos table is not read)
# Outputs: see SMOOTH_OUTPUTS (W-major; xmat/ximat as 9 floats; actuator_force (W,max(nu,1)));
#          scratch crb (W,nb,10), cfrc (W,nb,12) = cacc, cfrc; chol (W,nv,nv)
# ------------------------------------------------------------------------------------------------------------------
SMOOTH_INT_TABLES = ["parent", "jntadr", "jntnum", "dofadr", "dofnum", "rootid", "jtype", "jqadr", "jdadr", "jbody",
                     "dof_bodyid", "dof_jntid", "anc_ptr", "anc_idx", "act_dof", "act_qadr", "gaintype", "biastype",
                     "ctrllim", "forcelim"]
SMOOTH_FLT_TABLES = ["body_pos", "body_quat", "body_ipos", "body_imat", "mass", "inertia", "subtreemass", "jnt_pos",
                     "jnt_axis", "qpos0", "armature", "damping", "gear", "gainprm", "biasprm", "ctrlrange", "forcerange",
                     "gravity"]
# sint header: [0] nb, [1] njnt, [2] nv, [3] nq, [4] nu, [5] gravity on, [6] actuation on, [7] clampctrl on,
# [8] damper on; [16 + k] offset (into sint) of SMOOTH_INT_TABLES[k]; [40 + k] offset (into sflt) of SMOOTH_FLT_TABLES[k]
SMOOTH_SINT_HEADER = 64

SMOOTH_HEADER = r"""
#define FL(v) ((float)(v))
inline void sm_quat2mat(const thread float* q, thread float* m) {
    float w = q[0], x = q[1], y = q[2], z = q[3];
    float ww = w * w, xx = x * x, yy = y * y, zz = z * z;
    m[0] = ww + xx - yy - zz; m[1] = FL(2) * (x * y - w * z); m[2] = FL(2) * (x * z + w * y);
    m[3] = FL(2) * (x * y + w * z); m[4] = ww - xx + yy - zz; m[5] = FL(2) * (y * z - w * x);
    m[6] = FL(2) * (x * z - w * y); m[7] = FL(2) * (y * z + w * x); m[8] = ww - xx - yy + zz;
}
inline void sm_quat_mul(const thread float* a, const thread float* b, thread float* o) {
    float aw = a[0], ax = a[1], ay = a[2], az = a[3], bw = b[0], bx = b[1], by = b[2], bz = b[3];
    o[0] = aw * bw - ax * bx - ay * by - az * bz;
    o[1] = aw * bx + ax * bw + ay * bz - az * by;
    o[2] = aw * by - ax * bz + ay * bw + az * bx;
    o[3] = aw * bz + ax * by - ay * bx + az * bw;
}
inline void sm_rot(const thread float* v, const thread float* q, thread float* o) {
    float m[9];
    sm_quat2mat(q, m);
    for (int i = 0; i < 3; i++) o[i] = m[i * 3] * v[0] + m[i * 3 + 1] * v[1] + m[i * 3 + 2] * v[2];
}
inline void sm_qnorm(thread float* q) {
    float n = metal::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    if (n < FL(1e-15)) { q[0] = FL(1); q[1] = FL(0); q[2] = FL(0); q[3] = FL(0); }
    else { q[0] = q[0] / n; q[1] = q[1] / n; q[2] = q[2] / n; q[3] = q[3] / n; }
}
inline void sm_cross(const thread float* a, const thread float* b, thread float* o) {
    o[0] = a[1] * b[2] - a[2] * b[1]; o[1] = a[2] * b[0] - a[0] * b[2]; o[2] = a[0] * b[1] - a[1] * b[0];
}
inline void sm_mul_inert_vec(const thread float* i, const thread float* v, thread float* o) {
    o[0] = i[0] * v[0] + i[3] * v[1] + i[4] * v[2] - i[8] * v[4] + i[7] * v[5];
    o[1] = i[3] * v[0] + i[1] * v[1] + i[5] * v[2] + i[8] * v[3] - i[6] * v[5];
    o[2] = i[4] * v[0] + i[5] * v[1] + i[2] * v[2] - i[7] * v[3] + i[6] * v[4];
    o[3] = i[8] * v[1] - i[7] * v[2] + i[9] * v[3];
    o[4] = i[6] * v[2] - i[8] * v[0] + i[9] * v[4];
    o[5] = i[7] * v[0] - i[6] * v[1] + i[9] * v[5];
}
// mju_crossMotion: vel x v
inline void sm_cross_motion(const thread float* vel, const thread float* v, thread float* o) {
    float a[3], b[3], c[3];
    sm_cross(vel, v, a);
    sm_cross(vel, v + 3, b);
    sm_cross(vel + 3, v, c);
    for (int k = 0; k < 3; k++) { o[k] = a[k]; o[3 + k] = b[k] + c[k]; }
}
// mju_crossForce: vel x* f
inline void sm_cross_force(const thread float* vel, const thread float* f, thread float* o) {
    float a[3], b[3], c[3];
    sm_cross(vel, f, a);
    sm_cross(vel + 3, f + 3, b);
    sm_cross(vel, f + 3, c);
    for (int k = 0; k < 3; k++) { o[k] = a[k] + b[k]; o[3 + k] = c[k]; }
}
inline float sm_clip(float v, float lo, float hi) { return metal::min(metal::max(v, lo), hi); }
"""

SMOOTH_SOURCE = r"""
    uint w = thread_position_in_grid.x;
    const int W = qpos_shape[0];
    if ((int)w >= W) return;
    const int nb = sint[0], nj = sint[1], nv = sint[2], nq = sint[3], nu = sint[4];
    const bool grav_on = sint[5] != 0, act_on = sint[6] != 0, clamp_on = sint[7] != 0, damp_on = sint[8] != 0;
    const int nua = nu > 0 ? nu : 1;
    const device int* parent = sint + sint[16];
    const device int* jntadr = sint + sint[17];
    const device int* jntnum = sint + sint[18];
    const device int* dofadr = sint + sint[19];
    const device int* dofnum = sint + sint[20];
    const device int* rootid = sint + sint[21];
    const device int* jtype = sint + sint[22];
    const device int* jqadr = sint + sint[23];
    const device int* jdadr = sint + sint[24];
    const device int* jbody = sint + sint[25];
    const device int* dof_bodyid = sint + sint[26];
    const device int* dof_jntid = sint + sint[27];
    const device int* anc_ptr = sint + sint[28];
    const device int* anc_idx = sint + sint[29];
    const device int* act_dof = sint + sint[30];
    const device int* act_qadr = sint + sint[31];
    const device int* gaintype = sint + sint[32];
    const device int* biastype = sint + sint[33];
    const device int* ctrllim = sint + sint[34];
    const device int* forcelim = sint + sint[35];
    const device float* body_pos = sflt + sint[40];
    const device float* body_quat = sflt + sint[41];
    const device float* body_ipos = sflt + sint[42];
    const device float* body_imat = sflt + sint[43];
    const device float* mass = sflt + sint[44];
    const device float* inertia = sflt + sint[45];
    const device float* subtreemass = sflt + sint[46];
    const device float* jnt_pos = sflt + sint[47];
    const device float* jnt_axis = sflt + sint[48];
    const device float* qpos0 = sflt + sint[49];
    const device float* armature = sflt + sint[50];
    const device float* damping = sflt + sint[51];
    const device float* gear = sflt + sint[52];
    const device float* gainprm = sflt + sint[53];
    const device float* biasprm = sflt + sint[54];
    const device float* ctrlrange = sflt + sint[55];
    const device float* forcerange = sflt + sint[56];
    const device float* gravity = sflt + sint[57];
    const int FREE = 0, SLIDE = 2, HINGE = 3;

    // per-world body_ipos (domain randomization: COM offset); one row = shared by all worlds
    const device float* ipw = ipos + (size_t)(w % ipos_shape[0]) * nb * 3;
    const device float* qp = qpos + (size_t)w * nq;
    const device float* qv = qvel + (size_t)w * nv;
    const device float* ct = ctrl + (size_t)w * nua;
    device float* XP = xpos + (size_t)w * nb * 3;
    device float* XQ = xquat + (size_t)w * nb * 4;
    device float* XM = xmat + (size_t)w * nb * 9;
    device float* XI = xipos + (size_t)w * nb * 3;
    device float* XIM = ximat + (size_t)w * nb * 9;
    device float* XA = xanchor + (size_t)w * nj * 3;
    device float* XX = xaxis + (size_t)w * nj * 3;
    device float* SC = subtree_com + (size_t)w * nb * 3;
    device float* CI = cinert + (size_t)w * nb * 10;
    device float* CD = cdof + (size_t)w * nv * 6;
    device float* Mw = M + (size_t)w * nv * nv;
    device float* CV = cvel + (size_t)w * nb * 6;
    device float* CDD = cdof_dot + (size_t)w * nv * 6;
    device float* BI = qfrc_bias + (size_t)w * nv;
    device float* PA = qfrc_passive + (size_t)w * nv;
    device float* AC = qfrc_actuator + (size_t)w * nv;
    device float* AF = actuator_force + (size_t)w * nua;
    device float* SM = qfrc_smooth + (size_t)w * nv;
    device float* QA = qacc_smooth + (size_t)w * nv;
    device float* CR = crb + (size_t)w * nb * 10;
    device float* CF = cfrc + (size_t)w * nb * 12;
    device float* L = chol + (size_t)w * nv * nv;

    // ---- kinematics ------------------------------------------------------------------------------------------
    for (int k = 0; k < 3; k++) XP[k] = FL(0);
    XQ[0] = FL(1); XQ[1] = FL(0); XQ[2] = FL(0); XQ[3] = FL(0);
    for (int b = 1; b < nb; b++) {
        int ja = jntadr[b], jn = jntnum[b];
        float p[3], q[4];
        if (jn == 1 && jtype[ja] == FREE) {
            int qa = jqadr[ja];
            for (int k = 0; k < 3; k++) p[k] = qp[qa + k];
            for (int k = 0; k < 4; k++) q[k] = qp[qa + 3 + k];
            sm_qnorm(q);
            for (int k = 0; k < 3; k++) { XA[ja * 3 + k] = p[k]; XX[ja * 3 + k] = jnt_axis[ja * 3 + k]; }
        } else {
            int pid = parent[b];
            float bp[3] = {body_pos[b * 3], body_pos[b * 3 + 1], body_pos[b * 3 + 2]};
            float bq[4] = {body_quat[b * 4], body_quat[b * 4 + 1], body_quat[b * 4 + 2], body_quat[b * 4 + 3]};
            if (pid) {
                float pq[4] = {XQ[pid * 4], XQ[pid * 4 + 1], XQ[pid * 4 + 2], XQ[pid * 4 + 3]};
                float r[3];
                sm_rot(bp, pq, r);
                for (int k = 0; k < 3; k++) p[k] = XP[pid * 3 + k] + r[k];
                sm_quat_mul(pq, bq, q);
            } else {
                for (int k = 0; k < 3; k++) p[k] = bp[k];
                for (int k = 0; k < 4; k++) q[k] = bq[k];
            }
            for (int j = ja; j < ja + jn; j++) {
                int qa = jqadr[j];
                float jax[3] = {jnt_axis[j * 3], jnt_axis[j * 3 + 1], jnt_axis[j * 3 + 2]};
                float jps[3] = {jnt_pos[j * 3], jnt_pos[j * 3 + 1], jnt_pos[j * 3 + 2]};
                float ax[3], anc[3];
                sm_rot(jax, q, ax);
                sm_rot(jps, q, anc);
                for (int k = 0; k < 3; k++) anc[k] = anc[k] + p[k];
                if (jtype[j] == SLIDE) {
                    float dq = qp[qa] - qpos0[qa];
                    for (int k = 0; k < 3; k++) p[k] = p[k] + ax[k] * dq;
                } else if (jtype[j] == HINGE) {
                    float ang = qp[qa] - qpos0[qa];
                    float s = metal::precise::sin(ang * FL(0.5)), c = metal::precise::cos(ang * FL(0.5));
                    float ql[4] = {c, jax[0] * s, jax[1] * s, jax[2] * s};
                    float qn[4];
                    sm_quat_mul(q, ql, qn);
                    for (int k = 0; k < 4; k++) q[k] = qn[k];
                    float t[3];
                    sm_rot(jps, q, t);
                    for (int k = 0; k < 3; k++) p[k] = anc[k] - t[k];
                }
                for (int k = 0; k < 3; k++) { XA[j * 3 + k] = anc[k]; XX[j * 3 + k] = ax[k]; }
            }
            sm_qnorm(q);
        }
        for (int k = 0; k < 3; k++) XP[b * 3 + k] = p[k];
        for (int k = 0; k < 4; k++) XQ[b * 4 + k] = q[k];
    }
    for (int b = 0; b < nb; b++) {
        float q[4] = {XQ[b * 4], XQ[b * 4 + 1], XQ[b * 4 + 2], XQ[b * 4 + 3]};
        float m[9];
        sm_quat2mat(q, m);
        for (int k = 0; k < 9; k++) XM[b * 9 + k] = m[k];
        if (b == 0) {
            for (int k = 0; k < 3; k++) XI[k] = FL(0);
            for (int k = 0; k < 9; k++) XIM[k] = (k % 4 == 0) ? FL(1) : FL(0);
            continue;
        }
        for (int i = 0; i < 3; i++) {
            float e = m[i * 3] * ipw[b * 3] + m[i * 3 + 1] * ipw[b * 3 + 1] + m[i * 3 + 2] * ipw[b * 3 + 2];
            XI[b * 3 + i] = XP[b * 3 + i] + e;
            for (int k = 0; k < 3; k++)
                XIM[b * 9 + i * 3 + k] = m[i * 3] * body_imat[b * 9 + k] + m[i * 3 + 1] * body_imat[b * 9 + 3 + k]
                                         + m[i * 3 + 2] * body_imat[b * 9 + 6 + k];
        }
    }

    // ---- comPos: subtree com, cinert, cdof --------------------------------------------------------------------
    for (int b = 0; b < nb; b++) for (int k = 0; k < 3; k++) SC[b * 3 + k] = XI[b * 3 + k] * mass[b];
    for (int b = nb - 1; b > 0; b--) for (int k = 0; k < 3; k++) SC[parent[b] * 3 + k] += SC[b * 3 + k];
    for (int b = 0; b < nb; b++) {
        float st = subtreemass[b];
        for (int k = 0; k < 3; k++) SC[b * 3 + k] = (st >= FL(1e-15)) ? SC[b * 3 + k] / st : XI[b * 3 + k];
    }
    for (int k = 0; k < 10; k++) CI[k] = FL(0);
    for (int b = 1; b < nb; b++) {
        int rb = rootid[b];
        float dx = XI[b * 3] - SC[rb * 3], dy = XI[b * 3 + 1] - SC[rb * 3 + 1], dz = XI[b * 3 + 2] - SC[rb * 3 + 2];
        float rot[9];
        for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
            float s = FL(0);
            for (int k = 0; k < 3; k++) s += (XIM[b * 9 + i * 3 + k] * inertia[b * 3 + k]) * XIM[b * 9 + j * 3 + k];
            rot[i * 3 + j] = s;
        }
        float m = mass[b];
        device float* ci = CI + b * 10;
        ci[0] = rot[0] + m * (dy * dy + dz * dz); ci[1] = rot[4] + m * (dx * dx + dz * dz);
        ci[2] = rot[8] + m * (dx * dx + dy * dy);
        ci[3] = rot[1] - m * dx * dy; ci[4] = rot[2] - m * dx * dz; ci[5] = rot[5] - m * dy * dz;
        ci[6] = m * dx; ci[7] = m * dy; ci[8] = m * dz; ci[9] = m;
    }
    for (int j = 0; j < nj; j++) {
        int b = jbody[j], da = jdadr[j], rb = rootid[b];
        float off[3] = {SC[rb * 3] - XA[j * 3], SC[rb * 3 + 1] - XA[j * 3 + 1], SC[rb * 3 + 2] - XA[j * 3 + 2]};
        if (jtype[j] == FREE) {
            for (int c = 0; c < 3; c++) for (int k = 0; k < 6; k++) CD[(da + c) * 6 + k] = (k == 3 + c) ? FL(1) : FL(0);
            for (int c = 0; c < 3; c++) {
                float ax[3] = {XM[b * 9 + c], XM[b * 9 + 3 + c], XM[b * 9 + 6 + c]}, cr[3];
                sm_cross(ax, off, cr);
                for (int k = 0; k < 3; k++) { CD[(da + 3 + c) * 6 + k] = ax[k]; CD[(da + 3 + c) * 6 + 3 + k] = cr[k]; }
            }
        } else if (jtype[j] == SLIDE) {
            for (int k = 0; k < 3; k++) { CD[da * 6 + k] = FL(0); CD[da * 6 + 3 + k] = XX[j * 3 + k]; }
        } else {
            float ax[3] = {XX[j * 3], XX[j * 3 + 1], XX[j * 3 + 2]}, cr[3];
            sm_cross(ax, off, cr);
            for (int k = 0; k < 3; k++) { CD[da * 6 + k] = ax[k]; CD[da * 6 + 3 + k] = cr[k]; }
        }
    }

    // ---- CRB mass matrix -----------------------------------------------------------------------------------
    for (int b = 0; b < nb; b++) for (int k = 0; k < 10; k++) CR[b * 10 + k] = CI[b * 10 + k];
    for (int b = nb - 1; b > 0; b--) {
        int p = parent[b];
        if (p > 0) for (int k = 0; k < 10; k++) CR[p * 10 + k] += CR[b * 10 + k];
    }
    for (int i = 0; i < nv * nv; i++) Mw[i] = FL(0);
    for (int i = 0; i < nv; i++) {
        float cri[10], cdi[6], buf[6];
        int bi = dof_bodyid[i];
        for (int k = 0; k < 10; k++) cri[k] = CR[bi * 10 + k];
        for (int k = 0; k < 6; k++) cdi[k] = CD[i * 6 + k];
        sm_mul_inert_vec(cri, cdi, buf);
        for (int a = anc_ptr[i]; a < anc_ptr[i + 1]; a++) {
            int j = anc_idx[a];
            float s = FL(0);
            for (int k = 0; k < 6; k++) s += CD[j * 6 + k] * buf[k];
            Mw[i * nv + j] = s;
            Mw[j * nv + i] = s;
        }
        Mw[i * nv + i] = Mw[i * nv + i] + armature[i];
    }

    // ---- comVel + cdof_dot ---------------------------------------------------------------------------------
    for (int k = 0; k < 6; k++) CV[k] = FL(0);
    for (int b = 1; b < nb; b++) {
        float v[6];
        int pb = parent[b];
        for (int k = 0; k < 6; k++) v[k] = CV[pb * 6 + k];
        int da = dofadr[b], dn = dofnum[b];
        int j = 0;
        while (j < dn) {
            int dd = da + j;
            if (jtype[dof_jntid[dd]] == FREE) {
                float t[6];
                for (int k = 0; k < 6; k++)
                    t[k] = (qv[dd] * CD[dd * 6 + k] + qv[dd + 1] * CD[(dd + 1) * 6 + k]) + qv[dd + 2] * CD[(dd + 2) * 6 + k];
                for (int k = 0; k < 6; k++) v[k] = v[k] + t[k];
                for (int c = 0; c < 3; c++) for (int k = 0; k < 6; k++) CDD[(dd + c) * 6 + k] = FL(0);
                for (int c = 0; c < 3; c++) {
                    float cdv[6], o[6];
                    for (int k = 0; k < 6; k++) cdv[k] = CD[(dd + 3 + c) * 6 + k];
                    sm_cross_motion(v, cdv, o);
                    for (int k = 0; k < 6; k++) CDD[(dd + 3 + c) * 6 + k] = o[k];
                }
                for (int k = 0; k < 6; k++)
                    t[k] = (qv[dd + 3] * CD[(dd + 3) * 6 + k] + qv[dd + 4] * CD[(dd + 4) * 6 + k]) + qv[dd + 5] * CD[(dd + 5) * 6 + k];
                for (int k = 0; k < 6; k++) v[k] = v[k] + t[k];
                j += 6;
            } else {
                float cdv[6], o[6];
                for (int k = 0; k < 6; k++) cdv[k] = CD[dd * 6 + k];
                sm_cross_motion(v, cdv, o);
                for (int k = 0; k < 6; k++) { CDD[dd * 6 + k] = o[k]; v[k] = v[k] + qv[dd] * cdv[k]; }
                j += 1;
            }
        }
        for (int k = 0; k < 6; k++) CV[b * 6 + k] = v[k];
    }

    // ---- RNE: bias = C(q, v) + g ---------------------------------------------------------------------------
    for (int k = 0; k < 12; k++) CF[k] = FL(0);
    if (grav_on) for (int k = 0; k < 3; k++) CF[3 + k] = -gravity[k];
    for (int b = 1; b < nb; b++) {
        float a[6];
        int pb = parent[b], da = dofadr[b], dn = dofnum[b];
        for (int k = 0; k < 6; k++) a[k] = CF[pb * 12 + k];
        if (dn) {
            for (int k = 0; k < 6; k++) {
                float t = qv[da] * CDD[da * 6 + k];
                for (int d = da + 1; d < da + dn; d++) t += qv[d] * CDD[d * 6 + k];
                a[k] = a[k] + t;
            }
        }
        float ci[10], cv[6], m1[6], m2[6], cf[6];
        for (int k = 0; k < 10; k++) ci[k] = CI[b * 10 + k];
        for (int k = 0; k < 6; k++) cv[k] = CV[b * 6 + k];
        sm_mul_inert_vec(ci, a, m1);
        sm_mul_inert_vec(ci, cv, m2);
        sm_cross_force(cv, m2, cf);
        for (int k = 0; k < 6; k++) { CF[b * 12 + k] = a[k]; CF[b * 12 + 6 + k] = m1[k] + cf[k]; }
    }
    for (int k = 0; k < 6; k++) CF[6 + k] = FL(0);
    for (int b = nb - 1; b > 0; b--) {
        int p = parent[b];
        if (p) for (int k = 0; k < 6; k++) CF[p * 12 + 6 + k] += CF[b * 12 + 6 + k];
    }
    for (int i = 0; i < nv; i++) {
        int bi = dof_bodyid[i];
        float s = FL(0);
        for (int k = 0; k < 6; k++) s += CD[i * 6 + k] * CF[bi * 12 + 6 + k];
        BI[i] = s;
    }

    // ---- actuation, passive, smooth force ------------------------------------------------------------------
    for (int i = 0; i < nv; i++) AC[i] = FL(0);
    for (int a = 0; a < nua; a++) AF[a] = FL(0);
    if (act_on) {
        for (int a = 0; a < nu; a++) {
            float u = ct[a];
            if (clamp_on && ctrllim[a]) u = sm_clip(u, ctrlrange[a * 2], ctrlrange[a * 2 + 1]);
            float g = gear[a];
            float length = g * qp[act_qadr[a]], vel = g * qv[act_dof[a]];
            const device float* gp = gainprm + a * 3;
            const device float* bp = biasprm + a * 3;
            float gain = (gaintype[a] == 0) ? gp[0] : gp[0] + gp[1] * length + gp[2] * vel;
            float bias = (biastype[a] == 0) ? FL(0) : bp[0] + bp[1] * length + bp[2] * vel;
            float force = gain * u + bias;
            if (forcelim[a]) force = sm_clip(force, forcerange[a * 2], forcerange[a * 2 + 1]);
            AF[a] = force;
            AC[act_dof[a]] += force * g;
        }
    }
    for (int i = 0; i < nv; i++) {
        PA[i] = damp_on ? FL(0) - damping[i] * qv[i] : FL(0);
        SM[i] = (PA[i] - BI[i]) + AC[i];
    }

    // ---- qacc_smooth = M^-1 qfrc_smooth (dense Cholesky) ---------------------------------------------------
    for (int i = 0; i < nv; i++) for (int j = 0; j <= i; j++) {
        float s = Mw[i * nv + j];
        for (int k = 0; k < j; k++) s -= L[i * nv + k] * L[j * nv + k];
        if (i == j) L[i * nv + i] = metal::sqrt(s);
        else L[i * nv + j] = s / L[j * nv + j];
    }
    for (int i = 0; i < nv; i++) {
        float s = SM[i];
        for (int k = 0; k < i; k++) s -= L[i * nv + k] * QA[k];
        QA[i] = s / L[i * nv + i];
    }
    for (int i = nv - 1; i >= 0; i--) {
        float s = QA[i];
        for (int k = i + 1; k < nv; k++) s -= L[k * nv + i] * QA[k];
        QA[i] = s / L[i * nv + i];
    }
"""

SMOOTH_INPUTS = ["qpos", "qvel", "ctrl", "sint", "sflt", "ipos"]
SMOOTH_OUTPUTS = ["xpos", "xquat", "xmat", "xipos", "ximat", "xanchor", "xaxis", "subtree_com", "cinert", "cdof", "M",
                  "cvel", "cdof_dot", "qfrc_bias", "qfrc_passive", "qfrc_actuator", "actuator_force", "qfrc_smooth",
                  "qacc_smooth", "crb", "cfrc", "chol"]


# ------------------------------------------------------------------------------------------------------------------
import numpy as np  # noqa: E402


def run(x, name, source, header, input_names, inputs, outputs, threads, lanes=1):
    """MLX: Metal kernel (compiled once per name), grid threads * lanes in threadgroups of min(.., 32); NumPy: the
    same text as C++ on the CPU (kshim); SIMD kernels (lanes > 1) run with every lane emulated by a C++ thread."""
    nbuf = len(inputs)+len(outputs)+sum(f"{n}_shape" in source for n in input_names)
    if nbuf > 31:
        raise ValueError(f"{name}: {nbuf} buffers, Metal allows 31 per kernel")
    if x.name == "mlx":
        mx = x.m
        cache = run.__dict__.setdefault("cache", {})
        if name not in cache:
            cache[name] = mx.fast.metal_kernel(name=name, input_names=input_names, output_names=[o[0] for o in outputs],
                                               source=source, header=header)
        outs = cache[name](inputs=inputs, grid=(threads*lanes, 1, 1), threadgroup=(min(threads*lanes, 32), 1, 1),
                           output_shapes=[o[1] for o in outputs],
                           output_dtypes=[mx.int32 if o[2] == "i" else mx.float32 for o in outputs])
        return dict(zip([o[0] for o in outputs], outs))
    from . import kshim
    return kshim.run(name, source, header, dict(zip(input_names, inputs)), outputs, threads*lanes,
                     fp64=np.dtype(x.dtype) == np.float64, lanes=lanes)


def pack_tables(header_size, head, ints, flts, int_slot, flt_slot, flt_head=()):
    """Pack static int tables into one int32 array (header + data) and float tables into one float64 array.
    head: header values from index 0; offsets of ints[k] go to int_slot + k (into the int array) and of flts[k] to
    flt_slot + k (into the float array, after flt_head)."""
    hdr = np.zeros(header_size, np.int64)
    hdr[:len(head)] = head
    pos = header_size
    for k, a in enumerate(ints):
        hdr[int_slot+k] = pos
        pos += np.asarray(a).size
    fpos = len(flt_head)
    for k, a in enumerate(flts):
        hdr[flt_slot+k] = fpos
        fpos += np.asarray(a).size
    assert int_slot+len(ints) <= header_size and flt_slot+len(flts) <= header_size
    sint = np.concatenate([hdr]+[np.asarray(a, np.int64).ravel() for a in ints]).astype(np.int32)
    sflt = np.concatenate([np.asarray(flt_head, np.float64)]+[np.asarray(a, np.float64).ravel() for a in flts])
    return sint, sflt


# ------------------------------------------------------------------------------------------------------------------
# INTEGRATE_SOURCE: mjb_smooth.integrate for one world per thread (mujoco_warp implicitfast / Euler):
#   rhs = M qacc;  H = M - h diag(qDeriv) (implicitfast; qDeriv = actuator kv gear^2 where the force is not clamped,
#   minus damping), M + h diag(damping) (Euler with implicit damping) or M;  qacc' = H^-1 rhs;  v = qvel + h qacc';
#   qpos: free joints integrate position and rotate the normalised quaternion by h*omega, hinge/slide add h*v.
# Inputs : qpos (W,nq), qvel (W,nv), M (W,nv,nv), qacc (W,nv), force = actuator_force (W,max(nu,1)), sint, sflt
# Outputs: qpos_out (W,nq), qvel_out (W,nv), scratch H (W,nv,nv), tmp (W,2,nv)
# sint header: [0] nq, [1] nv, [2] njnt, [3] nu, [4] mode (0 implicitfast, 1 Euler + implicit damping, 2 Euler),
#   [5] actuation on, [6] damper on; [16 + k] offsets of INTEGRATE_INT_TABLES (into sint), [32 + k] offsets of
#   INTEGRATE_FLT_TABLES (into sflt); sflt[0] = timestep
# ------------------------------------------------------------------------------------------------------------------
INTEGRATE_INT_TABLES = ["jtype", "jqadr", "jdadr", "act_dof", "forcelim"]
INTEGRATE_FLT_TABLES = ["damping", "kv_g2", "forcerange"]
INTEGRATE_SINT_HEADER = 48

INTEGRATE_SOURCE = r"""
    uint w = thread_position_in_grid.x;
    const int W = qpos_shape[0];
    if ((int)w >= W) return;
    const int nq = sint[0], nv = sint[1], nj = sint[2], nu = sint[3], mode = sint[4];
    const bool act_on = sint[5] != 0, damp_on = sint[6] != 0;
    const int nua = nu > 0 ? nu : 1;
    const device int* jtype = sint + sint[16];
    const device int* jqadr = sint + sint[17];
    const device int* jdadr = sint + sint[18];
    const device int* act_dof = sint + sint[19];
    const device int* forcelim = sint + sint[20];
    const device float* damping = sflt + sint[32];
    const device float* kv_g2 = sflt + sint[33];
    const device float* forcerange = sflt + sint[34];
    const float h = sflt[0];

    const device float* qp = qpos + (size_t)w * nq;
    const device float* qv = qvel + (size_t)w * nv;
    const device float* Mw = M + (size_t)w * nv * nv;
    const device float* qa = qacc + (size_t)w * nv;
    const device float* fo = force + (size_t)w * nua;
    device float* qpo = qpos_out + (size_t)w * nq;
    device float* qvo = qvel_out + (size_t)w * nv;
    device float* Hw = H + (size_t)w * nv * nv;
    device float* rhs = tmp + (size_t)w * 2 * nv;
    device float* dq = rhs + nv;

    // rhs = M qacc
    for (int i = 0; i < nv; i++) {
        float s = FL(0);
        for (int j = 0; j < nv; j++) s += Mw[i * nv + j] * qa[j];
        rhs[i] = s;
    }
    // H = M with the diagonal modified (dq holds the diagonal term)
    for (int i = 0; i < nv; i++) dq[i] = FL(0);
    if (mode == 0) {
        if (act_on) for (int a = 0; a < nu; a++) {
            bool ok = !forcelim[a] || (fo[a] > forcerange[a * 2] && fo[a] < forcerange[a * 2 + 1]);
            if (ok) dq[act_dof[a]] += kv_g2[a];
        }
        if (damp_on) for (int i = 0; i < nv; i++) dq[i] = dq[i] - damping[i];
    }
    for (int i = 0; i < nv; i++) for (int j = 0; j <= i; j++) {
        float m = Mw[i * nv + j];
        if (i == j) {
            if (mode == 0) m = m - h * dq[i];
            else if (mode == 1) m = m + h * damping[i];
        }
        Hw[i * nv + j] = m;
    }
    // Cholesky in place (lower), solve H x = rhs into dq
    for (int i = 0; i < nv; i++) for (int j = 0; j <= i; j++) {
        float s = Hw[i * nv + j];
        for (int k = 0; k < j; k++) s -= Hw[i * nv + k] * Hw[j * nv + k];
        if (i == j) Hw[i * nv + i] = metal::sqrt(s);
        else Hw[i * nv + j] = s / Hw[j * nv + j];
    }
    for (int i = 0; i < nv; i++) {
        float s = rhs[i];
        for (int k = 0; k < i; k++) s -= Hw[i * nv + k] * dq[k];
        dq[i] = s / Hw[i * nv + i];
    }
    for (int i = nv - 1; i >= 0; i--) {
        float s = dq[i];
        for (int k = i + 1; k < nv; k++) s -= Hw[k * nv + i] * dq[k];
        dq[i] = s / Hw[i * nv + i];
    }
    for (int i = 0; i < nv; i++) qvo[i] = qv[i] + h * dq[i];
    // positions
    for (int j = 0; j < nj; j++) {
        int qa0 = jqadr[j], da = jdadr[j];
        if (jtype[j] == 0) {
            for (int k = 0; k < 3; k++) qpo[qa0 + k] = qp[qa0 + k] + h * qvo[da + k];
            float wv[3] = {qvo[da + 3], qvo[da + 4], qvo[da + 5]};
            float n = metal::sqrt(wv[0] * wv[0] + wv[1] * wv[1] + wv[2] * wv[2]);
            bool small = n < FL(1e-15);
            float dn = small ? FL(1) : n;
            float ax[3] = {wv[0] / dn, wv[1] / dn, wv[2] / dn};
            float ang = h * (small ? FL(0) : n);
            float s = metal::precise::sin(ang * FL(0.5)), c = metal::precise::cos(ang * FL(0.5));
            float qr[4] = {c, ax[0] * s, ax[1] * s, ax[2] * s};
            if (ang == FL(0)) { qr[0] = FL(1); qr[1] = FL(0); qr[2] = FL(0); qr[3] = FL(0); }
            float q[4] = {qp[qa0 + 3], qp[qa0 + 4], qp[qa0 + 5], qp[qa0 + 6]};
            float qn = metal::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
            if (qn < FL(1e-15)) { q[0] = FL(1); q[1] = FL(0); q[2] = FL(0); q[3] = FL(0); }
            else for (int k = 0; k < 4; k++) q[k] = q[k] / qn;
            float aw = q[0], ax_ = q[1], ay = q[2], az = q[3], bw = qr[0], bx = qr[1], by = qr[2], bz = qr[3];
            qpo[qa0 + 3] = aw * bw - ax_ * bx - ay * by - az * bz;
            qpo[qa0 + 4] = aw * bx + ax_ * bw + ay * bz - az * by;
            qpo[qa0 + 5] = aw * by - ax_ * bz + ay * bw + az * bx;
            qpo[qa0 + 6] = aw * bz + ax_ * by - ay * bx + az * bw;
        } else {
            qpo[qa0] = qp[qa0] + h * qvo[da];
        }
    }
"""
INTEGRATE_HEADER = "#define FL(v) ((float)(v))\n"
INTEGRATE_INPUTS = ["qpos", "qvel", "M", "qacc", "force", "sint", "sflt"]


# ------------------------------------------------------------------------------------------------------------------
# SOLVER_SIMD_SOURCE: the same Newton solve as SOLVER_SOURCE with one SIMD group (NLANE = 32 threads, one
# threadgroup) per world: grid = W * 32. Row loops, M v, J v, H = M + J'DJ (rows of H) and the Cholesky columns are
# strided over lanes; reductions use simd_sum (SUM); scalar logic (linesearch, convergence) is computed identically
# by every lane, so control flow is uniform within the group. Vector entry i is always owned by lane i % NLANE, so most
# vector updates are lane-local; BAR() (simdgroup_barrier on device memory) separates cross-lane reads from writes.
# Triangular solves keep the owned entries in registers (nv <= 32 * SOLVER_SIMD_MAXK). H and the first live J rows
# are copied to threadgroup memory (TGCAP floats, compile-time; see SOLVER_TG_ROWS) to cut device-memory traffic.
# Same inputs / outputs as SOLVER_SOURCE.
# ------------------------------------------------------------------------------------------------------------------
SOLVER_SIMD_MAXK = 4
SOLVER_SIMD_HEADER = r"""
#ifndef NLANE
#define NLANE 32
#define SUM(x) metal::simd_sum(x)
#define BAR() metal::simdgroup_barrier(metal::mem_flags::mem_device | metal::mem_flags::mem_threadgroup)
#define TG threadgroup
#define TG_ARRAY threadgroup
#endif
#define MAXK 4
"""
# live J rows cached in threadgroup memory (TGCAP = nv*nv + rows*nv floats, <= 8192). Measured on the M6 (G1, 4096
# worlds, r9): 0 rows 17.5 ms, 16 21.4, 32 26.3, 64 37.5, 128 58.4 -- more threadgroup memory lowers occupancy more
# than it saves, so only H is kept on chip.
SOLVER_TG_ROWS = 0
SOLVER_TG_MAXCAP = 8192      # 32 KB of threadgroup memory

SOLVER_SIMD_SOURCE = r"""
    const uint tid = thread_position_in_grid.x;
    const int W = M_shape[0];
    const int w = (int)(tid / NLANE), lane = (int)(tid % NLANE);
    if (w >= W) return;
    const int nv = M_shape[1];
    const int R = J_shape[1];
    const float tol = prm[0], ls_tol = prm[1], scale = prm[2];
    const int iterations = iprm[0], ls_iterations = iprm[1], warm = iprm[2];
    const float MAXVAL = 1e10f;
    const int T_FRICTION = 1;

    const device float* Mw = M + (size_t)w * nv * nv;
    const device float* qsw = qs + (size_t)w * nv;
    const device float* qasw = qas + (size_t)w * nv;
    const device float* wsw = ws + (size_t)w * nv;
    const device float* Jw = J + (size_t)w * R * nv;
    const device float* Dw = D + (size_t)w * R;
    const device float* arw = aref + (size_t)w * R;
    const device float* flw = fl + (size_t)w * R;
    const device int* tw = typ + (size_t)w * R;
    const device int* mw = msk + (size_t)w * R;
    device float* qa = qacc + (size_t)w * nv;
    device float* qc = qfrc_c + (size_t)w * nv;
    device float* fw = force + (size_t)w * R;
    device float* Hw = H + (size_t)w * nv * nv;
    device float* Ma = vec + (size_t)w * 6 * nv;
    device float* grad = Ma + nv;
    device float* Mgrad = grad + nv;
    device float* search = Mgrad + nv;
    device float* mv = search + nv;
    device float* Jaref = row + (size_t)w * 3 * R;
    device float* jv = Jaref + R;
    device float* quad = jv + R;
    device int* ix = ridx + (size_t)w * R;

    // live rows: every lane counts (uniform nl), lane 0 writes the index list
    int nl = 0;
    for (int r = 0; r < R; r++) if (mw[r]) { if (lane == 0) ix[nl] = r; nl++; }
    for (int r = lane; r < R; r += NLANE) { fw[r] = 0.f; quad[r] = 0.f; }
    for (int i = lane; i < nv; i += NLANE) qa[i] = warm ? wsw[i] : qasw[i];
    BAR();
    // on-chip copies: H (always) and the first ktg live J rows (the rest are read from device memory)
    TG_ARRAY float tgm[TGCAP];
    TG float* Hs = tgm;
    TG float* Jl = tgm + nv * nv;
    const int ktg = metal::min(nl, (TGCAP - nv * nv) / nv);
    for (int t = lane; t < ktg * nv; t += NLANE) Jl[t] = Jw[ix[t / nv] * nv + t % nv];
    BAR();
    #define JK(k, i) (((k) < ktg) ? Jl[(k) * nv + (i)] : Jw[ix[k] * nv + (i)])
    for (int k = lane; k < nl; k += NLANE) {
        int r = ix[k];
        float s = 0.f;
        for (int i = 0; i < nv; i++) s += JK(k, i) * qa[i];
        Jaref[r] = s - arw[r];
    }
    for (int i = lane; i < nv; i += NLANE) {
        float s = 0.f;
        for (int j = 0; j < nv; j++) s += Mw[i * nv + j] * qa[j];
        Ma[i] = s;
    }
    BAR();

    float cost = MAXVAL, gauss = 0.f;
    int niter_w = 0;

    #define UPDATE() { \
        float cpart = 0.f; \
        for (int k = lane; k < nl; k += NLANE) { \
            int r = ix[k]; \
            float f = 0.f, q = 0.f; \
            float Dr = Dw[r], x = Jaref[r]; \
            if (tw[r] == T_FRICTION) { \
                float fr = flw[r], rf = (Dr != 0.f) ? fr / Dr : 0.f; \
                if (x <= -rf) { f = fr; cpart += -fr * (0.5f * rf + x); } \
                else if (x >= rf) { f = -fr; cpart += -fr * (0.5f * rf - x); } \
                else { f = -Dr * x; q = 1.f; cpart += 0.5f * Dr * x * x; } \
            } else if (x < 0.f) { f = -Dr * x; q = 1.f; cpart += 0.5f * Dr * x * x; } \
            fw[r] = f; quad[r] = q; \
        } \
        float ccost = SUM(cpart); \
        BAR(); \
        float gpart = 0.f; \
        for (int i = lane; i < nv; i += NLANE) { \
            float s = 0.f; \
            for (int k = 0; k < nl; k++) { int r = ix[k]; float f = fw[r]; if (f != 0.f) s += JK(k, i) * f; } \
            qc[i] = s; \
            gpart += (Ma[i] - qsw[i]) * (qa[i] - qasw[i]); \
        } \
        gauss = 0.5f * SUM(gpart); \
        cost = ccost + gauss; \
    }

    // grad, H = M + J' diag(D quad) J (lower), Cholesky by columns, Mgrad = H^-1 grad (owned entries in registers)
    #define GRADIENT() { \
        for (int i = lane; i < nv; i += NLANE) grad[i] = Ma[i] - qsw[i] - qc[i]; \
        for (int i = lane; i < nv; i += NLANE) for (int j = 0; j <= i; j++) { \
            float s = Mw[i * nv + j]; \
            for (int k = 0; k < nl; k++) { \
                int r = ix[k]; \
                if (quad[r] == 0.f) continue; \
                float a = Dw[r] * JK(k, i); \
                if (a == 0.f) continue; \
                s += a * JK(k, j); \
            } \
            Hs[i * nv + j] = s; \
        } \
        BAR(); \
        for (int j = 0; j < nv; j++) { \
            float d = Hs[j * nv + j]; \
            for (int k = 0; k < j; k++) d -= Hs[j * nv + k] * Hs[j * nv + k]; \
            float Ljj = metal::sqrt(metal::max(d, 1e-15f)); \
            for (int i = j + 1 + lane; i < nv; i += NLANE) { \
                float s = Hs[i * nv + j]; \
                for (int k = 0; k < j; k++) s -= Hs[i * nv + k] * Hs[j * nv + k]; \
                Hs[i * nv + j] = s / Ljj; \
            } \
            BAR(); \
            if (lane == 0) Hs[j * nv + j] = Ljj; \
            BAR(); \
        } \
        float xr[MAXK]; \
        for (int i = 0; i < nv; i++) { \
            float part = 0.f; \
            for (int t = 0; t < MAXK; t++) { int k = lane + t * NLANE; if (k < i) part += Hs[i * nv + k] * xr[t]; } \
            float xi = (grad[i] - SUM(part)) / Hs[i * nv + i]; \
            if (i % NLANE == lane) xr[i / NLANE] = xi; \
        } \
        for (int i = nv - 1; i >= 0; i--) { \
            float part = 0.f; \
            for (int t = 0; t < MAXK; t++) { int k = lane + t * NLANE; if (k > i && k < nv) part += Hs[k * nv + i] * xr[t]; } \
            float yi = SUM((i % NLANE == lane) ? xr[i / NLANE] : 0.f); \
            float xi = (yi - SUM(part)) / Hs[i * nv + i]; \
            if (i % NLANE == lane) xr[i / NLANE] = xi; \
        } \
        for (int t = 0; t < MAXK; t++) { int k = lane + t * NLANE; if (k < nv) Mgrad[k] = xr[t]; } \
    }

    UPDATE();
    GRADIENT();
    for (int i = lane; i < nv; i += NLANE) search[i] = -Mgrad[i];
    BAR();

    for (int it = 0; it < iterations; it++) {
        float p_sn = 0.f, p_g1 = 0.f, p_g2 = 0.f;
        for (int i = lane; i < nv; i += NLANE) {
            float s = 0.f;
            for (int j = 0; j < nv; j++) s += Mw[i * nv + j] * search[j];
            mv[i] = s;
            p_sn += search[i] * search[i];
            p_g1 += search[i] * (Ma[i] - qsw[i]);
            p_g2 += 0.5f * search[i] * s;
        }
        for (int k = lane; k < nl; k += NLANE) {
            int r = ix[k];
            float s = 0.f;
            for (int i = 0; i < nv; i++) s += JK(k, i) * search[i];
            jv[r] = s;
        }
        float snorm2 = SUM(p_sn), qg1 = SUM(p_g1), qg2 = SUM(p_g2);
        float gtol = metal::max(tol * ls_tol * metal::sqrt(snorm2) * scale, 1e-6f);
        float qg0 = gauss;

        #define EVAL(alpha, oc, og, oh) { \
            float c_ = 0.f, g_ = 0.f, h_ = 0.f; \
            for (int k = lane; k < nl; k += NLANE) { \
                int r = ix[k]; \
                float Dr = Dw[r], xx = Jaref[r] + (alpha) * jv[r], jvD = jv[r] * Dr; \
                if (tw[r] == T_FRICTION) { \
                    float fr = flw[r], rf = (Dr != 0.f) ? fr / Dr : 0.f; \
                    if (xx > -rf && xx < rf) { c_ += 0.5f * Dr * xx * xx; g_ += jvD * xx; h_ += jv[r] * jvD; } \
                    else if (xx <= -rf) { c_ += fr * (-0.5f * rf - xx); g_ += -fr * jv[r]; } \
                    else { c_ += fr * (-0.5f * rf + xx); g_ += fr * jv[r]; } \
                } else if (xx < 0.f) { c_ += 0.5f * Dr * xx * xx; g_ += jvD * xx; h_ += jv[r] * jvD; } \
            } \
            c_ = SUM(c_); g_ = SUM(g_); h_ = SUM(h_); \
            float aq2 = (alpha) * qg2; \
            oc = (alpha) * aq2 + (alpha) * qg1 + qg0 + c_; \
            og = 2.f * aq2 + qg1 + g_; \
            oh = 2.f * qg2 + h_; \
        }

        float p0c, p0g, p0h;
        EVAL(0.f, p0c, p0g, p0h);
        float lo_a_in = (p0h != 0.f) ? -(p0g / p0h) : 0.f;
        float lic, lig, lih;
        EVAL(lo_a_in, lic, lig, lih);
        float alpha = 0.f;
        bool conv0 = (metal::abs(lig) < gtol) && (lic < p0c);
        if (conv0) {
            alpha = lo_a_in;
        } else {
            bool lo_less = lig < p0g;
            float loc = lo_less ? lic : p0c, log_ = lo_less ? lig : p0g, loh = lo_less ? lih : p0h;
            float lo_a = lo_less ? lo_a_in : 0.f;
            float hic = lo_less ? p0c : lic, hig = lo_less ? p0g : lig, hih = lo_less ? p0h : lih;
            float hi_a = lo_less ? 0.f : lo_a_in;
            for (int ls = 0; ls < ls_iterations; ls++) {
                float lo_na = lo_a - ((loh != 0.f) ? log_ / loh : 0.f);
                float hi_na = hi_a - ((hih != 0.f) ? hig / hih : 0.f);
                float mid_a = 0.5f * (lo_a + hi_a);
                float lnc, lng, lnh, hnc, hng, hnh, mc, mg, mh;
                EVAL(lo_na, lnc, lng, lnh);
                EVAL(hi_na, hnc, hng, hnh);
                EVAL(mid_a, mc, mg, mh);
                #define INB(pg, yg) (((pg) < (yg) && (yg) < 0.f) || ((pg) > (yg) && (yg) > 0.f))
                bool s1 = INB(log_, lng);
                if (s1) { loc = lnc; log_ = lng; loh = lnh; lo_a = lo_na; }
                bool s2 = INB(log_, mg);
                if (s2) { loc = mc; log_ = mg; loh = mh; lo_a = mid_a; }
                bool s3 = INB(log_, hng);
                if (s3) { loc = hnc; log_ = hng; loh = hnh; lo_a = hi_na; }
                bool t1 = INB(hig, hng);
                if (t1) { hic = hnc; hig = hng; hih = hnh; hi_a = hi_na; }
                bool t2 = INB(hig, mg);
                if (t2) { hic = mc; hig = mg; hih = mh; hi_a = mid_a; }
                bool t3 = INB(hig, lng);
                if (t3) { hic = lnc; hig = lng; hih = lnh; hi_a = lo_na; }
                bool ls_done = (!(s1 || s2 || s3) && !(t1 || t2 || t3)) || (log_ < 0.f && log_ > -gtol) || (hig > 0.f && hig < gtol);
                bool improved = (loc < p0c) || (hic < p0c);
                bool lo_better = loc < hic;
                if (improved) alpha = lo_better ? lo_a : hi_a;
                if (ls_done) break;
            }
        }
        for (int i = lane; i < nv; i += NLANE) { qa[i] += alpha * search[i]; Ma[i] += alpha * mv[i]; }
        for (int k = lane; k < nl; k += NLANE) { int r = ix[k]; Jaref[r] += alpha * jv[r]; }
        BAR();
        float prev_cost = cost;
        UPDATE();
        GRADIENT();
        float gpart = 0.f;
        for (int i = lane; i < nv; i += NLANE) { search[i] = -Mgrad[i]; gpart += grad[i] * grad[i]; }
        float gn = SUM(gpart);
        BAR();
        niter_w++;
        float improvement = (prev_cost - cost) / scale;
        float gnorm = metal::sqrt(gn) / scale;
        if (improvement < tol || gnorm < tol || niter_w == iterations) break;
    }
    if (lane == 0) niter[w] = niter_w;
"""
