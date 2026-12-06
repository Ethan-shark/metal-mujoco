"""Batched primitive collisions (mujoco_warp 3.8.1 semantics), vectorised over (worlds, pairs) per type combination,
for any array backend in mjb_xp (NumPy or MLX). No data-dependent shapes:

  every admitted pair owns fixed contact slots (plane-capsule and capsule-capsule 2, others 1); an empty slot has
  dist = +inf. A slot is a contact when dist < margin (write_contact). Contacts are compacted per world, in slot
  order, into a fixed capacity nconmax via a stable argsort; overflow is counted (mujoco_warp also drops contacts
  beyond its capacity).

Per-slot contact parameters are static (computed once from the model with collision_core.contact_params rules),
so only dist / pos / frame are computed per step.
"""
import numpy as np

from . import mjm_collision as R

MJ_MINVAL = 1e-15
GROUPS = ((R.PLANE, R.SPHERE), (R.PLANE, R.CAPSULE), (R.SPHERE, R.SPHERE), (R.SPHERE, R.CAPSULE), (R.CAPSULE, R.CAPSULE))
NSLOT = {(R.PLANE, R.CAPSULE): 2, (R.CAPSULE, R.CAPSULE): 2}


class BatchedCollision:
    def __init__(self, mjm, xp, nconmax=64):
        ref = R.CollisionModel(mjm)
        self.ref = ref
        self.xp, self.nconmax, self.disabled = xp, nconmax, ref.disabled
        self.geom_bodyid = xp.iarray(ref.geom_bodyid)
        self.geom_pos = xp.asarray(ref.geom_pos)
        self.geom_mat = xp.asarray(ref.geom_mat)
        self.groups = []
        slot_rows = []          # static per-slot: (g1, g2, slot id, params)
        for key in GROUPS:
            idx = [i for i, (a, b) in enumerate(ref.pairs) if (int(ref.geom_type[a]), int(ref.geom_type[b])) == key]
            if not idx:
                continue
            g1 = np.array([ref.pairs[i][0] for i in idx])
            g2 = np.array([ref.pairs[i][1] for i in idx])
            margin = np.array([ref.params[i]["margin"] for i in idx])
            ns = NSLOT.get(key, 1)
            first = len(slot_rows)
            for s in range(ns):
                for j, i in enumerate(idx):
                    slot_rows.append((ref.pairs[i][0], ref.pairs[i][1], s, ref.params[i]))
            self.groups.append(dict(key=key, g1=xp.iarray(g1), g2=xp.iarray(g2), size1=xp.asarray(ref.geom_size[g1]),
                                    size2=xp.asarray(ref.geom_size[g2]), margin=xp.asarray(margin), nslot=ns,
                                    first=first, npair=len(idx)))
        self.nslot = len(slot_rows)
        p = [r[3] for r in slot_rows]
        self.slot_geom = np.array([(r[0], r[1]) for r in slot_rows], np.int64).reshape(-1, 2)
        self.slot_id = np.array([r[2] for r in slot_rows], np.int64)
        st = lambda k: np.array([q[k] for q in p], np.float64)  # noqa: E731
        self.slot_margin = st("margin")
        self.static = dict(geom=self.slot_geom, slot=self.slot_id, condim=np.array([q["condim"] for q in p], np.int64),
                           includemargin=st("margin")-st("gap"), friction=st("friction").reshape(-1, 5),
                           solref=st("solref").reshape(-1, 2), solimp=st("solimp").reshape(-1, 5))
        self.static_dev = {k: (xp.iarray(v) if v.dtype.kind == "i" else xp.asarray(v)) for k, v in self.static.items()}
        self.margin_dev = xp.asarray(self.slot_margin)

    # --- vector helpers ------------------------------------------------------------------------------------------
    def _dot(self, a, b):
        return self.xp.sum(a*b, -1)

    def _cross(self, a, b):
        x = self.xp
        return x.stack((a[..., 1]*b[..., 2]-a[..., 2]*b[..., 1], a[..., 2]*b[..., 0]-a[..., 0]*b[..., 2],
                        a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0]), -1)

    def _norm(self, a):
        return self.xp.sqrt(self._dot(a, a))

    def _normalize0(self, a):
        """wp.normalize: zero vector stays zero."""
        n = self._norm(a)
        return a/self.xp.where(n == 0, 1., n)[..., None], n

    def _frame(self, a):
        """math.make_frame(a) as rows (a, b, c)."""
        x = self.xp
        a, _ = self._normalize0(a)
        y = x.zeros(a.shape)+x.asarray(np.array([0., 1., 0.]))
        z = x.zeros(a.shape)+x.asarray(np.array([0., 0., 1.]))
        b = x.where(((a[..., 1] > -.5) & (a[..., 1] < .5))[..., None], y, z)
        b, _ = self._normalize0(b-a*self._dot(a, b)[..., None])
        return x.stack((a, b, self._cross(a, b)), -2)

    def _sphere_sphere(self, p1, r1, p2, r2):
        x = self.xp
        d = p2-p1
        dist = self._norm(d)
        n = x.where((dist == 0)[..., None], x.zeros(d.shape)+x.asarray(np.array([1., 0., 0.])),
                    d/x.where(dist == 0, 1., dist)[..., None])
        dist = dist-(r1+r2)
        return dist, p1+n*(r1+.5*dist)[..., None], n

    def _seg_point(self, a, b, pt):
        ab = b-a
        t = self._dot(pt-a, ab)/(self._dot(ab, ab)+1e-6)
        return a+self.xp.clip(t, 0., 1.)[..., None]*ab

    # --- narrowphase per group -> list of (dist, pos, frame) per slot, each (W, P, ...) --------------------------
    def _group(self, g, gp, gm):
        x = self.xp
        P1, R1 = gp[:, g["g1"]], gm[:, g["g1"]]
        P2, R2 = gp[:, g["g2"]], gm[:, g["g2"]]
        s1, s2 = g["size1"], g["size2"]
        key = g["key"]
        if key == (R.PLANE, R.SPHERE):
            n = R1[..., :, 2]
            dist = self._dot(P2-P1, n)-s2[:, 0]
            return [(dist, P2-n*(s2[:, 0]+.5*dist)[..., None], self._frame(n))]
        if key == (R.PLANE, R.CAPSULE):
            n, axis = R1[..., :, 2], R2[..., :, 2]
            b, bn = self._normalize0(axis-n*self._dot(n, axis)[..., None])
            y = x.zeros(n.shape)+x.asarray(np.array([0., 1., 0.]))
            z = x.zeros(n.shape)+x.asarray(np.array([0., 0., 1.]))
            alt = x.where(((n[..., 1] > -.5) & (n[..., 1] < .5))[..., None], y, z)
            b = x.where((bn < .5)[..., None], alt, b)
            frame = x.stack((n, b, self._cross(n, b)), -2)
            seg = axis*s2[:, 1:2]
            out = []
            for c in (P2+seg, P2-seg):
                dist = self._dot(c-P1, n)-s2[:, 0]
                out.append((dist, c-n*(s2[:, 0]+.5*dist)[..., None], frame))
            return out
        if key == (R.SPHERE, R.SPHERE):
            dist, pos, n = self._sphere_sphere(P1, s1[:, 0], P2, s2[:, 0])
            return [(dist, pos, self._frame(n))]
        if key == (R.SPHERE, R.CAPSULE):
            seg = R2[..., :, 2]*s2[:, 1:2]
            pt = self._seg_point(P2-seg, P2+seg, P1)
            dist, pos, n = self._sphere_sphere(P1, s1[:, 0], pt, s2[:, 0])
            return [(dist, pos, self._frame(n))]
        return self._capsule_capsule(P1, R1[..., :, 2], s1, P2, R2[..., :, 2], s2, g["margin"])

    def _capsule_capsule(self, p1, ax1, s1, p2, ax2, s2, margin):
        x = self.xp
        r1, h1, r2, h2 = s1[:, 0], s1[:, 1], s2[:, 0], s2[:, 1]
        a1, a2, dif = ax1*h1[:, None], ax2*h2[:, None], p1-p2
        ma, mb, mc = self._dot(a1, a1), -self._dot(a1, a2), self._dot(a2, a2)
        u, v = -self._dot(a1, dif), self._dot(a2, dif)
        det = ma*mc-mb*mb
        par = x.abs(det) < MJ_MINVAL
        sdet = x.where(par, 1., det)
        x1, x2 = (mc*u-mb*v)/sdet, (ma*v-mb*u)/sdet
        hi1, lo1 = x1 > 1., x1 < -1.
        x2 = x.where(hi1, (v-mb)/mc, x.where(lo1, (v+mb)/mc, x2))
        x1 = x.where(hi1, 1., x.where(lo1, -1., x1))
        hi2, lo2 = x2 > 1., x2 < -1.
        x1 = x.where(hi2, x.clip((u-mb)/ma, -1., 1.), x.where(lo2, x.clip((u+mb)/ma, -1., 1.), x1))
        x2 = x.where(hi2, 1., x.where(lo2, -1., x2))
        d0, q0, n0 = self._sphere_sphere(p1+a1*x1[..., None], r1, p2+a2*x2[..., None], r2)
        inf = x.full(d0.shape, float("inf"))
        # parallel: candidates in mujoco_warp order, keep the first two with dist <= margin
        cand = []
        for e1, e2 in ((1., None), (-1., None), (None, 1.), (None, -1.)):
            if e1 is not None:
                t2 = x.clip((v-mb*e1)/mc, -1., 1.)
                cand.append(self._sphere_sphere(p1+a1*e1, r1, p2+a2*t2[..., None], r2))
            else:
                t1 = x.clip((u-mb*e2)/ma, -1., 1.)
                cand.append(self._sphere_sphere(p1+a1*t1[..., None], r1, p2+a2*e2, r2))
        cnt = x.zeros(d0.shape)
        sel = [(inf, x.zeros(q0.shape), x.zeros(n0.shape)), (inf, x.zeros(q0.shape), x.zeros(n0.shape))]
        for dist, pos, n in cand:
            ok = dist <= margin
            cnt = cnt+ok
            for k in (0, 1):
                take = ok & (cnt == k+1)
                sel[k] = (x.where(take, dist, sel[k][0]), x.where(take[..., None], pos, sel[k][1]),
                          x.where(take[..., None], n, sel[k][2]))
        np_ok = d0 <= margin
        slot0 = (x.where(par, sel[0][0], x.where(np_ok, d0, inf)), x.where(par[..., None], sel[0][1], q0),
                 x.where(par[..., None], sel[0][2], n0))
        slot1 = (x.where(par, sel[1][0], inf), sel[1][1], sel[1][2])
        out = []
        for dist, pos, n in (slot0, slot1):
            nn = x.where(self.xp.isinf(dist)[..., None], x.zeros(n.shape)+x.asarray(np.array([1., 0., 0.])), n)
            out.append((dist, pos, self._frame(nn)))
        return out

    def __call__(self, xpos, xmat):
        """xpos (W, nbody, 3), xmat (W, nbody, 3, 3) -> compacted contacts dict (W, nconmax, ...) with mask."""
        x = self.xp
        W, C = xpos.shape[0], self.nconmax
        gp = xpos[:, self.geom_bodyid]+x.einsum("wgij,gj->wgi", xmat[:, self.geom_bodyid], self.geom_pos)
        gm = x.einsum("wgij,gjk->wgik", xmat[:, self.geom_bodyid], self.geom_mat)
        parts = []
        for g in self.groups:
            for s, (d, p, f) in enumerate(self._group(g, gp, gm)):
                parts.append((g["first"]+s*g["npair"], d, p, f))
        parts.sort(key=lambda t: t[0])
        dist = x.concatenate([t[1] for t in parts], 1)
        pos = x.concatenate([t[2] for t in parts], 1)
        frame = x.concatenate([t[3] for t in parts], 1)
        active = dist < self.margin_dev
        if self.disabled:
            active = active & False
        S = self.nslot
        slot = x.arange(S)
        key = x.where(active, slot, S+slot)
        order = x.argsort(key, axis=1)
        if S >= C:
            order = order[:, :C]
        else:
            order = x.concatenate((order, x.zeros((W, C-S), dtype=order.dtype)), 1)
        nact = x.sum(active.astype(x.idtype), 1)
        mask = x.arange(C)[None, :] < x.minimum(nact, C)[:, None]
        take = lambda a: x.take_along_axis(a, order.reshape(order.shape+(1,)*(a.ndim-2)), 1)  # noqa: E731
        out = dict(mask=mask, slot=order, overflow=x.maximum(nact-C, 0), nact=nact,
                   dist=take(dist), pos=take(pos), frame=take(frame.reshape(W, S, 9)).reshape(W, C, 3, 3))
        for k, v in self.static_dev.items():
            out[k] = v[order]
        return out
