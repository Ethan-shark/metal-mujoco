"""Primitive collisions of mujoco_warp 3.8.1 for the G1-flat set (plane, sphere, capsule), batched over worlds (NumPy).

Pairs: MuJoCo's broadphase filter (contype/conaffinity, same weld body, parent filter, <exclude>) evaluated once from
the model; explicit <pair> elements are not ported yet. Every admitted pair is tested in narrowphase (mujoco_warp's
bounding-volume broadphase only prunes work, it never changes the contacts). Narrowphase and contact parameters follow
collision_primitive_core.py (plane_sphere, sphere_sphere, sphere_capsule, capsule_capsule, plane_capsule),
collision_primitive.py (wrappers, make_frame) and collision_core.py (contact_params, write_contact: a contact exists
when dist < margin; includemargin = margin - gap).
"""
import numpy as np

MJ_MINVAL, MJ_MINMU = 1e-15, 1e-5
PLANE, HFIELD, SPHERE, CAPSULE, ELLIPSOID, CYLINDER, BOX, MESH = range(8)
SUPPORTED = {(PLANE, SPHERE), (PLANE, CAPSULE), (SPHERE, SPHERE), (SPHERE, CAPSULE), (CAPSULE, CAPSULE)}


def _quat2mat(q):
    w, x, y, z = q
    return np.array([[w*w+x*x-y*y-z*z, 2*(x*y-w*z), 2*(x*z+w*y)],
                     [2*(x*y+w*z), w*w-x*x+y*y-z*z, 2*(y*z-w*x)],
                     [2*(x*z-w*y), 2*(y*z+w*x), w*w-x*x-y*y+z*z]])


class CollisionModel:
    def __init__(self, mjm):
        import mujoco as mj
        if mjm.npair:
            raise NotImplementedError("explicit <pair>")
        self.geom_type = np.asarray(mjm.geom_type)
        self.geom_bodyid = np.asarray(mjm.geom_bodyid)
        self.geom_size = np.asarray(mjm.geom_size, np.float64)
        self.geom_pos, self.geom_mat = np.asarray(mjm.geom_pos), np.stack([_quat2mat(q) for q in mjm.geom_quat])
        self.condim, self.priority = np.asarray(mjm.geom_condim), np.asarray(mjm.geom_priority)
        self.solmix, self.solref, self.solimp = (np.asarray(x, np.float64) for x in (mjm.geom_solmix, mjm.geom_solref, mjm.geom_solimp))
        self.friction, self.margin, self.gap = (np.asarray(x, np.float64) for x in (mjm.geom_friction, mjm.geom_margin, mjm.geom_gap))
        dsbl = int(mjm.opt.disableflags)
        self.disabled = bool(dsbl & int(mj.mjtDisableBit.mjDSBL_CONTACT)) or bool(dsbl & int(mj.mjtDisableBit.mjDSBL_CONSTRAINT))
        filterparent = not (dsbl & int(mj.mjtDisableBit.mjDSBL_FILTERPARENT))
        excl = set(int(s) for s in mjm.exclude_signature[:mjm.nexclude])
        weld, parent = mjm.body_weldid, mjm.body_parentid
        pairs = []
        for g1 in range(mjm.ngeom):
            for g2 in range(g1+1, mjm.ngeom):
                if not ((mjm.geom_contype[g1] & mjm.geom_conaffinity[g2]) or (mjm.geom_contype[g2] & mjm.geom_conaffinity[g1])):
                    continue
                b1, b2 = int(mjm.geom_bodyid[g1]), int(mjm.geom_bodyid[g2])
                w1, w2 = int(weld[b1]), int(weld[b2])
                if w1 == w2:
                    continue
                if filterparent and w1 and w2 and (w1 == weld[parent[w2]] or w2 == weld[parent[w1]]):
                    continue
                lo, hi = min(b1, b2), max(b1, b2)
                if (lo << 16)+hi in excl or (hi << 16)+lo in excl:
                    continue
                a, b = (g1, g2) if self.geom_type[g1] <= self.geom_type[g2] else (g2, g1)
                key = (int(self.geom_type[a]), int(self.geom_type[b]))
                if key not in SUPPORTED:
                    raise NotImplementedError(f"collision pair types {key}")
                pairs.append((a, b))
        self.pairs = pairs
        self.params = [self._params(a, b) for a, b in pairs]

    def _params(self, g1, g2):
        """collision_core.contact_params (geom mixing branch)."""
        s1, s2 = self.solmix[g1], self.solmix[g2]
        p1, p2 = self.priority[g1], self.priority[g2]
        if p1 > p2:
            mix, condim, fr = 1., self.condim[g1], self.friction[g1]
        elif p2 > p1:
            mix, condim, fr = 0., self.condim[g2], self.friction[g2]
        else:
            mix = s1/(s1+s2) if (s1+s2) != 0 else s1/MJ_MINVAL
            if s1 < MJ_MINVAL and s2 < MJ_MINVAL:
                mix = .5
            elif s1 < MJ_MINVAL:
                mix = 0.
            elif s2 < MJ_MINVAL:
                mix = 1.
            condim = max(self.condim[g1], self.condim[g2])
            fr = np.maximum(self.friction[g1], self.friction[g2])
        friction = np.maximum(MJ_MINMU, np.array([fr[0], fr[0], fr[1], fr[2], fr[2]]))
        r1, r2 = self.solref[g1], self.solref[g2]
        solref = mix*r1+(1.-mix)*r2 if (r1[0] > 0 and r2[0] > 0) else np.minimum(r1, r2)
        return dict(margin=float(self.margin[g1]+self.margin[g2]), gap=float(self.gap[g1]+self.gap[g2]),
                    condim=int(condim), friction=friction, solref=solref,
                    solimp=mix*self.solimp[g1]+(1.-mix)*self.solimp[g2])


def _normalize(v):
    n = np.linalg.norm(v)
    return (v/n, n) if n != 0. else (v, 0.)


def make_frame(a):
    a = a/np.linalg.norm(a)
    b = np.array([0., 1., 0.]) if (-.5 < a[1] < .5) else np.array([0., 0., 1.])
    b = b-a*np.dot(a, b)
    b = b/np.linalg.norm(b)
    return np.stack((a, b, np.cross(a, b)))


def sphere_sphere(p1, r1, p2, r2):
    d = p2-p1
    dist = np.linalg.norm(d)
    n = np.array([1., 0., 0.]) if dist == 0. else d/dist
    dist = dist-(r1+r2)
    return dist, p1+n*(r1+.5*dist), n


def closest_segment_point(a, b, pt):
    ab = b-a
    t = np.dot(pt-a, ab)/(np.dot(ab, ab)+1e-6)
    return a+np.clip(t, 0., 1.)*ab


def capsule_capsule(p1, ax1, r1, h1, p2, ax2, r2, h2, margin):
    out = []
    a1, a2, dif = ax1*h1, ax2*h2, p1-p2
    ma, mb, mc = np.dot(a1, a1), -np.dot(a1, a2), np.dot(a2, a2)
    u, v = -np.dot(a1, dif), np.dot(a2, dif)
    det = ma*mc-mb*mb
    if abs(det) >= MJ_MINVAL:
        x1, x2 = (mc*u-mb*v)/det, (ma*v-mb*u)/det
        if x1 > 1.:
            x1, x2 = 1., (v-mb)/mc
        elif x1 < -1.:
            x1, x2 = -1., (v+mb)/mc
        if x2 > 1.:
            x2, x1 = 1., np.clip((u-mb)/ma, -1., 1.)
        elif x2 < -1.:
            x2, x1 = -1., np.clip((u+mb)/ma, -1., 1.)
        r = sphere_sphere(p1+a1*x1, r1, p2+a2*x2, r2)
        if r[0] <= margin:
            out.append(r)
    else:
        for e1, e2 in ((1., None), (-1., None), (None, 1.), (None, -1.)):
            if len(out) >= 2:
                break
            if e1 is not None:
                x2 = np.clip((v-mb*e1)/mc, -1., 1.)
                r = sphere_sphere(p1+a1*e1, r1, p2+a2*x2, r2)
            else:
                x1 = np.clip((u-mb*e2)/ma, -1., 1.)
                r = sphere_sphere(p1+a1*x1, r1, p2+a2*e2, r2)
            if r[0] <= margin:
                out.append(r)
    return out


def collide(cm, k, W):
    """Contacts per world (list of dicts, same fields as mujoco_warp's Contact). k: kinematics() output."""
    xpos, xmat = np.asarray(k["xpos"]), np.asarray(k["xmat"])
    contacts = [[] for _ in range(W)]
    if cm.disabled:
        return contacts
    for (g1, g2), prm in zip(cm.pairs, cm.params):
        t1, t2 = int(cm.geom_type[g1]), int(cm.geom_type[g2])
        b1, b2 = cm.geom_bodyid[g1], cm.geom_bodyid[g2]
        for w in range(W):
            P1 = xpos[w, b1]+xmat[w, b1]@cm.geom_pos[g1]
            R1 = xmat[w, b1]@cm.geom_mat[g1]
            P2 = xpos[w, b2]+xmat[w, b2]@cm.geom_pos[g2]
            R2 = xmat[w, b2]@cm.geom_mat[g2]
            s1, s2 = cm.geom_size[g1], cm.geom_size[g2]
            res = []        # (dist, pos, frame, id)
            if (t1, t2) == (PLANE, SPHERE):
                n = R1[:, 2]
                dist = np.dot(P2-P1, n)-s2[0]
                res.append((dist, P2-n*(s2[0]+.5*dist), make_frame(n), 0))
            elif (t1, t2) == (PLANE, CAPSULE):
                n, axis = R1[:, 2], R2[:, 2]
                b, bn = _normalize(axis-n*np.dot(n, axis))
                if bn < .5:
                    b = np.array([0., 1., 0.]) if -.5 < n[1] < .5 else np.array([0., 0., 1.])
                frame = np.stack((n, b, np.cross(n, b)))
                seg = axis*s2[1]
                for i, c in enumerate((P2+seg, P2-seg)):
                    dist = np.dot(c-P1, n)-s2[0]
                    res.append((dist, c-n*(s2[0]+.5*dist), frame, i))
            elif (t1, t2) == (SPHERE, SPHERE):
                dist, pos, n = sphere_sphere(P1, s1[0], P2, s2[0])
                res.append((dist, pos, make_frame(n), 0))
            elif (t1, t2) == (SPHERE, CAPSULE):
                seg = R2[:, 2]*s2[1]
                pt = closest_segment_point(P2-seg, P2+seg, P1)
                dist, pos, n = sphere_sphere(P1, s1[0], pt, s2[0])
                res.append((dist, pos, make_frame(n), 0))
            else:   # capsule-capsule
                for i, (dist, pos, n) in enumerate(capsule_capsule(P1, R1[:, 2], s1[0], s1[1], P2, R2[:, 2], s2[0], s2[1],
                                                                   prm["margin"])):
                    res.append((dist, pos, make_frame(n), i))
            for dist, pos, frame, cid in res:
                if dist < prm["margin"]:
                    contacts[w].append(dict(geom=(g1, g2), id=cid, dist=float(dist), pos=pos, frame=frame,
                                            includemargin=prm["margin"]-prm["gap"], dim=prm["condim"],
                                            friction=prm["friction"], solref=prm["solref"], solimp=prm["solimp"]))
    return contacts
