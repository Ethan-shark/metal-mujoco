"""Task-layer sensors on top of the batched engine (mujoco_warp 3.8.1 semantics), any mjb_xp backend.

Reads the model's own sensor definitions and computes, from Engine.forward output:
  gyro, velocimeter (site), subtreeangmom (body), contact (mjSENS_CONTACT: found / force, reduce none or netforce,
  primary/secondary match by geom, body or subtree (XBODY)). Other sensor types (accelerometer, ...) are left NaN.

Contact semantics (sensor.py _contact_match / _sensor_acc, support._decode_pyramid): every contact in the compacted
list is a candidate; found = number of matches; force of a contact = pyramidal decode of its efc rows (zero if it has
no live row), f0 = sum of the rows, f_{i+1} = (r_2i - r_2i+1) * mu_i; netforce = sum of dir * frame^T f over matches
(global frame); reduce none with one slot = (f0, f1, dir*f2) of the first match in contact order (local frame).
"""
import numpy as np

SENS_GYRO, SENS_VELOCIMETER, SENS_SUBTREEANGMOM, SENS_CONTACT = 3, 2, 37, 42
OBJ_BODY, OBJ_XBODY, OBJ_GEOM, OBJ_UNKNOWN = 1, 2, 5, 0


def _quat2mat(q):
    w, x, y, z = q
    return np.array([[w*w+x*x-y*y-z*z, 2*(x*y-w*z), 2*(x*z+w*y)],
                     [2*(x*y+w*z), w*w-x*x+y*y-z*z, 2*(y*z-w*x)],
                     [2*(x*z-w*y), 2*(y*z+w*x), w*w-x*x-y*y+z*z]])


class TaskSensors:
    def __init__(self, mjm, engine):
        import mujoco as mj
        self.eng, x = engine, engine.xp
        self.x = x
        m = mjm
        self.nb = m.nbody
        self.site_body = np.asarray(m.site_bodyid)
        self.site_pos = np.asarray(m.site_pos, np.float64)
        self.site_mat = np.stack([_quat2mat(q) for q in m.site_quat]) if m.nsite else np.zeros((0, 3, 3))
        self.parent = np.asarray(m.body_parentid)
        self.rootid = np.asarray(m.body_rootid)
        self.mass = np.asarray(m.body_mass, np.float64)
        self.inertia = np.asarray(m.body_inertia, np.float64)
        self.subtreemass = np.asarray(m.body_subtreemass, np.float64)
        self.geom_body = np.asarray(m.geom_bodyid)
        # in_subtree[p, b]: body b is p or a descendant of p
        sub = np.zeros((m.nbody, m.nbody), bool)
        for b in range(m.nbody):
            j = b
            while True:
                sub[j, b] = True
                if j == 0:
                    break
                j = int(self.parent[j])
        self.in_subtree = sub
        self.sensors = []
        for i in range(m.nsensor):
            t = int(m.sensor_type[i])
            s = dict(id=i, type=t, adr=int(m.sensor_adr[i]), dim=int(m.sensor_dim[i]), objtype=int(m.sensor_objtype[i]),
                     objid=int(m.sensor_objid[i]), reftype=int(m.sensor_reftype[i]), refid=int(m.sensor_refid[i]),
                     name=mj.mj_id2name(m, mj.mjtObj.mjOBJ_SENSOR, i))
            if t == SENS_CONTACT:
                s["dataspec"], s["reduce"], s["num"] = (int(v) for v in m.sensor_intprm[i, :3])
                if s["dataspec"] not in (1, 2) or s["reduce"] not in (0, 3) or (s["reduce"] == 0 and s["num"] != 1):
                    raise NotImplementedError(f"contact sensor {s['name']}: dataspec {s['dataspec']} reduce {s['reduce']}"
                                              f" num {s['num']} (only found or force, reduce none/1 slot or netforce)")
                for k in ("objtype", "reftype"):
                    if s[k] not in (OBJ_BODY, OBJ_XBODY, OBJ_GEOM, OBJ_UNKNOWN):
                        raise NotImplementedError(f"contact sensor match type {s[k]}")
            self.sensors.append(s)

    # ---- kinematic helpers ---------------------------------------------------------------------------------------
    def site_frame(self, fwd, site):
        x = self.x
        b = int(self.site_body[site])
        R = fwd["xmat"][:, b]
        pos = fwd["xpos"][:, b]+x.matmul(R, x.asarray(self.site_pos[site])[:, None])[..., 0]
        return pos, x.matmul(R, x.asarray(self.site_mat[site]))

    def gyro(self, fwd, site):
        x = self.x
        _, R = self.site_frame(fwd, site)
        ang = fwd["cvel"][:, int(self.site_body[site]), :3]
        return x.matmul(x.swapaxes(R, 1, 2), ang[..., None])[..., 0]

    def velocimeter(self, fwd, site):
        x = self.x
        b = int(self.site_body[site])
        pos, R = self.site_frame(fwd, site)
        cv = fwd["cvel"][:, b]
        ang, lin = cv[:, :3], cv[:, 3:]
        dif = pos-fwd["subtree_com"][:, int(self.rootid[b])]
        v = lin-_cross(x, dif, ang)
        return x.matmul(x.swapaxes(R, 1, 2), v[..., None])[..., 0]

    def subtree_angmom(self, fwd):
        """(W, nbody, 3), smooth.subtree_vel."""
        x = self.x
        nb = self.nb
        cv, xi, Ri, sc = fwd["cvel"], fwd["xipos"], fwd["ximat"], fwd["subtree_com"]
        lin_b, lv, am = [], [], []
        for b in range(nb):
            ang = cv[:, b, :3]
            lin = cv[:, b, 3:]-_cross(x, xi[:, b]-sc[:, int(self.rootid[b])], ang)
            lin_b.append(lin)
            lv.append(lin*float(self.mass[b]))
            dv = x.matmul(x.swapaxes(Ri[:, b], 1, 2), ang[..., None])[..., 0]*x.asarray(self.inertia[b])
            am.append(x.matmul(Ri[:, b], dv[..., None])[..., 0])
        for b in range(nb-1, 0, -1):
            lv[int(self.parent[b])] = lv[int(self.parent[b])]+lv[b]
        lv = [lv[b]/max(1e-15, float(self.subtreemass[b])) for b in range(nb)]
        for b in range(nb-1, 0, -1):
            p = int(self.parent[b])
            am[b] = am[b]+_cross(x, xi[:, b]-sc[:, b], (lin_b[b]-lv[b])*float(self.mass[b]))
            am[p] = am[p]+am[b]
            am[p] = am[p]+_cross(x, sc[:, b]-sc[:, p], (lv[b]-lv[p])*float(self.subtreemass[b]))
        return x.stack(am, 1)

    # ---- contacts --------------------------------------------------------------------------------------------------
    def contact_forces(self, f):
        """Per compacted contact (W, C): valid, body1/body2, global force (W, C, 3), local force (W, C, 3)."""
        x = self.x
        fc = self.eng.fc
        con, force = f["con"], f["force"]
        C, base, rpc = fc.C, self.eng.con.nf+self.eng.con.nl, self.eng.con.rpc
        W = con["cslot"].shape[0]
        sli = x.asarray(fc.sli_np.astype(np.int64), dtype=x.idtype)
        slot = con["cslot"].astype(x.idtype) if x.name == "mlx" else con["cslot"].astype(np.int64)
        info = sli[slot]                                                   # (W, C, 6)
        g1, g2, cd, src = info[..., 0], info[..., 1], info[..., 4], info[..., 5]
        gb = x.asarray(self.geom_body.astype(np.int64), dtype=x.idtype)
        b1, b2 = gb[g1], gb[g2]
        valid = x.arange(C)[None, :] < x.minimum(con["cnt"][:, 0], C)[:, None]
        # sliding friction of the contact (per-world geom friction, priority rule), as the contact kernel computes it
        rows_w = x.arange(W) % fc.gfr.shape[0]
        gf = fc.gfr[rows_w][:, :, 0]                                       # (W, ng)
        fa, fb = x.take_along_axis(gf, g1, 1), x.take_along_axis(gf, g2, 1)
        mu = x.maximum(x.where(src == 0, fa, x.where(src == 1, fb, x.maximum(fa, fb))), 1e-5)
        r = [force[:, base+dd*C:base+(dd+1)*C] for dd in range(rpc)]
        if rpc == 1:
            f0, f1, f2 = r[0], 0.*r[0], 0.*r[0]
        else:
            three = cd == 3
            f0 = x.where(three, r[0]+r[1]+r[2]+r[3], r[0])
            f1 = x.where(three, (r[0]-r[1])*mu, 0.)
            f2 = x.where(three, (r[2]-r[3])*mu, 0.)
        f0, f1, f2 = (x.where(valid, v, 0.) for v in (f0, f1, f2))
        fr = con["cinfo"][..., 4:13]
        glob = f0[..., None]*fr[..., 0:3]+f1[..., None]*fr[..., 3:6]+f2[..., None]*fr[..., 6:9]
        return valid, b1, b2, g1, g2, x.stack((f0, f1, f2), -1), glob

    def _match(self, typ, oid, b, g):
        x = self.x
        if typ == OBJ_UNKNOWN:
            return b == b
        if typ == OBJ_GEOM:
            return g == oid
        if typ == OBJ_BODY:
            return b == oid
        tab = x.asarray(self.in_subtree[oid].astype(np.int32), dtype=x.idtype)
        return tab[b] != 0

    def contact_sensor(self, s, cf):
        x = self.x
        valid, b1, b2, g1, g2, loc, glob = cf
        m11, m12 = self._match(s["objtype"], s["objid"], b1, g1), self._match(s["objtype"], s["objid"], b2, g2)
        m21, m22 = self._match(s["reftype"], s["refid"], b1, g1), self._match(s["reftype"], s["refid"], b2, g2)
        both = s["objtype"] != OBJ_UNKNOWN and s["reftype"] != OBJ_UNKNOWN
        if s["objtype"] == OBJ_UNKNOWN and s["reftype"] == OBJ_UNKNOWN:
            match, rev = valid, valid & False
        elif both:
            reg, rv = m11 & m22, m12 & m21
            match = valid & (reg | rv)
            rev = rv & ~reg
        elif s["objtype"] != OBJ_UNKNOWN:
            match = valid & (m11 | m12) & (m21 | m22)
            rev = ~m11
        else:
            match = valid & (m11 | m12) & (m21 | m22)
            rev = ~m22
        d = x.where(rev, -1., 1.)
        found = x.sum(match.astype(loc.dtype), 1)
        if s["dataspec"] == 1:
            return found[:, None]
        if s["reduce"] == 3:
            return x.sum(x.where(match[..., None], d[..., None]*glob, 0.), 1)
        # reduce none, one slot: first match in contact order
        first = x.argmax(match.astype(x.idtype), axis=1)
        any_ = x.sum(match.astype(x.idtype), 1) > 0
        lf = x.take_along_axis(loc, first[:, None, None]*x.ones((1, 1, 3), dtype=x.idtype), 1)[:, 0]
        df = x.take_along_axis(d, first[:, None], 1)[:, 0]
        out = x.stack((lf[:, 0], lf[:, 1], df*lf[:, 2]), -1)
        return x.where(any_[:, None], out, 0.)

    def sensordata(self, f):
        """(W, nsensordata) in the model's layout; unsupported sensor types are NaN."""
        x = self.x
        fwd = f["fwd"]
        W = fwd["xpos"].shape[0]
        cf = None
        am = None
        parts = []
        for s in self.sensors:
            t = s["type"]
            if t == SENS_GYRO:
                v = self.gyro(fwd, s["objid"])
            elif t == SENS_VELOCIMETER:
                v = self.velocimeter(fwd, s["objid"])
            elif t == SENS_SUBTREEANGMOM:
                am = self.subtree_angmom(fwd) if am is None else am
                v = am[:, s["objid"]]
            elif t == SENS_CONTACT:
                cf = self.contact_forces(f) if cf is None else cf
                v = self.contact_sensor(s, cf)
            else:
                v = x.full((W, s["dim"]), float("nan"))
            parts.append((s["adr"], v))
        parts.sort(key=lambda p: p[0])
        return x.concatenate([v for _, v in parts], 1)


def _cross(x, a, b):
    return x.stack((a[..., 1]*b[..., 2]-a[..., 2]*b[..., 1], a[..., 2]*b[..., 0]-a[..., 0]*b[..., 2],
                    a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0]), -1)
