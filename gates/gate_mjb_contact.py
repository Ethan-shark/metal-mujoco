"""Gate for the fused collision + constraint-row kernel (mjb_kernels.CONTACT_SOURCE via mjb_solver.FusedConstraint):
compares it with the op path (mjb_collision.BatchedCollision + BatchedConstraint.make, NumPy) on the same states.

  python gate_mjb_contact.py MODEL.xml [--fp64] [--mlx] [--states S.npz] [--mjw]

Default: kernel as C++ on the CPU (kshim), FP32. --fp64: kernel and reference in double (tight tolerances).
--mlx (Mac): the kernel runs as Metal; reference NumPy FP32. Capacities 64 and 4 (4 exercises overflow/compaction).
--states: explicit qpos/qvel/ctrl (make_prim_test_scene.py) instead of settled MuJoCo states. --mjw: also match the
kernel's contacts (capacity 64) against mujoco_warp 3.8.1 on the CPU per geom pair (pairing with the smallest
position error), frames included.
"""
import argparse
import json
import sys

import numpy as np

from metal_mujoco import mjb_smooth as BS
from metal_mujoco import mjb_step as BE
from metal_mujoco import mjb_xp
import gate_mjw_oracle as O


def compare(mjm, qpos, qvel, ctrl, nconmax, fp64, mlx):
    dt = np.float64 if fp64 else np.float32
    xr = mjb_xp.XP("numpy", dt)
    er = BE.Engine(mjm, xr, nconmax=nconmax, fused_solver=False, fused_constraint=False)
    st = er.reset(qpos, qvel)
    fwd = BS.forward_smooth(xr, er.d, st["qpos"], st["qvel"], xr.asarray(ctrl))
    con = er.col(fwd["xpos"], fwd["xmat"])
    efc = er.con.make(st["qpos"], st["qvel"], fwd["cdof"], fwd["subtree_com"], con)
    if mlx:
        xk = mjb_xp.XP("mlx")
        ek = BE.Engine(mjm, xk, nconmax=nconmax, fused_solver=True, fused_constraint=True)
        fk = {k: xk.asarray(np.asarray(v)) for k, v in fwd.items()}
        sk = ek.reset(qpos, qvel)
        qk, vk = sk["qpos"], sk["qvel"]
    else:
        xk, ek, fk, qk, vk = xr, None, fwd, st["qpos"], st["qvel"]
        ek = BE.Engine(mjm, xk, nconmax=nconmax, fused_solver=False, fused_constraint=True)
    ek.fc.set_zero_unused(True)
    ke, ko = ek.fc(qk, vk, fk)
    T = lambda a: np.asarray(xk.to_numpy(a))  # noqa: E731
    ke, ko = {k: T(v) for k, v in ke.items()}, {k: T(v) for k, v in ko.items()}
    re = {k: np.asarray(v) for k, v in efc.items()}
    rc = {k: np.asarray(v) for k, v in con.items()}
    rel = lambda a, b: float(np.abs(a-b).max()/max(1., np.abs(b).max())) if a.size else 0.  # noqa: E731
    W, C = qpos.shape[0], nconmax
    nact_ok = ko["cnt"][:, 0].tolist() == rc["nact"].tolist() and ko["cnt"][:, 1].tolist() == rc["overflow"].tolist()
    ncon = np.minimum(rc["nact"], C)
    cm = np.arange(C)[None] < ncon[:, None]
    sg, ss = er.col.static["geom"], er.col.static["slot"]   # con["slot"] holds the per-pair sub index
    slot_ok = bool(np.all(sg[ko["cslot"][cm]] == rc["geom"][cm]) and np.all(ss[ko["cslot"][cm]] == rc["slot"][cm]))
    cinfo = ko["cinfo"]
    m = re["mask"].astype(bool)
    base = ek.con.nf+ek.con.nl
    rep = dict(nconmax=C, worlds=W, nact=rc["nact"].tolist(), nact_ok=nact_ok, slot_ok=slot_ok,
               mask_ok=bool(np.array_equal(ke["mask"].astype(bool), m)), live_rows=int(m.sum()),
               dist=rel(cinfo[..., 0][cm], rc["dist"][cm]), pos=rel(cinfo[..., 1:4][cm], rc["pos"][cm]),
               frame=rel(cinfo[..., 4:13][cm], rc["frame"].reshape(W, C, 9)[cm]),
               J=rel(ke["J"][m], re["J"][m]), D=rel(ke["D"][m]/re["D"][m], np.ones(int(m.sum()))),
               aref=rel(ke["aref"][m], re["aref"][m]), fl=rel(ke["frictionloss"][m], re["frictionloss"][m]),
               type_ok=bool(np.array_equal(ke["type"][m], re["type"][m])))
    cidx = (np.arange(ke["J"].shape[1])-base) % C
    unused = (np.arange(ke["J"].shape[1])[None] >= base) & (cidx[None] >= ncon[:, None])
    rep["J_unused_zero"] = bool(np.all(ke["J"][unused] == 0) and np.all(ke["mask"][unused] == 0))
    tol = 1e-12 if fp64 else 2e-5
    # frame and J: the normal of sphere/capsule pairs is (q2 - q1)/|q2 - q1| with |q2 - q1| = sep = dist + r1 + r2,
    # so FP32 rounding of the closest points (~3e-8) is amplified by 1/sep (deep overlaps: sep < 1e-3). Per-contact
    # bound tol + (FP32 only) 1e-6/sep; plane pairs (normal = plane axis) keep tol.
    gsize, kind_of = er.col.ref.geom_size, ek.fc.sli_np[:, 2]
    jscale = max(1., float(np.abs(re["J"][m]).max())) if m.any() else 1.
    worst_ratio = 0.
    for w in range(W):
        for k in range(int(ncon[w])):
            sl = int(ko["cslot"][w, k])
            g1, g2 = sg[sl]
            sep = float(rc["dist"][w, k])+gsize[g1, 0]+gsize[g2, 0] if kind_of[sl] >= 2 else np.inf
            bound = tol+(0. if fp64 else 1e-6/max(sep, 1e-12))
            rows = base+np.arange(ek.con.rpc)*C+k
            e = max(float(np.abs(cinfo[w, k, 4:13]-rc["frame"][w, k].reshape(9)).max()),
                    float(np.abs(ke["J"][w, rows]-re["J"][w, rows])[re["mask"][w, rows].astype(bool)].max(initial=0.))/jscale)
            worst_ratio = max(worst_ratio, e/bound)
    rep["frame_J_err_over_bound"] = worst_ratio
    ok = (nact_ok and slot_ok and rep["mask_ok"] and rep["type_ok"] and rep["J_unused_zero"] and worst_ratio <= 1.
          and all(rep[k] < tol for k in ("dist", "pos", "D", "aref", "fl"))
          and all(rep[k] < (tol if fp64 else 1e-3) for k in ("frame", "J")))
    rep["kinds"] = {}
    sli = ek.fc.sli_np
    mine = []
    kn = np.minimum(ko["cnt"][:, 0], C)        # the kernel's own count: never read unwritten slots
    for w in range(W):
        cs = []
        for k in range(int(kn[w])):
            sl = int(ko["cslot"][w, k])
            kd = f"{int(sli[sl, 2])}.{int(sli[sl, 3])}"
            rep["kinds"][kd] = rep["kinds"].get(kd, 0)+1
            cs.append(dict(geom=tuple(int(g) for g in sg[sl]), dist=float(cinfo[w, k, 0]), pos=cinfo[w, k, 1:4],
                           frame=cinfo[w, k, 4:13].reshape(3, 3)))
        mine.append(cs)
    rep["_contacts"] = mine
    return ok, rep


def vs_mjw(mj, mjm, qpos, mine):
    """Kernel contacts vs mujoco_warp's, matched like gate_mjm_collision (rank by dist within a geom pair)."""
    import gate_mjm_collision as TC
    import warp as wp
    # Warp CPU: on CUDA, mujoco_warp 3.8.1 gives different results for exactly parallel capsules (seen on this
    # scene: missing contacts, det test not taken); CPU matches the reference semantics
    with wp.ScopedDevice("cpu"):
        ref = TC.ref_mjw(mj, mjm, qpos)

    import itertools

    def grouped(cs):
        g = {}
        for c in cs:
            g.setdefault(tuple(c["geom"]), []).append(c)
        return g
    # within a geom pair, contacts are paired by the permutation with the smallest position error: ranking by dist
    # is ambiguous for near-ties (parallel capsules: two contacts whose dists differ by ~1e-8 swap order in FP32)
    missing = extra = 0
    worst = dict(dist=0., pos=0., normal=0., tangent=0.)
    for w in range(len(qpos)):
        A, B = grouped(mine[w]), grouped(ref[w])
        for g in set(A) | set(B):
            a, b = A.get(g, []), B.get(g, [])
            missing += max(0, len(b)-len(a))
            extra += max(0, len(a)-len(b))
            n = min(len(a), len(b))
            if not n:
                continue
            best = min(itertools.permutations(range(len(b)), n),
                       key=lambda pm: max(float(np.abs(a[i]["pos"]-b[j]["pos"]).max()) for i, j in enumerate(pm)))
            for i, j in enumerate(best):
                x, y = a[i], b[j]
                worst["dist"] = max(worst["dist"], abs(x["dist"]-y["dist"]))
                worst["pos"] = max(worst["pos"], float(np.abs(x["pos"]-y["pos"]).max()))
                worst["normal"] = max(worst["normal"], float(np.abs(x["frame"][0]-y["frame"][0]).max()))
                worst["tangent"] = max(worst["tangent"], float(np.abs(x["frame"][1:]-y["frame"][1:]).max()))
    ok = missing == 0 and extra == 0 and all(v < 1e-5 for v in worst.values())
    return ok, dict(contacts=sum(len(c) for c in ref), missing=missing, extra=extra,
                    worst={k: float(f"{v:.3e}") for k, v in worst.items()})


def main():
    import mujoco as mj
    ap = argparse.ArgumentParser()
    ap.add_argument("xml")
    ap.add_argument("--fp64", action="store_true")
    ap.add_argument("--mlx", action="store_true")
    ap.add_argument("--states", default="")
    ap.add_argument("--mjw", action="store_true")
    a = ap.parse_args()
    mjm = mj.MjModel.from_xml_path(a.xml)
    if a.states:
        z = np.load(a.states)
        qpos, qvel, ctrl = z["qpos"], z["qvel"], z["ctrl"]
    else:
        q1, v1, c1, _ = O.states(mj, mjm, 8, 2, settle=40)
        q2, v2, c2, _ = O.states(mj, mjm, 8, 4, settle=40, kick=2.)
        qpos, qvel, ctrl = (np.concatenate(p) for p in ((q1, q2), (v1, v2), (c1, c2)))
    if not a.fp64:
        qpos, qvel, ctrl = (v.astype(np.float32).astype(np.float64) for v in (qpos, qvel, ctrl))
    allok, reps = True, []
    for C in (64, 4):
        ok, rep = compare(mjm, qpos, qvel, ctrl, C, a.fp64, a.mlx)
        allok &= ok
        mine = rep.pop("_contacts")
        if a.mjw and C == 64:
            okw, rep["mjw"] = vs_mjw(mj, mjm, qpos, mine)
            allok &= okw
        reps.append(rep)
    eng = "metal" if a.mlx else ("cpu-shim-fp64" if a.fp64 else "cpu-shim")
    print("MJB_CONTACT_OK" if allok else "MJB_CONTACT_FAILED", json.dumps(dict(engine=eng, runs=reps)), flush=True)
    return 0 if allok else 1


if __name__ == "__main__":
    sys.exit(main())
