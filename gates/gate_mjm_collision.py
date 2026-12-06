"""Gate for mjm_collision: contacts vs an oracle (MuJoCo C, or mujoco_warp 3.8.1 on CPU with --mjw), matched by
(world, geom1, geom2, contact id within the pair).

  python gate_mjm_collision.py MODEL.xml [--mjw]
"""
import argparse
import json
import sys

import numpy as np

from metal_mujoco import mjm_collision as C
from metal_mujoco import mjm_smooth as S
import gate_mjw_oracle as O


def ours(mjm, qpos):
    sm, cm = S.Model(mjm), C.CollisionModel(mjm)
    k = S.kinematics(np, sm, qpos)
    return C.collide(cm, k, qpos.shape[0]), len(cm.pairs)


def ref_mujoco(mj, mjm, qpos):
    d = mj.MjData(mjm)
    out = []
    for q in qpos:
        d.qpos[:] = q
        mj.mj_forward(mjm, d)
        cs, seen = [], {}
        for c in d.contact[:d.ncon]:
            g = (int(c.geom1), int(c.geom2))
            i = seen.get(g, 0)
            seen[g] = i+1
            cs.append(dict(geom=g, id=i, dist=float(c.dist), pos=np.array(c.pos), frame=np.array(c.frame).reshape(3, 3),
                           includemargin=float(c.includemargin), friction=np.array(c.friction), solref=np.array(c.solref),
                           solimp=np.array(c.solimp), dim=int(c.dim)))
        out.append(cs)
    return out


def ref_mjw(mj, mjm, qpos):
    import warp as wp
    import mujoco_warp as mjw
    W = qpos.shape[0]
    z = np.zeros((W, mjm.nv))
    r = O.mjw_forward(mj, mjw, wp, mjm, qpos, z, np.zeros((W, mjm.nu)), z)
    for cs in r["contacts"]:
        seen = {}
        for c in cs:
            i = seen.get(c["geom"], 0)
            seen[c["geom"]] = i+1
            c["id"] = i
    return r["contacts"]


def main():
    import mujoco as mj
    ap = argparse.ArgumentParser()
    ap.add_argument("xml")
    ap.add_argument("--mjw", action="store_true")
    ap.add_argument("--worlds", type=int, default=8)
    a = ap.parse_args()
    mjm = mj.MjModel.from_xml_path(a.xml)
    qpos, qvel, ctrl, qws = O.states(mj, mjm, a.worlds, 1)
    if a.mjw:
        qpos = qpos.astype(np.float32).astype(np.float64)
    mine, npairs = ours(mjm, qpos)
    ref = ref_mjw(mj, mjm, qpos) if a.mjw else ref_mujoco(mj, mjm, qpos)
    worst = dict(dist=0., pos=0., frame=0., params=0.)
    missing, extra, types = 0, 0, {}

    def keyed(cs):
        """(geom pair, rank by dist within the pair): contact ids differ between engines (slot vs count order)."""
        groups = {}
        for c in cs:
            groups.setdefault(tuple(c["geom"]), []).append(c)
        return {(g, i): c for g, lst in groups.items() for i, c in enumerate(sorted(lst, key=lambda c: (c["dist"], tuple(c["pos"]))))}
    for w in range(a.worlds):
        A, B = keyed(mine[w]), keyed(ref[w])
        missing += len(set(B)-set(A))
        extra += len(set(A)-set(B))
        for key in set(A) & set(B):
            x, y = A[key], B[key]
            tk = "-".join(str(int(mjm.geom_type[g])) for g in key[0])
            types[tk] = types.get(tk, 0)+1
            worst["dist"] = max(worst["dist"], abs(x["dist"]-y["dist"]))
            worst["pos"] = max(worst["pos"], float(np.abs(x["pos"]-y["pos"]).max()))
            worst["frame"] = max(worst["frame"], float(np.abs(x["frame"][0]-y["frame"][0]).max()))
            worst["tangent"] = max(worst.get("tangent", 0.), float(np.abs(x["frame"][1:]-y["frame"][1:]).max()))
            worst["params"] = max(worst["params"], float(max(np.abs(x["friction"]-y["friction"]).max(),
                                                             np.abs(x["solref"]-y["solref"]).max(),
                                                             np.abs(x["solimp"]-y["solimp"]).max(),
                                                             abs(x["includemargin"]-y["includemargin"]), abs(x["dim"]-y["dim"]))))
    tol = 1e-5 if a.mjw else 1e-10
    # tangent directions are a convention: mujoco_warp's make_frame differs from MuJoCo C's mju_makeFrame, so only the
    # mujoco_warp oracle checks them
    checked = {k: v for k, v in worst.items() if a.mjw or k != "tangent"}
    ok = missing == 0 and extra == 0 and all(v < tol for v in checked.values())
    print("MJM_COLLISION_OK" if ok else "MJM_COLLISION_FAILED", json.dumps(dict(
        model=a.xml, oracle="mujoco_warp" if a.mjw else "mujoco", pairs=npairs, contacts=sum(len(x) for x in ref),
        missing=missing, extra=extra, types=types, worst={k: float(f"{v:.3e}") for k, v in worst.items()})), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
