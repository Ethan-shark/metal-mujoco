"""Compact text view of feature_inventory.py output: python inventory_summary.py inventory.json"""
import json
import sys


def short(s, prefix):
    return s[len(prefix):] if s.startswith(prefix) else s


def main():
    for r in json.load(open(sys.argv[1], encoding="utf-8")):
        n = r["name"].replace("\\", "/").split("/menagerie/")[-1]
        if r.get("error"):
            print(f"== {n}: ERROR {r['error'][:300]}")
            continue
        s, o, p = r["sizes"], r["option"], r["pairs"]
        print(f"== {n}: nv {s['nv']} nu {s['nu']} nbody {s['nbody']} colgeom {s['ncollide_geom']} "
              f"mesh_vmax {r['mesh_vert_max']} hfield {r['hfield'][:3]} | {short(o['integrator'], 'mjINT_')} "
              f"{short(o['cone'], 'mjCONE_')} {short(o['solver'], 'mjSOL_')} dt {o['timestep']} it {o['iterations']} "
              f"ls {o['ls_iterations']} dis {o['disabled']} en {o['enabled']}")
        print("   joints", r["joints"], "limited", r["joints_limited"], "dof", r["dof"])
        print("   act", r["actuators"], "trn", r["actuator_trn"], "eq", r["equality"], "tendon", r["tendon"])
        print("   geoms", r["collide_geom_types"], "condim", r["condim"], "margin>0", r["geom_margin_nonzero"])
        print("   self", p["self"], "| env", p["env"], "| explicit", p["explicit"], "| excl", s["nexclude"])
        if "probe" in r:
            pr = r["probe"]
            print("   HIT", pr["contact_pairs_hit"], "ncon", pr["ncon_max"], "nefc", pr["nefc_max"], "div",
                  pr["diverged"], "warn", pr["warnings"])
        print("   sensors", r["sensors"])


if __name__ == "__main__":
    main()
