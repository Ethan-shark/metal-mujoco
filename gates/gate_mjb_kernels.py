"""Check the fused solver kernel body (mjb_kernels.SOLVER_SOURCE) on Windows: compile the same text as C++ through a
shim (zig c++), run it on constraint problems from the batched engine (NumPy FP32) and compare with
mjb_solver.solve. With --mlx (on the Mac) the same check runs the real Metal kernel through MLX.

  python gate_mjb_kernels.py MODEL.xml [--mlx]
"""
import argparse
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from metal_mujoco import mjb_kernels as K
from metal_mujoco import mjb_solver as BV
from metal_mujoco import mjb_step as BE
from metal_mujoco import mjb_xp
import gate_mjw_oracle as O

SHIM = r"""
#include <cmath>
#include <algorithm>
#include <cstddef>
#define device
namespace metal {
inline float sqrt(float x) { return std::sqrt(x); }
inline float max(float a, float b) { return std::max(a, b); }
inline float abs(float x) { return std::fabs(x); }
}
struct uint3_ { unsigned x, y, z; };
typedef unsigned int uint;
extern "C" void run(int W, int nv, int R, const float* M, const float* qs, const float* qas, const float* ws,
                    const float* J, const float* D, const float* aref, const float* fl, const int* typ, const int* msk,
                    const float* prm, const int* iprm, float* qacc, float* qfrc_c, float* force, int* niter,
                    float* H, float* vec, float* row, int* ridx) {
  int M_shape[3] = {W, nv, nv};
  int J_shape[3] = {W, R, nv};
  for (int t = 0; t < W; t++) {
    auto kernel = [&](uint3_ thread_position_in_grid) {
BODY
    };
    kernel(uint3_{(unsigned)t, 0u, 0u});
  }
}
"""


def build_cpu(fp64=False):
    """fp64 compiles the same body with float -> double: a structural check where niter must match exactly."""
    d = Path(tempfile.mkdtemp(prefix="mjbk-"))
    src = d/"k.cpp"
    src.write_text(SHIM.replace("#define device", "#define device\n#define float double" if fp64 else "#define device")
                   .replace("BODY", K.SOLVER_SOURCE))
    lib = d/("k.dll" if os.name == "nt" else "k.so")
    r = subprocess.run([sys.executable, "-m", "ziglang", "c++", "-shared", "-O2", "-ffp-contract=off", "-o", str(lib), str(src)],
                       capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr[-3000:])
    return ctypes.CDLL(str(lib))


def run_cpu(lib, args):
    M, qs, qas, ws, J, D, aref, fl, typ, msk, prm, iprm = args
    W, nv, R = M.shape[0], M.shape[1], J.shape[1]
    f = M.dtype
    out = dict(qacc=np.zeros((W, nv), f), qfrc_c=np.zeros((W, nv), f), force=np.zeros((W, R), f),
               niter=np.zeros(W, np.int32), H=np.zeros((W, nv, nv), f), vec=np.zeros((W, 6, nv), f),
               row=np.zeros((W, 3, R), f), ridx=np.zeros((W, R), np.int32))
    P = lambda a: a.ctypes.data_as(ctypes.c_void_p)  # noqa: E731
    ins = [np.ascontiguousarray(a) for a in args]
    lib.run(ctypes.c_int(W), ctypes.c_int(nv), ctypes.c_int(R), *[P(a) for a in ins], *[P(out[k]) for k in K.SOLVER_OUTPUTS])
    return out


def run_simd(backend, args, tg_rows):
    """SOLVER_SIMD_SOURCE through mjb_kernels.run: Metal on "mlx", C++ with 32 emulated lanes on "numpy"."""
    W, nv, R = args[0].shape[0], args[0].shape[1], args[4].shape[1]
    x = mjb_xp.XP(backend, args[0].dtype if backend == "numpy" else None)
    ins = [x.asarray(a) if a.dtype.kind == "f" else x.asarray(a, dtype=x.idtype if backend == "numpy" else x.m.int32)
           for a in args]
    cap = min(nv*nv+tg_rows*nv, K.SOLVER_TG_MAXCAP)
    o = K.run(x, f"mjb_newton_simd_{cap}", K.SOLVER_SIMD_SOURCE, K.SOLVER_SIMD_HEADER+f"#define TGCAP {cap}\n",
              K.SOLVER_INPUTS, ins,
              [("qacc", (W, nv), "f"), ("qfrc_c", (W, nv), "f"), ("force", (W, R), "f"), ("niter", (W,), "i"),
               ("H", (W, nv, nv), "f"), ("vec", (W, 6, nv), "f"), ("row", (W, 3, R), "f"), ("ridx", (W, R), "i")], W,
              lanes=32)
    return {k: np.asarray(x.to_numpy(v)) for k, v in o.items()}


def problem(mjm, xp, qpos, qvel, ctrl):
    """Constraint problem of one step from the batched engine (NumPy at xp's precision), plus the reference solve."""
    from metal_mujoco import mjb_smooth as BS
    eng = BE.Engine(mjm, xp)
    st = eng.reset(qpos, qvel)
    fwd = BS.forward_smooth(xp, eng.d, st["qpos"], st["qvel"], xp.asarray(ctrl))
    con = eng.col(fwd["xpos"], fwd["xmat"])
    efc = eng.con.make(st["qpos"], st["qvel"], fwd["cdof"], fwd["subtree_com"], con)
    ws = fwd["qacc_smooth"]*.9
    # the second half of the batch (a copy of the first) starts far from the solution so the bracketing
    # linesearch runs; near warm starts the first Newton step always satisfies conv0 and it would go untested
    half = qpos.shape[0]//2
    noise = np.random.default_rng(0).normal(0., 1., qvel.shape)*np.abs(xp.to_numpy(fwd["qacc_smooth"])).max()
    noise[:half] = 0.
    ws = ws+xp.asarray(noise)
    ref = BV.solve(eng.con, fwd["M"], fwd["qfrc_smooth"], fwd["qacc_smooth"], ws, efc, sync_done=True)
    leaks = {k: str(v.dtype) for k, v in [*fwd.items(), *efc.items(), *zip(("qacc", "force", "qfrc_c"), ref[:3])]
             if getattr(v, "dtype", None) is not None and v.dtype.kind == "f" and v.dtype != xp.dtype}
    if leaks:
        raise TypeError(f"reference not at {np.dtype(xp.dtype).name}: {leaks}")
    r = eng.con.ref
    T = xp.to_numpy
    args = [T(fwd["M"]), T(fwd["qfrc_smooth"]), T(fwd["qacc_smooth"]), T(ws), T(efc["J"]), T(efc["D"]), T(efc["aref"]),
            T(efc["frictionloss"]), T(efc["type"]).astype(np.int32), T(efc["mask"]).astype(np.int32),
            np.array([r.tolerance, r.ls_tolerance, r.meaninertia*mjm.nv], np.float32),
            np.array([r.iterations, r.ls_iterations, int(r.warmstart)], np.int32)]
    args = [a.astype(xp.dtype) if a.dtype.kind == "f" else a for a in args]
    return args, [T(v) for v in ref]


def main():
    import mujoco as mj
    ap = argparse.ArgumentParser()
    ap.add_argument("xml")
    ap.add_argument("--mlx", action="store_true")
    ap.add_argument("--fp64", action="store_true", help="CPU shim in double vs FP64 reference (niter must match)")
    ap.add_argument("--simd", action="store_true", help="SIMD-group kernel (SOLVER_SIMD_SOURCE)")
    ap.add_argument("--tg", type=int, default=K.SOLVER_TG_ROWS, help="--simd: live J rows cached on chip")
    a = ap.parse_args()
    mjm = mj.MjModel.from_xml_path(a.xml)
    q1, v1, c1, _ = O.states(mj, mjm, 8, 2, settle=40)
    q2, v2, c2, _ = O.states(mj, mjm, 8, 4, settle=40, kick=2.)
    qpos, qvel, ctrl = (np.concatenate(p*2) for p in ((q1, q2), (v1, v2), (c1, c2)))
    xp = mjb_xp.XP("numpy", np.float64 if a.fp64 else np.float32)
    args, ref = problem(mjm, xp, qpos, qvel, ctrl)
    if a.simd:
        out = run_simd("mlx" if a.mlx else "numpy", args, a.tg)
    elif a.mlx:
        import mlx.core as mx
        k = mx.fast.metal_kernel(name="mjb_newton", input_names=K.SOLVER_INPUTS, output_names=K.SOLVER_OUTPUTS,
                                 source=K.SOLVER_SOURCE)
        W, nv, R = args[0].shape[0], args[0].shape[1], args[4].shape[1]
        outs = k(inputs=[mx.array(x) for x in args], grid=(W, 1, 1), threadgroup=(min(W, 32), 1, 1),
                 output_shapes=[(W, nv), (W, nv), (W, R), (W,), (W, nv, nv), (W, 6, nv), (W, 3, R), (W, R)],
                 output_dtypes=[mx.float32, mx.float32, mx.float32, mx.int32, mx.float32, mx.float32, mx.float32, mx.int32])
        mx.eval(outs)
        out = {n: np.array(o) for n, o in zip(K.SOLVER_OUTPUTS, outs)}
    else:
        out = run_cpu(build_cpu(a.fp64), args)
    qacc_r, force_r, qfrc_r, niter_r = ref
    rel = lambda x, y: float(np.abs(x-y).max()/max(1., np.abs(y).max()))  # noqa: E731
    eng = "metal" if a.mlx else ("cpu-shim-fp64" if a.fp64 else "cpu-shim")
    if a.simd:
        eng += f"-simd-tg{a.tg}" + ("" if a.mlx else "-emu32")
    rep = dict(engine=eng, worlds=int(qpos.shape[0]), rows=int(args[4].shape[1]),
               live_rows=int(args[9].sum()), qacc_rel=rel(out["qacc"], qacc_r), qfrc_c_rel=rel(out["qfrc_c"], qfrc_r),
               force_rel=rel(out["force"], force_r), niter_kernel=out["niter"].tolist(), niter_ref=niter_r.tolist())
    dn = int(np.abs(out["niter"].astype(np.int64)-niter_r.astype(np.int64)).max())
    rep["niter_maxdiff"] = dn
    # FP64: same arithmetic up to summation order, so niter must match exactly (structural check). FP32: the
    # stop test (improvement < tol) sits in rounding noise near convergence; allow the 0-2 offset of the oracle gate.
    ok = rep["qacc_rel"] < 1e-3 and rep["qfrc_c_rel"] < 1e-3 and dn <= (0 if a.fp64 else 2)
    print("MJB_KERNEL_OK" if ok else "MJB_KERNEL_FAILED", json.dumps(rep), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
