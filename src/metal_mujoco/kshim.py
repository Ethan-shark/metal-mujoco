"""Run an MLX Metal kernel body (mx.fast.metal_kernel source + header) on the CPU as C++, one loop iteration per
thread. Lets the NumPy backend execute the same kernel text as the GPU, so kernels are checked on Windows before the
Mac. Compiles with `python -m ziglang c++` (pip install ziglang); fp64=True compiles float as double.

  out = kshim.run(source, header, inputs={name: array}, outputs=[(name, shape, dtype)], threads=W, fp64=False)
"""
import ctypes
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

PRELUDE = r"""
#include <cmath>
#include <algorithm>
#include <cstddef>
#include <thread>
#include <vector>
#include <barrier>
template <class F> void run_lanes_(int n, F f) {
  std::vector<std::thread> v;
  for (int l = 0; l < n; l++) v.emplace_back(f, l);
  for (auto& t : v) t.join();
}
#define device
#define thread
#define constant
#define TG
#define TG_ARRAY static
namespace metal {
inline float sqrt(float x) { return std::sqrt(x); }
inline double sqrt(double x) { return std::sqrt(x); }
template <class A, class B> inline auto max(A a, B b) -> decltype(a + b) { return (a < b) ? b : a; }
template <class A, class B> inline auto min(A a, B b) -> decltype(a + b) { return (b < a) ? b : a; }
inline float abs(float x) { return std::fabs(x); }
inline double abs(double x) { return std::fabs(x); }
template <class T> inline bool isinf(T x) { return std::isinf(x); }
namespace precise {
inline float pow(float a, float b) { return std::pow(a, b); }
inline double pow(double a, double b) { return std::pow(a, b); }
inline float sin(float a) { return std::sin(a); }
inline double sin(double a) { return std::sin(a); }
inline float cos(float a) { return std::cos(a); }
inline double cos(double a) { return std::cos(a); }
}
}
struct uint3_ { unsigned x, y, z; };
typedef unsigned int uint;
"""

_cache = {}


def _ctype(dt):
    return "int" if np.dtype(dt).kind in "iub" else "float"


LANES_1 = "#define NLANE 1\n#define SUM(x) (x)\n#define BAR()\n"
LANES_N = r"""
#define NLANE {n}
struct SgEmu_ {{ std::barrier<> bar; double red[NLANE]; SgEmu_() : bar(NLANE) {{}} }};
static thread_local SgEmu_* g_sg_ = nullptr;
static thread_local int g_lane_ = 0;
template <class T> inline T sum_emu_(T x) {{
  g_sg_->red[g_lane_] = (double)x;
  g_sg_->bar.arrive_and_wait();
  T s = (T)0;
  for (int i = 0; i < NLANE; i++) s += (T)g_sg_->red[i];
  g_sg_->bar.arrive_and_wait();
  return s;
}}
#define SUM(x) sum_emu_(x)
#define BAR() g_sg_->bar.arrive_and_wait()
"""


def build(name, source, header, inputs, outputs, fp64=False, lanes=1):
    """inputs/outputs: lists of (name, dtype). Returns a ctypes function run(W, *in_ptrs, *shape_ptrs, *out_ptrs)."""
    sig = [f"const {_ctype(d)}* {n}" for n, d in inputs]
    sig += [f"const int* {n}_shape" for n, _ in inputs]
    sig += [f"{_ctype(d)}* {n}" for n, d in outputs]
    lanes_def = LANES_1 if lanes == 1 else LANES_N.format(n=lanes)
    if lanes == 1:
        loop = ("  for (int t_ = 0; t_ < NT; t_++) {\n    auto kernel = [&](uint3_ thread_position_in_grid) {\n"
                + source + "\n    };\n    kernel(uint3_{(unsigned)t_, 0u, 0u});\n  }\n")
    else:   # one SIMD group (NLANE C++ threads with a shared barrier) per group of NLANE grid threads
        loop = ("  for (int g_ = 0; g_ < NT / NLANE; g_++) {\n    SgEmu_ sg_;\n"
                "    auto kernel = [&](uint3_ thread_position_in_grid) {\n" + source + "\n    };\n"
                "    run_lanes_(NLANE, [&](int l_) { g_sg_ = &sg_; g_lane_ = l_;"
                " kernel(uint3_{(unsigned)(g_ * NLANE + l_), 0u, 0u}); });\n  }\n")
    src = (PRELUDE + lanes_def + ("#define float double\n" if fp64 else "") + header + "\n"
           + f'extern "C" void run_{name}(int NT, {", ".join(sig)}) {{\n' + loop + "}\n")
    extra = os.environ.get("KSHIM_CFLAGS", "").split()      # e.g. "-ffp-contract=fast -mfma" to mimic GPU FMA
    key = hashlib.sha256((src+" ".join(extra)).encode()).hexdigest()[:16]
    if key in _cache:
        return _cache[key]
    d = Path(tempfile.gettempdir())/"kshim"
    d.mkdir(exist_ok=True)
    lib = d/(f"{name}_{key}" + (".dll" if os.name == "nt" else ".so"))
    if not lib.exists():
        cpp = d/f"{name}_{key}.cpp"
        cpp.write_text(src)
        r = subprocess.run([sys.executable, "-m", "ziglang", "c++", "-std=c++20", "-shared", "-O2", "-ffp-contract=off",
                            *extra, "-o", str(lib), str(cpp)], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(r.stderr[-4000:])
    fn = getattr(ctypes.CDLL(str(lib)), f"run_{name}")
    _cache[key] = fn
    return fn


def run(name, source, header, inputs, outputs, threads, fp64=False, lanes=1):
    """inputs: dict name -> array (float or int); outputs: list of (name, shape, dtype 'f' or 'i')."""
    fdt = np.float64 if fp64 else np.float32
    conv = lambda a: np.ascontiguousarray(a, np.int32 if np.asarray(a).dtype.kind in "iub" else fdt)  # noqa: E731
    ins = [(n, conv(a)) for n, a in inputs.items()]
    outs = [(n, np.zeros(s, np.int32 if k == "i" else fdt)) for n, s, k in outputs]
    fn = build(name, source, header, [(n, a.dtype) for n, a in ins], [(n, a.dtype) for n, a in outs], fp64, lanes)
    shapes = [np.ascontiguousarray(np.array(a.shape or (1,), np.int32)) for _, a in ins]
    P = lambda a: a.ctypes.data_as(ctypes.c_void_p)  # noqa: E731
    fn(ctypes.c_int(threads), *[P(a) for _, a in ins], *[P(s) for s in shapes], *[P(a) for _, a in outs])
    return {n: a for n, a in outs}
