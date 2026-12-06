"""Array backend for the batched engine: NumPy (reference, FP64 or FP32) or MLX (Metal, FP32).

Only operations both backends support with the same semantics are exposed; there are no data-dependent shapes
(MLX has none), so variable-size data (contacts, constraint rows) lives in fixed-capacity arrays with masks.
Dense SPD solves go through chol_solve: numpy.linalg on NumPy, a batched Cholesky Metal kernel on MLX
(mx.linalg runs on the CPU stream only).
"""
import os

import numpy as np

# MLX GPU matmuls default to TF32-like reduced precision (seen on the M6: mass matrix error 8.6e-4 vs 7.7e-8 on
# NumPy FP32); full FP32 is required. Must be set before mlx is first imported.
os.environ.setdefault("MLX_ENABLE_TF32", "0")


class XP:
    def __init__(self, backend="numpy", dtype=None):
        self.name = backend
        if backend == "numpy":
            self.m = np
            self.dtype = dtype or np.float64
            self.idtype = np.int64
        elif backend == "mlx":
            import mlx.core as mx
            self.m = mx
            self.dtype = dtype or mx.float32
            self.idtype = mx.int32
            self._chol = None
        else:
            raise ValueError(backend)

    # --- construction / conversion --------------------------------------------------------------------------
    def asarray(self, x, dtype=None):
        if self.name == "mlx" and isinstance(x, self.m.array):
            # already on the device: no host round trip (np.asarray would force an eval and a copy)
            if dtype is None:
                isf = any(x.dtype == f for f in (self.m.float16, self.m.float32, self.m.bfloat16))
                dtype = self.dtype if isf else None
            return x if dtype is None or x.dtype == dtype else x.astype(dtype)
        dtype = dtype or (self.dtype if np.asarray(x).dtype.kind == "f" else None)
        if self.name == "numpy":
            return np.asarray(x, dtype=dtype)
        return self.m.array(np.ascontiguousarray(np.asarray(x)), dtype=dtype)

    def iarray(self, x):
        return self.asarray(np.asarray(x, np.int64), dtype=self.idtype)

    def zeros(self, shape, dtype=None):
        return self.m.zeros(shape, dtype=dtype or self.dtype)

    def full(self, shape, value, dtype=None):
        return self.m.full(shape, value, dtype=dtype or self.dtype)

    def to_numpy(self, x):
        if self.name == "numpy":
            return np.asarray(x)
        self.m.eval(x)
        return np.array(x)

    def eval(self, *xs):
        if self.name == "mlx":
            self.m.eval(*xs)

    # MLX's stack/concatenate take a list only (tuples raise TypeError)
    def stack(self, xs, axis=0):
        return self.m.stack(list(xs), axis)

    def concatenate(self, xs, axis=0):
        return self.m.concatenate(list(xs), axis)

    def __getattr__(self, k):          # where, maximum, minimum, abs, sqrt, sin, cos, stack, concatenate, einsum, ...
        return getattr(self.m, k)

    # --- dense SPD solve over a batch: A (W, n, n), b (W, n) -> x (W, n) ----------------------------------------
    def chol_solve(self, A, b):
        if self.name == "numpy":
            L = np.linalg.cholesky(A)
            y = np.linalg.solve(L, b[..., None])
            return np.linalg.solve(np.swapaxes(L, -1, -2), y)[..., 0]
        mx = self.m
        if self._chol is None:
            self._chol = mx.fast.metal_kernel(name="batched_chol_solve", input_names=["A", "b"],
                                              output_names=["x", "L"], source=CHOL_SOURCE)
        W, n = A.shape[0], A.shape[1]
        x, _ = self._chol(inputs=[A.astype(mx.float32), b.astype(mx.float32)], grid=(W, 1, 1), threadgroup=(min(W, 64), 1, 1),
                          output_shapes=[(W, n), (W, n, n)], output_dtypes=[mx.float32, mx.float32])
        return x


# One thread per world, factor in device memory (L scratch output), then two triangular solves. Lower triangle of A
# is used. Pivots below 1e-15 are clamped (mujoco_warp's tile Cholesky has no clamp; an SPD H never hits it).
CHOL_SOURCE = """
    uint w = thread_position_in_grid.x;
    uint W = A_shape[0];
    if (w >= W) return;
    int n = A_shape[1];
    const device float* a = A + (size_t)w * n * n;
    device float* l = L + (size_t)w * n * n;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j <= i; j++) {
            float s = a[i * n + j];
            for (int k = 0; k < j; k++) s -= l[i * n + k] * l[j * n + k];
            if (i == j) l[i * n + i] = metal::sqrt(metal::max(s, 1e-15f));
            else l[i * n + j] = s / l[j * n + j];
        }
    }
    device float* xo = x + (size_t)w * n;
    const device float* bb = b + (size_t)w * n;
    for (int i = 0; i < n; i++) {
        float s = bb[i];
        for (int k = 0; k < i; k++) s -= l[i * n + k] * xo[k];
        xo[i] = s / l[i * n + i];
    }
    for (int i = n - 1; i >= 0; i--) {
        float s = xo[i];
        for (int k = i + 1; k < n; k++) s -= l[k * n + i] * xo[k];
        xo[i] = s / l[i * n + i];
    }
"""
