# Platform notes

Things found while porting mujoco_warp to Metal through MLX. Each item was observed on an Apple M6 Mac mini
(MLX 0.32.5) or verified in the mujoco_warp 3.8.1 / MuJoCo 3.10 sources.

## MLX and Metal

- **TF32 is on by default for GPU matmuls.** The mass matrix came out with a relative error of 8.6e-4 (NumPy FP32:
  7.7e-8). Set `MLX_ENABLE_TF32=0` before `mlx` is first imported; `mjb_xp` does this with `os.environ.setdefault`.
- **`mx.linalg` (Cholesky, solve) runs on the CPU stream only.** Batched dense solves use a custom Metal kernel
  (`mjb_xp.CHOL_SOURCE`) or are part of the fused solver kernel.
- **No data-dependent shapes.** Contacts and constraint rows live in fixed-capacity arrays with masks; contacts are
  compacted by argsort into `nconmax` slots with an overflow counter.
- **Per-op launch overhead dominates** for physics-sized arrays. Op-by-op MLX took 1734 ms per substep at 4096
  worlds; fused kernels brought it to ~30 ms.
- **At most 31 buffers per Metal kernel** (`buffer` attribute index 0–30). Static model tables are packed into one
  int32 and one float32 buffer; `mjb_kernels.run` checks the count before compiling.
- **Metal contracts `a*b + c` into FMA.** A determinant `ma*mc - mb*mb` for parallel capsules came out as 1e-16
  instead of 0 and changed the contact branch. Tests must not rely on exact cancellation; the parallel test uses
  |a1 × a2|². Compiling the kernel text with `-ffp-contract=fast -mfma` on the CPU (kshim, `KSHIM_CFLAGS`)
  reproduced the Metal result bit for bit.
- **Very large fused kernels can crash the Metal compiler service.** The third-party fork's single fused kernel
  failed to compile on the M6 for 64, 4 and 1 worlds (`XPC_ERROR_CONNECTION_INTERRUPTED`, with MTLCompilerService
  crash reports). Our kernels are one stage each (smooth, collision + rows, solver, integrate) and compile normally.
- **Threadgroup memory vs occupancy.** Keeping H (nv × nv) on chip helps; also caching Jacobian rows made the solver
  slower at every size tried. One SIMD group (32 lanes) per world with `simd_sum` reductions was faster than one
  thread per world at every world count measured for nv = 35.
- **GPU clock ramp-up.** The first timed iterations after idle include several milliseconds of clock ramp; time
  after a warm-up loop.
- **`mx.stack` / `mx.concatenate` accept lists only**; tuples raise `TypeError`. `mjb_xp.XP` converts.

## JAX on MLX (jax-mlx plugin)

Found while running a PPO learner through JAX on the MLX device:

- `jnp.asarray` of a non-contiguous NumPy view (stride-0 broadcast, transpose, strided slice) returned wrong data on
  the MLX device. Pass `np.ascontiguousarray(x)` for every host-to-device transfer.
- FP32 matmuls were less precise than on CPU/PyTorch: per-step PPO gradient relative error 1.8e-3 vs 2.4e-6 on CPU
  JAX, against the same rsl_rl reference. A learner on this path needs its own parity gate.
- `log1p(-1)` returned −15.94 instead of −inf.

## mujoco_warp 3.8.1 vs MuJoCo C 3.10

The engine follows mujoco_warp (what mjlab trains with). Differences found in the sources and confirmed numerically:

1. **Warm start.** mujoco_warp always starts the Newton solve from `qacc_warmstart`; MuJoCo C picks the cheaper of
   the warm start and `qacc_smooth` (and uses islands).
2. **Integrator right-hand side.** mujoco_warp integrates with `M @ qacc` from the solver; MuJoCo C uses
   `qfrc_smooth + qfrc_constraint`. They differ when the solver has not converged, which is normal with mjlab's 10
   iterations.
3. **Contact tangent frame.** mujoco_warp's `make_frame` and MuJoCo C's `mju_makeFrame` give different tangents
   (same normal), so pyramidal rows are compared against mujoco_warp, not MuJoCo C.
4. **Euler damping.** mujoco_warp's implicit damping in the Euler integrator uses `dof_damping` only, unless the
   EULERDAMP or DAMPER flag is disabled.

Other semantics the port depends on:

- `implicitfast`: qH = M − h·qDeriv, with qDeriv from affine actuator velocity gains (kv·gear², skipped while the
  force is clamped by `forcerange`) minus damping; actuator armature and damping are folded into the joint.
- Within a control step, the warm start of substep k+1 is the solver `qacc` of substep k. The final `forward` of a
  step does not update the warm start; reset worlds start from 0.
- Per-world mass/inertia changes need `body_invweight0` / `dof_invweight0` recomputed (`mj_setConst`) with
  `stat.meaninertia` kept at the compiled value, because mujoco_warp's `set_const` does not update it.
- FP32 Newton: at costs around 1e6 the gradient cannot reach `tolerance · scale`, so mujoco_warp stops only when the
  cost improvement reaches zero, 1–2 iterations after an FP64 solve would. Intermediate linesearch iterates are
  sensitive to 1e-7 input perturbations (up to ~3% change); converged solutions are not.

## Tooling

- MuJoCo 3.16 writes XML attributes that 3.10 cannot read; build test scenes with the MuJoCo version you compare
  against.
- When exporting from mjlab, drop materials/textures at the XML level; deleting them from the compiled spec broke
  later versions. Empty `<default/>` classes must also be removed.
- mjlab's `env.sim.data.*` fields are views over live memory, not tensors: copy them when recording, or every
  recorded step shows the final state.
