# Verification gates

Every capability is checked against an independent oracle before it is used. Each gate prints a single line
`<NAME>_OK {json}` or `<NAME>_FAILED {json}` with the measured errors and exits non-zero on failure. Most gates
also run negative controls (a deliberately broken variant that must fail), so a gate that cannot detect errors
fails too.

Run from the repository root (`python gates/gate_x.py ...`) or from this directory, with the package installed
(`pip install -e .`). `MODEL.xml` is a scene from `tools/make_*_test_scene.py` or a model exported with
`tools/model_export.py`; `TASK_DIR` is a recording from `tools/task_reference_export.py`. The README's setup guide
lists the exact commands and inputs.

## Reference implementation (NumPy FP64)

| Gate | Oracle | Checks |
|---|---|---|
| `gate_mjm_smooth.py MODEL.xml [...]` | MuJoCo C | kinematics, mass matrix, bias/passive/actuator forces, `qacc_smooth`; 200-step trajectories (constraints off) |
| `gate_mjm_solver.py MODEL.xml [...]` | MuJoCo C | constraint rows (J, D, aref) one to one, converged Newton solution |
| `gate_mjm_collision.py MODEL.xml [--mjw]` | MuJoCo C, or mujoco_warp | contact set, distance, position, normal (and frame with `--mjw`) |
| `gate_mjw_oracle.py MODEL.xml [--iters 10]` | mujoco_warp | every Newton iteration budget k = 1..10 from the same warm start: rows, iteration counts, `qacc`; strict tier (settled) and impact tier |
| `gate_mjw_steps.py MODEL.xml [--steps 50]` | mujoco_warp | multi-step trajectories within mujoco_warp's own FP32 divergence envelope (1e-7 input perturbation) |

The mujoco_warp gates use Warp's default device: the CPU on macOS, a CUDA device if one is present. mujoco_warp
results vary slightly from run to run (FP32, parallel reductions); the gates compare against envelopes, not exact
values.

## Batched engine and Metal kernels

Without `--mlx` / `--backend mlx` the kernels run as C++ through `kshim` (needs `ziglang`); with it they run on the
Mac GPU.

| Gate | Oracle | Checks |
|---|---|---|
| `gate_mjb_engine.py MODEL.xml [--fp32] [--backend mlx] [--bench 64,1024,4096]` | reference (`mjm_step`) | every stage and trajectories; `--bench` times each stage and `Engine.step` |
| `gate_mjb_smooth.py MODEL.xml [--fp64] [--mlx] [--states S.npz]` | op path (NumPy) | fused smooth-dynamics and integrator kernels |
| `gate_mjb_contact.py MODEL.xml [--fp64] [--mlx] [--states S.npz] [--mjw]` | op path (NumPy), mujoco_warp | fused collision + constraint-row kernel, capacity overflow and compaction |
| `gate_mjb_kernels.py MODEL.xml [--mlx]` | `mjb_solver.solve` (NumPy FP32) | fused Newton solver kernel |
| `gate_mjb_dr.py MODEL.xml TASK_DIR [--fp32] [--backend mlx]` | reference on one MuJoCo model per world | per-world friction, body inertial offsets, `invweight0` (domain randomization) |

## G1 velocity task (experimental)

| Gate | Oracle | Checks |
|---|---|---|
| `gate_task_sensors.py MODEL.xml TASK_DIR [--steps 40] [--backend mlx]` | mjlab recording | every recorded substep replayed: sensordata, solver acceleration, next state |
| `gate_task_terms.py MODEL.xml TASK_DIR [--backend mlx]` | mjlab recording | 14 reward terms and total, terminations, actor/critic observations, air-time buffers, actuator targets |
| `gate_env_step.py MODEL.xml TASK_DIR [--backend mlx]` | mjlab recording with injected random draws | full `env.step`: resets, commands, pushes, timers, observations; sampler statistics; event-order negative controls |
| `bench_env.py MODEL.xml TASK_DIR --worlds N --steps S [--backend mlx]` | — | closed-loop throughput and sanity (finite values, reset/push/resample rates); use ≥150 steps so pushes occur |
