# Results

All numbers below were measured; each section states where. "Windows" runs use the NumPy backend, and the Metal
kernels run as C++ through `kshim`. "M6" runs are on an Apple M6 Mac mini with MLX 0.32.5 (Metal, FP32,
`MLX_ENABLE_TF32=0`).

Versions: MuJoCo 3.10.0, mujoco_warp 3.8.1 with warp-lang 1.12.0, mjlab 1.3.0.

Models:
- **G1 test scene**: built by `tools/make_g1_test_scene.py` from the G1 asset of the installed mjlab (capsule/sphere
  collision geoms, `implicitfast`, dt 5 ms, 10 solver iterations; nv = 35). The numbers below used the mjlab 1.6.1
  asset; the 1.3.0 asset gives the same physics (it lacks one `framezaxis` sensor) and passes the same gates.
- **Real G1**: the `Mjlab-Velocity-Flat-Unitree-G1` model exported by `tools/model_export.py`.
- **Primitive scene**: `tools/make_prim_test_scene.py`.

## 1. Reference implementation (Windows, FP64)

| Gate | Model | Result |
|---|---|---|
| `gate_mjm_smooth` vs MuJoCo C | G1 test scene | one-step quantities ≤ 3.1e-15 (`qacc_smooth` 2.1e-11); 200-step qpos 1.1e-14, qvel 1.1e-13 |
| `gate_mjm_smooth` vs MuJoCo C | MuJoCo Menagerie G1, T1, Spot (`implicitfast`); H1, Go2, ANYmal C (Euler) | one step ≤ 9e-16; 200 steps qpos ≤ 1.5e-12, qvel ≤ 2e-11; negative control (implicitfast derivative removed) fails |
| `gate_mjm_solver` vs MuJoCo C | G1 test scene, 6 contact states | identical row counts; J 1.5e-15, aref 3.0e-13; converged qacc 2.6e-13 (relative) |
| `gate_mjm_solver` vs MuJoCo C | Menagerie G1, H1, T1 | rows ≤ 2e-13, converged solution ≤ 7e-14 |
| `gate_mjm_collision` vs mujoco_warp | G1 test scene, 502 candidate pairs | 36 contacts, 0 missing, 0 extra; dist 1.9e-7, pos 9.4e-8, frame 5.1e-7 (FP32 oracle) |
| `gate_mjw_oracle` (per Newton iteration) vs mujoco_warp | G1 test scene | strict tier: equal row and iteration counts for every k = 1..10; qacc 1.6e-3 at k = 1, 4.3e-5 for k ≥ 2 |
| `gate_mjw_steps` vs mujoco_warp | G1 test scene, 6 worlds × 50 steps | qpos ≤ 1.6e-6, qvel ≤ 8.3e-5, the same order as mujoco_warp against itself with a 1e-7 input perturbation |

Known failure: `gate_mjm_smooth` on the primitive scene with `implicitfast` drifts by 1.6e-6 per step. The scene
has standalone free bodies, to which MuJoCo applies a midpoint rule that the reference does not implement. The same
scene with the Euler integrator passes (200 steps qpos 2.3e-15).

Under impacts (joint velocities perturbed by 2 rad/s) intermediate Newton iterates differ from mujoco_warp by up
to a few percent while the converged solution agrees (≤ 3e-6). This is FP32 vs FP64 path divergence: perturbing our
own input by 1e-7 changes the iterates at k = 2–4 by up to 2.7% too. FP32 mujoco_warp cannot reach the gradient
tolerance at costs around 1e6, so it runs 1–2 more iterations. The impact tier therefore checks the final solution
and allows an iteration offset of 0–2. A gate on converged solutions alone does not catch a wrong linesearch
curvature (negative control); the per-iteration tier does.

mujoco_warp results vary slightly from run to run (for example the impact-tier k = 1 error was 2.0e-5, 3.0e-5 and
5.0e-5 in three runs of the same command); the gates compare against envelopes, not exact values.

## 2. Batched engine and kernels (Windows)

| Gate | Model | Result |
|---|---|---|
| `gate_mjb_engine` FP64 | G1 test scene, 16 worlds | stages ≤ 9e-15; 50-step qpos 8.2e-15; contact and row counts identical to the reference |
| `gate_mjb_engine` FP32 | G1 test scene, 16 worlds | stages ≤ 3.0e-6; 50-step qpos 6.2e-6 |
| `gate_mjb_kernels` (Newton kernel, kshim FP32) | G1 test scene, 32 worlds | qacc 1.4e-5, constraint force 1.3e-5, iteration count difference ≤ 1 |
| `gate_mjb_contact` (kshim FP32) | real G1, capacities 64 and 4 | dist/pos/frame/J/D exact; aref 1.1e-7; overflow and compaction correct |
| `gate_mjb_contact` (kshim FP64) | primitive scene, 64 worlds | 7 collision kinds; all fields exact, aref 1.1e-16 |
| `gate_mjb_smooth` (kshim FP32) | real G1 | kinematics ≤ 2.4e-7, `qacc_smooth` 1.1e-6, integrated qvel 1.4e-6 |
| `gate_mjb_dr` FP64 | real G1, 16 worlds with mjlab's randomized fields | 20-step qpos 1.4e-15; without per-world fields the error is 0.25 (negative control caught); `invweight0` recomputed with `mj_setConst` matches mjlab to 3.3e-6 |
| `gate_task_sensors` FP64 | real G1, mjlab recording | IMU ≤ 8.4e-7, angular momentum 6.5e-6; contact found flags differ in 1 of ~3900 nonzero cases (a contact at zero distance) |
| `gate_task_terms` FP64 | real G1, 16 envs × 120 steps | actuator targets 1.2e-7; air time identical; 0 reward rows over tolerance |
| `gate_env_step` FP64 | real G1, 16 envs × 250 steps, 52 resets, 31 pushes | event order exact (0 reset / episode-length mismatches); commands 4e-5; reward total 6 of 3984 rows and actor observations 16 of 4000 rows over tolerance, all in contact-rich worlds without reset or push |

## 3. Metal on the M6

| Gate | Model | Result |
|---|---|---|
| `gate_mjb_kernels --mlx` (serial and SIMD solver) | G1 test scene | qacc 1.2e-5 (serial), 9.0e-6 (SIMD); iteration difference ≤ 1 |
| `gate_mjb_contact --mlx` | primitive scene | all 7 collision kinds pass; the worst error (3.808736801147461e-05) is bit-identical to kshim compiled with `-ffp-contract=fast -mfma` |
| `gate_mjb_contact --mlx` / `gate_mjb_smooth --mlx` | real G1 | pass; `qacc_smooth` 4.0e-6, integrated qvel 2.3e-6 |
| `gate_mjb_engine --backend mlx` | real G1, 20 steps | qpos 4.7e-5 (kshim FP32 on Windows: 4.8e-5) |
| `gate_mjb_dr --backend mlx` | real G1 | pass |
| `gate_task_sensors --backend mlx` | real G1, mjlab recording, 7680 substeps | IMU 1.6e-6; contact force p99 ≤ 1.1e-3; solver acceleration p99 3.2e-4; next qpos p99 2.6e-6 |
| `gate_task_terms --backend mlx` | real G1, 16 envs × 120 steps, 20 resets, 14 pushes | actuator targets 1.2e-7; air-time buffers identical (0.0); reward total 3.3e-7 with 0 of 1904 rows over tolerance; 0 termination mismatches; kinematic observations ≤ 1.6e-6; contact-force observations log-space p99 2.1e-2 (the same as the FP64 run) |
| `gate_env_step --backend mlx` | real G1, 16 envs × 250 steps, 52 resets, 31 pushes | `ENV_STEP_OK`: 0 reset and 0 episode-length mismatches; commands 4.3e-5 with 0 rows over tolerance; every sampler statistic passes; all three event-order negative controls caught; reward total 4 of 3984 rows and actor observations 16 of 4000 rows over tolerance (FP64 run on Windows: 6 and 16) |

The contact-driven outliers (a few rows in the force observations and in `gate_env_step`) come from contacts at
exactly zero distance, which FP32 and mjlab's own FP32 run can open or close differently, and from solver
divergence accumulated over the 4 substeps of a control step. They are not ordering errors: the event-order
negative controls are caught.

## 4. Performance on the M6

One 5 ms physics substep for all worlds.

**Development history on the G1 test scene** (`gate_mjb_engine --bench`, ms per substep):

| Version | 64 worlds | 1024 worlds | 4096 worlds | Change |
|---|---|---|---|---|
| r1 | 151 | 333 | 1734 | op-by-op MLX, Cholesky on the CPU |
| r2 | 160.5 | 253.6 | 635.1 | fused Newton solver kernel, TF32 off |
| r3 | 52.9 | 89.8 | 240.6 | solver loops over live rows only (solver 318 → 18 ms at 4096) |
| r5 | 50.6 | 57.7 | 79.6 | fused collision + constraint-row kernel |
| r7 | 14.2 | 19.1 | 36.2 | fused smooth-dynamics kernel |

**Real G1** (`Engine.step` with all outputs, per-stage times in ms):

| Worlds | Engine.step | smooth | collision + rows | solver (SIMD) | integrate |
|---|---|---|---|---|---|
| 64 | 5.23 ms | 1.25 | 1.11 | 2.99 | 0.89 |
| 1024 | 10.14 ms | 1.47 | 0.99 | 6.88 | 1.33 |
| 4096 | 29.95 ms | 4.65 | 2.82 | 20.21 | 3.19 |

With the GPU clock already ramped up (4096 worlds) a substep takes 26.0 ms, about 157,000 world-substeps per
second; the solver takes 13–20 ms of it depending on the contact state. Caching constraint Jacobian rows in
threadgroup memory made the solver slower at every size tried (lower occupancy), so only H is kept on chip.

**Environment throughput** (`bench_env --backend mlx`, real G1, closed loop with random actions and automatic
resets, 150 control steps; one control step = 4 physics substeps + the task layer):

| Worlds | ms per control step | Env steps / s | Physics substeps / s |
|---|---|---|---|
| 1024 | 121.6 | ~8,400 | ~33,700 |
| 4096 | 338.0 | ~12,100 | ~48,500 |

Each control step runs `Engine.step` four times plus one more forward after resets and pushes. From the engine
timings above, physics accounts for roughly 130–150 ms of the 338 ms at 4096 worlds (an estimate, not timed inside
the environment); the rest is sensors, rewards, observations and events, which run as many small MLX operations.
The task layer, not the physics, is the next thing to optimize.

**Not measured yet**
- The same model and world counts in mjlab with Warp on the M6 CPU, i.e. the speed-up over the CPU baseline.
- The same model on mujoco_warp with an NVIDIA GPU.

## 5. Scope survey (M6, mjlab 1.3.0)

47 of the 51 registered mjlab tasks were instantiated (the other 4 failed for reasons unrelated to physics). All use
`implicitfast`, the Newton solver, dt 5 ms and 10 (some 30) iterations. Cones: pyramidal for G1 and MicroDuck,
elliptic for Go1 (`condim` 6 feet) and Yam. Contact kinds produced under random control include mesh–plane,
mesh–mesh, box–mesh, height field–mesh/capsule/sphere, capsule–capsule, capsule–plane, plane–sphere, box–box and
box–sphere. Rough-terrain tasks have 1100–3480 static boxes and 4–40 height fields; the largest single-world load was
284 contacts and 1136 constraint rows. These define the remaining physics work listed in the README roadmap.

## 6. Case study: GPU training of a small robot on the M6 (not part of this repository)

Before the general engine, the same approach was used for a robot-specific pipeline: the mjlab velocity task of
the 14-joint MicroDuck (OpenMicroDuck), with a purpose-built batched Metal physics that only handles foot-ground
contact plus a servo model, a self-collision check for the penalty term, and the PPO learner of rsl_rl 5.0.1
ported to JAX. That physics, the learner and the robot assets are **not** in this repository; the numbers are here
because they are the only end-to-end training run on the M6 so far and they show where the bottlenecks were.

| Item | Result |
|---|---|
| PPO learner vs torch rsl_rl 5.0.1 (3 reference updates: cold start, warm, learning-rate increase) | CPU JAX: 3 of 3 pass. MLX: the cold-start case fails on the per-step gradient (relative error 1.8e-3 against a 1e-4 threshold); the learner therefore ran on the CPU |
| Training run (2026-11-27 00:41?05:38) | 1024 envs ? 24 steps ? 1500 iterations = 36.9 M transitions; 4.5 h of rollout + update (about 5 h with evaluations); median ~2,250 transitions/s |
| Earlier run without the mirror loss (2026-11-26) | 2048 envs, stopped at iteration 1418 (69.7 M transitions); median ~2,730 transitions/s; the evaluation policy stood still (0.005 m/s at a 0.03 m/s command) |
| Physics audit during training | every iteration replays sampled worlds on CPU MuJoCo; no NaN, no guard trips |
| Sim-to-sim: exported policy (`.pt`, ONNX) run back in the original mjlab task, 64 worlds ? 500 steps per case | survival 0.97?1.00 over 12 cases (6 commands ? 2 randomization settings); the project's own shipped walking policy: 0.02?0.08 in the same installed task |
| Velocity tracking in mjlab | command 0.3 m/s ? 0.19?0.20 m/s; zero command ? 0.04?0.05 m/s forward drift |

Lessons that carried over to this repository: per-op launch overhead dominates (hence fused kernels), MLX FP32
matmuls are not accurate enough for the PPO update as-is, and host-side task code limits throughput (here
~2,250?2,730 transitions/s; see the environment throughput above for the G1 task layer on the GPU).

## Provenance of the Metal results

The M6 runs were made during development from numbered bundles. The environment gate and environment throughput
in sections 3 and 4 come from the last bundle (r16, 2026-11-27 22:44), whose engine, task and gate sources are
line-for-line identical to this repository apart from comments, unused variables removed for release and two
layout assertions added; the release itself was re-verified on Windows with the same outputs as before the
cleanup. The outputs were recovered from a backup of the Mac taken on 2026-11-27 23:43.
