# metal-mujoco

Batched MuJoCo physics for Apple GPUs. The engine reproduces the semantics of
[mujoco_warp](https://github.com/google-deepmind/mujoco_warp) 3.8.1 (the engine
[mjlab](https://github.com/mujocolab/mjlab) trains with) and runs it as fused Metal kernels through
[MLX](https://github.com/ml-explore/mlx). The goal is mjlab-style reinforcement learning for legged robots on a Mac
GPU instead of the CPU.

[中文说明](README_zh.md)

> **Status: research code, pre-release.** The physics engine is verified on the real mjlab Unitree G1 model, on
> Metal and against MuJoCo / mujoco_warp. The G1 task layer and environment pass their replay gates on Metal but
> are still experimental. There is **no RL trainer** in this release: you get the GPU physics and the environment,
> not a training loop.

## Strengths and limitations

### Strengths

- **Runs mjlab physics on an Apple GPU.** NVIDIA Warp has no Metal backend, so on a Mac mujoco_warp and mjlab run
  on the CPU. The only other Metal port we found (a third-party mujoco_warp fork, 0.0.7 when tested) could not build
  an engine for any of six MuJoCo Menagerie robots and has no `implicitfast`, which every mjlab task uses.
- **Every number is checked against an independent reference.** FP64 NumPy reference vs MuJoCo C and mujoco_warp;
  batched engine and kernels vs the reference; task layer vs mjlab's own recordings (with the random draws mjlab made
  injected). Most gates include a deliberately broken variant that must fail. Results: [docs/results.md](docs/results.md).
- **Fast enough to be useful on the GPU.** Real G1 (nv = 35) on an M6 Mac mini: 4096 worlds take 26–30 ms per
  5 ms physics substep (~137,000–157,000 world-substeps/s). Fusing the stages into Metal kernels took the 4096-world
  substep from 1734 ms (op-by-op MLX) to ~30 ms. The full G1 environment (4 substeps + task layer per control step)
  runs at ~12,100 env steps/s with 4096 worlds.
- **Per-world domain randomization** of friction, body inertial offsets and the derived `invweight0`, as mjlab
  randomizes them.
- **Kernel development without a Mac.** `kshim` compiles the Metal kernel text as C++ and runs it on the CPU; with
  `KSHIM_CFLAGS="-ffp-contract=fast -mfma"` its results matched the M6 bit for bit. Every gate below runs on
  Windows and Linux.
- **No assets to license.** Robot models are exported from your own mjlab install; the exported `model.xml` is
  written with LF line endings and has identical content on Windows and macOS.
- **Small and readable:** ~7,500 lines of Python plus Metal source in strings; no build step.

### Limitations

- **No trainer and no training result.** There is no PPO / learner on MLX yet and no G1 policy trained with this
  engine. (A separate, robot-specific MicroDuck pipeline did train on the M6; it is not part of this repository.
  Its numbers are in [docs/results.md](docs/results.md#6-case-study-gpu-training-of-a-small-robot-on-the-m6-not-part-of-this-repository).)
- **No speed-up claim.** The same model and world counts have not been timed in mjlab with Warp on the Mac CPU, and
  nothing has been compared with CUDA. The numbers above are absolute.
- **Narrow physics coverage.** Collision shapes: plane, sphere, capsule only (no mesh, box, cylinder, height field),
  so flat ground with capsule/sphere colliders. Pyramidal cones only (no elliptic / `condim` 6, which Go1 needs).
  No equality constraints, tendons, ball joints, mocap, actuator dynamics. Full list below.
- **One task.** The task layer implements `Mjlab-Velocity-Flat-Unitree-G1` of mjlab 1.3.0 only. The full
  environment step passes against mjlab on NumPy FP64 and on Metal.
- **The task layer is slow.** At 4096 worlds a control step takes 338 ms, of which the physics is only roughly
  130–150 ms; sensors, rewards and observations run as many small MLX operations and are not fused yet.
- **FP32 on the GPU.** Contacts at exactly zero distance can open or close differently from mjlab's own FP32 run;
  a few rows in contact-rich worlds exceed tolerance (counted in the gates, see results).
- **Fixed capacities.** Contacts beyond `nconmax` per world are dropped and reported in `info["overflow"]`; the SIMD
  solver needs nv ≤ 90.
- **Off the Mac it is a verification tool, not a simulator.** The NumPy / kshim path runs 64 G1 worlds at ~55 ms
  per control step on a desktop CPU.
- **Pinned stack:** MuJoCo 3.10, mujoco_warp 3.8.1, mjlab 1.3.0, MLX 0.32. Other versions are untested.
- **Research code:** no stable API, no CI; verification is the gate scripts, not a unit-test suite.

## Setup guide

### Which machine for what

| Machine | What runs | Install |
|---|---|---|
| Windows / Linux (x86-64) | reference implementation, all gates (kernels through kshim on the CPU), model export from mjlab | `.[kshim,oracle,mjlab]` |
| Mac with Apple Silicon | all of the above, plus the Metal backend (`--mlx` / `--backend mlx`) and benchmarks | `.[mlx,kshim,oracle,mjlab]` |

Python 3.10–3.13 (mjlab 1.3.0 does not support 3.14). 3.12 is what the steps below were verified with.

### 1. Install

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -e ".[kshim,oracle]"     # numpy, mujoco 3.10, ziglang, mujoco_warp 3.8.1
pip install -e ".[mlx]"              # Mac only: MLX 0.32
```

Check: `python -c "import metal_mujoco, mujoco, mujoco_warp; print('ok')"`.

### 2. Smoke test (about 1 minute, no robot model needed)

Run every command from the repository root.

```bash
python tools/make_prim_test_scene.py out/prim
python gates/gate_mjm_smooth.py out/prim/prim_euler.xml
python gates/gate_mjb_contact.py out/prim/prim.xml --states out/prim/prim_states.npz --fp64
```

Each gate prints one line, `<NAME>_OK {json}` or `<NAME>_FAILED {json}`, and exits non-zero on failure. The first
kernel gate compiles the kernels with zig (up to ~30 s); they are cached in the system temp folder (`kshim/`).

### 3. Get the G1 model from mjlab (about 1 minute)

Robot models are not distributed. Install mjlab 1.3.0 (CPU PyTorch is enough; it pulls in torch, ~1 GB) and export:

```bash
pip install -e ".[mjlab]"            # mjlab 1.3.0 + scipy (mjlab imports it without declaring it)
python tools/model_export.py --mjlab-task Mjlab-Velocity-Flat-Unitree-G1 --out out/g1
python tools/task_reference_export.py --task Mjlab-Velocity-Flat-Unitree-G1 --out out/g1_task --envs 16 --steps 120
python tools/task_reference_export.py --task Mjlab-Velocity-Flat-Unitree-G1 --out out/g1_task_env --envs 16 --steps 250 --seed 1
python tools/make_g1_test_scene.py out/g1_scene.xml
```

| Output | Content | Used by |
|---|---|---|
| `out/g1/model.xml` | collision-only G1 with the task's options and actuators (plus `report.json`, native MuJoCo rollouts) | engine, kernel and task gates |
| `out/g1_task/` | mjlab recording, 16 envs × 120 steps: inputs, sensors, reward terms, observations, per-env randomized fields | `gate_mjb_dr`, `gate_task_sensors`, `gate_task_terms` |
| `out/g1_task_env/` | the same, 16 × 250 steps, seed 1 (enough resets and pushes) | `gate_env_step`, `bench_env` |
| `out/g1_scene.xml` | development scene from the mjlab G1 asset | reference and solver gates |

`model_export.py` must end with `MODEL_EXPORT_OK`, `task_reference_export.py` with `TASK_EXPORT_OK`. The export can
run on any machine; copy `out/` to the Mac if mjlab is not installed there.

### 4. Verify on the CPU (any OS, about 3 minutes)

```bash
# reference implementation vs MuJoCo C / mujoco_warp
python gates/gate_mjm_smooth.py out/g1_scene.xml
python gates/gate_mjm_solver.py out/g1_scene.xml
python gates/gate_mjm_collision.py out/g1_scene.xml --mjw
python gates/gate_mjw_oracle.py out/g1_scene.xml
python gates/gate_mjw_steps.py out/g1_scene.xml
# batched engine and Metal kernels (kernels as C++ via kshim)
python gates/gate_mjb_engine.py out/g1_scene.xml
python gates/gate_mjb_engine.py out/g1_scene.xml --fp32
python gates/gate_mjb_kernels.py out/g1_scene.xml
python gates/gate_mjb_smooth.py out/g1/model.xml
python gates/gate_mjb_contact.py out/g1/model.xml
python gates/gate_mjb_dr.py out/g1/model.xml out/g1_task
# G1 task layer (experimental)
python gates/gate_task_sensors.py out/g1/model.xml out/g1_task --steps 40
python gates/gate_task_terms.py out/g1/model.xml out/g1_task
python gates/gate_env_step.py out/g1/model.xml out/g1_task_env
python gates/bench_env.py out/g1/model.xml out/g1_task_env --worlds 64 --steps 150
```

All of these should print `_OK`. The mujoco_warp gates use Warp's default device (CUDA if present, else the CPU);
their numbers vary slightly from run to run, and they compare against envelopes, not exact values.

### 5. Run on Metal (Mac)

Add `--mlx` (kernel gates) or `--backend mlx` (engine and task gates):

```bash
python gates/gate_mjb_kernels.py out/g1_scene.xml --mlx
python gates/gate_mjb_smooth.py out/g1/model.xml --mlx
python gates/gate_mjb_contact.py out/g1/model.xml --mlx
python gates/gate_mjb_engine.py out/g1/model.xml --backend mlx
python gates/gate_mjb_dr.py out/g1/model.xml out/g1_task --backend mlx
python gates/gate_task_sensors.py out/g1/model.xml out/g1_task --backend mlx
python gates/gate_task_terms.py out/g1/model.xml out/g1_task --backend mlx
python gates/gate_env_step.py out/g1/model.xml out/g1_task_env --backend mlx
# benchmarks
python gates/gate_mjb_engine.py out/g1/model.xml --backend mlx --bench 64,1024,4096
python gates/bench_env.py out/g1/model.xml out/g1_task_env --worlds 1024 --steps 150 --backend mlx
```

For long runs keep the Mac awake (`caffeinate -i python ...`). Time after a warm-up: the GPU clock ramps up over
the first iterations.

### 6. Use the engine from Python

```python
import mujoco
import numpy as np
from metal_mujoco.mjb_step import Engine
from metal_mujoco.mjb_xp import XP

mjm = mujoco.MjModel.from_xml_path("out/g1/model.xml")
xp = XP("numpy")                    # XP("mlx") on a Mac: Metal kernels, FP32
eng = Engine(mjm, xp, nconmax=64)   # nconmax: contact slots per world

W = 256
qpos = np.tile(mjm.key_qpos[0], (W, 1))
qvel = np.zeros((W, mjm.nv))
ctrl = np.tile(mjm.key_ctrl[0], (W, 1))
st = eng.reset(qpos, qvel)
for _ in range(20):                 # 20 substeps of mjm.opt.timestep
    st, info = eng.step(st, ctrl)
print(xp.to_numpy(st["qpos"])[:, 2].mean(), xp.to_numpy(info["overflow"]).max())
```

`Engine.set_dr({...})` sets per-world `geom_friction`, `body_ipos`, `body_invweight0`, `dof_invweight0` (fused path:
MLX, or NumPy with `fused_smooth=True, fused_constraint=True`). The G1 environment is `metal_mujoco.mjb_env.VelocityEnv`;
see `gates/bench_env.py` for how to build it from an export.

### Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `ModuleNotFoundError: No module named 'scipy'` during export | mjlab 1.3.0 needs scipy but does not declare it: `pip install -e ".[mjlab]"` |
| `pip` cannot find mjlab 1.3.0 / torch | Python 3.14 is not supported by mjlab 1.3.0; use 3.10–3.13 |
| `No module named 'ziglang'` from a kernel gate | `pip install -e ".[kshim]"`; kernel gates without `--mlx` need it on every OS |
| `No module named 'mujoco_warp'` | `pip install -e ".[oracle]"` (only the `gate_mjw_*` and `--mjw` gates need it) |
| Large errors on Metal (around 1e-3) | `MLX_ENABLE_TF32=0` must be set before MLX is imported; `metal_mujoco.mjb_xp` sets it, so import it before your own `import mlx` |
| `NotImplementedError` when building an `Engine` | the model uses an unsupported feature (list below); `tools/feature_inventory.py --mjcf model.xml` shows what a model needs |
| `info["overflow"] > 0` | more contacts than `nconmax` in a world: raise `nconmax` |
| `gate_mjm_smooth` fails on `out/prim/prim.xml` | known: standalone free bodies under `implicitfast` (see below); the Euler variant `prim_euler.xml` passes |

### What was verified for this release

On Windows 11 with a fresh Python 3.12 virtual environment, steps 1–4 and the Python example in step 6 were run
exactly as written: every command passed, with the model and recordings exported by that environment's own mjlab
1.3.0 install (MuJoCo 3.10.0, mujoco_warp 3.8.1, warp-lang 1.12.1, torch 2.15 CPU). The exported `model.xml` had the
same content as the one used during development.

The Metal results in [docs/results.md](docs/results.md) were measured on an Apple M6 Mac mini (MLX 0.32.5) during
development, with the same gates, including `gate_env_step --backend mlx` and `bench_env --backend mlx`. The last
development bundle run on the Mac has the same sources as this release apart from comments and removed unused
variables. Step 5 as written above, from a fresh clone of this repository, has not been re-run on a Mac yet.

## Supported model features

- Joints: free, hinge, slide. Integrators: `implicitfast`, Euler.
- Collisions: plane–sphere, plane–capsule, sphere–sphere, sphere–capsule, capsule–capsule; margin/gap, contact
  parameter mixing, `condim` 1 and 3.
- Constraints: pyramidal friction cone, joint limits, dof friction loss. Newton solver only.
- Actuators: joint transmission, fixed/affine gain and bias (position, motor), control and force limits.
- Sensors (task layer): gyro, velocimeter, subtree angular momentum, contact sensors (found / net force).

Not supported: meshes, boxes, cylinders, height fields; elliptic cones and `condim` 6; equality constraints,
tendons, flex; ball joints; mocap bodies; fluid forces; actuator dynamics; joint stiffness and joint-level actuator
force limits. A standalone free body under `implicitfast` does not match MuJoCo (MuJoCo applies a midpoint rule to
it that is not ported); robots with a floating base are not affected.

## Performance (Apple M6 Mac mini, MLX 0.32.5, FP32)

Real mjlab G1 model, one 5 ms physics substep for all worlds (`gate_mjb_engine.py --backend mlx --bench`):

| Worlds | `Engine.step` | World-substeps / s |
|---|---|---|
| 64 | 5.2 ms | ~12,000 |
| 1024 | 10.1 ms | ~100,000 |
| 4096 | 30.0 ms (26.0 ms after GPU clock ramp-up) | ~137,000 (~157,000) |

At 4096 worlds the Newton solver takes about half of the step. Per-stage times and the development history are in
[docs/results.md](docs/results.md).

Full G1 environment, one control step (4 substeps + task layer) for all worlds (`bench_env.py --backend mlx`):

| Worlds | Control step | Env steps / s |
|---|---|---|
| 1024 | 121.6 ms | ~8,400 |
| 4096 | 338.0 ms | ~12,100 |

## Repository layout

| Path | Content |
|---|---|
| `src/metal_mujoco/mjm_*.py` | NumPy FP64 reference of mujoco_warp: smooth dynamics, collisions, constraint rows, Newton solver, integration |
| `src/metal_mujoco/mjb_xp.py` | array backend: NumPy (FP64/FP32) or MLX (FP32) |
| `src/metal_mujoco/mjb_*.py` | batched engine (`mjb_step.Engine`); `mjb_kernels.py` holds the Metal kernel sources |
| `src/metal_mujoco/kshim.py` | runs Metal kernel sources as C++ on the CPU |
| `src/metal_mujoco/mjb_task*.py`, `mjb_env.py` | experimental G1 velocity task layer and environment |
| `gates/` | verification gates, see [gates/README.md](gates/README.md) |
| `tools/` | model export, task recording, test scenes, feature inventory |
| `docs/` | [results](docs/results.md), [platform notes](docs/platform_notes.md) (MLX/Metal pitfalls, mujoco_warp vs MuJoCo C), [G1 task semantics](docs/g1_task_semantics.md) |

## Roadmap

1. Faster task layer on the GPU (fuse or compile sensors, rewards and observations).
2. Same-machine comparison with mjlab on the Mac CPU, and with mujoco_warp on an NVIDIA GPU.
3. MLX PPO learner with parity against rsl_rl, G1 training, and sim-to-sim back in mjlab.
4. More physics: elliptic cones / `condim` 6 (Go1), convex mesh collisions, terrain (boxes, height fields), ray casts.

## License

Apache License 2.0, see [LICENSE](LICENSE). Large parts are ports of mujoco_warp (Apache-2.0, The Newton
Developers) and follow MuJoCo (Apache-2.0, DeepMind); see [NOTICE](NOTICE). Robot assets are not included and keep
their own licenses.
