"""metal-mujoco: a batched MuJoCo (mujoco_warp 3.8.1 semantics) physics engine for Apple GPUs via MLX/Metal.

Modules
  mjm_*       NumPy FP64 reference implementation (smooth dynamics, collision, constraints + Newton, step).
  mjb_xp      array backend shim (NumPy FP64/FP32 or MLX FP32).
  mjb_*       batched engine; mjb_kernels holds the fused Metal kernel sources.
  kshim       runs the Metal kernel sources as C++ on the CPU (development and tests without a Mac).
  mjb_task, mjb_task_sensors, mjb_env
              experimental: mjlab 1.3.0 Mjlab-Velocity-Flat-Unitree-G1 task layer and environment.
"""

__version__ = "0.1.0.dev0"
