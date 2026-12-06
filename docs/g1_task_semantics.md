# mjlab 1.3.0 G1 velocity task: semantics

What `src/metal_mujoco/mjb_task.py`, `mjb_task_sensors.py` and `mjb_env.py` reproduce for
`Mjlab-Velocity-Flat-Unitree-G1` (mjlab 1.3.0 on mujoco_warp 3.8.1). File and line references are to the mjlab
1.3.0 source (`src/mjlab/...`) and mujoco_warp 3.8.1 (`mujoco_warp/_src/...`). Every item marked *verified* was
checked against recordings made with `tools/task_reference_export.py`.

Differences to later mjlab: 1.6.1 uses a biased `joint_pos` actor observation and an `init_velocity` option on
command reset; 1.3.0 has `init_velocity_prob` in `_resample_command` (default 0).

## Step order (`envs/manager_based_rl_env.py:372-472`, verified)

1. process action
2. 4 × (apply action, write data to sim, `sim.step`, `scene.update(physics_dt)`)
3. episode length += 1
4. terminations, then rewards — both see the kinematics of the last substep's forward (state *before* that
   substep's integration), while `qpos`/`qvel` are the last substep's output
5. reset done environments
6. `sim.forward()` at the post-step state (collision, constraint solve, sensors)
7. `command_manager.compute(step_dt)`
8. interval events (push)
9. `sim.sense()`, observations

IMU observations therefore see the velocity before the push (0 for reset worlds); the stored post-step `qvel`
includes the push (root dofs only).

## Rewards (`tasks/velocity/mdp/rewards.py`)

RewardManager: value = func · weight · dt; the logged step reward is func · weight. Weight-0 terms contribute 0.

| Term | Weight | Definition |
|---|---|---|
| track_linear_velocity | 2 | exp(−(‖cmd_xy − v_b,xy‖² + v_b,z²)/0.25), v_b = root link linear velocity in the body frame |
| track_angular_velocity | 2 | exp(−((cmd_z − ω_b,z)² + ‖ω_b,xy‖²)/0.5) |
| upright (torso_link) | 1 | exp(−‖g_b,xy‖²/0.2), g_b = gravity in the torso frame |
| pose (variable posture) | 1 | exp(−mean(err²/std²)), per-joint std by regime: standing < 0.05, walking < 1.5, running |
| body_ang_vel (torso) | −0.05 | ‖cvel_ang,xy‖² (world frame) |
| angular_momentum | −0.02 | ‖subtree angular momentum (pelvis)‖² |
| dof_pos_limits | −1 | sum of violations of the soft limits mean ± 0.5 · range · 0.9 |
| action_rate_l2 | −0.1 | ‖a − a_prev‖² (raw actions) |
| air_time | 0 | not computed |
| foot_clearance | −2 | Σ \|h − 0.1\| · ‖v_site,xy‖, active if ‖cmd_xy‖ + \|cmd_z\| > 0.05 |
| foot_swing_height | −0.25 | stateful swing peak heights; Σ (peak/0.1 − 1)² · first_contact · active |
| foot_slip | −0.1 | Σ ‖v_site,xy‖² · contact · active |
| soft_landing | −1e-5 | Σ ‖force‖ · first_contact · active |
| self_collisions | −1 | number of force-history entries (H = 4) with any \|f\| > 10 |

Rewards at step t use the command from before step t's resample (the command after step t−1's compute).

Terminations: `time_out` (episode length ≥ 1000 steps); `fell_over`: acos(−g_b,z) > 70° using the root (pelvis)
orientation from the stale forward.

## Observations

- actor (99): imu_lin_vel, imu_ang_vel, projected_gravity, joint_pos_rel (unbiased in 1.3.0), joint_vel_rel,
  last_action, command (plus noise when corruption is enabled).
- critic (111): the actor terms without noise, then foot_height (99:101), foot_air_time (101:103), foot_contact
  (103:105), foot_contact_forces as sign · log1p|f| (105:111).
- Last action is zeroed for reset environments.

## Commands (`velocity_command.py`)

Resample time U(3, 8) s; ranges x (−1, 1), y (−1, 1), yaw rate (−0.5, 0.5), heading (−π, π); 10% standing, 30%
heading, 20% forward-only; heading stiffness 0.5. `_update_command` runs every step: heading environments get
cmd_z = clip(0.5 · wrap(heading_target − heading_w), yaw-rate range); standing environments get zero commands. In
`env.reset()` the command update runs with dt = 0.

## Actions

processed = raw · scale + default joint position; actuator target = processed − encoder_bias (position actuators,
actuator order). Scale = 0.25 · effort / stiffness per actuator group.

## Sensors

- Built-in (`g1.xml`): gyro at site `imu_in_pelvis` = R_siteᵀ · cvel_ang; velocimeter = R_siteᵀ · (cvel_lin −
  (site_pos − subtree_com[root]) × cvel_ang); subtree angular momentum at the pelvis.
- Contact sensors (`sensor.py:1766-1950`): a contact matches if its geom bodies are in the primary/secondary
  subtree or body; `found` = number of matches; net force = Σ dir · frameᵀ · force (global frame); `reduce none`
  with one slot gives the first match's force in its contact frame. Forces come from the pyramidal decode of
  `efc_force` (`support._decode_pyramid`): condim 1: f0 = r0; otherwise f0 = Σ rows, f_{i+1} = (r_{2i} − r_{2i+1})
  · μ_i. A contact with no constraint rows has zero force.
  - feet_ground: subtree of left/right `ankle_roll_link` vs body `terrain`, net force, air time tracked.
  - self_collision: subtree pelvis vs subtree pelvis, `reduce none`, 1 slot, history 4 (newest at index 0).
- Subtree angular momentum follows `smooth.subtree_vel` (per-body linear/angular momentum, subtree COM velocity,
  then the reverse accumulation over the tree).
- sensordata layout (24): 0 gyro, 3 velocimeter, 6 accelerometer (unused), 9 subtree angular momentum, 12/13 left
  foot found/force, 16/17 right foot found/force, 20/21 self-collision found/force. Sites in mjlab's compiled model
  are offset by the environment-origin sites; map by name.

## Sensor timing within a control step (verified)

mjlab caches `Sensor.data` (`sensor/sensor.py:96-111`); the cache is invalidated only by `update()` (every
substep) and `reset()` (any environment reset invalidates the whole sensor). The ray-cast post-processing in
`sim.sense()` does not invalidate it.

- Built-in sensors (IMU, angular momentum) read live sensordata: observations see post-forward values.
- Contact sensors in the critic observation: last-substep values if no environment reset in the step, post-forward
  values if any did. Rewards always see last-substep values.
- Foot height (`foot_height` observation, `foot_clearance`, `foot_swing_height`): on flat ground height =
  clamp(foot site z, 0, 1). Rewards at step t use the heights from step t−1's `sense()` (the state at the start of
  step t). Observations use the same, except in steps with any reset, where they use the post-step state.
- Air time (`sensor/contact_sensor.py:381-436`): updated per substep with elapsed = data.time − last_time:
  first contact after air: last_air = cur_air + elapsed; cur_air accumulates while not in contact, else 0; contact
  times symmetric. `compute_first_contact(dt)`: 0 < cur_contact < dt + 1e-8. `data.time` is FP32 (`time += dt`),
  so the first-contact decision at the 4-substep boundary depends on FP32 rounding; `mjb_task.AirTime` reproduces
  it bit for bit. Reset zeroes the buffers.

## Events and domain randomization (`velocity_env_cfg.py`)

- Startup: foot friction U(0.3, 1.2) shared by the foot geoms of an environment; encoder bias U(−0.015, 0.015);
  torso COM offset U(±0.025, ±0.025, ±0.03).
- Reset: base pose x, y ± 0.5, z 0.01–0.05, yaw ± π; joints at default; reset worlds get ctrl = 0 and warm start 0.
- Push: every 1–3 s, a velocity perturbation added to the root link world velocity from the forward, written back
  (angular part converted to the body frame).
