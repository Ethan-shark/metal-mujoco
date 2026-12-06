# metal-mujoco

在 Apple GPU 上运行的批量 MuJoCo 物理引擎。引擎按 [mujoco_warp](https://github.com/google-deepmind/mujoco_warp)
3.8.1 的语义实现（也就是 [mjlab](https://github.com/mujocolab/mjlab) 训练所用的引擎），通过
[MLX](https://github.com/ml-explore/mlx) 以融合 Metal 内核运行。目标是让 mjlab 风格的足式机器人强化学习能在 Mac 的
GPU 上跑，而不是只能用 CPU。

[English](README.md)

> **状态：研究代码，预发布。** 物理引擎已在 mjlab 的真实 Unitree G1 模型上验证，包括在 Metal 上运行以及对照
> MuJoCo / mujoco_warp。G1 任务层和环境在 Metal 上通过了回放门，但仍属实验性质。本版本**不含 RL 训练器**：提供的是
> GPU 物理和环境，没有训练循环。

## 优点与不足

### 优点

- **在 Apple GPU 上跑 mjlab 的物理。** NVIDIA Warp 没有 Metal 后端，所以在 Mac 上 mujoco_warp 和 mjlab 只能用 CPU。
  我们找到的另一个 Metal 移植（mujoco_warp 的第三方分叉，测试时为 0.0.7）在所试的 6 个 MuJoCo Menagerie 机器人上
  都建不起引擎，也不支持 mjlab 所有任务都用的 `implicitfast` 积分器。
- **每个数字都对照独立参考核验过。** FP64 NumPy 参考实现对照 MuJoCo C 和 mujoco_warp；批量引擎和内核对照参考实现；
  任务层对照 mjlab 自己的录制数据（并注入 mjlab 当时实际抽到的随机数）。多数门带故意改错的反例，反例必须报失败。
  结果见 [docs/results.md](docs/results.md)。
- **GPU 上速度可用。** 真实 G1（nv = 35）在 M6 Mac mini 上：4096 个世界推进一个 5 ms 物理子步需 26–30 ms
  （约 13.7–15.7 万 世界·子步/秒）。把各阶段融合成 Metal 内核后，4096 世界单个子步从逐算子 MLX 的 1734 ms 降到约 30 ms。
  完整的 G1 环境（每个控制步 4 个子步 + 任务层）在 4096 个世界时约 1.21 万 env steps/秒。
- **每个世界独立的域随机化**：摩擦、刚体质心偏移，以及由此推出的 `invweight0`，与 mjlab 的随机化方式一致。
- **不用 Mac 也能开发内核。** `kshim` 把 Metal 内核源码当 C++ 编译后在 CPU 上运行；设置
  `KSHIM_CFLAGS="-ffp-contract=fast -mfma"` 时，结果与 M6 逐位相同。下文所有门都能在 Windows 和 Linux 上跑。
- **不涉及资产授权。** 机器人模型从你自己安装的 mjlab 导出；导出的 `model.xml` 统一用 LF 换行，在 Windows 和
  macOS 上内容一致。
- **小而易读：** 约 7,500 行 Python，Metal 源码以字符串形式内嵌，无需构建步骤。

### 不足

- **没有训练器，也没有训练结果。** 还没有 MLX 上的 PPO / 学习器，也没有用本引擎训练出的 G1 策略。（另有一条
  MicroDuck 专用的训练链在 M6 上训练成功过，但不在本仓库中，数据见
  [docs/results.md](docs/results.md#6-case-study-gpu-training-of-a-small-robot-on-the-m6-not-part-of-this-repository) 第 6 节。）
- **不宣称加速倍数。** 还没在 Mac CPU 上用 mjlab + Warp 跑同样的模型和世界数，也没和 CUDA 比过。上面的数字是绝对值。
- **物理覆盖面窄。** 碰撞形状只有平面、球、胶囊（没有网格、盒、圆柱、高度场），即只适用于平地 + 胶囊/球碰撞体。
  只支持金字塔摩擦锥（没有椭圆锥 / `condim` 6，Go1 需要）。没有等式约束、肌腱、ball 关节、mocap、执行器动力学。
  完整列表见下文。
- **只有一个任务。** 任务层只实现了 mjlab 1.3.0 的 `Mjlab-Velocity-Flat-Unitree-G1`。完整的环境 step 在 NumPy FP64
  和 Metal 上都已对照 mjlab 通过。
- **任务层慢。** 4096 个世界时每个控制步 338 ms，其中物理只占约 130–150 ms；传感器、奖励和观测由大量零散的 MLX
  小算子组成，还没有融合。
- **GPU 上是 FP32。** 距离恰好为 0 的接触，可能与 mjlab 自己的 FP32 运行在开合上不同；接触密集的世界里有少数行
  超出容差（门里有计数，见结果文档）。
- **固定容量。** 每个世界超过 `nconmax` 的接触会被丢弃，数量记在 `info["overflow"]`；SIMD 求解器要求 nv ≤ 90。
- **离开 Mac 只是验证工具，不是仿真器。** NumPy / kshim 路径在台式机 CPU 上跑 64 个 G1 世界，每个控制步约 55 ms。
- **版本固定：** MuJoCo 3.10、mujoco_warp 3.8.1、mjlab 1.3.0、MLX 0.32，其他版本未测试。
- **研究代码：** API 不稳定，没有 CI；验证靠门脚本，不是单元测试套件。

## 配置指南

### 什么机器做什么

| 机器 | 能跑什么 | 安装 |
|---|---|---|
| Windows / Linux（x86-64） | 参考实现、所有门（内核经 kshim 在 CPU 上运行）、从 mjlab 导出模型 | `.[kshim,oracle,mjlab]` |
| Apple Silicon 的 Mac | 以上全部，外加 Metal 后端（`--mlx` / `--backend mlx`）和测速 | `.[mlx,kshim,oracle,mjlab]` |

Python 3.10–3.13（mjlab 1.3.0 不支持 3.14）。下面的步骤用 3.12 核验过。

### 1. 安装

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -e ".[kshim,oracle]"     # numpy、mujoco 3.10、ziglang、mujoco_warp 3.8.1
pip install -e ".[mlx]"              # 仅 Mac：MLX 0.32
```

检查：`python -c "import metal_mujoco, mujoco, mujoco_warp; print('ok')"`。

### 2. 冒烟测试（约 1 分钟，不需要机器人模型）

所有命令都在仓库根目录运行。

```bash
python tools/make_prim_test_scene.py out/prim
python gates/gate_mjm_smooth.py out/prim/prim_euler.xml
python gates/gate_mjb_contact.py out/prim/prim.xml --states out/prim/prim_states.npz --fp64
```

每个门输出一行 `<NAME>_OK {json}` 或 `<NAME>_FAILED {json}`，失败时退出码非 0。第一次跑内核门会用 zig 编译内核
（最多约 30 秒），之后缓存在系统临时目录的 `kshim/` 下。

### 3. 从 mjlab 导出 G1 模型（约 1 分钟）

仓库不分发机器人模型。安装 mjlab 1.3.0（CPU 版 PyTorch 即可；会装上 torch，约 1 GB）后导出：

```bash
pip install -e ".[mjlab]"            # mjlab 1.3.0 + scipy（mjlab 用到 scipy 但没声明依赖）
python tools/model_export.py --mjlab-task Mjlab-Velocity-Flat-Unitree-G1 --out out/g1
python tools/task_reference_export.py --task Mjlab-Velocity-Flat-Unitree-G1 --out out/g1_task --envs 16 --steps 120
python tools/task_reference_export.py --task Mjlab-Velocity-Flat-Unitree-G1 --out out/g1_task_env --envs 16 --steps 250 --seed 1
python tools/make_g1_test_scene.py out/g1_scene.xml
```

| 输出 | 内容 | 用途 |
|---|---|---|
| `out/g1/model.xml` | 只含碰撞几何的 G1，带任务的仿真选项和执行器（另有 `report.json` 和原生 MuJoCo 轨迹） | 引擎、内核和任务门 |
| `out/g1_task/` | mjlab 录制，16 环境 × 120 步：输入、传感器、奖励项、观测、每个环境的随机化参数 | `gate_mjb_dr`、`gate_task_sensors`、`gate_task_terms` |
| `out/g1_task_env/` | 同上，16 × 250 步，seed 1（reset 和 push 次数足够） | `gate_env_step`、`bench_env` |
| `out/g1_scene.xml` | 由 mjlab 的 G1 资产生成的开发用场景 | 参考实现和求解器的门 |

`model_export.py` 应以 `MODEL_EXPORT_OK` 结尾，`task_reference_export.py` 应以 `TASK_EXPORT_OK` 结尾。导出可以
在任何机器上做；如果 Mac 上没装 mjlab，把 `out/` 拷过去即可。

### 4. 在 CPU 上验证（任意系统，约 3 分钟）

```bash
# 参考实现 vs MuJoCo C / mujoco_warp
python gates/gate_mjm_smooth.py out/g1_scene.xml
python gates/gate_mjm_solver.py out/g1_scene.xml
python gates/gate_mjm_collision.py out/g1_scene.xml --mjw
python gates/gate_mjw_oracle.py out/g1_scene.xml
python gates/gate_mjw_steps.py out/g1_scene.xml
# 批量引擎和 Metal 内核（内核经 kshim 以 C++ 运行）
python gates/gate_mjb_engine.py out/g1_scene.xml
python gates/gate_mjb_engine.py out/g1_scene.xml --fp32
python gates/gate_mjb_kernels.py out/g1_scene.xml
python gates/gate_mjb_smooth.py out/g1/model.xml
python gates/gate_mjb_contact.py out/g1/model.xml
python gates/gate_mjb_dr.py out/g1/model.xml out/g1_task
# G1 任务层（实验性质）
python gates/gate_task_sensors.py out/g1/model.xml out/g1_task --steps 40
python gates/gate_task_terms.py out/g1/model.xml out/g1_task
python gates/gate_env_step.py out/g1/model.xml out/g1_task_env
python gates/bench_env.py out/g1/model.xml out/g1_task_env --worlds 64 --steps 150
```

以上都应输出 `_OK`。mujoco_warp 相关的门用 Warp 的默认设备（有 CUDA 用 CUDA，否则用 CPU）；它们的数值每次运行
略有差异，所以门比较的是容差包络，不是精确值。

### 5. 在 Metal 上运行（Mac）

内核门加 `--mlx`，引擎和任务门加 `--backend mlx`：

```bash
python gates/gate_mjb_kernels.py out/g1_scene.xml --mlx
python gates/gate_mjb_smooth.py out/g1/model.xml --mlx
python gates/gate_mjb_contact.py out/g1/model.xml --mlx
python gates/gate_mjb_engine.py out/g1/model.xml --backend mlx
python gates/gate_mjb_dr.py out/g1/model.xml out/g1_task --backend mlx
python gates/gate_task_sensors.py out/g1/model.xml out/g1_task --backend mlx
python gates/gate_task_terms.py out/g1/model.xml out/g1_task --backend mlx
python gates/gate_env_step.py out/g1/model.xml out/g1_task_env --backend mlx
# 测速
python gates/gate_mjb_engine.py out/g1/model.xml --backend mlx --bench 64,1024,4096
python gates/bench_env.py out/g1/model.xml out/g1_task_env --worlds 1024 --steps 150 --backend mlx
```

长时间运行时保持 Mac 不休眠（`caffeinate -i python ...`）。计时要在预热之后：GPU 频率在最初几次迭代中逐步爬升。

### 6. 在 Python 中使用引擎

```python
import mujoco
import numpy as np
from metal_mujoco.mjb_step import Engine
from metal_mujoco.mjb_xp import XP

mjm = mujoco.MjModel.from_xml_path("out/g1/model.xml")
xp = XP("numpy")                    # Mac 上用 XP("mlx")：Metal 内核，FP32
eng = Engine(mjm, xp, nconmax=64)   # nconmax：每个世界的接触槽位数

W = 256
qpos = np.tile(mjm.key_qpos[0], (W, 1))
qvel = np.zeros((W, mjm.nv))
ctrl = np.tile(mjm.key_ctrl[0], (W, 1))
st = eng.reset(qpos, qvel)
for _ in range(20):                 # 推进 20 个 mjm.opt.timestep 子步
    st, info = eng.step(st, ctrl)
print(xp.to_numpy(st["qpos"])[:, 2].mean(), xp.to_numpy(info["overflow"]).max())
```

`Engine.set_dr({...})` 设置每个世界的 `geom_friction`、`body_ipos`、`body_invweight0`、`dof_invweight0`（需要融合
路径：MLX，或 NumPy 加 `fused_smooth=True, fused_constraint=True`）。G1 环境是 `metal_mujoco.mjb_env.VelocityEnv`，
如何从导出数据构建它见 `gates/bench_env.py`。

### 常见问题

| 现象 | 原因 / 解决 |
|---|---|
| 导出时 `ModuleNotFoundError: No module named 'scipy'` | mjlab 1.3.0 需要 scipy 但没声明：`pip install -e ".[mjlab]"` |
| `pip` 找不到 mjlab 1.3.0 / torch | mjlab 1.3.0 不支持 Python 3.14；用 3.10–3.13 |
| 内核门报 `No module named 'ziglang'` | `pip install -e ".[kshim]"`；不加 `--mlx` 的内核门在任何系统上都需要它 |
| `No module named 'mujoco_warp'` | `pip install -e ".[oracle]"`（只有 `gate_mjw_*` 和带 `--mjw` 的门需要） |
| Metal 上误差偏大（1e-3 量级） | 必须在 MLX 首次导入前设置 `MLX_ENABLE_TF32=0`；`metal_mujoco.mjb_xp` 会自动设置，所以要先导入它，再 `import mlx` |
| 构建 `Engine` 时报 `NotImplementedError` | 模型用了不支持的特性（见下文）；用 `tools/feature_inventory.py --mjcf model.xml` 查看模型需要哪些特性 |
| `info["overflow"] > 0` | 某个世界的接触数超过 `nconmax`：调大 `nconmax` |
| `gate_mjm_smooth` 在 `out/prim/prim.xml` 上失败 | 已知问题：`implicitfast` 下的独立自由刚体（见下文）；Euler 版本 `prim_euler.xml` 能通过 |

### 本次发布核验了什么

在 Windows 11 上新建 Python 3.12 虚拟环境，按原文逐条执行了第 1–4 步和第 6 步的 Python 示例，全部通过。所用模型和
录制数据都由该环境自己安装的 mjlab 1.3.0 导出（MuJoCo 3.10.0、mujoco_warp 3.8.1、warp-lang 1.12.1、torch 2.15 CPU 版），
导出的 `model.xml` 与开发期间使用的内容一致。

[docs/results.md](docs/results.md) 里的 Metal 结果是开发期间在 Apple M6 Mac mini（MLX 0.32.5）上用同一批门测得的，
包括 `gate_env_step --backend mlx` 和 `bench_env --backend mlx`。最后一次在 Mac 上运行的开发包与本次发布的源码相同，
差别只有注释和删掉的无用变量。从全新 clone 的仓库按原文执行第 5 步，还没有在 Mac 上重跑过。

## 支持的模型特性

- 关节：free、hinge、slide。积分器：`implicitfast`、Euler。
- 碰撞：平面–球、平面–胶囊、球–球、球–胶囊、胶囊–胶囊；margin/gap，接触参数混合，`condim` 1 和 3。
- 约束：金字塔摩擦锥、关节限位、自由度摩擦损失。仅 Newton 求解器。
- 执行器：关节传动，fixed/affine 增益与偏置（position、motor），控制与力限幅。
- 传感器（任务层）：gyro、velocimeter、子树角动量、接触传感器（found / 合力）。

不支持：网格、盒、圆柱、高度场；椭圆锥与 `condim` 6；等式约束、肌腱、flex；ball 关节；mocap 刚体；流体力；
执行器动力学；关节刚度与关节级执行器力限。`implicitfast` 下的独立自由刚体与 MuJoCo 不一致（MuJoCo 对它使用的中点
规则未移植）；带浮动基座的机器人不受影响。

## 性能（Apple M6 Mac mini，MLX 0.32.5，FP32）

mjlab 真实 G1 模型，所有世界推进一个 5 ms 物理子步（`gate_mjb_engine.py --backend mlx --bench`）：

| 世界数 | `Engine.step` | 世界·子步 / 秒 |
|---|---|---|
| 64 | 5.2 ms | 约 12,000 |
| 1024 | 10.1 ms | 约 100,000 |
| 4096 | 30.0 ms（GPU 频率爬升后 26.0 ms） | 约 137,000（约 157,000） |

4096 个世界时 Newton 求解器约占一半时间。各阶段耗时和开发历程见 [docs/results.md](docs/results.md)。

完整的 G1 环境，所有世界推进一个控制步（4 个子步 + 任务层，`bench_env.py --backend mlx`）：

| 世界数 | 控制步耗时 | env steps / 秒 |
|---|---|---|
| 1024 | 121.6 ms | 约 8,400 |
| 4096 | 338.0 ms | 约 12,100 |

## 仓库结构

| 路径 | 内容 |
|---|---|
| `src/metal_mujoco/mjm_*.py` | mujoco_warp 的 NumPy FP64 参考实现：光滑动力学、碰撞、约束行、Newton 求解器、积分 |
| `src/metal_mujoco/mjb_xp.py` | 数组后端：NumPy（FP64/FP32）或 MLX（FP32） |
| `src/metal_mujoco/mjb_*.py` | 批量引擎（`mjb_step.Engine`）；`mjb_kernels.py` 存放 Metal 内核源码 |
| `src/metal_mujoco/kshim.py` | 把 Metal 内核源码当 C++ 在 CPU 上运行 |
| `src/metal_mujoco/mjb_task*.py`、`mjb_env.py` | 实验性质的 G1 速度任务层和环境 |
| `gates/` | 验证门，见 [gates/README.md](gates/README.md) |
| `tools/` | 模型导出、任务录制、测试场景、特性盘点 |
| `docs/` | [结果](docs/results.md)、[平台笔记](docs/platform_notes.md)（MLX/Metal 的坑、mujoco_warp 与 MuJoCo C 的差异）、[G1 任务语义](docs/g1_task_semantics.md) |

## 路线图

1. 加快 GPU 上的任务层（把传感器、奖励、观测融合或编译）。
2. 同机对比 mjlab 在 Mac CPU 上的速度，以及 mujoco_warp 在 NVIDIA GPU 上的速度。
3. MLX PPO 学习器（对照 rsl_rl）、G1 训练、回到 mjlab 做 sim-to-sim。
4. 更多物理：椭圆锥 / `condim` 6（Go1）、凸网格碰撞、地形（盒、高度场）、射线检测。

## 许可证

Apache License 2.0，见 [LICENSE](LICENSE)。大部分代码移植自 mujoco_warp（Apache-2.0，The Newton Developers），
并遵循 MuJoCo（Apache-2.0，DeepMind）的实现，见 [NOTICE](NOTICE)。仓库不包含机器人资产，它们保持各自的许可证。
