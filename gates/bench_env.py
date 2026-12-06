"""Closed-loop run of the batched velocity environment (mjb_env.VelocityEnv): fresh startup DR, env.reset(), random
actions (N(0, std)), auto resets. Reports throughput (control steps and physics substeps per second, ms per step),
episode statistics and sanity (finite observations/rewards, reset fractions, push and command resample rates vs the
configured intervals).

  python bench_env.py MODEL.xml TASK_DIR --worlds 4096 --steps 200 [--backend mlx] [--action-std 0.3]
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

from metal_mujoco import mjb_env as EV
from metal_mujoco import mjb_task as TK
from metal_mujoco import mjb_xp


def main():
    import mujoco as mj
    ap = argparse.ArgumentParser()
    ap.add_argument("xml")
    ap.add_argument("task_dir")
    ap.add_argument("--worlds", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--backend", default="numpy")
    ap.add_argument("--action-std", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    meta = TK.load_meta(Path(a.task_dir)/"meta.json")
    m = mj.MjModel.from_xml_path(a.xml)
    xp = mjb_xp.XP(a.backend)
    W = a.worlds
    t0 = time.time()
    env = EV.VelocityEnv(m, meta, xp, W, seed=a.seed)
    obs = env.reset()
    t_init = time.time()-t0
    rng = np.random.default_rng(a.seed)
    nj = env.task.nj
    n = lambda v: np.asarray(xp.to_numpy(v), np.float64)  # noqa: E731
    acts = [xp.asarray(rng.normal(0., a.action_std, (W, nj))) for _ in range(4)]
    rew_sum, resets, pushes, timeouts, finite = 0., 0, 0, 0, True
    times = []
    terms = {k: 0. for k in meta["rewards"]}
    for i in range(a.steps):
        t1 = time.time()
        obs, tot, reset, info = env.step(acts[i % 4])
        if a.backend == "mlx":
            xp.eval(tot)
        times.append(time.time()-t1)
        if i % 10 == 0 or i == a.steps-1:
            o, r = n(obs["critic"]), n(tot)
            finite &= bool(np.isfinite(o).all() and np.isfinite(r).all())
        rew_sum += float(n(tot).mean())
        resets += int(n(reset).sum())
        pushes += int(n(info["pushed"]).sum())
        timeouts += int(n(info["time_out"]).sum())
        for k in terms:
            terms[k] += float(n(info["rew_terms"][k]).mean())
    warm = np.array(times[min(10, len(times)-1):])
    ms = float(np.median(warm))*1e3
    K = env.K
    rep = dict(backend=a.backend, worlds=W, steps=a.steps, init_s=round(t_init, 2), first_step_s=round(times[0], 2),
               ms_per_step=round(ms, 2), ms_per_step_mean=round(float(warm.mean())*1e3, 2),
               env_steps_per_s=int(W/(ms/1e3)), substeps_per_s=int(W*K/(ms/1e3)),
               finite=finite, mean_reward_per_step=round(rew_sum/a.steps, 5),
               resets_per_world_step=round(resets/(W*a.steps), 5), timeouts=timeouts,
               pushes_per_world_s=round(pushes/(W*a.steps*env.task.step_dt), 4),
               nominal_pushes_per_world_s_without_resets=round(1/np.mean(meta["events"]["push_robot"]["interval_range_s"]), 4),
               mean_terms={k: round(v/a.steps, 5) for k, v in terms.items()},
               ncon_mean=round(float(n(info["ncon"]).mean()), 2))
    ok = finite and resets > 0 and pushes > 0
    print("ENV_BENCH_OK" if ok else "ENV_BENCH_FAILED", json.dumps(rep), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
