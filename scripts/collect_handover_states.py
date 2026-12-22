"""Record the states in which `walker_recovery_v1` first brings a fallen ragdoll up into the standing band.

    python scripts/collect_handover_states.py --out checkpoints/handover/train.npz --seed 50000

The recovery specialist stands most fallen robots up but does not keep them there. These are the states a
walking policy has to take over from, so the `catch` stage of `train_velocity.py` starts episodes in them.
Fallen starts are drawn from the published resets with their own seeds, never the evaluation's 11-30.
"""

import argparse
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
import eval_phase1  # noqa: E402
import train_velocity  # noqa: E402
from envs.velocity_command import VelocityCommandVecEnv, handover_ready, rotation_columns  # noqa: E402

RECOVERY = os.path.join(ROOT, "checkpoints", "walker_recovery_v1", "sac_ckpt_20000000.pt")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=50000)
    p.add_argument("--num-envs", type=int, default=128)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--steps", type=int, default=3000, help="Published steps per environment")
    a = p.parse_args()
    train_velocity.lower_priority()
    torch.set_num_threads(2)
    ck = torch.load(RECOVERY, map_location="cpu", weights_only=False)
    agent = eval_phase1.SACAgent(46, eval_phase1.ACTION_SPACE)
    agent.load_state_dict(ck["actor_state_dict"])
    rms = ck["obs_rms"]
    env = VelocityCommandVecEnv(a.num_envs, a.threads, "walk", a.seed)
    env.reset(fallen=True)
    age, states, attempts = np.zeros(env.n, int), [], 0
    for _ in range(a.steps):
        up = rotation_columns(env.qpos[:, 3:7])[0][:, 2:]
        obs = np.concatenate([env.qpos[:, 2:], env.qvel, up], 1)
        obs = np.clip((obs - rms.mean) / np.sqrt(rms.var + 1e-8), -10, 10)
        with torch.no_grad():
            ctrl = agent.get_action(torch.as_tensor(obs, dtype=torch.float32), deterministic=True)[0].numpy()
        list(env.pool.map(lambda c: env._work(c, ctrl), env.chunks))
        age += 1
        ready = handover_ready(env.qpos[:, 2], rotation_columns(env.qpos[:, 3:7])[0][:, 2])
        for i in np.flatnonzero(ready):
            states.append(np.concatenate([env.qpos[i], env.qvel[i]]))
        done = np.flatnonzero(ready | (age >= 1000))
        if len(done):
            attempts += len(done)
            env.reset(done, fallen=True)
            age[done] = 0
    env.close()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez_compressed(a.out, states=np.array(states))
    print(f"{len(states)} handover states from {attempts} finished attempts -> {a.out}")


if __name__ == "__main__":
    main()
