"""Score the velocity-command walker on the target task, in the published env and on the published seeds.

    python scripts/eval_velocity.py --checkpoint checkpoints/velwalk_v1/walk.pt --out benchmarks/x.json

Same 20 episodes (seeds 11-30, 1,000 steps, `mixed` resets, v9 physics) and the same per-step trace as
every target arm (`bench_approach_mechanism.trace_episode`). The marker reaches the policy only through
`target_command`: the walker itself was never trained on targets. Two reset modes are scored, because
`mixed` starts most episodes on the floor and `upright` does not, and two ways of getting up:

  * `own`      - the walker's own policy from the first step;
  * `recovery` - `walker_recovery_v1` whenever the body is down, handing over once it is standing.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
import gymnasium as gym  # noqa: E402

import bench_approach_mechanism as bam  # noqa: E402
import eval_phase1  # noqa: E402
import train_chunk_policy  # noqa: E402
import train_velocity  # noqa: E402
from envs.velocity_command import HOLD, Controller, goal_observation, handover_ready, target_command  # noqa: E402

RECOVERY = os.path.join("checkpoints", "walker_recovery_v1", "sac_ckpt_20000000.pt")


class TargetWalker:
    """obs -> published action. Reads qpos/qvel from the env because the walker's observation is its own."""

    def __init__(self, env, policy, speed, recovery=None):
        self.env, self.policy, self.speed, self.recovery = env.unwrapped, policy, speed, recovery
        self.ctl = Controller(self.env.model)

    def start(self):
        self.ctl.reset(np.array([0]), 0.0)
        self.t, self.action, self.down = 0, np.zeros((1, 17)), True
        self.fresh()

    def fresh(self):
        if hasattr(self.policy, "reset"):      # a chunk policy drops its half-played chunk
            self.policy.reset()

    def __call__(self, obs):
        d = self.env.data
        qpos, qvel = d.qpos.copy(), d.qvel.copy()
        if self.recovery is not None:
            z, up = qpos[2], self.env.upright_factor
            # Hysteresis: hand over on entering the standing band, take back only when clearly fallen.
            was, self.down = self.down, not handover_ready(z, up) if self.down else (z < 0.85 or up < 0.5)
            if self.down:
                return self.recovery(obs[:46])
            if was:
                self.ctl.reset(np.array([0]), 0.0)
                self.t = 0
                self.fresh()
        if self.t % HOLD == 0:
            command = target_command(qpos, self.env._target_xy, self.speed)
            obs = self.ctl.observe(qpos[None], qvel[None], command)
            if getattr(self.policy, "goal", False):
                obs = goal_observation(obs, qpos[None], self.env._target_xy[None])
            self.action = self.policy.act(obs)
            torque = self.ctl.torque(self.action, qpos[None], qvel[None])[0]
            self.ctl.advance(self.action)
        else:
            torque = self.ctl.torque(self.action, qpos[None], qvel[None])[0]
        self.t += 1
        return torque


def score(policy, reset_mode, getup, speed, episodes, seed, steps=1000):
    recovery = None
    if getup == "recovery":
        recovery = eval_phase1.build_policy(os.path.join(ROOT, RECOVERY), "cpu")[3]
    env = gym.make("WalkerRagdoll-v0", reset_mode=reset_mode, task_phase="target")
    walker = TargetWalker(env, policy, speed, recovery)
    traces = []
    for ep in range(episodes):
        before = env.unwrapped._curriculum_level
        trace = bam.trace_episode(env, walker, walker.start, seed, ep, steps,
                                  float(env.unwrapped._target_radius))
        trace["targets_reached_upright"] = env.unwrapped._curriculum_level - before
        traces.append(trace)
    env.close()
    runs = [t["longest_band_run_s"] for t in traces]
    return {
        "reset_mode": reset_mode, "getup": getup, "speed_command": speed, "episodes": episodes, "seed": seed,
        "reached_distance_only": sum(t["reached_target"] for t in traces),
        "reached_upright": sum(t["reached_target_upright"] for t in traces),
        "targets_reached_upright_total": sum(t["targets_reached_upright"] for t in traces),
        "episodes_starting_in_band": sum(t["start_in_band"] for t in traces),
        "episodes_never_in_band": sum(t["pct_steps_in_band"] == 0 for t in traces),
        "episodes_with_band_run_ge_2s": sum(r >= 2 for r in runs),
        "max_longest_band_run_s": max(runs), "median_longest_band_run_s": float(np.median(runs)),
        "mean_pct_steps_in_band": round(float(np.mean([t["pct_steps_in_band"] for t in traces])), 2),
        "falls_per_episode": round(float(np.mean([t["n_falls"] for t in traces])), 2),
        "per_episode": traces,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--speed", type=float, default=0.9)
    p.add_argument("--execute", type=int, default=1, help="Chunk policies: decisions played per plan")
    p.add_argument("--arms", nargs="+", default=["upright:own", "mixed:own", "mixed:recovery"])
    p.add_argument("--out", default="")
    a = p.parse_args()
    train_velocity.lower_priority()
    if torch.load(a.checkpoint, map_location="cpu", weights_only=False)["algo"] == "chunk_bc":
        model, ck = train_chunk_policy.load_chunk(a.checkpoint)
        policy = train_chunk_policy.ChunkRunner(model, a.execute)
        meta = {"execute": a.execute, **{k: v for k, v in ck.items() if k != "model"}}
    else:
        policy, ck = train_velocity.load_policy(a.checkpoint)
        meta = {"stage": ck["stage"], "policy_decisions": ck["steps"], "train_args": ck["args"]}
    result = {"protocol": "seeds seed..seed+episodes-1, 1000 published steps, v9 physics, device cpu",
              "checkpoint": a.checkpoint.replace("\\", "/"), **meta, "arms": {}}
    for arm in a.arms:
        reset_mode, getup = arm.split(":")
        r = score(policy, reset_mode, getup, a.speed, a.episodes, a.seed)
        result["arms"][arm] = r
        print(arm, {k: v for k, v in r.items() if k != "per_episode"}, flush=True)
    if a.out:
        with open(os.path.join(ROOT, a.out), "w", encoding="utf-8", newline="\n") as handle:
            json.dump(result, handle, indent=1)
        print("wrote", a.out)


if __name__ == "__main__":
    main()
