"""Action-chunking imitation of the target walker: regression, Diffusion Policy and Flow Matching.

    python scripts/train_chunk_policy.py collect --teacher checkpoints/velcatch_v1/catch.pt --out checkpoints/chunk/demos.npz
    python scripts/train_chunk_policy.py train --demos checkpoints/chunk/demos.npz --head flow --out checkpoints/chunk/flow.pt
    python scripts/train_chunk_policy.py survey --checkpoint checkpoints/chunk/flow.pt --execute 1 2 4 8

The student sees the walker's proprioception and where the marker is (not the velocity command the teacher
was given) and predicts the next `horizon` joint-target actions, 0.02 s each. Three heads share one network
size, one dataset and one optimiser, so a difference between them is the head:

  mse        regression onto the chunk
  diffusion  DDPM with a cosine schedule, predicting the clean chunk, sampled with 10 DDIM steps
  flow       rectified flow from noise to the chunk, sampled with 10 Euler steps

`survey` is the batched evaluator: published physics, one marker per robot, seeds of its own. The official
trace is `eval_velocity.py`, which loads these checkpoints too.
"""

import argparse
import json
import os
import sys
import time

import mujoco
import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
import train_velocity  # noqa: E402
from envs.velocity_command import (  # noqa: E402
    ACT_DIM, OBS_DIM, VelocityCommandVecEnv, goal_observation, target_command)

RADIUS = 0.45
SAMPLE_STEPS = 10


class ChunkPolicy(nn.Module):
    def __init__(self, head="flow", horizon=8, hidden=512):
        super().__init__()
        self.head, self.horizon, self.hidden = head, horizon, hidden
        self.dim = horizon * ACT_DIM
        extra = 0 if head == "mse" else self.dim + 16
        self.net = nn.Sequential(nn.Linear(OBS_DIM + extra, hidden), nn.SiLU(), nn.Linear(hidden, hidden),
                                 nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, self.dim))
        for name, size in (("om", OBS_DIM), ("am", ACT_DIM)):
            self.register_buffer(name, torch.zeros(size))
        for name, size in (("os", OBS_DIM), ("as_", ACT_DIM)):
            self.register_buffer(name, torch.ones(size))
        self.register_buffer("freq", 2.0 ** torch.arange(8) * np.pi / 2)

    def forward(self, x, obs, t):
        if self.head == "mse":
            return self.net(obs)
        angle = t[:, None] * self.freq
        return self.net(torch.cat([obs, x, angle.sin(), angle.cos()], 1))

    @staticmethod
    def alpha(t):       # cosine signal level: 1 at t=0 (clean), ~0 at t=1 (noise)
        return torch.cos(t * np.pi / 2 * 0.999)

    def loss(self, obs, chunk):
        obs, y = (obs - self.om) / self.os, ((chunk - self.am) / self.as_).flatten(1)
        if self.head == "mse":
            return (self(None, obs, None) - y).square().mean()
        t, noise = torch.rand(len(y)), torch.randn_like(y)
        if self.head == "flow":
            x = (1 - t)[:, None] * noise + t[:, None] * y
            return (self(x, obs, t) - (y - noise)).square().mean()
        a = self.alpha(t)[:, None]
        return (self(a * y + (1 - a ** 2).sqrt() * noise, obs, t) - y).square().mean()

    @torch.no_grad()
    def sample(self, obs, noise):
        """Chunk (n, horizon, act) for a batch of observations; `noise` is (n, horizon * act)."""
        obs, x, n = (obs - self.om) / self.os, noise, len(obs)
        if self.head == "mse":
            x = self(None, obs, None)
        elif self.head == "flow":
            for k in range(SAMPLE_STEPS):
                x = x + self(x, obs, torch.full((n,), k / SAMPLE_STEPS)) / SAMPLE_STEPS
        else:
            times = torch.linspace(1, 0, SAMPLE_STEPS + 1)
            for t, nxt in zip(times[:-1], times[1:]):
                clean = self(x, obs, t.repeat(n))
                a, b = self.alpha(t), self.alpha(nxt)
                eps = (x - a * clean) / (1 - a ** 2).sqrt()
                x = b * clean + (1 - b ** 2).clamp(min=0).sqrt() * eps
        return x.reshape(n, self.horizon, ACT_DIM) * self.as_ + self.am


class ChunkRunner:
    """Closed loop for n robots: replan every `execute` decisions, play the chunk open loop between."""

    goal = True

    def __init__(self, model, execute, n=1, seed=0):
        self.model, self.execute = model, min(execute, model.horizon)
        self.generator = torch.Generator().manual_seed(seed)
        self.age = np.full(n, self.execute)
        self.chunk = np.zeros((n, model.horizon, ACT_DIM))

    def reset(self):
        self.age[:] = self.execute

    def act(self, obs):
        due = np.flatnonzero(self.age >= self.execute)
        if len(due):
            noise = torch.randn(len(due), self.model.dim, generator=self.generator)
            self.chunk[due] = self.model.sample(torch.as_tensor(obs[due]), noise).numpy()
            self.age[due] = 0
        action = self.chunk[np.arange(len(obs)), self.age]
        self.age += 1
        return action


def load_chunk(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = ChunkPolicy(ck["head"], ck["horizon"], ck["hidden"])
    model.load_state_dict(ck["model"])
    return model.eval(), ck


def place(env, bank, share, rng):
    """Start `share` of the robots in handover states and the rest standing."""
    env.reset(fallen=False)
    nq = env.model.nq
    for i in np.flatnonzero(rng.random(env.n) < share):
        state = bank[rng.integers(len(bank))]
        env.data[i].qpos[:], env.data[i].qvel[:] = state[:nq], state[nq:]
        mujoco.mj_forward(env.model, env.data[i])
        env._read(i)
    env.push, env.episode_steps, env.stage = False, 10 ** 9, "recover"
    env.next_command[:] = 10 ** 9


def new_targets(env, targets, ids, rng):
    """The published marker: 2-5 m away, within 0.15 rad of the world x axis."""
    r, th = rng.uniform(2, 5, len(ids)), rng.uniform(-0.15, 0.15, len(ids))
    targets[ids] = env.qpos[ids, :2] + np.stack([r * np.cos(th), r * np.sin(th)], 1)


def rollout(env, targets, rng, act, steps, record=None):
    """Drive every robot to its marker; returns arrivals, first-arrival flags and who never fell."""
    alive, arrivals = np.ones(env.n, bool), np.zeros(env.n, int)
    for _ in range(steps):
        near = np.hypot(*(targets - env.qpos[:, :2]).T) <= RADIUS
        hit = np.flatnonzero(near & alive)
        arrivals[hit] += 1
        if len(hit):
            new_targets(env, targets, hit, rng)
        env.command[:] = np.concatenate([target_command(q, xy) for q, xy in zip(env.qpos, targets)])
        action, label = act(env.observe(), goal_observation(env.observe(), env.qpos, targets))
        if record is not None:
            record(label, alive.copy())
        alive &= ~env.step(action)[4]["fell"]
    return arrivals, alive


def collect(a):
    rng = np.random.default_rng(a.seed)
    teacher = train_velocity.load_policy(a.teacher)[0]
    bank = np.load(a.bank)["states"]
    obs, act, episode, kept, arrived = [], [], [], 0, 0
    for part in range(a.rounds):
        env = VelocityCommandVecEnv(a.num_envs, a.threads, "walk", a.seed + part)
        place(env, bank, 0.5, rng)
        targets = np.zeros((env.n, 2))
        new_targets(env, targets, np.arange(env.n), rng)
        # Execute a perturbed action and record the teacher's own: the data then shows how to come back.
        noisy = (rng.random(env.n) < 0.5)[:, None] * a.noise
        O, Y, M = [], [], []

        def policy(o, goal):
            clean = np.clip(teacher.act(o), -3, 3)
            return clean + noisy * rng.normal(size=clean.shape), (goal, clean)

        def record(label, alive):
            O.append(label[0]); Y.append(label[1].astype(np.float32)); M.append(alive)
        arrivals, alive = rollout(env, targets, rng, policy, 500, record)
        env.close()
        for i in np.flatnonzero(alive):       # only episodes that never fell are demonstrations
            obs.append(np.stack([o[i] for o in O])); act.append(np.stack([y[i] for y in Y]))
            episode.append(kept); kept += 1
        arrived += int((arrivals[alive] > 0).sum())
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out, obs=np.stack(obs), act=np.stack(act), seed=a.seed, teacher=a.teacher)
    print(f"{kept} of {a.rounds * a.num_envs} episodes kept, {arrived} reach a marker, "
          f"{kept * 500:,} decisions -> {a.out}")


def train(a):
    torch.manual_seed(a.seed)
    data = np.load(a.demos)
    n_val = max(1, len(data["obs"]) // 20)
    O, Y = torch.as_tensor(data["obs"]), torch.as_tensor(data["act"])
    model = ChunkPolicy(a.head, a.horizon, a.hidden)
    model.om[:], model.os[:] = O.flatten(0, 1).mean(0), O.flatten(0, 1).std(0) + 1e-3
    model.am[:], model.as_[:] = Y.flatten(0, 1).mean(0), Y.flatten(0, 1).std(0) + 1e-3
    ema = {k: v.clone() for k, v in model.state_dict().items()}
    optim = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim, a.iters)
    span, started = torch.arange(a.horizon), time.time()

    def batch(lo, hi, size):
        e, t = torch.randint(lo, hi, (size,)), torch.randint(0, O.shape[1] - a.horizon + 1, (size,))
        return O[e, t], Y[e[:, None], t[:, None] + span]
    for it in range(1, a.iters + 1):
        loss = model.loss(*batch(n_val, len(O), a.batch))
        optim.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step(); schedule.step()
        with torch.no_grad():
            for k, v in model.state_dict().items():
                ema[k].lerp_(v, 0.002 if it > 1000 else 0.02)
    model.load_state_dict(ema)
    o, y = batch(0, n_val, 4096)
    err = ((model.sample(o, torch.randn(len(o), model.dim)) - y) / model.as_).square().mean().item()
    torch.save({"model": model.state_dict(), "algo": "chunk_bc", "head": a.head, "horizon": a.horizon,
                "hidden": a.hidden, "seed": a.seed, "iters": a.iters, "val_mse": err, "demos": a.demos,
                "episodes": len(O), "minutes": (time.time() - started) / 60}, a.out)
    print(f"{a.head} H={a.horizon} seed {a.seed}: held-out sample MSE {err:.4f} (action variance = 1), "
          f"{(time.time() - started) / 60:.1f} min -> {a.out}")


def survey(a):
    bank = np.load(a.bank_test)["states"]
    out = []
    for path in a.checkpoint:
        for execute in a.execute:
            for start, share in (("upright", 0.0), ("handover", 1.0)):
                rng = np.random.default_rng(a.seed)
                env = VelocityCommandVecEnv(a.num_envs, a.threads, "walk", a.seed)
                place(env, bank, share, rng)
                targets = np.zeros((env.n, 2))
                new_targets(env, targets, np.arange(env.n), rng)
                if a.teacher_arm:
                    teacher = train_velocity.load_policy(path)[0]
                    act = lambda o, g: (teacher.act(o), None)      # noqa: E731
                else:
                    runner = ChunkRunner(load_chunk(path)[0], execute, env.n, a.seed)
                    act = lambda o, g: (runner.act(g), None)       # noqa: E731
                arrivals, alive = rollout(env, targets, rng, act, 500)
                env.close()
                row = {"checkpoint": path.replace("\\", "/"), "execute": execute, "start": start, "robots": a.num_envs,
                       "reached_upright": int((arrivals > 0).sum()), "markers": int(arrivals.sum()),
                       "never_fell": int(alive.sum())}
                out.append(row)
                print(json.dumps(row), flush=True)
    if a.out:
        with open(a.out, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(out, handle, indent=1)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--teacher", required=True); c.add_argument("--bank", default="checkpoints/handover/train.npz")
    c.add_argument("--rounds", type=int, default=3); c.add_argument("--noise", type=float, default=0.3)
    t = sub.add_parser("train")
    t.add_argument("--demos", required=True); t.add_argument("--head", choices=("mse", "diffusion", "flow"), required=True)
    t.add_argument("--horizon", type=int, default=8); t.add_argument("--hidden", type=int, default=512)
    t.add_argument("--iters", type=int, default=20000); t.add_argument("--batch", type=int, default=512)
    t.add_argument("--lr", type=float, default=5e-4)
    s = sub.add_parser("survey")
    s.add_argument("--checkpoint", nargs="+", required=True); s.add_argument("--execute", type=int, nargs="+", default=[1])
    s.add_argument("--teacher-arm", action="store_true", help="The checkpoint is the velocity walker itself")
    s.add_argument("--bank-test", default="checkpoints/handover/test.npz")
    for q, seed, envs in ((c, 70000, 128), (t, 0, 0), (s, 80000, 128)):
        q.add_argument("--out", required=q is not s, default="")
        q.add_argument("--seed", type=int, default=seed)
        q.add_argument("--num-envs", type=int, default=envs)
        q.add_argument("--threads", type=int, default=3)
    a = p.parse_args()
    train_velocity.lower_priority()
    torch.set_num_threads(a.threads)
    {"collect": collect, "train": train, "survey": survey}[a.cmd](a)


if __name__ == "__main__":
    main()
