"""Train the ragdoll to track commanded velocities, stage by stage, on the CPU of a shared machine.

    python scripts/train_velocity.py --run-id velwalk_v1 --total-steps 20000000

PPO on `envs/velocity_command.py`. A stage is left only after its physical gate passes twice in a row:
seeded 10 s episodes in the published physics with the deterministic policy, scored on survival, tracking
error and distance actually covered. `--total-steps` counts policy decisions (two published steps each).

Resource use is a design constraint: one process, no GPU, below-normal priority, `--threads` physics
threads, and a pause whenever the machine has less than `--min-free-gb` of free RAM.
"""

import argparse
import ctypes
import json
import os
import sys
import time

import mujoco
import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from envs.velocity_command import (  # noqa: E402
    ACT_DIM, DT, MIRROR_IDX, MIRROR_SIGN, OBS_DIM, STAGES, VelocityCommandVecEnv, mirror_obs_map,
    rotation_columns)

ORDER = list(STAGES)
GATE_COMMANDS = {   # name: (command at full scale)
    "stand": (0, 0, 0), "forward": (0.8, 0, 0), "slow": (0.4, 0, 0), "back": (-0.3, 0, 0),
    "left": (0, 0.25, 0), "right": (0, -0.25, 0), "turn_left": (0.3, 0, 0.5), "turn_right": (0.3, 0, -0.5),
}


class Policy(nn.Module):
    def __init__(self, hidden=256):
        super().__init__()

        def mlp(out):
            return nn.Sequential(nn.Linear(OBS_DIM, hidden), nn.ELU(), nn.Linear(hidden, hidden), nn.ELU(),
                                 nn.Linear(hidden, 128), nn.ELU(), nn.Linear(128, out))
        self.actor, self.critic = mlp(ACT_DIM), mlp(1)
        self.logstd = nn.Parameter(torch.full((ACT_DIM,), -0.7))
        with torch.no_grad():
            self.actor[-1].weight.mul_(0.01)
            self.actor[-1].bias.zero_()
        self.register_buffer("mean", torch.zeros(OBS_DIM))
        self.register_buffer("var", torch.ones(OBS_DIM))
        self.register_buffer("count", torch.tensor(1e-4))

    def normalize(self, obs):
        return ((obs - self.mean) / torch.sqrt(self.var + 1e-4)).clamp(-8, 8)

    def update_stats(self, obs):
        m, v, n = obs.mean(0), obs.var(0, unbiased=False), obs.shape[0]
        total = self.count + n
        delta = m - self.mean
        self.var = (self.var * self.count + v * n + delta ** 2 * self.count * n / total) / total
        self.mean = self.mean + delta * n / total
        self.count = total

    @torch.no_grad()
    def act(self, obs):
        """Deterministic action for a numpy batch."""
        return self.actor(self.normalize(torch.as_tensor(obs))).numpy().astype(np.float64)


def free_ram_gb():
    """Free RAM, or on Windows the memory still left to commit when that is smaller.

    A CUDA build of torch reserves about 3 GB per process while touching under 0.5 GB, so several
    processes run into the commit limit (`MemoryError`) with plenty of RAM still free.
    """
    if os.name != "nt":
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2 ** 30

    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (n, ctypes.c_ulonglong) for n in ("total", "avail", "tp", "ap", "tv", "av", "ext")]
    status = Status()
    status.length = ctypes.sizeof(status)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return min(status.avail, status.ap) / 2 ** 30


def lower_priority():
    if os.name == "nt":
        k = ctypes.WinDLL("kernel32")
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        k.SetPriorityClass(k.GetCurrentProcess(), 0x4000)
    else:
        os.nice(10)


def run_gate(policy, stage, threads=8, seeds=8, seed=9000, steps=500):
    """Seeded 10 s episodes at fixed commands in the published physics; one row per command."""
    scale = {"balance": 0.0, "walk_easy": 0.35}.get(stage, 1.0)
    single = stage in ("balance", "getup")
    floor = stage in ("recover", "getup")
    names = ["stand"] if single else list(GATE_COMMANDS)
    seeds = seeds * 4 if single else seeds
    env = VelocityCommandVecEnv(len(names) * seeds, threads, "getup" if stage == "getup" else "walk", seed, "v9")
    env.push, env.episode_steps = False, 10 ** 9
    obs = env.reset(fallen=floor)
    command = np.repeat([np.array(GATE_COMMANDS[n], float) * scale for n in names], seeds, 0)
    env.stage = "recover"      # never auto-reset: a fallen robot stays where it fell
    env.next_command[:] = 10 ** 9
    settle = 150 if floor else 50
    alive = np.ones(env.n, bool)
    vel_sum, yaw_sum, up_steps, start = np.zeros((env.n, 2)), np.zeros(env.n), np.zeros(env.n), None
    try:
        for t in range(steps):
            env.command[:] = command
            obs = env.observe()
            _, _, _, _, info = env.step(policy.act(obs))
            if not floor:
                alive &= ~info["fell"]
            if t >= settle:
                _, yaw = rotation_columns(env.qpos[:, 3:7])
                c, s, v = np.cos(yaw), np.sin(yaw), env.qvel
                vel_sum += np.stack([c * v[:, 0] + s * v[:, 1], -s * v[:, 0] + c * v[:, 1]], 1)
                yaw_sum += v[:, 5]
                up_steps += ~info["fell"]
        if floor:
            alive = ~info["fell"]
    finally:
        env.close()
    k = steps - settle
    vel, yaw = vel_sum / k, yaw_sum / k
    rows = {}
    for j, name in enumerate(names):
        i = slice(j * seeds, (j + 1) * seeds)
        ok, cmd = alive[i], command[j * seeds]
        speed = float(np.hypot(*cmd[:2]))
        along = vel[i] @ cmd[:2] / speed if speed else np.zeros(seeds)
        rows[name] = {
            "command": cmd.round(3).tolist(), "survival": float(ok.mean()),
            "velocity_error": float(np.hypot(*(vel[i] - cmd[:2]).T)[ok].mean()) if ok.any() else None,
            "yaw_error": float(np.abs(yaw[i] - cmd[2])[ok].mean()) if ok.any() else None,
            "speed_ratio": float((along / speed)[ok].mean()) if speed and ok.any() else None,
        }
    survive = 0.95 if stage == "balance" else 0.75 if floor else 0.875
    limit = 0.15 if stage == "balance" else 0.20
    if stage == "getup":     # judged on being up at the end; the walker does the walking
        return rows["stand"]["survival"] >= 0.9, rows
    passed = all(r["survival"] >= survive and r["velocity_error"] is not None
                 and r["velocity_error"] <= limit and r["yaw_error"] <= 0.25
                 and (r["speed_ratio"] is None or r["speed_ratio"] >= 0.45) for r in rows.values())
    return passed, rows


def catch_rate(policy, bank, n=192, threads=8, steps=250):
    """Share of held-out handover states still standing after 5 s, half standing still, half walking."""
    env = VelocityCommandVecEnv(n, threads, "walk", 1, "v9")
    env.reset(fallen=False)
    nq = env.model.nq
    for i, state in enumerate(bank[np.linspace(0, len(bank) - 1, n).astype(int)]):
        env.data[i].qpos[:], env.data[i].qvel[:] = state[:nq], state[nq:]
        mujoco.mj_forward(env.model, env.data[i])
        env._read(i)
    env.push, env.episode_steps, env.stage = False, 10 ** 9, "recover"
    env.next_command[:] = 10 ** 9
    env.command[:] = 0.0
    env.command[::2, 0] = 0.6
    alive = np.ones(n, bool)
    try:
        for _ in range(steps):
            alive &= ~env.step(policy.act(env.observe()))[4]["fell"]
    finally:
        env.close()
    return float(alive.mean())


def save(path, policy, optim, meta):
    torch.save({"policy": policy.state_dict(), "optimizer": optim.state_dict(), "algo": "velocity_ppo",
                **meta}, path + ".tmp")
    os.replace(path + ".tmp", path)


def load_policy(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    policy = Policy()
    policy.load_state_dict(ck["policy"])
    return policy.eval(), ck


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run-id", required=True)
    p.add_argument("--total-steps", type=int, default=20_000_000, help="Policy decisions, 0.02 s each")
    p.add_argument("--start-stage", choices=ORDER, default="balance")
    p.add_argument("--stop-after", choices=ORDER, default="walk")
    p.add_argument("--init-from", default="", help="Checkpoint to continue the weights from")
    p.add_argument("--bank", default="", help="Handover states for the catch stage (train split)")
    p.add_argument("--bank-test", default="", help="Held-out handover states the catch gate is scored on")
    p.add_argument("--catch-gate", type=float, default=0.85)
    p.add_argument("--num-envs", type=int, default=256)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--physics-workers", type=int, default=0,
                   help="Step physics in this many processes instead of --threads threads (same bits, no GIL)")
    p.add_argument("--torch-threads", type=int, default=4)
    p.add_argument("--rollout", type=int, default=40)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatches", type=int, default=4)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--entropy", type=float, default=0.002)
    p.add_argument("--init-logstd", type=float, default=-0.7)
    p.add_argument("--target-kl", type=float, default=0.012)
    p.add_argument("--physics-preset", choices=("v9", "euler"), default="v9",
                   help="Training physics only; gates always run in the published world")
    p.add_argument("--gate-every", type=int, default=50, help="Updates between gates")
    p.add_argument("--min-free-gb", type=float, default=4.0)
    p.add_argument("--max-minutes", type=float, default=0, help="Stop cleanly after this long (0: never)")
    p.add_argument("--seed", type=int, default=7)
    a = p.parse_args()

    lower_priority()
    torch.set_num_threads(a.torch_threads)
    torch.manual_seed(a.seed)
    out = os.path.join(ROOT, "checkpoints", a.run_id)
    os.makedirs(out, exist_ok=True)
    log = open(os.path.join(out, "log.jsonl"), "a", encoding="utf-8")

    policy, steps, passes = Policy(), 0, 0
    policy.logstd.data.fill_(a.init_logstd)
    optim = torch.optim.Adam(policy.parameters(), lr=a.lr)
    stage = a.start_stage
    if a.init_from:
        ck = torch.load(a.init_from, map_location="cpu", weights_only=False)
        policy.load_state_dict(ck["policy"])
        optim.load_state_dict(ck["optimizer"])
        steps = ck["steps"]
    if stage == "catch" and not (a.bank and a.bank_test):
        p.error("the catch stage needs --bank and --bank-test")
    bank = np.load(a.bank)["states"] if a.bank else None
    held_out = np.load(a.bank_test)["states"] if a.bank_test else None
    if a.physics_workers:
        from envs.velocity_command_mp import ProcessVelocityVecEnv
        env = ProcessVelocityVecEnv(a.num_envs, a.physics_workers, stage, seed=a.seed,
                                    physics_preset=a.physics_preset, bank=bank)
    else:
        env = VelocityCommandVecEnv(a.num_envs, a.threads, stage, a.seed, a.physics_preset, bank=bank)
    obs = env.reset()
    env.t[:] = env.rng.integers(0, env.episode_steps // 2, env.n)   # desynchronise the timeouts
    env.next_command += env.t
    T, N = a.rollout, a.num_envs
    O = torch.zeros(T, N, OBS_DIM); A = torch.zeros(T, N, ACT_DIM)
    L, R, V, D = (torch.zeros(T, N) for _ in range(4))
    oi, os_ = (torch.as_tensor(x) for x in mirror_obs_map())
    ai, as_ = torch.as_tensor(MIRROR_IDX), torch.as_tensor(MIRROR_SIGN, dtype=torch.float32)
    lr, started, update, lengths = a.lr, time.time(), 0, []

    def meta():
        return {"steps": steps, "stage": stage, "seed": a.seed, "args": vars(a)}

    while steps < a.total_steps:
        while free_ram_gb() < a.min_free_gb:
            print(f"[pause] only {free_ram_gb():.1f} GB of RAM free", flush=True)
            time.sleep(30)
        update += 1
        stats = {"err": [], "yaw_err": [], "reward": []}
        for t in range(T):
            o = torch.as_tensor(obs)
            with torch.no_grad():
                x = policy.normalize(o)
                mean, std = policy.actor(x), policy.logstd.exp()
                act = mean + std * torch.randn_like(mean)
                O[t], A[t], V[t] = o, act, policy.critic(x)[:, 0]
                L[t] = torch.distributions.Normal(mean, std).log_prob(act).sum(1)
            obs, r, term, trunc, info = env.step(act.numpy().astype(np.float64))
            r = torch.as_tensor(r)
            if trunc.any():     # a timeout is not a fall: bootstrap through it
                with torch.no_grad():
                    last = policy.critic(policy.normalize(torch.as_tensor(info["final_obs"])))[:, 0]
                r = r + a.gamma * last * torch.as_tensor(trunc, dtype=torch.float32)
            R[t], D[t] = r, torch.as_tensor(term | trunc, dtype=torch.float32)
            lengths += info["length"][term | trunc].tolist()
            stats["err"].append(info["err"].mean()); stats["yaw_err"].append(info["yaw_err"].mean())
            stats["reward"].append(float(r.mean()))
        steps += T * N
        with torch.no_grad():
            nxt = policy.critic(policy.normalize(torch.as_tensor(obs)))[:, 0]
            adv, g = torch.zeros(T, N), torch.zeros(N)
            for t in reversed(range(T)):
                delta = R[t] + a.gamma * nxt * (1 - D[t]) - V[t]
                g = delta + a.gamma * 0.95 * (1 - D[t]) * g
                adv[t], nxt = g, V[t]
            ret = (adv + V).reshape(-1)
            adv = adv.reshape(-1)
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            fo, fa, fl = O.reshape(-1, OBS_DIM), A.reshape(-1, ACT_DIM), L.reshape(-1)
            x = policy.normalize(fo)
            xm = policy.normalize(fo[:, oi] * os_)
            old_mean, old_std = policy.actor(x), policy.logstd.exp()
        kls = []
        for _ in range(a.epochs):
            for mb in torch.randperm(T * N).chunk(a.minibatches):
                mean, std = policy.actor(x[mb]), policy.logstd.exp()
                dist = torch.distributions.Normal(mean, std)
                ratio = (dist.log_prob(fa[mb]).sum(1) - fl[mb]).exp()
                pg = -torch.min(ratio * adv[mb], ratio.clamp(0.8, 1.2) * adv[mb]).mean()
                vl = 0.5 * (policy.critic(x[mb])[:, 0] - ret[mb]).square().mean()
                mirror = (policy.actor(xm[mb]) - mean.detach()[:, ai] * as_).square().mean()
                loss = pg + 0.5 * vl - a.entropy * dist.entropy().sum(1).mean() + 0.5 * mirror
                optim.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                optim.step()
                with torch.no_grad():
                    kl = (torch.log(std / old_std) + (old_std ** 2 + (old_mean[mb] - mean) ** 2)
                          / (2 * std ** 2) - 0.5).sum(1).mean().item()
                    policy.logstd.clamp_(-2.0, 0.0)
                kls.append(kl)
                lr = max(lr / 1.5, 1e-5) if kl > 2 * a.target_kl else \
                    min(lr * 1.2, 1e-3) if kl < a.target_kl / 2 else lr
                for group in optim.param_groups:
                    group["lr"] = lr
        policy.update_stats(fo)

        if update % 10 == 0:
            row = {"update": update, "steps": steps, "stage": stage, "minutes": round((time.time() - started) / 60, 1),
                   "sps": int(update * T * N / (time.time() - started)), "reward": round(float(np.mean(stats["reward"])), 3),
                   "episode_s": round(float(np.mean(lengths[-400:])) * DT, 2) if lengths else None,
                   "vel_err": round(float(np.mean(stats["err"])), 3), "yaw_err": round(float(np.mean(stats["yaw_err"])), 3),
                   "std": round(float(policy.logstd.exp().mean()), 3), "kl": round(float(np.mean(kls)), 4),
                   "lr": round(lr, 6), "free_gb": round(free_ram_gb(), 1)}
            print(json.dumps(row), flush=True)
            log.write(json.dumps(row) + "\n"); log.flush()
            del lengths[:-400]
        stop = a.max_minutes and (time.time() - started) / 60 >= a.max_minutes
        if update % a.gate_every == 0 or stop:
            ok, rows = run_gate(policy, stage, a.threads)
            caught = catch_rate(policy, held_out, threads=a.threads) if stage == "catch" else None
            ok = ok and (caught is None or caught >= a.catch_gate)
            passes = passes + 1 if ok else 0
            row = {"gate": stage, "passed": ok, "in_a_row": passes, "steps": steps, "catch_rate": caught, "rows": rows}
            print("[gate]", stage, "PASS" if ok else "fail", caught, {k: (r["survival"], r["velocity_error"] and round(r["velocity_error"], 2)) for k, r in rows.items()}, flush=True)
            log.write(json.dumps(row) + "\n"); log.flush()
            save(os.path.join(out, "latest.pt"), policy, optim, meta())
            if passes >= 2:
                save(os.path.join(out, f"{stage}.pt"), policy, optim, {**meta(), "gate": rows})
                if stage == a.stop_after:
                    print(f"[done] {stage} certified at {steps:,} decisions", flush=True)
                    break
                stage, passes = ORDER[ORDER.index(stage) + 1], 0
                env.stage = stage
                obs = env.reset()
                print(f"[stage] -> {stage} at {steps:,} decisions", flush=True)
        if stop:
            print("[stop] time budget reached", flush=True)
            break
    save(os.path.join(out, "latest.pt"), policy, optim, meta())
    env.close()


if __name__ == "__main__":
    main()
