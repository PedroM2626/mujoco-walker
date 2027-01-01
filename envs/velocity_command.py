"""Velocity-command walking for the ragdoll: a batched environment and the controller around it.

The target arms in this repository learn "go to the marker" directly. This module splits that in two,
the way `boxer-rl` trains its G1: first a policy that tracks a commanded velocity (forward, sideways,
turning), then a few lines of navigation that turn "where the marker is" into such a command.

Two things keep the result comparable with every other arm:

* The policy never leaves the published action interface. It outputs joint targets every 0.02 s and a PD
  law turns them into the same 17 torques in [-1, 1], recomputed every published step (0.01 s).
* Physics is `mj_step` on the published model, with resets drawn by `WalkerRagdollEnv` itself.

It is one process: N `MjData` stepped by a few threads (`mj_step` releases the GIL), about 200 MB for
256 robots, where the process-per-robot backend loads a Python interpreter and torch for each.
"""

from concurrent.futures import ThreadPoolExecutor

import mujoco
import numpy as np

from envs.walker_ragdoll_env import WalkerRagdollEnv

HOLD = 2                 # published steps per policy decision
STEP_DT = 0.01           # one published step: 5 substeps of 0.002 s
DT = HOLD * STEP_DT
GAIT_PERIOD = 0.70       # seconds per full left+right cycle
FOOT_RADIUS = 0.075
OBS_DIM = 66
ACT_DIM = 17

# In actuator order: abdomen y,z,x; right hip x,z,y, knee; left hip x,z,y, knee; right arm x3; left arm x3.
Q0 = np.array([0, 0, 0, 0, 0, -.30, -.55, 0, 0, -.30, -.55, 0, 0, -.5, 0, 0, -.5], dtype=np.float64)
KP = np.array([150, 150, 150, 150, 80, 250, 250, 150, 80, 250, 250] + [20] * 6, dtype=np.float64)
KD = np.array([5, 5, 5, 5, 3, 8, 6, 5, 3, 8, 6] + [1] * 6, dtype=np.float64)
SCALE = np.array([.3, .3, .3, .3, .3, .6, .7, .3, .3, .6, .7] + [.3] * 6, dtype=np.float64)
POSE_COST = np.array([.5, .5, .5, .5, .5, 0, 0, .5, .5, 0, 0] + [.1] * 6, dtype=np.float64)

# Left/right mirror. Hip, knee and elbow axes are already mirrored in the XML, so those values swap sides
# unchanged; abdomen yaw/roll and both shoulder axes change sign.
MIRROR_IDX = np.array([0, 1, 2, 7, 8, 9, 10, 3, 4, 5, 6, 14, 15, 16, 11, 12, 13])
MIRROR_SIGN = np.array([1, -1, -1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, 1, -1, -1, 1], dtype=np.float64)

# vx, vy (m/s, heading frame), yaw rate (rad/s), and the share of zero commands: boxer-rl's ladder,
# with a faster forward end because this task gives 10 s to cover up to 5 m.
STAGES = {
    "balance": {"vx": (-0.05, 0.05), "vy": (-0.02, 0.02), "yaw": (-0.05, 0.05), "zero": 0.7},
    "walk_easy": {"vx": (-0.10, 0.35), "vy": (-0.08, 0.08), "yaw": (-0.20, 0.20), "zero": 0.2},
    "walk": {"vx": (-0.30, 1.00), "vy": (-0.25, 0.25), "yaw": (-0.60, 0.60), "zero": 0.1},
    # Same commands, but half the episodes start on the floor and a fall no longer ends the episode.
    # Kept as the record of a negative: 8M decisions of it never stood a fallen robot up.
    "recover": {"vx": (-0.30, 1.00), "vy": (-0.25, 0.25), "yaw": (-0.60, 0.60), "zero": 0.1},
    # Also a negative: a separate get-up policy from scratch settled into sitting with its legs out.
    "getup": {"vx": (0, 0), "vy": (0, 0), "yaw": (0, 0), "zero": 1.0},
    # The walker taking over from `walker_recovery_v1` the moment that one has it upright.
    "catch": {"vx": (-0.30, 1.00), "vy": (-0.25, 0.25), "yaw": (-0.60, 0.60), "zero": 0.15},
}
CATCH_SHARE = 0.6
# Joint targets around the standing pose are enough to walk; pushing off the floor needs more travel.
GETUP_REACH = 2.0


def mirror_obs_map():
    """(index, sign) such that `obs[:, index] * sign` is the observation of the mirrored robot."""
    idx, sign = [0], [1.0]
    idx += [1, 2, 3]; sign += [1, -1, 1]           # gravity
    idx += [4, 5, 6]; sign += [1, -1, 1]           # linear velocity
    idx += [7, 8, 9]; sign += [-1, 1, -1]          # angular velocity (axial)
    for block in range(3):                          # joint position, joint velocity, previous action
        idx += list(10 + 17 * block + MIRROR_IDX)
        sign += list(MIRROR_SIGN)
    idx += [61, 62, 63]; sign += [1, -1, -1]       # command
    idx += [64, 65]; sign += [-1, -1]              # gait clock, half a cycle later
    return np.array(idx), np.array(sign, dtype=np.float32)


def rotation_columns(quat):
    """Rows of the world-to-body rotation that the controller needs, for a batch of quaternions."""
    w, x, y, z = quat.T
    up_in_body = np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1)
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return up_in_body, yaw


class Controller:
    """Everything between a published qpos/qvel and a published action. Shared by training and scoring."""

    def __init__(self, model, n=1, stage="walk"):
        self.scale = SCALE * (GETUP_REACH if stage == "getup" else 1.0)
        joints = model.actuator_trnid[:, 0]
        self.qadr = model.jnt_qposadr[joints]
        self.vadr = model.jnt_dofadr[joints]
        self.gear = model.actuator_gear[:, 0].copy()
        self.prev = np.zeros((n, ACT_DIM))
        self.phase = np.zeros(n)

    def reset(self, ids, phase):
        self.prev[ids] = 0.0
        self.phase[ids] = phase

    def observe(self, qpos, qvel, command):
        up, yaw = rotation_columns(qpos[:, 3:7])
        c, s = np.cos(yaw), np.sin(yaw)
        vx, vy = c * qvel[:, 0] + s * qvel[:, 1], -s * qvel[:, 0] + c * qvel[:, 1]
        angle = 2 * np.pi * self.phase
        return np.concatenate([
            qpos[:, 2:3], up, vx[:, None], vy[:, None], qvel[:, 2:3], 0.25 * qvel[:, 3:6],
            qpos[:, self.qadr] - Q0, 0.05 * qvel[:, self.vadr], self.prev, command,
            np.sin(angle)[:, None], np.cos(angle)[:, None]], 1).astype(np.float32)

    def torque(self, action, qpos, qvel):
        target = Q0 + self.scale * np.clip(action, -3.0, 3.0)
        tau = KP * (target - qpos[:, self.qadr]) - KD * qvel[:, self.vadr]
        return np.clip(tau / self.gear, -1.0, 1.0)

    def advance(self, action):
        self.prev = np.clip(action, -3.0, 3.0)
        self.phase = (self.phase + DT / GAIT_PERIOD) % 1.0


COMMAND = slice(OBS_DIM - 5, OBS_DIM - 2)      # where the command sits in the observation


def handover_ready(z, upright):
    """The published standing band: where a fallen robot changes hands from recovery to walking."""
    return (z > 1.0) & (upright > 0.7)


def target_command(qpos, target_xy, speed=0.9):
    """Navigation: turn toward the marker, and walk forward as far as the heading allows."""
    _, yaw = rotation_columns(qpos[None, 3:7])
    dx, dy = target_xy[0] - qpos[0], target_xy[1] - qpos[1]
    bearing = np.arctan2(dy, dx) - yaw[0]
    bearing = (bearing + np.pi) % (2 * np.pi) - np.pi
    return np.array([[speed * max(np.cos(bearing), 0.0) ** 2, 0.0, np.clip(1.5 * bearing, -0.6, 0.6)]])


def goal_observation(obs, qpos, targets):
    """The walker's observation with the command replaced by the marker: bearing (cos, sin), distance."""
    _, yaw = rotation_columns(qpos[:, 3:7])
    delta = np.asarray(targets) - qpos[:, :2]
    bearing = np.arctan2(delta[:, 1], delta[:, 0]) - yaw
    out = obs.copy()
    out[:, COMMAND] = np.stack([np.cos(bearing), np.sin(bearing),
                                np.minimum(np.hypot(*delta.T), 3.0) / 3.0], 1)
    return out


class VelocityCommandVecEnv:
    """N robots tracking commanded velocities. `step` auto-resets and returns numpy arrays."""

    def __init__(self, n, threads=8, stage="balance", seed=0, physics_preset="v9", episode_steps=500,
                 bank=None):
        self.bank = bank      # (k, nq + nv) handover states for the "catch" stage
        self.n, self.threads = n, max(1, min(threads, n))
        self.rng = np.random.default_rng(seed)
        # The published environment is only used here to draw its own reset distribution.
        self.source = WalkerRagdollEnv(reset_mode="upright", impact_cost_weight=0.0,
                                       physics_preset=physics_preset)
        self.source.reset(seed=seed)
        self.model = self.source.model
        self.data = [mujoco.MjData(self.model) for _ in range(n)]
        self.ctl = Controller(self.model, n, stage)
        self.feet = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, g)
                     for g in ("right_foot", "left_foot")]
        self.episode_steps = 300 if stage == "getup" else episode_steps
        self.stage = stage
        self.qpos = np.zeros((n, self.model.nq))
        self.qvel = np.zeros((n, self.model.nv))
        self.foot = np.zeros((n, 2, 3))
        self.command = np.zeros((n, 3))
        self.t = np.zeros(n, dtype=int)
        self.next_command = np.zeros(n, dtype=int)
        self.push = True
        self.pool = ThreadPoolExecutor(self.threads)
        self.chunks = [range(n * j // self.threads, n * (j + 1) // self.threads)
                       for j in range(self.threads)]

    def close(self):
        self.pool.shutdown()
        self.source.close()

    def sample_command(self, ids):
        spec = STAGES[self.stage]
        for i in ids:
            if self.rng.random() < spec["zero"]:
                self.command[i] = 0.0
            else:
                self.command[i] = [self.rng.uniform(*spec[k]) for k in ("vx", "vy", "yaw")]
            self.next_command[i] = self.t[i] + self.rng.integers(100, 300)

    def reset(self, ids=None, fallen=None):
        ids = np.arange(self.n) if ids is None else np.asarray(ids)
        for i in ids:
            share = {"recover": 0.5, "getup": 0.85}.get(self.stage, 0.0)
            down = self.rng.random() < share if fallen is None else fallen
            # The two floor resets of the published `mixed` mode, in its own 25:60 proportion.
            floor = "fixed" if self.rng.random() < 25 / 85 else "fallen"
            self.source._reset_mode = floor if down else "upright"
            self.source.reset_model()
            qpos, qvel = self.source.data.qpos, self.source.data.qvel
            if self.stage == "catch" and self.rng.random() < CATCH_SHARE:
                state = self.bank[self.rng.integers(len(self.bank))]
                qpos, qvel = state[:self.model.nq], state[self.model.nq:]
            self._place(i, qpos, qvel)
        self.t[ids] = 0
        self.ctl.reset(ids, self.rng.choice([0.0, 0.5], len(ids)))
        self.sample_command(ids)
        return self.observe()

    def _place(self, i, qpos, qvel):
        d = self.data[i]
        mujoco.mj_resetData(self.model, d)
        d.qpos[:], d.qvel[:] = qpos, qvel
        mujoco.mj_forward(self.model, d)
        self._read(i)

    def _push(self, i, dv):
        self.data[i].qvel[:2] += dv
        self.qvel[i] = self.data[i].qvel

    def _simulate(self, action):
        effort = 0.0
        for _ in range(HOLD):
            ctrl = self.ctl.torque(action, self.qpos, self.qvel)
            effort = effort + np.square(ctrl).sum(1) / HOLD
            list(self.pool.map(lambda c: self._work(c, ctrl), self.chunks))
        return effort

    def _read(self, i):
        d = self.data[i]
        self.qpos[i], self.qvel[i] = d.qpos, d.qvel
        self.foot[i] = d.geom_xpos[self.feet]

    def _work(self, chunk, ctrl):
        for i in chunk:
            self.data[i].ctrl[:] = ctrl[i]
            mujoco.mj_step(self.model, self.data[i], 5)
            self._read(i)

    def observe(self):
        return self.ctl.observe(self.qpos, self.qvel, self.command)

    def step(self, action):
        prev, foot_before = self.ctl.prev, self.foot.copy()
        effort = self._simulate(action)
        self.ctl.advance(action)
        self.t += 1

        up, yaw = rotation_columns(self.qpos[:, 3:7])
        c, s = np.cos(yaw), np.sin(yaw)
        v = self.qvel
        vel = np.stack([c * v[:, 0] + s * v[:, 1], -s * v[:, 0] + c * v[:, 1]], 1)
        z, upright = self.qpos[:, 2], up[:, 2]
        err = np.square(vel - self.command[:, :2]).sum(1)
        yaw_err = np.square(v[:, 5] - self.command[:, 2])
        gate = np.clip((z - 0.65) / 0.45, 0, 1) * np.clip(upright, 0, 1) ** 2

        # The clock asks for the right foot down in its first half and the left in the second, with a
        # short double support around each switch. Feet are point contacts: this body cannot stand
        # still without stepping, so the clock also runs at zero command.
        ph = self.ctl.phase
        contact = self.foot[:, :, 2] - FOOT_RADIUS < 0.005
        stance = np.stack([ph < 0.55, (ph >= 0.5) | (ph < 0.05)], 1)
        gait = (contact == stance).mean(1)
        lift = np.where(~stance, np.clip(self.foot[:, :, 2] - FOOT_RADIUS, 0, 0.08) / 0.08, 0).sum(1)
        slip = (np.square((self.foot - foot_before)[:, :, :2] / DT).sum(2) * contact).sum(1)

        q = self.qpos[:, self.ctl.qadr]
        posture = np.clip((z - 0.15) / 1.05, 0, 1) * np.clip(0.5 * (1 + upright), 0, 1)
        reward = (
            gate * (1.5 * np.exp(-err / 0.15) + 0.5 * np.exp(-err / 1.0) + 0.75 * np.exp(-yaw_err / 0.25)
                    + 0.5 * gait + 0.3 * lift + 0.5 * np.exp(-8 * np.square(up[:, :2]).sum(1)))
            + 1.0 * posture
            - 0.3 * np.square(v[:, 2]) * gate - 0.03 * np.square(v[:, 3:5]).sum(1) * gate
            - (POSE_COST * np.square(q - Q0)).sum(1) * gate
            - 0.02 * np.square(self.ctl.prev - prev).sum(1) - 0.03 * effort - 0.05 * np.minimum(slip, 10)
        )
        if self.stage == "getup":
            # Height and uprightness from the floor up, then standing still enough to hand over.
            height = np.clip((z - 0.15) / 1.05, 0, 1)
            reward = (1.0 * height + 1.0 * height * np.clip(0.5 * (1 + upright), 0, 1) + 0.3 * np.clip(upright, -1, 1)
                      + gate * (2.0 + np.exp(-np.square(vel).sum(1) / 0.5) + 0.3 * gait
                                - (POSE_COST * np.square(q - Q0)).sum(1))
                      - 0.01 * np.square(self.ctl.prev - prev).sum(1) - 0.02 * effort
                      - 0.001 * np.minimum(np.square(v[:, 6:]).sum(1), 500))
        fell = (z < 0.85) | (upright < 0.5)
        terminated = np.zeros(self.n, bool) if self.stage in ("recover", "getup") else fell
        # A simulator blow-up is a reset, never a value to learn from.
        broken = ~np.isfinite(self.qpos).all(1) | (np.abs(self.qvel).max(1) > 200)
        reward = np.where(broken, 0.0, reward)
        terminated = terminated | broken
        truncated = (self.t >= self.episode_steps) & ~terminated

        info = {"err": np.sqrt(err), "yaw_err": np.sqrt(yaw_err), "fell": fell, "length": self.t.copy()}
        done = terminated | truncated
        due = np.flatnonzero((self.t >= self.next_command) & ~done)
        if len(due):
            self.sample_command(due)
            if self.push and self.stage != "balance":
                for i in due[self.rng.random(len(due)) < 0.5]:
                    self._push(i, self.rng.uniform(-0.4, 0.4, 2))
        obs = np.nan_to_num(self.observe())
        info["final_obs"] = obs
        if done.any():
            obs = self.reset(np.flatnonzero(done))
        return obs, reward.astype(np.float32), terminated, truncated, info
