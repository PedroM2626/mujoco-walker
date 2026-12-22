"""The velocity-command walker: same physics as the published env, and a mirror map that is a mirror."""

import os
import sys
import unittest

import gymnasium as gym
import mujoco
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
import envs.walker_ragdoll_env  # noqa: E402,F401
from envs.velocity_command import (  # noqa: E402
    ACT_DIM, HOLD, MIRROR_IDX, MIRROR_SIGN, OBS_DIM, Controller, VelocityCommandVecEnv, goal_observation,
    handover_ready, mirror_obs_map, target_command)


class TestVelocityCommand(unittest.TestCase):
    def test_batched_physics_is_the_published_env_bit_for_bit(self):
        vec = VelocityCommandVecEnv(3, threads=2, stage="recover", seed=5)
        env = gym.make("WalkerRagdoll-v0", impact_cost_weight=0.0).unwrapped
        try:
            vec.push = False
            vec.reset()
            env.reset(seed=0)
            env.set_state(vec.qpos[1].copy(), vec.qvel[1].copy())
            env.data.qacc_warmstart[:] = vec.data[1].qacc_warmstart
            ctl = Controller(env.model)
            rng = np.random.default_rng(1)
            for _ in range(60):
                action = rng.normal(0, 0.5, (3, ACT_DIM))
                vec.step(action)
                for _ in range(HOLD):
                    torque = ctl.torque(action[1:2], env.data.qpos[None], env.data.qvel[None])[0]
                    self.assertTrue(env.action_space.contains(torque.astype(env.action_space.dtype)))
                    env.step(torque)
                np.testing.assert_array_equal(vec.qpos[1], env.data.qpos)
                np.testing.assert_array_equal(vec.qvel[1], env.data.qvel)
        finally:
            vec.close()
            env.close()

    def test_mirrored_state_and_action_give_the_mirrored_future(self):
        env = gym.make("WalkerRagdoll-v0").unwrapped
        model = env.model
        # The XML has two small left/right asymmetries (knee stiffness, hip armature); remove them so
        # that what is tested is the map and not the model.
        for name in ("right_knee", "left_knee"):
            model.jnt_stiffness[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)] = 0
        adr = [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]
               for n in ("right_hip_y", "left_hip_y")]
        model.dof_armature[adr] = 0.01
        a, b = mujoco.MjData(model), mujoco.MjData(model)
        ca, cb = Controller(model), Controller(model)
        rng = np.random.default_rng(3)
        idx, sign = mirror_obs_map()
        self.assertEqual(sorted(idx), list(range(OBS_DIM)))
        a.qpos[:7] = [0, 0, 1.3, 0.99, 0.05, 0.03, 0.02]
        a.qpos[3:7] /= np.linalg.norm(a.qpos[3:7])
        a.qpos[ca.qadr] = rng.uniform(-0.2, 0, ACT_DIM)
        a.qvel[:] = rng.normal(0, 0.2, model.nv)
        b.qpos[:7] = a.qpos[:7] * [1, -1, 1, 1, -1, 1, -1]
        b.qpos[ca.qadr] = a.qpos[ca.qadr][MIRROR_IDX] * MIRROR_SIGN
        b.qvel[:6] = a.qvel[:6] * [1, -1, 1, -1, 1, -1]
        b.qvel[ca.vadr] = a.qvel[ca.vadr][MIRROR_IDX] * MIRROR_SIGN
        cb.phase[:] = 0.5
        command = np.array([[0.5, 0.2, 0.3]])
        for step in range(15):
            action = rng.normal(0, 0.4, (1, ACT_DIM))
            for d, ctl, act in ((a, ca, action), (b, cb, action[:, MIRROR_IDX] * MIRROR_SIGN)):
                d.ctrl[:] = ctl.torque(act, d.qpos[None], d.qvel[None])[0]
                mujoco.mj_step(model, d, 5)
                ctl.advance(act)
            oa = ca.observe(a.qpos[None], a.qvel[None], command)
            ob = cb.observe(b.qpos[None], b.qvel[None], command * [1, -1, -1])
            np.testing.assert_allclose(oa[:, idx] * sign, ob, atol=2e-2, err_msg=f"step {step}")
        env.close()

    def test_navigation_turns_before_it_walks(self):
        qpos = np.zeros(24)
        qpos[3] = 1.0
        ahead, left, behind = (target_command(qpos, xy)[0] for xy in ((3, 0), (0, 3), (-3, 0.1)))
        self.assertAlmostEqual(ahead[0], 0.9)
        self.assertAlmostEqual(ahead[2], 0.0)
        self.assertAlmostEqual(left[0], 0.0)
        self.assertAlmostEqual(left[2], 0.6)
        self.assertEqual(behind[0], 0.0)

    def test_the_goal_observation_changes_only_the_command_and_is_relative_to_the_robot(self):
        qpos = np.zeros((1, 24))
        qpos[0, :2] = 1.0, 2.0
        qpos[0, 3], qpos[0, 6] = np.cos(np.pi / 4), np.sin(np.pi / 4)      # facing +y
        obs = np.arange(OBS_DIM, dtype=np.float32)[None]
        out = goal_observation(obs, qpos, np.array([[1.0, 3.5]]))
        changed = np.flatnonzero(out[0] != obs[0])
        np.testing.assert_array_equal(changed, [OBS_DIM - 5, OBS_DIM - 4, OBS_DIM - 3])
        np.testing.assert_allclose(out[0, changed], [1.0, 0.0, 0.5], atol=1e-6)

    def test_handover_is_the_published_standing_band(self):
        ready = handover_ready(np.array([1.01, 1.0, 1.2]), np.array([0.71, 0.9, 0.7]))
        self.assertEqual(ready.tolist(), [True, False, False])

    def test_catch_episodes_start_from_the_bank(self):
        source = VelocityCommandVecEnv(1, threads=1, stage="walk", seed=1)
        source.reset()
        state = np.concatenate([source.qpos[0], source.qvel[0]])
        state[2] = 1.0625
        source.close()
        env = VelocityCommandVecEnv(40, threads=1, stage="catch", seed=2, bank=state[None])
        env.reset()
        share = (env.qpos[:, 2] == 1.0625).mean()
        env.close()
        self.assertTrue(0.35 < share < 0.85, share)


class TestChunkPolicy(unittest.TestCase):
    def test_both_samplers_recover_a_known_chunk_from_an_ideal_network(self):
        from train_chunk_policy import ChunkPolicy
        target = torch.linspace(-1, 1, 4 * ACT_DIM).repeat(3, 1)
        for head in ("diffusion", "flow"):
            model = ChunkPolicy(head, horizon=4, hidden=8)
            start = torch.randn(3, model.dim)
            # The exact regression targets for data that is a single point.
            model.forward = (lambda x, obs, t: target) if head == "diffusion" else \
                (lambda x, obs, t: target - start)
            out = model.sample(torch.zeros(3, OBS_DIM), start).flatten(1)
            np.testing.assert_allclose(out, target, atol=1e-4, err_msg=head)

    def test_a_chunk_is_played_in_order_and_replanned_after_execute_steps(self):
        from train_chunk_policy import ChunkRunner

        class Counting:
            horizon, dim, calls = 4, 4 * ACT_DIM, 0

            def sample(self, obs, noise):
                self.calls += 1
                steps = torch.arange(4.0)[None, :, None] + 10 * self.calls
                return steps.expand(len(obs), 4, ACT_DIM)
        runner = ChunkRunner(Counting(), execute=3)
        played = [runner.act(np.zeros((1, OBS_DIM), np.float32))[0, 0] for _ in range(5)]
        self.assertEqual(played, [10, 11, 12, 20, 21])
        runner.reset()
        self.assertEqual(runner.act(np.zeros((1, OBS_DIM), np.float32))[0, 0], 30)


if __name__ == "__main__":
    unittest.main()
