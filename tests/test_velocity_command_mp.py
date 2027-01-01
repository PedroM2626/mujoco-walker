"""Physics workers must be a faster way to get the same numbers, not a different world."""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from envs.velocity_command import ACT_DIM, VelocityCommandVecEnv  # noqa: E402
from envs.velocity_command_mp import ProcessVelocityVecEnv  # noqa: E402


class TestProcessWorkers(unittest.TestCase):
    def test_same_bits_as_threads(self):
        for stage in ("walk", "recover"):
            arms = [cls(8, 2, stage, seed=5, episode_steps=60)
                    for cls in (VelocityCommandVecEnv, ProcessVelocityVecEnv)]
            try:
                for a, b in [[e.reset() for e in arms]]:
                    np.testing.assert_array_equal(a, b)
                rng = np.random.default_rng(0)
                for _ in range(150):
                    action = rng.normal(0, 0.4, (8, ACT_DIM))
                    (*one, info), (*two, other) = [e.step(action) for e in arms]
                    for x, y in zip(one, two):
                        np.testing.assert_array_equal(x, y)
                    for key in info:
                        np.testing.assert_array_equal(info[key], other[key])
            finally:
                for e in arms:
                    e.close()


if __name__ == "__main__":
    unittest.main()
