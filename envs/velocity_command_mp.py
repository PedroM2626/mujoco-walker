"""`VelocityCommandVecEnv` with the physics in worker processes instead of threads.

Same MDP, same RNG stream, same bits: the parent still draws every reset, command and push, and each
robot keeps its own `MjData` (solver warm start included) for its whole life. What changes is who calls
`mj_step`. Threads have to take the GIL around each ~0.1 ms call; a worker owns a slice of the robots,
runs the PD law and both published steps of a decision, and meets the parent once per decision.
Workers import numpy and mujoco only.
"""

import multiprocessing as mp
import os
import sys
from contextlib import contextmanager
from multiprocessing import shared_memory

import mujoco
import numpy as np

from envs import velocity_command as vc

KEEP, RESET, PUSH = 0, 1, 2


@contextmanager
def _light_spawn():
    """Spawned children re-import the parent's main script, which here means torch in every worker
    (about 3 GB of commit each on Windows). They need only this module, so hide the script meanwhile.
    One BLAS thread each: OpenBLAS otherwise reserves a buffer per core in every worker."""
    main = sys.modules["__main__"]
    hidden = {k: main.__dict__.pop(k) for k in ("__file__", "__spec__") if k in main.__dict__}
    main.__spec__ = None
    blas = os.environ.get("OPENBLAS_NUM_THREADS")
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    try:
        yield
    finally:
        main.__dict__.update(hidden)
        if blas is None:
            del os.environ["OPENBLAS_NUM_THREADS"]
        else:
            os.environ["OPENBLAS_NUM_THREADS"] = blas


def _layout(n, nq, nv):
    return {"qpos": (n, nq), "qvel": (n, nv), "foot": (n, 2, 3), "action": (n, vc.ACT_DIM),
            "effort": (n,), "todo": (n,), "alive": (1,)}


def _views(buf, layout):
    out, at = {}, 0
    for name, shape in layout.items():
        out[name] = np.ndarray(shape, np.float64, buf, at)
        at += 8 * int(np.prod(shape))
    return out, at


def _worker(path, shm_name, layout, lo, hi, scale, feet, go, done):
    model = mujoco.MjModel.from_binary_path(path)
    shm = shared_memory.SharedMemory(name=shm_name)
    s, _ = _views(shm.buf, layout)
    s = {k: (v if k == "alive" else v[lo:hi]) for k, v in s.items()}
    data = [mujoco.MjData(model) for _ in range(hi - lo)]
    ctl = vc.Controller(model, hi - lo)
    ctl.scale = scale
    while True:
        while not go.acquire(timeout=5):
            if not mp.parent_process().is_alive():
                return
        if not s["alive"][0]:
            return
        for i in np.flatnonzero(s["todo"]):
            d = data[i]
            if s["todo"][i] == RESET:
                mujoco.mj_resetData(model, d)
                d.qpos[:], d.qvel[:] = s["qpos"][i], s["qvel"][i]
                mujoco.mj_forward(model, d)
            else:
                d.qvel[:] = s["qvel"][i]
        s["todo"][:] = KEEP
        effort = 0.0
        for _ in range(vc.HOLD):
            ctrl = ctl.torque(s["action"], s["qpos"], s["qvel"])
            effort = effort + np.square(ctrl).sum(1) / vc.HOLD
            for i, d in enumerate(data):
                d.ctrl[:] = ctrl[i]
                mujoco.mj_step(model, d, 5)
                s["qpos"][i], s["qvel"][i] = d.qpos, d.qvel
        for i, d in enumerate(data):
            s["foot"][i] = d.geom_xpos[feet]
        s["effort"][:] = effort
        done.release()


class ProcessVelocityVecEnv(vc.VelocityCommandVecEnv):
    def __init__(self, n, threads=8, stage="balance", **kw):
        super().__init__(n, 1, stage, **kw)
        self.threads = max(1, min(threads, n))
        self.pool.shutdown()
        self.scratch = self.data[0]
        self.data = None
        layout = _layout(n, self.model.nq, self.model.nv)
        size = 8 * sum(int(np.prod(x)) for x in layout.values())
        self.shm = shared_memory.SharedMemory(create=True, size=size)
        self.s, _ = _views(self.shm.buf, layout)
        for v in self.s.values():
            v[:] = 0
        self.s["alive"][0] = 1
        self.qpos, self.qvel, self.foot = self.s["qpos"], self.s["qvel"], self.s["foot"]
        path = os.path.join(vc.__file__ + f".{os.getpid()}.{id(self)}.mjb")
        mujoco.mj_saveModel(self.model, path, None)
        ctx = mp.get_context("spawn")
        self.done = ctx.Semaphore(0)
        self.go, self.procs = [], []
        for j in range(self.threads):
            go = ctx.Semaphore(0)
            p = ctx.Process(target=_worker, daemon=True, args=(
                path, self.shm.name, layout, n * j // self.threads, n * (j + 1) // self.threads,
                self.ctl.scale, self.feet, go, self.done))
            with _light_spawn():
                p.start()
            self.go.append(go)
            self.procs.append(p)
        # One empty pass, so that every worker has loaded the model before the file goes away.
        self.s["qpos"][:] = self.model.qpos0
        self.s["todo"][:] = RESET
        self._barrier()
        os.unlink(path)

    def _barrier(self):
        for go in self.go:
            go.release()
        for _ in self.go:
            while not self.done.acquire(timeout=10):
                if not all(p.is_alive() for p in self.procs):
                    raise RuntimeError(f"a physics worker died, exit codes {[p.exitcode for p in self.procs]}")

    def close(self):
        self.s["alive"][0] = 0
        for go in self.go:
            go.release()
        for p in self.procs:
            p.join(10)
        self.s = self.qpos = self.qvel = self.foot = None
        self.shm.close()
        self.shm.unlink()
        self.source.close()

    # The three places where the base class touches `self.data[i]`.
    def _place(self, i, qpos, qvel):
        d = self.scratch
        mujoco.mj_resetData(self.model, d)
        d.qpos[:], d.qvel[:] = qpos, qvel
        mujoco.mj_forward(self.model, d)
        self.qpos[i], self.qvel[i], self.foot[i] = d.qpos, d.qvel, d.geom_xpos[self.feet]
        self.s["todo"][i] = RESET

    def _push(self, i, dv):
        self.qvel[i, :2] += dv
        if self.s["todo"][i] == KEEP:
            self.s["todo"][i] = PUSH

    def _simulate(self, action):
        self.s["action"][:] = action
        self._barrier()
        return self.s["effort"].copy()
