"""Deterministic scripted pick-and-place episodes for the workshop dataset."""

from __future__ import annotations

from collections.abc import Callable
import numpy as np

from .env import FPS, PandaPickPlace

FRAMES_PER_PHASE = 14
SUBSTEPS = 50


def scripted_episode(
    env: PandaPickPlace,
    episode_index: int = 0,
    frames_per_phase: int = FRAMES_PER_PHASE,
    after_step: Callable[[], None] | None = None,
):
    """Yield synchronized observation, action, and timestamp records for one episode."""
    # Seeded workspace variation provides reproducible but distinct demonstrations.
    rng = np.random.default_rng(episode_index)
    cube_xy = (float(rng.uniform(0.39, 0.47)), float(rng.uniform(-0.20, -0.12)))
    goal_xy = (float(rng.uniform(0.39, 0.47)), float(rng.uniform(0.12, 0.20)))
    env.reset(cube_xy=cube_xy, goal_xy=goal_xy)
    cube = env.cube_xyz.copy()
    goal = env.goal_xy.copy()
    records = []

    def hold_pose(target_xyz: np.ndarray, grip: float, frames: int):
        target_q = env.solve_ik(target_xyz)
        start_q = env.arm_q
        for alpha in np.linspace(0.0, 1.0, frames, endpoint=True):
            action = np.concatenate((start_q * (1.0 - alpha) + target_q * alpha, [grip])).astype(np.float32)
            observation = env.observation()
            records.append((observation, action.copy(), len(records) / FPS))
            env.step(action, substeps=SUBSTEPS)
            if after_step is not None:
                after_step()

    # The hand site marks the center between the finger pads.
    hold_pose(np.array([cube[0], cube[1], 0.15]), 1.0, frames_per_phase)
    hold_pose(np.array([cube[0], cube[1], cube[2]]), 1.0, frames_per_phase)
    hold_pose(np.array([cube[0], cube[1], cube[2]]), 0.0, max(5, frames_per_phase // 2))
    hold_pose(np.array([cube[0], cube[1], 0.19]), 0.0, frames_per_phase)
    hold_pose(np.array([goal[0], goal[1], 0.19]), 0.0, frames_per_phase)
    hold_pose(np.array([goal[0], goal[1], cube[2]]), 0.0, frames_per_phase)
    hold_pose(np.array([goal[0], goal[1], cube[2]]), 1.0, max(5, frames_per_phase // 2))
    hold_pose(np.array([goal[0], goal[1], 0.17]), 1.0, frames_per_phase)
    return records
