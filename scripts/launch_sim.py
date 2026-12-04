#!/usr/bin/env python3
"""Open the Franka Panda MuJoCo scene with simple keyboard joint controls."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import glfw
import mujoco.viewer
import numpy as np

from workshop.env import HOME, PandaPickPlace
from workshop.demonstrations import scripted_episode


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true", help="initialize and step physics without opening a window")
    parser.add_argument("--demo", action="store_true", help="show one scripted pick-and-place episode, then leave the viewer open")
    parser.add_argument("--seconds", type=float, default=5.0, help="duration for --headless smoke run")
    args = parser.parse_args()
    env = PandaPickPlace(render_images=False)
    if args.headless:
        for _ in range(int(args.seconds / env.model.opt.timestep)):
            env.step(np.r_[HOME, 1.0], substeps=1)
        print(f"MuJoCo OK; simulation time={env.data.time:.2f}s, ee={np.round(env.ee_xyz, 3).tolist()}, cube={np.round(env.cube_xyz, 3).tolist()}")
        env.reset()
        print(f"Reset OK; simulation time={env.data.time:.2f}s, gripper={env.data.ctrl[7]:.0f}, cube={np.round(env.cube_xyz, 3).tolist()}")
        return

    target = HOME.copy()
    selected = [0]
    grip_open = [True]
    reset_requested = [False]

    def on_key(key: int) -> None:
        if glfw.KEY_1 <= key <= glfw.KEY_7:
            selected[0] = key - glfw.KEY_1
        elif key == glfw.KEY_UP:
            target[selected[0]] += 0.08
        elif key == glfw.KEY_DOWN:
            target[selected[0]] -= 0.08
        elif key == glfw.KEY_G:
            grip_open[0] = not grip_open[0]
        elif key == glfw.KEY_R:
            reset_requested[0] = True

    print("Keys: 1–7 select a joint; Up/Down move it; G toggles gripper; R resets.")
    try:
        with mujoco.viewer.launch_passive(env.model, env.data, key_callback=on_key) as viewer:
            if args.demo:
                print("Running the scripted pick-and-place demonstration…")
                scripted_episode(env, 0, after_step=lambda: (viewer.sync(), time.sleep(0.08)))
                target[:] = env.arm_q
                grip_open[0] = True
                print(f"Demo finished; cube={np.round(env.cube_xyz, 3).tolist()}, target={np.round(env.goal_xy, 3).tolist()}")
            while viewer.is_running():
                start = time.perf_counter()
                if reset_requested[0]:
                    env.reset()
                    target[:] = HOME
                    grip_open[0] = True
                    reset_requested[0] = False
                env.step(np.r_[target, float(grip_open[0])], substeps=10)
                viewer.sync()
                time.sleep(max(0.0, 0.02 - (time.perf_counter() - start)))
    finally:
        env.close()


if __name__ == "__main__":
    main()
