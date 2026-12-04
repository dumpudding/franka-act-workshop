#!/usr/bin/env python3
"""Run a LeRobot ACT checkpoint in the local Franka MuJoCo scene."""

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
import torch

from workshop.env import PandaPickPlace


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path, help="unpacked LeRobot ACT checkpoint directory")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--steps", type=int, default=220, help="maximum policy actions in each episode")
    parser.add_argument("--headless", action="store_true", help="run physics without opening the viewer")
    args = parser.parse_args()
    checkpoint = args.checkpoint.expanduser().resolve()
    if not checkpoint.is_dir() or not (checkpoint / "config.json").exists():
        raise SystemExit(f"No LeRobot checkpoint config.json found in {checkpoint}. Unzip the Colab checkpoint first.")

    from lerobot.policies.act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    policy = ACTPolicy.from_pretrained(str(checkpoint))
    policy.to(device).eval()
    preprocessor, postprocessor = make_pre_post_processors(
        policy.config,
        pretrained_path=str(checkpoint),
        preprocessor_overrides={"device_processor": {"device": str(device)}},
    )
    print(f"Loaded ACT from {checkpoint} on {device}; input keys={list(policy.config.input_features)}")
    if "observation.images.overhead" not in policy.config.input_features:
        raise SystemExit("Checkpoint camera schema does not match this workshop scene (expected observation.images.overhead).")
    if int(policy.config.output_features["action"].shape[0]) != 8:
        raise SystemExit("Checkpoint action width does not match this workshop scene (expected 8).")

    env = PandaPickPlace(render_images=True)
    try:
        def rollout(viewer=None):
            env.reset()
            policy.reset()
            distance = float("nan")
            for step in range(args.steps):
                observation = env.observation()
                with torch.inference_mode():
                    batch = preprocessor(observation)
                    action = postprocessor(policy.select_action(batch))
                action = action.detach().cpu().numpy().reshape(-1)
                if action.shape != (8,) or not np.all(np.isfinite(action)):
                    raise RuntimeError(f"Policy returned invalid 8D action at step {step}: shape {action.shape}")
                # Keep inference outputs inside the robot's joint/gripper command ranges.
                action[:7] = np.clip(action[:7], env.model.jnt_range[:7, 0], env.model.jnt_range[:7, 1])
                action[7] = np.clip(action[7], 0.0, 1.0)
                env.step(action, substeps=50)
                distance = float(np.linalg.norm(env.cube_xyz[:2] - env.goal_xy))
                if viewer is not None:
                    viewer.sync()
                    time.sleep(0.05)
                if env.cube_xyz[2] < 0.0:
                    break
            print(f"episode: final cube={np.round(env.cube_xyz, 3).tolist()}, target distance={distance:.3f} m")

        if args.headless:
            for _ in range(args.episodes):
                rollout()
        else:
            with mujoco.viewer.launch_passive(env.model, env.data, key_callback=lambda key: None) as viewer:
                for _ in range(args.episodes):
                    rollout(viewer)
    finally:
        env.close()


if __name__ == "__main__":
    main()
