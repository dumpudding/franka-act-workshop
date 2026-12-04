#!/usr/bin/env python3
"""Create a compact, portable archive of scripted Franka demonstrations."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from workshop.demonstrations import scripted_episode
from workshop.env import PandaPickPlace, TASK


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "franka_pickplace_demos.npz")
    parser.add_argument("--overwrite", action="store_true", help="replace the output archive if it already exists")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be at least 1")
    args.output = args.output.expanduser().resolve()
    if args.output.exists() and not args.overwrite:
        raise SystemExit(f"Refusing to overwrite {args.output}. Choose another --output or pass --overwrite.")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    env = PandaPickPlace(render_images=True)
    observations, actions, images, timestamps, episode_index = [], [], [], [], []
    try:
        for episode in range(args.episodes):
            records = scripted_episode(env, episode)
            for observation, action, timestamp in records:
                observations.append(observation["observation.state"])
                images.append(observation["observation.images.overhead"])
                actions.append(action)
                timestamps.append(timestamp)
                episode_index.append(episode)
            print(
                f"episode {episode + 1}/{args.episodes}: {len(records)} frames, "
                f"cube final xyz={np.round(env.cube_xyz, 3).tolist()}, "
                f"goal xy={np.round(env.goal_xy, 3).tolist()}"
            )
    finally:
        env.close()

    np.savez_compressed(
        args.output,
        observation_state=np.asarray(observations, dtype=np.float32),
        observation_image=np.asarray(images, dtype=np.uint8),
        action=np.asarray(actions, dtype=np.float32),
        timestamp=np.asarray(timestamps, dtype=np.float32),
        episode_index=np.asarray(episode_index, dtype=np.int32),
        fps=np.asarray(10, dtype=np.int32),
        task=np.asarray(TASK),
    )
    print(f"Saved {len(actions)} frames from {args.episodes} episodes to {args.output} ({args.output.stat().st_size / 1e6:.1f} MB)")
    print("Shapes:", {"state": (len(observations), 8), "image": np.asarray(images).shape, "action": (len(actions), 8)})


if __name__ == "__main__":
    main()
