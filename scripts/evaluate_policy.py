#!/usr/bin/env python3
"""Run a LeRobot ACT checkpoint in the local Franka MuJoCo scene."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from workshop.env import FPS, PandaPickPlace

IMAGE_OBSERVATION_KEY = "observation.images.overhead"
STATE_OBSERVATION_KEY = "observation.state"


def prepare_policy_observation(observation: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Match LeRobot's training image representation: float32 CHW in [0, 1]."""
    prepared = dict(observation)
    image = np.asarray(observation[IMAGE_OBSERVATION_KEY])
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(f"Expected an HWC uint8 RGB camera frame, got {image.shape} {image.dtype}")
    prepared[IMAGE_OBSERVATION_KEY] = np.ascontiguousarray(
        np.moveaxis(image, -1, 0).astype(np.float32) / 255.0
    )
    prepared[STATE_OBSERVATION_KEY] = np.asarray(
        observation[STATE_OBSERVATION_KEY], dtype=np.float32
    ).copy()
    return prepared


def save_video(frames: list[np.ndarray], path: Path) -> None:
    """Encode 10 Hz RGB observation frames as an MP4 using PyAV."""
    import av

    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=FPS)
        stream.width = int(frames[0].shape[1])
        stream.height = int(frames[0].shape[0])
        stream.pix_fmt = "yuv420p"
        for image in frames:
            video_frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            for packet in stream.encode(video_frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path, help="unpacked LeRobot ACT checkpoint directory")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--steps", type=int, default=220, help="maximum policy actions in each episode")
    parser.add_argument("--headless", action="store_true", help="run physics without opening the viewer")
    parser.add_argument("--randomize", action="store_true", help="sample unseen cube and goal positions for each episode")
    parser.add_argument("--seed", type=int, default=1000, help="base seed for randomized evaluation starts")
    parser.add_argument("--video-dir", type=Path, help="optional directory for one MP4 rollout video per episode (requires PyAV)")
    parser.add_argument("--metrics-json", type=Path, help="optional path for per-episode distance and success metrics")
    args = parser.parse_args()
    if args.episodes < 1 or args.steps < 1:
        parser.error("--episodes and --steps must be at least 1")
    checkpoint = args.checkpoint.expanduser().resolve()
    if not checkpoint.is_dir() or not (checkpoint / "config.json").exists():
        raise SystemExit(f"No LeRobot checkpoint config.json found in {checkpoint}. Unzip the Colab checkpoint first.")

    import torch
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
    results = []
    try:
        def rollout(episode_index: int, viewer=None):
            seed = args.seed + episode_index
            if args.randomize:
                rng = np.random.default_rng(seed)
                cube_xy = (float(rng.uniform(0.39, 0.47)), float(rng.uniform(-0.20, -0.12)))
                goal_xy = (float(rng.uniform(0.39, 0.47)), float(rng.uniform(0.12, 0.20)))
                env.reset(cube_xy=cube_xy, goal_xy=goal_xy)
            else:
                env.reset()
            policy.reset()
            cube_start = env.cube_xyz.copy()
            goal_xy = env.goal_xy.copy()
            distance = float("nan")
            frames = [] if args.video_dir is not None else None
            for step in range(args.steps):
                observation = env.observation()
                if frames is not None:
                    frames.append(observation[IMAGE_OBSERVATION_KEY])
                with torch.inference_mode():
                    batch = preprocessor(prepare_policy_observation(observation))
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
            final_cube = env.cube_xyz.copy()
            distance = float(np.linalg.norm(final_cube[:2] - goal_xy))
            success = bool(distance <= 0.05 and abs(float(final_cube[2]) - 0.026) <= 0.04)
            video_path = None
            if frames:
                candidate_video = args.video_dir / f"episode_{episode_index + 1:02d}_seed_{seed}.mp4"
                try:
                    save_video(frames, candidate_video)
                    video_path = candidate_video
                except Exception as exc:
                    print(f"Could not encode rollout video ({exc}); keeping the evaluation metrics.")
                    candidate_video.unlink(missing_ok=True)
            result = {
                "episode": episode_index + 1,
                "seed": seed,
                "randomized": bool(args.randomize),
                "cube_start_xyz": cube_start.tolist(),
                "goal_xy": goal_xy.tolist(),
                "final_cube_xyz": final_cube.tolist(),
                "target_distance_m": distance,
                "success": success,
                "video": str(video_path) if video_path is not None else None,
            }
            results.append(result)
            print(json.dumps(result))

        if args.headless:
            for episode_index in range(args.episodes):
                rollout(episode_index)
        else:
            import mujoco.viewer

            with mujoco.viewer.launch_passive(env.model, env.data, key_callback=lambda key: None) as viewer:
                for episode_index in range(args.episodes):
                    rollout(episode_index, viewer)
    finally:
        env.close()

    if args.metrics_json is not None:
        args.metrics_json = args.metrics_json.expanduser().resolve()
        args.metrics_json.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        successes = sum(result["success"] for result in results)
        print(f"Success: {successes}/{len(results)}; metrics: {args.metrics_json}")


if __name__ == "__main__":
    main()
