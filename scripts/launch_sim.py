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

from workshop.env import FPS, HOME, PandaPickPlace, TASK
from workshop.demonstrations import scripted_episode


class ManualEpisodeRecorder:
    """Save synchronized manual observations/actions in the workshop NPZ format."""

    def __init__(self, path: Path):
        self.path = path
        self.active = False
        self.saved = False
        self._reset_buffers()

    def _reset_buffers(self) -> None:
        self.states: list[np.ndarray] = []
        self.images: list[np.ndarray] = []
        self.actions: list[np.ndarray] = []
        self.timestamps: list[float] = []
        self.next_sample_time = 0.0

    def start(self, sim_time: float) -> None:
        if self.saved:
            print("This episode was already saved. Restart the command to record another episode.")
            return
        if self.path.exists():
            raise FileExistsError(f"Refusing to overwrite {self.path}. Choose a different --record path.")
        self._reset_buffers()
        self.next_sample_time = float(sim_time)
        self.active = True
        print(f"Recording started: manual actions sampled at {FPS} Hz. Press T again to stop and save; R is disabled while recording.")

    def should_capture(self, sim_time: float) -> bool:
        return self.active and sim_time + 1e-9 >= self.next_sample_time

    def capture(self, observation: dict[str, np.ndarray], action: np.ndarray, sim_time: float) -> None:
        if not self.should_capture(sim_time):
            return
        state = np.asarray(observation["observation.state"], dtype=np.float32)
        image = np.asarray(observation["observation.images.overhead"], dtype=np.uint8)
        command = np.asarray(action, dtype=np.float32)
        if state.shape != (8,) or image.shape != (128, 128, 3) or command.shape != (8,):
            raise ValueError(
                f"Unexpected workshop observation/action shapes: state={state.shape}, "
                f"image={image.shape}, action={command.shape}"
            )
        self.states.append(state.copy())
        self.images.append(image.copy())
        self.actions.append(command.copy())
        self.timestamps.append((len(self.actions) - 1) / FPS)
        self.next_sample_time += 1 / FPS

    def stop_and_save(self) -> None:
        if not self.active:
            return
        self.active = False
        frame_count = len(self.actions)
        if frame_count < 2:
            print("Recording stopped, but fewer than two 10 Hz frames were captured. Nothing saved; record for at least 0.1 seconds.")
            return

        print(f"Recording stopped. Saving {frame_count} frames to {self.path}…")
        try:
            # Exclusive creation prevents overwriting, including if the destination
            # appears after the recording started.
            with self.path.open("xb") as output:
                np.savez_compressed(
                    output,
                    observation_state=np.asarray(self.states, dtype=np.float32),
                    observation_image=np.asarray(self.images, dtype=np.uint8),
                    action=np.asarray(self.actions, dtype=np.float32),
                    timestamp=np.asarray(self.timestamps, dtype=np.float32),
                    episode_index=np.zeros(frame_count, dtype=np.int32),
                    fps=np.asarray(FPS, dtype=np.int32),
                    task=np.asarray(TASK),
                )
        except FileExistsError:
            print(f"Refusing to overwrite existing file: {self.path}. The captured episode was not saved.")
            return
        except Exception:
            self.path.unlink(missing_ok=True)
            raise
        self.saved = True
        print(f"Saved manual episode: {frame_count} frames at {FPS} Hz to {self.path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true", help="initialize and step physics without opening a window")
    parser.add_argument("--demo", action="store_true", help="show one scripted pick-and-place episode, then leave the viewer open")
    parser.add_argument("--record", type=Path, metavar="NPZ", help="record one manually controlled episode to this NPZ path (press T to start/stop)")
    parser.add_argument("--seconds", type=float, default=5.0, help="duration for --headless smoke run")
    args = parser.parse_args()
    if args.record is not None:
        if args.headless:
            parser.error("--record requires the interactive viewer and cannot be combined with --headless")
        if args.demo:
            parser.error("--record cannot be combined with --demo; manual recording must contain only manual actions")
        args.record = args.record.expanduser().resolve()
        if args.record.exists():
            raise SystemExit(f"Refusing to overwrite {args.record}. Choose a different --record path.")
        args.record.parent.mkdir(parents=True, exist_ok=True)

    recorder = ManualEpisodeRecorder(args.record) if args.record is not None else None
    env = PandaPickPlace(render_images=recorder is not None)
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
    pending_keys: list[int] = []

    def on_key(key: int) -> None:
        pending_keys.append(key)

    if recorder is None:
        print("Keys: 1–7 select a joint; Up/Down move it; G toggles gripper; R resets.")
    else:
        print("Keys: 1–7 select a joint; Up/Down move it; G toggles gripper; R resets; T starts/stops and saves a manual episode.")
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
                queued, pending_keys[:] = pending_keys[:], []
                for key in queued:
                    if glfw.KEY_1 <= key <= glfw.KEY_7:
                        selected[0] = key - glfw.KEY_1
                    elif key == glfw.KEY_UP:
                        target[selected[0]] = np.clip(
                            target[selected[0]] + 0.08,
                            env.model.jnt_range[selected[0], 0],
                            env.model.jnt_range[selected[0], 1],
                        )
                    elif key == glfw.KEY_DOWN:
                        target[selected[0]] = np.clip(
                            target[selected[0]] - 0.08,
                            env.model.jnt_range[selected[0], 0],
                            env.model.jnt_range[selected[0], 1],
                        )
                    elif key == glfw.KEY_G:
                        grip_open[0] = not grip_open[0]
                    elif key == glfw.KEY_R:
                        if recorder is not None and recorder.active:
                            print("Reset ignored during recording. Press T to stop and save before resetting.")
                        else:
                            env.reset()
                            target[:] = HOME
                            grip_open[0] = True
                            print("Environment reset.")
                    elif key == glfw.KEY_T:
                        if recorder is None:
                            print("Start the simulation with --record <path> to record a manual episode.")
                        elif recorder.active:
                            recorder.stop_and_save()
                        else:
                            try:
                                recorder.start(env.data.time)
                            except FileExistsError as exc:
                                print(exc)

                action = np.r_[target, float(grip_open[0])].astype(np.float32)
                if recorder is not None and recorder.should_capture(env.data.time):
                    recorder.capture(env.observation(), action, env.data.time)
                env.step(action, substeps=10)
                viewer.sync()
                time.sleep(max(0.0, 0.02 - (time.perf_counter() - start)))
    finally:
        if recorder is not None and recorder.active:
            print("Viewer closed during recording; stopping and saving the captured episode.")
            recorder.stop_and_save()
        env.close()


if __name__ == "__main__":
    main()
