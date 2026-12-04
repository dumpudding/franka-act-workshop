# Franka ACT workshop

This repository is a local MuJoCo pick-and-place simulator plus a Google Colab ACT training path. It includes five deterministic, scripted demonstrations so participants can follow the full workflow without teleoperating or hand-recording a dataset.

**Franka checkpoint status:** no compatible trained Franka ACT checkpoint is included. The Colab notebook prepares and trains one; the short profile is a pipeline smoke run, not a useful policy or a claimed training result. For a separate no-training demo with the official pretrained ALOHA Transfer Cube policy, see [`pretrained_act_demo.ipynb`](pretrained_act_demo.ipynb).

## 1. Install (Windows PowerShell)

Install Python 3.12 from [python.org](https://www.python.org/downloads/) and open PowerShell in the repository folder. Keep the simulator in its own virtual environment:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, allow it only for the current terminal, then activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

The dependencies are pinned in `requirements.txt`. The first install needs internet; simulation and dataset creation then run locally.

## 2. Launch and control the simulation

```powershell
python scripts/launch_sim.py
```

Keyboard controls: press `1`–`7` to select a Panda joint, use **Up/Down** to move it, press `G` to open/close the gripper, and `R` to reset the arm, cube, and target. To show a complete scripted pick-and-place in the viewer:

```powershell
python scripts/launch_sim.py --demo
```

To record one manually controlled episode, choose a new output path and run:

```powershell
python scripts/launch_sim.py --record data/manual_episode.npz
```

Press **T** to start recording, then use **1–7**, **Up/Down**, and **G** to control the arm and gripper. Press **T** again to stop and save. **R** is ignored during an active recording; stop and save before resetting. The saved file has the same schema as the bundled archive: overhead RGB images `(128, 128, 3)`, 8D states, the actual 8D joint/gripper targets commanded by the participant, timestamps at 10 Hz, and episode ID 0. It is ready for the upload cell in the Franka Colab notebook. Recording requires the interactive viewer; the command refuses to overwrite an existing output file. Record for at least 0.1 seconds to capture two or more frames.

In Colab, open [`notebooks/franka_act_colab.ipynb`](notebooks/franka_act_colab.ipynb) and upload `data/manual_episode.npz` in place of the bundled dataset when prompted. Manual data complements the prerecorded scripted demonstrations; no manual recording is needed to follow the main workshop workflow.

For a quick physics/reset check without a window:

```powershell
python scripts/launch_sim.py --headless --seconds 2
```

## 3. Use or create demonstrations

The bundled archive is `data/franka_pickplace_demos.npz` (5 episodes, 490 frames). It contains RGB images `(128, 128, 3)`, 8D joint/gripper states, matching 8D target actions, 10 Hz timestamps, and episode IDs. The gripper coordinate is an open fraction from 0 (closed) to 1 (open). The script uses seeded randomized cube and goal positions and refuses to overwrite an existing file.

Create a fresh small archive:

```powershell
python scripts/record_demos.py --episodes 5 --output data/workshop_demos.npz
```

Create a larger randomized set for a longer training run:

```powershell
python scripts/record_demos.py --episodes 50 --output data/franka_50_episodes.npz
```

No manual teleoperation is required for the bundled workflow. These are scripted simulation demonstrations, useful for learning the pipeline and as a reproducible baseline. For a stronger policy, add more varied episodes before training.

## 4. Train ACT in Google Colab

Open [`notebooks/franka_act_colab.ipynb`](notebooks/franka_act_colab.ipynb) in Google Colab. Choose a GPU runtime if available, run the cells in order, and upload `data/franka_pickplace_demos.npz` when prompted. The notebook converts it with the current LeRobot v3 writer, inspects features/statistics, and runs `lerobot-train` with ACT.

The notebook has two profiles:

- `short`: 200 steps, batch size 4. Use this to demonstrate conversion and checkpoint creation.
- `recommended`: 20,000 steps, batch size 16. Use this with at least 50 varied demonstrations and enough Colab GPU time; it is not expected to finish instantly.

The notebook downloads `franka_act_checkpoint.zip`. Unpack it so `config.json` is directly inside `outputs/colab_checkpoint/`. In PowerShell:

```powershell
New-Item -ItemType Directory -Force outputs\colab_checkpoint
Expand-Archive -Force "$HOME\Downloads\franka_act_checkpoint.zip" outputs\colab_checkpoint
Get-ChildItem outputs\colab_checkpoint -Filter config.json
```

## 5. Evaluate the trained checkpoint locally

ACT inference needs PyTorch and LeRobot in addition to the simulator dependencies. Install them into this same isolated environment only on computers that will run evaluation:

```powershell
python -m pip install "lerobot==0.7.0"
```

Then run one local episode:

```powershell
python scripts/evaluate_policy.py --checkpoint outputs/colab_checkpoint
```

To run without a viewer window:

```powershell
python scripts/evaluate_policy.py --checkpoint outputs/colab_checkpoint --headless
```

Checkpoint loading checks the camera name and 8D action width before rollout. The evaluator reports the cube-to-target distance; successful loading does not guarantee task success.

## Linux and macOS

Use Python 3.12 and a virtual environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python scripts/launch_sim.py --demo
```

To record one manual episode instead, run `python scripts/launch_sim.py --record data/manual_episode.npz` and use the same keyboard controls described above.

For a Linux machine without a graphical session, use `python scripts/launch_sim.py --headless --seconds 2`; the demonstration recorder can also create the dataset without a viewer. On macOS use the same commands in Terminal. ACT training remains in Colab; local checkpoint evaluation is optional and uses the extra LeRobot install above.

## Common problems

- **`python` or `py` is not found:** install Python 3.12 and reopen the terminal. On Linux/macOS, use `python3.12` to create the venv.
- **`No module named mujoco`:** activate `.venv` in the current terminal, then rerun `python -m pip install -r requirements.txt`.
- **PowerShell activation is blocked:** use the process-scoped command above; it does not change the machine-wide policy.
- **MuJoCo window fails to open:** run from a local desktop session, not a remote/headless shell. On Linux the machine needs a working GLFW/OpenGL desktop library; use the headless smoke command when no display is available.
- **Manual recording refuses to start or save:** choose a new filename because existing NPZ files are never overwritten. During a recording, press **T** to stop and save before pressing **R** to reset.
- **Colab reports no GPU or runs out of memory:** enable a GPU runtime; for a smaller smoke run set `PROFILE = "short"` and batch size to 2 if needed.
- **Training finishes but no checkpoint appears:** inspect the last training output cell and rerun the checkpoint search cell. The notebook deliberately stops if it cannot find both config and weights.
- **Policy action/camera schema error:** use the checkpoint produced by this notebook and keep `observation.images.overhead` unchanged; unrelated robot checkpoints are not compatible.

## Verified and unverified

Verified locally: MuJoCo 3.3.7 loads the official Panda MJCF plus scene, advances under position control, opens/closes the gripper, places the cube within 4–6 mm of the target across eight seeded episodes, resets the robot/cube/gripper, and exports the bundled five-episode archive with consistent dimensions and 10 Hz timing. The headless image fallback was also shape-checked.

Not verified here: opening the native viewer on Windows/macOS/Linux desktops (this host has no display), interactive keyboard recording in the native viewer, converting the archive with LeRobot, running Colab training, and loading a trained checkpoint. The manual recorder’s NPZ schema and 10 Hz sampling logic are smoke-checked locally without a viewer. No checkpoint is bundled; run the notebook to create one.
