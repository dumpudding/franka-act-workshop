# Franka ACT Workshop

A beginner-friendly imitation-learning workshop with a local Franka Panda pick-and-place simulation, scripted demonstration datasets, and Google Colab notebooks for ACT.

## Start here

Read [WORKSHOP.md](WORKSHOP.md) for Windows PowerShell setup, Linux/macOS alternatives, exact commands, Colab training, checkpoint evaluation, and troubleshooting.

The repository includes:

- A MuJoCo Franka Panda pick-and-place simulation and controls.
- Five quick-start demonstrations in `data/franka_pickplace_demos.npz` and 50 training demonstrations in `data/franka_50_episodes.npz`.
- [Franka ACT training notebook](notebooks/franka_act_colab.ipynb), which trains in Colab.
- [Pretrained ALOHA ACT evaluation notebook](pretrained_act_demo.ipynb), a separate no-training example for `AlohaTransferCube-v0`.
- The Franka model and mesh assets from MuJoCo Menagerie; attribution and license details are in [THIRD_PARTY.md](THIRD_PARTY.md).

## Quick start

Use Python 3.12 in a virtual environment. On Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python scripts/launch_sim.py --demo
```

The laptop simulation and scripted demonstrations run locally. ACT training is intended for Google Colab; no trained Franka policy is bundled.

## License

No project-wide license has been selected for the workshop code or dataset. The bundled Franka model is distributed under Apache-2.0; see its included license and [THIRD_PARTY.md](THIRD_PARTY.md).
