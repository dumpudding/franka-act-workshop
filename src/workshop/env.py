"""Small Franka Panda pick-and-place scene built on MuJoCo Menagerie."""

from __future__ import annotations

import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
PANDA_XML = ROOT / "third_party" / "mujoco_menagerie" / "franka_emika_panda" / "panda.xml"
IMAGE_SIZE = 128
FPS = 10
TASK = "Pick up the blue cube and place it on the red target."
HOME = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853], dtype=np.float64)


def _scene_xml(cube_xyz: tuple[float, float, float], goal_xy: tuple[float, float]) -> str:
    """Add a tabletop, free cube, target, and camera to the official Panda MJCF."""
    tree = ET.parse(PANDA_XML)
    root = tree.getroot()
    worldbody = root.find("worldbody")
    if worldbody is None:
        raise RuntimeError("Panda MJCF is missing its worldbody")

    worldbody.insert(0, ET.Element("light", {"pos": "0.4 0 1.5", "directional": "true", "dir": "0 0 -1"}))
    worldbody.insert(1, ET.Element("camera", {
        "name": "overhead", "pos": "0.38 0 1.35", "euler": "0 0 0", "fovy": "52"
    }))
    worldbody.append(ET.Element("geom", {
        "name": "floor", "type": "plane", "pos": "0 0 -0.16", "size": "2 2 0.1",
        "rgba": "0.18 0.20 0.22 1"
    }))
    table = ET.SubElement(worldbody, "body", {"name": "table", "pos": "0.34 0 -0.08"})
    ET.SubElement(table, "geom", {
        "name": "tabletop", "type": "box", "size": "0.64 0.52 0.08",
        "rgba": "0.72 0.63 0.48 1", "friction": "1.2 0.01 0.001"
    })
    marker = ET.SubElement(worldbody, "body", {"name": "goal_marker", "pos": "0 0 0"})
    ET.SubElement(marker, "geom", {
        "name": "goal", "type": "box", "size": "0.045 0.045 0.006",
        "pos": f"{goal_xy[0]} {goal_xy[1]} 0.006", "rgba": "0.85 0.17 0.12 0.75",
        "contype": "0", "conaffinity": "0"
    })
    cube = ET.SubElement(worldbody, "body", {"name": "cube", "pos": " ".join(map(str, cube_xyz))})
    ET.SubElement(cube, "freejoint", {"name": "cube_free"})
    ET.SubElement(cube, "geom", {
        "name": "cube_geom", "type": "box", "size": "0.025 0.025 0.025", "mass": "0.06",
        "rgba": "0.12 0.43 0.92 1", "friction": "2.0 0.02 0.002", "condim": "4"
    })
    site = root.find(".//body[@name='hand']")
    if site is None:
        raise RuntimeError("Panda MJCF is missing the hand body")
    ET.SubElement(site, "site", {"name": "ee_site", "pos": "0 0 0.103", "size": "0.007", "rgba": "1 0 0 1"})

    key = root.find("keyframe/key")
    if key is None:
        raise RuntimeError("Panda MJCF is missing the home keyframe")
    key.set("qpos", key.attrib["qpos"] + " " + " ".join(map(str, cube_xyz)) + " 1 0 0 0")
    return ET.tostring(root, encoding="unicode")


class PandaPickPlace:
    """Minimal position-controlled Franka scene with image/state observations."""

    def __init__(self, render_images: bool = True):
        if not PANDA_XML.exists():
            raise FileNotFoundError(f"Franka assets missing: {PANDA_XML}. See WORKSHOP.md.")
        self.cube_start = np.array([0.43, -0.16, 0.026], dtype=np.float64)
        self.goal_xy = np.array([0.43, 0.16], dtype=np.float64)
        self._tmp_path: Path | None = None
        with tempfile.NamedTemporaryFile(
            mode="w", suffix="_runtime.xml", prefix="pick_place_", dir=PANDA_XML.parent,
            encoding="utf-8", delete=False
        ) as xml_file:
            xml_file.write(_scene_xml(tuple(self.cube_start), tuple(self.goal_xy)))
            self._tmp_path = Path(xml_file.name)
        try:
            self.model = mujoco.MjModel.from_xml_path(str(self._tmp_path))
        finally:
            self._tmp_path.unlink(missing_ok=True)
        self.data = mujoco.MjData(self.model)
        self.render_images = render_images
        self.renderer = None
        if render_images:
            try:
                self.renderer = mujoco.Renderer(self.model, height=IMAGE_SIZE, width=IMAGE_SIZE)
            except Exception:
                # On headless machines, use a deterministic top-down raster of simulator state.
                self.renderer = None
        self.site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
        self.cube_joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")
        self.goal_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "goal")
        self.cube_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "cube_geom")
        self.cube_qpos_adr = int(self.model.jnt_qposadr[self.cube_joint_id])
        self.arm_dof_adr = int(self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "joint1")])
        self.reset()

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

    def reset(self, cube_xy: tuple[float, float] | None = None, goal_xy: tuple[float, float] | None = None) -> None:
        """Reset robot, gripper, cube, and target to deterministic poses."""
        if cube_xy is not None:
            self.cube_start[:2] = cube_xy
        if goal_xy is not None:
            self.goal_xy[:] = goal_xy
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        self.data.qpos[self.cube_qpos_adr:self.cube_qpos_adr + 3] = self.cube_start
        self.data.qpos[self.cube_qpos_adr + 3:self.cube_qpos_adr + 7] = [1, 0, 0, 0]
        # The target geom is in world coordinates because its parent is static at the origin.
        self.model.geom_pos[self.goal_geom_id] = [self.goal_xy[0], self.goal_xy[1], 0.006]
        self.data.ctrl[:7] = HOME
        self.data.ctrl[7] = 255.0
        mujoco.mj_forward(self.model, self.data)
        self.home_ee_mat = self.data.site_xmat[self.site_id].reshape(3, 3).copy()

    @property
    def arm_q(self) -> np.ndarray:
        return self.data.qpos[:7].copy()

    @property
    def cube_xyz(self) -> np.ndarray:
        return self.data.qpos[self.cube_qpos_adr:self.cube_qpos_adr + 3].copy()

    @property
    def ee_xyz(self) -> np.ndarray:
        return self.data.site_xpos[self.site_id].copy()

    def observation(self) -> dict[str, np.ndarray]:
        q = self.data.qpos[:7].astype(np.float32).copy()
        aperture = float(np.clip(self.data.qpos[7] / 0.04, 0.0, 1.0))
        state = np.concatenate((q, np.array([aperture], dtype=np.float32)))
        result = {"observation.state": state}
        if self.render_images:
            result["observation.images.overhead"] = self._image()
        return result

    def _image(self) -> np.ndarray:
        if self.renderer is not None:
            try:
                self.renderer.update_scene(self.data, camera="overhead")
                return self.renderer.render().copy()
            except Exception:
                self.renderer.close()
                self.renderer = None
        # A CPU-only overhead raster keeps headless recording portable and reflects real sim state.
        image = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), (237, 239, 241))
        draw = ImageDraw.Draw(image)
        def project(x: float, y: float) -> tuple[int, int]:
            return int((x + 0.05) / 0.88 * IMAGE_SIZE), int((0.43 - y) / 0.86 * IMAGE_SIZE)
        xa, ya = project(-0.30, 0.48)
        xb, yb = project(0.96, -0.48)
        draw.rectangle((xa, ya, xb, yb), fill=(191, 170, 138), outline=(60, 52, 42), width=2)
        gx, gy = project(float(self.goal_xy[0]), float(self.goal_xy[1]))
        draw.rectangle((gx - 7, gy - 7, gx + 7, gy + 7), outline=(215, 42, 35), width=3)
        cx, cy = project(float(self.cube_xyz[0]), float(self.cube_xyz[1]))
        draw.rectangle((cx - 4, cy - 4, cx + 4, cy + 4), fill=(30, 107, 230), outline=(10, 40, 100))
        ex, ey = project(float(self.ee_xyz[0]), float(self.ee_xyz[1]))
        draw.line((ex, ey - 18, ex, ey), fill=(235, 115, 40), width=4)
        draw.ellipse((ex - 5, ey - 5, ex + 5, ey + 5), fill=(245, 125, 42))
        return np.asarray(image, dtype=np.uint8)

    def step(self, action: np.ndarray, substeps: int = 50) -> None:
        """Apply seven joint targets and an open fraction in [0, 1]."""
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (8,):
            raise ValueError(f"Expected an 8D action, got {action.shape}")
        self.data.ctrl[:7] = action[:7]
        self.data.ctrl[7] = float(np.clip(action[7], 0, 1) * 255.0)
        for _ in range(substeps):
            mujoco.mj_step(self.model, self.data)

    def solve_ik(self, target_xyz: np.ndarray, iterations: int = 100) -> np.ndarray:
        """Damped least-squares position IK, holding the current redundant posture nearby."""
        target = np.asarray(target_xyz, dtype=np.float64)
        original_q = self.arm_q
        q = original_q.copy()
        q_home = HOME
        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        jacr = np.zeros((3, self.model.nv), dtype=np.float64)
        for _ in range(iterations):
            self.data.qpos[:7] = q
            mujoco.mj_forward(self.model, self.data)
            position_error = target - self.data.site_xpos[self.site_id]
            current_rotation = self.data.site_xmat[self.site_id].reshape(3, 3)
            rotation_error_matrix = self.home_ee_mat @ current_rotation.T
            cosine = np.clip((np.trace(rotation_error_matrix) - 1.0) / 2.0, -1.0, 1.0)
            angle = float(np.arccos(cosine))
            skew = np.array([
                rotation_error_matrix[2, 1] - rotation_error_matrix[1, 2],
                rotation_error_matrix[0, 2] - rotation_error_matrix[2, 0],
                rotation_error_matrix[1, 0] - rotation_error_matrix[0, 1],
            ])
            orientation_error = 0.5 * skew if angle < 1e-6 else (angle / (2.0 * np.sin(angle))) * skew
            error = np.concatenate((position_error, 0.5 * orientation_error))
            if np.linalg.norm(position_error) < 0.004 and np.linalg.norm(orientation_error) < 0.04:
                break
            mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.site_id)
            jac = np.vstack((jacp, 0.5 * jacr))[:, self.arm_dof_adr:self.arm_dof_adr + 7]
            damping = 0.045
            dq = jac.T @ np.linalg.solve(jac @ jac.T + damping * damping * np.eye(6), error)
            # Mild null-space pull toward the safe home elbow configuration.
            null = np.eye(7) - np.linalg.pinv(jac) @ jac
            dq += 0.025 * (null @ (q_home - q))
            q += np.clip(dq, -0.08, 0.08)
            q = np.clip(q, self.model.jnt_range[:7, 0], self.model.jnt_range[:7, 1])
        self.data.qpos[:7] = original_q
        mujoco.mj_forward(self.model, self.data)
        return q
