"""Render an InteriorGS view and package it in the ``msg_data.dataset`` view format.

Camera height, pitch and field of view are parameters; their ranges are a Phase 1 decision.
The depth written to ``depth.png`` is the splat renderer's median depth (see ``render``):
it is what an XYZ input would see, not exact geometry. Exact floor/wall depth comes from
``scene.structure_depth``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from ..dataset import intrinsics_from_hfov
from .render import render
from .scene import Scene, look_rotation

WORLD_FRAME = "interiorgs (z up, metres, floor at z = 0)"


@dataclass
class CameraSpec:
    width: int = 640
    height: int = 480
    hfov_deg: float = 60.0
    height_m: float = 1.2  # camera centre above the floor
    pitch_deg: float = -20.0  # negative looks down


def sample_camera(cfg, rng: np.random.Generator) -> CameraSpec:
    """One camera from the ranges of a ``data_config.CameraCfg`` (uniform per parameter)."""
    u = lambda r: float(rng.uniform(r[0], r[1]))  # noqa: E731
    return CameraSpec(width=cfg.width, height=cfg.height, hfov_deg=u(cfg.hfov_deg), height_m=u(cfg.height_m),
                      pitch_deg=-u(cfg.pitch_down_deg))


def camera_pose(xy, yaw: float, cam: CameraSpec):
    """(R_cw world->OpenCV camera, C camera centre in world, T_world_cam 4x4 camera->world)."""
    R_cw = look_rotation(yaw, np.radians(cam.pitch_deg))
    C = np.array([float(xy[0]), float(xy[1]), cam.height_m])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R_cw.T, C
    return R_cw, C, T


def render_view(scene: Scene, gaussians: dict, xy, yaw: float, cam: CameraSpec) -> tuple:
    """(rgb uint8, depth_m with NaN where no surface, meta) for one camera spot.
    ``gaussians`` are tensors from ``render.to_device(splat.decode(scene.ply), device)``."""
    K = intrinsics_from_hfov(cam.width, cam.height, cam.hfov_deg)
    R_cw, C, T = camera_pose(xy, yaw, cam)
    out = render(gaussians, R_cw, C, K, cam.width, cam.height)
    rgb = np.round(out["rgb"] * 255).astype(np.uint8)
    meta = {
        "dataset": "interiorgs",
        "scene": scene.scene_id,
        "camera": {"width": cam.width, "height": cam.height, "hfov_deg": cam.hfov_deg, "K": K.tolist()},
        "T_world_cam": T.tolist(),
        "world_frame": WORLD_FRAME,
        "agent": {"position_xy": [float(xy[0]), float(xy[1])], "yaw_rad": float(yaw), "floor_z": 0.0},
        "sensor": asdict(cam),
        "depth_source": "splat median depth",
    }
    return rgb, out["depth_median"], meta
