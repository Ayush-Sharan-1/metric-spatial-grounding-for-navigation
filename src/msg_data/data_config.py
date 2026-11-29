"""Phase 1 data-pipeline config (TOML -> dataclasses, same rules as the training config:
unknown keys are errors, ``section.key=value`` overrides are applied on top).

Defaults are the decisions in ``docs/DECISIONS.md`` (Phase 1). Ranges are [min, max], sampled
uniformly per view.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .config import _build, apply_override, load_toml, parse_override


@dataclass
class CameraCfg:
    width: int = 640  # pixels; must be a multiple of 16 (renderer tiles)
    height: int = 480
    height_m: list = field(default_factory=lambda: [0.8, 1.0])  # camera above the floor; never above the robot top
    pitch_down_deg: list = field(default_factory=lambda: [15.0, 45.0])
    hfov_deg: list = field(default_factory=lambda: [60.0, 90.0])


@dataclass
class SpotCfg:
    views_per_scene: int = 16
    clearance_m: float = 0.5  # camera spot to the nearest occupied cell of the occupancy map
    min_spacing_m: float = 1.0  # between spots in one scene
    heading: str = "longest_free_run"  # or "random"; random faces a wall ~40% of the time


@dataclass
class GeometryCfg:
    robot_height_m: float = 1.0  # top of the obstacle band
    obstacle_min_m: float = 0.05  # bottom of the obstacle band; below it is floor (rugs are floor)
    below_is_floor: bool = True  # depth below the floor plane = floor (reflections on shiny floors)
    overrule_depth_noise: bool = True  # depth 'obstacle' where the 3D map is free (ray included) = floor
    grid_res_m: float = 0.02  # top-down grid cell size
    grid_forward_m: float = 10.0  # grid extent ahead of the camera foot point
    grid_side_m: float = 6.0  # grid extent to each side


@dataclass
class OccupancyCfg:
    """Obstacles from the splats' 3D positions (``msg_data.interiorgs.occupancy``); the band is
    the geometry obstacle band. Tuned against InteriorGS's occupancy map on 10 train scenes."""

    res_m: float = 0.02
    k_sigma: float = 2.0
    min_opacity: float = 0.5
    min_count: int = 3
    max_radius_m: float = 0.5
    strict_lower: bool = True  # Gaussian centre must be >= the band bottom (carpets are floor)
    cache_dir: str = "data/cache/occupancy"


@dataclass
class LabelCfg:
    """Waypoint prompts A (robot-relative) + D (global clearance) + G (refusals). Decisions in
    docs/DECISIONS.md; marked defaults are implementation choices."""

    prompts_per_view: int = 8
    distance_m: list = field(default_factory=lambda: [0.5, 4.0])  # of the named spot from the robot
    ahead_step_m: float = 0.1
    side_cm: list = field(default_factory=lambda: [10, 150])  # default (A2 sideways offsets)
    side_step_cm: int = 10
    angle_deg: list = field(default_factory=lambda: [5, 45])  # A3, polar
    angle_step_deg: int = 5
    clearance_cm: list = field(default_factory=lambda: [10, 50])
    clearance_step_cm: int = 5
    type_mix: list = field(default_factory=lambda: [1.0, 1.0, 1.0])  # A1, A2, A3 weights
    clearance_share: float = 0.5  # waypoint prompts with a clearance modifier
    no_valid_share: float = 0.07
    not_visible_share: float = 0.03
    near_miss_share: float = 0.5  # default: of the "no valid" examples, near-misses (each with a paired positive)
    tolerance_frac: float = 0.10  # of the named distance
    tolerance_min_m: float = 0.10
    max_unseen_frac: float = 0.05  # of a clearance circle's area; more -> "not visible"
    bottom_edge_free: bool = True  # floor between the robot and the image bottom is the robot's zone
    max_tries: int = 400  # candidate prompts tried per slot


@dataclass
class SplitCfg:
    file: str = "configs/interiorgs_splits.json"
    n_val: int = 50
    n_test: int = 50
    seed: int = 0


@dataclass
class DataCfg:
    camera: CameraCfg = field(default_factory=CameraCfg)
    spots: SpotCfg = field(default_factory=SpotCfg)
    geometry: GeometryCfg = field(default_factory=GeometryCfg)
    occupancy: OccupancyCfg = field(default_factory=OccupancyCfg)
    labels: LabelCfg = field(default_factory=LabelCfg)
    splits: SplitCfg = field(default_factory=SplitCfg)
    seed: int = 0

    def validate(self) -> "DataCfg":
        c, g = self.camera, self.geometry
        for name in ("height_m", "pitch_down_deg", "hfov_deg"):
            lo, hi = getattr(c, name)
            if lo > hi:
                raise ValueError(f"camera.{name}: min {lo} > max {hi}")
        if c.width % 16 or c.height % 16:
            raise ValueError("camera width and height must be multiples of 16")
        if c.height_m[1] > g.robot_height_m:
            raise ValueError(f"camera height up to {c.height_m[1]} m is above the robot top ({g.robot_height_m} m)")
        if not 0 < g.obstacle_min_m < g.robot_height_m:
            raise ValueError("geometry.obstacle_min_m must lie between 0 and robot_height_m")
        if self.spots.heading not in ("longest_free_run", "random"):
            raise ValueError(f"spots.heading: unknown {self.spots.heading!r}")
        return self


def load_data_config(path=None, overrides: list | None = None) -> DataCfg:
    data: dict = load_toml(path) if path is not None else {}
    for ov in overrides or []:
        p, v = parse_override(ov)
        apply_override(data, p, v)
    return _build(DataCfg, data, "").validate()
