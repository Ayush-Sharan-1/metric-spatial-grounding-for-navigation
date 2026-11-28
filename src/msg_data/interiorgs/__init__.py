"""InteriorGS (spatialverse/InteriorGS): 1,000 indoor scenes as 3D Gaussian splats with floor
plans, occupancy maps and object boxes. Non-commercial research use, no redistribution: renders
stay out of git.

- ``scene``: scene files, occupancy map, camera spots, exact floor/wall depth.
- ``splat``: decoder for the SuperSplat-compressed PLY.
- ``render``: Gaussian-splat renderer in plain PyTorch (RGB, median and expected depth).
- ``capture``: render a view and write it in the ``msg_data.dataset`` format.
"""
