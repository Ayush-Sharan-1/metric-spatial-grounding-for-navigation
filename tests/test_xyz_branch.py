"""XYZ processor and geometry branch (training design §3.3), without the model weights.

The alignment tests compare against Molmo2's own image-processing code, loaded from the local
Hugging Face cache; they are skipped if it has not been downloaded.
"""

import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from msg_model import xyz_processor as xp  # noqa: E402
from msg_model.geo_branch import GeoBranch, GeoVisionBackbone  # noqa: E402

REVISION = "042abfa7a38879a376cec03d949eff0aefaa0600"
SIZES = [(640, 480), (1280, 720), (672, 376)]  # (W, H)


@pytest.fixture(scope="module")
def official():
    """Molmo2's image processor and the module it is defined in."""
    try:
        from transformers import AutoImageProcessor

        ip = AutoImageProcessor.from_pretrained("allenai/Molmo2-4B", revision=REVISION, trust_remote_code=True,
                                                local_files_only=True)
    except Exception as e:  # not downloaded
        pytest.skip(f"Molmo2 image processor not available locally: {type(e).__name__}")
    return ip, sys.modules[type(ip).__module__]


def _official_patches(official, image):
    ip, mod = official
    return mod.image_to_patches_and_grids(
        image, ip.max_crops, ip.overlap_margins, [ip.size["height"], ip.size["width"]], ip.resample,
        ip.image_mean, ip.image_std, ip.patch_size, ip.pooling_size[1], ip.pooling_size[0])


def test_constants_match_processor(official):
    ip, _ = official
    assert (ip.size["height"], ip.size["width"]) == xp.BASE_SIZE and ip.patch_size == xp.PATCH_SIZE
    assert ip.max_crops == xp.MAX_CROPS and tuple(ip.overlap_margins) == xp.OVERLAP_MARGINS


def test_select_tiling_matches_official(official):
    _, mod = official
    rng = np.random.default_rng(0)
    sizes = [(480, 640), (720, 1280), (376, 672)] + [tuple(rng.integers(120, 2000, 2)) for _ in range(300)]
    for h, w in sizes:
        ours = xp.select_tiling(h - 112, w - 112, 266, 8)
        theirs = mod.select_tiling(h - 112, w - 112, 266, 8)
        assert tuple(ours) == tuple(theirs), (h, w)
    assert tuple(xp.select_tiling(480 - 112, 640 - 112, 266, 8)) == (2, 2)
    assert xp.crop_layout(480, 640)[1] == (644, 644)


@pytest.mark.parametrize("width,height", SIZES)
def test_crop_alignment_with_rgb_pipeline(official, width, height):
    """Every patch must cover the same image region in the RGB and the XYZ pipeline."""
    u, v = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    image = np.stack([u / width, v / height, np.zeros_like(u)], axis=-1).astype(np.float32)
    grids, rgb_patches, pooling = _official_patches(official, image.copy())
    rgb = rgb_patches.reshape(rgb_patches.shape[0], rgb_patches.shape[1], 196, 3) * 0.5 + 0.5  # de-normalize
    rgb_u, rgb_v = rgb[..., 0].mean(-1) * width, rgb[..., 1].mean(-1) * height

    xyz = np.stack([u, v, np.ones_like(u)], axis=-1)
    ours = xp.xyz_to_patches(xyz, np.ones((height, width), dtype=bool))
    assert ours.shape == (rgb_patches.shape[0], rgb_patches.shape[1], xp.XYZ_PATCH_DIM)
    geo = ours.reshape(ours.shape[0], ours.shape[1], 196, 4)
    geo_u, geo_v = geo[..., 0].mean(-1), geo[..., 1].mean(-1)
    assert np.abs(geo_u - rgb_u).max() < 1.0, np.abs(geo_u - rgb_u).max()
    assert np.abs(geo_v - rgb_v).max() < 1.0, np.abs(geo_v - rgb_v).max()
    assert (geo[..., 3] == 1).all()
    # Every pooled token refers to patches that exist.
    assert pooling.max() < ours.shape[0] * ours.shape[1]
    if (width, height) == (640, 480):
        assert ours.shape[0] == 5 and len(pooling) == 725 and list(grids[0]) == [14, 14, 23, 23]


def test_nearest_resampling_never_blends():
    depth = np.full((480, 640), 0.9)
    depth[100:200, 300:400] = 0.6  # an object 30 cm above the table
    depth[0:10, 0:10] = 0.0  # invalid
    K = np.array([[554.26, 0, 319.5], [0, 554.26, 239.5], [0, 0, 1.0]])
    patches = xp.depth_to_xyz_patches(depth, K).reshape(5, 729, 196, 4)
    z, valid = patches[..., 2], patches[..., 3]
    assert {round(float(x), 4) for x in np.unique(z)} == {0.0, 0.6, 0.9}  # no in-between depths at the edges
    assert (z[valid == 0] == 0).all() and (valid.sum() > 0)
    # X = Z (u - cx) / fx: the principal point maps to X = 0.
    full = xp.map_to_crops(np.stack([(np.arange(640)[None, :] - 319.5).repeat(480, 0)], axis=-1))
    assert full.shape == (5, 378, 378, 1)


def test_gamma_encoding():
    geo = GeoBranch()
    lam = 2 * np.pi / geo.omega.numpy()
    assert lam[0] == pytest.approx(0.01, rel=1e-5) and lam[-1] == pytest.approx(4.0, rel=1e-5)
    assert np.allclose(lam[1:] / lam[:-1], (4.0 / 0.01) ** (1 / 15), rtol=1e-5)  # geometric spacing
    assert geo.enc_channels == 97 and geo.patchify.in_features == 19012
    x = torch.zeros(1, 1, 2, 784).unflatten(-1, (196, 4))
    x[0, 0, 0, :, :3] = torch.tensor([0.123, -0.4, 0.87])
    x[0, 0, 0, :, 3] = 1.0  # patch 0 valid, patch 1 invalid
    enc = geo.encode(x.flatten(-2)).unflatten(-1, (196, 97))
    assert enc.dtype == torch.float32
    assert torch.all(enc[0, 0, 1] == 0)  # invalid pixels are all zero
    assert torch.all(enc[0, 0, 0, :, 96] == 1)
    expect = torch.sin(torch.tensor(0.123) * geo.omega)
    assert torch.allclose(enc[0, 0, 0, 0, :16], expect, atol=1e-6)
    # Two points 2 mm apart are distinguishable (they would not be as raw bf16 coordinates).
    a = geo.encode(torch.tensor([0.870, 0.0, 0.0, 1.0]).repeat(196)[None])
    b = geo.encode(torch.tensor([0.872, 0.0, 0.0, 1.0]).repeat(196)[None])
    assert (a - b).abs().max() > 0.5


class _FakeBackbone(torch.nn.Module):
    """Stands in for Molmo2VisionBackbone: one output row per valid token."""

    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(588, 2560)

    dtype = torch.float32
    device = torch.device("cpu")

    def forward(self, images, pooled_patches_idx):
        assert images.shape[-1] == 588
        b = images.shape[0]
        feats = self.lin(images).reshape(b, -1, 2560)
        valid = pooled_patches_idx >= 0
        idx = torch.arange(b).view(b, 1, 1).expand_as(pooled_patches_idx)
        pooled = (feats[idx, pooled_patches_idx.clamp(min=0)] * valid[..., None]).sum(-2)
        return pooled.reshape(-1, 2560)[valid.any(-1).flatten()]


def _batch(rng):
    images = torch.tensor(rng.normal(size=(2, 2, 16, 588 + 784)), dtype=torch.float32)
    images[..., 588:].unflatten(-1, (196, 4))[..., 3] = 1.0
    pooling = torch.tensor([[[0, 1, 2, 3], [4, 5, -1, -1], [16, 17, 18, 19]], [[0, 1, 2, 3], [-1, -1, -1, -1], [20, 21, 22, 23]]])
    return images, pooling


def test_zero_init_is_identity_and_tokens_align():
    rng = np.random.default_rng(0)
    images, pooling = _batch(rng)
    base = _FakeBackbone()
    wrapped = GeoVisionBackbone(base, GeoBranch())
    ref = base(images[..., :588], pooling)
    out = wrapped(images, pooling)
    assert out.shape == ref.shape == (5, 2560)  # one all-padding token dropped
    assert torch.equal(out, ref)  # W_z = 0: exactly the pretrained output
    assert torch.equal(wrapped(images[..., :588], pooling), ref)  # RGB-only input passes through
    torch.nn.init.normal_(wrapped.geo.proj.weight, std=0.02)
    assert not torch.allclose(wrapped(images, pooling), ref)
    # A geometry token depends only on the patches its visual token pools.
    changed = images.clone()
    changed[0, 1, 0, 588:] += 1.0  # patch 16 of example 0 -> only token 2
    delta = (wrapped(changed, pooling) - wrapped(images, pooling)).abs().sum(-1)
    assert delta[2] > 0 and delta[[0, 1, 3, 4]].abs().max() == 0


def test_gradient_flow():
    rng = np.random.default_rng(1)
    images, pooling = _batch(rng)
    wrapped = GeoVisionBackbone(_FakeBackbone(), GeoBranch())
    for p in wrapped.backbone.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(wrapped.geo.parameters(), lr=1e-3, weight_decay=0.0)
    patchify0 = wrapped.geo.patchify.weight.detach().clone()
    target = torch.tensor(rng.normal(size=(5, 2560)), dtype=torch.float32)
    for step in range(10):
        loss = ((wrapped(images, pooling) - target) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        if step == 0:
            # W_z = 0 blocks the gradient to everything before it. Expected; it is why the
            # branch gets a higher learning rate.
            assert wrapped.geo.patchify.weight.grad.abs().max() == 0
            assert wrapped.geo.proj.weight.grad.abs().max() > 0
        opt.step()
        if step == 0:
            assert wrapped.geo.proj.weight.abs().max() > 0
            assert torch.equal(wrapped.geo.patchify.weight, patchify0)
    assert not torch.equal(wrapped.geo.patchify.weight, patchify0)
