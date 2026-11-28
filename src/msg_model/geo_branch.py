"""The XYZ geometry branch (training design §3), following HiSpatial.

    token_k = Projector(Pool_k(ViT(RGB)))  +  W_z LN( mean_k( Patchify( gamma(XYZ) ) ) )
              unchanged Molmo2                  new; W_z = 0 at init

The XYZ patches ride along ``pixel_values``: the collator concatenates them after the 588 RGB
values of each patch, and ``GeoVisionBackbone`` (which replaces ``model.model.vision_backbone``)
splits them off again. The model's signature and ``build_batched_images`` are untouched.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from .xyz_processor import PATCH_SIZE, RGB_PATCH_DIM, XYZ_CHANNELS, XYZ_PATCH_DIM


class GeoBranch(nn.Module):
    def __init__(self, vit_dim: int = 1152, out_dim: int = 2560, n_freq: int = 16, lambda_min_m: float = 0.01,
                 lambda_max_m: float = 4.0, patch_size: int = PATCH_SIZE):
        super().__init__()
        self.n_freq = n_freq
        # Wavelengths spaced geometrically from lambda_min to lambda_max.
        lam = lambda_min_m * (lambda_max_m / lambda_min_m) ** (torch.arange(n_freq, dtype=torch.float64) / max(n_freq - 1, 1))
        self.register_buffer("omega", (2.0 * math.pi / lam).to(torch.float32), persistent=False)
        self.pixels = patch_size * patch_size
        self.enc_channels = 3 * 2 * n_freq + 1  # sin and cos per coordinate and frequency, plus validity
        self.patchify = nn.Linear(self.pixels * self.enc_channels, vit_dim)  # a stride-14 conv, as a linear layer
        self.norm = nn.LayerNorm(vit_dim)
        self.proj = nn.Linear(vit_dim, out_dim, bias=False)
        nn.init.kaiming_uniform_(self.patchify.weight, a=math.sqrt(5))
        nn.init.zeros_(self.patchify.bias)
        nn.init.zeros_(self.proj.weight)  # the pretrained model is unchanged at step 0

    def encode(self, xyz_patches: torch.Tensor) -> torch.Tensor:
        """[..., 784] metric (X, Y, Z, valid) per pixel -> [..., 196 * enc_channels], in float32.

        bf16 cannot carry raw metric coordinates (its spacing at 1.0 is about 7.8 mm), so the
        sinusoids are computed in float32 and only the result is cast.
        """
        x = xyz_patches.to(torch.float32).unflatten(-1, (self.pixels, XYZ_CHANNELS))
        xyz, valid = x[..., :3], (x[..., 3:] > 0.5).to(torch.float32)
        phase = xyz[..., None] * self.omega  # [..., 196, 3, L]
        enc = torch.cat([torch.sin(phase), torch.cos(phase)], dim=-1).flatten(-2)  # [..., 196, 6L]
        enc = torch.cat([enc * valid, valid], dim=-1)  # invalid pixels are all zero
        return enc.flatten(-2)

    def forward(self, xyz_patches: torch.Tensor, pooled_patches_idx: torch.Tensor) -> torch.Tensor:
        """xyz_patches [B, T, N, 784], pooled_patches_idx [B, P, 4] (-1 = padding).

        Returns [n_valid_tokens, out_dim]: one geometry token per visual token, pooled over
        exactly the patches the RGB path pools for that token.
        """
        b = xyz_patches.shape[0]
        w = self.patchify.weight
        feats = self.patchify(self.encode(xyz_patches).to(w.dtype))  # [B, T, N, vit_dim]
        feats = feats.reshape(b, -1, feats.shape[-1])
        valid = pooled_patches_idx >= 0
        valid_token = valid.any(-1)
        batch_idx = torch.arange(b, device=feats.device).view(b, 1, 1).expand_as(pooled_patches_idx)
        to_pool = feats[batch_idx, pooled_patches_idx.clamp(min=0)]  # [B, P, 4, vit_dim]
        mask = valid[..., None].to(feats.dtype)
        pooled = (to_pool * mask).sum(-2) / mask.sum(-2).clamp(min=1.0)
        out = self.proj(self.norm(pooled))
        return out.reshape(-1, out.shape[-1])[valid_token.flatten()]


class GeoVisionBackbone(nn.Module):
    """Wraps Molmo2's vision backbone and adds the geometry tokens to its output.

    ``images`` is ``[B, T, N, 588 + 784]`` float32 (RGB patches, then XYZ patches). With only
    588 values per patch it behaves exactly like the wrapped backbone.
    """

    def __init__(self, backbone: nn.Module, geo: GeoBranch):
        super().__init__()
        self.backbone = backbone
        self.geo = geo

    @property
    def dtype(self) -> torch.dtype:
        return self.backbone.dtype

    @property
    def device(self) -> torch.device:
        return self.backbone.device

    def forward(self, images: torch.Tensor, pooled_patches_idx: torch.Tensor) -> torch.Tensor:
        if images.shape[-1] == RGB_PATCH_DIM:
            return self.backbone(images, pooled_patches_idx)
        if images.shape[-1] != RGB_PATCH_DIM + XYZ_PATCH_DIM:
            raise ValueError(f"expected {RGB_PATCH_DIM} or {RGB_PATCH_DIM + XYZ_PATCH_DIM} values per patch, got {images.shape[-1]}")
        rgb, xyz = images[..., :RGB_PATCH_DIM], images[..., RGB_PATCH_DIM:]
        out = self.backbone(rgb, pooled_patches_idx)  # casts RGB to its own dtype
        geo = self.geo(xyz.to(self.device), pooled_patches_idx.to(self.device))
        return out + geo.to(out.dtype)
