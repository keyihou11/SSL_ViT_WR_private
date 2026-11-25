import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, timesteps):
        half_dim = self.dim // 2
        scale = math.log(10000) / max(half_dim - 1, 1)
        freqs = torch.exp(
            torch.arange(half_dim, device=timesteps.device, dtype=torch.float32)
            * -scale
        )
        args = timesteps.float().unsqueeze(1) * freqs.unsqueeze(0)
        emb = torch.cat([args.sin(), args.cos()], dim=1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class WriterStylePatchDiffusion(nn.Module):
    """Lightweight diffusion-style patch denoiser conditioned on writer embeddings.

    This is an experimental auxiliary decoder. It predicts Gaussian noise added to
    image patches; retrieval can still use the encoder only.
    """

    def __init__(
        self,
        style_dim,
        image_size=224,
        patch_size=16,
        in_chans=3,
        timesteps=1000,
        hidden_dim=512,
        max_patches=64,
    ):
        super().__init__()
        assert image_size % patch_size == 0
        self.image_size = image_size
        self.patch_size = patch_size
        self.in_chans = in_chans
        self.timesteps = timesteps
        self.max_patches = max_patches
        self.patch_dim = in_chans * patch_size * patch_size

        self.time_embed = nn.Sequential(
            SinusoidalTimeEmbedding(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.style_proj = nn.Sequential(
            nn.LayerNorm(style_dim),
            nn.Linear(style_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.patch_proj = nn.Linear(self.patch_dim, hidden_dim)
        self.denoiser = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.patch_dim),
        )

        betas = torch.linspace(1e-4, 2e-2, timesteps)
        alphas = 1.0 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)
        self.register_buffer("sqrt_alpha_bars", alpha_bars.sqrt())
        self.register_buffer("sqrt_one_minus_alpha_bars", (1.0 - alpha_bars).sqrt())

    def patchify(self, images):
        patches = F.unfold(
            images,
            kernel_size=self.patch_size,
            stride=self.patch_size,
        )
        return patches.transpose(1, 2).contiguous()

    def sample_patch_subset(self, patches):
        if self.max_patches <= 0 or patches.shape[1] <= self.max_patches:
            return patches
        ids = torch.randperm(patches.shape[1], device=patches.device)[: self.max_patches]
        return patches[:, ids]

    def forward(self, images, style):
        patches = self.sample_patch_subset(self.patchify(images))
        batch_size = patches.shape[0]
        timesteps = torch.randint(
            0,
            self.timesteps,
            (batch_size,),
            device=patches.device,
        )
        noise = torch.randn_like(patches)
        sqrt_ab = self.sqrt_alpha_bars[timesteps].view(batch_size, 1, 1)
        sqrt_omab = self.sqrt_one_minus_alpha_bars[timesteps].view(batch_size, 1, 1)
        noisy_patches = sqrt_ab * patches + sqrt_omab * noise

        cond = self.style_proj(style) + self.time_embed(timesteps)
        hidden = self.patch_proj(noisy_patches) + cond.unsqueeze(1)
        pred_noise = self.denoiser(hidden)
        return F.mse_loss(pred_noise, noise)
