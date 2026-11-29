#!/usr/bin/env python3
"""
Hybrid CNN-Mamba U-Net for CAMUS LV segmentation (proposed model, v0).

Design: conv blocks at high resolution (local edges, speckle), Visual-State-Space (VSS) blocks
at the two deepest stages (32x32 and 16x16 for 256x256 input) for global context.
Each VSS block scans the feature map in 4 directions (row-major fwd/bwd, column-major fwd/bwd),
like VMamba's SS2D. Uses the official mamba_ssm kernels if installed, otherwise a pure-PyTorch
chunked selective scan (slower, no compilation needed).

Same data, split, preprocessing, loss, training loop, post-processing and metrics as
camus_unet_baseline.py (it is imported and reused), so results are directly comparable.

Usage:
    python camus_mamba.py --data CAMUS_public/database_nifti --split_dir CAMUS_public/database_split \
        --epochs 60 --bs 16 --out runs/mamba_official
"""
import math
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import camus_unet_baseline as B  # noqa: E402

try:
    from mamba_ssm import Mamba as MambaCUDA  # optional fast kernels
except Exception:
    MambaCUDA = None


# ----------------------------------------------------------------------------- pure-PyTorch Mamba
def selective_scan(x, delta, A, Bm, Cm, D, chunk=16):
    """h_t = exp(delta_t A) h_{t-1} + delta_t B_t x_t ;  y_t = <C_t, h_t> + D x_t
    x, delta: (B, L, Di); A: (Di, N); Bm, Cm: (B, L, N). Chunked: parallel inside chunks
    (log-space cumulative sums), sequential across chunks."""
    Bsz, L, Di = x.shape
    N = A.shape[1]
    pad = (-L) % chunk
    if pad:
        x, delta = F.pad(x, (0, 0, 0, pad)), F.pad(delta, (0, 0, 0, pad))
        Bm, Cm = F.pad(Bm, (0, 0, 0, pad)), F.pad(Cm, (0, 0, 0, pad))
    Lp = L + pad
    nc = Lp // chunk
    dA = (delta.unsqueeze(-1) * A).clamp(min=-5.0)                       # (B,L,Di,N) <= 0
    dBx = delta.unsqueeze(-1) * Bm.unsqueeze(2) * x.unsqueeze(-1)       # (B,L,Di,N)
    dA = dA.view(Bsz, nc, chunk, Di, N)
    dBx = dBx.view(Bsz, nc, chunk, Di, N)
    S = torch.cumsum(dA, dim=2)                                          # within-chunk log decay
    h_local = torch.exp(S) * torch.cumsum(dBx * torch.exp(-S), dim=2)    # state from zero init
    decay = torch.exp(S)
    hs, H = [], x.new_zeros(Bsz, Di, N)
    for c in range(nc):                                                  # carry state across chunks
        h_c = h_local[:, c] + decay[:, c] * H.unsqueeze(1)
        hs.append(h_c)
        H = h_c[:, -1]
    h = torch.stack(hs, 1).view(Bsz, Lp, Di, N)[:, :L]
    y = (h * Cm[:, :L].unsqueeze(2)).sum(-1)
    return y + x[:, :L] * D


class MambaTorch(nn.Module):
    """Mamba (S6) block, pure PyTorch, same parameterization as the reference implementation."""

    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        di = expand * d_model
        self.di, self.ds = di, d_state
        self.dt_rank = math.ceil(d_model / 16)
        self.in_proj = nn.Linear(d_model, 2 * di, bias=False)
        self.conv1d = nn.Conv1d(di, di, d_conv, groups=di, padding=d_conv - 1)
        self.x_proj = nn.Linear(di, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, di)
        dt = torch.exp(torch.rand(di) * (math.log(0.1) - math.log(1e-3)) + math.log(1e-3))
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))   # inverse softplus
        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1).float()).repeat(di, 1))
        self.D = nn.Parameter(torch.ones(di))
        self.out_proj = nn.Linear(di, d_model, bias=False)

    def forward(self, u, dt_scale=None):                                 # u: (B, L, d_model)
        """dt_scale: optional (B or 1, L) multiplier on the step size Δ (used by the cardiac-phase clock)."""
        L = u.shape[1]
        x, z = self.in_proj(u).chunk(2, dim=-1)
        x = F.silu(self.conv1d(x.transpose(1, 2))[..., :L].transpose(1, 2))
        dt, Bm, Cm = self.x_proj(x).split([self.dt_rank, self.ds, self.ds], dim=-1)
        with torch.autocast(device_type=u.device.type, enabled=False):
            delta = F.softplus(self.dt_proj(dt.float()))
            if dt_scale is not None:
                delta = delta * dt_scale.float().unsqueeze(-1)
            y = selective_scan(x.float(), delta, -torch.exp(self.A_log.float()),
                               Bm.float(), Cm.float(), self.D.float())
        return self.out_proj((y.to(z.dtype)) * F.silu(z))


def make_mamba(d):
    return MambaCUDA(d_model=d, d_state=16, d_conv=4, expand=2) if MambaCUDA else MambaTorch(d)


# ----------------------------------------------------------------------------- VSS block / network
class VSSBlock(nn.Module):
    """LayerNorm -> 4-direction selective scan (SS2D) -> residual; then a small conv FFN."""

    def __init__(self, c):
        super().__init__()
        self.norm = nn.LayerNorm(c)
        self.m_row = make_mamba(c)   # row-major scan, used forward and backward
        self.m_col = make_mamba(c)   # column-major scan, used forward and backward
        self.ffn = nn.Sequential(nn.Conv2d(c, 2 * c, 1), nn.GELU(),
                                 nn.Conv2d(2 * c, 2 * c, 3, padding=1, groups=2 * c), nn.GELU(),
                                 nn.Conv2d(2 * c, c, 1))
        self.norm2 = nn.BatchNorm2d(c)

    def forward(self, x):
        b, c, h, w = x.shape
        t = self.norm(x.permute(0, 2, 3, 1))                            # (B,H,W,C)
        row = t.reshape(b, h * w, c)
        col = t.transpose(1, 2).reshape(b, h * w, c)
        y_row = self.m_row(row) + self.m_row(row.flip(1)).flip(1)
        y_col = self.m_col(col) + self.m_col(col.flip(1)).flip(1)
        y = y_row.view(b, h, w, c) + y_col.view(b, w, h, c).transpose(1, 2)
        x = x + y.permute(0, 3, 1, 2)
        return x + self.ffn(self.norm2(x))


class HybridMambaUNet(nn.Module):
    """U-Net with conv stages at full..1/4 resolution and conv+VSS stages at 1/8 and 1/16."""

    def __init__(self, cin=1, ncls=B.NCLS, base=16, depth=4, vss_levels=(3, 4), vss_depth=1):
        super().__init__()
        ch = [base * 2 ** i for i in range(depth + 1)]
        enc = [B.conv_block(cin, ch[0])]
        for i in range(depth):
            blk = [B.conv_block(ch[i], ch[i + 1])]
            if i + 1 in vss_levels:
                blk += [VSSBlock(ch[i + 1]) for _ in range(vss_depth)]
            enc.append(nn.Sequential(*blk))
        self.enc = nn.ModuleList(enc)
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in reversed(range(depth))])
        self.dec = nn.ModuleList([B.conv_block(ch[i] * 2, ch[i]) for i in reversed(range(depth))])
        self.head = nn.Conv2d(ch[0], ncls, 1)

    forward = B.UNet.forward


if __name__ == "__main__":
    print("Mamba backend:", "mamba_ssm CUDA kernels" if MambaCUDA else "pure-PyTorch selective scan")
    B.UNet = HybridMambaUNet          # reuse the baseline pipeline unchanged, with the new model
    if "--out" not in sys.argv:
        sys.argv += ["--out", "runs/mamba_official"]
    B.main()
