"""Sign classifier: normalised landmark sequence -> sign probabilities.

Layout follows the public 1st place idea from the Google Isolated Sign Language
Recognition competition (depthwise temporal convolutions + light attention),
rewritten in PyTorch for the PopSign split with unseen signers.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

LIPS, FACE = slice(0, 40), slice(0, 95)
LEFT, RIGHT, POSE = slice(95, 116), slice(116, 137), slice(137, 144)
EYES = slice(40, 72)
MAX_LEN = 64


def features(xy: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """xy (B,T,144,2) with NaN for missing points, x already multiplied by frame aspect.
    mask (B,T) marks real frames. Returns (B,T,D)."""
    seen = ~torch.isnan(xy[..., :1])
    m = mask[:, :, None, None]
    # Body frame of reference: mid-shoulder origin, shoulder width scale (clip averages).
    sh = xy[:, :, [138, 139]]
    ok = (~torch.isnan(sh)) & m
    sh_mean = torch.where(ok, sh, 0).sum(1) / ok.sum(1).clamp(min=1)                 # B,2,2
    origin = sh_mean.mean(1)[:, None, None]
    scale = (sh_mean[:, 0] - sh_mean[:, 1]).norm(dim=-1).clamp(min=0.05)[:, None, None, None]
    z = torch.where(seen, (xy - origin) / scale, 0.0) * m
    # Hand shape alone: wrist origin, own size, so it does not depend on where the hand is.
    hands = []
    for s in (LEFT, RIGHT):
        h, hs = xy[:, :, s], seen[:, :, s]
        rel = h - h[:, :, :1]
        size = torch.nan_to_num(rel).norm(dim=-1).amax(-1).clamp(min=1e-3)[:, :, None, None]
        hands.append(torch.where(hs, rel / size, 0.0) * m)
    # Motion between frames, only where the point is seen in both.
    def vel(k):
        d = torch.zeros_like(z)
        both = seen[:, k:] & seen[:, :-k] & m[:, k:]
        d[:, k:] = torch.where(both, z[:, k:] - z[:, :-k], 0.0)
        return d
    body = torch.arange(95, 144, device=xy.device)
    parts = [z, vel(1)[:, :, body], vel(2)[:, :, body], *hands]
    flat = [p.flatten(2) for p in parts]
    flags = torch.stack([seen[:, :, 0, 0], seen[:, :, 95, 0], seen[:, :, 116, 0], seen[:, :, 138, 0]], -1)
    return torch.cat([*flat, (flags & mask[..., None]).to(z.dtype)], -1).clamp(-8, 8)


FEAT_DIM = 144 * 2 + 49 * 4 + 42 * 2 + 4


class ConvBlock(nn.Module):
    def __init__(self, d, k=17, expand=2, drop=0.2):
        super().__init__()
        self.up, self.down = nn.Linear(d, d * expand), nn.Linear(d * expand, d)
        self.dw = nn.Conv1d(d * expand, d * expand, k, padding=k // 2, groups=d * expand, bias=False)
        self.bn = nn.BatchNorm1d(d * expand)
        self.eca = nn.Conv1d(1, 1, 5, padding=2, bias=False)
        self.drop = nn.Dropout(drop)

    def forward(self, x, m):
        h = F.silu(self.up(x)) * m
        h = self.bn(self.dw(h.transpose(1, 2)))
        mt = m.transpose(1, 2)
        g = (h * mt).sum(-1) / mt.sum(-1).clamp(min=1)
        h = h * torch.sigmoid(self.eca(g[:, None]))[:, 0, :, None]
        return x + self.drop(self.down(F.silu(h).transpose(1, 2)))


class AttnBlock(nn.Module):
    def __init__(self, d, heads=4, drop=0.2):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out, self.h = nn.Linear(d, 3 * d), nn.Linear(d, d), heads
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.SiLU(), nn.Dropout(drop), nn.Linear(2 * d, d))
        self.drop = nn.Dropout(drop)

    def forward(self, x, m):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).reshape(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4).unbind(0)
        a = (q @ k.transpose(-1, -2)) * (D // self.h) ** -0.5
        a = a.masked_fill(~m[:, None, None, :, 0].bool(), -1e4).softmax(-1)
        x = x + self.drop(self.out((a @ v).transpose(1, 2).reshape(B, T, D)))
        return x + self.drop(self.ff(self.n2(x)))


class SignNet(nn.Module):
    def __init__(self, classes: int, d=224, drop=0.2):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(FEAT_DIM, d), nn.LayerNorm(d))
        blocks = []
        for _ in range(2):
            blocks += [ConvBlock(d, drop=drop) for _ in range(3)] + [AttnBlock(d, drop=drop)]
        self.blocks = nn.ModuleList(blocks)
        self.top = nn.Linear(d, 2 * d)
        self.drop = nn.Dropout(0.5)
        self.head = nn.Linear(2 * d, classes)

    def forward(self, xy, mask):
        x = self.stem(features(xy, mask))
        m = mask[..., None].to(x.dtype)
        x = x * m
        for b in self.blocks:
            x = b(x, m)
        x = F.silu(self.top(x)) * m
        return self.head(self.drop(x.sum(1) / m.sum(1).clamp(min=1)))
