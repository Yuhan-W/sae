"""Two frozen, single-head attention blocks with disjoint shape and color memories.

PyTorch stores batches by row. Each linear weight acts on column vectors.
Only the query token updates, equivalent to a block mask with frozen memory.
"""

import math
import torch
from torch import nn

DT = torch.float64
SIDE = 9
N = 6
SITES = SIDE**2
LENGTH = 3 + 12 + SITES
WIDTH = 3 * N + 2 * LENGTH + 1
S = slice(0, N)
C = slice(N, 2 * N)
A = slice(2 * N, 2 * N + LENGTH)
MEM = slice(A.stop, A.stop + LENGTH)
ANS = slice(MEM.stop, MEM.stop + N)
ONE = WIDTH - 1
ROUTES = {"xy": slice(0, 3), "fourier": slice(3, 15), "id": slice(15, LENGTH)}
MIX = {
    "coordinate": (1, 0, 0),
    "fourier": (0, 1, 0),
    "id": (0, 0, 1),
    "hybrid": (1 / 3, 1 / 3, 1 / 3),
}
BETA = 4.0
SHARPNESS = 12.0
FREQ = torch.arange(1, 4, dtype=DT) * math.pi / 6
DROP = (1 - FREQ.cos()).sum().item()
P = torch.cartesian_prod(torch.arange(-4, 5), torch.arange(-4, 5)).flip(1).to(DT)
CENTER = 40


def addresses():
    phase = P[:, :, None] * FREQ
    bank = [
        torch.cat([P, P.square().sum(-1, keepdim=True)], 1),
        torch.stack([phase.cos(), phase.sin()], -1).flatten(1),
        torch.eye(SITES, dtype=DT),
    ]
    scale = torch.stack([(b - b.mean(0)).square().sum(1).mean().sqrt() for b in bank])
    # Unit average centered energy per block across the full lattice.
    return torch.cat([b / s for b, s in zip(bank, scale)], 1), scale


KEY, SCALE = addresses()


def scenes(positions, seed):
    """Every row supplies six distinct site indices. Ask about every shape."""
    g = torch.Generator().manual_seed(seed)
    b = len(positions)

    def permutation():
        return torch.rand(b, N, generator=g).argsort(1)

    shape, color, order1, order2 = [permutation() for _ in range(4)]
    eye = torch.eye(N, dtype=DT)

    def tokens(values, slot, order):
        z = torch.zeros(b, N, WIDTH, dtype=DT)
        z[:, :, slot] = eye[values]
        z[:, :, A] = KEY[positions]
        z[:, :, ONE] = 1
        return z.gather(1, order[..., None].expand_as(z))

    # Prompt rows are ordered by referent only for scoring. No prompt sees another.
    query = torch.zeros(b, N, WIDTH, dtype=DT)
    query[:, :, S] = eye[shape]
    return (
        (query, tokens(shape, S, order1), tokens(color, C, order2)),
        color,
        positions.gather(1, order2),
    )


class Head(nn.Module):
    def __init__(self, d, v):
        super().__init__()
        self.q = nn.Linear(WIDTH, d, bias=False, dtype=DT)
        self.k = nn.Linear(WIDTH, d, bias=False, dtype=DT)
        self.v = nn.Linear(WIDTH, v, bias=False, dtype=DT)
        self.o = nn.Linear(v, WIDTH, bias=False, dtype=DT)
        for p in self.parameters():
            p.requires_grad_(False).zero_()

    def forward(self, h, memory, replace=None):
        q = self.q(h) if replace is None else replace
        k = self.k(memory)
        score = q @ k.mT / math.sqrt(k.shape[-1])
        prob = score.softmax(-1)
        return h + self.o(prob @ self.v(memory)), dict(q=q, k=k, score=score, prob=prob)


class Binding(nn.Module):
    def __init__(self, name, restricted=False):
        super().__init__()
        self.select = Head(N, LENGTH + 1)
        self.read = Head(LENGTH, N)
        a, b = self.select, self.read
        eye = torch.eye(N, dtype=DT)
        a.q.weight[:, S] = eye * SHARPNESS * math.sqrt(N)
        a.k.weight[:, S] = eye
        a.v.weight[:-1, A] = torch.eye(LENGTH, dtype=DT)
        a.v.weight[-1, ONE] = 1
        u = a.o.weight[MEM]
        u[:2, :2] = eye[:2, :2] * 2 * SCALE[0] ** 2
        u[2, -1] = -SCALE[0]
        u[3:15, 3:15] = torch.eye(12, dtype=DT) * SCALE[1] ** 2 / DROP
        u[15:, 15:-1] = torch.eye(SITES, dtype=DT) * SCALE[2] ** 2
        b.q.weight[:, MEM] = torch.eye(LENGTH, dtype=DT)
        b.k.weight[:, A] = torch.eye(LENGTH, dtype=DT)
        b.v.weight[:, C] = eye
        b.o.weight[ANS] = eye
        for route, w in zip(ROUTES.values(), MIX[name]):
            u[route] *= w * BETA * math.sqrt(LENGTH)
            if restricted and w == 0:
                b.k.weight[route].zero_()

    def forward(self, inputs, replace=None):
        prompt, shapes, colors = inputs
        h, first = self.select(prompt, shapes)
        h, second = self.read(h, colors, replace)
        return h[:, :, ANS], first, second


def analytic(name, points, order):
    """Independent finite-temperature prediction in physical coordinates."""
    x = P[points]
    d = x[:, :, None, :] - P[order][:, None, :, :]
    coord = 2 * x @ P[order].mT - P[order].square().sum(-1)[:, None, :]
    fourier = (d[..., None] * FREQ).cos().sum((-1, -2)) / DROP
    ident = (points[:, :, None] == order[:, None, :]).to(DT)
    pure = sum(w * b for w, b in zip(MIX[name], (coord, fourier, ident)))
    mix = (SHARPNESS * torch.eye(N, dtype=DT)).softmax(-1)
    return BETA * (mix @ pure)
