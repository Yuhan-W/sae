from types import SimpleNamespace
import torch
from experiments.visual_binding.circuits.key_write import fields, kl, match_kl, rotate, local_inverse


def test_key_gradient_and_budget():
    rng = torch.Generator().manual_seed(3)
    q = torch.randn(2, 3, 5, generator=rng, requires_grad=True)
    k = torch.randn(2, 3, 8, 5, generator=rng)
    vis = slice(2, 6)
    d, p, r = fields(q.detach(), k, torch.eye(4), vis)
    s = (k @ q[..., None]).squeeze(-1)
    # Only visual scores depend on the edited query.
    s = torch.cat([s[..., :2].detach(), s[..., vis], s[..., 6:].detach()], -1)
    for i, g in enumerate(d["gradient"]):
        ref = torch.autograd.grad(s.log_softmax(-1)[..., 3 + i].sum(), q, retain_graph=True)[0]
        torch.testing.assert_close(g, ref)
    u = torch.randn(3, 2, 3, 4, generator=rng)
    b = kl(u, p).mean((1, 2))
    scale = match_kl(u * 3, p, b)
    torch.testing.assert_close(scale, torch.ones_like(scale) / 3)
    f = k[..., vis, :]
    mu = (f * p[..., None]).sum(-2)
    cov = f.mT @ (p[..., None] * f) - mu[..., None] * mu[..., None, :]
    torch.testing.assert_close(
        ((cov + torch.eye(5) * r) @ d["natural"][..., None]).squeeze(-1), d["gradient"], atol=2e-5, rtol=1e-4
    )


def test_rotation_and_rms_pullback():
    x = torch.arange(8).float()
    t = x[:4].repeat(2)
    tables = t.cos(), t.sin()
    torch.testing.assert_close(rotate(rotate(x, tables), tables, True), x)
    block = SimpleNamespace(
        input_layernorm=SimpleNamespace(weight=x, variance_epsilon=1e-6),
        self_attn=SimpleNamespace(q_proj=torch.nn.Linear(8, 8)),
    )
    d = torch.eye(8)[:3]
    tr, ls = local_inverse(block, x, d)
    j = torch.autograd.functional.jacobian(
        lambda h: block.self_attn.q_proj(h * x / (h.square().mean() + 1e-6).sqrt()), x
    )
    torch.testing.assert_close(tr, d @ j)
    a = j.T @ j
    torch.testing.assert_close(ls @ (a + torch.eye(8) * a.diag().mean() * 0.1), tr)
