"""Math core: identity with the starter, Jacobians, Gauss-Newton, recomposition."""
import pytest
import torch

from rdt import _starter_core as starter
from rdt import core, gn as ref_gn
from rdt.infer import gauss_newton
from rdt.models.base import Dims
from rdt.models.heads import LftHead, PsdHead

torch.manual_seed(0)


def rand_psd(E=3, Q=5, k=4, d=3, dtype=torch.float64):
    h = torch.randn(E, Q, k + 1, d, dtype=dtype)
    raw = 0.3 * torch.randn(E, Q, k + 1, d, d, dtype=dtype)
    return h, core.partition(raw), raw


def test_partition_is_starter():
    _, blocks, raw = rand_psd()
    assert torch.equal(core.partition(raw), starter.partition(raw))
    assert core.pencil is starter.pencil and core.penalty is starter.penalty and core.witness is starter.witness


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_sync_free_solve_matches_reference_bitwise(dtype):
    """METHOD.md: an optimized solve route must match the reference, gradients included."""
    h, _, raw = rand_psd(dtype=dtype)
    lam = 0.4 * torch.rand(3, 5, 4, dtype=dtype) - 0.2
    eff = torch.randn(3, 5, 4, 3, dtype=dtype)
    order = [2, 0, 3, 1]

    def run(mod):
        H, R, L = h.clone().requires_grad_(), raw.clone().requires_grad_(), lam.clone().requires_grad_()
        B = core.partition(R)
        f, J = mod.predict(H, B, L, jacobian=True)
        outs = [f, J, mod.predict(H, B, L), mod.compose(H[..., 0, :], eff, B, L), mod.chain(H, B, L, order)]
        sum((o * torch.randn_like(o, generator=torch.Generator().manual_seed(i))).sum()
            for i, o in enumerate(outs)).backward()
        return [o.detach() for o in outs] + [H.grad, R.grad, L.grad]

    for a, b in zip(run(core), run(starter)):
        assert torch.equal(a, b)
    core.solve_failed()
    M = torch.zeros(2, 3, 3, dtype=dtype)
    core.solve(M, torch.ones(2, 3, 1, dtype=dtype))
    assert core.solve_failed() and not core.solve_failed()   # singular solve is reported, then reset


def test_index_stream_equals_per_step():
    from rdt.train import IndexStream, minibatch_indices
    st = IndexStream((41, 43), 777, 16, torch.device("cpu"), block=5)
    for t in [3, 4, 5, 6, 7, 8, 9, 10, 2, 11]:    # crosses blocks and goes back (resume)
        assert torch.equal(st(t), minibatch_indices((41, 43), t, 777, 16))


@pytest.mark.parametrize("which", ["psd", "lft"])
def test_jacobian_central_differences_and_autodiff(which):
    h, blocks, _ = rand_psd()
    lam = 0.4 * torch.rand(3, 5, 4, dtype=torch.float64) - 0.2
    if which == "psd":
        fn = lambda l: core.predict(h, blocks, l)
        f, J = core.predict(h, blocks, lam, jacobian=True)
    else:
        A = 0.2 * torch.randn(3, 5, 4, 3, 3, dtype=torch.float64)
        fn = lambda l: core.lft_predict(h, A, l)
        f, J = core.lft_predict(h, A, lam, jacobian=True)
    eps = 1e-6
    for j in range(4):
        e = torch.zeros(4, dtype=torch.float64)
        e[j] = eps
        fd = (fn(lam + e) - fn(lam - e)) / (2 * eps)
        assert torch.allclose(J[..., j], fd, atol=1e-7, rtol=1e-6)
    # forward-mode autodiff along each descriptor direction (queries are independent)
    ad = torch.stack([torch.func.jvp(fn, (lam,), (torch.zeros_like(lam).index_fill(-1, torch.tensor([j]), 1.0),))[1]
                      for j in range(4)], -1)
    assert torch.allclose(J, ad, atol=1e-10)


def test_model_jac_matches_analytic():
    dims = Dims(nx=7, nxq=7, m=2, d=3, k=4)
    m = PsdHead(dims, (41, 42), width=16, width_A=8).double()
    x, u = torch.randn(2, 9, 7, dtype=torch.float64), torch.randn(2, 9, 2, dtype=torch.float64)
    p = m.parts(x, x, u)
    lam = 0.3 * torch.randn(2, 9, 4, dtype=torch.float64)
    f, J = m.jac(p, lam)
    f2, J2 = core.predict(p[0], p[1], lam, jacobian=True)
    assert torch.allclose(f, f2, atol=1e-12) and torch.allclose(J, J2, atol=1e-10)


def test_gauss_newton_equals_reference_and_padding_is_inert():
    h, blocks, _ = rand_psd(E=2, Q=1, k=4, d=3)
    true = torch.tensor([[.3, 0, -.4, .2], [0, .5, 0, -.3]], dtype=torch.float64)
    n = 10
    H = h.expand(2, n, 5, 3).clone() + 0.1 * torch.randn(2, n, 5, 3, dtype=torch.float64)
    B = blocks.expand(2, n, 5, 3, 3).clone()
    y = core.predict(H, B, true[:, None].expand(2, n, 4)) + 0.01 * torch.randn(2, n, 3, dtype=torch.float64)

    def cb(l):
        return core.predict(H, B, l[..., None, :].expand(2, n, 4), jacobian=True)

    mask = torch.ones(2, n, dtype=torch.bool)
    mask[1, 7:] = False
    y2 = y.clone()
    y2[1, 7:] = 0.0
    a = ref_gn.infer(cb, y2, mask, 4)
    b, obj, st = gauss_newton(cb, y2, mask, 4)
    assert torch.equal(a[0] if isinstance(a, tuple) else a, b)
    y3 = y2.clone()
    y3[1, 7:] = 123.0  # padding values must not matter... but must be finite
    b3, _, _ = gauss_newton(cb, y3, mask, 4)
    assert torch.allclose(b3, b)
    assert st["rejected"].shape == (2,)
    with pytest.raises(ValueError):
        gauss_newton(cb, y2, torch.zeros_like(mask), 4)


@pytest.mark.parametrize("cls", ["psd_v2", "psd_v1", "lft"])
def test_same_head_recomposition_fp64(cls):
    dims = Dims(nx=7, nxq=7, m=2, d=3, k=4)
    m = {"psd_v2": lambda: PsdHead(dims, (41,), 16, 8, "v2"), "psd_v1": lambda: PsdHead(dims, (41,), 16, 8, "v1"),
         "lft": lambda: LftHead(dims, (41,), 16, 8)}[cls]().double()
    x, u = torch.randn(1, 11, 7, dtype=torch.float64), torch.randn(1, 11, 2, dtype=torch.float64)
    p = m.parts(x, x, u)
    lam = torch.tensor([.4, -.6, 0, .75], dtype=torch.float64).expand(1, 11, 4)
    full = m.apply(p, lam)
    f0 = m.nominal(p)
    rec = m.compose(f0, m.singles(p, lam) - f0.unsqueeze(-2), p, lam)
    assert (rec - full).abs().max() < 1e-10
