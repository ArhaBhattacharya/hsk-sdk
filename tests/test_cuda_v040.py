"""v0.4.0 solvers on a GPU: recycled PCG, warm-started RSVD, and the PyTorch solves.

Skipped without ``hsk_cuda``. tests/test_v040_solvers.py and tests/test_ml_solvers.py cover the CPU.
"""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

import hsk
from hsk import engine
from hsk import nystrom as ny

try:
    cuda = engine._get_cuda_module()
except RuntimeError:
    cuda = None

pytestmark = pytest.mark.skipif(cuda is None, reason="optional hsk_cuda extension is unavailable")


def _torch_with_cuda():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA build of PyTorch")
    return torch


def _kernel(X, gamma):
    return np.exp(-gamma * ((X[:, None] - X[None]) ** 2).sum(-1))


def _rel(A, B, X):
    return np.linalg.norm(B - A @ X, axis=0) / np.linalg.norm(B, axis=0)


# ---------------------------------------------------------------------------
# Recycled PCG
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("precondition", [False, True])
def test_pcg_recycling_reduces_iterations(precondition):
    rng = np.random.default_rng(0)
    X, b = rng.standard_normal((400, 3)), rng.standard_normal(400)
    dX, db = rng.standard_normal((400, 3)), rng.standard_normal(400)
    recycled, cold, warm = hsk.RecycledSubspace(max_rank=6), [], []
    for t in range(6):
        Xt, bt = X + 1e-3 * t * dX, b + 1e-3 * t * db
        f = ny.implicit_nystrom_fit(Xt, gamma=0.3, rank=20, seed=1, device="cuda") if precondition else None
        kw = dict(gamma=0.3, factors=f, tol=1e-8, max_iters=2000, device="cuda")
        cold.append(ny.nystrom_pcg_solve(Xt, bt, 1e-2, **kw).iters)
        r = ny.nystrom_pcg_solve(Xt, bt, 1e-2, Z=recycled.Z, **kw)
        assert r.status == ny.PcgStatus.CONVERGED
        assert _rel(_kernel(Xt, 0.3) + 1e-2 * np.eye(400), bt[:, None], r.alpha[:, None])[0] <= 1.01e-8
        recycled.add(r)
        warm.append(r.iters)
    assert sum(warm[2:]) < 0.6 * sum(cold[2:]), (cold, warm)


@pytest.mark.parametrize("scale", [1e-3, 1.0, 1e150])
def test_pcg_rejects_a_guess_no_better_than_zero(scale):
    rng = np.random.default_rng(1)
    X, B, W = rng.standard_normal((80, 3)), rng.standard_normal((80, 3)), rng.standard_normal((80, 3))
    W -= B * (W * B).sum(0) / (B * B).sum(0)                  # so the residual of `bad` is above ||b||
    bad = np.linalg.solve(_kernel(X, 0.3) + 0.1 * np.eye(80), W * scale)
    cold = ny.nystrom_pcg_solve_batched(X, B, 0.1, gamma=0.3, device="cuda")
    warm = ny.nystrom_pcg_solve_batched(X, B, 0.1, gamma=0.3, x0=bad, device="cuda")
    np.testing.assert_array_equal(warm.col_iters, cold.col_iters)
    np.testing.assert_allclose(warm.alpha, cold.alpha, rtol=1e-12, atol=1e-15)


def test_pcg_start_matches_the_cpu_start():
    """max_iters=0 returns the accepted guess: x0 for some columns, the Galerkin step for others."""
    rng = np.random.default_rng(2)
    X, B = rng.standard_normal((90, 2)), rng.standard_normal((90, 4))
    B[:, 3] = 0.0
    A = _kernel(X, 0.5) + 0.05 * np.eye(90)
    sol = np.linalg.solve(A, B)
    x0 = sol * np.array([1.0 + 1e-3, -1e6, 0.5, 1.0])
    for kw in (dict(x0=x0), dict(Z=sol[:, :1] + 1e-4), dict(x0=x0, Z=np.hstack([sol[:, 1:3], sol[:, 1:2]])),
               dict(Z=rng.standard_normal((90, 20)))):        # wider than the right-hand side
        cpu, gpu = (ny.nystrom_pcg_solve_batched(X, B, 0.05, gamma=0.5, max_iters=0, device=d, **kw)
                    for d in ("cpu", "cuda"))
        np.testing.assert_allclose(gpu.alpha, cpu.alpha, atol=1e-10 * np.abs(sol).max())
        np.testing.assert_allclose(gpu.col_rel_residual, cpu.col_rel_residual, atol=1e-10)
        assert (gpu.col_rel_residual <= 1.0).all() and gpu.col_status == cpu.col_status


def test_pcg_singular_projection_and_bad_arguments():
    X = np.vstack([np.random.default_rng(5).standard_normal((6, 2)), np.zeros((4, 2))])
    b, kw = X @ np.ones(2), dict(kernel="linear", device="cuda")
    cold = ny.nystrom_pcg_solve(X, b, 0.0, **kw)
    warm = ny.nystrom_pcg_solve(X, b, 0.0, Z=np.eye(10)[:, 6:], **kw)
    assert warm.iters == cold.iters
    np.testing.assert_allclose(warm.alpha, cold.alpha, rtol=1e-12, atol=1e-15)
    args = (X, "linear", 0.0, 0.1, np.asfortranarray(b[:, None]))
    for bad in (dict(x0=np.ones((9, 1), order="F")), dict(Z=np.ones((9, 1), order="F")),
                dict(x0=np.full((10, 1), np.nan, order="F")), dict(Z=np.full((10, 1), np.nan, order="F"))):
        with pytest.raises((ValueError, RuntimeError)):
            cuda.nystrom_pcg_batched(*args, **bad)
    assert ny.nystrom_pcg_solve(X, b, 0.1, **kw).status == ny.PcgStatus.CONVERGED   # the next call is unaffected


# ---------------------------------------------------------------------------
# Warm-started RSVD
# ---------------------------------------------------------------------------
def _matrix(s, m, n, seed=0):
    rng = np.random.default_rng(seed)
    U, V = (np.linalg.qr(rng.standard_normal((k, len(s))))[0] for k in (m, n))
    return (U * s) @ V.T, V


@pytest.mark.parametrize("make", [np.asarray, sp.csr_matrix])
def test_rsvd_warm_start_needs_fewer_passes(make):
    A, _ = _matrix(1.0 / (1.0 + np.arange(120)) ** 0.7, 300, 120)
    best = np.linalg.norm(np.linalg.svd(A, compute_uv=False)[8:])
    prev = hsk.rsvd_certified(make(A), 8, power_iters=3, device="cuda")

    def excess(**kw):
        r = hsk.rsvd_certified(make(A), 8, device="cuda", **kw)
        return np.linalg.norm(A - (r.U * r.S) @ r.V.T) / best - 1.0
    assert excess(power_iters=0, V_init=prev.V) < 0.1 * excess(power_iters=1)


@pytest.mark.parametrize("make", [np.asarray, sp.csr_matrix])
@pytest.mark.parametrize("compute_u", [True, False])
@pytest.mark.parametrize("seed", [0, 7, 11, 42])
def test_rsvd_certificate_bounds_the_error_for_bad_warm_starts(make, compute_u, seed):
    """Rank 12 of 40. Neither a useless nor a rank-deficient V_init may trap the search or the certificate."""
    s = np.r_[np.linspace(10, 5, 6), np.full(6, 0.5)]
    A, V = _matrix(s, 90, 40, seed)
    probes = engine.fill_gaussian_splitmix64(240, engine._mix_seed(seed, engine._CERT_SALT)).reshape(40, 6, order="F")
    for V_init in (V[:, :6], V[:, 6:], np.tile(V[:, -1:], (1, 6)), np.zeros((40, 6)), probes):
        r = hsk.rsvd_certified(make(A), 6, oversample=0, power_iters=3, seed=seed, compute_u=compute_u,
                               V_init=V_init, device="cuda")
        np.testing.assert_allclose(r.S, s[:6], rtol=1e-3)
        resid = A - r.U @ (r.U.T @ A) if compute_u else A - (A @ r.V) @ r.V.T
        assert r.certified_err >= np.linalg.norm(resid, 2) > 0.4


def test_rsvd_warm_start_with_col_mean_and_bad_arguments():
    A, V = _matrix(np.linspace(5, 1, 30), 80, 30)
    A += 3.0
    mean = A.mean(axis=0)
    r = hsk.rsvd_certified(A, 5, V_init=V[:, :5], col_mean=mean, device="cuda")
    np.testing.assert_allclose(r.S[:1], np.linalg.svd(A - mean, compute_uv=False)[:1], rtol=1e-2)
    for bad in (np.ones((29, 2)), np.full((30, 2), np.nan)):
        with pytest.raises(ValueError, match="V_init"):
            hsk.rsvd_certified(A, 5, V_init=bad, device="cuda")


# ---------------------------------------------------------------------------
# PyTorch solves
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("rank", [0, 6])
def test_torch_solves_pass_gradcheck(rank):
    torch = _torch_with_cuda()
    from hsk.ml.torch import rbf_kernel_solve, spd_solve
    torch.manual_seed(0)
    kw = dict(dtype=torch.float64, device="cuda")
    X, b = torch.randn(14, 3, **kw, requires_grad=True), torch.randn(14, 2, **kw, requires_grad=True)
    mu, gamma = (torch.tensor(v, **kw, requires_grad=True) for v in (0.1, 0.3))
    # Repeated backward passes may differ by rounding, because the VJP kernel adds with atomicAdd in any
    # order. The limit is 1e-10, about the accuracy of the solves themselves (tol / mu = 1e-11).
    check = dict(eps=1e-6, atol=1e-4, nondet_tol=1e-10)
    assert torch.autograd.gradcheck(lambda X, b, mu, g: rbf_kernel_solve(X, b, mu, gamma=g, rank=rank, tol=1e-12),
                                    (X, b, mu, gamma), **check)
    A = (X @ X.mT + torch.eye(14, **kw)).detach().requires_grad_()
    assert torch.autograd.gradcheck(lambda A, b, mu: spd_solve(0.5 * (A + A.mT), b, mu=mu, rank=rank, tol=1e-13),
                                    (A, b, mu), **check)
    assert torch.autograd.gradcheck(
        lambda F, b, mu: spd_solve(lambda V, F: F @ (F.mT @ V), b, mu=mu, params=(F,), rank=rank, tol=1e-13),
        (X, b, mu), **check)


def test_torch_kernel_solve_matches_cpu_and_uses_the_cuda_engine(monkeypatch):
    torch = _torch_with_cuda()
    from hsk.ml import torch as mt
    monkeypatch.setattr(mt, "_torch_pcg", lambda *a: pytest.fail("fell back to the PyTorch solver"))
    gen = torch.Generator().manual_seed(1)
    X, b = (torch.randn(200, k, dtype=torch.float64, generator=gen) for k in (3, 2))
    out = []
    for device in ("cpu", "cuda"):
        leaves = [t.clone().to(device).requires_grad_() for t in (X, b, *torch.tensor([0.01, 0.3], dtype=torch.float64))]
        x, info = mt.rbf_kernel_solve(leaves[0], leaves[1], leaves[2], gamma=leaves[3], rank=40, return_info=True)
        assert x.device.type == device and info.status == ny.PcgStatus.CONVERGED and info.rel_residual <= 1e-10
        out.append([x.detach().cpu(), *(g.cpu() for g in torch.autograd.grad(x.square().sum(), leaves))])
    for got, want in zip(out[1], out[0]):
        torch.testing.assert_close(got, want, rtol=1e-6, atol=1e-6 * float(want.abs().max()))
    x, info = mt.rbf_kernel_solve(X.cuda(), b.cuda(), 0.01, gamma=0.3, rank=0, tol=1e-8, Z=out[0][0], return_info=True)
    assert info.iters <= 2


def test_torch_functions_work_on_a_gpu_that_is_not_current():
    """PyTorch only exports tensors of the current device, so each engine call has to select theirs."""
    torch = _torch_with_cuda()
    from hsk.ml.torch import rbf_kernel_matmul, rbf_kernel_solve, spd_solve
    if cuda.device_count() < 2 or torch.cuda.device_count() < 2:
        pytest.skip("needs two GPUs")
    gen = torch.Generator().manual_seed(2)
    X0, Xb0, b0 = (torch.randn(n, k, dtype=torch.float64, generator=gen) for n, k in ((60, 3), (60, 3), (60, 2)))

    def run(device):
        X, Xb, b, mu, g = leaves = [t.clone().to(device).requires_grad_()
                                    for t in (X0, Xb0, b0, *torch.tensor([0.1, 0.3], dtype=torch.float64))]
        x, info = rbf_kernel_solve(X, b, mu, gamma=g, rank=10, return_info=True)
        outs = [x, rbf_kernel_solve(X, b, mu, gamma=g, rank=0),
                rbf_kernel_solve(X, b, mu, gamma=g, factors=info.factors, x0=0.5 * x, Z=x),
                rbf_kernel_matmul(X, b, gamma=g), rbf_kernel_matmul(X, b, Xb, gamma=g),
                spd_solve(lambda V, X, g: rbf_kernel_matmul(X, V, gamma=g), b, mu=mu, params=(X, g), rank=10)]
        outs.append(rbf_kernel_matmul(X.float(), b.float(), gamma=g.float()))
        grads = [torch.autograd.grad(y.double().square().sum(), leaves, allow_unused=True, retain_graph=True) for y in outs]
        found = [t for t in (*outs, *info.factors, *sum(grads, ())) if t is not None]
        assert all(t.device == torch.device(device) for t in found)
        return [[t.detach().cpu() for t in (y, *g) if t is not None] for y, g in zip(outs, grads)]

    before = torch.cuda.current_device()
    try:
        for current, other in ((0, 1), (1, 0)):
            torch.cuda.set_device(current)
            got, want = run(f"cuda:{other}"), run(f"cuda:{current}")
            assert torch.cuda.current_device() == current
            for one, two in zip(got, want):
                rel = 1e-4 if one[0].dtype == torch.float32 else 1e-6
                assert len(one) == len(two)
                for a, b in zip(one, two):
                    torch.testing.assert_close(a, b, rtol=rel, atol=rel * float(b.abs().max()))
    finally:
        torch.cuda.set_device(before)


def test_torch_solve_failure_raises_on_cuda():
    torch = _torch_with_cuda()
    from hsk.ml.torch import SpdSolveError, rbf_kernel_solve
    X = torch.randn(50, 2, dtype=torch.float64, device="cuda")
    with pytest.raises(SpdSolveError, match="MAX_ITERS"):
        rbf_kernel_solve(X, X[:, 0], 1e-6, rank=0, max_iters=2)
