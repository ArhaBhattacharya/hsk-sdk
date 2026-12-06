"""Track 1.6: implicit-kernel Nystrom + Nystrom-PCG (runs on both native and numpy backends)."""
from __future__ import annotations

import numpy as np
import pytest

import hsk
from hsk import engine
from hsk import nystrom as ny


def _dense_kernel(X, Y, kernel, gamma):
    G = X @ Y.T
    if kernel == "linear":
        return G
    nx = np.einsum("ij,ij->i", X, X)
    nyv = np.einsum("ij,ij->i", Y, Y)
    if kernel == "rbf":
        return np.exp(-gamma * np.maximum(0.0, nx[:, None] + nyv[None, :] - 2.0 * G))
    return G / np.sqrt(nx[:, None] * nyv[None, :])


def _data(n=300, d=6, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, d))


@pytest.mark.parametrize("kernel", ["rbf", "linear", "cosine"])
@pytest.mark.parametrize("k_tile", [1024, 37])
def test_implicit_kernel_matmul_matches_dense(kernel, k_tile):
    X = _data(211, 5, 1)
    Z = _data(97, 5, 2)
    Om = np.random.default_rng(3).standard_normal((211, 4))
    K = _dense_kernel(X, X, kernel, 0.3)
    # symmetric half-work path
    Y = ny.implicit_kernel_matmul(X, Om, kernel=kernel, gamma=0.3, k_tile=k_tile)
    np.testing.assert_allclose(Y, K @ Om, rtol=1e-11, atol=1e-11)
    # general path
    Yz = ny.implicit_kernel_matmul(Z, Om, X, kernel=kernel, gamma=0.3, k_tile=k_tile)
    np.testing.assert_allclose(Yz, _dense_kernel(Z, X, kernel, 0.3) @ Om, rtol=1e-11, atol=1e-11)
    # 1-D Omega
    y1 = ny.implicit_kernel_matmul(X, Om[:, 0], kernel=kernel, gamma=0.3, k_tile=k_tile)
    assert y1.shape == (211,)
    np.testing.assert_allclose(y1, K @ Om[:, 0], rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("kernel,gamma", [("rbf", 0.2), ("linear", 0.0), ("cosine", 0.0)])
def test_nystrom_fit_low_rank_kernel_accuracy(kernel, gamma):
    X = _data(240, 4, 5)
    K = _dense_kernel(X, X, kernel, gamma)
    f = ny.implicit_nystrom_fit(X, kernel=kernel, gamma=gamma, rank=40, oversample=10,
                                power_iters=1, seed=11, k_tile=64)
    assert f.U.shape == (240, 40) and f.Lambda.shape == (40,)
    assert np.all(f.Lambda >= 0.0) and np.all(np.diff(f.Lambda) <= 1e-10 * max(1.0, f.Lambda[0]))
    np.testing.assert_allclose(f.U.T @ f.U, np.eye(40), atol=1e-10)
    K_hat = (f.U * f.Lambda) @ f.U.T
    ev = np.linalg.eigvalsh(K)[::-1]
    opt = np.sqrt(np.sum(ev[40:] ** 2))  # best rank-40 Frobenius error
    err = np.linalg.norm(K - K_hat)
    assert err <= 5.0 * opt + 1e-8 * np.linalg.norm(K)
    assert f.shift_used > 0.0


def test_nystrom_fit_linear_exact_low_rank():
    # Linear kernel with d=3 features has rank 3: Nystrom must be (numerically) exact.
    X = _data(150, 3, 7)
    f = ny.implicit_nystrom_fit(X, kernel="linear", rank=3, oversample=5, seed=1)
    K = X @ X.T
    np.testing.assert_allclose((f.U * f.Lambda) @ f.U.T, K, atol=1e-7 * np.linalg.norm(K))


def test_nystrom_fit_deterministic_and_seed_sensitive():
    X = _data(120, 4, 9)
    a = ny.implicit_nystrom_fit(X, rank=10, seed=5)
    b = ny.implicit_nystrom_fit(X, rank=10, seed=5)
    np.testing.assert_array_equal(a.U, b.U)
    np.testing.assert_array_equal(a.Lambda, b.Lambda)
    c = ny.implicit_nystrom_fit(X, rank=10, seed=6)
    assert not np.array_equal(a.U, c.U)


def test_nystrom_rank_clamped_to_n():
    X = _data(12, 3, 1)
    f = ny.implicit_nystrom_fit(X, rank=50, oversample=10, kernel="rbf", gamma=0.5)
    assert f.U.shape == (12, 12) and f.Lambda.shape == (12,)


@pytest.mark.parametrize("kernel,gamma", [("rbf", 0.2), ("linear", 0.0), ("cosine", 0.0)])
def test_pcg_single_rhs_converges(kernel, gamma):
    X = _data(260, 5, 13)
    K = _dense_kernel(X, X, kernel, gamma)
    lam = 1e-2
    b = np.random.default_rng(1).standard_normal(260)
    f = ny.implicit_nystrom_fit(X, kernel=kernel, gamma=gamma, rank=60, seed=3)
    r = ny.nystrom_pcg_solve(X, b, lam, kernel=kernel, gamma=gamma, factors=f, tol=1e-10, max_iters=300)
    exact = np.linalg.solve(K + lam * np.eye(260), b)
    assert r.rel_residual <= 1e-10
    np.testing.assert_allclose(r.alpha, exact, rtol=1e-6, atol=1e-6 * np.abs(exact).max())
    # preconditioning must help vs plain CG
    plain = ny.nystrom_pcg_solve(X, b, lam, kernel=kernel, gamma=gamma, tol=1e-10, max_iters=300)
    assert r.iters <= plain.iters


def test_pcg_batched_matches_single_and_masks_columns():
    X = _data(200, 4, 17)
    lam = 5e-2
    rng = np.random.default_rng(2)
    B = rng.standard_normal((200, 4))
    B[:, 2] = 0.0                       # zero column must stay inactive (alpha == 0)
    B[:, 3] = 1e-200 * B[:, 3]          # extreme scale column: scale-invariant guards
    f = ny.implicit_nystrom_fit(X, rank=40, seed=1)
    rb = ny.nystrom_pcg_solve_batched(X, B, lam, factors=f, tol=1e-10, max_iters=400)
    assert rb.alpha.shape == (200, 4)
    np.testing.assert_array_equal(rb.alpha[:, 2], 0.0)
    assert rb.col_iters[2] == 0 and rb.col_rel_residual[2] == 0.0
    K = _dense_kernel(X, X, "rbf", 0.05)
    exact = np.linalg.solve(K + lam * np.eye(200), B)
    for j in (0, 1, 3):
        assert rb.col_rel_residual[j] <= 1e-10
        scale = np.abs(exact[:, j]).max()
        np.testing.assert_allclose(rb.alpha[:, j], exact[:, j], rtol=1e-6, atol=1e-6 * scale)
    s0 = ny.nystrom_pcg_solve(X, B[:, 0], lam, factors=f, tol=1e-10, max_iters=400)
    np.testing.assert_allclose(rb.alpha[:, 0], s0.alpha, rtol=1e-9, atol=1e-9)
    assert rb.rel_residual == pytest.approx(float(np.max(rb.col_rel_residual)))


def test_pcg_all_zero_rhs():
    X = _data(30, 2, 1)
    r = ny.nystrom_pcg_solve_batched(X, np.zeros((30, 2)), 1.0)
    assert r.iters == 0 and r.rel_residual == 0.0
    np.testing.assert_array_equal(r.alpha, 0.0)


@pytest.mark.parametrize("scale", [1e-150, 1e150])
def test_pcg_extreme_feature_scale_linear(scale):
    X = _data(80, 3, 4)
    Xs = X * np.sqrt(scale)  # linear kernel scales by `scale`
    b = np.ones(80)
    lam = 1e-3 * scale
    r = ny.nystrom_pcg_solve(Xs, b, lam, kernel="linear", tol=1e-10, max_iters=200)
    assert np.isfinite(r.alpha).all()
    K = Xs @ Xs.T
    res = np.linalg.norm(K @ r.alpha + lam * r.alpha - b) / np.linalg.norm(b)
    assert res <= 1e-8


def test_kernel_predict_subspace_strict_and_exact():
    Xtr = _data(90, 4, 21)
    Xte = _data(17, 4, 22)
    alpha = np.random.default_rng(0).standard_normal((90, 3))
    Y = ny.implicit_kernel_predict(Xte, Xtr, alpha, kernel="rbf", gamma=0.4, k_tile=16)
    np.testing.assert_allclose(Y, _dense_kernel(Xte, Xtr, "rbf", 0.4) @ alpha, rtol=1e-12, atol=1e-12)
    y1 = ny.implicit_kernel_predict(Xte, Xtr, alpha[:, 0], kernel="rbf", gamma=0.4)
    assert y1.shape == (17,)
    with pytest.raises(ValueError):
        ny.implicit_kernel_predict(Xte, Xtr, alpha[:89], kernel="rbf", gamma=0.4)
    with pytest.raises(ValueError):
        ny.implicit_kernel_predict(Xte[:, :3], Xtr, alpha)


def test_end_to_end_krr_train_fit():
    # Kernel ridge regression with Nystrom-PCG reproduces training targets for small lam.
    X = _data(150, 2, 30)
    y = np.sin(X[:, 0]) + 0.5 * np.cos(X[:, 1])
    f = ny.implicit_nystrom_fit(X, kernel="rbf", gamma=0.5, rank=50, seed=2)
    r = ny.nystrom_pcg_solve(X, y, 1e-6, kernel="rbf", gamma=0.5, factors=f, tol=1e-12, max_iters=1000)
    yhat = ny.implicit_kernel_predict(X, X, r.alpha, kernel="rbf", gamma=0.5)
    assert np.linalg.norm(yhat - y) / np.linalg.norm(y) < 1e-4


def test_invalid_inputs():
    X = _data(20, 3, 1)
    with pytest.raises(ValueError):
        ny.implicit_nystrom_fit(X, kernel="poly")
    with pytest.raises(ValueError):
        ny.implicit_nystrom_fit(X, rank=0)
    with pytest.raises(ValueError):
        ny.implicit_nystrom_fit(X, oversample=-1)
    with pytest.raises(ValueError):
        ny.implicit_nystrom_fit(X, gamma=float("nan"))
    with pytest.raises(ValueError):
        ny.implicit_nystrom_fit(X, kernel="rbf", gamma=-1.0)
    with pytest.raises(ValueError):
        ny.implicit_nystrom_fit(X, shift_eps=-1.0)
    with pytest.raises(ValueError):
        ny.implicit_nystrom_fit(X, seed=-1)
    bad = X.copy()
    bad[3, 1] = np.inf
    with pytest.raises(ValueError):
        ny.implicit_nystrom_fit(bad)
    with pytest.raises(ValueError):
        ny.implicit_nystrom_fit(np.zeros((0, 3)))
    with pytest.raises(ValueError):
        ny.implicit_nystrom_fit(np.zeros(5))
    with pytest.raises(ValueError):
        ny.implicit_kernel_matmul(X, np.ones((20, 2)), k_tile=0)
    with pytest.raises(ValueError):
        ny.implicit_kernel_matmul(X, np.ones((19, 2)))
    b = np.ones(20)
    with pytest.raises(ValueError):
        ny.nystrom_pcg_solve(X, b, -1.0)
    with pytest.raises(ValueError):
        ny.nystrom_pcg_solve(X, b, float("inf"))
    with pytest.raises(ValueError):
        ny.nystrom_pcg_solve(X, np.ones(19), 1.0)
    with pytest.raises(ValueError):
        ny.nystrom_pcg_solve(X, b, 1.0, tol=-1.0)
    with pytest.raises(ValueError):
        ny.nystrom_pcg_solve(X, b, 1.0, max_iters=-1)
    with pytest.raises(ValueError):
        ny.nystrom_pcg_solve(X, np.full(20, np.nan), 1.0)
    with pytest.raises(ValueError):
        ny.nystrom_pcg_solve(X, np.ones((20, 2)), 1.0)
    f = ny.implicit_nystrom_fit(_data(25, 3, 2), rank=5)
    with pytest.raises(ValueError):
        ny.nystrom_pcg_solve(X, b, 1.0, factors=f)
    with pytest.raises(ValueError):
        ny.nystrom_pcg_solve_batched(X, np.ones((20, 0)), 1.0)


def test_public_reexports():
    for name in ("implicit_nystrom_fit", "nystrom_pcg_solve", "nystrom_pcg_solve_batched",
                 "implicit_kernel_predict", "implicit_kernel_matmul", "NystromFactors"):
        assert hasattr(hsk, name)
        assert name in hsk.__all__
    assert hsk.implicit_nystrom_fit is ny.implicit_nystrom_fit


def _cuda_available() -> bool:
    try:
        engine._get_cuda_module()
        return True
    except RuntimeError:
        return False


@pytest.mark.skipif(_cuda_available(), reason="hsk_cuda is installed; fallback guard not applicable")
def test_cuda_device_guard_when_unavailable():
    X = _data(10, 2, 0)
    with pytest.raises(RuntimeError, match="hsk_cuda"):
        ny.implicit_nystrom_fit(X, device="cuda")
    with pytest.raises(RuntimeError, match="hsk_cuda"):
        ny.nystrom_pcg_solve(X, np.ones(10), 1.0, device="cuda")
    with pytest.raises(RuntimeError, match="hsk_cuda"):
        ny.nystrom_pcg_solve_batched(X, np.ones((10, 2)), 1.0, device="cuda")
    with pytest.raises(RuntimeError, match="hsk_cuda"):
        ny.implicit_kernel_predict(X, X, np.ones(10), device="cuda")
    with pytest.raises(RuntimeError, match="hsk_cuda"):
        hsk.StreamingSketch(10, 8, 2, device="cuda")
    with pytest.raises(RuntimeError, match="hsk_cuda"):
        hsk.rsvd_certified(np.ones((10, 8)), 2, device="cuda")
    with pytest.raises(ValueError):
        ny.implicit_nystrom_fit(X, device="tpu")


@pytest.mark.skipif(not _cuda_available(), reason="hsk_cuda not installed")
def test_cuda_cpu_nystrom_parity():
    X = _data(300, 5, 8)
    fc = ny.implicit_nystrom_fit(X, rank=30, seed=3)
    fg = ny.implicit_nystrom_fit(X, rank=30, seed=3, device="cuda")
    np.testing.assert_allclose(fg.Lambda, fc.Lambda, rtol=1e-8, atol=1e-10 * fc.Lambda[0])
    b = np.random.default_rng(0).standard_normal(300)
    rc = ny.nystrom_pcg_solve(X, b, 1e-2, factors=fc, tol=1e-10)
    rg = ny.nystrom_pcg_solve(X, b, 1e-2, factors=fc, tol=1e-10, device="cuda")
    np.testing.assert_allclose(rg.alpha, rc.alpha, rtol=1e-7, atol=1e-9)
