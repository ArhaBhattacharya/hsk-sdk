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
    assert r.status == ny.PcgStatus.CONVERGED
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
    assert rb.status == ny.PcgStatus.CONVERGED
    assert rb.col_status == (
        ny.PcgStatus.CONVERGED,
        ny.PcgStatus.CONVERGED,
        ny.PcgStatus.ZERO_RHS,
        ny.PcgStatus.CONVERGED,
    )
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
    assert r.status == ny.PcgStatus.ZERO_RHS
    assert r.col_status == (ny.PcgStatus.ZERO_RHS, ny.PcgStatus.ZERO_RHS)
    np.testing.assert_array_equal(r.alpha, 0.0)


def test_f5_pcg_status_all_variants(cpu_backend):
    """F5: verify CONVERGED, MAX_ITERS, ZERO_RHS, and BREAKDOWN on both native and numpy."""
    X = _data(80, 4, 91)
    b = np.random.default_rng(5).standard_normal(80)

    # 1. CONVERGED
    r_ok = ny.nystrom_pcg_solve(X, b, 1e-1, tol=1e-10, max_iters=200)
    assert r_ok.status == ny.PcgStatus.CONVERGED

    # 2. MAX_ITERS
    r_max = ny.nystrom_pcg_solve(X, b, 1e-4, tol=1e-14, max_iters=1)
    assert r_max.status == ny.PcgStatus.MAX_ITERS
    assert r_max.iters == 1

    # 3. ZERO_RHS
    r_zero = ny.nystrom_pcg_solve(X, np.zeros(80), 1.0)
    assert r_zero.status == ny.PcgStatus.ZERO_RHS
    assert r_zero.iters == 0

    # 4. BREAKDOWN (zero operator K + 0*I -> p^T A p == 0)
    X_zero = np.zeros((30, 3), dtype=np.float64)
    b_nz = np.ones(30, dtype=np.float64)
    r_brk = ny.nystrom_pcg_solve(X_zero, b_nz, 0.0, kernel="linear", tol=1e-10, max_iters=10)
    assert r_brk.status == ny.PcgStatus.BREAKDOWN

    # 5. Batched precedence: BREAKDOWN + ZERO_RHS -> aggregate BREAKDOWN
    B_mix = np.column_stack([b_nz, np.zeros(30)])
    rb_brk = ny.nystrom_pcg_solve_batched(X_zero, B_mix, 0.0, kernel="linear", tol=1e-10, max_iters=10)
    assert rb_brk.status == ny.PcgStatus.BREAKDOWN
    assert rb_brk.col_status == (ny.PcgStatus.BREAKDOWN, ny.PcgStatus.ZERO_RHS)

    # 6. Batched MAX_ITERS + ZERO_RHS -> aggregate MAX_ITERS
    B_max = np.column_stack([b, np.zeros(80)])
    rb_max = ny.nystrom_pcg_solve_batched(X, B_max, 1e-4, tol=1e-14, max_iters=1)
    assert rb_max.status == ny.PcgStatus.MAX_ITERS
    assert rb_max.col_status == (ny.PcgStatus.MAX_ITERS, ny.PcgStatus.ZERO_RHS)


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
                 "implicit_kernel_predict", "implicit_kernel_matmul", "NystromFactors",
                 "PcgStatus", "set_num_threads", "get_num_threads", "HEADER_BYTES_V1"):
        assert hasattr(hsk, name)
        assert name in hsk.__all__
    assert hsk.implicit_nystrom_fit is ny.implicit_nystrom_fit
    assert hsk.PcgStatus is ny.PcgStatus
    assert hsk.HEADER_BYTES_V1 == 88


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


@pytest.fixture(params=["numpy", "native"])
def cpu_backend(request, monkeypatch):
    """Exercise both implementations explicitly, even with HSK_BACKEND=numpy."""
    import importlib
    mod = None
    if request.param == "native":
        for name in ("hsk.hsk_native", "hsk_native"):
            try:
                mod = importlib.import_module(name)
                break
            except ImportError:
                pass
        if mod is None:
            pytest.skip("hsk_native not built")
    monkeypatch.setattr(engine, "_native", mod)
    return request.param


@pytest.mark.parametrize("scale", [2.0**-73, 1e200])
def test_cosine_scale_invariant_rows_and_pcg(cpu_backend, scale):
    X = _data(1024, 16, 81)
    X /= np.linalg.norm(X, axis=1)[:, None]
    Xs = X * scale
    K = ny.implicit_kernel_matmul(Xs, np.eye(1024), kernel="cosine")
    np.testing.assert_allclose(np.diag(K), 1.0, rtol=0, atol=1e-13)
    np.testing.assert_allclose(K, X @ X.T, rtol=0, atol=1e-13)
    b = X @ np.arange(1.0, 17.0)
    f = ny.implicit_nystrom_fit(Xs, kernel="cosine", rank=24, seed=7)
    r = ny.nystrom_pcg_solve(Xs, b, 0.1, kernel="cosine", factors=f, tol=1e-12)
    assert r.iters > 0 and r.rel_residual < 1e-10
    assert np.linalg.norm(K @ r.alpha + 0.1 * r.alpha - b) / np.linalg.norm(b) < 1e-10


def test_cosine_zero_and_mixed_scale_rows(cpu_backend):
    X = np.array([[0., 0.], [1e-300, -1e-300], [1e200, 1e200]])
    expected = np.diag([0., 1., 1.])
    np.testing.assert_allclose(ny.implicit_kernel_matmul(X, np.eye(3), kernel="cosine"),
                               expected, atol=1e-13, rtol=0)
    # Force the Gram fallback too (d * (m+n) >= m*n).
    np.testing.assert_allclose(ny.implicit_kernel_matmul(X, np.eye(3), X.copy(), kernel="cosine"),
                               expected, atol=1e-13, rtol=0)


@pytest.mark.parametrize("kernel", ["linear", "cosine"])
def test_rank_deficient_zero_regularization(cpu_backend, kernel):
    rng = np.random.default_rng(82)
    Z = rng.standard_normal((512, 2))
    X = np.column_stack((Z, Z @ np.array([[1., 2.], [-1., 3.]])))
    A = X if kernel == "linear" else X / np.linalg.norm(X, axis=1)[:, None]
    f = ny.implicit_nystrom_fit(X, kernel=kernel, rank=64, oversample=8, seed=3)
    b = A @ rng.standard_normal(4)
    r = ny.nystrom_pcg_solve(X, b, 0., kernel=kernel, factors=f, tol=1e-12)
    assert r.iters > 0 and np.linalg.norm(r.alpha) > 0
    assert r.rel_residual < 1e-10
    assert np.linalg.norm(A @ (A.T @ r.alpha) - b) / np.linalg.norm(b) < 1e-10

    active = f.Lambda > 1e-10 * f.Lambda.max()
    assert active.sum() == 2
    b_active = f.U[:, active] @ np.array([0.3, -0.7])
    B = np.column_stack((b, b_active))
    # Fitted U has O(shift_eps) error outside range(A); do not chase it at lam=0.
    rb = ny.nystrom_pcg_solve_batched(X, B, 0., kernel=kernel, factors=f,
                                     tol=1e-10, max_iters=8)
    diagnostic = (f"active range RHS: iters={rb.iters}, rel_residual={rb.rel_residual}, "
                  f"active_count={active.sum()}, Lambda top-5={f.Lambda[:5]!r}, "
                  f"col_iters={rb.col_iters}, col_rel_residual={rb.col_rel_residual}, kernel={kernel}")
    assert (rb.col_iters > 0).all() and (rb.col_rel_residual <= 1e-10).all(), diagnostic
    true_rel = np.linalg.norm(A @ (A.T @ rb.alpha) - B, axis=0) / np.linalg.norm(B, axis=0)
    assert (true_rel <= 1e-10).all(), f"{diagnostic}, true_rel_residual={true_rel}"
    inconsistent = f.U @ np.ones(f.Lambda.size)
    ri = ny.nystrom_pcg_solve(X, inconsistent, 0., kernel=kernel, factors=f,
                             tol=1e-10, max_iters=8)
    assert ri.iters > 0 and np.linalg.norm(ri.alpha) > 0
    assert ri.rel_residual > 1e-10
    assert np.linalg.norm(A @ (A.T @ ri.alpha) - inconsistent) / np.linalg.norm(inconsistent) > 1e-10


@pytest.mark.parametrize("scale", [1e-100, 1., 1e100])
@pytest.mark.parametrize("noise_ratio", [0., 1e-15, 1e-13])
@pytest.mark.parametrize("lam_ratio", [0., 1e-15, 1e-3])
def test_preconditioner_ignores_roundoff_spectrum(cpu_backend, scale, noise_ratio, lam_ratio):
    # Exact factors isolate active filtering from randomized-fit range errors.
    # Noise at 1e-13 is above the unsafe-preconditioner fallback threshold, while
    # noise at 1e-15 previously caused fallback to slower, unpreconditioned CG.
    U, _ = np.linalg.qr(np.random.default_rng(83).standard_normal((64, 8)))
    eigenvalues = np.array([16., 4.]) * scale
    X = U[:, :2] * np.sqrt(eigenvalues)
    L = np.r_[eigenvalues, np.full(6, noise_ratio * eigenvalues.max())]
    f = ny.NystromFactors(U, L, 0.)
    lam = lam_ratio * eigenvalues.max()
    c = np.array([0.3, -0.7])
    b = U[:, :2] @ c
    r = ny.nystrom_pcg_solve(X, b, lam, kernel="linear", factors=f, tol=1e-12, max_iters=8)
    diagnostic = (f"active range RHS: iters={r.iters}, rel_residual={r.rel_residual}, "
                  f"active_count={(L > 1e-10 * L.max()).sum()}, Lambda top-5={L[:5]!r}, "
                  f"lam={lam}, scale={scale}")
    assert r.iters == 1 and r.rel_residual <= 1e-12, diagnostic
    true_rel = np.linalg.norm(X @ (X.T @ r.alpha) + lam * r.alpha - b) / np.linalg.norm(b)
    assert true_rel <= 1e-12, f"{diagnostic}, true_rel_residual={true_rel}"
    np.testing.assert_allclose(r.alpha, U[:, :2] @ (c / (eigenvalues + lam)),
                               rtol=1e-10, atol=1e-12 * np.abs(r.alpha).max())


@pytest.mark.parametrize("operation", ["fit", "matmul", "predict", "pcg"])
def test_rbf_squared_norm_overflow_explicit(cpu_backend, operation):
    X = np.where(_data(256, 4, 83) > 0, 1e160, -1e160)
    with pytest.raises(ValueError, match="squared row norms"):
        if operation == "fit":
            ny.implicit_nystrom_fit(X)
        elif operation == "matmul":
            ny.implicit_kernel_matmul(X, np.ones(256))
        elif operation == "predict":
            ny.implicit_kernel_predict(X[:3], X, np.ones(256))
        else:
            ny.nystrom_pcg_solve(X, np.ones(256), 1.)


@pytest.mark.parametrize("power_iters", [0, 1])
def test_linear_sketch_overflow_explicit(cpu_backend, power_iters):
    with np.errstate(over="ignore", invalid="ignore"):
        with pytest.raises(ValueError, match="sketch overflowed / non-finite"):
            ny.implicit_nystrom_fit(np.full((16, 4), 1e160), kernel="linear",
                                    rank=4, power_iters=power_iters)


@pytest.mark.parametrize("bad", [-1., np.nan, np.inf])
def test_invalid_factor_spectrum(cpu_backend, bad):
    X = _data(20, 3, 84)
    f = ny.NystromFactors(np.eye(20)[:, :2], np.array([2., bad]), 0.)
    with pytest.raises(ValueError):
        ny.nystrom_pcg_solve(X, np.ones(20), 1., factors=f)
    if cpu_backend == "native":
        with pytest.raises(ValueError):
            ny._native().nystrom_pcg(X, "rbf", 0.05, 1., np.ones((20, 1)), f.U, f.Lambda)


def test_empty_factor_shape_and_identity(cpu_backend):
    X = _data(20, 3, 85)
    f = ny.NystromFactors(np.empty((19, 0)), np.empty(0), 0.)
    with pytest.raises(ValueError):
        ny.nystrom_pcg_solve(X, np.ones(20), 1., factors=f)
    if cpu_backend == "native":
        with pytest.raises(ValueError):
            ny._native().nystrom_pcg(X, "rbf", 0.05, 1., np.ones((20, 1)), f.U, f.Lambda)
    for U, L in [(np.empty((20, 0)), np.empty(0)), (np.eye(20)[:, :2], np.zeros(2))]:
        f = ny.NystromFactors(U, L, 0.)
        r = ny.nystrom_pcg_solve(X, np.ones(20), 0., factors=f, tol=1e-10, max_iters=300)
        assert r.iters > 0 and r.rel_residual < 1e-10


def test_factor_order_invariance_and_strided_views(cpu_backend):
    X = _data(64, 6, 86)
    L, U = np.linalg.eigh(X @ X.T)
    L = np.maximum(L, 0.)
    b = np.random.default_rng(2).standard_normal(64)
    results = []
    for u, l in [(U, L), (U[:, ::-1], L[::-1]), (np.asfortranarray(U), L)]:
        # C order, F order, and negative strides all reach the non-owning native view.
        r = ny.nystrom_pcg_solve(X, b, 0.5, kernel="linear",
                                 factors=ny.NystromFactors(u, l, 0.), tol=1e-11)
        assert r.rel_residual < 1e-10
        results.append(r)
    for r in results[1:]:
        assert r.iters == results[0].iters
        np.testing.assert_allclose(r.alpha, results[0].alpha, atol=1e-12, rtol=0)


def test_thread_controls_and_determinism(cpu_backend):
    assert hsk.set_num_threads is ny.set_num_threads
    assert hsk.get_num_threads is ny.get_num_threads
    old = ny.get_num_threads()
    try:
        with pytest.raises(ValueError):
            ny.set_num_threads(0)
        X = _data(1100, 9, 87)
        Om = np.random.default_rng(9).standard_normal((1100, 3))
        outputs, fits = [], []
        for count in (1, 4):
            ny.set_num_threads(count)
            assert ny.get_num_threads() == (count if cpu_backend == "native" else 1)
            a = ny.implicit_kernel_matmul(X, Om, gamma=0.2)
            b = ny.implicit_kernel_matmul(X, Om, gamma=0.2)
            np.testing.assert_array_equal(a, b)
            outputs.append(a)
            f = ny.implicit_nystrom_fit(X, rank=12, seed=4, gamma=0.2)
            g = ny.implicit_nystrom_fit(X, rank=12, seed=4, gamma=0.2)
            np.testing.assert_array_equal(f.U, g.U)
            np.testing.assert_array_equal(f.Lambda, g.Lambda)
            fits.append((f.U * f.Lambda) @ f.U.T)
        np.testing.assert_allclose(outputs[0], outputs[1], atol=1e-12, rtol=0)
        assert np.linalg.norm(fits[0] - fits[1]) / np.linalg.norm(fits[0]) < 1e-12
    finally:
        ny.set_num_threads(old)


@pytest.mark.parametrize("kernel", ["linear", "cosine", "rbf"])
def test_native_numpy_factor_subspace_parity(kernel, monkeypatch):
    import importlib
    try:
        native = importlib.import_module("hsk_native")
    except ImportError:
        native = pytest.importorskip("hsk.hsk_native")
    X = _data(100, 5, 88)
    fits = []
    for mod in (native, None):
        monkeypatch.setattr(engine, "_native", mod)
        fits.append(ny.implicit_nystrom_fit(X, kernel=kernel, rank=5 if kernel != "rbf" else 20,
                                           gamma=0.3, seed=4))
    a, b = fits
    Ka, Kb = (a.U * a.Lambda) @ a.U.T, (b.U * b.Lambda) @ b.U.T
    assert np.linalg.norm(Ka - Kb) / np.linalg.norm(Ka) < 1e-10
    assert np.linalg.norm(a.U @ a.U.T - b.U @ b.U.T) < 1e-9


def test_native_rbf_performance():
    """Opt-in host timing; run with HSK_RUN_PERF=1 and pytest -s."""
    import os
    import time
    if os.environ.get("HSK_RUN_PERF") != "1":
        pytest.skip("set HSK_RUN_PERF=1 to run the 5000 x 1024 host benchmark")
    native = ny._native()
    if native is None:
        pytest.skip("benchmark requires native backend")
    X = _data(5000, 1024, 89)
    gamma = 1. / 1024
    Om = _orth_for_benchmark(5000, 80)
    # This intentionally materializes the naive full distance and kernel matrices.
    def baseline():
        norms = np.einsum("ij,ij->i", X, X)
        D2 = np.maximum(0., norms[:, None] + norms[None, :] - 2 * (X @ X.T))
        K = np.exp(-gamma * D2)
        return K @ Om
    baseline()  # warm BLAS
    t0 = time.perf_counter()
    baseline()
    naive = time.perf_counter() - t0
    print(f"\nnaive NumPy K + Y: {naive:.6f} s; native threads={ny.get_num_threads()}")
    times = []
    for tile in (256, 512, 1024, 2048):
        samples = []
        for _ in range(3):
            t0 = time.perf_counter()
            ny.implicit_nystrom_fit(X, gamma=gamma, rank=64, k_tile=tile)
            samples.append(time.perf_counter() - t0)
        elapsed = min(samples)
        times.append(elapsed)
        print(f"k_tile={tile}: {elapsed:.6f} s; speedup={naive / elapsed:.3f}x")
    assert times[-1] <= 1.5 * min(times[1:3]), "large k_tile cliff"
    # Wall-clock performance is reported rather than made a portable correctness gate.


def _orth_for_benchmark(n, l):
    return np.linalg.qr(engine.fill_gaussian_splitmix64(n * l, 42).reshape((n, l), order="F"))[0]
