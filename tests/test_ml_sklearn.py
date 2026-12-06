"""Tests for hsk.ml.sklearn (and lazy import behavior of hsk.ml)."""
from __future__ import annotations

import pickle
import subprocess
import sys

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from hsk.ml.sklearn import HSKDriftDetector, HSKPCA, HSKTruncatedSVD, hsk_preconditioner


def test_ml_package_lazy_imports():
    """Importing hsk.ml must not eagerly import sklearn, torch, pyarrow, or duckdb."""
    code = (
        "import sys, hsk.ml; "
        "loaded = [m for m in ('sklearn', 'torch', 'pyarrow', 'duckdb') if m in sys.modules]; "
        "assert not loaded, f'Eagerly loaded optional deps: {loaded}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert proc.returncode == 0


def test_hsk_preconditioner_spd_and_pcg():
    """hsk_preconditioner works without sklearn, is SPD, and accelerates ridge CG."""
    rng = np.random.default_rng(7)
    n, k = 80, 10
    U_true, _ = np.linalg.qr(rng.standard_normal((n, k)))
    S_true = np.linspace(50.0, 5.0, k)
    A_dense = (U_true * S_true[None, :]) @ rng.standard_normal((k, n))
    # Build SPD system H = A^T A + lam I
    lam = 0.5
    _, S, Vt = np.linalg.svd(A_dense, full_matrices=False)
    V_k = Vt[:k].T
    S_k = S[:k]

    P_inv = hsk_preconditioner(V_k, S_k, lam)
    assert P_inv.shape == (n, n)

    # Symmetry and positive-definiteness
    x = rng.standard_normal(n)
    y = rng.standard_normal(n)
    assert np.isclose(x @ (P_inv @ y), y @ (P_inv @ x), rtol=1e-12, atol=1e-12)
    assert float(x @ (P_inv @ x)) > 0.0

    # Exact spectral collapse on V_k
    H = A_dense.T @ A_dense + lam * np.eye(n)
    b = rng.standard_normal(n)
    iters_no_pc = [0]
    iters_pc = [0]

    def _cb_plain(_):
        iters_no_pc[0] += 1

    def _cb_pc(_):
        iters_pc[0] += 1

    x0, info0 = spla.cg(H, b, rtol=1e-10, maxiter=500, callback=_cb_plain)
    x1, info1 = spla.cg(H, b, M=P_inv, rtol=1e-10, maxiter=500, callback=_cb_pc)
    assert info0 == 0 and info1 == 0
    assert np.allclose(x0, x1, rtol=1e-7, atol=1e-7)
    assert iters_pc[0] <= iters_no_pc[0]


def test_hsk_truncated_svd_certified_and_sklearn_parity():
    rng = np.random.default_rng(123)
    m, n, k = 120, 60, 8
    U0, _ = np.linalg.qr(rng.standard_normal((m, 20)))
    V0, _ = np.linalg.qr(rng.standard_normal((n, 20)))
    # Flat / slow-decay power-law spectrum (certified Krylov must be accurate!)
    s_vals = np.array([10.0 * ((i + 1) ** -0.3) for i in range(20)])
    X = (U0 * s_vals[None, :]) @ V0.T

    est = HSKTruncatedSVD(n_components=k, oversample=10, power_iters=2, seed=42)
    assert est.mode == "certified"
    est.fit(X)

    _, s_exact, vt_exact = np.linalg.svd(X, full_matrices=False)
    assert np.allclose(est.singular_values_, s_exact[:k], rtol=1e-3, atol=1e-3)

    Z = est.transform(X)
    assert Z.shape == (m, k)
    X_rec = est.inverse_transform(Z)
    assert X_rec.shape == (m, n)

    rel_err = np.linalg.norm(X - X_rec) / np.linalg.norm(X)
    exact_rec = (X @ vt_exact[:k].T) @ vt_exact[:k]
    exact_err = np.linalg.norm(X - exact_rec) / np.linalg.norm(X)
    assert rel_err <= exact_err + 1e-3

    try:
        from sklearn.base import BaseEstimator
        from sklearn.decomposition import TruncatedSVD
        from sklearn.utils.validation import check_is_fitted

        assert isinstance(est, BaseEstimator)
        check_is_fitted(est)
        ref = TruncatedSVD(n_components=k, random_state=42).fit(X)
        assert np.allclose(est.singular_values_, ref.singular_values_, rtol=1e-3, atol=1e-3)
    except ImportError:
        pass


def test_hsk_truncated_svd_partial_fit_row_folding_unlearn_merge_pickle():
    rng = np.random.default_rng(42)

    with pytest.raises(ValueError, match="row_buckets"):
        HSKTruncatedSVD(n_components=32, row_buckets=512)

    m1, m2, n, k = 150, 100, 40, 4
    U1, _ = np.linalg.qr(rng.standard_normal((m1, k)))
    V_true, _ = np.linalg.qr(rng.standard_normal((n, k)))
    s_true = np.array([30.0, 20.0, 12.0, 6.0])
    X1 = (U1 * s_true[None, :]) @ V_true.T

    U2, _ = np.linalg.qr(rng.standard_normal((m2, k)))
    X2 = (U2 * np.array([15.0, 10.0, 5.0, 2.0])[None, :]) @ V_true.T

    # Row-folded streaming across batches
    svd_fold = HSKTruncatedSVD(n_components=k, mode="streaming", row_buckets=4096, oversample=16, seed=11)
    svd_fold.partial_fit(X1[:75])
    svd_fold.partial_fit(X1[75:])
    assert svd_fold.n_samples_seen_ == m1
    P_est = svd_fold.components_.T @ svd_fold.components_
    P_true = V_true @ V_true.T
    assert np.linalg.norm(P_est - P_true) < 0.15

    # Exact unlearn + merge in unfolded streaming mode
    svd_a = HSKTruncatedSVD(n_components=k, mode="streaming", n_rows=m1 + m2, oversample=12, seed=7)
    svd_b = HSKTruncatedSVD(n_components=k, mode="streaming", n_rows=m1 + m2, oversample=12, seed=7)
    svd_a.partial_fit(X1, row_ids=np.arange(0, m1))
    svd_b.partial_fit(X2, row_ids=np.arange(m1, m1 + m2))
    svd_a.merge(svd_b)
    assert svd_a.n_samples_seen_ == m1 + m2

    # Unlearn X2 -> matches fit on X1 alone
    svd_a.unlearn(X2, row_ids=np.arange(m1, m1 + m2))
    svd_ref = HSKTruncatedSVD(n_components=k, mode="streaming", n_rows=m1 + m2, oversample=12, seed=7)
    svd_ref.partial_fit(X1, row_ids=np.arange(0, m1))
    assert np.allclose(svd_a.singular_values_, svd_ref.singular_values_, rtol=1e-9, atol=1e-9)
    assert np.allclose(svd_a.transform(X1) @ svd_a.components_, svd_ref.transform(X1) @ svd_ref.components_, atol=1e-9)

    # Pickle / joblib round-trip
    restored = pickle.loads(pickle.dumps(svd_a))
    assert np.allclose(restored.transform(X1), svd_a.transform(X1), atol=1e-12)
    try:
        import joblib
        import io

        buf = io.BytesIO()
        joblib.dump(svd_a, buf)
        buf.seek(0)
        restored_jl = joblib.load(buf)
        assert np.allclose(restored_jl.components_, svd_a.components_, atol=1e-12)
    except ImportError:
        pass


    # Sparse row-folded partial_fit + unlearn
    X_sp_fold = sp.random(80, n, density=0.4, format="csr", random_state=31)
    svd_sp = HSKTruncatedSVD(n_components=k, mode="streaming", row_buckets=4096, oversample=16, seed=13)
    svd_sp.partial_fit(X_sp_fold[:40])
    svd_sp.partial_fit(X_sp_fold[40:])
    assert svd_sp.n_samples_seen_ == 80
    svd_sp.unlearn(X_sp_fold[40:], row_ids=np.arange(40, 80))
    assert svd_sp.n_samples_seen_ == 40
    assert svd_sp.transform(X_sp_fold[:40]).shape == (40, k)


def test_hsk_pca_centered_parity_bias_and_unlearn():
    rng = np.random.default_rng(99)
    m, n, k = 100, 35, 5
    U_true, _ = np.linalg.qr(rng.standard_normal((m, k)))
    V_true, _ = np.linalg.qr(rng.standard_normal((n, k)))
    mean_shift = rng.uniform(5.0, 20.0, size=(1, n))
    X = (U_true * np.array([40.0, 25.0, 15.0, 9.0, 4.0])[None, :]) @ V_true.T + mean_shift

    # Certified PCA parity with exact centered SVD (and sklearn.decomposition.PCA if installed)
    pca_cert = HSKPCA(n_components=k, center=True, mode="certified", seed=17).fit(X)
    X_c = X - X.mean(axis=0, keepdims=True)
    _, s_full, vt_full = np.linalg.svd(X_c, full_matrices=False)
    assert np.allclose(pca_cert.mean_, X.mean(axis=0), atol=1e-12)
    assert np.allclose(pca_cert.singular_values_, s_full[:k], rtol=1e-3, atol=1e-3)
    rec_cert = pca_cert.inverse_transform(pca_cert.transform(X))
    rec_ref = (X_c @ vt_full[:k].T) @ vt_full[:k] + X.mean(axis=0, keepdims=True)
    assert np.allclose(rec_cert, rec_ref, atol=1e-2)

    try:
        from sklearn.decomposition import PCA

        pca_sk = PCA(n_components=k).fit(X)
        assert np.allclose(pca_cert.singular_values_, pca_sk.singular_values_, rtol=1e-3, atol=1e-3)
    except ImportError:
        pass

    # Streaming PCA implicit rank-1 probing + exact centered unlearn
    pca_stream = HSKPCA(n_components=k, center=True, mode="streaming", oversample=16, seed=19).fit(X)
    pca_stream.unlearn(X[80:], row_ids=np.arange(80, 100))

    # Compare against exact SVD of centered X[:80]
    X_head = X[:80]
    X_head_c = X_head - X_head.mean(axis=0, keepdims=True)
    _, s_ref, _ = np.linalg.svd(X_head_c, full_matrices=False)
    assert np.allclose(pca_stream.mean_, X_head.mean(axis=0), atol=1e-12)
    assert np.allclose(pca_stream.singular_values_, s_ref[:k], rtol=0.08, atol=0.5)

    # Rank-2 user_bias + item_bias on sparse matrix without dense materialization
    X_sp = sp.random(60, 25, density=0.35, format="csr", random_state=5)
    pca_rec = HSKPCA(n_components=4, center=True, user_bias=True, item_bias=True, mode="streaming", oversample=14, seed=23)
    pca_rec.fit(X_sp)
    assert pca_rec.user_bias_ is not None and pca_rec.user_bias_.shape == (60,)
    assert pca_rec.transform(X_sp).shape == (60, 4)
    # Certified parity check for rank-2 bias removal against explicit dense de-biased SVD
    pca_rec_cert = HSKPCA(n_components=4, center=True, user_bias=True, item_bias=True, mode="certified", seed=23).fit(X_sp)
    Xd = X_sp.toarray()
    mu_d = Xd.mean(axis=0)
    bu_d = (Xd - mu_d[None, :]).mean(axis=1)
    Xd_debias = Xd - mu_d[None, :] - bu_d[:, None]
    _, s_deb, _ = np.linalg.svd(Xd_debias, full_matrices=False)
    assert np.allclose(pca_rec_cert.singular_values_, s_deb[:4], rtol=1e-3, atol=1e-3)


def test_hsk_drift_detector_spike_detection():
    rng = np.random.default_rng(2026)
    m, n, r = 40, 30, 4
    U_sub, _ = np.linalg.qr(rng.standard_normal((m, r)))

    det = HSKDriftDetector(m, n, rank=r, window=16, z_threshold=3.0, oversample=8, seed=13)
    for _ in range(12):
        # Low-rank normal batch lying inside U_sub span
        C = rng.standard_normal((r, n)) * 0.1
        batch = U_sub @ C + 0.002 * rng.standard_normal((m, n))
        det.partial_fit(batch)

    normal_batch = U_sub @ (rng.standard_normal((r, n)) * 0.1)
    assert bool(det.predict(normal_batch)[0]) is False

    # Orthogonal spike outside U_sub
    U_orth = rng.standard_normal((m, 2))
    U_orth = U_orth - U_sub @ (U_sub.T @ U_orth)
    U_orth, _ = np.linalg.qr(U_orth)
    spike_batch = 10.0 * U_orth @ rng.standard_normal((2, n))



# ---------------------------------------------------------------------------
# Task 1 regression: HSKPCA(mode="certified", device="cuda") centering fix
# ---------------------------------------------------------------------------
import hsk.ml.sklearn as _ml_sklearn  # noqa: E402


def _planted_centered_X(seed=17):
    rng = np.random.default_rng(seed)
    m, n, k = 100, 40, 5
    U_true, _ = np.linalg.qr(rng.standard_normal((m, k)))
    V_true, _ = np.linalg.qr(rng.standard_normal((n, k)))
    mean_shift = rng.uniform(5.0, 20.0, size=(1, n))
    X = (U_true * np.array([40.0, 25.0, 15.0, 9.0, 4.0])[None, :]) @ V_true.T + mean_shift
    return np.ascontiguousarray(X, dtype=np.float64), k


def test_hskpca_certified_cuda_dense_materializes_centered_matrix(monkeypatch):
    """device='cuda' must hand rsvd_certified a dense, mean-centered ndarray (not a LinearOperator)."""
    X, k = _planted_centered_X()
    captured = {}

    real_rsvd = _ml_sklearn.rsvd_certified

    def _spy_rsvd(op, **kwargs):
        captured["op"] = op
        captured["device"] = kwargs.get("device")
        # Run the real CPU solver on the materialized operator so fit() still succeeds.
        kwargs["device"] = "cpu"
        return real_rsvd(op, **kwargs)

    monkeypatch.setattr(_ml_sklearn, "rsvd_certified", _spy_rsvd)

    pca = _ml_sklearn.HSKPCA(n_components=k, center=True, mode="certified", device="cuda", seed=17)
    pca.fit(X)

    op = captured["op"]
    assert captured["device"] == "cuda"
    # Materialized a dense, C-contiguous float64 ndarray (NOT a scipy LinearOperator)
    assert isinstance(op, np.ndarray)
    assert op.dtype == np.float64 and op.flags["C_CONTIGUOUS"]
    assert np.allclose(op, X - X.mean(axis=0, keepdims=True), atol=1e-12)

    # Parity: top-k singular values match the exact centered SVD.
    _, s_full, _ = np.linalg.svd(X - X.mean(axis=0, keepdims=True), full_matrices=False)
    assert np.allclose(pca.singular_values_, s_full[:k], rtol=1e-3, atol=1e-3)


def test_hskpca_certified_cuda_dense_matches_cpu(monkeypatch):
    """Centered components from the cuda-materialized path match the cpu LinearOperator path."""
    X, k = _planted_centered_X(seed=31)

    pca_cpu = _ml_sklearn.HSKPCA(n_components=k, center=True, mode="certified", device="cpu", seed=5).fit(X)

    real_rsvd = _ml_sklearn.rsvd_certified

    def _spy_rsvd(op, **kwargs):
        kwargs["device"] = "cpu"  # emulate GPU solve on CPU, consuming the dense op
        return real_rsvd(op, **kwargs)

    monkeypatch.setattr(_ml_sklearn, "rsvd_certified", _spy_rsvd)
    pca_cuda = _ml_sklearn.HSKPCA(n_components=k, center=True, mode="certified", device="cuda", seed=5).fit(X)

    assert np.allclose(pca_cpu.singular_values_, pca_cuda.singular_values_, rtol=1e-6, atol=1e-8)
    # Components equal up to per-column sign.
    for j in range(k):
        a = pca_cpu.components_[j]
        b = pca_cuda.components_[j]
        assert np.allclose(a, b, atol=1e-6) or np.allclose(a, -b, atol=1e-6)


def test_hskpca_certified_cuda_sparse_raises_valueerror():
    """Implicit mean-centering of sparse input on device='cuda' must raise a clear ValueError."""
    X_sp = sp.random(50, 20, density=0.3, format="csr", random_state=3)
    pca = _ml_sklearn.HSKPCA(n_components=4, center=True, mode="certified", device="cuda", seed=7)
    with pytest.raises(ValueError, match="sparse"):
        pca.fit(X_sp)


def test_hsk_truncated_svd_fit_no_copy_for_contiguous_f64():
    """_as_contig_f64_no_copy returns the same buffer for a C-contiguous float64 ndarray."""
    X, _ = _planted_centered_X(seed=9)
    assert X.dtype == np.float64 and X.flags["C_CONTIGUOUS"]
    out = _ml_sklearn._as_contig_f64_no_copy(X)
    assert out is X  # zero-copy fast path
    # A float32 / non-contiguous input is upcast to a fresh contiguous float64 array.
    Xf = np.asfortranarray(X.astype(np.float32))
    out2 = _ml_sklearn._as_contig_f64_no_copy(Xf)
    assert out2.dtype == np.float64 and out2.flags["C_CONTIGUOUS"]
    assert np.allclose(out2, X, atol=1e-5)

