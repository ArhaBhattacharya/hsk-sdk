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

    bad_svd = HSKTruncatedSVD(n_components=32, row_buckets=512)
    with pytest.raises(ValueError, match="row_buckets"):
        bad_svd.fit(np.zeros((10, 5)))
    with pytest.raises(ValueError, match="row_buckets"):
        bad_svd.partial_fit(np.zeros((10, 5)))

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


def test_hskpca_certified_cuda_dense_uses_implicit_mean(monkeypatch):
    """device='cuda' keeps the source matrix and passes its mean separately."""
    X, k = _planted_centered_X()
    captured = {}

    real_rsvd = _ml_sklearn.rsvd_certified

    def _spy_rsvd(op, **kwargs):
        captured["op"] = op
        captured["device"] = kwargs.get("device")
        captured["col_mean"] = kwargs.get("col_mean")
        kwargs["device"] = "cpu"
        return real_rsvd(op, **kwargs)

    monkeypatch.setattr(_ml_sklearn, "rsvd_certified", _spy_rsvd)

    pca = _ml_sklearn.HSKPCA(n_components=k, center=True, mode="certified", device="cuda", seed=17)
    pca.fit(X)

    op = captured["op"]
    assert captured["device"] == "cuda"
    assert op is X
    assert np.allclose(captured["col_mean"], X.mean(axis=0), atol=1e-12)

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


def test_hskpca_certified_cuda_sparse_uses_implicit_mean(monkeypatch):
    """Sparse input reaches certified SVD without estimator-side densification."""
    X_sp = sp.random(50, 20, density=0.3, format="csr", random_state=3)
    captured = {}
    real_rsvd = _ml_sklearn.rsvd_certified

    def _spy_rsvd(op, **kwargs):
        captured["op"] = op
        captured["mean"] = kwargs.get("col_mean")
        kwargs["device"] = "cpu"
        return real_rsvd(op, **kwargs)

    monkeypatch.setattr(_ml_sklearn, "rsvd_certified", _spy_rsvd)
    pca = _ml_sklearn.HSKPCA(n_components=4, center=True, mode="certified", device="cuda", seed=7)
    pca.fit(X_sp)
    assert sp.issparse(captured["op"])
    assert captured["mean"] is not None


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


def test_sklearn_clone_and_deferred_validation():
    """S7: clone() works before/after fit on all 3 estimators without __init__ coercion or errors."""
    sklearn = pytest.importorskip("sklearn")
    from sklearn.base import clone
    from sklearn.exceptions import NotFittedError

    rng = np.random.default_rng(7)
    X = rng.standard_normal((30, 12))

    # Non-coerced params preserved verbatim so sklearn.base.clone() identity checks pass
    raw_k = np.int64(4)
    raw_cf = 4
    svd = HSKTruncatedSVD(n_components=raw_k, core_factor=raw_cf, mode="certified", seed=3)
    assert svd.n_components is raw_k and svd.core_factor is raw_cf
    svd_c = clone(svd)
    assert svd_c.n_components == raw_k and type(svd_c.n_components) is type(raw_k)
    assert svd_c.core_factor is raw_cf
    svd.fit(X)
    assert svd.n_components is raw_k and svd.core_factor is raw_cf
    svd_c2 = clone(svd)
    assert svd_c2.n_components == raw_k and type(svd_c2.n_components) is type(raw_k)
    assert svd_c2.core_factor is raw_cf
    assert not hasattr(svd_c2, "components_")

    pca = HSKPCA(n_components=raw_k, center=1, user_bias=0, item_bias=0, core_factor=raw_cf, mode="streaming", seed=5)
    assert pca.center == 1 and type(pca.center) is int
    pca_c = clone(pca)
    assert pca_c.center is pca.center
    assert pca_c.n_components == raw_k and type(pca_c.n_components) is type(raw_k)
    pca.partial_fit(X, row_ids=np.arange(30))
    pca_c2 = clone(pca)
    assert pca_c2.n_components == raw_k and type(pca_c2.n_components) is type(raw_k)

    det = HSKDriftDetector(30, 12, rank=raw_k, window=16, z_threshold=3, min_history=1, seed=9)
    assert det.min_history == 1 and type(det.z_threshold) is int
    assert not hasattr(det, "stream_")
    det_c = clone(det)
    assert det_c.min_history == 1 and det_c.z_threshold is det.z_threshold
    with pytest.raises(NotFittedError):
        det.score_samples()
    with pytest.raises(NotFittedError):
        det.score_z()
    with pytest.raises(NotFittedError):
        det.predict()
    det.partial_fit(X)
    assert clone(det).min_history == 1

    # Invalid params do not raise in __init__; they raise on fit/partial_fit
    with pytest.raises(ValueError, match="n_components"):
        HSKTruncatedSVD(n_components=0).fit(X)
    with pytest.raises(ValueError, match="mode"):
        HSKPCA(n_components=2, mode="bogus").fit(X)
    with pytest.raises(ValueError, match="z_threshold"):
        HSKDriftDetector(30, 12, z_threshold=-1.0).partial_fit(X)


def test_hsk_pca_deferred_centering_and_parity(monkeypatch):
    """S1: partial_fit/unlearn/merge defer _apply_implicit_centering_to_sketch until finalization."""
    rng = np.random.default_rng(123)
    m1, m2, n, k = 60, 40, 20, 4
    U_true, _ = np.linalg.qr(rng.standard_normal((m1 + m2, k)))
    V_true, _ = np.linalg.qr(rng.standard_normal((n, k)))
    shift = rng.uniform(5.0, 15.0, size=(1, n))
    X = (U_true * np.array([35.0, 20.0, 10.0, 5.0])[None, :]) @ V_true.T + shift
    X1, X2 = X[:m1], X[m1:]

    probe_calls = []
    real_apply = HSKPCA._apply_implicit_centering_to_sketch

    def _spy_apply(self):
        probe_calls.append(1)
        return real_apply(self)

    monkeypatch.setattr(HSKPCA, "_apply_implicit_centering_to_sketch", _spy_apply)

    pca_a = HSKPCA(n_components=k, center=True, mode="streaming", n_rows=m1 + m2, oversample=14, seed=29)
    pca_a.partial_fit(X1[:30], row_ids=np.arange(0, 30))
    assert np.allclose(pca_a.mean_, X1[:30].mean(axis=0), atol=1e-12)
    pca_a.partial_fit(X1[30:], row_ids=np.arange(30, m1))
    assert np.allclose(pca_a.mean_, X1.mean(axis=0), atol=1e-12)

    pca_b = HSKPCA(n_components=k, center=True, mode="streaming", n_rows=m1 + m2, oversample=14, seed=29)
    pca_b.partial_fit(X2, row_ids=np.arange(m1, m1 + m2))
    assert np.allclose(pca_b.mean_, X2.mean(axis=0), atol=1e-12)

    pca_a.merge(pca_b)
    assert np.allclose(pca_a.mean_, X.mean(axis=0), atol=1e-12)

    pca_a.unlearn(X2, row_ids=np.arange(m1, m1 + m2))
    assert np.allclose(pca_a.mean_, X1.mean(axis=0), atol=1e-12)

    # Zero expensive centering probes executed prior to finalization
    assert len(probe_calls) == 0

    Z = pca_a.transform(X1)
    assert len(probe_calls) == 1
    assert Z.shape == (m1, k)
    # Second transform hits finalized cache without re-probing
    _ = pca_a.transform(X1)
    assert len(probe_calls) == 1

    X1_c = X1 - X1.mean(axis=0, keepdims=True)
    _, s_ref, _ = np.linalg.svd(X1_c, full_matrices=False)
    assert np.allclose(pca_a.singular_values_, s_ref[:k], rtol=0.05, atol=0.5)


def test_row_col_sums_and_sparse_col_sq_edge_cases():
    """S12 + S4: empty-first, empty-middle, empty-last, all-empty, and duplicate CSR edge cases."""
    cases = [
        # All-empty CSR
        sp.csr_matrix((5, 4), dtype=np.float64),
        # Empty first row
        sp.csr_matrix(np.array([[0, 0, 0], [1, -2, 0], [0, 3, 4]], dtype=np.float64)),
        # Empty middle rows
        sp.csr_matrix(np.array([[1, 2, 0], [0, 0, 0], [0, 0, 0], [5, 0, -1]], dtype=np.float64)),
        # Empty last row(s)
        sp.csr_matrix(np.array([[2, 0, 3], [0, -1, 0], [0, 0, 0], [0, 0, 0]], dtype=np.float64)),
        # Empty first, middle, and last
        sp.csr_matrix(np.array([[0, 0, 0, 0], [0, 2, 0, 0], [0, 0, 0, 0], [-1, 0, 4, 0], [0, 0, 0, 0]], dtype=np.float64)),
        # Single nonzero row
        sp.csr_matrix(np.array([[0, 0], [0, 0], [3, -5]], dtype=np.float64)),
        # Random CSR with trailing empty column
        sp.hstack([sp.random(12, 6, density=0.4, format="csr", random_state=1), sp.csr_matrix((12, 2))]).tocsr(),
    ]
    for mat in cases:
        rs, cs = _ml_sklearn._row_col_sums(mat, True)
        assert np.allclose(rs, np.asarray(mat.sum(axis=1)).ravel(), atol=1e-12)
        assert np.allclose(cs, np.asarray(mat.sum(axis=0)).ravel(), atol=1e-12)
        cs2, cs_sq = _ml_sklearn._sparse_col_sum_and_sum_sq(mat, mat.shape[1])
        assert np.allclose(cs2, np.asarray(mat.sum(axis=0)).ravel(), atol=1e-12)
        assert np.allclose(cs_sq, np.asarray(mat.multiply(mat).sum(axis=0)).ravel(), atol=1e-12)

    # Non-canonical CSR with duplicate (row, col) entries must match X.multiply(X)
    dup = sp.csr_matrix(
        (np.array([2.0, 3.0, -1.5]), np.array([1, 1, 0]), np.array([0, 2, 2, 3])),
        shape=(3, 4),
    )
    assert not dup.has_canonical_format
    cs_dup, cs_sq_dup = _ml_sklearn._sparse_col_sum_and_sum_sq(dup, 4)
    assert np.allclose(cs_dup, [-1.5, 5.0, 0.0, 0.0], atol=1e-12)
    assert np.allclose(cs_sq_dup, [2.25, 25.0, 0.0, 0.0], atol=1e-12)


def test_folded_sketch_speedups_runs_and_pickle_excludes_cache():
    """S2/S3/S10/S11/S13: colliding fold buffer reuse, CSR-direct (no tocoo), contiguous runs, compact pickle."""
    from hsk.engine import StreamingSketch

    rng = np.random.default_rng(2025)
    n, k = 12, 4
    row_buckets = 4096

    # Dense colliding batch (bm > row_buckets // 2 AND collisions) exercises S2 + S13
    bm = 3500
    X1 = rng.standard_normal((bm, n))
    X2 = rng.standard_normal((bm, n))
    rids1 = np.arange(0, bm, dtype=np.int64)
    rids2 = np.arange(bm, 2 * bm, dtype=np.int64)

    svd_fold = HSKTruncatedSVD(n_components=k, mode="streaming", row_buckets=row_buckets, oversample=8, seed=17)
    svd_fold.partial_fit(X1, row_ids=rids1)
    assert "buf" in svd_fold._fold_cache
    buf_id = id(svd_fold._fold_cache["buf"])
    svd_fold.partial_fit(X2, row_ids=rids2)
    # Reused exact same buffer object
    assert id(svd_fold._fold_cache["buf"]) == buf_id

    # Reference via explicit np.add.at accumulation on identical StreamingSketch
    sk_ref = StreamingSketch(row_buckets, n, k, oversample=8, seed=17)
    for X_blk, rids in ((X1, rids1), (X2, rids2)):
        buckets, signs = _ml_sklearn._fold_rows_splitmix64(rids, row_buckets, 17)
        ref_buf = np.zeros((row_buckets, n), dtype=np.float64)
        np.add.at(ref_buf, buckets, X_blk * signs[:, None])
        sk_ref.update_dense(ref_buf, scale=1.0)
    assert np.allclose(svd_fold.sketch_.yt, sk_ref.yt, atol=1e-10, rtol=1e-10)
    assert np.allclose(svd_fold.sketch_.w, sk_ref.w, atol=1e-10, rtol=1e-10)

    # Pickle excludes cached fold buffer and stays functional after unpickling
    state = svd_fold.__getstate__()
    assert "_fold_cache" not in state
    blob = pickle.dumps(svd_fold)
    sketch_bytes = svd_fold.sketch_.yt.nbytes + svd_fold.sketch_.w.nbytes
    buf_bytes = svd_fold._fold_cache["buf"].nbytes
    assert len(blob) < sketch_bytes + 16384
    assert len(blob) < sketch_bytes + buf_bytes // 2
    restored = pickle.loads(blob)
    assert restored._fold_cache == {}
    restored.partial_fit(X1[:10], row_ids=np.arange(10, dtype=np.int64))
    assert restored.n_samples_seen_ == 2 * bm + 10

    # fit() resets fold cache
    svd_fold.fit(X1[:20])
    assert "buf" not in svd_fold._fold_cache

    # S11: CSR-direct folding must NOT call X.tocoo()
    class _NoToCOOCSR(sp.csr_matrix):
        def tocoo(self, copy=False):
            raise AssertionError("_update_folded_sketch must not call tocoo() on CSR")

    X_csr_raw = sp.random(60, n, density=0.3, format="csr", random_state=55)
    X_csr_guard = _NoToCOOCSR(X_csr_raw)
    sk_csr_fast = StreamingSketch(row_buckets, n, k, oversample=8, seed=19)
    sk_csr_ref = StreamingSketch(row_buckets, n, k, oversample=8, seed=19)
    rids_sp = np.arange(60, dtype=np.int64)
    _ml_sklearn._update_folded_sketch(sk_csr_fast, X_csr_guard, True, rids_sp, row_buckets, 19, 1.0)
    coo = X_csr_raw.tocoo()
    b_sp, sg_sp = _ml_sklearn._fold_rows_splitmix64(rids_sp, row_buckets, 19)
    sk_csr_ref.update_coo(b_sp[coo.row], coo.col, coo.data * sg_sp[coo.row], scale=1.0)
    assert np.allclose(sk_csr_fast.yt, sk_csr_ref.yt, atol=1e-12)
    assert np.allclose(sk_csr_fast.w, sk_csr_ref.w, atol=1e-12)

    # S3 + S10: Shuffled row_ids with contiguous runs and duplicates group into maximal runs
    class _CountingSketch:
        def __init__(self, inner):
            self._inner = inner
            self.p = inner.p
            self.calls = 0

        def update_dense_block(self, D, row_offset=0, col_offset=0, scale=1.0):
            self.calls += 1
            return self._inner.update_dense_block(D, row_offset=row_offset, col_offset=col_offset, scale=scale)

    rids_shuf = np.array([10, 11, 12, 2, 3, 4, 2, 7], dtype=np.int64)
    X_shuf = rng.standard_normal((rids_shuf.size, n))
    sk_got = StreamingSketch(20, n, k, oversample=6, seed=31)
    spy = _CountingSketch(sk_got)
    _ml_sklearn._update_sketch_dense_or_sparse(spy, X_shuf, False, rids_shuf, scale=1.0)
    # Sorted: [2, 2, 3, 4, 7, 10, 11, 12] -> 4 maximal contiguous runs: [2], [2,3,4], [7], [10,11,12]
    assert spy.calls == 4
    sk_exp = StreamingSketch(20, n, k, oversample=6, seed=31)
    for i, rid in enumerate(rids_shuf):
        sk_exp.update_dense_block(X_shuf[i : i + 1], row_offset=int(rid), col_offset=0, scale=1.0)
    assert np.allclose(sk_got.yt, sk_exp.yt, atol=1e-12)
    assert np.allclose(sk_got.w, sk_exp.w, atol=1e-12)


def test_hsk_drift_detector_empty_and_zero_sparse_windows():
    """Empty (nnz=0) and all-zero sparse windows must never emit NaN/Inf and preserve (1,) shape."""
    m, n, r = 20, 15, 4
    det = HSKDriftDetector(m, n, rank=r, window=8, z_threshold=3.0, oversample=6, seed=42)
    empty = sp.csr_matrix((m, n), dtype=np.float64)
    explicit_zero = sp.csr_matrix(([0.0, 0.0], ([0, 3], [1, 2])), shape=(m, n), dtype=np.float64)

    for batch in (empty, explicit_zero, empty):
        det.partial_fit(batch)
        s = det.score_samples()
        z = det.score_z()
        p = det.predict()
        assert s.shape == (1,) and np.all(np.isfinite(s)) and s[0] == 0.0
        assert z.shape == (1,) and np.all(np.isfinite(z)) and z[0] == 0.0
        assert p.shape == (1,) and bool(p[0]) is False

        sb = det.score_samples(batch)
        zb = det.score_z(batch)
        pb = det.predict(batch)
        assert sb.shape == (1,) and np.all(np.isfinite(sb)) and sb[0] == 0.0
        assert zb.shape == (1,) and np.all(np.isfinite(zb)) and zb[0] == 0.0
        assert pb.shape == (1,) and bool(pb[0]) is False

    # List scoring on empty/zero batches stays finite
    sl = det.score_samples([empty, explicit_zero])
    zl = det.score_z([empty, explicit_zero])
    pl = det.predict([empty, explicit_zero])
    assert sl.shape == (2,) and np.all(np.isfinite(sl))
    assert zl.shape == (2,) and np.all(np.isfinite(zl))
    assert pl.shape == (2,) and not np.any(pl)

    # Nonzero NaN input must still be rejected rather than silently sanitized
    bad = sp.csr_matrix(([float("nan")], ([0], [0])), shape=(m, n), dtype=np.float64)
    with pytest.raises(ValueError, match="finite"):
        det.partial_fit(bad)


def test_hskpca_certified_cpu_col_mean_fast_path_and_cancellation_stress(monkeypatch):
    """Centered CPU HSKPCA(center=True) routes via col_mean (not LinearOperator) and survives 1e6 mean shift."""
    rng = np.random.default_rng(2027)
    m, n, k = 120, 40, 4
    U0, _ = np.linalg.qr(rng.standard_normal((m, k)))
    V0, _ = np.linalg.qr(rng.standard_normal((n, k)))
    s_true = np.array([25.0, 14.0, 7.0, 3.0])
    X_zero = (U0 * s_true[None, :]) @ V0.T
    # Add high 1e6 column mean to stress catastrophic cancellation
    high_mean = 1e6 + rng.uniform(-50.0, 50.0, size=(1, n))
    X_dense = X_zero + high_mean
    X_csr = sp.csr_matrix(X_dense)
    X_c_exact = X_dense - X_dense.mean(axis=0, keepdims=True)
    _, s_exact, vt_exact = np.linalg.svd(X_c_exact, full_matrices=False)

    # Spy on rsvd_certified to confirm col_mean fast path is used (NOT LinearOperator)
    captured = []
    real_rsvd = _ml_sklearn.rsvd_certified

    def _spy(op, **kwargs):
        captured.append((op, kwargs.get("col_mean")))
        return real_rsvd(op, **kwargs)

    monkeypatch.setattr(_ml_sklearn, "rsvd_certified", _spy)

    # Dense high-mean stress
    pca_d = HSKPCA(n_components=k, center=True, mode="certified", oversample=8, power_iters=2, seed=17).fit(X_dense)
    assert isinstance(captured[-1][0], np.ndarray)
    assert captured[-1][1] is not None
    np.testing.assert_allclose(pca_d.singular_values_, s_exact[:k], rtol=1e-4, atol=1e-4)
    rec_d = pca_d.inverse_transform(pca_d.transform(X_dense))
    rec_ref = (X_c_exact @ vt_exact[:k].T) @ vt_exact[:k] + X_dense.mean(axis=0, keepdims=True)
    np.testing.assert_allclose(rec_d, rec_ref, rtol=1e-4, atol=1e-3)

    # Sparse CSR high-mean stress
    pca_s = HSKPCA(n_components=k, center=True, mode="certified", oversample=8, power_iters=2, seed=17).fit(X_csr)
    assert sp.issparse(captured[-1][0])
    assert captured[-1][1] is not None
    np.testing.assert_allclose(pca_s.singular_values_, s_exact[:k], rtol=1e-4, atol=1e-4)

    # Rank-2 user_bias still uses LinearOperator fallback cleanly
    pca_ub = HSKPCA(n_components=k, center=True, user_bias=True, mode="certified", seed=17).fit(X_dense)
    assert isinstance(captured[-1][0], spla.LinearOperator)
    assert captured[-1][1] is None
    assert pca_ub.components_.shape == (k, n)
