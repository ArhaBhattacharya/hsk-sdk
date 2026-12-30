import pickle
import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

import hsk
from hsk import engine as _eng


def _make_spectrum_matrix(m: int, n: int, svals: np.ndarray, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    r = len(svals)
    U, _ = np.linalg.qr(rng.standard_normal((m, r)))
    V, _ = np.linalg.qr(rng.standard_normal((n, r)))
    return (U * svals) @ V.T


def test_splitmix64_generators_deterministic_and_stateless():
    g1 = _eng.fill_gaussian_splitmix64(37, seed=12345)
    g2 = _eng.fill_gaussian_splitmix64(37, seed=12345)
    g_prefix = _eng.fill_gaussian_splitmix64(20, seed=12345)
    np.testing.assert_array_equal(g1, g2)
    np.testing.assert_array_equal(g1[:20], g_prefix)
    assert g1.dtype == np.float64
    assert np.isfinite(g1).all()

    r1 = _eng.fill_rademacher_splitmix64(50, seed=99, scale=0.25)
    r2 = _eng.fill_rademacher_splitmix64(25, seed=99, scale=0.25)
    np.testing.assert_array_equal(r1[:25], r2)
    assert set(np.unique(r1)).issubset({-0.25, 0.25})


def test_flat_spectrum_krylov_beats_streaming_and_init_sketch_improves():
    m, n, rank = 240, 180, 12
    idx = np.arange(1, min(m, n) + 1, dtype=np.float64)
    # Slowly decaying power-law tail + noise floor
    svals = idx ** (-0.3)
    A = _make_spectrum_matrix(m, n, svals, seed=42)
    best_rank_k_err = float(svals[rank])  # exact spectral residual ||A - A_k||_2

    sk = hsk.StreamingSketch(m, n, rank=rank, oversample=8, seed=101)
    sk.update_dense(A)
    U_1p, S_1p, V_1p = sk.finalize(rank)
    err_1p = np.linalg.norm(A - (U_1p * S_1p) @ V_1p.T, ord=2)

    res_krylov = hsk.rsvd_certified(
        A, rank=rank, oversample=8, power_iters=2, method="krylov", seed=77
    )
    err_krylov = np.linalg.norm(A - (res_krylov.U * res_krylov.S) @ res_krylov.V.T, ord=2)
    assert err_krylov < err_1p
    assert err_krylov < 1.15 * best_rank_k_err

    # Seeding q=1 Block Krylov with init_sketch retains Q_0 in K and improves over unseeded q=1
    res_unseeded_q1 = hsk.rsvd_certified(
        A, rank=rank, oversample=4, power_iters=1, method="krylov", seed=55
    )
    res_seeded_q1 = hsk.rsvd_certified(
        A, rank=rank, oversample=4, power_iters=1, method="krylov", init_sketch=sk, seed=55
    )
    err_unseeded = np.linalg.norm(
        A - (res_unseeded_q1.U * res_unseeded_q1.S) @ res_unseeded_q1.V.T, ord=2
    )
    err_seeded = np.linalg.norm(
        A - (res_seeded_q1.U * res_seeded_q1.S) @ res_seeded_q1.V.T, ord=2
    )
    assert err_seeded < err_unseeded

    # Also verify q=0 with init_sketch retains Q_0 directly (exact projection onto V_hsk + pad)
    res_seeded_q0 = hsk.rsvd_certified(
        A, rank=rank, oversample=8, power_iters=0, method="krylov", init_sketch=sk, seed=55
    )
    err_seeded_q0 = np.linalg.norm(
        A - (res_seeded_q0.U * res_seeded_q0.S) @ res_seeded_q0.V.T, ord=2
    )
    assert err_seeded_q0 <= err_1p + 1e-12


@pytest.mark.parametrize("test_matrix", ["gaussian", "rademacher", "hsk"])
@pytest.mark.parametrize("method", ["krylov", "subspace"])
def test_solver_methods_test_matrices_and_compute_u_false(test_matrix, method):
    A = _make_spectrum_matrix(120, 90, np.geomspace(10.0, 0.01, 20), seed=9)
    res = hsk.rsvd_certified(
        A, rank=6, oversample=6, power_iters=2, method=method, test_matrix=test_matrix, seed=13
    )
    assert isinstance(res, hsk.CertifiedSVDResult)
    assert len(res) == 4
    assert res.U is not None and res.U.shape == (120, 6)
    assert res.V.shape == (90, 6)
    np.testing.assert_allclose(res.S, np.geomspace(10.0, 0.01, 20)[:6], rtol=2e-2)

    res_no_u = hsk.rsvd_certified(
        A,
        rank=6,
        oversample=6,
        power_iters=2,
        method=method,
        test_matrix=test_matrix,
        compute_u=False,
        seed=13,
    )
    assert res_no_u.U is None
    np.testing.assert_allclose(res_no_u.S, res.S, rtol=1e-12, atol=1e-12)
    assert res_no_u.certified_err >= 0.0


@pytest.mark.parametrize("scale", [1e-20, 1.0, 1e20])
def test_extreme_scales_zero_and_rank_deficient_matrices(scale):
    m, n = 100, 80
    s_base = np.array([5.0, 2.0, 0.8])
    A_rank3 = scale * _make_spectrum_matrix(m, n, s_base, seed=21)
    A_csr = sp.csr_matrix(A_rank3)
    A_linop = spla.aslinearoperator(A_rank3)

    # Rank-deficient: true rank = 3 < rank = 6 < l = 16
    for mat in (A_rank3, A_csr, A_linop):
        res = hsk.rsvd_certified(mat, rank=6, oversample=10, power_iters=3, seed=33)
        assert np.isfinite(res.U).all()
        assert np.isfinite(res.S).all()
        assert np.isfinite(res.V).all()
        assert np.linalg.norm(res.V.T @ res.V - np.eye(6), ord="fro") < 1e-12
        assert np.linalg.norm(res.U.T @ res.U - np.eye(6), ord="fro") < 1e-12
        np.testing.assert_allclose(res.S[:3], scale * s_base, rtol=1e-10, atol=0.0)
        assert np.max(np.abs(res.S[3:])) <= 1e-12 * scale * s_base[0]

    # Exact all-zero matrices (dense, CSR, LinearOperator)
    for zmat in (
        np.zeros((m, n)),
        sp.csr_matrix((m, n)),
        spla.LinearOperator((m, n), matvec=lambda x: np.zeros(m), rmatvec=lambda y: np.zeros(n)),
    ):
        zres = hsk.rsvd_certified(zmat, rank=5, oversample=6, power_iters=2, seed=7)
        assert np.all(zres.S == 0.0)
        assert zres.certified_err == 0.0
        assert np.linalg.norm(zres.V.T @ zres.V - np.eye(5), ord="fro") < 1e-12
        assert np.linalg.norm(zres.U.T @ zres.U - np.eye(5), ord="fro") < 1e-12


def test_streaming_tsqr_dynamic_range_1e_minus_10_beats_gram():
    m, n, k = 600, 90, 10
    svals = np.geomspace(1.0, 1e-10, k)
    rng = np.random.default_rng(2026)
    U_true, _ = np.linalg.qr(rng.standard_normal((m, k)))
    V_true, _ = np.linalg.qr(rng.standard_normal((n, k)))
    A = (U_true * svals) @ V_true.T

    # Build a spanning orthonormal basis K (n x 16) containing V_true mixed by a random rotation
    pad, _ = np.linalg.qr(rng.standard_normal((n, 6)))
    K_raw = np.hstack([V_true, pad])
    K_orth, _ = np.linalg.qr(K_raw)
    rot, _ = np.linalg.qr(rng.standard_normal((K_orth.shape[1], K_orth.shape[1])))
    K = K_orth @ rot

    # Naive Gram eigh((A K)^T (A K)) squares 1e-10 -> 1e-20 < float64 eps, losing sigma_k
    AK = A @ K
    gram = AK.T @ AK
    evals, _ = np.linalg.eigh(gram)
    s_gram = np.sqrt(np.maximum(evals[::-1][:k], 0.0))
    gram_rel_err = abs(s_gram[-1] - svals[-1]) / svals[-1]
    assert gram_rel_err > 1e-2  # Gram catastrophically loses 1e-10 singular value

    # Streaming TSQR over row chunks recovers sigma_k = 1e-10 cleanly
    chunks = [A[r0 : r0 + 75] for r0 in range(0, m, 75)]
    op_chunks = _eng._LinearOpAdapter(chunks)
    U_tsqr, S_tsqr, V_tsqr = _eng._streaming_tsqr_finalize(
        op_chunks, K, k, seed=11, compute_u=True
    )
    tsqr_rel_err = abs(S_tsqr[-1] - svals[-1]) / svals[-1]
    assert tsqr_rel_err < 1e-4
    assert tsqr_rel_err < 1e-2 * gram_rel_err
    assert np.linalg.norm(U_tsqr.T @ U_tsqr - np.eye(k), ord="fro") < 1e-12
    assert np.linalg.norm(V_tsqr.T @ V_tsqr - np.eye(k), ord="fro") < 1e-12

    # End-to-end alternating 2-pass LinearOperator path also recovers 1e-10 dynamic range
    linop = spla.aslinearoperator(A)
    res_lo = hsk.rsvd_certified(linop, rank=k, oversample=8, power_iters=2, seed=19)
    np.testing.assert_allclose(res_lo.S, svals, rtol=1e-4, atol=0.0)


def test_exact_svd_crossover_for_dense_when_l_reaches_min_mn():
    A = _make_spectrum_matrix(30, 24, np.geomspace(8.0, 0.1, 24), seed=5)
    # rank (16) + oversample (10) = 26 >= min(30, 24) = 24 -> exact thin SVD crossover
    res = hsk.rsvd_certified(A, rank=16, oversample=10, power_iters=2, seed=1)
    _, s_exact, _ = np.linalg.svd(A, full_matrices=False)
    np.testing.assert_allclose(res.S, s_exact[:16], rtol=1e-13, atol=1e-13)
    assert abs(res.certified_err - float(s_exact[16])) < 1e-12

    # Full rank = min(m, n) -> certified_err == 0.0
    res_full = hsk.rsvd_certified(A, rank=24, oversample=4, power_iters=1, seed=1)
    assert res_full.certified_err == 0.0


class _CountingLinearOp(spla.LinearOperator):
    def __init__(self, A: np.ndarray):
        super().__init__(dtype=np.float64, shape=A.shape)
        self._A = A
        self.matvec_calls = 0
        self.rmatvec_calls = 0

    def _matvec(self, x):
        self.matvec_calls += 1
        return self._A @ x

    def _rmatvec(self, y):
        self.rmatvec_calls += 1
        return self._A.T @ y

    def _matmat(self, X):
        self.matvec_calls += X.shape[1]
        return self._A @ X

    def _rmatmat(self, Y):
        self.rmatvec_calls += Y.shape[1]
        return self._A.T @ Y


def test_adaptive_rsvd_rigorous_skips_residual_spectral_estimate_and_callables():
    A = _make_spectrum_matrix(150, 110, np.geomspace(20.0, 1e-6, 40), seed=303)

    op_rig = _CountingLinearOp(A)
    res_rig = hsk.adaptive_rsvd(
        op_rig, rel_tol=1e-3, max_rank=16, oversample=6, power_iters=2, seed=42, rigorous=True
    )
    assert isinstance(res_rig, hsk.AdaptiveSVDResult)
    assert len(res_rig) == 6
    assert res_rig.est == res_rig.bound

    op_nonrig = _CountingLinearOp(A)
    res_nonrig = hsk.adaptive_rsvd(
        op_nonrig, rel_tol=1e-3, max_rank=16, oversample=6, power_iters=2, seed=42, rigorous=False
    )
    # 2 trials (k=8, k=16): rigorous=False runs 20*2 = 40 extra matvecs/rmatvecs per trial (80 total)
    total_rig = op_rig.matvec_calls + op_rig.rmatvec_calls
    total_nonrig = op_nonrig.matvec_calls + op_nonrig.rmatvec_calls
    assert total_nonrig - total_rig == 2 * 40

    # Verify exact expected call count for rigorous=True:
    # spectral_norm_estimate (12 + 12 = 24)
    # Trial k=8 (l=14, q=2): Krylov 2*(14 + 14) = 56, TSQR Ks=28 -> 28, cert r=10 -> 10 => 94
    # Trial k=16 (l=22, q=2): Krylov 2*(22 + 22) = 88, TSQR Ks=44 -> 44, cert r=10 -> 10 => 142
    assert total_rig == 24 + 94 + 142

    # (matvec, rmatvec) callable pair with shape=(m, n) matches LinearOperator identically
    res_cb = hsk.rsvd_certified(
        (lambda x: A @ x, lambda y: A.T @ y),
        rank=10,
        oversample=6,
        power_iters=2,
        shape=A.shape,
        seed=42,
    )
    res_lo = hsk.rsvd_certified(
        spla.aslinearoperator(A), rank=10, oversample=6, power_iters=2, seed=42
    )
    np.testing.assert_allclose(res_cb.S, res_lo.S, rtol=1e-12, atol=1e-12)

    # Missing shape for callables raises ValueError
    with pytest.raises(ValueError):
        hsk.rsvd_certified((lambda x: A @ x, lambda y: A.T @ y), rank=5)


def test_chunked_iterators_parity_and_single_shot_generator_rejection():
    rng = np.random.default_rng(808)
    m, n = 160, 100
    A_csr = sp.random(m, n, density=0.08, format="csr", random_state=rng, dtype=np.float64)
    A_dense = A_csr.toarray()

    csr_chunks = [A_csr[0:50], A_csr[50:115], A_csr[115:160]]
    dense_chunks = [A_dense[0:50], A_dense[50:115], A_dense[115:160]]

    # Unsorted / overlapping COO chunks summing to A_csr
    coo = A_csr.tocoo()
    perm = rng.permutation(coo.nnz)
    half = coo.nnz // 2
    coo_chunks = [
        (coo.row[perm[:half]], coo.col[perm[:half]], coo.data[perm[:half]]),
        (coo.row[perm[half:]], coo.col[perm[half:]], coo.data[perm[half:]]),
    ]

    res_mem = hsk.rsvd_certified(A_csr, rank=8, oversample=8, power_iters=2, seed=91)
    res_csr_ch = hsk.rsvd_certified(csr_chunks, rank=8, oversample=8, power_iters=2, seed=91)
    res_den_ch = hsk.rsvd_certified(dense_chunks, rank=8, oversample=8, power_iters=2, seed=91)
    res_coo_ch = hsk.rsvd_certified(
        coo_chunks, rank=8, oversample=8, power_iters=2, shape=(m, n), seed=91
    )

    # CSR row-chunks and Dense row-chunks follow the exact same fused A^T A trajectory as in-memory CSR
    np.testing.assert_allclose(res_csr_ch.S, res_mem.S, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(res_den_ch.S, res_mem.S, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        (res_csr_ch.U * res_csr_ch.S) @ res_csr_ch.V.T,
        (res_mem.U * res_mem.S) @ res_mem.V.T,
        rtol=1e-11,
        atol=1e-11,
    )
    # Unsorted COO chunks converge to the same leading singular values
    np.testing.assert_allclose(res_coo_ch.S[:5], res_mem.S[:5], rtol=2e-2)

    # Single-shot generators / iterators MUST be rejected with ValueError
    with pytest.raises(ValueError):
        hsk.rsvd_certified((blk for blk in csr_chunks), rank=6)
    with pytest.raises(ValueError):
        hsk.rsvd_certified(iter(dense_chunks), rank=6)
    with pytest.raises(ValueError):
        hsk.adaptive_rsvd((blk for blk in dense_chunks), rel_tol=1e-2, max_rank=8)


def test_sketch_svd_result_diagnostics_invalidation_and_pickle_roundtrips():
    rng = np.random.default_rng(71)
    m, n, rank = 90, 70, 6
    A = _make_spectrum_matrix(m, n, np.array([12.0, 8.0, 5.0, 3.0, 1.5, 0.7]), seed=14)

    sk = hsk.StreamingSketch(m, n, rank=rank, oversample=8, seed=123)
    assert sk.last_diagnostics is None
    sk.update_dense(A)
    assert sk.last_diagnostics is None

    res = sk.finalize(rank)
    assert isinstance(res, hsk.SketchSVDResult)
    assert isinstance(res, tuple)
    assert len(res) == 3
    U, S, V = res  # 3-tuple positional unpacking
    assert U.shape == (m, rank) and S.shape == (rank,) and V.shape == (n, rank)

    diag = res.diagnostics
    assert isinstance(diag, hsk.SketchDiagnostics)
    assert diag.residual_frob >= 0.0
    assert diag.cond_psi_q >= 1.0
    assert diag.effective_rcond > 0.0
    assert 1 <= diag.effective_rank <= sk.p.l
    assert sk.last_diagnostics == diag

    # Pickle round-trip on SketchSVDResult preserves .diagnostics and 3-tuple unpacking
    res_rt = pickle.loads(pickle.dumps(res, protocol=pickle.HIGHEST_PROTOCOL))
    assert len(res_rt) == 3
    assert res_rt.diagnostics == diag
    np.testing.assert_array_equal(res_rt.S, res.S)

    # Pickle round-trip on StreamingSketch preserves state, params, and last_diagnostics
    sk_rt = pickle.loads(pickle.dumps(sk, protocol=pickle.HIGHEST_PROTOCOL))
    assert sk_rt.p == sk.p
    assert sk_rt.last_diagnostics == diag
    np.testing.assert_allclose(sk_rt.yt, sk.yt, rtol=0, atol=0)
    np.testing.assert_allclose(sk_rt.w, sk.w, rtol=0, atol=0)

    # Failed mutating call leaves last_diagnostics untouched; valid mutating call resets to None
    with pytest.raises(IndexError):
        sk.update_coo([m + 10], [0], [1.0])
    assert sk.last_diagnostics == diag

    sk.update_coo([0], [0], [0.25])
    assert sk.last_diagnostics is None

    # Refresh diagnostics and test invalidation on clear() and set_state()
    _ = sk.finalize(rank, rcond=1e-10)
    assert sk.last_diagnostics is not None
    assert abs(sk.last_diagnostics.effective_rcond - 1e-10) < 1e-18
    sk.set_state(sk.yt.copy(), sk.w.copy())
    assert sk.last_diagnostics is None
    _ = sk.finalize(rank)
    assert sk.last_diagnostics is not None
    sk.clear()
    assert sk.last_diagnostics is None
    # Empty sketch has rank-deficient Psi*Q*0 vs W=0 or valid PQ; finalize on cleared sketch works cleanly
    empty_res = sk.finalize(rank)
    assert empty_res.diagnostics is not None
    assert empty_res.diagnostics.residual_frob == 0.0

    # RollingFactorStream pickle round-trip
    rfs = hsk.RollingFactorStream(m, n, rank=4, window=3, seed=55)
    for tick in range(4):
        rows = rng.integers(0, m, size=30, dtype=np.int32)
        cols = rng.integers(0, n, size=30, dtype=np.int32)
        vals = rng.standard_normal(30)
        rfs.push(rows, cols, vals)
    rfs_rt = pickle.loads(pickle.dumps(rfs, protocol=pickle.HIGHEST_PROTOCOL))
    assert rfs_rt.ticks_in_window == rfs.ticks_in_window == 3
    assert rfs_rt.total_ticks == rfs.total_ticks == 4
    np.testing.assert_allclose(rfs_rt.singular_values(), rfs.singular_values(), rtol=1e-12)


def test_ergonomics_estimate_sketch_bytes_recommend_topk_and_cuda_guard(monkeypatch):
    sk = hsk.StreamingSketch(200, 150, rank=10, oversample=6, core_factor=4.0, c_factor=8.0, seed=999)
    assert isinstance(sk.p, hsk.SketchParams)

    expected = sk.memory_bytes()
    assert hsk.estimate_sketch_bytes(**sk.p.as_dict()) == expected
    assert hsk.estimate_sketch_bytes(**sk.p.as_dict(), blob=True) == expected + 96
    assert hsk.estimate_sketch_bytes(params=sk.p) == expected
    assert hsk.estimate_sketch_bytes(params=sk.p, blob=True) == expected + 96
    with pytest.raises(ValueError):
        hsk.estimate_sketch_bytes(200, 150, 10, seed=-1)

    # recommend_topk exact verification against dense reference with biases + seen-item masking
    rng = np.random.default_rng(404)
    m, n, r = 50, 40, 5
    U = rng.standard_normal((m, r))
    S = np.array([5.0, 3.0, 2.0, 1.0, 0.5])
    V = rng.standard_normal((n, r))
    u_bias = rng.standard_normal(m)
    i_bias = rng.standard_normal(n)
    gmean = 1.25
    seen = sp.random(m, n, density=0.15, format="csr", random_state=rng)
    uids = np.array([0, 7, 19, 33, 49], dtype=np.int32)

    top_items, top_scores = hsk.recommend_topk(
        U,
        S,
        V,
        uids,
        k=8,
        exclude_csr=seen,
        user_bias=u_bias,
        item_bias=i_bias,
        global_mean=gmean,
        chunk_size=2,
    )
    assert top_items.shape == (len(uids), 8)
    assert top_scores.shape == (len(uids), 8)
    assert top_items.dtype == np.int64

    full_scores = (U[uids] * S) @ V.T + gmean + u_bias[uids, None] + i_bias[None, :]
    for idx_u, u in enumerate(uids):
        row_seen = seen.indices[seen.indptr[u] : seen.indptr[u + 1]]
        full_scores[idx_u, row_seen] = -np.inf
        ref_order = np.argsort(-full_scores[idx_u], kind="stable")[:8]
        np.testing.assert_array_equal(top_items[idx_u], ref_order)
        np.testing.assert_allclose(top_scores[idx_u], full_scores[idx_u, ref_order], rtol=1e-12)

    # Exercise the missing-extension guard even on CUDA-enabled installations.
    def _missing_cuda():
        raise RuntimeError("The optional hsk_cuda extension is not installed.")

    with monkeypatch.context() as mp:
        mp.setattr(_eng, "_get_cuda_module", _missing_cuda)
        for call in (
            lambda: hsk.StreamingSketch(20, 20, rank=4, device="cuda"),
            lambda: hsk.RollingFactorStream(20, 20, rank=4, window=2, device="cuda"),
            lambda: hsk.rsvd_certified(np.eye(20), rank=4, device="cuda"),
            lambda: hsk.adaptive_rsvd(np.eye(20), rel_tol=0.1, max_rank=4, device="cuda"),
        ):
            with pytest.raises(RuntimeError, match="hsk_cuda"):
                call()


def test_hsk_test_matrix_parity_across_input_types():
    """test_matrix='hsk' produces identical singular values across dense, CSR, chunks, and LinearOperator."""
    rng = np.random.default_rng(321)
    m, n = 120, 80
    A_csr = sp.random(m, n, density=0.12, format="csr", random_state=rng, dtype=np.float64)
    A_dense = A_csr.toarray()
    chunks = [A_dense[:40], A_dense[40:80], A_dense[80:]]
    linop = spla.aslinearoperator(A_dense)

    res_dense = hsk.rsvd_certified(
        A_dense, rank=6, oversample=6, power_iters=2, test_matrix="hsk", c_factor=8.0, seed=19
    )
    res_csr = hsk.rsvd_certified(
        A_csr, rank=6, oversample=6, power_iters=2, test_matrix="hsk", c_factor=8.0, seed=19
    )
    res_chunks = hsk.rsvd_certified(
        chunks, rank=6, oversample=6, power_iters=2, test_matrix="hsk", c_factor=8.0, seed=19
    )
    res_linop = hsk.rsvd_certified(
        linop, rank=6, oversample=6, power_iters=2, test_matrix="hsk", c_factor=8.0, seed=19
    )
    np.testing.assert_allclose(res_csr.S, res_dense.S, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(res_chunks.S, res_dense.S, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(res_linop.S, res_dense.S, rtol=1e-3, atol=1e-3)


def test_native_and_numpy_estimator_parity(monkeypatch):
    """C++ native spectral/residual estimators match pure-NumPy reference (dense & CSR, left & right)."""
    rng = np.random.default_rng(707)
    m, n, k = 100, 70, 5
    A_dense = _make_spectrum_matrix(m, n, np.geomspace(15.0, 0.05, 25), seed=41)
    A_csr = sp.random(m, n, density=0.15, format="csr", random_state=rng, dtype=np.float64)

    res_d = hsk.rsvd_certified(A_dense, rank=k, oversample=6, power_iters=2, seed=7)
    res_s = hsk.rsvd_certified(A_csr, rank=k, oversample=6, power_iters=2, seed=7)

    # Compare current backend against explicit pure-NumPy fallback
    for mat, res in ((A_dense, res_d), (A_csr, res_s)):
        sn_cur = hsk.spectral_norm_estimate(mat, iters=12, seed=3)
        rn_l_cur = hsk.residual_norm_estimate(mat, res.U, r=10, seed=7, right=False)
        rn_r_cur = hsk.residual_norm_estimate(mat, res.V, r=10, seed=7, right=True)
        rs_l_cur = hsk.residual_spectral_estimate(mat, res.U, iters=15, seed=11, right=False)
        rs_r_cur = hsk.residual_spectral_estimate(mat, res.V, iters=15, seed=11, right=True)

        with monkeypatch.context() as mp:
            mp.setattr(_eng, "_native", None)
            sn_np = hsk.spectral_norm_estimate(mat, iters=12, seed=3)
            rn_l_np = hsk.residual_norm_estimate(mat, res.U, r=10, seed=7, right=False)
            rn_r_np = hsk.residual_norm_estimate(mat, res.V, r=10, seed=7, right=True)
            rs_l_np = hsk.residual_spectral_estimate(mat, res.U, iters=15, seed=11, right=False)
            rs_r_np = hsk.residual_spectral_estimate(mat, res.V, iters=15, seed=11, right=True)

        np.testing.assert_allclose(sn_cur, sn_np, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(rn_l_cur, rn_l_np, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(rn_r_cur, rn_r_np, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(rs_l_cur, rs_l_np, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(rs_r_cur, rs_r_np, rtol=1e-11, atol=1e-11)


def test_rsvd_certified_cuda_unsupported_kwargs_raise(monkeypatch):
    """rsvd_certified(..., device='cuda') rejects unsupported kwargs with ValueError."""
    monkeypatch.setattr(_eng, "_get_cuda_module", lambda: object())
    A = np.eye(16)
    sk = hsk.StreamingSketch(16, 16, rank=4, seed=1)
    with pytest.raises(ValueError, match="init_sketch"):
        hsk.rsvd_certified(A, rank=4, device="cuda", init_sketch=sk)
    with pytest.raises(ValueError, match="test_matrix"):
        hsk.rsvd_certified(A, rank=4, device="cuda", test_matrix="hsk")
    with pytest.raises(ValueError, match="test_matrix"):
        hsk.rsvd_certified(A, rank=4, device="cuda", test_matrix="rademacher", c_factor=16.0)
    # Column means are accepted by CUDA dispatch and handed to its implicit-centering path.
    calls = []
    col_mean = np.arange(16, dtype=np.float64) / 10.0
    A_before = A.copy()

    class _Cuda:
        def pipelined_block_krylov_stream(self, m, n, tile_rows, fill, *args):
            calls.append((fill(0, 0, m), fill(0, 0, m)))
            return np.eye(m, 2), np.ones(2), np.eye(n, 2)

    monkeypatch.setattr(_eng, "_get_cuda_module", lambda: _Cuda())
    result = hsk.rsvd_certified(A, rank=2, oversample=0, device="cuda", col_mean=col_mean)
    assert result.S.shape == (2,)
    np.testing.assert_array_equal(A, A_before)
    np.testing.assert_array_equal(calls[0][0], A_before - col_mean[None, :])
    np.testing.assert_array_equal(calls[0][1], calls[0][0])


def test_rsvd_certified_cuda_csr_dispatch_does_not_densify(monkeypatch):
    scipy = pytest.importorskip("scipy.sparse")
    A = scipy.csr_matrix(np.arange(30, dtype=np.float64).reshape(6, 5))
    monkeypatch.setattr(scipy.csr_matrix, "toarray",
                        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("toarray called")))
    captured = {}

    class _Cuda:
        def pipelined_block_krylov_csr(self, m, n, indptr, indices, values, rank,
                                       oversample, power_iters, method, seed, compute_u,
                                       tile_rows, col_mean):
            captured.update(m=m, n=n, indptr=indptr, indices=indices, values=values,
                            col_mean=col_mean, tile_rows=tile_rows)
            return np.eye(m, 2), np.ones(2), np.eye(n, 2)

    monkeypatch.setattr(_eng, "_get_cuda_module", lambda: _Cuda())
    mu = A.mean(axis=0).A1
    result = hsk.rsvd_certified(A, rank=2, oversample=0, device="cuda", col_mean=mu)
    assert result.S.shape == (2,)
    assert captured["m"] == 6 and captured["n"] == 5
    assert captured["col_mean"] is mu


def test_rolling_factor_stream_rebuild_o17_single_update_coo(monkeypatch):
    """O17: RollingFactorStream.rebuild() concatenates retained window into one update_coo call."""
    rng = np.random.default_rng(19)
    rfs = hsk.RollingFactorStream(40, 30, rank=4, window=5, seed=7)
    for _ in range(5):
        rfs.push(rng.integers(0, 40, size=25), rng.integers(0, 30, size=25), rng.standard_normal(25))
    yt_before = rfs.sketch.yt.copy()
    w_before = rfs.sketch.w.copy()

    calls = []
    orig_update_coo = rfs.sketch.update_coo

    def _spy(I, J, V, scale=1.0):
        calls.append(len(I))
        return orig_update_coo(I, J, V, scale=scale)

    monkeypatch.setattr(rfs.sketch, "update_coo", _spy)
    rfs.rebuild()
    assert calls == [125]
    np.testing.assert_allclose(rfs.sketch.yt, yt_before, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(rfs.sketch.w, w_before, rtol=1e-12, atol=1e-12)
