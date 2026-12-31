"""v0.3.1 regressions, one numbered row per fix.

Each row has at least one test that fails on v0.3.0; the rest pin behaviour the fixes must keep.
Tests that take the ``backend`` fixture run against NumPy and, when it is built, ``hsk_native``.
This file may skip, so it is kept out of ``tests/test_ml_*.py`` (that CI job forbids skips).
"""
from __future__ import annotations

import importlib
import json
import math
import os
import pickle
import subprocess
import sys
import warnings

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from hsk import engine
from hsk import nystrom as ny
from hsk.ml import sklearn as hs
from hsk.ml.sklearn import HSKDriftDetector, HSKPCA, HSKTruncatedSVD


def _load_native():
    for name in ("hsk.hsk_native", "hsk_native"):
        try:
            return importlib.import_module(name)
        except ImportError:
            pass
    return None


@pytest.fixture(params=["numpy", "native"])
def backend(request, monkeypatch):
    """Run against both CPU implementations, whatever HSK_BACKEND says."""
    mod = None
    if request.param == "native":
        mod = _load_native()
        if mod is None:
            pytest.skip("hsk_native not built")
    cls = engine._NumpyStreaming if mod is None else engine._NativeStreaming
    monkeypatch.setattr(engine, "_native", mod)
    monkeypatch.setattr(engine, "StreamingSketch", cls)
    monkeypatch.setattr(hs, "StreamingSketch", cls)
    return request.param


@pytest.fixture
def native_module(monkeypatch):
    mod = _load_native()
    if mod is None:
        pytest.skip("hsk_native not built")
    monkeypatch.setattr(engine, "_native", mod)
    return mod


def _slow_decay(m=90, n=70, seed=5):
    rng = np.random.default_rng(seed)
    U, _ = np.linalg.qr(rng.standard_normal((m, n)))
    V, _ = np.linalg.qr(rng.standard_normal((n, n)))
    return (U * np.linspace(30.0, 1.0, n)) @ V.T


def _low_rank(rows, n, r, seed):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((rows, r)) @ rng.standard_normal((r, n))


def _sv(X, k):
    return np.linalg.svd(X, compute_uv=False)[:k]


# ---------------------------------------------------------------------------
# Row 1: certificate probes must be independent of the test matrix
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("compute_u", [True, False])
@pytest.mark.parametrize("test_matrix", ["gaussian", "rademacher", "hsk"])
def test_row1_certificate_bounds_true_error_for_every_seed(backend, compute_u, test_matrix):
    """Rank >= 10, so that a shared stream would put all ten probe columns inside range(Q)."""
    A = _slow_decay()
    worst = math.inf
    for seed in range(64):
        U, S, V, cert = engine.rsvd_certified(
            A, 12, oversample=0, power_iters=0, seed=seed, compute_u=compute_u, test_matrix=test_matrix)
        resid = A - U @ (U.T @ A) if compute_u else A - (A @ V) @ V.T
        true_err = float(np.linalg.norm(resid, 2))
        assert cert >= true_err, f"seed={seed}: certificate {cert:.3e} < true error {true_err:.3e}"
        worst = min(worst, cert / true_err)
    assert worst > 1.0


@pytest.mark.parametrize("make", ["linop", "csr", "chunks"])
def test_row1_certificate_seed7_on_every_input_kind(backend, make):
    A = _slow_decay()
    src = {"linop": lambda: spla.aslinearoperator(A), "csr": lambda: sp.csr_matrix(A),
           "chunks": lambda: [A[:40], A[40:]]}[make]()
    kw = {"shape": A.shape} if make == "chunks" else {}
    U, _, _, cert = engine.rsvd_certified(src, 12, oversample=0, power_iters=0, seed=7, **kw)
    assert cert >= np.linalg.norm(A - U @ (U.T @ A), 2)


def test_row1_adaptive_rigorous_does_not_stop_on_a_false_certificate(backend):
    A = _slow_decay()
    norm = np.linalg.norm(A, 2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        res = engine.adaptive_rsvd(A, rel_tol=0.5, max_rank=70, oversample=0, power_iters=0,
                                   seed=7, rigorous=True)
    true_err = np.linalg.norm(A - res.U @ (res.U.T @ A), 2)
    assert res.bound >= true_err - 1e-14 * 70 * norm   # at full rank both are zero up to rounding
    assert true_err <= 0.5 * norm * 1.01


@pytest.mark.parametrize("right", [False, True])
@pytest.mark.parametrize("make", [np.asarray, sp.csr_matrix, spla.aslinearoperator])
def test_row1_public_estimators_accept_the_solver_seed(backend, make, right):
    """Passing one seed to every call, as users do, must not put the probes inside range(Q)."""
    A = _slow_decay()
    for seed in (3, 7, 11, 42):
        r = engine.rsvd_certified(A, 12, oversample=0, power_iters=0, seed=seed)
        true_err = np.linalg.norm(A - (A @ r.V) @ r.V.T if right else A - r.U @ (r.U.T @ A), 2)
        Q = r.V if right else r.U
        assert engine.residual_norm_estimate(make(A), Q, seed=seed, right=right) >= true_err
        # one step, because later ones amplify rounding noise until it finds the residual anyway
        assert engine.residual_spectral_estimate(make(A), Q, iters=1, seed=seed, right=right) > 0.1 * true_err


def test_row1_native_and_numpy_certificates_agree(native_module, monkeypatch):
    A = _slow_decay()
    for seed in (0, 7, 11, 2**64 - 1):
        for compute_u in (True, False):
            certs = []
            for mod in (native_module, None):
                monkeypatch.setattr(engine, "_native", mod)
                certs.append(engine.rsvd_certified(A, 6, oversample=2, power_iters=1, seed=seed,
                                                   compute_u=compute_u).certified_err)
            assert certs[0] == pytest.approx(certs[1], rel=1e-9)


def test_row1_rank_drop_columns_never_reuse_the_test_matrix(monkeypatch):
    monkeypatch.setattr(engine, "_native", None)
    seeds = []
    real = engine.fill_gaussian_splitmix64
    monkeypatch.setattr(engine, "fill_gaussian_splitmix64",
                        lambda count, seed: (seeds.append(int(seed) & (2**64 - 1)), real(count, seed))[1])
    A = _low_rank(60, 50, 3, 1)
    for user_seed in (0, 7, 42):
        seeds.clear()
        U, S, V, _ = engine.rsvd_certified(A, 8, oversample=2, power_iters=3, seed=user_seed)
        assert seeds[0] == user_seed                       # the test matrix itself
        assert len(seeds) > 3, "expected rank-drop replacement columns"
        assert user_seed not in seeds[1:], "a replacement column repeats test-matrix column 0"
        assert len(set(seeds)) == len(seeds), "two replacement columns share a stream"
        np.testing.assert_allclose(V.T @ V, np.eye(8), atol=1e-12)
        np.testing.assert_allclose(S[:3], _sv(A, 3), rtol=1e-10)


# ---------------------------------------------------------------------------
# Row 2: checkpoints must record which RNG built them
# ---------------------------------------------------------------------------
def _edit_sidecar(path, **changes):
    meta_p = str(path) + ".hsk.json"
    with open(meta_p) as f:
        meta = json.load(f)
    for key, val in changes.items():
        if val is None:
            meta.pop(key, None)
        else:
            meta[key] = val
    with open(meta_p, "w") as f:
        json.dump(meta, f)
    return meta


def test_row2_sidecar_records_rng_and_rejects_the_other_backend(backend, tmp_path):
    cls = engine.StreamingSketch
    own, other = ("pcg64", "splitmix64") if backend == "numpy" else ("splitmix64", "pcg64")
    X = _low_rank(40, 30, 3, 2)
    sk = cls.create_memmap(tmp_path / "a", 40, 30, 4)
    sk.update_dense(X)
    sk.close()
    del sk
    assert _edit_sidecar(tmp_path / "a")["rng"] == own
    re = cls.open_memmap(tmp_path / "a")
    np.testing.assert_allclose(re.finalize(3).S, _sv(X, 3), rtol=1e-9)
    del re

    _edit_sidecar(tmp_path / "a", rng=other)
    with pytest.raises(ValueError, match="rng"):
        cls.open_memmap(tmp_path / "a")


def test_row2_untagged_sidecar_needs_an_explicit_choice(backend, tmp_path):
    cls = engine.StreamingSketch
    own, other = ("pcg64", "splitmix64") if backend == "numpy" else ("splitmix64", "pcg64")
    cls.create_memmap(tmp_path / "a", 20, 12, 3).close()
    _edit_sidecar(tmp_path / "a", rng=None)
    with pytest.raises(ValueError, match="rng"):
        cls.open_memmap(tmp_path / "a")
    with pytest.raises(ValueError, match="rng"):
        cls.open_memmap(tmp_path / "a", rng=other)
    with pytest.raises(ValueError, match="rng"):
        cls.open_memmap(tmp_path / "a", rng="mt19937")
    cls.open_memmap(tmp_path / "a", rng=own).close()


def test_row2_sparsestack_is_portable_across_backends(backend, tmp_path):
    cls = engine.StreamingSketch
    X = _low_rank(40, 30, 3, 2)
    sk = cls.create_memmap(tmp_path / "a", 40, 30, 4, sketch_family="sparsestack")
    sk.update_dense(X)
    sk.close()
    del sk
    for tag in ("pcg64", "splitmix64", None):  # both backends hash SparseStack with SplitMix64
        _edit_sidecar(tmp_path / "a", rng=tag)
        re = cls.open_memmap(tmp_path / "a")
        np.testing.assert_allclose(re.finalize(3).S, _sv(X, 3), rtol=1e-9)
        del re


def test_row2_set_state_checks_the_rng_when_told(backend):
    own, other = ("pcg64", "splitmix64") if backend == "numpy" else ("splitmix64", "pcg64")
    a = engine.StreamingSketch(20, 12, 3)
    a.update_dense(_low_rank(20, 12, 2, 3))
    assert a.rng == own
    b = engine.StreamingSketch(20, 12, 3)
    before = np.array(b.yt)
    with pytest.raises(ValueError, match="rng"):
        b.set_state(a.yt, a.w, rng=other)
    np.testing.assert_array_equal(b.yt, before)
    b.set_state(a.yt, a.w, rng=a.rng)
    np.testing.assert_array_equal(b.yt, a.yt)


def test_row2_numpy_checkpoint_is_rejected_by_native(native_module, tmp_path):
    X = _low_rank(40, 30, 3, 2)
    sk = engine._NumpyStreaming.create_memmap(tmp_path / "np", 40, 30, 4)
    sk.update_dense(X)
    sk.close()
    del sk
    with pytest.raises(ValueError, match="rng"):
        engine._NativeStreaming.open_memmap(tmp_path / "np")
    sk = engine._NativeStreaming.create_memmap(tmp_path / "nat", 40, 30, 4)
    sk.update_dense(X)
    sk.close()
    del sk
    with pytest.raises(ValueError, match="rng"):
        engine._NumpyStreaming.open_memmap(tmp_path / "nat")


def test_row2_unpickled_pca_does_not_mix_backends(native_module, monkeypatch):
    """The centering probe came from the active backend, not the pickled one."""
    X = _low_rank(60, 24, 3, 11) + 5.0

    def use(mod):
        cls = engine._NumpyStreaming if mod is None else engine._NativeStreaming
        monkeypatch.setattr(engine, "_native", mod)
        monkeypatch.setattr(engine, "StreamingSketch", cls)
        monkeypatch.setattr(hs, "StreamingSketch", cls)

    use(None)
    blob = pickle.dumps(HSKPCA(5, mode="streaming", n_rows=60).partial_fit(X[:30]))
    use(native_module)
    est = pickle.loads(blob).partial_fit(X[30:])
    np.testing.assert_allclose(est.singular_values_[:3], _direct_sv(HSKPCA, X, 3), rtol=1e-8)


# ---------------------------------------------------------------------------
# Row 3: row IDs in HSKTruncatedSVD / HSKPCA
# ---------------------------------------------------------------------------
def _direct_sv(kind, X, k):
    return _sv(X - X.mean(axis=0) if kind is HSKPCA else X, k)


def _ml_batches():
    X = _low_rank(60, 24, 3, 11)
    return X[:20], X[20:40], X[40:]


ESTIMATORS = [HSKTruncatedSVD, HSKPCA]


@pytest.mark.parametrize("kind", ESTIMATORS)
def test_row3_new_rows_do_not_land_on_live_ones_after_unlearn(backend, kind):
    X1, X2, X3 = _ml_batches()
    est = kind(5, mode="streaming", n_rows=80)
    est.partial_fit(X1).partial_fit(X2)
    est.unlearn(X1, row_ids=np.arange(20))
    est.partial_fit(X3)
    live = np.vstack((X2, X3))
    np.testing.assert_allclose(est.singular_values_[:3], _direct_sv(kind, live, 3), rtol=1e-8)
    assert est.n_samples_seen_ == 40


@pytest.mark.parametrize("fmt", ["dense", "csr"])
def test_row3_folded_rows_do_not_collide_after_unlearn(backend, fmt):
    X1, X2, X3 = _ml_batches()
    conv = sp.csr_matrix if fmt == "csr" else np.asarray
    est = HSKTruncatedSVD(5, mode="streaming", row_buckets=4096)
    ref = HSKTruncatedSVD(5, mode="streaming", row_buckets=4096)
    est.partial_fit(conv(X1)).partial_fit(conv(X2))
    est.unlearn(conv(X1), row_ids=np.arange(20)).partial_fit(conv(X3))
    ref.partial_fit(conv(np.vstack((X2, X3))), row_ids=np.arange(20, 60))
    np.testing.assert_allclose(est.singular_values_, ref.singular_values_, rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("fmt", ["dense", "csr"])
def test_row3_folded_estimator_can_unlearn_part_of_a_batch(backend, fmt):
    """v0.3.0 stored dense rows in the wrong buckets unless two of them shared one."""
    X, _, _ = _ml_batches()
    conv = sp.csr_matrix if fmt == "csr" else np.asarray
    est = HSKTruncatedSVD(5, mode="streaming", row_buckets=4096).partial_fit(conv(X), row_ids=np.arange(20))
    est.unlearn(conv(X[5:10]), row_ids=np.arange(5, 10))
    np.testing.assert_allclose(est.singular_values_[:3], _sv(X[np.r_[0:5, 10:20]], 3), rtol=1e-8)


def test_row3_dense_and_sparse_folding_store_the_same_state(backend):
    X, _, _ = _ml_batches()
    for ids in (np.arange(20), np.arange(20)[::-1] * 977):
        a, b = (HSKTruncatedSVD(5, mode="streaming", row_buckets=4096).partial_fit(M, row_ids=ids)
                for M in (X, sp.csr_matrix(X)))
        np.testing.assert_allclose(a.sketch_.yt, b.sketch_.yt, atol=1e-12)
        np.testing.assert_allclose(a.sketch_.w, b.sketch_.w, atol=1e-12)


@pytest.mark.parametrize("kind", ESTIMATORS)
def test_row3_streaming_fit_then_partial_fit_after_unlearn(backend, kind):
    X1, X2, _ = _ml_batches()
    est = kind(5, mode="streaming").fit(np.vstack((X1, X2)))
    est.unlearn(X1, row_ids=np.arange(20))
    with pytest.raises(IndexError):                 # rows 40..59 do not fit; v0.3.0 reused 20..39
        est.partial_fit(X1)
    np.testing.assert_allclose(est.singular_values_[:3], _direct_sv(kind, X2, 3), rtol=1e-8)
    est.partial_fit(X1, row_ids=np.arange(20))      # explicit reuse of freed IDs stays allowed
    np.testing.assert_allclose(
        est.singular_values_[:3], _direct_sv(kind, np.vstack((X1, X2)), 3), rtol=1e-8)


@pytest.mark.parametrize("kind", ESTIMATORS)
def test_row3_merging_two_default_workers_is_rejected(backend, kind):
    X1, X2, _ = _ml_batches()
    a, b = kind(5, mode="streaming", n_rows=60), kind(5, mode="streaming", n_rows=60)
    a.partial_fit(X1)
    b.partial_fit(X2)
    before = np.array(a.singular_values_)
    with pytest.raises(ValueError, match="overlap"):
        a.merge(b)
    np.testing.assert_array_equal(a.singular_values_, before)
    assert a.n_samples_seen_ == 20


@pytest.mark.parametrize("kind", ESTIMATORS)
def test_row3_merging_disjoint_workers_matches_direct_svd(backend, kind):
    X1, X2, X3 = _ml_batches()
    a, b = kind(5, mode="streaming", n_rows=80), kind(5, mode="streaming", n_rows=80)
    a.partial_fit(X1)
    b.partial_fit(X2, row_ids=np.arange(20, 40))
    a.merge(b)
    np.testing.assert_allclose(
        a.singular_values_[:3], _direct_sv(kind, np.vstack((X1, X2)), 3), rtol=1e-8)
    a.partial_fit(X3)                                # default IDs continue past both workers
    np.testing.assert_allclose(
        a.singular_values_[:3], _direct_sv(kind, np.vstack((X1, X2, X3)), 3), rtol=1e-8)


@pytest.mark.parametrize("kind", ESTIMATORS)
def test_row3_unlearn_without_ids_is_refused_once_ambiguous(backend, kind):
    X1, X2, _ = _ml_batches()
    est = kind(5, mode="streaming", n_rows=60).partial_fit(X1)
    est.partial_fit(X2)
    before = np.array(est.singular_values_)
    with pytest.raises(ValueError, match="row_ids"):
        est.unlearn(X2)
    np.testing.assert_array_equal(est.singular_values_, before)
    est.unlearn(X2, row_ids=np.arange(20, 40))
    np.testing.assert_allclose(est.singular_values_[:3], _direct_sv(kind, X1, 3), rtol=1e-8)


@pytest.mark.parametrize("kind", ESTIMATORS)
def test_row3_unlearn_without_ids_still_works_for_a_single_batch(backend, kind):
    X1, X2, _ = _ml_batches()
    est = kind(5, mode="streaming").fit(np.vstack((X1, X2)))
    est.unlearn(X1)                                  # rows 0..19 of the only batch
    np.testing.assert_allclose(est.singular_values_[:3], _direct_sv(kind, X2, 3), rtol=1e-8)


@pytest.mark.parametrize("kind", ESTIMATORS)
def test_row3_row_tracking_survives_pickle(backend, kind):
    X1, X2, X3 = _ml_batches()
    est = kind(5, mode="streaming", n_rows=80).partial_fit(X1).partial_fit(X2)
    est.unlearn(X1, row_ids=np.arange(20))
    est = pickle.loads(pickle.dumps(est))
    with pytest.raises(ValueError, match="row_ids"):
        est.unlearn(X2)
    est.partial_fit(X3)
    np.testing.assert_allclose(
        est.singular_values_[:3], _direct_sv(kind, np.vstack((X2, X3)), 3), rtol=1e-8)


@pytest.mark.parametrize("kind", ESTIMATORS)
def test_row3_unlearn_rejects_rows_that_are_not_held(backend, kind):
    X1, X2, _ = _ml_batches()
    est = kind(5, mode="streaming", n_rows=60).partial_fit(X1)
    before = np.array(est.singular_values_)
    for ids in (np.arange(20, 40), np.arange(10, 30), np.r_[np.arange(19), 0]):
        with pytest.raises(ValueError, match="row_ids"):
            est.unlearn(X1, row_ids=ids)
    np.testing.assert_array_equal(est.singular_values_, before)
    assert est.n_samples_seen_ == 20
    est.partial_fit(X2, row_ids=np.arange(20))       # adding to a live row again is still allowed ...
    est.unlearn(X2, row_ids=np.arange(20))           # ... and is undone separately
    np.testing.assert_allclose(est.singular_values_[:3], _direct_sv(kind, X1, 3), rtol=1e-8)
    est.unlearn(X1, row_ids=np.arange(20))
    with pytest.raises(ValueError, match="row_ids"):
        est.unlearn(X1, row_ids=np.arange(20))


@pytest.mark.parametrize("kind", ESTIMATORS)
def test_row3_rejected_first_batch_leaves_the_estimator_unfitted(backend, kind):
    X1, X2, _ = _ml_batches()
    est = kind(5, mode="streaming", n_rows=60)
    bad = X1.copy()
    bad[3, 3] = np.nan
    for X, ids, err in ((bad, None, ValueError), (X1, np.arange(19), ValueError), (X1, np.arange(50, 70), IndexError)):
        with pytest.raises(err):
            est.partial_fit(X, row_ids=ids)
    est.n_rows = 45                                  # the failed calls must not have fixed the sketch size
    est.partial_fit(X2[:, :10])
    assert est.n_features_in_ == 10 and est.n_samples_seen_ == 20
    np.testing.assert_allclose(est.singular_values_[:3], _direct_sv(kind, X2[:, :10], 3), rtol=1e-8)


def _as_saved_by_v030(est):
    old = type(est).__new__(type(est))
    old.__setstate__({k: v for k, v in est.__getstate__().items()
                      if k not in ("_next_row_id", "_sole_batch_rows", "_rows")})
    return old


def test_row3_estimators_pickled_by_v030_never_guess_row_ids(backend):
    X1, X2, X3 = _ml_batches()
    old = _as_saved_by_v030(HSKTruncatedSVD(5, mode="streaming", n_rows=80).partial_fit(X1).partial_fit(X2))
    with pytest.raises(ValueError, match="v0.3.0"):
        old.partial_fit(X3)
    with pytest.raises(ValueError, match="row_ids"):
        old.unlearn(X1)
    old.unlearn(X1, row_ids=np.arange(20)).partial_fit(X3, row_ids=np.arange(40, 60))
    np.testing.assert_allclose(old.singular_values_[:3], _sv(np.vstack((X2, X3)), 3), rtol=1e-8)
    other = HSKTruncatedSVD(5, mode="streaming", n_rows=80).partial_fit(X1, row_ids=np.arange(60, 80))
    with pytest.warns(RuntimeWarning, match="cannot check"):
        old.merge(other)

    folded = _as_saved_by_v030(HSKTruncatedSVD(5, mode="streaming", row_buckets=4096).partial_fit(X1))
    with pytest.raises(RuntimeError, match="v0.3.0"):
        folded.unlearn(X1, row_ids=np.arange(20))

    pca = _as_saved_by_v030(HSKPCA(5, mode="streaming", n_rows=80).partial_fit(X1).partial_fit(X2))
    pca.partial_fit(X3)                              # its reference counts do record the live rows
    np.testing.assert_allclose(pca.singular_values_[:3], _direct_sv(HSKPCA, np.vstack((X1, X2, X3)), 3), rtol=1e-8)


def test_row3_folded_row_tracking_is_bounded(backend, monkeypatch):
    monkeypatch.setattr(hs, "_MAX_ID_BREAKS", 50)
    X1, X2, _ = _ml_batches()
    a, b = (HSKTruncatedSVD(5, mode="streaming", row_buckets=4096) for _ in range(2))
    a.partial_fit(X1).partial_fit(X2)                # contiguous IDs stay one run
    assert a._rows.size == 2
    b.partial_fit(np.vstack((X1, X2)), row_ids=1000 + 2 * np.arange(40))
    assert b._rows is None
    with pytest.warns(RuntimeWarning, match="cannot check"):
        a.merge(b)


# ---------------------------------------------------------------------------
# Row 5: PCG may only report CONVERGED on the true residual
# ---------------------------------------------------------------------------
def _pcg_problem(n, p=None):
    X = np.random.default_rng(0).standard_normal((n, 3))
    return X, np.random.default_rng(1).standard_normal(n if p is None else (n, p))


def _true_rel_residual(X, B, alpha, lam, gamma=0.05, kernel="rbf"):
    R = B - ny.implicit_kernel_matmul(X, alpha, gamma=gamma, kernel=kernel) - lam * alpha
    return np.linalg.norm(R / np.linalg.norm(B, axis=0), axis=0)


@pytest.mark.parametrize("n,lam,precondition", [
    (200, 1e-5, False), (200, 1e-5, True), (200, 1e-7, True), (300, 1e-4, True), (300, 1e-6, True), (300, 1e-8, True)])
def test_row5_converged_means_the_true_residual_meets_tol(backend, n, lam, precondition):
    X, b = _pcg_problem(n)
    f = ny.implicit_nystrom_fit(X, gamma=0.05, rank=40, seed=1) if precondition else None
    r = ny.nystrom_pcg_solve(X, b, lam, gamma=0.05, tol=1e-10, max_iters=3000, factors=f)
    true_rel = float(_true_rel_residual(X, b, r.alpha, lam))
    assert r.rel_residual == pytest.approx(true_rel, rel=0.05), "the reported residual is not the true one"
    assert r.status == (ny.PcgStatus.CONVERGED if r.rel_residual <= 1e-10 else ny.PcgStatus.MAX_ITERS)
    assert r.iters <= 3000


def test_row5_restart_recovers_a_reachable_tolerance(backend):
    """The recursion alone stops at 1.04e-10 here; one restart reaches 1e-10."""
    X, b = _pcg_problem(300)
    f = ny.implicit_nystrom_fit(X, gamma=0.05, rank=40, seed=1)
    r = ny.nystrom_pcg_solve(X, b, 1e-4, gamma=0.05, tol=1e-10, max_iters=500, factors=f)
    assert r.status == ny.PcgStatus.CONVERGED
    assert float(_true_rel_residual(X, b, r.alpha, 1e-4)) <= 1.001e-10


def test_row5_unreachable_tolerance_reports_the_true_value_per_column(backend):
    X, B = _pcg_problem(200, 4)
    B[:, 1] = 0.0
    B[:, 2] *= 1e-150
    B[:, 3] *= 1e150
    lam = 1e-6
    f = ny.implicit_nystrom_fit(X, gamma=0.05, rank=40, seed=1)
    r = ny.nystrom_pcg_solve_batched(X, B, lam, gamma=0.05, tol=1e-14, max_iters=1500, factors=f)
    st = ny.PcgStatus
    assert r.status == st.MAX_ITERS
    assert r.col_status == (st.MAX_ITERS, st.ZERO_RHS, st.MAX_ITERS, st.MAX_ITERS)
    live = [0, 2, 3]
    # Same batch as the solver: near the rounding limit, BLAS kernels can round 1% apart for other widths.
    R = B - ny.implicit_kernel_matmul(X, r.alpha, gamma=0.05) - lam * r.alpha
    true_rel = np.linalg.norm(R[:, live] / np.linalg.norm(B[:, live], axis=0), axis=0)
    np.testing.assert_allclose(r.col_rel_residual[live], true_rel, rtol=0.05)
    assert (r.col_rel_residual[live] > 1e-14).all() and r.col_rel_residual[1] == 0.0
    assert r.rel_residual == float(r.col_rel_residual.max())
    assert r.iters <= 1500 and (r.col_iters <= 1500).all()
    np.testing.assert_array_equal(r.alpha[:, 1], 0.0)


def test_row5_one_column_missing_tol_does_not_disturb_the_others(backend):
    """A column that already passed its true-residual check keeps its answer while another restarts."""
    X, B = _pcg_problem(300, 3)
    f = ny.implicit_nystrom_fit(X, gamma=0.05, rank=40, seed=1)
    r = ny.nystrom_pcg_solve_batched(X, B, 1e-4, gamma=0.05, tol=1e-10, max_iters=500, factors=f)
    true_rel = _true_rel_residual(X, B, r.alpha, 1e-4)
    np.testing.assert_allclose(r.col_rel_residual, true_rel, rtol=0.05)
    assert r.status == ny.PcgStatus.CONVERGED and (true_rel <= 1.001e-10).all()


# ---------------------------------------------------------------------------
# Row 9: non-finite state must never be finalized, loaded or merged (native)
# ---------------------------------------------------------------------------
def _attached_native(m=20, n=12, rank=3, family="hybrid"):
    p = engine._Params(m, n, rank, sketch_family=family)
    yt = np.zeros((p.l, p.m), order="F")
    w = np.zeros((p.s, p.n), order="F")
    sk = engine._NativeStreaming(m, n, rank, sketch_family=family, yt=yt, w=w)
    sk.update_dense(_low_rank(m, n, 2, 3))
    return sk, yt, w


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("where", ["yt", "w"])
@pytest.mark.parametrize("family", ["hybrid", "sparsestack"])
def test_row9_native_rejects_non_finite_state(native_module, bad, where, family):
    sk, yt, w = _attached_native(family=family)
    good, gyt, gw = _attached_native(family=family)
    (yt if where == "yt" else w)[1, 2] = bad
    blob = sk.to_bytes()                             # valid checksum, non-finite payload
    keep_yt, keep_w = gyt.copy(), gw.copy()

    with pytest.raises(ValueError, match="finite"):
        sk.finalize(2)
    with pytest.raises(ValueError, match="finite"):
        good.merge(sk)
    with pytest.raises(ValueError, match="finite"):
        good.merge_bytes(blob)
    with pytest.raises(ValueError, match="finite"):
        good.load_bytes(blob)
    with pytest.raises(ValueError, match="finite"):
        engine._NativeStreaming.from_bytes(blob)
    np.testing.assert_array_equal(gyt, keep_yt)
    np.testing.assert_array_equal(gw, keep_w)


def test_row9_native_merge_overflow_is_atomic(native_module):
    a, ayt, aw = _attached_native()
    b, byt, bw = _attached_native()
    ayt[:] = 1.0
    aw[:] = 1.0
    byt[:] = 1.0
    bw[:] = 1.0
    aw[-1, -1] = bw[-1, -1] = 1.7e308                # finite inputs, non-finite sum in the last entry
    keep_yt, keep_w = ayt.copy(), aw.copy()
    for op in (lambda: a.merge(b), lambda: a.merge_bytes(b.to_bytes())):
        with pytest.raises(ValueError, match="finite"):
            op()
        np.testing.assert_array_equal(ayt, keep_yt)
        np.testing.assert_array_equal(aw, keep_w)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
@pytest.mark.parametrize("where", ["Yt", "W"])
def test_row9_numpy_rejects_non_finite_state(bad, where):
    sk, good = (engine._NumpyStreaming(20, 12, 3) for _ in range(2))
    for s in (sk, good):
        s.update_dense(_low_rank(20, 12, 2, 3))
    getattr(sk, where)[1, 2] = bad
    keep = np.array(getattr(good, where))
    with pytest.raises(ValueError, match="finite"):
        sk.finalize(2)
    with pytest.raises(ValueError, match="finite"):
        good.merge(sk)
    np.testing.assert_array_equal(getattr(good, where), keep)


def test_row9_numpy_merge_overflow_is_atomic():
    a, b = (engine._NumpyStreaming(20, 12, 3) for _ in range(2))
    for sk in (a, b):
        sk.update_dense(_low_rank(20, 12, 2, 3))
        sk.W[-1, -1] = 1.7e308
    keep_yt, keep_w = a.Yt.copy(), a.W.copy()
    with pytest.raises(ValueError, match="finite"):
        a.merge(b)
    np.testing.assert_array_equal(a.Yt, keep_yt)
    np.testing.assert_array_equal(a.W, keep_w)


# ---------------------------------------------------------------------------
# Row 10: a rejected batch leaves the sketch untouched
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("kind", ESTIMATORS)
@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_row10_rejected_batch_leaves_state_unchanged(backend, kind, bad):
    X1, X2, _ = _ml_batches()
    est = kind(5, mode="streaming", n_rows=80).partial_fit(X1)
    before = np.array(est.singular_values_)
    Xb = X2.copy()
    Xb[-1, 3] = bad                                  # last run; earlier runs are fine
    ids = np.r_[np.arange(30, 40), np.arange(60, 70)]
    with pytest.raises(ValueError):
        est.partial_fit(Xb, row_ids=ids)
    with pytest.raises(ValueError):
        est.unlearn(Xb, row_ids=np.r_[np.arange(0, 10), np.arange(10, 20)[::-1]])
    raw = est.raw_sketch_ if kind is HSKPCA else est.sketch_
    fresh = kind(5, mode="streaming", n_rows=80).partial_fit(X1)
    raw_fresh = fresh.raw_sketch_ if kind is HSKPCA else fresh.sketch_
    np.testing.assert_array_equal(raw.yt, raw_fresh.yt)
    np.testing.assert_array_equal(raw.w, raw_fresh.w)
    assert est.n_samples_seen_ == 20
    np.testing.assert_allclose(est.singular_values_, before, rtol=1e-12)


def test_row10_scale_overflow_is_checked_before_the_first_run(backend):
    sk = engine.StreamingSketch(30, 6, 2)
    mat = np.ones((4, 6))
    mat[-1] = 1e300
    with pytest.raises(ValueError):
        hs._update_dense_row_runs(sk, mat, np.array([0, 1, 10, 11]), scale=1e10)
    np.testing.assert_array_equal(sk.yt, 0.0)
    np.testing.assert_array_equal(sk.w, 0.0)


# ---------------------------------------------------------------------------
# Row 11: drift scores are scale-invariant and never hide an overflow
# ---------------------------------------------------------------------------
def _drift_batches():
    rng = np.random.default_rng(4)
    u, v = rng.standard_normal((30, 2)), rng.standard_normal((2, 20))
    normal = [u @ v * (1.0 + 0.01 * i) for i in range(6)]
    return normal, rng.standard_normal((30, 20))


@pytest.mark.parametrize("scale", [1e-170, 1e-90, 1e90, 1e150, 1e155])
def test_row11_anomaly_score_is_scale_invariant(backend, scale):
    normal, odd = _drift_batches()

    def run(s):
        det = HSKDriftDetector(30, 20, rank=2, window=8)
        for b in normal:
            det.partial_fit(b * s)
        return float(det.score_samples(odd * s)[0]), bool(det.predict(odd * s)[0])

    ref, ref_flag = run(1.0)
    got, got_flag = run(scale)
    assert ref > 0.9 and ref_flag
    assert got == pytest.approx(ref, rel=1e-6)
    assert got_flag


def test_row11_residual_fraction_handles_overflow_and_duplicates():
    U = np.eye(4)[:, :1]
    rows, cols = np.array([0, 1]), np.array([0, 0])
    for s in (1e-200, 1.0, 1e200, 1.7e308):
        got = engine._residual_fraction(U, rows, cols, np.array([s, s]), 4)
        assert got == pytest.approx(math.sqrt(0.5), rel=1e-12)
    # duplicates that sum to a cancelled entry are still an empty batch
    assert engine._residual_fraction(U, np.array([1, 1]), np.array([0, 0]), np.array([5.0, -5.0]), 4) == 0.0


def test_row11_non_finite_score_is_never_reported_as_normal(backend, monkeypatch):
    normal, odd = _drift_batches()
    det = HSKDriftDetector(30, 20, rank=2, window=8)
    for b in normal:
        det.partial_fit(b)
    monkeypatch.setattr(det.stream_, "anomaly_score", lambda batch=None: float("inf"))
    for call in (det.score_samples, det.score_z, det.predict):
        with pytest.raises(FloatingPointError):
            call(odd)
    monkeypatch.setattr(det.stream_, "push", lambda r, c, v: float("inf"))
    with pytest.raises(FloatingPointError):
        det.partial_fit(odd)


# ---------------------------------------------------------------------------
# Row 12: the worker pool must survive fork()
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not hasattr(os, "fork"), reason="fork() is POSIX-only")
def test_row12_native_pool_survives_fork(native_module):
    import signal
    import time

    X = np.random.default_rng(0).standard_normal((1200, 4))
    Om = np.ones((1200, 2))
    old = ny.get_num_threads()
    try:
        ny.set_num_threads(4)
        want = ny.implicit_kernel_matmul(X, Om)       # starts the parent's workers
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            pid = os.fork()
        if pid == 0:                                  # child: exit code 0 only on the right answer
            ok = False
            try:
                ok = np.array_equal(ny.implicit_kernel_matmul(X, Om), want)
            finally:
                os._exit(0 if ok else 3)
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            done, status = os.waitpid(pid, os.WNOHANG)
            if done:
                break
            time.sleep(0.05)
        else:
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
            pytest.fail("child deadlocked in the inherited thread pool")
        assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0
        np.testing.assert_array_equal(ny.implicit_kernel_matmul(X, Om), want)
    finally:
        ny.set_num_threads(old)


def test_row12_interpreter_exits_after_using_the_pool(native_module):
    """On Windows a MinGW build hung at exit, joining workers that were already dead."""
    code = ("import numpy as np; from hsk import nystrom as ny; ny.set_num_threads(4); "
            "ny.implicit_kernel_matmul(np.ones((1200, 4)), np.ones((1200, 2)))")
    env = dict(os.environ, HSK_BACKEND="native", PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    subprocess.run([sys.executable, "-c", code], env=env, check=True, timeout=60)


# ---------------------------------------------------------------------------
# Row 13: extreme scales
# ---------------------------------------------------------------------------
SCALES = [1e-170, 1e-90, 1e76, 1e150]


@pytest.mark.parametrize("scale", SCALES)
def test_row13_estimators_are_scale_invariant(backend, scale):
    A = _slow_decay(40, 30)
    Q = np.linalg.qr(A[:, :5])[0]
    P = np.linalg.qr(A[:5].T)[0]
    mean = np.linspace(-1.0, 1.0, 30)
    calls = {
        "norm": lambda s: engine.spectral_norm_estimate(A * s),
        "resid": lambda s: engine.residual_norm_estimate(A * s, Q),
        "resid_right": lambda s: engine.residual_norm_estimate(A * s, P, right=True),
        "spectral": lambda s: engine.residual_spectral_estimate(A * s, Q),
        "spectral_right": lambda s: engine.residual_spectral_estimate(A * s, P, right=True),
        "spectral_mean": lambda s: engine.residual_spectral_estimate(
            A * s, P, right=True, col_mean=mean * s),
    }
    for name, fn in calls.items():
        assert fn(scale) / scale == pytest.approx(fn(1.0), rel=1e-9), name


@pytest.mark.parametrize("scale", SCALES)
@pytest.mark.parametrize("make", ["dense", "csr", "linop", "chunks"])
def test_row13_rsvd_certified_is_scale_invariant(backend, scale, make):
    A = _slow_decay(40, 30)

    def src(M):
        return {"dense": lambda: M, "csr": lambda: sp.csr_matrix(M),
                "linop": lambda: spla.aslinearoperator(M), "chunks": lambda: [M[:25], M[25:]]}[make]()

    kw = {"shape": A.shape} if make == "chunks" else {}
    ref = engine.rsvd_certified(src(A), 5, oversample=3, power_iters=2, **kw)
    got = engine.rsvd_certified(src(A * scale), 5, oversample=3, power_iters=2, **kw)
    np.testing.assert_allclose(got.S / scale, ref.S, rtol=1e-9)
    assert got.certified_err / scale == pytest.approx(ref.certified_err, rel=1e-6)
    np.testing.assert_allclose(np.abs(np.sum(got.V * ref.V, axis=0)), 1.0, atol=1e-8)


@pytest.mark.parametrize("scale", SCALES)
def test_row13_adaptive_rsvd_keeps_growing_at_extreme_scales(backend, scale):
    A = _slow_decay(40, 30)
    ref = engine.adaptive_rsvd(A, 0.55, 30)
    got = engine.adaptive_rsvd(A * scale, 0.55, 30)
    assert got.S.shape == ref.S.shape == (16,)        # v0.3.0 stopped at 8
    np.testing.assert_allclose(got.S / scale, ref.S, rtol=1e-9)
    for a, b in ((got.est, ref.est), (got.bound, ref.bound), (got.norm, ref.norm)):
        assert a / scale == pytest.approx(b, rel=1e-6)


# ---------------------------------------------------------------------------
# Row 14: a chunk source that changes length between passes
# ---------------------------------------------------------------------------
class _ShrinkingChunks:
    """Yields every row on the first `full_passes` passes, then drops (or adds) a block."""

    def __init__(self, A, full_passes, extra=False):
        self.A, self.left, self.extra = A, full_passes, extra

    def __iter__(self):
        self.left -= 1
        yield self.A[:20]
        if self.left >= 0:
            yield self.A[20:]
        elif self.extra:
            yield self.A[20:]
            yield self.A[:5]


@pytest.mark.parametrize("extra", [False, True])
@pytest.mark.parametrize("full_passes", [1, 2, 3, 4])
def test_row14_changing_chunk_source_raises(backend, full_passes, extra):
    A = _slow_decay(40, 30)
    with pytest.raises(ValueError, match="rows"):
        engine.rsvd_certified(_ShrinkingChunks(A, full_passes, extra), 5, oversample=2,
                              power_iters=2, shape=A.shape)


def test_row14_changing_coo_source_raises(backend):
    A = sp.coo_matrix(_slow_decay(40, 30))

    class Src:
        left = 2

        def __iter__(self):
            self.left -= 1
            yield A.row[:600], A.col[:600], A.data[:600]
            if self.left >= 0:
                yield A.row[600:], A.col[600:], A.data[600:]

    with pytest.raises(ValueError, match="entries"):
        engine.rsvd_certified(Src(), 5, oversample=2, power_iters=2, shape=A.shape)


def test_row14_matmat_and_rmatmat_check_the_row_total(backend):
    A = _slow_decay(40, 30)
    for call in (lambda op: op.matmat(np.ones((30, 2))), lambda op: op.rmatmat(np.ones((40, 2))),
                 lambda op: op.matvec(np.ones(30)), lambda op: op.rmatvec(np.ones(40)),
                 lambda op: op.fused_ata(np.ones((30, 2))), lambda op: list(op.iter_row_matmul(np.ones((30, 2))))):
        op = engine._LinearOpAdapter([A[:20], A[20:]], shape=A.shape, caller="t")
        op._chunks_iterable = [A[:20]]
        with pytest.raises(ValueError, match="rows"):
            call(op)


# ---------------------------------------------------------------------------
# Row 15: r <= 0 / iters <= 0 must not read as a perfect result
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad", [0, -3])
def test_row15_non_positive_probe_counts_raise(backend, bad):
    A = _slow_decay(20, 15)
    Q = np.linalg.qr(A[:, :3])[0]
    for src in (A, sp.csr_matrix(A), spla.aslinearoperator(A)):
        with pytest.raises(ValueError, match="r must be >= 1"):
            engine.residual_norm_estimate(src, Q, r=bad)
        with pytest.raises(ValueError, match="iters must be >= 1"):
            engine.spectral_norm_estimate(src, iters=bad)
        with pytest.raises(ValueError, match="iters must be >= 1"):
            engine.residual_spectral_estimate(src, Q, iters=bad)


# ---------------------------------------------------------------------------
# Row 16: the Nystrom shift must be relative
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("scale", [1e-60, 1e-8, 1.0, 1e8])
def test_row16_nystrom_shift_is_relative(backend, scale):
    X = np.random.default_rng(3).standard_normal((120, 4))
    top = np.linalg.eigvalsh(X.T @ X)[::-1]
    f = ny.implicit_nystrom_fit(X * scale, kernel="linear", rank=4, oversample=6, seed=1)
    np.testing.assert_allclose(f.Lambda / scale**2, top, rtol=1e-6)
    assert 0.0 < f.shift_used / scale**2 < 1e-6 * top[0]


def test_row16_nystrom_zero_kernel(backend):
    f = ny.implicit_nystrom_fit(np.zeros((30, 3)), kernel="linear", rank=4, oversample=2, seed=1)
    np.testing.assert_array_equal(f.Lambda, 0.0)
    np.testing.assert_allclose(f.U.T @ f.U, np.eye(4), atol=1e-12)


# ---------------------------------------------------------------------------
# Row 17: rebuild() must not erase what a caller-supplied sketch already held
# ---------------------------------------------------------------------------
def test_row17_prefilled_sketch_is_rejected(backend):
    sk = engine.StreamingSketch(30, 20, 4)
    sk.update_dense(_low_rank(30, 20, 2, 8))
    before = np.array(sk.yt)
    with pytest.raises(ValueError, match="empty"):
        engine.RollingFactorStream(30, 20, 4, window=3, sketch=sk)
    np.testing.assert_array_equal(sk.yt, before)
    sk.clear()
    st = engine.RollingFactorStream(30, 20, 4, window=3, sketch=sk)
    st.push([0, 1], [2, 3], [1.0, 2.0])
    st.rebuild()
    np.testing.assert_allclose(st.singular_values(2), [2.0, 1.0], rtol=1e-10)


# ---------------------------------------------------------------------------
# Row 19: adaptive_rsvd must say when it missed the target
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("rigorous", [False, True])
def test_row19_adaptive_warns_when_max_rank_misses_the_target(backend, rigorous):
    A = _slow_decay()
    with pytest.warns(RuntimeWarning, match="max_rank"):
        res = engine.adaptive_rsvd(A, 1e-3, 8, rigorous=rigorous)
    assert len(res) == 6
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        engine.adaptive_rsvd(_low_rank(60, 40, 3, 1), 1e-3, 20, rigorous=rigorous)
        engine.adaptive_rsvd(_slow_decay(20, 12), 0.0, 12, rigorous=rigorous)  # exact at full rank


# ---------------------------------------------------------------------------
# Row 20: excluded items are never recommended
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("k", [3, 5])
def test_row20_exhausted_users_get_minus_one(k):
    rng = np.random.default_rng(0)
    U, S, V = rng.standard_normal((3, 2)), np.array([2.0, 1.0]), rng.standard_normal((5, 2))
    seen = np.zeros((3, 5))
    seen[0] = [1, 1, 1, 1, 0]
    seen[1] = 1
    items, scores = engine.recommend_topk(U, S, V, np.arange(3), k=k, exclude_csr=sp.csr_matrix(seen))
    assert items[0, 0] == 4 and np.isfinite(scores[0, 0])
    assert (items[0, 1:] == -1).all() and np.isneginf(scores[0, 1:]).all()
    assert (items[1] == -1).all() and np.isneginf(scores[1]).all()
    assert (items[2] >= 0).all() and np.isfinite(scores[2]).all()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
