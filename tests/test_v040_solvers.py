"""v0.4.0 solvers: recycled PCG (x0, Z) and warm-started RSVD (V_init), on both CPU backends.

The property tests check guarantees, not luck: a rejected guess must leave the solve byte-identical to
a cold one, CONVERGED must mean the residual recomputed here meets tol, and the certificate must bound
the error for warm starts chosen to break it.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import hsk
from hsk import engine
from hsk import nystrom as ny

SEEDS = st.integers(0, 2**32 - 1)
PROPERTY = settings(max_examples=40, deadline=None, derandomize=True,
                    suppress_health_check=[HealthCheck.function_scoped_fixture])


@pytest.fixture(params=["numpy", "native"])
def backend(request, monkeypatch):
    if request.param == "numpy":
        monkeypatch.setattr(engine, "_native", None)
    elif engine._native is None:
        pytest.skip("native extension is unavailable or disabled")
    return request.param


def _kernel(X, gamma):
    return np.exp(-gamma * ((X[:, None] - X[None]) ** 2).sum(-1))


def _rel(A, B, X):
    return np.linalg.norm(B - A @ X, axis=0) / np.linalg.norm(B, axis=0)


# ---------------------------------------------------------------------------
# Recycled PCG
# ---------------------------------------------------------------------------
def _sequence(n=300, steps=6, drift=1e-3, seed=0):
    """Slowly moving points and right-hand sides, as (X, b) pairs."""
    rng = np.random.default_rng(seed)
    X, b = rng.standard_normal((n, 3)), rng.standard_normal(n)
    dX, db = rng.standard_normal((n, 3)), rng.standard_normal(n)
    return [(X + drift * t * dX, b + drift * t * db) for t in range(steps)]


@pytest.mark.parametrize("precondition", [False, True])
def test_recycling_reduces_iterations_on_a_sequence(backend, precondition):
    lam, gamma, kw = 1e-2, 0.3, dict(tol=1e-8, max_iters=2000)
    recycled, cold, warm = hsk.RecycledSubspace(max_rank=6), [], []
    for X, b in _sequence():
        f = ny.implicit_nystrom_fit(X, gamma=gamma, rank=20, seed=1) if precondition else None
        cold.append(ny.nystrom_pcg_solve(X, b, lam, gamma=gamma, factors=f, **kw).iters)
        r = ny.nystrom_pcg_solve(X, b, lam, gamma=gamma, factors=f, Z=recycled.Z, **kw)
        assert r.status == ny.PcgStatus.CONVERGED
        assert _rel(_kernel(X, gamma) + lam * np.eye(len(b)), b[:, None], r.alpha[:, None])[0] <= 1.01e-8
        recycled.add(r)
        warm.append(r.iters)
    assert warm[0] == cold[0]                                 # nothing to recycle yet
    assert sum(warm[2:]) < 0.6 * sum(cold[2:]), (cold, warm)


@PROPERTY
@given(seed=SEEDS, scale=st.sampled_from([1e-3, 1.0, 1e3, 1e150]), num_rhs=st.integers(1, 3))
def test_x0_no_better_than_zero_changes_nothing(backend, seed, scale, num_rhs):
    """A x0 is orthogonal to b, so its residual is above ||b|| and every byte must match a cold solve."""
    rng = np.random.default_rng(seed)
    X, B = rng.standard_normal((40, 3)), rng.standard_normal((40, num_rhs))
    A = _kernel(X, 0.3) + 0.1 * np.eye(40)
    W = rng.standard_normal((40, num_rhs))
    W -= B * (W * B).sum(0) / (B * B).sum(0)
    bad = np.linalg.solve(A, W * scale)
    cold = ny.nystrom_pcg_solve_batched(X, B, 0.1, gamma=0.3)
    warm = ny.nystrom_pcg_solve_batched(X, B, 0.1, gamma=0.3, x0=bad)
    assert warm.alpha.tobytes() == cold.alpha.tobytes()
    np.testing.assert_array_equal(warm.col_iters, cold.col_iters)
    assert warm.col_status == cold.col_status


@PROPERTY
@given(seed=SEEDS, r=st.integers(1, 6), log_lam=st.floats(-4, 1), drift=st.sampled_from([0.0, 1e-3, 0.1, 10.0]),
       use_x0=st.booleans())
def test_any_start_is_gated_and_converges_on_the_true_residual(backend, seed, r, log_lam, drift, use_x0):
    rng = np.random.default_rng(seed)
    n, lam = 40, 10.0 ** log_lam
    X, B = rng.standard_normal((n, 2)), rng.standard_normal((n, 2))
    A = _kernel(X, 0.5) + lam * np.eye(n)
    Xd = X + drift * rng.standard_normal(X.shape)             # the guesses solve a drifted system
    Z = np.linalg.solve(_kernel(Xd, 0.5) + lam * np.eye(n), np.hstack([B, rng.standard_normal((n, 6))])[:, :r])
    kw = dict(gamma=0.5, Z=Z, x0=Z[:, :2] if use_x0 and r >= 2 else None)
    start = ny.nystrom_pcg_solve_batched(X, B, lam, max_iters=0, **kw)
    assert (start.col_rel_residual <= 1.0).all(), "a guess above ||b|| was accepted"
    np.testing.assert_allclose(start.col_rel_residual, _rel(A, B, start.alpha), rtol=1e-6, atol=1e-13)
    full = ny.nystrom_pcg_solve_batched(X, B, lam, tol=1e-8, max_iters=2000, **kw)
    assert full.status == ny.PcgStatus.CONVERGED
    assert (_rel(A, B, full.alpha) <= 1.01e-8).all()


def test_severe_drift_is_rejected_by_the_true_residual(backend):
    """Z spans the solution of an unrelated problem of another sign pattern. Iterations must not grow."""
    rng = np.random.default_rng(3)
    for trial in range(8):
        X, b = rng.standard_normal((200, 3)), rng.standard_normal(200)
        other = rng.standard_normal((200, 3)) * 50.0
        stale = np.linalg.solve(_kernel(other, 1.0) + 1e-6 * np.eye(200), rng.standard_normal(200)) * 1e6
        cold = ny.nystrom_pcg_solve(X, b, 1e-2, gamma=0.3, max_iters=2000)
        warm = ny.nystrom_pcg_solve(X, b, 1e-2, gamma=0.3, max_iters=2000, x0=stale)
        assert (warm.iters, warm.alpha.tobytes()) == (cold.iters, cold.alpha.tobytes())


def test_galerkin_start_is_exact_when_z_holds_the_solution(backend):
    rng = np.random.default_rng(4)
    X, b = rng.standard_normal((120, 3)), rng.standard_normal(120)
    sol = np.linalg.solve(_kernel(X, 0.3) + 0.1 * np.eye(120), b)
    Z = np.column_stack([rng.standard_normal((120, 2)), sol * 1e200, sol * 1e-200, np.zeros(120)])  # dependent
    r = ny.nystrom_pcg_solve(X, b, 0.1, gamma=0.3, Z=Z)
    assert r.iters == 0 and r.status == ny.PcgStatus.CONVERGED
    np.testing.assert_allclose(r.alpha, sol, rtol=1e-8)


def test_singular_projection_falls_back_to_a_cold_start(backend):
    """Linear kernel with lam=0: Z is in the null space, so Z^T A Z is singular."""
    rng = np.random.default_rng(5)
    X = np.vstack([rng.standard_normal((6, 2)), np.zeros((4, 2))])
    b = X @ np.ones(2)
    Z = np.eye(10)[:, 6:]
    cold = ny.nystrom_pcg_solve(X, b, 0.0, kernel="linear")
    warm = ny.nystrom_pcg_solve(X, b, 0.0, kernel="linear", Z=Z)
    assert warm.alpha.tobytes() == cold.alpha.tobytes() and warm.iters == cold.iters


def test_start_arguments_are_validated_and_zero_columns_stay_zero(backend):
    X, B = np.random.default_rng(0).standard_normal((20, 2)), np.ones((20, 2))
    B[:, 1] = 0.0
    r = ny.nystrom_pcg_solve_batched(X, B, 0.1, x0=np.ones((20, 2)), Z=np.ones((20, 1)))
    assert r.col_status[1] == ny.PcgStatus.ZERO_RHS and not r.alpha[:, 1].any()
    for bad in (dict(x0=np.ones((20, 1))), dict(x0=np.full((20, 2), np.nan)),
                dict(Z=np.ones((19, 1))), dict(Z=np.full((20, 1), np.inf))):
        with pytest.raises(ValueError):
            ny.nystrom_pcg_solve_batched(X, B, 0.1, **bad)


def test_recycled_subspace_keeps_the_newest_solutions():
    rec = hsk.RecycledSubspace(max_rank=3)
    assert rec.Z is None and len(rec) == 0
    V = np.random.default_rng(0).standard_normal((30, 5))
    rec.add(np.zeros(30))
    assert rec.Z is None
    for j in range(5):
        rec.add(V[:, j] * 10.0 ** (100 * (j - 2)))
    assert len(rec) == 3 and rec.Z.shape == (30, 3)
    np.testing.assert_allclose(rec.Z.T @ rec.Z, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(rec.Z @ (rec.Z.T @ V[:, 2:]), V[:, 2:], atol=1e-10)
    rec.add(V[:, 4])
    assert len(rec) == 3 and rec.Z.shape[1] == 2              # a repeat adds no direction
    with pytest.raises(ValueError, match="clear"):
        rec.add(np.ones(29))
    with pytest.raises(ValueError):
        rec.add(np.full(30, np.nan))
    rec.clear()
    assert rec.Z is None and len(rec) == 0
    with pytest.raises(ValueError):
        hsk.RecycledSubspace(max_rank=0)


# ---------------------------------------------------------------------------
# Warm-started RSVD
# ---------------------------------------------------------------------------
def _matrix(s, m, n, seed=0):
    rng = np.random.default_rng(seed)
    U, V = (np.linalg.qr(rng.standard_normal((k, len(s))))[0] for k in (m, n))
    return (U * s) @ V.T, V


def _error(A, r, compute_u=True):
    """Spectral norm of exactly what the certificate bounds."""
    return np.linalg.norm(A - r.U @ (r.U.T @ A) if compute_u else A - (A @ r.V) @ r.V.T, 2)


def test_warm_start_needs_fewer_passes(backend):
    """One sweep fewer: power_iters=0 from the previous V beats a cold power_iters=1."""
    A, _ = _matrix(1.0 / (1.0 + np.arange(120)) ** 0.7, 300, 120)
    best = np.linalg.norm(np.linalg.svd(A, compute_uv=False)[8:])
    prev = hsk.rsvd_certified(A, 8, power_iters=3)
    A2 = A + 1e-3 * np.random.default_rng(1).standard_normal(A.shape) / np.sqrt(300)

    def excess(**kw):
        r = hsk.rsvd_certified(A2, 8, **kw)
        return np.linalg.norm(A2 - (r.U * r.S) @ r.V.T) / best - 1.0

    assert excess(power_iters=0, V_init=prev.V) < 0.1 * excess(power_iters=1)


def test_stale_warm_start_cannot_trap_the_subspace(backend):
    """V_init is orthogonal to every wanted direction and the fresh columns still find them all."""
    s = np.r_[np.linspace(10, 5, 6), np.full(54, 1e-3)]
    A, V = _matrix(s, 90, 60)
    for bad in (V[:, 6:12], V[:, -6:], np.tile(V[:, -1:], (1, 6)), np.zeros((60, 6))):
        r = hsk.rsvd_certified(A, 6, oversample=0, power_iters=3, V_init=bad)
        np.testing.assert_allclose(r.S, s[:6], rtol=1e-4)


@PROPERTY
@given(seed=st.integers(0, 2**64 - 1), rank=st.integers(1, 8), true_rank=st.integers(1, 30),
       oversample=st.integers(0, 4), power_iters=st.integers(0, 1), compute_u=st.booleans(),
       attack=st.sampled_from(["top", "tail", "repeated", "zero", "wide", "sketch", "probes", "warm_probes"]))
def test_certificate_bounds_the_error_for_any_warm_start(
        backend, seed, rank, true_rank, oversample, power_iters, compute_u, attack):
    s = np.zeros(30)
    s[:true_rank] = np.linspace(3.0, 1.0, true_rank)
    A, V = _matrix(s, 45, 30, seed=seed % 1000)
    gauss = lambda key: engine.fill_gaussian_splitmix64(30 * rank, key).reshape(30, rank, order="F")  # noqa: E731
    V_init = {
        "top": V[:, :rank], "tail": V[:, -rank:], "repeated": np.tile(V[:, :1], (1, rank)),
        "zero": np.zeros((30, rank)), "wide": V,
        # The random numbers the solver itself would draw from this seed.
        "sketch": gauss(seed),
        "probes": gauss(engine._mix_seed(seed, engine._CERT_SALT)),
        "warm_probes": gauss(engine._mix_seed(engine._mix_seed(seed, engine._WARM_PROBE_SALT), engine._CERT_SALT)),
    }[attack]
    r = hsk.rsvd_certified(A, rank, oversample=oversample, power_iters=power_iters, seed=seed,
                           compute_u=compute_u, V_init=V_init)
    err = _error(A, r, compute_u)
    assert r.certified_err >= err * (1 - 1e-9) - 1e-13, "false certificate"
    if err > 1e-6:
        assert r.certified_err > 1e-6, "false zero"
    basis = r.U if compute_u else r.V
    np.testing.assert_allclose(basis.T @ basis, np.eye(rank), atol=1e-10)


@pytest.mark.parametrize("seed", [0, 3, 7, 11, 42, 63])
def test_warm_seeds_differ_from_each_other_and_from_the_cold_ones(seed):
    V = np.linalg.qr(np.random.default_rng(seed).standard_normal((30, 4)))[0]
    _, _, sketch, cert = engine._warm_start(V, 4, 0, seed, 50, 30)
    _, _, sketch2, cert2 = engine._warm_start(V * (1 + 1e-15), 4, 0, seed, 50, 30)
    assert len({seed, sketch, cert, sketch2, cert2}) == 5
    draws = [engine.fill_gaussian_splitmix64(4000, s) for s in (
        sketch, engine._mix_seed(sketch, engine._CERT_SALT), engine._mix_seed(cert, engine._CERT_SALT),
        engine._mix_seed(seed, engine._CERT_SALT))]
    C = np.corrcoef(draws) - np.eye(4)
    assert np.abs(C).max() < 0.1


@pytest.mark.parametrize("make", [np.asarray, sp.csr_matrix, spla.aslinearoperator])
@pytest.mark.parametrize("method", ["krylov", "subspace"])
def test_warm_start_works_on_every_input_kind(backend, make, method):
    A, V = _matrix(np.linspace(5, 1, 40), 70, 40)
    mean = A.mean(axis=0)
    for cm in (None, mean):
        target = A if cm is None else A - cm
        r = hsk.rsvd_certified(make(A), 5, method=method, V_init=V[:, :5], col_mean=cm)
        assert r.certified_err >= _error(target, r)
        np.testing.assert_allclose(r.S[:1], np.linalg.svd(target, compute_uv=False)[:1], rtol=1e-2)


def test_warm_start_agrees_across_backends_and_scales(monkeypatch):
    if engine._native is None:
        pytest.skip("native extension is unavailable or disabled")
    A, V = _matrix(np.linspace(5, 1, 40), 70, 40)
    V_init = V[:, 3:9] + 0.1
    V_init[0, 0] = -0.0
    native = hsk.rsvd_certified(A, 6, V_init=V_init)
    tiny = hsk.rsvd_certified(A * 2.0**-600, 6, V_init=V_init)
    monkeypatch.setattr(engine, "_native", None)
    numpy = hsk.rsvd_certified(A, 6, V_init=V_init)
    np.testing.assert_allclose(numpy.S, native.S, rtol=1e-10)
    assert numpy.certified_err == pytest.approx(native.certified_err, rel=1e-8)
    np.testing.assert_allclose(tiny.S * 2.0**600, native.S, rtol=1e-10)


def test_v_init_is_validated(backend):
    A = np.random.default_rng(0).standard_normal((20, 10))
    for make in (np.asarray, sp.csr_matrix, spla.aslinearoperator):
        for bad in (np.ones((9, 2)), np.ones(10), np.full((10, 2), np.nan)):
            with pytest.raises(ValueError, match="V_init"):
                hsk.rsvd_certified(make(A), 2, V_init=bad)
    with pytest.raises(ValueError, match="not both"):
        hsk.rsvd_certified(A, 2, V_init=np.eye(10)[:, :2], init_sketch=object())


# ---------------------------------------------------------------------------
# Compatibility
# ---------------------------------------------------------------------------
def test_importing_hsk_never_imports_optional_frameworks():
    code = "import hsk, hsk.nystrom, hsk.ml, sys; print([m for m in ('torch', 'sklearn', 'jax') if m in sys.modules])"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip() == "[]"


_PARITY = r"""
import hashlib, json
import numpy as np, scipy.sparse as sp, hsk
from hsk import nystrom as ny
rng = np.random.default_rng(0)
A, B = rng.standard_normal((80, 50)), rng.standard_normal((80, 50))
out = {}
def put(name, *arrays):
    out[name] = hashlib.sha256(b"".join(np.ascontiguousarray(a).tobytes() for a in arrays)).hexdigest()
for family in ("hybrid", "sparsestack"):
    one, two = (hsk.StreamingSketch(80, 50, 6, seed=3, sketch_family=family) for _ in range(2))
    one.update_dense(A); two.update_dense(B); one.merge(two); one.update_dense(B, scale=-1.0)
    out["HSK2 " + family] = hashlib.sha256(one.to_bytes()).hexdigest()
    r = one.finalize(6); put("finalize " + family, r.U, r.S, r.V)
for make in (np.asarray, sp.csr_matrix):
    for u in (True, False):
        r = hsk.rsvd_certified(make(A), 6, compute_u=u); put(f"rsvd {make.__name__} {u}", r.S, r.V, r.certified_err)
X, Y = rng.standard_normal((90, 3)), rng.standard_normal((90, 2))
f = ny.implicit_nystrom_fit(X, rank=12); put("fit", f.U, f.Lambda)
for g in (None, f):
    r = ny.nystrom_pcg_solve_batched(X, Y, 1e-3, factors=g)
    put(f"pcg {g is None}", r.alpha, r.col_iters, r.col_rel_residual)
print(json.dumps(out))
"""


@pytest.mark.skipif(not os.environ.get("HSK_BASELINE_PYTHON"),
                    reason="set HSK_BASELINE_PYTHON to a Python with hsk-sdk 0.3.1")
def test_defaults_match_v031_byte_for_byte():
    """HSK2 files, RSVD, certificates and PCG without the new arguments, native against native."""
    if engine._native is None:
        pytest.skip("native extension is unavailable or disabled")
    def run(python, **extra):
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | extra | {"HSK_BACKEND": "native"}
        return json.loads(subprocess.run([python, "-c", _PARITY], env=env, capture_output=True, text=True,
                                         check=True).stdout)
    old = run(os.environ["HSK_BASELINE_PYTHON"])
    new = run(sys.executable, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    assert old == new and len(old) == 11
