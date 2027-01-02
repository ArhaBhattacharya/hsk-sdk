"""Differentiable SPD solves of ``hsk.ml.torch`` (v0.4.0).

The CUDA engine is replaced by a CPU stand-in with the same signatures; tests/test_cuda_v040.py runs
the real one.
"""
from __future__ import annotations

import warnings
from contextlib import contextmanager

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from hypothesis import HealthCheck, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402
from torch.autograd import gradcheck  # noqa: E402

from hsk import engine  # noqa: E402
from hsk import nystrom as ny  # noqa: E402
from hsk.ml import torch as mt  # noqa: E402
from hsk.ml.torch import SpdSolveError, rbf_kernel_solve, spd_solve  # noqa: E402

F64 = torch.float64
GRADCHECK = dict(eps=1e-6, atol=1e-4)


@pytest.fixture(params=["numpy", "native"])
def backend(request, monkeypatch):
    if request.param == "numpy":
        monkeypatch.setattr(engine, "_native", None)
    elif engine._native is None:
        pytest.skip("native extension is unavailable or disabled")
    return request.param


def _randn(*shape, seed=0, grad=False):
    t = torch.randn(*shape, dtype=F64, generator=torch.Generator().manual_seed(seed))
    return t.requires_grad_(grad)


def _spd(n, seed=0, shift=0.1):
    M = _randn(n, n, seed=seed)
    return M @ M.T / n + shift * torch.eye(n, dtype=F64)


def _leaf(value):
    return torch.tensor(value, dtype=F64, requires_grad=True)


def _sym(A):
    return 0.5 * (A + A.mT)


def _low_rank_plus_diag(V, F, d):
    return F @ (F.mT @ V) + d[:, None] * V


def _rbf(X, gamma):
    return torch.exp(-gamma * ((X[:, None] - X[None]) ** 2).sum(-1))


# ---------------------------------------------------------------------------
# Gradients
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("rank", [0, 5, 64])
@pytest.mark.parametrize("shape", [(12,), (12, 2)])
def test_gradcheck_dense(rank, shape):
    A, b, mu = _spd(12).requires_grad_(), _randn(*shape, seed=1, grad=True), _leaf(0.05)
    assert gradcheck(lambda A, b, mu: spd_solve(_sym(A), b, mu=mu, rank=rank, tol=1e-13), (A, b, mu), **GRADCHECK)


@pytest.mark.parametrize("rank", [0, 4])
def test_gradcheck_callable(rank):
    F, d = _randn(12, 4, grad=True), (_randn(12, seed=2).abs() + 0.5).requires_grad_()
    b, mu = _randn(12, 2, seed=1, grad=True), _leaf(0.05)
    assert gradcheck(lambda F, d, b, mu: spd_solve(_low_rank_plus_diag, b, mu=mu, params=(F, d), rank=rank, tol=1e-13),
                     (F, d, b, mu), **GRADCHECK)


@pytest.mark.parametrize("k_tile", [5, 1024])
@pytest.mark.parametrize("rank", [0, 6])
def test_gradcheck_rbf(backend, rank, k_tile):
    X, b = _randn(14, 3, grad=True), _randn(14, 2, seed=1, grad=True)
    assert gradcheck(lambda X, b, mu, g: rbf_kernel_solve(X, b, mu, gamma=g, rank=rank, k_tile=k_tile, tol=1e-12),
                     (X, b, _leaf(0.1), _leaf(0.3)), **GRADCHECK)


@settings(max_examples=25, deadline=None, derandomize=True, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(seed=st.integers(0, 2**31), n=st.integers(1, 30), num_rhs=st.integers(1, 3), rank=st.integers(0, 12),
       log_mu=st.floats(-3, 2))
def test_solution_and_gradients_match_a_direct_solve(seed, n, num_rhs, rank, log_mu):
    F, b, mu = _randn(n, 3, seed=seed), _randn(n, num_rhs, seed=seed + 1), 10.0 ** log_mu
    G = _randn(n, num_rhs, seed=seed + 2)
    grads = []
    for solve in (lambda A, b, mu: spd_solve(A, b, mu=mu, rank=rank, tol=1e-10, max_iters=5000),
                  lambda A, b, mu: torch.linalg.solve(_sym(A) + mu * torch.eye(n, dtype=F64), b)):
        leaves = ((F @ F.mT).requires_grad_(), b.clone().requires_grad_(), _leaf(mu))
        x = solve(*leaves)
        grads.append((x.detach(), *torch.autograd.grad((x * G).sum(), leaves)))
    for got, want in zip(*grads):
        # The error is at most cond(A + mu I) * tol, and the condition number reaches about 1e5 here.
        torch.testing.assert_close(got, want, rtol=0, atol=3e-5 * float(want.abs().max()))


def test_float32_runs_and_matches_float64(backend):
    A, b, X = _spd(30), _randn(30, 2, seed=1), _randn(30, 3, seed=2)
    for solve in (lambda t: spd_solve(t(A), t(b), mu=0.1), lambda t: rbf_kernel_solve(t(X), t(b), 0.1, gamma=0.3)):
        x = solve(lambda v: v.float())
        assert x.dtype == torch.float32
        torch.testing.assert_close(x.double(), solve(lambda v: v), rtol=1e-3, atol=1e-4)
    Af, bf, mu = A.float().requires_grad_(), b.float().requires_grad_(), torch.tensor(0.1, requires_grad=True)
    spd_solve(Af, bf, mu=mu).sum().backward()
    assert {t.grad.dtype for t in (Af, bf, mu)} == {torch.float32}


# ---------------------------------------------------------------------------
# No bias floor: sketch-and-solve stops at O(lambda_tail / mu), PCG does not
# ---------------------------------------------------------------------------
def test_small_mu_has_no_sketch_and_solve_bias(backend):
    X, b = _randn(150, 2, seed=3), _randn(150, seed=4)
    G, gamma, rank = _randn(150, seed=5), 0.5, 20
    U, Lam = (torch.from_numpy(np.array(t)) for t in ny.implicit_nystrom_fit(X.numpy(), gamma=gamma, rank=rank)[:2])
    for mu in (1e-2, 1e-3, 1e-4):
        A = _rbf(X, gamma) + mu * torch.eye(150, dtype=F64)
        bl, mul = b.clone().requires_grad_(), _leaf(mu)
        x = rbf_kernel_solve(X, bl, mul, gamma=gamma, rank=rank, tol=1e-10, max_iters=20000)
        x.backward(G)
        adjoint = torch.linalg.solve(A, G)
        assert float((A @ x.detach() - b).norm() / b.norm()) <= 1.1e-10
        assert float((A @ bl.grad - G).norm() / G.norm()) <= 1.1e-10
        want = -float(adjoint @ torch.linalg.solve(A, b))
        assert float(mul.grad) == pytest.approx(want, rel=1e-6)

        def sketched(rhs):
            c = U.mT @ rhs
            return U @ (c / (Lam + mu)) + (rhs - U @ c) / mu
        biased = -float(sketched(G) @ sketched(b))
        assert abs(float(mul.grad) - want) < 1e-3 * abs(biased - want), "no better than sketch-and-solve"


# ---------------------------------------------------------------------------
# Forward and adjoint share the preconditioner and the residual test
# ---------------------------------------------------------------------------
def test_backward_reuses_the_forward_preconditioner(monkeypatch):
    fits, solves = [], []
    fit, pcg = mt._torch_nystrom, mt._torch_pcg
    monkeypatch.setattr(mt, "_torch_nystrom", lambda *a: (fits.append(1), fit(*a))[1])
    monkeypatch.setattr(mt, "_torch_pcg", lambda *a: (solves.append((a[3], a[4])), pcg(*a))[1])
    b = _randn(20, grad=True)
    x, info = spd_solve(_spd(20), b, rank=8, return_info=True)
    x.sum().backward()
    assert len(fits) == 1 and len(solves) == 2
    assert solves[0][0] is solves[1][0] is info.factors and solves[0][1] == solves[1][1] == 1e-10
    spd_solve(_spd(20), b, factors=info.factors)
    assert len(fits) == 1


def test_backward_reuses_the_kernel_preconditioner(backend, monkeypatch):
    fits, factors = [], []
    fit, pcg = ny.implicit_nystrom_fit, ny.nystrom_pcg_solve_batched
    monkeypatch.setattr(ny, "implicit_nystrom_fit", lambda *a, **k: (fits.append(1), fit(*a, **k))[1])
    monkeypatch.setattr(ny, "nystrom_pcg_solve_batched", lambda *a, **k: (factors.append(k["factors"].U), pcg(*a, **k))[1])
    rbf_kernel_solve(_randn(20, 2), _randn(20, grad=True), 0.1, rank=8).sum().backward()
    assert len(fits) == 1 and len(factors) == 2
    np.testing.assert_array_equal(*factors)


def test_no_adjoint_solve_without_gradients(monkeypatch):
    solves, pcg = [], mt._torch_pcg
    monkeypatch.setattr(mt, "_torch_pcg", lambda *a: (solves.append(1), pcg(*a))[1])
    assert not spd_solve(_spd(10), _randn(10)).requires_grad
    with torch.no_grad():
        spd_solve(_spd(10), _randn(10, grad=True))
    assert len(solves) == 2


def test_gradients_use_the_values_seen_by_forward(backend):
    X, b = _randn(12, 2, grad=True), _randn(12, seed=1)
    grads = []
    for later in (None, 5.0):
        mu, gamma = torch.tensor(0.1, dtype=F64), torch.tensor(0.3, dtype=F64)
        x = rbf_kernel_solve(X, b, mu, gamma=gamma)
        if later:
            mu.fill_(later), gamma.fill_(later)
        grads.append(torch.autograd.grad(x.sum(), X)[0])
    torch.testing.assert_close(*grads, rtol=0, atol=0)


def test_double_backward_raises(backend):
    b, X = _randn(8, grad=True), _randn(8, 2)
    for x in (spd_solve(_spd(8), b), rbf_kernel_solve(X, b, 0.1)):
        with pytest.raises(RuntimeError, match="double backward"):
            torch.autograd.grad((x ** 2).sum() + (b ** 3).sum(), b, create_graph=True)


# ---------------------------------------------------------------------------
# Non-convergence
# ---------------------------------------------------------------------------
def _forward_cases():
    A, X, b = _spd(40, shift=1e-4), _randn(40, 2), _randn(40, seed=1)
    return [lambda **k: spd_solve(A, b, rank=0, max_iters=2, **k),
            lambda **k: rbf_kernel_solve(X, b, 1e-6, rank=0, max_iters=2, **k)]


@pytest.mark.parametrize("case", [0, 1])
def test_forward_failure_raises_or_warns_with_the_true_residual(backend, case):
    solve = _forward_cases()[case]
    with pytest.raises(SpdSolveError, match="forward solve stopped with MAX_ITERS after 2") as e:
        solve()
    assert e.value.info.status == ny.PcgStatus.MAX_ITERS and e.value.info.rel_residual > 1e-10
    with pytest.warns(RuntimeWarning, match="MAX_ITERS"):
        x, info = solve(on_failure="warn", return_info=True)
    assert info.iters == 2 and info.status == ny.PcgStatus.MAX_ITERS and torch.isfinite(x).all()


@pytest.mark.parametrize("on_failure", ["raise", "warn"])
def test_adjoint_failure_is_never_silent(on_failure):
    """b is an eigenvector, so the forward solve takes one step. The adjoint needs many more."""
    A = _spd(40, shift=1e-4)
    b = torch.linalg.eigh(A)[1][:, -1].clone().requires_grad_()
    x = spd_solve(A, b, rank=0, max_iters=3, tol=1e-8, on_failure=on_failure)
    if on_failure == "raise":
        with pytest.raises(SpdSolveError, match="adjoint solve"):
            x.backward(_randn(40, seed=1))
        assert b.grad is None
    else:
        with pytest.warns(RuntimeWarning, match="adjoint solve"):
            x.backward(_randn(40, seed=1))


def test_info_reports_every_column(backend):
    b = _randn(20, 3)
    b[:, 1] = 0.0
    for x, info in (spd_solve(_spd(20), b, return_info=True), rbf_kernel_solve(_randn(20, 2), b, 0.1, return_info=True)):
        assert info.status == ny.PcgStatus.CONVERGED and info.col_status[1] == ny.PcgStatus.ZERO_RHS
        assert not x[:, 1].any() and len(info.col_iters) == len(info.col_rel_residual) == 3
        assert 0.0 < info.rel_residual == max(info.col_rel_residual) <= 1e-10


def test_unreachable_tolerance_says_so():
    with pytest.raises(SpdSolveError, match="larger tol"):
        spd_solve(_spd(40, shift=1e-6), _randn(40, seed=1), tol=1e-17)


# ---------------------------------------------------------------------------
# Starting guesses
# ---------------------------------------------------------------------------
def test_x0_and_z_only_change_the_work_not_the_answer(backend):
    A, X, b = _spd(60, shift=1e-3), _randn(60, 2), _randn(60, seed=1)
    for solve in (lambda **k: spd_solve(A, b, rank=0, return_info=True, **k),
                  lambda **k: rbf_kernel_solve(X, b, 1e-3, gamma=0.3, rank=0, return_info=True, **k)):
        cold_x, cold = solve()
        x = solve(tol=1e-11)[0]                      # well inside tol, so that the guess passes at once
        for kw in (dict(x0=x), dict(Z=x), dict(Z=torch.stack([x, x, 0 * x], 1))):
            y, warm = solve(**kw)
            assert warm.iters <= 2 < cold.iters
            torch.testing.assert_close(y, x, rtol=1e-5, atol=1e-7)
        y, worse = solve(x0=-1e6 * x)
        assert worse.iters == cold.iters and torch.equal(y, cold_x)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def test_matrices_that_are_not_spd_are_rejected():
    b, I = _randn(12), torch.eye(12, dtype=F64)
    for A in (_randn(12, 12) + 5.0 * I, _spd(12) + 1e-3 * torch.triu(I.roll(1, 1)), lambda V: _randn(12, 12) @ V):
        with pytest.raises(ValueError, match="symmetric"):
            spd_solve(A, b)
    indefinite = _spd(12) - 2.0 * torch.outer(b, b) / (b @ b)
    for A in (-_spd(12), torch.zeros(12, 12, dtype=F64), indefinite, lambda V: -V, lambda V: indefinite @ V):
        for rank in (0, 64):
            with pytest.raises((ValueError, SpdSolveError), match="positive definite"):
                spd_solve(A, b, rank=rank)


def test_operator_tensor_outside_params_is_refused():
    w = _leaf(2.0)
    with pytest.raises(ValueError, match="params"):
        spd_solve(lambda V: w * V, _randn(5))
    b = _randn(5)
    spd_solve(lambda V, w: w * V, b, params=(w,)).sum().backward()
    assert float(w.grad) == pytest.approx(-float(b.sum()) / 4)


def test_parameter_the_operator_ignores_gets_no_gradient():
    used, unused = _leaf(2.0), _leaf(1.0)
    spd_solve(lambda V, a, b: a * V, _randn(5), params=(used, unused)).sum().backward()
    assert used.grad is not None and unused.grad is None


def test_invalid_arguments_are_rejected():
    A, b, X = _spd(6), _randn(6), _randn(6, 2)
    nan = torch.full((6,), float("nan"), dtype=F64)
    for err, call in [
        (TypeError, lambda: spd_solve(A.half(), b.half())), (TypeError, lambda: spd_solve(A.long(), b.long())),
        (TypeError, lambda: spd_solve("A", b)), (TypeError, lambda: spd_solve(lambda V: V, b, params=(1.0,))),
        (ValueError, lambda: spd_solve(A, b.float())), (ValueError, lambda: spd_solve(A[:5], b)),
        (ValueError, lambda: spd_solve(A, b, params=(b,))), (ValueError, lambda: spd_solve(A, nan)),
        (ValueError, lambda: spd_solve(A * nan, b)), (ValueError, lambda: spd_solve(A, b, mu=-1.0)),
        (ValueError, lambda: spd_solve(A, b, mu=nan[0])), (ValueError, lambda: spd_solve(A, b, mu=b)),
        (ValueError, lambda: spd_solve(A, b, tol=0.0)), (ValueError, lambda: spd_solve(A, b, rank=-1)),
        (ValueError, lambda: spd_solve(A, b, on_failure="ignore")), (ValueError, lambda: spd_solve(A, b, x0=b[:5])),
        (ValueError, lambda: spd_solve(A, b, Z=nan)), (ValueError, lambda: spd_solve(A, b, factors=(X[:5], b[:2]))),
        (ValueError, lambda: spd_solve(lambda V: V[:3], b)), (ValueError, lambda: spd_solve(lambda V: V * nan[0], b)),
        (TypeError, lambda: rbf_kernel_solve(X.half(), b, 0.1)), (ValueError, lambda: rbf_kernel_solve(X[:5], b, 0.1)),
        (ValueError, lambda: rbf_kernel_solve(X * nan[0], b, 0.1)), (ValueError, lambda: rbf_kernel_solve(X, b, 0.1, gamma=-1.0)),
        (ValueError, lambda: rbf_kernel_solve(X, b, 0.1, k_tile=0)),
    ]:
        with pytest.raises(err):
            call()


def test_no_warnings_in_normal_use(backend):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        A, b, mu = _spd(8).requires_grad_(), _randn(8, grad=True), _leaf(0.1)
        spd_solve(A, b, mu=mu).sum().backward()
        rbf_kernel_solve(_randn(8, 2, grad=True), b, mu, gamma=_leaf(0.2)).sum().backward()


# ---------------------------------------------------------------------------
# The CUDA engine call, against a stand-in with the signatures in native/cuda_bindings.cpp
# ---------------------------------------------------------------------------
class _FakeCuda:
    """Runs on the CPU, but takes tensors only the way hsk_cuda does: through a DLPack export.

    That matters for tensors that require grad. DLPack always refuses them, while ``Tensor.numpy()``
    accepts them under no_grad, so a missing detach() is invisible on the CPU engine. PyTorch also
    refuses tensors on a GPU other than the current one. The ``fake_cuda`` fixture tracks ``current``.
    """

    def __init__(self, current=None):
        self.calls, self.current = [], current

    @contextmanager
    def select(self, device):
        """Stands in for ``torch.cuda.device``."""
        before, self.current = self.current, device
        try:
            yield
        finally:
            self.current = before

    def _import(self, name, **tensors):
        out = []
        for arg, t in tensors.items():
            assert t is None or not t.requires_grad, f"{name}: {arg} requires grad"
            if t is not None:
                assert self.current in (None, t.device), f"{name}: the device of {arg} is not the current one"
                assert (t if arg in ("X", "X_A", "X_B", "Lambda") else t.mT).is_contiguous(), f"{name}: {arg} layout"
            out.append(None if t is None else torch.from_dlpack(t.__dlpack__()))
        self.calls.append(name)
        return out

    def nystrom_fit(self, X, kernel="rbf", gamma=0.05, rank=64, oversample=16, power_iters=0, shift_eps=1e-12,
                    seed=42, k_tile=1024, return_device=False, compute_dtype="float64"):
        assert return_device
        X, = self._import("nystrom_fit", X=X)
        f = ny.implicit_nystrom_fit(X.numpy(), kernel=kernel, gamma=gamma, rank=rank, oversample=oversample,
                                    seed=seed, k_tile=k_tile)
        return torch.from_numpy(np.array(f.U)), torch.from_numpy(np.array(f.Lambda)), f.shift_used

    def nystrom_pcg_batched(self, X, kernel, gamma, lam, B, U=None, Lambda=None, tol=1e-8, max_iters=200, k_tile=1024,
                            return_device=False, x0=None, Z=None):
        assert return_device
        X, B, U, Lambda, x0, Z = self._import("nystrom_pcg_batched", X=X, B=B, U=U, Lambda=Lambda, x0=x0, Z=Z)
        r = ny.nystrom_pcg_solve_batched(
            X.numpy(), B.numpy(), lam, kernel=kernel, gamma=gamma, tol=tol, max_iters=max_iters, k_tile=k_tile,
            factors=None if U is None else ny.NystromFactors(U.numpy(), Lambda.numpy(), 0.0),
            x0=None if x0 is None else x0.numpy(), Z=None if Z is None else Z.numpy())
        return (torch.from_numpy(np.array(r.alpha)), r.iters, r.rel_residual, r.col_iters, r.col_rel_residual,
                int(r.status), [int(s) for s in r.col_status])

    def kernel_matmul(self, X_A, Omega, X_B=None, kernel="rbf", gamma=0.05, k_tile=1024, return_device=False,
                      compute_dtype="float64"):
        assert return_device and kernel == "rbf"
        X_A, Omega, X_B = self._import("kernel_matmul", X_A=X_A, Omega=Omega, X_B=X_B)
        return torch.exp(-gamma * torch.cdist(X_A, X_A if X_B is None else X_B) ** 2) @ Omega

    def rbf_vjp(self, X_A, Omega, H, X_B=None, gamma=0.05, k_tile=1024, compute_dtype="float64", return_device=False):
        assert return_device
        X_A, Omega, H, X_B = self._import("rbf_vjp", X_A=X_A, Omega=Omega, H=H, X_B=X_B)
        with torch.enable_grad():
            a, om = X_A.clone().requires_grad_(), Omega.clone().requires_grad_()
            b = a if X_B is None else X_B.clone().requires_grad_()
            g = torch.tensor(gamma, dtype=a.dtype, requires_grad=True)
            out = torch.exp(-g * ((a[:, None] - b[None]) ** 2).sum(-1)) @ om
        da, dom, dg, *db = torch.autograd.grad(out, (a, om, g) if X_B is None else (a, om, g, b), H)
        return da, db[0] if db else None, dom, float(dg)


@pytest.fixture
def fake_cuda(monkeypatch):
    """Every tensor claims to be on a GPU that is not the current one; the public functions take their CUDA path."""
    fake = _FakeCuda(current="another GPU")
    monkeypatch.setattr(engine, "_get_cuda_module", lambda: fake)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True), raising=False)
    monkeypatch.setattr(torch.cuda, "device", fake.select)
    yield fake
    assert fake.current == "another GPU"             # the caller's choice is restored


@pytest.mark.parametrize("dtype", [torch.float32, F64])
@pytest.mark.parametrize("leaves", [True, False])
@pytest.mark.parametrize("rank", [0, 6])
def test_rbf_kernel_solve_exports_detached_tensors_on_the_current_device(fake_cuda, rank, leaves, dtype):
    """Everything that can require grad does: leaves or results of other operations, and the start tensors."""
    inputs = [_randn(14, 3, grad=True), _randn(14, 2, seed=1, grad=True), _leaf(0.1), _leaf(0.3)]
    inputs = [t.detach().to(dtype).requires_grad_() for t in inputs]
    X, b, mu, gamma = inputs if leaves else [t * 1.0 for t in inputs]
    start = dict(x0=_randn(14, 2, seed=2, grad=True), Z=_randn(14, 2, seed=3, grad=True))
    x, info = rbf_kernel_solve(X, b, mu, gamma=gamma, rank=rank, return_info=True, **start)
    got = torch.autograd.grad(x.square().sum(), inputs)
    assert fake_cuda.calls == ["nystrom_fit"] * (rank > 0) + [
        "nystrom_pcg_batched", "nystrom_pcg_batched", "kernel_matmul", "rbf_vjp"]
    ref = [t.detach().double().requires_grad_() for t in inputs]
    y = torch.linalg.solve(_rbf(ref[0], ref[3]) + ref[2] * torch.eye(14, dtype=F64), ref[1])
    for g, w in zip(got, torch.autograd.grad(y.square().sum(), ref)):
        torch.testing.assert_close(g.double(), w, rtol=2e-3 if dtype == torch.float32 else 1e-6, atol=1e-6)
    if rank:                                         # factors that require grad, reused by a later call
        factors = tuple(f.clone().requires_grad_() for f in info.factors)
        X, b, mu, gamma = inputs
        rbf_kernel_solve(X, b, mu, gamma=gamma, factors=factors).sum().backward()
        assert fake_cuda.calls.count("nystrom_fit") == 1


@pytest.mark.parametrize("mode", ["self", "explicit_alias", "asymmetric"])
def test_rbf_kernel_matmul_exports_detached_tensors_on_the_current_device(fake_cuda, mode):
    X, Om, gamma = _randn(9, 3, grad=True), _randn(9, 2, seed=1, grad=True), _leaf(0.3)
    Xb = {"self": None, "explicit_alias": X, "asymmetric": _randn(9, 3, seed=2, grad=True)}[mode]
    inputs = [X, Om, gamma] + ([Xb] if mode == "asymmetric" else [])
    got = torch.autograd.grad(mt.rbf_kernel_matmul(X, Om, Xb, gamma=gamma).square().sum(), inputs)
    assert fake_cuda.calls == ["kernel_matmul", "rbf_vjp"]
    want = torch.autograd.grad(mt._rbf_matmul_torch(X, Om, X if Xb is None else Xb, gamma).square().sum(), inputs)
    for g, w in zip(got, want):
        torch.testing.assert_close(g, w)


def test_spd_solve_with_a_kernel_operator_exports_detached_tensors_on_the_current_device(fake_cuda):
    """spd_solve has no CUDA call of its own, but its operator can: here K(X, X) from the CUDA kernel."""
    X, b, gamma = _randn(12, 3, grad=True), _randn(12, 2, seed=1, grad=True), _leaf(0.3)
    x = spd_solve(lambda V, X, g: mt.rbf_kernel_matmul(X, V, gamma=g), b, mu=0.1, params=(X, gamma))
    got = torch.autograd.grad(x.square().sum(), (X, b, gamma))
    assert {"kernel_matmul", "rbf_vjp"} == set(fake_cuda.calls)
    y = torch.linalg.solve(_rbf(X, gamma) + 0.1 * torch.eye(12, dtype=F64), b)
    for g, w in zip(got, torch.autograd.grad(y.square().sum(), (X, b, gamma))):
        torch.testing.assert_close(g, w, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("rank", [0, 8])
def test_cuda_engine_call_matches_the_cpu_engine(rank):
    X, B = _randn(3, 30).mT, _randn(2, 30, seed=1).mT          # not row-major, so a conversion is needed
    Z = mt._torch_span_basis(_randn(30, 2, seed=2))

    def run(cuda):
        plan = mt._RbfPlan(0.3, 7, tol=1e-10, max_iters=500, rank=rank, oversample=4, seed=1, factors=None,
                           Z=Z, on_failure="raise")
        first = plan._run_engine(cuda, X.contiguous(), B, 0.1, B * 0.5)
        return first, plan._run_engine(cuda, X.contiguous(), B, 0.1, None)   # the second reuses the factors
    for got, want in zip(run(_FakeCuda()), run(None)):
        torch.testing.assert_close(got[0], want[0], rtol=1e-12, atol=1e-14)
        assert got[1:3] == want[1:3] and got[4] == want[4]
