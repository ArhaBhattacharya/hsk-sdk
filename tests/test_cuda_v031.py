"""v0.3.1 regressions on the GPU path, one numbered row per fix.

Skipped without ``hsk_cuda``. ``test_v031_*.py`` cover the same rows on the CPU.
"""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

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


# ---------------------------------------------------------------------------
# Row 1: certificate probes and refilled columns must be independent of the test matrix
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("compute_u", [True, False])
@pytest.mark.parametrize("make", [np.asarray, sp.csr_matrix])
def test_row1_certificate_bounds_true_error(make, compute_u):
    rng = np.random.default_rng(5)
    U, _ = np.linalg.qr(rng.standard_normal((90, 70)))
    V, _ = np.linalg.qr(rng.standard_normal((70, 70)))
    A = (U * np.linspace(30.0, 1.0, 70)) @ V.T
    for seed in (0, 3, 7, 11, 42, 63):
        r = engine.rsvd_certified(make(A), 12, oversample=0, power_iters=0, seed=seed,
                                  compute_u=compute_u, device="cuda")
        resid = A - r.U @ (r.U.T @ A) if compute_u else A - (A @ r.V) @ r.V.T
        assert r.certified_err >= np.linalg.norm(resid, 2), f"seed={seed}"


@pytest.mark.parametrize("method", ["krylov", "subspace"])
@pytest.mark.parametrize("seed", [0, 7])
def test_row1_dropped_columns_are_refilled_with_new_directions(method, seed):
    """Rank 3 of the 12 requested, so every step has to refill columns."""
    rng = np.random.default_rng(1)
    A = rng.standard_normal((60, 3)) @ rng.standard_normal((3, 50))
    r = engine.rsvd_certified(A, 12, oversample=4, power_iters=2, seed=seed, method=method, device="cuda")
    np.testing.assert_allclose(r.S[:3], np.linalg.svd(A, compute_uv=False)[:3], rtol=1e-10)
    assert (r.S[3:] <= 1e-10 * r.S[0]).all()
    np.testing.assert_allclose(r.V.T @ r.V, np.eye(12), atol=1e-10)


# ---------------------------------------------------------------------------
# Row 4: token hashes must not depend on the device
# ---------------------------------------------------------------------------
def test_row4_activation_sketch_is_the_same_on_cpu_and_cuda():
    torch = _torch_with_cuda()
    from hsk.ml.torch import TorchSparseStackActivationSketch as Sketch
    X = torch.randn(96, 16, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    on_cpu, on_gpu = (Sketch(16, sketch_size=64, seed=9, device=d) for d in ("cpu", "cuda"))
    on_cpu.update(X)
    on_gpu.update(X[:40].cuda())
    on_gpu.update(X[40:].cuda())
    torch.testing.assert_close(on_gpu.sketch.cpu(), on_cpu.sketch, rtol=0, atol=1e-12)
    on_cpu.unlearn(X[40:], token_offset=40)
    on_gpu.unlearn(X[40:], token_offset=40)
    torch.testing.assert_close(on_gpu.sketch.cpu(), on_cpu.sketch, rtol=0, atol=1e-12)


# ---------------------------------------------------------------------------
# Row 5: PCG may only report CONVERGED on the true residual
# ---------------------------------------------------------------------------
def _pcg_problem(n, p=None):
    X = np.random.default_rng(0).standard_normal((n, 3))
    f = ny.implicit_nystrom_fit(X, gamma=0.05, rank=40, seed=1, device="cuda")
    return X, np.random.default_rng(1).standard_normal(n if p is None else (n, p)), f


def _true_rel_residual(X, B, alpha, lam):
    R = B - ny.implicit_kernel_matmul(X, alpha, gamma=0.05, device="cuda") - lam * alpha
    return np.linalg.norm(R / np.linalg.norm(B, axis=0), axis=0)


@pytest.mark.parametrize("n,lam,precondition", [
    (200, 1e-5, False), (200, 1e-5, True), (200, 1e-7, True), (300, 1e-4, True), (300, 1e-6, True), (300, 1e-8, True)])
def test_row5_converged_means_the_true_residual_meets_tol(n, lam, precondition):
    X, b, f = _pcg_problem(n)
    r = ny.nystrom_pcg_solve(X, b, lam, gamma=0.05, tol=1e-10, max_iters=3000,
                             factors=f if precondition else None, device="cuda")
    true_rel = float(_true_rel_residual(X, b, r.alpha, lam))
    assert r.rel_residual == pytest.approx(true_rel, rel=0.05), "the reported residual is not the true one"
    assert r.status == (ny.PcgStatus.CONVERGED if r.rel_residual <= 1e-10 else ny.PcgStatus.MAX_ITERS)
    assert r.iters <= 3000


def test_row5_unreachable_tolerance_reports_the_true_value_per_column():
    X, B, f = _pcg_problem(200, 4)
    B[:, 1] = 0.0
    B[:, 2] *= 1e-150
    B[:, 3] *= 1e150
    r = ny.nystrom_pcg_solve_batched(X, B, 1e-6, gamma=0.05, tol=1e-14, max_iters=1500, factors=f, device="cuda")
    st = ny.PcgStatus
    assert r.status == st.MAX_ITERS
    assert r.col_status == (st.MAX_ITERS, st.ZERO_RHS, st.MAX_ITERS, st.MAX_ITERS)
    live = [0, 2, 3]
    # Same batch as the solver: near the rounding limit, other batch widths can round 1% apart.
    R = B - ny.implicit_kernel_matmul(X, r.alpha, gamma=0.05, device="cuda") - 1e-6 * r.alpha
    true_rel = np.linalg.norm(R[:, live] / np.linalg.norm(B[:, live], axis=0), axis=0)
    np.testing.assert_allclose(r.col_rel_residual[live], true_rel, rtol=0.05)
    assert (r.col_rel_residual[live] > 1e-14).all() and r.col_rel_residual[1] == 0.0
    assert r.rel_residual == float(r.col_rel_residual.max())
    np.testing.assert_array_equal(r.alpha[:, 1], 0.0)


# ---------------------------------------------------------------------------
# Rows 6-8: PyTorch gradients and errors of the real kernel
# ---------------------------------------------------------------------------
def test_row6_backward_uses_the_gamma_seen_by_forward():
    torch = _torch_with_cuda()
    from hsk.ml.torch import rbf_kernel_matmul
    X = torch.randn(9, 3, dtype=torch.float64, device="cuda", requires_grad=True)
    Om = torch.randn(9, 2, dtype=torch.float64, device="cuda")

    def grad(gamma, later):
        out = rbf_kernel_matmul(X, Om, gamma=gamma).sum()
        gamma.fill_(later)                           # in place, after the forward pass
        return torch.autograd.grad(out, X)[0]

    want, got = (grad(torch.tensor(0.3, dtype=torch.float64, device="cuda"), later) for later in (0.3, 3.0))
    assert float(want.abs().max()) > 0.0
    torch.testing.assert_close(got, want, rtol=1e-12, atol=0)


def test_row7_double_backward_raises():
    torch = _torch_with_cuda()
    from hsk.ml.torch import rbf_kernel_matmul
    X = torch.randn(9, 3, dtype=torch.float64, device="cuda", requires_grad=True)
    Om = torch.randn(9, 2, dtype=torch.float64, device="cuda")
    loss = rbf_kernel_matmul(X, Om, gamma=0.3).sum() + (X ** 3).sum()
    with pytest.raises(RuntimeError, match="double backward"):
        torch.autograd.grad(loss, X, create_graph=True)


def test_row8_out_of_memory_reaches_the_caller():
    torch = _torch_with_cuda()
    from hsk.ml.torch import rbf_kernel_matmul
    kw = dict(dtype=torch.float64, device="cuda")
    with pytest.raises(RuntimeError, match="HSK CUDA error.*out of memory"):  # a 320 GB result
        rbf_kernel_matmul(torch.zeros(200_000, 1, **kw), torch.ones(1, 200_000, **kw), torch.zeros(1, 1, **kw))


# ---------------------------------------------------------------------------
# CUDA keeps an error until it is read, so a caught failure must not reach the next call
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("update", ["coo", "csr", "dense"])
def test_failed_call_does_not_affect_the_next_one(update):
    A = np.arange(1.0, 49.0).reshape(8, 6)
    csr = sp.csr_matrix(A)
    coo = csr.tocoo()
    want, got = (cuda.GpuStreamingSketch(8, 6, 3, 2, 4.0, 8.0, 19, "hybrid", 4, 4) for _ in range(2))
    add = {
        "coo": lambda sk: sk.update_coo(coo.row, coo.col, coo.data),
        "csr": lambda sk: sk.update_csr(csr.indptr, csr.indices, csr.data),
        "dense": lambda sk: sk.update_dense(A),
    }[update]
    add(want)
    with pytest.raises(RuntimeError, match="HSK CUDA error.*out of memory"):   # about 1 TB of state
        cuda.GpuStreamingSketch(2_000_000_000, 600, 50, 10, 4.0, 8.0, 19, "hybrid", 4, 4)
    add(got)                                         # used to raise, for COO and CSR after adding the data
    np.testing.assert_allclose(got.yt, want.yt, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(got.w, want.w, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# Row 9: non-finite state must never be finalized, loaded or merged
# ---------------------------------------------------------------------------
def _sketch(family):
    sk = cuda.GpuStreamingSketch(8, 6, 3, 2, 4.0, 8.0, 19, family, 4, 4)
    sk.update_dense(np.arange(48.0).reshape(8, 6))
    return sk


def _assert_rejected_without_a_trace(sk, *ops):
    keep = sk.yt.copy(), sk.w.copy()
    for op in ops:
        with pytest.raises(ValueError, match="finite"):
            op()
        np.testing.assert_array_equal(sk.yt, keep[0])
        np.testing.assert_array_equal(sk.w, keep[1])


@pytest.mark.parametrize("family", ["hybrid", "sparsestack"])
def test_row9_overflowed_state_is_never_used(family):
    bad, good = _sketch(family), _sketch(family)
    for _ in range(8):
        bad.update_coo([0], [1], [1.7e308])          # each update is finite, their sum is not
    assert not np.isfinite(bad.yt).all()
    blob = bad.serialize()                           # valid checksum, non-finite payload
    with pytest.raises(ValueError, match="finite"):
        bad.finalize(2)
    with pytest.raises(ValueError, match="finite"):
        cuda.GpuStreamingSketch.deserialize(blob)
    _assert_rejected_without_a_trace(
        good, lambda: good.merge(bad), lambda: good.merge_bytes(blob), lambda: good.load_bytes(blob))


@pytest.mark.parametrize("family", ["hybrid", "sparsestack"])
def test_row9_overflowing_merge_changes_nothing(family):
    a, b = _sketch(family), _sketch(family)
    for s in (a, b):
        while max(np.abs(s.yt).max(), np.abs(s.w).max()) < 0.9e308:
            s.update_coo([7], [5], [1.7e308])        # one entry per bucket: finite alone, not summed
        assert np.isfinite(s.yt).all() and np.isfinite(s.w).all()
    _assert_rejected_without_a_trace(a, lambda: a.merge(b), lambda: a.merge_bytes(b.serialize()))


# ---------------------------------------------------------------------------
# Row 16: the Nystrom shift is relative to the kernel's scale
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("scale", [1e-60, 1e-8, 1.0, 1e8])
def test_row16_nystrom_shift_is_relative(scale):
    X = np.random.default_rng(3).standard_normal((60, 5))
    ref = np.linalg.eigvalsh(X @ X.T)[::-1][:5]
    f = ny.implicit_nystrom_fit(X * scale, kernel="linear", rank=5, oversample=5, seed=2, device="cuda")
    np.testing.assert_allclose(f.Lambda / scale**2, ref, rtol=1e-9)


def test_row16_nystrom_zero_kernel():
    f = ny.implicit_nystrom_fit(np.zeros((12, 3)), kernel="linear", rank=4, oversample=2, device="cuda")
    np.testing.assert_array_equal(f.Lambda, 0.0)
    np.testing.assert_allclose(f.U.T @ f.U, np.eye(4), atol=1e-12)


# ---------------------------------------------------------------------------
# Row 18: host dense updates must stage on the device that is current
# ---------------------------------------------------------------------------
def test_row18_dense_staging_follows_the_current_device():
    torch = _torch_with_cuda()
    if cuda.device_count() < 2 or torch.cuda.device_count() < 2:
        pytest.skip("needs two GPUs")
    before = torch.cuda.current_device()
    try:
        states = []
        for device in (0, 1, 0):
            torch.cuda.set_device(device)
            states.append(_sketch("hybrid").yt)
    finally:
        torch.cuda.set_device(before)
    np.testing.assert_array_equal(states[1], states[0])
    np.testing.assert_array_equal(states[2], states[0])
