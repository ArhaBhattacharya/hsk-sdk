"""Wave D CUDA protocol and parity checks, skipped without the optional extension."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
import textwrap

import numpy as np
import pytest
import hsk
from hsk import engine
from hsk.nystrom import PcgStatus

try:
    cuda = engine._get_cuda_module()  # a plain import skips the CUDA 12 preload that CUDA 13 hosts need
except RuntimeError:
    cuda = None

pytestmark = pytest.mark.skipif(cuda is None, reason="optional hsk_cuda extension is unavailable")


def _sketch(family="hybrid", zeta=4):
    return cuda.GpuStreamingSketch(8, 6, 3, 2, 4.0, 8.0, 19, family, zeta, zeta)


def test_device_tensor_dlpack_protocol_and_read_only():
    sketch = _sketch()
    device_tensor = sketch.finalize_with_diagnostics(2, return_device=True)[0]
    assert device_tensor.__dlpack_device__()[0] == 2
    for stream in (-1, 1, 2):
        capsule = device_tensor.__dlpack__(stream=stream)
        assert capsule is not None
    for stream in (0, -2):
        with pytest.raises(ValueError):
            device_tensor.__dlpack__(stream=stream)
    copied = device_tensor.__dlpack__(stream=1, copy=True)
    assert copied is not None
    with pytest.raises(BufferError):
        device_tensor.__dlpack__(dl_device=(1, 0))
    with pytest.raises(BufferError):
        device_tensor.__dlpack__(copy=False, dl_device=(2, device_tensor.device_id + 1))
    interface = device_tensor.__cuda_array_interface__
    assert interface["version"] == 3
    assert interface["stream"] == 1
    assert interface["data"][1] is True

    class CaiInput:
        pass

    for stream in (0, -2):
        input_array = CaiInput()
        input_array.__cuda_array_interface__ = dict(interface, stream=stream)
        with pytest.raises(ValueError):
            sketch.update_dense_block(input_array)


def test_cpu_and_cuda_nanobind_modules_can_coexist():
    if any(importlib.util.find_spec(name) is None for name in ("hsk.hsk_cuda", "hsk.hsk_native")):
        pytest.skip("both package-local native extensions are required")

    # Use a fresh process: pytest collection may have imported both modules already.
    script = textwrap.dedent("""
        import warnings

        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*GpuStreamingSketch.*", category=RuntimeWarning)
            import hsk
            from hsk import engine
            cuda = engine._get_cuda_module()  # preloads the pip CUDA 12 libraries first
            import hsk.hsk_native as native
            import numpy as np

            gpu = cuda.GpuStreamingSketch(8, 6, 3, 2)
            cpu = hsk.StreamingSketch(8, 6, 3, oversample=2, device="cpu")
            cpu_native = native.StreamingLowRank(8, 6, 3, oversample=2)
            gpu.update_coo([0], [1], [2.0])
            cpu.update_coo([0], [1], [2.0])
            cpu_native.update(0, 1, 2.0)
            np.testing.assert_allclose(cpu_native.yt, gpu.yt, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(cpu.yt, gpu.yt, rtol=1e-12, atol=1e-12)
    """)
    subprocess.run([sys.executable, "-c", script], check=True)


def test_noncontiguous_memoryview_is_rejected():
    sketch = _sketch()
    backing = bytearray(range(64))
    view = memoryview(backing)[::2]
    with pytest.raises((BufferError, ValueError)):
        sketch.load_bytes(view)


@pytest.mark.parametrize("family,zeta", [("hybrid", 4), ("sparsestack", 4), ("sparsestack", 6)])
def test_hsk2_cpu_gpu_roundtrip_and_read_only_hsk1(family, zeta):
    sketch = cuda.GpuStreamingSketch(8, 8, 4, 2, 4.0, 8.0, 19, family, zeta, zeta)
    rows = np.array([0, 1, 2, 3], dtype=np.int32)
    cols = np.array([1, 2, 3, 4], dtype=np.int32)
    vals = np.array([1.0, -2.0, 3.0, 4.0], dtype=np.float32)
    sketch.update_coo(rows, cols, vals)
    blob = sketch.serialize()
    info = cuda.inspect_bytes(blob)
    assert info["blob_bytes"] == len(blob)
    assert info["sketch_family"] == family
    clone = cuda.GpuStreamingSketch.deserialize(blob)
    np.testing.assert_array_equal(clone.yt, sketch.yt)
    np.testing.assert_array_equal(clone.w, sketch.w)

    if family == "sparsestack":
        hybrid = cuda.GpuStreamingSketch(8, 8, 4, 2, 4.0, 8.0, 19, "hybrid", 4, 4)
        with pytest.raises(ValueError, match="family"):
            hybrid.load_bytes(blob)

    cpu = hsk.StreamingSketch(8, 6, 3, oversample=2, seed=19)
    cpu.update_dense(np.arange(48, dtype=np.float64).reshape(8, 6))
    hsk1 = cpu.to_bytes()
    old_format = cuda.GpuStreamingSketch.deserialize(hsk1)
    assert old_format.m == 8 and old_format.n == 6


@pytest.mark.parametrize("index_dtype", [np.int32, np.int64])
@pytest.mark.parametrize("value_dtype", [np.float32, np.float64])
def test_chunked_host_csr_coo_validation_is_atomic(index_dtype, value_dtype):
    coo, csr = _sketch(), _sketch()
    rows = np.array([0, 1], dtype=index_dtype)
    cols = np.array([1, 2], dtype=index_dtype)
    values = np.array([1, 2], dtype=value_dtype)
    indptr = np.array([0, 1, 2, 2, 2, 2, 2, 2, 2], dtype=index_dtype)
    coo.update_coo(rows, cols, values)
    csr.update_csr(indptr, cols, values)
    np.testing.assert_allclose(coo.yt, csr.yt, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(coo.w, csr.w, rtol=1e-12, atol=1e-12)
    before_coo = coo.yt.copy(), coo.w.copy()
    before_csr = csr.yt.copy(), csr.w.copy()

    with pytest.raises(IndexError):
        coo.update_coo(np.array([0, 99], dtype=index_dtype), cols, values)
    with pytest.raises(IndexError):
        csr.update_csr(indptr, np.array([1, 99], dtype=index_dtype), values)
    bad_indptr = indptr.copy()
    bad_indptr[2] = 0
    with pytest.raises(ValueError):
        csr.update_csr(bad_indptr, cols, values)

    nonfinite = np.array([1, np.nan], dtype=value_dtype)
    for vals, scale in [(values, np.inf), (values, np.finfo(np.float64).max), (nonfinite, 0.0)]:
        with pytest.raises(ValueError):
            coo.update_coo(rows, cols, vals, scale=scale)
        with pytest.raises(ValueError):
            csr.update_csr(indptr, cols, vals, scale=scale)

    for sketch, (before_y, before_w) in [(coo, before_coo), (csr, before_csr)]:
        np.testing.assert_array_equal(sketch.yt, before_y)
        np.testing.assert_array_equal(sketch.w, before_w)


def test_nystrom_power_iters_zero_and_one():
    X = np.random.default_rng(5).standard_normal((24, 4))
    zero = cuda.nystrom_fit(X, rank=5, oversample=2, power_iters=0, seed=7)
    one = cuda.nystrom_fit(X, rank=5, oversample=2, power_iters=1, seed=7)
    assert zero[0].shape == one[0].shape == (24, 5)
    assert np.isfinite(zero[1]).all() and np.isfinite(one[1]).all()


def test_cuda_opt_in_float32_and_vjp_host_and_device():
    rng = np.random.default_rng(31)
    X = np.ascontiguousarray(rng.normal(size=(7, 3)), dtype=np.float32)
    Om = np.asfortranarray(rng.normal(size=(7, 2)), dtype=np.float32)
    Y = hsk.implicit_kernel_matmul(X, Om, device="cuda", compute_dtype="float32")
    assert Y.dtype == np.float32
    pred = hsk.implicit_kernel_predict(X[:3], X, Om, device="cuda", compute_dtype="fp32")
    assert pred.dtype == np.float32
    U, L, _ = hsk.implicit_nystrom_fit(X, rank=3, oversample=1, device="cuda", compute_dtype="float32")
    assert U.dtype == np.float32 and L.dtype == np.float32
    td = cuda.kernel_matmul(X, Om, compute_dtype="fp32", return_device=True)
    assert td.__dlpack_device__()[0] == 2
    assert td.__cuda_array_interface__["typestr"] == "<f4"
    try:
        import torch
    except ImportError:
        torch = None
    if torch is not None:
        np.testing.assert_allclose(
            torch.from_dlpack(td).cpu().numpy(),
            cuda.kernel_matmul(X, Om, compute_dtype="float32"),
        )

    H = np.asfortranarray(rng.normal(size=(7, 2)), dtype=np.float32)
    grads = cuda.rbf_vjp(X, Om, H, gamma=0.12, compute_dtype="float32")
    assert len(grads) == 4 and grads[0].dtype == grads[2].dtype == np.float32
    grads_dev = cuda.rbf_vjp(X, Om, H, gamma=0.12, compute_dtype="fp32", return_device=True)
    assert all(t is None or t.__dlpack_device__()[0] == 2 for t in grads_dev[:3])


@pytest.mark.parametrize("mode", ["asymmetric", "self", "explicit_alias"])
def test_cuda_torch_rbf_kernel_gradcheck(mode):
    torch = pytest.importorskip("torch")
    from hsk.ml.torch import rbf_kernel_matmul
    torch.manual_seed(13)
    xa = torch.randn(3, 2, dtype=torch.float64, device="cuda", requires_grad=True)
    xb = (None if mode == "self" else xa if mode == "explicit_alias" else
          torch.randn(4, 2, dtype=torch.float64, device="cuda", requires_grad=True))
    rows = xa.shape[0] if mode != "asymmetric" else xb.shape[0]
    omega = torch.randn(rows, 2, dtype=torch.float64, device="cuda", requires_grad=True)
    gamma = torch.tensor(0.21, dtype=torch.float64, device="cuda", requires_grad=True)
    # The VJP kernel adds each pair's term with atomicAdd. The order varies from run to run, and with it
    # the rounding: at most about 1e-14 for sums this small. Anything larger is a bug.
    tol = dict(eps=1e-6, atol=1e-5, rtol=1e-4, nondet_tol=1e-12)
    if mode == "self":
        assert torch.autograd.gradcheck(lambda a, o, g: rbf_kernel_matmul(a, o, gamma=g),
                                        (xa, omega, gamma), **tol)
    else:
        assert torch.autograd.gradcheck(lambda a, o, b, g: rbf_kernel_matmul(a, o, b, gamma=g),
                                        (xa, omega, xb, gamma), **tol)


@pytest.mark.parametrize("mode", ["asymmetric", "self"])
def test_cuda_rbf_vjp_repeats_to_rounding(mode, record_property):
    """Repeated calls may differ only by the order of additions. Large enough for many blocks and tiles."""
    rng = np.random.default_rng(13)
    X, Om, H = rng.normal(size=(300, 4)), rng.normal(size=(300, 2)), rng.normal(size=(300, 2))
    Xb = rng.normal(size=(280, 4)) if mode == "asymmetric" else None
    if Xb is not None:
        Om = Om[:280]
    args = (X, np.asfortranarray(Om), np.asfortranarray(H), Xb)
    first = cuda.rbf_vjp(*args, gamma=0.21, k_tile=128)
    b = X if Xb is None else Xb
    d = X[:, None] - b[None]
    sq = (d ** 2).sum(-1)
    K = np.exp(-0.21 * sq)
    weight = np.abs(H @ Om.T) * K
    terms = 0.42 * weight[:, :, None] * np.abs(d)             # magnitudes of what the kernel adds up
    total_a, total_b = terms.sum(1), terms.sum(0)
    if Xb is None:
        total_a = total_a + total_b
    bound = [total_a, total_b, K.T @ np.abs(H), (weight * sq).sum()]
    worst = 0.0
    for _ in range(30):
        again = cuda.rbf_vjp(*args, gamma=0.21, k_tile=128)
        for name, one, two, size in zip(("X_A", "X_B", "Omega", "gamma"), first, again, bound):
            if one is None:
                continue
            diff = np.abs(np.asarray(one) - np.asarray(two))
            assert (diff <= 1e-13 * size).all(), f"{name}: {diff.max():.3e}"
            worst = max(worst, float(diff.max()))
    record_property("max_repeat_diff", f"{worst:.3e}")


@pytest.mark.parametrize("status,rhs,max_iters", [
    (PcgStatus.CONVERGED, np.array([1.0, 0.0, 0.0, 0.0]), 20),
    (PcgStatus.MAX_ITERS, np.array([1.0, 1.0, 0.0, 0.0]), 1),
    (PcgStatus.ZERO_RHS, np.zeros(4), 20),
    (PcgStatus.BREAKDOWN, np.array([0.0, 0.0, 1.0, 0.0]), 20),
])
def test_cuda_pcg_seven_tuple_status(status, rhs, max_iters):
    X = np.ascontiguousarray(np.diag([2.0, 1.0, 0.0, 1.0]))
    B = np.asfortranarray(rhs[:, None])
    kwargs = dict(kernel="linear", lam=0.0, tol=1e-10, max_iters=max_iters, device="cuda")
    batched = hsk.nystrom_pcg_solve_batched(X, B, **kwargs)
    single = hsk.nystrom_pcg_solve(X, rhs, **kwargs)
    assert batched.status == status
    assert single.status == status
    assert batched.col_status == (status,)


def test_legacy_parity_exports_and_device_dense_update():
    rng = np.random.default_rng(11)
    assert cuda.device_count() >= 1

    # Sketch merge + CAI views + device-resident dense update (via DeviceTensor).
    s1 = _sketch()
    s2 = _sketch()
    blk = rng.standard_normal((8, 6))
    s1.update_dense(blk)
    s2.update_dense_block(blk, row_offset=0, col_offset=0, scale=1.0)
    assert s1.yt_cuda_array_interface["version"] == 3
    assert s1.w_cuda_array_interface["version"] == 3
    s1.merge(s2)
    np.testing.assert_allclose(s1.yt, 2.0 * s2.yt)

    u_dev, _s_dev, _v_dev = s2.finalize(3, return_device=True)
    s_dev = _sketch()
    s_dev.update_dense_block(u_dev, row_offset=0, col_offset=0, scale=1.0)
    assert np.isfinite(s_dev.yt).all()

    # Host and device parity for kernel_matmul / kernel_predict / nystrom_pcg(_batched).
    X = np.ascontiguousarray(rng.standard_normal((16, 4)), dtype=np.float64)
    Om = np.asfortranarray(rng.standard_normal((16, 2)), dtype=np.float64)
    B = np.asfortranarray(rng.standard_normal((16, 2)), dtype=np.float64)
    Y_host = cuda.kernel_matmul(X, Om, kernel="rbf", gamma=0.1)
    Y_pred = cuda.kernel_predict(X, X, "rbf", 0.1, Om)
    np.testing.assert_allclose(Y_host, Y_pred, rtol=1e-12, atol=1e-12)
    U, L, _nu = cuda.nystrom_fit(X, kernel="rbf", gamma=0.1, rank=6, oversample=2, seed=3)
    sol1 = cuda.nystrom_pcg(X, "rbf", 0.1, 0.2, B, U, L)
    sol2 = cuda.nystrom_pcg_batched(X, "rbf", 0.1, 0.2, B, U, L)
    np.testing.assert_allclose(sol1[0], sol2[0], rtol=1e-12, atol=1e-12)
    assert len(sol1[3]) == 2 and len(sol1[4]) == 2

    # Pipelined Block Krylov dense + stream with method='subspace' and compute_u=False.
    A = np.ascontiguousarray(rng.standard_normal((16, 6)), dtype=np.float64)
    u_none, sv, vt = cuda.pipelined_block_krylov_dense(
        A, rank=3, oversample=2, power_iters=1, method="subspace", compute_u=False, tile_rows=8
    )
    assert u_none is None and sv.shape == (3,) and vt.shape == (6, 3)
    u_none_s, sv_s, vt_s = cuda.pipelined_block_krylov_stream(
        16, 6, 8, lambda _t, r0, rows: A[r0:r0 + rows],
        rank=3, oversample=2, power_iters=1, method="subspace", compute_u=False,
    )
    assert u_none_s is None and sv_s.shape == (3,) and vt_s.shape == (6, 3)


def _d2b_centred_signal():
    rng = np.random.default_rng(241)
    left = rng.normal(size=(18, 2))
    return np.vstack((left, -left)) @ rng.normal(size=(2, 11))


def _d2b_right_vectors(vectors, n_features, rank):
    # Use columns for comparisons whether the result exposes V or V.T.
    if vectors.shape == (rank, n_features):
        vectors = vectors.T
    assert vectors.shape == (n_features, rank)
    return vectors


@pytest.mark.parametrize("compute_u", [True, False])
def test_cuda_rsvd_csr_duplicates_without_densification(monkeypatch, compute_u):
    sparse = pytest.importorskip("scipy.sparse")
    a = _d2b_centred_signal()
    a[[0, 7, 8, -1]] = 0.0
    canonical = sparse.csr_matrix(a)
    # Two entries per coordinate, in reverse column order within each row.
    data = np.repeat(canonical.data.reshape(-1, a.shape[1])[:, ::-1].ravel() * 0.5, 2)
    indices = np.tile(np.repeat(np.arange(a.shape[1] - 1, -1, -1, dtype=np.int32), 2),
                      np.count_nonzero(np.diff(canonical.indptr)))
    duplicate = sparse.csr_matrix((data, indices, 2 * canonical.indptr), shape=a.shape)
    assert not duplicate.has_canonical_format

    kw = dict(rank=2, oversample=3, power_iters=2, seed=242, compute_u=compute_u)
    u_cpu, s_cpu, v_cpu, *_ = hsk.rsvd_certified(canonical, device="cpu", **kw)

    def reject_toarray(*args, **kwargs):
        pytest.fail("CUDA CSR Block Krylov must not densify its input")

    monkeypatch.setattr(sparse.csr_matrix, "toarray", reject_toarray)
    u_gpu, s_gpu, v_gpu, *_ = hsk.rsvd_certified(duplicate, device="cuda", **kw)
    np.testing.assert_allclose(s_gpu, s_cpu, rtol=1e-9, atol=1e-10)
    v_gpu = _d2b_right_vectors(v_gpu, a.shape[1], kw["rank"])
    v_cpu = _d2b_right_vectors(v_cpu, a.shape[1], kw["rank"])
    np.testing.assert_allclose(v_gpu @ v_gpu.T, v_cpu @ v_cpu.T, rtol=0, atol=1e-9)
    if compute_u:
        np.testing.assert_allclose((u_gpu * s_gpu) @ v_gpu.T, a, rtol=0, atol=1e-9)
    else:
        assert u_gpu is None


@pytest.mark.parametrize("layout", ["dense", "csr", "csr_row_blocks"])
@pytest.mark.parametrize("shift", [2.0, 1e6])
def test_cuda_rsvd_implicit_col_mean(layout, shift):
    planted = _d2b_centred_signal()
    mu = shift + np.linspace(-0.5, 0.5, planted.shape[1])
    shifted = planted + mu
    if layout == "dense":
        blocks = [(shifted, planted)]
    else:
        sparse = pytest.importorskip("scipy.sparse")
        csr = sparse.csr_matrix(shifted)
        if layout == "csr":
            blocks = [(csr, planted)]
        else:
            # Use the same supplied mean on unequal row blocks, not each
            # block's own mean: these are slices of one centred operator.
            blocks = [(csr[lo:hi], planted[lo:hi]) for lo, hi in ((0, 9), (9, 22), (22, 36))]

    rank = 2
    kw = dict(rank=rank, oversample=3, power_iters=2, seed=243, compute_u=True, col_mean=mu)
    atol = 2e-7 if shift == 1e6 else 2e-9
    for block, ref in blocks:
        u_cpu, s_cpu, v_cpu, *_ = hsk.rsvd_certified(block, device="cpu", **kw)
        u_gpu, s_gpu, v_gpu, *_ = hsk.rsvd_certified(block, device="cuda", **kw)
        v_cpu = _d2b_right_vectors(v_cpu, ref.shape[1], rank)
        v_gpu = _d2b_right_vectors(v_gpu, ref.shape[1], rank)
        exact = np.linalg.svd(ref, compute_uv=False)[:rank]
        np.testing.assert_allclose(s_gpu, s_cpu, rtol=0, atol=atol)
        np.testing.assert_allclose(s_gpu, exact, rtol=0, atol=atol)
        np.testing.assert_allclose((u_gpu * s_gpu) @ v_gpu.T, (u_cpu * s_cpu) @ v_cpu.T,
                                   rtol=0, atol=atol)
        np.testing.assert_allclose((u_gpu * s_gpu) @ v_gpu.T, ref, rtol=0, atol=atol)


@pytest.mark.parametrize("layout", ["dense", "csr"])
def test_cuda_certified_pca_centring(layout):
    from hsk.ml import HSKPCA

    planted = _d2b_centred_signal()
    x = planted + np.linspace(2.0, 4.0, planted.shape[1])
    if layout == "csr":
        x = pytest.importorskip("scipy.sparse").csr_matrix(x)
    kw = dict(n_components=2, mode="certified", center=True)
    cpu = HSKPCA(device="cpu", **kw)
    gpu = HSKPCA(device="cuda", **kw)
    cpu.fit(x)
    gpu.fit(x)
    scores_cpu = cpu.transform(x)
    scores_gpu = gpu.transform(x)
    assert scores_gpu.shape == scores_cpu.shape == (planted.shape[0], 2)
    np.testing.assert_allclose(scores_gpu.mean(axis=0), 0.0, rtol=0, atol=1e-9)
    # Comparing Gram matrices removes arbitrary component signs.
    gram_gpu = scores_gpu @ scores_gpu.T
    np.testing.assert_allclose(gram_gpu, scores_cpu @ scores_cpu.T, rtol=1e-8, atol=1e-9)
    np.testing.assert_allclose(gram_gpu, planted @ planted.T, rtol=1e-8, atol=1e-9)

    with pytest.raises(ValueError):
        HSKPCA(device="cuda", user_bias=True, **kw).fit(x)
