import struct
import tracemalloc

import numpy as np
import pytest
import scipy.sparse as sp
import hsk
from hsk import engine as _eng


def test_public_export_coherence_without_optional_imports():
    import hsk.ml as hsk_ml

    assert all(hasattr(hsk, name) for name in hsk.__all__)
    assert hsk_ml.__all__ == [*hsk_ml._SUBMODULES, *hsk_ml._EXPORTS.keys()]


@pytest.mark.parametrize("idx_dtype", [np.int32, np.int64])
def test_update_csr_matches_coo_and_deletes_exact(idx_dtype):
    rng = np.random.default_rng(42)
    A = sp.random(1200, 900, density=0.015, format="csr", random_state=rng, dtype=np.float64)
    A.indptr = A.indptr.astype(idx_dtype, copy=False)
    A.indices = A.indices.astype(idx_dtype, copy=False)

    sk_csr = hsk.StreamingSketch(1200, 900, rank=12, seed=7)
    sk_coo = hsk.StreamingSketch(1200, 900, rank=12, seed=7)

    sk_csr.update_csr(A)
    coo = A.tocoo()
    sk_coo.update_coo(coo.row, coo.col, coo.data)

    np.testing.assert_allclose(sk_csr.yt, sk_coo.yt, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sk_csr.w, sk_coo.w, rtol=1e-12, atol=1e-12)

    # Scale factor != 1.0
    sk_csr.update_csr(A, scale=0.5)
    sk_coo.update_coo(coo.row, coo.col, 0.5 * coo.data)
    np.testing.assert_allclose(sk_csr.yt, sk_coo.yt, rtol=1e-12, atol=1e-12)

    # Exact turnstile deletion via scale=-1.5
    sk_csr.update_csr(A, scale=-1.5)
    assert np.max(np.abs(sk_csr.yt)) < 1e-11
    assert np.max(np.abs(sk_csr.w)) < 1e-11


def test_update_csr_spare_capacity_and_csc_conversion():
    A = sp.random(300, 250, density=0.02, format="csr", random_state=1)
    # Simulate over-allocated buffers past indptr[-1] with garbage beyond nnz
    nnz = int(A.indptr[-1])
    padded_indices = np.concatenate([A.indices, np.array([999999, -5], dtype=A.indices.dtype)])
    padded_data = np.concatenate([A.data, np.array([np.nan, np.inf], dtype=np.float64)])
    A_padded = sp.csr_matrix((A.data.copy(), A.indices.copy(), A.indptr.copy()), shape=A.shape)
    A_padded.indices = padded_indices
    A_padded.data = padded_data

    sk1 = hsk.StreamingSketch(300, 250, rank=8, seed=99)
    sk2 = hsk.StreamingSketch(300, 250, rank=8, seed=99)
    sk1.update_csr(A_padded)
    sk2.update_csr(A.tocsc())  # auto-converts non-CSR sparse input

    np.testing.assert_allclose(sk1.yt, sk2.yt, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sk1.w, sk2.w, rtol=1e-12, atol=1e-12)


def test_update_csr_atomic_validation():
    A = sp.random(200, 150, density=0.05, format="csr", random_state=3)
    sk = hsk.StreamingSketch(200, 150, rank=6, seed=5)
    sk.update_csr(A)
    yt_before = sk.yt.copy()
    w_before = sk.w.copy()

    # 1. Non-sparse input -> TypeError
    with pytest.raises(TypeError):
        sk.update_csr(A.toarray())

    # 2. Wrong shape -> ValueError
    with pytest.raises(ValueError):
        sk.update_csr(sp.csr_matrix((199, 150)))

    # 3. Non-finite scale -> ValueError
    with pytest.raises(ValueError):
        sk.update_csr(A, scale=float("nan"))

    # 4. Out-of-bounds column index -> IndexError
    bad_col = A.copy()
    bad_col.indices = bad_col.indices.copy()
    bad_col.indices[len(bad_col.indices) // 2] = 150
    with pytest.raises(IndexError):
        sk.update_csr(bad_col)

    # 5. Negative column index -> IndexError
    neg_col = A.copy()
    neg_col.indices = neg_col.indices.copy()
    neg_col.indices[-1] = -1
    with pytest.raises(IndexError):
        sk.update_csr(neg_col)

    # 6. NaN in data (even with scale=0.0) -> ValueError
    bad_val = A.copy()
    bad_val.data = bad_val.data.copy()
    bad_val.data[-1] = np.nan
    with pytest.raises(ValueError):
        sk.update_csr(bad_val, scale=0.0)

    # 7. Corrupt indptr -> ValueError
    bad_ptr = A.copy()
    bad_ptr.indptr = bad_ptr.indptr.copy()
    bad_ptr.indptr[10] = bad_ptr.indptr[9] - 1
    with pytest.raises(ValueError):
        sk.update_csr(bad_ptr)

    # Sketch state must remain completely untouched across all failed calls
    np.testing.assert_array_equal(sk.yt, yt_before)
    np.testing.assert_array_equal(sk.w, w_before)


def test_finalize_clamps_k_to_rank():
    rng = np.random.default_rng(0)
    A = sp.random(100, 80, density=0.1, format="csr", random_state=rng)
    sk = hsk.StreamingSketch(100, 80, rank=5, oversample=10, seed=11)
    sk.update_csr(A)

    U, S, V = sk.finalize(12)  # > rank (5), < l (15)
    assert U.shape == (100, 5)
    assert S.shape == (5,)
    assert V.shape == (80, 5)

    with pytest.raises(ValueError):
        sk.finalize(0)


@pytest.mark.skipif(hsk.BACKEND != "native", reason="HSK2/HSK1 blobs require native backend")
def test_corrupt_blob_raises_expected_errors():
    sk = hsk.StreamingSketch(50, 40, rank=4, seed=1)
    sk.update_coo([0, 1], [2, 3], [1.5, -2.0])
    blob = sk.to_bytes()
    assert blob[:4] == b"HSK2"
    assert len(blob) == hsk.HEADER_BYTES + sk.memory_bytes()
    assert hsk.HEADER_BYTES == 96 and hsk.HEADER_BYTES_V1 == 88

    target = hsk.StreamingSketch(50, 40, rank=4, seed=1)
    target.update_coo([4], [5], [3.0])
    yt_before = target.yt.copy()
    w_before = target.w.copy()

    # Truncated header/payload or bad magic -> ValueError
    for bad_header in (blob[:40], blob[:-1], b"XXXX" + blob[4:]):
        with pytest.raises(ValueError):
            hsk.StreamingSketch.from_bytes(bad_header)
        with pytest.raises(ValueError):
            target.load_bytes(bad_header)
        with pytest.raises(ValueError):
            target.merge_bytes(bad_header)
        with pytest.raises(ValueError):
            hsk.StreamingSketch.inspect_bytes(bad_header)

    # Flipped payload byte (after 96-byte header) -> RuntimeError (checksum mismatch)
    flipped = bytearray(blob)
    flipped[104] ^= 0xFF
    bad_payload = bytes(flipped)
    with pytest.raises(RuntimeError):
        hsk.StreamingSketch.from_bytes(bad_payload)
    with pytest.raises(RuntimeError):
        target.load_bytes(bad_payload)
    with pytest.raises(RuntimeError):
        target.merge_bytes(bad_payload)

    # Failed load_bytes/merge_bytes must leave target sketch untouched
    np.testing.assert_array_equal(target.yt, yt_before)
    np.testing.assert_array_equal(target.w, w_before)


@pytest.mark.skipif(hsk.BACKEND != "native", reason="HSK2/HSK1 blobs require native backend")
def test_hsk1_readonly_compat_and_o27_noncontiguous_memoryview():
    sk = hsk.StreamingSketch(50, 40, rank=4, oversample=6, core_factor=3.0, c_factor=8.0, seed=42)
    sk.update_coo([0, 1, 2], [3, 4, 5], [1.5, -2.0, 0.75])
    hsk2_blob = sk.to_bytes()
    assert hsk2_blob[:4] == b"HSK2"
    assert len(hsk2_blob) == 96 + sk.memory_bytes()

    hdr2 = hsk.StreamingSketch.inspect_bytes(hsk2_blob)
    assert hdr2["version"] == 2
    assert hdr2["sketch_family"] == "hybrid"
    assert hdr2["c_factor"] == 8.0

    # Synthesize bit-exact legacy 88-byte HSK1 blob from HSK2 blob (same payload & checksum)
    hsk1_blob = struct.pack("<II", 0x314B5348, 1) + hsk2_blob[8:80] + hsk2_blob[88:]
    assert hsk1_blob[:4] == b"HSK1"
    assert len(hsk1_blob) == 88 + sk.memory_bytes()

    hdr1 = hsk.StreamingSketch.inspect_bytes(hsk1_blob)
    assert hdr1["version"] == 1
    assert hdr1["sketch_family"] == "hybrid"
    assert (hdr1["m"], hdr1["n"], hdr1["rank"], hdr1["seed"]) == (50, 40, 4, 42)

    sk_from_v1 = hsk.StreamingSketch.from_bytes(hsk1_blob)
    np.testing.assert_array_equal(sk_from_v1.yt, sk.yt)
    np.testing.assert_array_equal(sk_from_v1.w, sk.w)
    # Re-serializing emits unified 96-byte HSK2
    assert sk_from_v1.to_bytes()[:4] == b"HSK2"

    # load_bytes and merge_bytes accept legacy 88-byte HSK1
    sk_load = hsk.StreamingSketch(50, 40, rank=4, oversample=6, core_factor=3.0, c_factor=8.0, seed=42)
    sk_load.load_bytes(hsk1_blob)
    np.testing.assert_array_equal(sk_load.yt, sk.yt)
    sk_load.merge_bytes(hsk1_blob)
    np.testing.assert_allclose(sk_load.yt, 2.0 * sk.yt, rtol=1e-13, atol=1e-13)

    # O27: non-contiguous memoryview MUST be rejected with ValueError
    nc_ro = memoryview(bytearray(200))[::2]
    with pytest.raises(ValueError):
        hsk.StreamingSketch.from_bytes(nc_ro)
    with pytest.raises(ValueError):
        hsk.StreamingSketch.inspect_bytes(nc_ro)
    with pytest.raises(ValueError):
        sk_load.load_bytes(nc_ro)
    with pytest.raises(ValueError):
        sk_load.merge_bytes(nc_ro)
    nc_w = memoryview(bytearray(sk.blob_size * 2))[::2]
    with pytest.raises(ValueError):
        sk.write_into(nc_w)


@pytest.mark.parametrize("zeta", [4, 6])
def test_pure_sparsestack_python_lifecycle_and_cross_family_rejection(zeta):
    rng = np.random.default_rng(100 + zeta)
    m, n, rank = 64, 48, 4
    U0, _ = np.linalg.qr(rng.standard_normal((m, rank)))
    V0, _ = np.linalg.qr(rng.standard_normal((n, rank)))
    s0 = np.array([20.0, 12.0, 7.0, 4.0])
    A = (U0 * s0) @ V0.T

    sk_ss = hsk.StreamingSketch(
        m, n, rank=rank, oversample=10, core_factor=4.0, seed=777,
        sketch_family="sparsestack", zeta_omega=zeta, zeta_psi=zeta,
    )
    assert sk_ss.p.sketch_family == "sparsestack"
    assert sk_ss.p.zeta_omega == zeta and sk_ss.p.zeta_psi == zeta
    sk_ss.update_dense(A)

    U, S, V = sk_ss.finalize(rank)
    np.testing.assert_allclose(S, s0, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose((U * S) @ V.T, A, rtol=1e-4, atol=1e-4)

    # Cross-family merge rejection
    sk_hyb = hsk.StreamingSketch(m, n, rank=rank, oversample=10, core_factor=4.0, seed=777)
    with pytest.raises(ValueError):
        sk_ss.merge(sk_hyb)
    with pytest.raises(ValueError):
        sk_hyb.merge(sk_ss)

    # Invalid zeta raises ValueError
    with pytest.raises(ValueError):
        hsk.StreamingSketch(m, n, rank=rank, sketch_family="sparsestack", zeta_omega=5, zeta_psi=4)

    if hsk.BACKEND == "native":
        blob = sk_ss.to_bytes()
        assert blob[:4] == b"HSK2"
        assert len(blob) == 96 + sk_ss.memory_bytes()
        hdr = hsk.StreamingSketch.inspect_bytes(blob)
        assert hdr["version"] == 2 and hdr["sketch_family"] == "sparsestack"
        assert hdr["zeta_omega"] == zeta and hdr["zeta_psi"] == zeta
        sk_rt = hsk.StreamingSketch.from_bytes(blob)
        assert sk_rt.p.sketch_family == "sparsestack"
        assert sk_rt.p.zeta_omega == zeta and sk_rt.p.zeta_psi == zeta
        np.testing.assert_array_equal(sk_rt.yt, sk_ss.yt)
        np.testing.assert_array_equal(sk_rt.w, sk_ss.w)
        with pytest.raises(ValueError):
            sk_hyb.merge_bytes(blob)


def test_zero_copy_helpers_and_memory_ceiling():
    rng = np.random.default_rng(123)
    m, n = 300, 10367  # 12.44 MB in float32; a float64 copy would allocate ~24.88 MB
    D_f32 = np.ascontiguousarray(rng.standard_normal((m, n), dtype=np.float32))

    rows_i32 = np.arange(5000, dtype=np.int32) % m
    cols_i32 = (np.arange(5000, dtype=np.int32) * 7) % n
    vals_f32 = rng.standard_normal(5000, dtype=np.float32)

    assert _eng._as_index_array(rows_i32, "rows") is rows_i32
    assert _eng._as_val_array(vals_f32, "vals") is vals_f32

    A_csr = sp.random(m, n, density=0.01, format="csr", random_state=rng, dtype=np.float32)
    A_csr.indptr = np.ascontiguousarray(A_csr.indptr, dtype=np.int32)
    A_csr.indices = np.ascontiguousarray(A_csr.indices, dtype=np.int32)
    A_csr.data = np.ascontiguousarray(A_csr.data, dtype=np.float32)

    ip, ix, data = _eng._csr_arrays(A_csr, m, n)
    assert ip.dtype == np.int32 and ix.dtype == np.int32 and data.dtype == np.float32
    assert ip.ctypes.data == A_csr.indptr.ctypes.data
    assert ix.ctypes.data == A_csr.indices.ctypes.data
    assert data.ctypes.data == A_csr.data.ctypes.data

    sk = hsk.StreamingSketch(m, n, rank=12, oversample=10, seed=19)
    # Warm up lazy CountSketch caches (for numpy backend) before measuring peak allocations
    sk.update_coo(rows_i32[:4], cols_i32[:4], vals_f32[:4], scale=0.0)
    if hasattr(sk, "om") and hasattr(sk.om, "_cs"):
        sk.om._cs()
        sk.psi._cs()

    f64_copy_bytes = m * n * 8  # 24,880,800 bytes
    sketch_ceiling = 2 * 1024 * 1024 if hsk.BACKEND == "native" else 6 * 1024 * 1024
    rsvd_ceiling = 4 * 1024 * 1024 if hsk.BACKEND == "native" else 8 * 1024 * 1024
    assert rsvd_ceiling < f64_copy_bytes // 2

    for fn, cap in (
        (lambda: sk.update_dense(D_f32), sketch_ceiling),
        (lambda: sk.update_csr(A_csr), sketch_ceiling),
        (lambda: sk.update_coo(rows_i32, cols_i32, vals_f32), sketch_ceiling),
        (lambda: hsk.rsvd_certified(D_f32, rank=8, oversample=6, power_iters=1, seed=5), rsvd_ceiling),
        (lambda: hsk.rsvd_certified(A_csr, rank=8, oversample=6, power_iters=1, seed=5), rsvd_ceiling),
    ):
        tracemalloc.start()
        try:
            fn()
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert peak < cap, f"Expected zero full float64 copy (< {cap} B), got peak {peak} B"


@pytest.mark.parametrize("dtype,rtol,atol", [(np.float64, 1e-12, 1e-11), (np.float32, 1e-6, 1e-4)])
@pytest.mark.parametrize("order", ["C", "F"])
def test_update_dense_orders_dtypes_and_turnstile_parity(dtype, rtol, atol, order):
    rng = np.random.default_rng(77)
    m, n = 96, 540  # exercises FWHT + multi-slab kColChunk=256 path
    D = np.array(rng.standard_normal((m, n)), dtype=dtype, order=order)
    A_csr = sp.csr_matrix(D)
    coo = A_csr.tocoo()

    sk_dense = hsk.StreamingSketch(m, n, rank=8, oversample=6, seed=31)
    sk_csr = hsk.StreamingSketch(m, n, rank=8, oversample=6, seed=31)
    sk_coo = hsk.StreamingSketch(m, n, rank=8, oversample=6, seed=31)

    sk_dense.update_dense(D, scale=0.75)
    sk_csr.update_csr(A_csr, scale=0.75)
    sk_coo.update_coo(
        coo.row.astype(np.int32),
        coo.col.astype(np.int32),
        coo.data.astype(dtype),
        scale=0.75,
    )

    np.testing.assert_allclose(sk_dense.yt, sk_csr.yt, rtol=rtol, atol=atol)
    np.testing.assert_allclose(sk_dense.w, sk_csr.w, rtol=rtol, atol=atol)
    np.testing.assert_allclose(sk_dense.yt, sk_coo.yt, rtol=rtol, atol=atol)
    np.testing.assert_allclose(sk_dense.w, sk_coo.w, rtol=rtol, atol=atol)

    # Exact turnstile deletion on both dense and COO
    sk_dense.update_dense(D, scale=-0.75)
    sk_coo.update_coo(
        coo.row.astype(np.int32),
        coo.col.astype(np.int32),
        coo.data.astype(dtype),
        scale=-0.75,
    )
    assert np.max(np.abs(sk_dense.yt)) < (1e-11 if dtype == np.float64 else 1e-5)
    assert np.max(np.abs(sk_dense.w)) < (1e-11 if dtype == np.float64 else 1e-5)
    assert np.max(np.abs(sk_coo.yt)) < (1e-11 if dtype == np.float64 else 1e-5)
    assert np.max(np.abs(sk_coo.w)) < (1e-11 if dtype == np.float64 else 1e-5)


def test_update_dense_block_partition_and_subblock_deletion():
    rng = np.random.default_rng(2026)
    m, n = 110, 580  # spans both narrow and wide column slabs
    D = rng.standard_normal((m, n))
    rm, cm = 43, 290

    sk_full = hsk.StreamingSketch(m, n, rank=10, oversample=6, seed=101)
    sk_blk = hsk.StreamingSketch(m, n, rank=10, oversample=6, seed=101)

    sk_full.update_dense(D)
    # Non-contiguous 2-D slices passed directly without copying
    sk_blk.update_dense_block(D[:rm, :cm], 0, 0)
    sk_blk.update_dense_block(D[:rm, cm:], 0, cm)
    sk_blk.update_dense_block(np.asfortranarray(D[rm:, :cm]), rm, 0)
    sk_blk.update_dense_block(D[rm:, cm:], rm, cm)

    np.testing.assert_allclose(sk_blk.yt, sk_full.yt, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sk_blk.w, sk_full.w, rtol=1e-12, atol=1e-12)

    # Delete bottom-right sub-block via scale=-1.0 and compare to D with that block zeroed
    sk_blk.update_dense_block(D[rm:, cm:], rm, cm, scale=-1.0)
    D_masked = D.copy()
    D_masked[rm:, cm:] = 0.0
    sk_masked = hsk.StreamingSketch(m, n, rank=10, oversample=6, seed=101)
    sk_masked.update_dense(D_masked)
    np.testing.assert_allclose(sk_blk.yt, sk_masked.yt, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sk_blk.w, sk_masked.w, rtol=1e-12, atol=1e-12)

    # Delete remaining 3 sub-blocks -> exact zero state
    sk_blk.update_dense_block(D[:rm, :cm], 0, 0, scale=-1.0)
    sk_blk.update_dense_block(D[:rm, cm:], 0, cm, scale=-1.0)
    sk_blk.update_dense_block(D[rm:, :cm], rm, 0, scale=-1.0)
    assert np.max(np.abs(sk_blk.yt)) < 1e-12
    assert np.max(np.abs(sk_blk.w)) < 1e-12


def test_update_dense_and_block_atomic_validation_and_empty_blocks():
    rng = np.random.default_rng(9)
    m, n = 40, 30
    sk = hsk.StreamingSketch(m, n, rank=6, oversample=4, seed=12)
    sk.update_dense(rng.standard_normal((m, n)))
    yt_before = sk.yt.copy()
    w_before = sk.w.copy()

    # Valid empty blocks (including boundary offsets m and n) are clean no-ops
    sk.update_dense_block(np.empty((0, 10), dtype=np.float32), row_offset=m, col_offset=5)
    sk.update_dense_block(np.empty((10, 0), dtype=np.float64), row_offset=5, col_offset=n)
    sk.update_dense_block(np.empty((0, 0), dtype=np.float32), row_offset=m, col_offset=n)
    np.testing.assert_array_equal(sk.yt, yt_before)
    np.testing.assert_array_equal(sk.w, w_before)

    # Empty blocks still validate scale finiteness (ValueError) and offset bounds (IndexError)
    with pytest.raises(ValueError):
        sk.update_dense_block(np.empty((0, 5)), row_offset=0, col_offset=0, scale=float("nan"))
    with pytest.raises(IndexError):
        sk.update_dense_block(np.empty((0, 5)), row_offset=m + 1, col_offset=0)
    with pytest.raises(IndexError):
        sk.update_dense_block(np.empty((5, 0)), row_offset=-1, col_offset=0)

    # Oversized blocks -> IndexError without integer underflow
    with pytest.raises(IndexError):
        sk.update_dense_block(np.ones((m + 5, 4), dtype=np.float32), row_offset=0, col_offset=0)
    with pytest.raises(IndexError):
        sk.update_dense_block(np.ones((4, n + 10), dtype=np.float32), row_offset=0, col_offset=0)

    # Out-of-bounds offsets -> IndexError
    with pytest.raises(IndexError):
        sk.update_dense_block(np.ones((10, 10)), row_offset=m - 9, col_offset=0)
    with pytest.raises(IndexError):
        sk.update_dense_block(np.ones((10, 10)), row_offset=0, col_offset=n - 9)
    with pytest.raises(IndexError):
        sk.update_dense_block(np.ones((4, 4)), row_offset=-1, col_offset=0)
    with pytest.raises(IndexError):
        sk.update_dense_block(np.ones((4, 4)), row_offset=0, col_offset=-1)

    # Non-2D or wrong-shape update_dense -> ValueError
    with pytest.raises(ValueError):
        sk.update_dense_block(np.ones(10))
    with pytest.raises(ValueError):
        sk.update_dense(np.ones((m - 1, n)))
    with pytest.raises(ValueError):
        sk.update_dense(np.ones(m * n))

    # Non-finite entries MUST raise ValueError even when scale=0.0
    bad_blk = np.ones((6, 6), dtype=np.float32)
    bad_blk[5, 5] = np.nan
    with pytest.raises(ValueError):
        sk.update_dense_block(bad_blk, 2, 3, scale=0.0)

    bad_full = np.ones((m, n), dtype=np.float32)
    bad_full[-1, -1] = np.inf
    with pytest.raises(ValueError):
        sk.update_dense(bad_full, scale=0.0)

    with pytest.raises(ValueError):
        sk.update_dense(np.ones((m, n)), scale=float("inf"))

    with pytest.raises(ValueError):
        sk.update_coo(
            np.array([0], dtype=np.int32),
            np.array([0], dtype=np.int32),
            np.array([np.nan], dtype=np.float32),
            scale=0.0,
        )

    np.testing.assert_array_equal(sk.yt, yt_before)
    np.testing.assert_array_equal(sk.w, w_before)


@pytest.mark.parametrize("val_dtype,tol", [(np.float64, 1e-10), (np.float32, 1e-5)])
def test_rsvd_certified_direct_csr_and_strided_dense(val_dtype, tol):
    rng = np.random.default_rng(55)
    m, n = 120, 90
    U0, _ = np.linalg.qr(rng.standard_normal((m, 3)))
    V0, _ = np.linalg.qr(rng.standard_normal((n, 3)))
    s0 = np.array([7.0, 3.5, 1.2])
    A_f64 = (U0 * s0) @ V0.T

    A_c = np.array(A_f64, dtype=val_dtype, order="C")
    A_f = np.array(A_f64, dtype=val_dtype, order="F")
    A_csr = sp.csr_matrix(A_c)
    A_csr.indptr = A_csr.indptr.astype(np.int32, copy=False)
    A_csr.indices = A_csr.indices.astype(np.int32, copy=False)

    for mat in (A_c, A_f, A_csr):
        res = hsk.rsvd_certified(mat, rank=3, oversample=8, power_iters=2, seed=17)
        assert isinstance(res, hsk.CertifiedSVDResult)
        assert len(res) == 4
        U, S, V, cert = res
        A_hat = (U * S) @ V.T
        rel_err = np.linalg.norm(A_f64 - A_hat) / np.linalg.norm(A_f64)
        assert rel_err < tol
        assert cert >= 0.0


def test_m2_namedtuple_and_diagnostics_core_contracts():
    rng = np.random.default_rng(17)
    A = rng.standard_normal((60, 45))
    sk = hsk.StreamingSketch(60, 45, rank=5, oversample=6, seed=29)
    sk.update_dense(A)

    res = sk.finalize(5)
    assert isinstance(res, hsk.SketchSVDResult)
    assert len(res) == 3
    U, S, V = res
    assert U.shape == (60, 5) and S.shape == (5,) and V.shape == (45, 5)
    assert res.diagnostics is not None
    assert sk.last_diagnostics == res.diagnostics
    assert hsk.estimate_sketch_bytes(**sk.p.as_dict()) == sk.memory_bytes()
    assert hsk.estimate_sketch_bytes(params=sk.p) == sk.memory_bytes()

    sk.update_coo([0], [0], [1.0])
    assert sk.last_diagnostics is None


