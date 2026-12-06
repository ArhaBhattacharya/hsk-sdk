"""Tests for hsk.ml.connectors (DuckDB hydration + zero-copy Arrow/Polars ingestion)."""
from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
import scipy.sparse as sp

from hsk.engine import BACKEND, StreamingSketch
from hsk.ml.connectors import hydrate_from_duckdb, update_from_arrow
from hsk.ml.sklearn import HSKPCA, HSKTruncatedSVD


def test_hydrate_raw_blob_without_duckdb_dependency():
    """hydrate_from_duckdb on raw bytes must not import duckdb or pyarrow."""
    code = (
        "import sys; "
        "from hsk.ml.connectors import hydrate_from_duckdb; "
        "assert 'duckdb' not in sys.modules and 'pyarrow' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_hydrate_from_duckdb_blob_and_connection(monkeypatch):
    rng = np.random.default_rng(12)
    X = rng.standard_normal((30, 12))
    sk_src = StreamingSketch(30, 12, 4, oversample=6, seed=77)
    sk_src.update_dense(X)

    if BACKEND == "native":
        blob = sk_src.to_bytes()
        # Hydrate raw bytes / bytearray / memoryview directly without DuckDB
        est = hydrate_from_duckdb(memoryview(blob), HSKTruncatedSVD)
        assert isinstance(est, HSKTruncatedSVD)
        assert est.transform(X).shape == (30, 4)

        pca = hydrate_from_duckdb(bytearray(blob), HSKPCA)
        assert isinstance(pca, HSKPCA)
        assert pca.transform(X).shape == (30, 4)
    else:
        # In numpy backend, raw HSK1 blobs raise NotImplementedError (not ImportError("duckdb"))
        with pytest.raises(NotImplementedError):
            hydrate_from_duckdb(b"HSK1dummy", HSKTruncatedSVD)

        # Exercise full hydration & DuckDB cursor path cleanly with monkeypatched from_bytes
        monkeypatch.setattr(StreamingSketch, "from_bytes", classmethod(lambda cls, b: sk_src))
        fake_blob = b"HSK1_MOCK_BLOB"

        class _FakeCursor:
            description = [("sk",)]

            def fetchone(self):
                return (fake_blob,)

        class _FakeConn:
            def execute(self, query, params=()):
                assert "SELECT" in query
                return _FakeCursor()

        est = hydrate_from_duckdb(_FakeConn(), HSKTruncatedSVD, query="SELECT sk FROM t", col="sk")
        assert isinstance(est, HSKTruncatedSVD)
        assert est.sketch_ is sk_src
        assert np.allclose(est.singular_values_, sk_src.finalize(4).S)


def test_hydrate_from_real_duckdb_if_installed():
    duckdb = pytest.importorskip("duckdb")
    if BACKEND != "native":
        pytest.skip("Real HSK1 blob serialization requires native backend")

    rng = np.random.default_rng(3)
    X = rng.standard_normal((24, 10))
    sk = StreamingSketch(24, 10, 3, oversample=5, seed=9)
    sk.update_dense(X)
    blob = sk.to_bytes()

    con = duckdb.connect(":memory:")
    con.execute("CREATE TABLE sketches (id INT, blob BLOB)")
    con.execute("INSERT INTO sketches VALUES (?, ?)", [1, blob])
    est = hydrate_from_duckdb(con, HSKTruncatedSVD, query="SELECT blob FROM sketches WHERE id = ?", params=[1])
    assert np.allclose(est.singular_values_, sk.finalize(3).S)
    rel = con.sql("SELECT blob FROM sketches WHERE id = 1")
    est_rel = hydrate_from_duckdb(rel, HSKTruncatedSVD, col="blob")
    assert np.allclose(est_rel.singular_values_, sk.finalize(3).S)
    # Consecutive execute() + direct result hydration on the same connection
    est_2 = hydrate_from_duckdb(con, HSKTruncatedSVD, query="SELECT blob FROM sketches WHERE id = ?", params=[1])
    assert np.allclose(est_2.singular_values_, sk.finalize(3).S)
    est_direct = hydrate_from_duckdb(con.execute("SELECT blob FROM sketches WHERE id = 1"), HSKTruncatedSVD)
    assert np.allclose(est_direct.singular_values_, sk.finalize(3).S)
    assert con.execute("SELECT COUNT(*) FROM sketches").fetchone()[0] == 1


def test_update_from_arrow_zerocopy_and_parity():
    pa = pytest.importorskip("pyarrow")

    rng = np.random.default_rng(42)
    m, n, k = 40, 25, 5
    rows_i32 = pa.array(np.array([0, 1, 2, 5, 10, 15, 20, 39], dtype=np.int32))
    cols_i32 = pa.array(np.array([0, 3, 7, 2, 11, 18, 22, 24], dtype=np.int32))
    vals_f32 = pa.array(rng.standard_normal(8).astype(np.float32))
    batch = pa.record_batch([rows_i32, cols_i32, vals_f32], names=["row", "col", "val"])

    # Verify zero-copy Arrow buffer bridge preserves int32/float32 & exact buffer pointer
    from hsk.ml.connectors import _arrow_col_to_numpy_zerocopy

    r_np = _arrow_col_to_numpy_zerocopy(batch.column("row"), kind="index")
    v_np = _arrow_col_to_numpy_zerocopy(batch.column("val"), kind="value")
    assert r_np.dtype == np.int32
    assert v_np.dtype == np.float32
    assert r_np.__array_interface__["data"][0] == batch.column("row").buffers()[1].address
    assert v_np.__array_interface__["data"][0] == batch.column("val").buffers()[1].address

    # Sliced batch offset check
    sliced = batch.slice(2, 4)
    v_sliced = _arrow_col_to_numpy_zerocopy(sliced.column("val"), kind="value")
    assert v_sliced.__array_interface__["data"][0] == batch.column("val").buffers()[1].address + 2 * 4
    assert np.array_equal(v_sliced, vals_f32.to_numpy()[2:6])

    # Mathematical parity against update_coo + turnstile deletion
    sk_arrow = StreamingSketch(m, n, k, oversample=6, seed=101)
    sk_coo = StreamingSketch(m, n, k, oversample=6, seed=101)

    update_from_arrow(sk_arrow, batch)
    sk_coo.update_coo(rows_i32.to_numpy(), cols_i32.to_numpy(), vals_f32.to_numpy())
    assert np.allclose(sk_arrow.yt, sk_coo.yt, atol=1e-12)
    assert np.allclose(sk_arrow.w, sk_coo.w, atol=1e-12)

    # Multi-batch Table + scale=-1.0 unlearn
    tbl = pa.Table.from_batches([batch.slice(0, 4), batch.slice(4, 4)])
    update_from_arrow(sk_arrow, tbl, scale=-1.0)
    assert np.allclose(sk_arrow.yt, 0.0, atol=1e-12)
    assert np.allclose(sk_arrow.w, 0.0, atol=1e-12)

    # Null rejection leaves sketch untouched
    bad_batch = pa.record_batch(
        [pa.array([0, None], type=pa.int32()), pa.array([0, 1], type=pa.int32()), pa.array([1.0, 2.0])],
        names=["row", "col", "val"],
    )
    with pytest.raises(ValueError, match="nulls"):
        update_from_arrow(sk_arrow, bad_batch)

    # SciPy CSR passthrough
    csr = sp.random(m, n, density=0.2, format="csr", random_state=7)
    sk_csr = StreamingSketch(m, n, k, oversample=6, seed=101)
    update_from_arrow(sk_arrow, csr)
    sk_csr.update_csr(csr)
    assert np.allclose(sk_arrow.yt, sk_csr.yt, atol=1e-12)


def test_update_from_polars_dataframe():
    pa = pytest.importorskip("pyarrow")
    rows = np.array([0, 2, 4], dtype=np.int32)
    cols = np.array([1, 3, 5], dtype=np.int32)
    vals = np.array([1.5, -2.0, 3.25], dtype=np.float32)

    # Always test .to_arrow() adapter path even if polars is not installed
    class _PolarsLike:
        def to_arrow(self):
            return pa.table({"row": rows, "col": cols, "val": vals})

    sk1 = StreamingSketch(10, 10, 2, oversample=4, seed=5)
    sk2 = StreamingSketch(10, 10, 2, oversample=4, seed=5)
    update_from_arrow(sk1, _PolarsLike())
    sk2.update_coo(rows, cols, vals)
    assert np.allclose(sk1.yt, sk2.yt, atol=1e-12)

    try:
        import polars as pl
    except ImportError:
        return

    df = pl.DataFrame({"row": rows, "col": cols, "val": vals})
    sk3 = StreamingSketch(10, 10, 2, oversample=4, seed=5)
    update_from_arrow(sk3, df)
    assert np.allclose(sk3.yt, sk2.yt, atol=1e-12)
