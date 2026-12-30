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
        assert blob[:4] == b"HSK2"
        # Hydrate raw bytes / bytearray / memoryview directly without DuckDB
        est = hydrate_from_duckdb(memoryview(blob), HSKTruncatedSVD)
        assert isinstance(est, HSKTruncatedSVD)
        assert est.transform(X).shape == (30, 4)

        pca = hydrate_from_duckdb(bytearray(blob), HSKPCA)
        assert isinstance(pca, HSKPCA)
        assert pca.transform(X).shape == (30, 4)
    else:
        # In numpy backend, raw HSK2/HSK1 blobs raise NotImplementedError (not ImportError("duckdb"))
        with pytest.raises(NotImplementedError):
            hydrate_from_duckdb(b"HSK2dummy", HSKTruncatedSVD)

        # Exercise full hydration & DuckDB cursor path cleanly with monkeypatched from_bytes
        monkeypatch.setattr(StreamingSketch, "from_bytes", classmethod(lambda cls, b: sk_src))
        fake_blob = b"HSK2_MOCK_BLOB"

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
        pytest.skip("Real HSK2 blob serialization requires native backend")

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


def test_hydrate_from_duckdb_direct_execute_for_arrow_view_and_dbapi_cursor(monkeypatch):
    """DuckDB-like connections (execute + register) must skip .cursor(); DB-API uses .cursor() + .close()."""
    rng = np.random.default_rng(5)
    X = rng.standard_normal((16, 8))
    sk_src = StreamingSketch(16, 8, 3, oversample=4, seed=19)
    sk_src.update_dense(X)
    monkeypatch.setattr(StreamingSketch, "from_bytes", classmethod(lambda cls, b: sk_src))
    fake_blob = b"HSK2_VIEW_BLOB"

    class _FakeResult:
        description = [("blob",)]

        def __init__(self, fail_fetch=False):
            self.fail_fetch = fail_fetch
            self.completed = False
            self.aborted = False

        def fetchone(self):
            if self.fail_fetch:
                raise RuntimeError("boom")
            return (fake_blob,)

        def complete(self):
            self.completed = True

        def abort(self):
            self.aborted = True

    class _FakeDuckDBConn:
        def __init__(self, fail_fetch=False):
            self.views = {}
            self.calls = []
            self.closed = False
            self.last_res = None
            self.fail_fetch = fail_fetch

        def register(self, name, tbl):
            self.views[name] = tbl

        def cursor(self):
            raise AssertionError("hydrate_from_duckdb must not call .cursor() on a DuckDB connection")

        def execute(self, query, params=None):
            self.calls.append((query, params))
            assert "ccd_entries" in self.views
            self.last_res = _FakeResult(fail_fetch=self.fail_fetch)
            return self.last_res

        def close(self):
            self.closed = True

    con = _FakeDuckDBConn()
    con.register("ccd_entries", {"rows": [0]})
    est = hydrate_from_duckdb(con, HSKTruncatedSVD, query="SELECT blob FROM ccd_entries")
    assert est.sketch_ is sk_src
    assert con.calls == [("SELECT blob FROM ccd_entries", None)]
    assert con.closed is False
    assert con.last_res is not None and con.last_res.completed is True

    # Non-empty params preserved
    est_p = hydrate_from_duckdb(
        con, HSKTruncatedSVD, query="SELECT blob FROM ccd_entries WHERE id = ?", params=[7]
    )
    assert est_p.sketch_ is sk_src
    assert con.calls[-1] == ("SELECT blob FROM ccd_entries WHERE id = ?", [7])

    # Abort called on failure without closing parent DuckDB connection
    con_fail = _FakeDuckDBConn(fail_fetch=True)
    con_fail.register("ccd_entries", {"rows": [0]})
    with pytest.raises(RuntimeError, match="boom"):
        hydrate_from_duckdb(con_fail, HSKTruncatedSVD, query="SELECT blob FROM ccd_entries")
    assert con_fail.closed is False
    assert con_fail.last_res is not None and con_fail.last_res.aborted is True

    # Generic DB-API connection (no .register) falls back to .cursor() and closes child cursor
    class _FakeDBAPICursor:
        description = [("blob",)]

        def __init__(self):
            self.closed = False
            self.calls = []

        def execute(self, query, params=None):
            self.calls.append((query, params))
            return self

        def fetchone(self):
            return (fake_blob,)

        def close(self):
            self.closed = True

    class _FakeDBAPIConn:
        def __init__(self):
            self.child = _FakeDBAPICursor()

        def cursor(self):
            return self.child

        def execute(self, query, params=None):
            raise AssertionError("generic DB-API connection should execute via .cursor()")

    dbapi = _FakeDBAPIConn()
    est_dbapi = hydrate_from_duckdb(dbapi, HSKTruncatedSVD, query="SELECT blob FROM t WHERE id = ?", params=(3,))
    assert est_dbapi.sketch_ is sk_src
    assert dbapi.child.calls == [("SELECT blob FROM t WHERE id = ?", (3,))]
    assert dbapi.child.closed is True


def test_hydrate_from_real_duckdb_arrow_view_if_installed():
    duckdb = pytest.importorskip("duckdb")
    pa = pytest.importorskip("pyarrow")
    if BACKEND != "native":
        pytest.skip("Real HSK2 blob serialization requires native backend")

    rng = np.random.default_rng(15)
    X = rng.standard_normal((20, 9))
    sk = StreamingSketch(20, 9, 3, oversample=4, seed=11)
    sk.update_dense(X)
    blob = sk.to_bytes()

    con = duckdb.connect(":memory:")
    tbl = pa.table({"id": [1], "blob": [blob]})
    con.register("ccd_entries", tbl)
    est = hydrate_from_duckdb(
        con, HSKTruncatedSVD, query="SELECT blob FROM ccd_entries WHERE id = ?", params=[1], col="blob"
    )
    assert np.allclose(est.singular_values_, sk.finalize(3).S)


def test_update_from_arrow_streaming_reader_no_read_all_mock(monkeypatch):
    """Verify RecordBatchReader and __arrow_c_stream__ iterate batch-by-batch without calling read_all()."""
    import types

    class _FakeBuf:
        def __init__(self, arr):
            self._arr = np.ascontiguousarray(arr)

        def __buffer__(self, flags):
            return memoryview(self._arr)

        def __bytes__(self):
            return self._arr.tobytes()

    class _FakeCol:
        def __init__(self, arr, col_type):
            self._arr = np.ascontiguousarray(arr)
            self.type = col_type
            self.null_count = 0
            self.offset = 0

        def __len__(self):
            return len(self._arr)

        def buffers(self):
            return [None, memoryview(self._arr)]

    class _FakeSchema:
        def __init__(self, names):
            self.names = names

    class _FakeRecordBatch:
        def __init__(self, cols):
            self.schema = _FakeSchema(list(cols.keys()))
            self._cols = cols

        def column(self, name):
            return self._cols[name]

    class _FakeRecordBatchReader:
        def __init__(self, batches):
            self._batches = batches
            self.closed = False
            self.iter_count = 0

        def __iter__(self):
            for b in self._batches:
                self.iter_count += 1
                yield b

        def read_all(self):
            raise AssertionError("update_from_arrow must never call .read_all()")

        def close(self):
            self.closed = True

        @classmethod
        def from_stream(cls, obj):
            return obj._make_reader()

    class _FakeTable:
        pass

    class _FakeTypes:
        @staticmethod
        def is_int32(t):
            return t == "int32"

        @staticmethod
        def is_int64(t):
            return t == "int64"

        @staticmethod
        def is_integer(t):
            return t in ("int32", "int64")

        @staticmethod
        def is_float32(t):
            return t == "float32"

        @staticmethod
        def is_float64(t):
            return t == "float64"

        @staticmethod
        def is_floating(t):
            return t in ("float32", "float64")

    fake_pa = types.SimpleNamespace(
        RecordBatch=_FakeRecordBatch,
        RecordBatchReader=_FakeRecordBatchReader,
        Table=_FakeTable,
        types=_FakeTypes,
        record_batch=lambda obj: obj,
    )
    monkeypatch.setitem(sys.modules, "pyarrow", fake_pa)

    r1, c1, v1 = np.array([0, 2], dtype=np.int32), np.array([1, 3], dtype=np.int32), np.array([1.0, -2.0], dtype=np.float32)
    r2, c2, v2 = np.array([4, 6], dtype=np.int32), np.array([5, 7], dtype=np.int32), np.array([0.5, 3.0], dtype=np.float32)
    b1 = _FakeRecordBatch({"row": _FakeCol(r1, "int32"), "col": _FakeCol(c1, "int32"), "val": _FakeCol(v1, "float32")})
    b2 = _FakeRecordBatch({"row": _FakeCol(r2, "int32"), "col": _FakeCol(c2, "int32"), "val": _FakeCol(v2, "float32")})

    sk_ref = StreamingSketch(10, 10, 2, oversample=4, seed=21)
    sk_ref.update_coo(np.concatenate([r1, r2]), np.concatenate([c1, c2]), np.concatenate([v1, v2]))

    reader = _FakeRecordBatchReader([b1, b2])
    sk_r = StreamingSketch(10, 10, 2, oversample=4, seed=21)
    update_from_arrow(sk_r, reader)
    assert reader.iter_count == 2
    assert np.allclose(sk_r.yt, sk_ref.yt, atol=1e-12)
    assert np.allclose(sk_r.w, sk_ref.w, atol=1e-12)

    stream_readers = []

    class _FakeStreamCapsule:
        def __arrow_c_stream__(self, requested_schema=None):
            return None

        def _make_reader(self):
            r = _FakeRecordBatchReader([b1, b2])
            stream_readers.append(r)
            return r

    sk_s = StreamingSketch(10, 10, 2, oversample=4, seed=21)
    update_from_arrow(sk_s, _FakeStreamCapsule())
    assert len(stream_readers) == 1
    assert stream_readers[0].iter_count == 2
    assert stream_readers[0].closed is True
    assert np.allclose(sk_s.yt, sk_ref.yt, atol=1e-12)
    assert np.allclose(sk_s.w, sk_ref.w, atol=1e-12)


def test_update_from_arrow_record_batch_reader():
    pa = pytest.importorskip("pyarrow")

    rng = np.random.default_rng(77)
    m, n, k = 32, 16, 4
    batches = []
    all_r, all_c, all_v = [], [], []
    for start in (0, 8, 16):
        r = np.arange(start, start + 8, dtype=np.int32)
        c = rng.integers(0, n, size=8, dtype=np.int32)
        v = rng.standard_normal(8).astype(np.float32)
        all_r.append(r)
        all_c.append(c)
        all_v.append(v)
        batches.append(pa.record_batch([pa.array(r), pa.array(c), pa.array(v)], names=["row", "col", "val"]))

    reader = pa.RecordBatchReader.from_batches(batches[0].schema, batches)
    sk_stream = StreamingSketch(m, n, k, oversample=6, seed=33)
    sk_ref = StreamingSketch(m, n, k, oversample=6, seed=33)
    update_from_arrow(sk_stream, reader)
    sk_ref.update_coo(np.concatenate(all_r), np.concatenate(all_c), np.concatenate(all_v))
    assert np.allclose(sk_stream.yt, sk_ref.yt, atol=1e-12)
    assert np.allclose(sk_stream.w, sk_ref.w, atol=1e-12)

    class _NoReadAllReader:
        def __init__(self, inner):
            self._inner = inner

        def __arrow_c_stream__(self, requested_schema=None):
            return self._inner.__arrow_c_stream__(requested_schema)

        def read_all(self):
            raise AssertionError("read_all must not be called")

    capsule_src = _NoReadAllReader(pa.RecordBatchReader.from_batches(batches[0].schema, batches))
    sk_cap = StreamingSketch(m, n, k, oversample=6, seed=33)
    update_from_arrow(sk_cap, capsule_src)
    assert np.allclose(sk_cap.yt, sk_ref.yt, atol=1e-12)
    assert np.allclose(sk_cap.w, sk_ref.w, atol=1e-12)
