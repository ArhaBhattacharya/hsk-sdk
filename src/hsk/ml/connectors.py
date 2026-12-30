"""Zero-copy Arrow / Polars and DuckDB hydration connectors for hsk."""
from __future__ import annotations

import math
import sys
from typing import Any

import numpy as np

from ..engine import StreamingSketch, _is_scipy_sparse

__all__ = [
    "hydrate_from_duckdb",
    "update_from_arrow",
]


def _extract_blob_from_row(
    row: Any, col: int | str, description: Any = None, columns: Any = None
) -> bytes | bytearray | memoryview:
    if row is None:
        raise ValueError("DuckDB query returned no rows")
    if isinstance(col, int):
        val = row[col]
    elif isinstance(col, str):
        if description is not None:
            names = [d[0] for d in description]
            if col not in names:
                raise KeyError(f"Column {col!r} not found in DuckDB result {names}")
            val = row[names.index(col)]
        elif columns is not None:
            names = list(columns)
            if col not in names:
                raise KeyError(f"Column {col!r} not found in DuckDB result {names}")
            val = row[names.index(col)]
        elif isinstance(row, dict):
            val = row[col]
        else:
            raise TypeError("String column lookup requires a cursor description or mapping row")
    else:
        raise TypeError("col must be an int index or str column name")

    if isinstance(val, (bytes, bytearray, memoryview)):
        return val
    raise TypeError(f"Expected HSK2 blob (read-only HSK1 is also accepted) (bytes/bytearray/memoryview), got {type(val).__name__}")


def hydrate_from_duckdb(
    con_or_blob: Any,
    estimator_or_cls: Any = None,
    *,
    query: str | None = None,
    params: tuple | list = (),
    col: int | str = 0,
    mode: str = "streaming",
    **estimator_kwargs,
):
    """Hydrate a StreamingSketch, HSKTruncatedSVD, or HSKPCA from raw HSK2 bytes (or read-only legacy HSK1 bytes) or a DuckDB connection/result."""
    if isinstance(con_or_blob, (bytes, bytearray, memoryview)):
        blob = con_or_blob
    elif hasattr(con_or_blob, "execute") and query is not None:
        duckdb_mod = sys.modules.get("duckdb")
        is_duckdb_con = (
            duckdb_mod is not None
            and isinstance(con_or_blob, getattr(duckdb_mod, "DuckDBPyConnection", ()))
        ) or (hasattr(con_or_blob, "execute") and hasattr(con_or_blob, "register"))
        if is_duckdb_con or not hasattr(con_or_blob, "cursor"):
            cur = con_or_blob
            is_child_cursor = False
        else:
            cur = con_or_blob.cursor()
            is_child_cursor = cur is not con_or_blob
        res = None
        completed = False
        try:
            res = cur.execute(query, params) if params else cur.execute(query)
            row = res.fetchone()
            blob = _extract_blob_from_row(
                row, col, getattr(res, "description", None), getattr(res, "columns", None)
            )
            if hasattr(res, "complete") and callable(res.complete):
                res.complete()
            completed = True
        finally:
            if not completed and res is not None and hasattr(res, "abort") and callable(res.abort):
                try:
                    res.abort()
                except Exception:
                    pass
            if is_child_cursor and hasattr(cur, "close") and callable(cur.close):
                cur.close()
    elif hasattr(con_or_blob, "limit") and hasattr(con_or_blob, "fetchall"):
        rel = con_or_blob.limit(1)
        rows = rel.fetchall()
        row = rows[0] if rows else None
        blob = _extract_blob_from_row(
            row,
            col,
            getattr(rel, "description", getattr(con_or_blob, "description", None)),
            getattr(rel, "columns", getattr(con_or_blob, "columns", None)),
        )
    elif hasattr(con_or_blob, "fetchone"):
        completed = False
        try:
            row = con_or_blob.fetchone()
            blob = _extract_blob_from_row(
                row, col, getattr(con_or_blob, "description", None), getattr(con_or_blob, "columns", None)
            )
            if hasattr(con_or_blob, "complete") and callable(con_or_blob.complete):
                con_or_blob.complete()
            completed = True
        finally:
            if not completed and hasattr(con_or_blob, "abort") and callable(con_or_blob.abort):
                try:
                    con_or_blob.abort()
                except Exception:
                    pass
    elif hasattr(con_or_blob, "fetchall"):
        rows = con_or_blob.fetchall()
        row = rows[0] if rows else None
        blob = _extract_blob_from_row(
            row, col, getattr(con_or_blob, "description", None), getattr(con_or_blob, "columns", None)
        )
    elif hasattr(con_or_blob, "execute") and query is None:
        raise ValueError("query=... is required when passing a DuckDB connection")
    else:
        raise TypeError(
            "con_or_blob must be raw HSK2 bytes (read-only HSK1 is also accepted), bytearray/memoryview, or a DuckDB connection/relation/result"
        )

    if isinstance(estimator_or_cls, StreamingSketch):
        estimator_or_cls.load_bytes(blob)
        return estimator_or_cls

    sketch = StreamingSketch.from_bytes(blob)
    if estimator_or_cls is None or estimator_or_cls is StreamingSketch:
        return sketch

    if isinstance(estimator_or_cls, type):
        est = estimator_or_cls(
            n_components=sketch.p.rank,
            oversample=sketch.p.oversample,
            core_factor=sketch.p.core_factor,
            c_factor=sketch.p.c_factor,
            seed=sketch.p.seed,
            mode=mode,
            **estimator_kwargs,
        )
        return est._hydrate_from_sketch(sketch)

    if hasattr(estimator_or_cls, "_hydrate_from_sketch"):
        return estimator_or_cls._hydrate_from_sketch(sketch)

    raise TypeError(
        f"estimator_or_cls must be None, StreamingSketch, or an HSK estimator/class, got {estimator_or_cls!r}"
    )


def _arrow_col_to_numpy_zerocopy(col_arr: Any, *, kind: str) -> np.ndarray:
    """Zero-copy memoryview/NumPy view over Arrow int32/int64 or float32/float64 buffers."""
    import pyarrow as pa

    if getattr(col_arr, "null_count", 0) != 0:
        raise ValueError(f"Arrow {kind} column must not contain nulls")

    t = col_arr.type
    n_len = len(col_arr)
    if kind == "index":
        if pa.types.is_int32(t):
            dt = np.dtype(np.int32)
        elif pa.types.is_int64(t):
            dt = np.dtype(np.int64)
        elif pa.types.is_integer(t):
            return np.asarray(col_arr.to_numpy(zero_copy_only=False), dtype=np.int64)
        else:
            raise TypeError(f"Expected integer Arrow index column, got {t}")
    else:
        if pa.types.is_float32(t):
            dt = np.dtype(np.float32)
        elif pa.types.is_float64(t):
            dt = np.dtype(np.float64)
        elif pa.types.is_floating(t) or pa.types.is_integer(t):
            return np.asarray(col_arr.to_numpy(zero_copy_only=False), dtype=np.float64)
        else:
            raise TypeError(f"Expected numeric Arrow value column, got {t}")

    if n_len == 0:
        return np.empty(0, dtype=dt)

    bufs = col_arr.buffers()
    if len(bufs) < 2 or bufs[1] is None:
        return np.asarray(col_arr.to_numpy(zero_copy_only=False), dtype=dt)
    mv = memoryview(bufs[1])
    return np.frombuffer(mv, dtype=dt, count=n_len, offset=int(col_arr.offset) * dt.itemsize)


def _update_from_record_batch(
    sketch,
    batch: Any,
    row_col: str,
    col_col: str,
    val_col: str,
    scale: float,
) -> None:
    schema_names = batch.schema.names
    for cname in (row_col, col_col, val_col):
        if cname not in schema_names:
            raise KeyError(f"Column {cname!r} not found in Arrow batch {schema_names}")
    r_np = _arrow_col_to_numpy_zerocopy(batch.column(row_col), kind="index")
    c_np = _arrow_col_to_numpy_zerocopy(batch.column(col_col), kind="index")
    v_np = _arrow_col_to_numpy_zerocopy(batch.column(val_col), kind="value")
    sketch.update_coo(r_np, c_np, v_np, scale=scale)


def update_from_arrow(
    sketch,
    arrow_batch_or_csr: Any,
    *,
    row_col: str = "row",
    col_col: str = "col",
    val_col: str = "val",
    scale: float = 1.0,
):
    """Ingest COO triplets from PyArrow RecordBatch/RecordBatchReader/Table, Polars DataFrame, Arrow PyCapsule, or SciPy CSR."""
    s = float(scale)
    if not math.isfinite(s):
        raise ValueError("update_from_arrow: scale must be finite")

    if _is_scipy_sparse(arrow_batch_or_csr):
        sketch.update_csr(arrow_batch_or_csr, scale=s)
        return sketch

    obj = arrow_batch_or_csr
    if hasattr(obj, "to_arrow") and callable(obj.to_arrow):
        obj = obj.to_arrow()

    import pyarrow as pa

    if isinstance(obj, pa.RecordBatch):
        _update_from_record_batch(sketch, obj, row_col, col_col, val_col, s)
        return sketch

    if isinstance(obj, pa.RecordBatchReader):
        for batch in obj:
            _update_from_record_batch(sketch, batch, row_col, col_col, val_col, s)
        return sketch

    if isinstance(obj, pa.Table):
        for batch in obj.to_batches():
            _update_from_record_batch(sketch, batch, row_col, col_col, val_col, s)
        return sketch

    if hasattr(obj, "__arrow_c_stream__"):
        reader = pa.RecordBatchReader.from_stream(obj)
        try:
            for batch in reader:
                _update_from_record_batch(sketch, batch, row_col, col_col, val_col, s)
        finally:
            if hasattr(reader, "close") and callable(reader.close):
                reader.close()
        return sketch

    if hasattr(obj, "__arrow_c_array__"):
        batch = pa.record_batch(obj)
        _update_from_record_batch(sketch, batch, row_col, col_col, val_col, s)
        return sketch

    raise TypeError(
        f"Expected PyArrow RecordBatch/RecordBatchReader/Table, Polars DataFrame, Arrow PyCapsule, or SciPy sparse, got {type(obj).__name__}"
    )
