"""Regression & parity tests for the standalone DuckDB C API v1 extension.

Automatically locates the compiled `.duckdb_extension` binary via `HSK_DUCKDB_EXTENSION_PATH`
or standard build directories (`build-duckdb-ext/`, `build-ext/`, `dist-ext/`). Skips cleanly
when `duckdb` or the compiled extension is unavailable in the current environment.
"""
from __future__ import annotations

import os
import pathlib
import shutil
import struct

import numpy as np
import pytest

import hsk

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

HSK2_HEADER_STRUCT = struct.Struct("<IIqqqqqqdIIQQQ")
assert HSK2_HEADER_STRUCT.size == 96


def _find_extension_path() -> pathlib.Path | None:
    env_path = os.environ.get("HSK_DUCKDB_EXTENSION_PATH")
    if env_path:
        candidate = pathlib.Path(env_path)
        return candidate if candidate.is_file() else None
    candidates = [
        REPO_ROOT / "build-duckdb-ext" / "hsk.duckdb_extension",
        REPO_ROOT / "build-ext" / "hsk.duckdb_extension",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    dist_ext = REPO_ROOT / "dist-ext"
    if dist_ext.is_dir():
        matches = sorted(dist_ext.glob("*.duckdb_extension"))
        if matches:
            return matches[0]
    return None


def _parse_hsk2_header(blob: bytes) -> dict[str, int | float | bytes]:
    assert len(blob) >= 96, f"HSK2 blob too short: {len(blob)} bytes"
    (
        magic,
        version,
        m,
        n,
        rank,
        oversample,
        l_dim,
        s_dim,
        core_factor,
        zeta_omega,
        zeta_psi,
        seed,
        flags,
        checksum,
    ) = HSK2_HEADER_STRUCT.unpack_from(blob, 0)
    assert blob[:4] == b"HSK2", f"Expected HSK2 magic, got {blob[:4]!r}"
    assert magic == 0x324B5348
    assert version == 2
    expected_bytes = 96 + 8 * (l_dim * m + s_dim * n)
    assert len(blob) == expected_bytes, f"Expected {expected_bytes} bytes, got {len(blob)}"
    return {
        "magic": magic,
        "version": version,
        "m": m,
        "n": n,
        "rank": rank,
        "oversample": oversample,
        "l": l_dim,
        "s": s_dim,
        "core_factor": core_factor,
        "zeta_omega": zeta_omega,
        "zeta_psi": zeta_psi,
        "seed": seed,
        "flags": flags,
        "checksum": checksum,
    }


def _hsk2_payload(blob: bytes) -> tuple[np.ndarray, np.ndarray]:
    hdr = _parse_hsk2_header(blob)
    l_dim, m = int(hdr["l"]), int(hdr["m"])
    s_dim, n = int(hdr["s"]), int(hdr["n"])
    arr = np.frombuffer(blob, dtype="<f8", offset=96)
    ny = l_dim * m
    yt = arr[:ny].reshape((l_dim, m), order="F")
    w = arr[ny:].reshape((s_dim, n), order="F")
    return yt, w


@pytest.fixture
def ddb(tmp_path: pathlib.Path):
    duckdb = pytest.importorskip("duckdb")
    ext_src = _find_extension_path()
    if ext_src is None:
        pytest.skip("Compiled hsk.duckdb_extension not found")
    ext_dst = tmp_path / "hsk.duckdb_extension"
    shutil.copy2(ext_src, ext_dst)
    con = duckdb.connect(config={"allow_unsigned_extensions": "true"})
    con.execute(f"LOAD '{ext_dst.as_posix()}'")
    try:
        yield duckdb, con
    finally:
        con.close()


def _require_native():
    if hsk.BACKEND != "native":
        pytest.skip("HSK2 parity tests require HSK_BACKEND=native")


def assert_hsk2_equiv(sql_blob: bytes, py_blob: bytes, label: str = "") -> None:
    """Compare a DuckDB 96-byte HSK2 blob against a Python StreamingSketch HSK2 blob.

    Verify exact 88-byte pre-checksum HSK2 header equality, valid checksums on both blobs
    via `from_bytes`, and 1e-13 payload parity.
    """
    prefix = f"[{label}] " if label else ""
    assert sql_blob[:4] == b"HSK2", f"{prefix}expected HSK2 magic, got {sql_blob[:4]!r}"
    assert py_blob[:4] == b"HSK2", f"{prefix}expected HSK2 magic, got {py_blob[:4]!r}"
    assert len(sql_blob) == len(py_blob), (
        f"{prefix}HSK2 length mismatch: {len(sql_blob)} vs {len(py_blob)}"
    )
    assert sql_blob[:88] == py_blob[:88], f"{prefix}HSK2 88-byte header mismatch"
    sk_sql = hsk.StreamingSketch.from_bytes(sql_blob)
    sk_py = hsk.StreamingSketch.from_bytes(py_blob)
    np.testing.assert_allclose(sk_sql.yt, sk_py.yt, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(sk_sql.w, sk_py.w, rtol=1e-13, atol=1e-13)


# ---------------------------------------------------------------------------
# 1) All-valid single-group hsk_sketch_agg (> 2048 rows across multiple chunks)
# ---------------------------------------------------------------------------
def test_hsk_sketch_agg_single_group_multichunk_parity(ddb):
    _require_native()
    _, con = ddb
    con.execute("SET threads = 1;")

    n_rows = 5000
    m, n, rank, seed = 160, 100, 5, 42
    idx = np.arange(n_rows, dtype=np.int64)
    rows = (idx * 17 + 3) % m
    cols = (idx * 31 + 5) % n
    vals = np.sin(idx * 0.125) * 3.0 + ((idx % 7) - 3) * 0.25

    con.execute("CREATE TABLE coo (r BIGINT, c BIGINT, v DOUBLE);")
    con.executemany(
        "INSERT INTO coo VALUES (?, ?, ?);",
        list(zip(rows.tolist(), cols.tolist(), vals.tolist())),
    )

    sql_blob7 = con.execute(
        f"SELECT hsk_sketch_agg(r, c, v, {m}, {n}, {rank}, {seed}::UBIGINT) FROM coo;"
    ).fetchone()[0]
    py_sk7 = hsk.StreamingSketch(m, n, rank=rank, seed=seed)
    py_sk7.update_coo(rows, cols, vals)
    py_blob7 = py_sk7.to_bytes()
    assert_hsk2_equiv(sql_blob7, py_blob7, "7-arg multichunk")

    # 10-arg custom overload
    sql_blob10 = con.execute(
        f"SELECT hsk_sketch_agg(r, c, v, {m}, {n}, {rank}, {seed}::UBIGINT, 12, 3.0, 16.0) FROM coo;"
    ).fetchone()[0]
    py_sk10 = hsk.StreamingSketch(
        m, n, rank=rank, oversample=12, core_factor=3.0, c_factor=16.0, seed=seed
    )
    py_sk10.update_coo(rows, cols, vals)
    assert_hsk2_equiv(sql_blob10, py_sk10.to_bytes(), "10-arg multichunk")


# ---------------------------------------------------------------------------
# 2) Interleaved multi-group GROUP BY + bounded shared operator cache (> 64 keys)
# ---------------------------------------------------------------------------
def test_hsk_sketch_agg_interleaved_multigroup_parity(ddb):
    _require_native()
    _, con = ddb
    con.execute("SET threads = 1;")

    n_rows = 5000
    n_groups = 7
    m, n, rank, seed = 128, 80, 4, 123
    idx = np.arange(n_rows, dtype=np.int64)
    grp = idx % n_groups
    rows = (idx * 13 + 1) % m
    cols = (idx * 29 + 7) % n
    vals = np.cos(idx * 0.25) * 2.5 + ((idx % 5) - 2) * 0.5

    con.execute("CREATE TABLE coo_grp (g BIGINT, r BIGINT, c BIGINT, v DOUBLE);")
    con.executemany(
        "INSERT INTO coo_grp VALUES (?, ?, ?, ?);",
        list(zip(grp.tolist(), rows.tolist(), cols.tolist(), vals.tolist())),
    )

    sql_rows = con.execute(
        f"""
        SELECT g, hsk_sketch_agg(r, c, v, {m}, {n}, {rank}, {seed}::UBIGINT) AS sk
        FROM coo_grp
        GROUP BY g
        ORDER BY g;
        """
    ).fetchall()
    assert len(sql_rows) == n_groups

    for g_id, sql_blob in sql_rows:
        mask = grp == g_id
        py_sk = hsk.StreamingSketch(m, n, rank=rank, seed=seed)
        py_sk.update_coo(rows[mask], cols[mask], vals[mask])
        assert_hsk2_equiv(sql_blob, py_sk.to_bytes(), f"group {g_id}")


def test_hsk_operator_cache_eviction_over_64_entries(ddb):
    _require_native()
    _, con = ddb
    con.execute("SET threads = 1;")

    # 70 distinct seeds (> 64 cache cap) live simultaneously during GROUP BY aggregation.
    con.execute(
        """
        CREATE TABLE cache_stress AS
        SELECT
            (i % 70)::UBIGINT AS seed,
            (i % 24)::BIGINT AS r,
            ((i * 5) % 16)::BIGINT AS c,
            (((i % 11) - 5) * 0.5)::DOUBLE AS v
        FROM range(2100) t(i);
        """
    )
    res = con.execute(
        """
        SELECT seed, hsk_sketch_agg(r, c, v, 24, 16, 2, seed, 2, 2.0, 4.0) AS sk
        FROM cache_stress
        GROUP BY seed
        ORDER BY seed;
        """
    ).fetchall()
    assert len(res) == 70
    for seed_val, sql_blob in res:
        assert sql_blob[:4] == b"HSK2"
        idxs = np.arange(seed_val, 2100, 70, dtype=np.int64)
        py_sk = hsk.StreamingSketch(
            24, 16, rank=2, oversample=2, core_factor=2.0, c_factor=4.0, seed=int(seed_val)
        )
        py_sk.update_coo(idxs % 24, (idxs * 5) % 16, ((idxs % 11) - 5) * 0.5)
        assert_hsk2_equiv(sql_blob, py_sk.to_bytes(), f"seed {seed_val}")


# ---------------------------------------------------------------------------
# 3) Mixed NULL coordinates/values & NULL hyperparameter rejection
# ---------------------------------------------------------------------------
def test_hsk_sketch_agg_null_handling(ddb):
    _require_native()
    duckdb, con = ddb
    con.execute("SET threads = 1;")

    con.execute(
        """
        CREATE TABLE coo_nulls (r BIGINT, c BIGINT, v DOUBLE);
        INSERT INTO coo_nulls VALUES
            (0, 1, 2.0),
            (NULL, 1, 3.0),
            (1, NULL, 4.0),
            (2, 3, NULL),
            (3, 2, -1.5),
            (4, 0, 5.25);
        """
    )
    sql_blob = con.execute(
        "SELECT hsk_sketch_agg(r, c, v, 10, 8, 2, 7::UBIGINT) FROM coo_nulls;"
    ).fetchone()[0]
    py_sk = hsk.StreamingSketch(10, 8, rank=2, seed=7)
    py_sk.update_coo(
        np.array([0, 3, 4], dtype=np.int64),
        np.array([1, 2, 0], dtype=np.int64),
        np.array([2.0, -1.5, 5.25], dtype=np.float64),
    )
    assert_hsk2_equiv(sql_blob, py_sk.to_bytes(), "null handling")

    # All-NULL coordinates return NULL sketch.
    null_res = con.execute(
        "SELECT hsk_sketch_agg(NULL::BIGINT, c, v, 10, 8, 2, 7::UBIGINT) FROM coo_nulls;"
    ).fetchone()[0]
    assert null_res is None

    # NULL hyperparameters must be rejected even when r/c/v is NULL.
    bad_queries = [
        "SELECT hsk_sketch_agg(NULL::BIGINT, 0, 1.0, NULL::BIGINT, 8, 2, 7::UBIGINT);",
        "SELECT hsk_sketch_agg(0, NULL::BIGINT, 1.0, 10, NULL::BIGINT, 2, 7::UBIGINT);",
        "SELECT hsk_sketch_agg(0, 0, NULL::DOUBLE, 10, 8, NULL::INTEGER, 7::UBIGINT);",
        "SELECT hsk_sketch_agg(0, 0, 1.0, 10, 8, 2, NULL::UBIGINT);",
        "SELECT hsk_sketch_agg(0, 0, 1.0, 10, 8, 2, 7::UBIGINT, NULL::INTEGER, 4.0, 8.0);",
        "SELECT hsk_sketch_agg(0, 0, 1.0, 10, 8, 2, 7::UBIGINT, 4, NULL::DOUBLE, 8.0);",
        "SELECT hsk_sketch_agg(0, 0, 1.0, 10, 8, 2, 7::UBIGINT, 4, 4.0, NULL::DOUBLE);",
    ]
    for q in bad_queries:
        with pytest.raises(duckdb.Error):
            con.execute(q).fetchall()


# ---------------------------------------------------------------------------
# 4) Mismatched hyperparameters within the same group MUST raise an error
# ---------------------------------------------------------------------------
def test_hsk_sketch_agg_mismatched_hyperparams_raise(ddb):
    duckdb, con = ddb

    # Single-group all-valid fast path (rank=4 vs rank=6).
    with pytest.raises(duckdb.Error):
        con.execute(
            """
            SELECT hsk_sketch_agg(
                (i % 20)::BIGINT,
                (i % 16)::BIGINT,
                1.0::DOUBLE,
                20,
                16,
                CASE WHEN i = 15 THEN 6 ELSE 4 END::INTEGER,
                42::UBIGINT
            )
            FROM range(32) t(i);
            """
        ).fetchall()

    # 10-arg custom single-group fast path (c_factor mismatch).
    with pytest.raises(duckdb.Error):
        con.execute(
            """
            SELECT hsk_sketch_agg(
                (i % 20)::BIGINT,
                (i % 16)::BIGINT,
                1.0::DOUBLE,
                20,
                16,
                4::INTEGER,
                42::UBIGINT,
                4::INTEGER,
                2.0::DOUBLE,
                CASE WHEN i = 10 THEN 16.0 ELSE 8.0 END::DOUBLE
            )
            FROM range(24) t(i);
            """
        ).fetchall()

    # Multi-group interleaved mismatch (only group 1 mismatches).
    with pytest.raises(duckdb.Error):
        con.execute(
            """
            SELECT
                (i % 3) AS g,
                hsk_sketch_agg(
                    (i % 20)::BIGINT,
                    (i % 16)::BIGINT,
                    1.0::DOUBLE,
                    20,
                    16,
                    CASE WHEN i = 7 THEN 6 ELSE 4 END::INTEGER,
                    42::UBIGINT
                )
            FROM range(30) t(i)
            GROUP BY g;
            """
        ).fetchall()


# ---------------------------------------------------------------------------
# 5) hsk_sketch_svd_list across multiple groups with mixed NULL & corrupt rows
# ---------------------------------------------------------------------------
def test_hsk_sketch_svd_list_multigroup_with_nulls_and_corrupt(ddb):
    duckdb, con = ddb

    con.execute(
        """
        CREATE TABLE svd_src AS
        SELECT
            (i % 4)::INTEGER AS g,
            (i % 32)::BIGINT AS r,
            ((i * 5) % 24)::BIGINT AS c,
            (((i % 9) - 4) * 0.75)::DOUBLE AS v
        FROM range(400) t(i);
        """
    )
    con.execute(
        """
        CREATE TABLE sketches AS
        SELECT g, hsk_sketch_agg(r, c, v, 32, 24, 4, 19::UBIGINT) AS sk
        FROM svd_src GROUP BY g
        UNION ALL
        SELECT 99 AS g, NULL::BLOB AS sk;
        """
    )

    # Non-NULL rows keep valid component lists; NULL sketch row produces NULL list.
    raw_lists = con.execute(
        "SELECT g, hsk_sketch_svd_list(sk, 3) FROM sketches ORDER BY g;"
    ).fetchall()
    assert len(raw_lists) == 5
    for g_id, lst in raw_lists:
        if g_id == 99:
            assert lst is None
        else:
            assert len(lst) == 3

    # UNNEST across mixed valid + NULL sketch rows.
    unnested = con.execute(
        """
        SELECT * FROM (
            SELECT g, UNNEST(hsk_sketch_svd_list(sk, 3), recursive := true)
            FROM sketches
        ) t
        ORDER BY g, component_idx;
        """
    ).fetchall()
    assert len(unnested) == 12
    assert all(len(row[3]) == 32 and len(row[4]) == 24 for row in unnested)

    # Corrupt blob row mixed after valid rows must raise an error cleanly in row order.
    con.execute(
        """
        CREATE TABLE sketches_corrupt AS
        SELECT g, sk FROM sketches WHERE g < 2
        UNION ALL
        SELECT 50 AS g, 'NOT_A_VALID_SKETCH'::BLOB AS sk;
        """
    )
    with pytest.raises(duckdb.Error):
        con.execute("SELECT hsk_sketch_svd_list(sk, 2) FROM sketches_corrupt ORDER BY g;").fetchall()

    # Invalid k <= 0 after a valid row must raise.
    with pytest.raises(duckdb.Error):
        con.execute(
            """
            SELECT hsk_sketch_svd_list(sk, CASE WHEN g = 1 THEN 0 ELSE 2 END)
            FROM sketches WHERE g IN (0, 1) ORDER BY g;
            """
        ).fetchall()


# ---------------------------------------------------------------------------
# 6) hsk_sketch_merge_agg across multiple groups/partitions
# ---------------------------------------------------------------------------
def test_hsk_sketch_merge_agg_multigroup_and_nulls(ddb):
    _require_native()
    _, con = ddb
    con.execute("SET threads = 4;")

    m, n, rank, seed = 80, 60, 4, 99
    idx = np.arange(3200, dtype=np.int64)
    part = idx % 8
    bucket = idx % 2
    # Advance by (idx // 2) so each bucket spans both even and odd rows/cols. Using
    # idx directly with bucket = idx % 2 forces constant column LSB parity, causing
    # Hadamard sample pairs differing only in bit 0 (28/29 and 38/39 for n=60, l=14,
    # seed=99) to make Y = A @ Omega rank-12 (< l=14), so 1-ULP differences rotate Q's
    # 2-D nullspace and shift the top-4 singular values by ~0.15-0.20.
    rows = ((idx // 2) * 11 + 2) % m
    cols = ((idx // 2) * 19 + 3) % n
    vals = np.sin(idx * 0.2) * 2.0

    con.execute("CREATE TABLE mp (b BIGINT, p BIGINT, r BIGINT, c BIGINT, v DOUBLE);")
    con.executemany(
        "INSERT INTO mp VALUES (?, ?, ?, ?, ?);",
        list(zip(bucket.tolist(), part.tolist(), rows.tolist(), cols.tolist(), vals.tolist())),
    )

    merged_rows = con.execute(
        f"""
        WITH shards AS (
            SELECT b, p, hsk_sketch_agg(r, c, v, {m}, {n}, {rank}, {seed}::UBIGINT) AS sk
            FROM mp GROUP BY b, p
            UNION ALL
            SELECT 0 AS b, 999 AS p, NULL::BLOB AS sk
        )
        SELECT b, hsk_sketch_merge_agg(sk) AS sk
        FROM shards GROUP BY b ORDER BY b;
        """
    ).fetchall()
    assert len(merged_rows) == 2

    for b_id, blob in merged_rows:
        mask = bucket == b_id
        py_sk = hsk.StreamingSketch(m, n, rank=rank, seed=seed)
        py_sk.update_coo(rows[mask], cols[mask], vals[mask])
        assert_hsk2_equiv(blob, py_sk.to_bytes(), f"merge_agg bucket {b_id}")
        s_sql = hsk.StreamingSketch.from_bytes(blob).finalize(rank).S
        s_py = py_sk.finalize(rank).S
        np.testing.assert_allclose(s_sql, s_py, rtol=1e-11, atol=1e-11)

    empty_merged = con.execute(
        "SELECT hsk_sketch_merge_agg(NULL::BLOB);"
    ).fetchone()[0]
    assert empty_merged is None


# ---------------------------------------------------------------------------
# 7) hsk_sketch_sparsestack_agg (HSK2), merge, SVD & cross-family rejection
# ---------------------------------------------------------------------------
def test_hsk_sketch_sparsestack_agg_hsk2_lifecycle(ddb):
    duckdb, con = ddb
    con.execute("SET threads = 1;")

    rng = np.random.default_rng(2025)
    m, n, rank, seed = 64, 48, 4, 777
    u_true = np.linalg.qr(rng.standard_normal((m, rank)))[0]
    v_true = np.linalg.qr(rng.standard_normal((n, rank)))[0]
    s_true = np.array([20.0, 12.0, 7.0, 4.0])
    A = (u_true * s_true) @ v_true.T

    rr, cc = np.meshgrid(np.arange(m, dtype=np.int64), np.arange(n, dtype=np.int64), indexing="ij")
    rr = rr.ravel()
    cc = cc.ravel()
    vv = A.ravel()
    part = np.arange(rr.size, dtype=np.int64) % 4

    con.execute("CREATE TABLE ss_tbl (p BIGINT, r BIGINT, c BIGINT, v DOUBLE);")
    con.executemany(
        "INSERT INTO ss_tbl VALUES (?, ?, ?, ?);",
        list(zip(part.tolist(), rr.tolist(), cc.tolist(), vv.tolist())),
    )

    # 7-arg default (oversample=10, core_factor=4.0, zeta_omega=4, zeta_psi=4).
    blob7 = con.execute(
        f"SELECT hsk_sketch_sparsestack_agg(r, c, v, {m}, {n}, {rank}, {seed}::UBIGINT) FROM ss_tbl;"
    ).fetchone()[0]
    hdr7 = _parse_hsk2_header(blob7)
    assert (hdr7["oversample"], hdr7["core_factor"], hdr7["zeta_omega"], hdr7["zeta_psi"]) == (
        10,
        4.0,
        4,
        4,
    )
    assert hdr7["flags"] == 1
    assert hdr7["seed"] == seed

    # 11-arg custom with zeta_omega=6, zeta_psi=6.
    blob11 = con.execute(
        f"""
        SELECT hsk_sketch_sparsestack_agg(
            r, c, v, {m}, {n}, {rank}, {seed}::UBIGINT, 12, 4.0, 6, 6
        ) FROM ss_tbl;
        """
    ).fetchone()[0]
    hdr11 = _parse_hsk2_header(blob11)
    assert (hdr11["oversample"], hdr11["core_factor"], hdr11["zeta_omega"], hdr11["zeta_psi"]) == (
        12,
        4.0,
        6,
        6,
    )

    # Merge via scalar hsk_sketch_merge and aggregate hsk_sketch_merge_agg.
    merged_agg = con.execute(
        f"""
        WITH shards AS (
            SELECT p, hsk_sketch_sparsestack_agg(r, c, v, {m}, {n}, {rank}, {seed}::UBIGINT) AS sk
            FROM ss_tbl GROUP BY p
        )
        SELECT hsk_sketch_merge_agg(sk) FROM shards;
        """
    ).fetchone()[0]
    merged_scalar = con.execute(
        f"""
        WITH a AS (
            SELECT hsk_sketch_sparsestack_agg(r, c, v, {m}, {n}, {rank}, {seed}::UBIGINT) AS sk
            FROM ss_tbl WHERE p < 2
        ),
        b AS (
            SELECT hsk_sketch_sparsestack_agg(r, c, v, {m}, {n}, {rank}, {seed}::UBIGINT) AS sk
            FROM ss_tbl WHERE p >= 2
        )
        SELECT hsk_sketch_merge(a.sk, b.sk) FROM a, b;
        """
    ).fetchone()[0]
    yt_ref, w_ref = _hsk2_payload(blob7)
    yt_agg, w_agg = _hsk2_payload(merged_agg)
    yt_sca, w_sca = _hsk2_payload(merged_scalar)
    np.testing.assert_allclose(yt_agg, yt_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(w_agg, w_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(yt_sca, yt_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(w_sca, w_ref, rtol=1e-12, atol=1e-12)

    # hsk_sketch_svd_list & hsk_sketch_svd on HSK2 blobs + reconstruction check.
    svd_list_rows = con.execute(
        "SELECT UNNEST(hsk_sketch_svd_list(?, 4), recursive := true);", [merged_agg]
    ).fetchall()
    svd_tbl_rows = con.execute(
        "SELECT component_idx, singular_value, u_vec, v_vec FROM hsk_sketch_svd(?, 4);",
        [merged_agg],
    ).fetchall()
    assert len(svd_list_rows) == 4
    assert len(svd_tbl_rows) == 4
    s_list = np.array([r[1] for r in svd_list_rows], dtype=np.float64)
    s_tbl = np.array([r[1] for r in svd_tbl_rows], dtype=np.float64)
    u_hat = np.column_stack([np.asarray(r[2], dtype=np.float64) for r in svd_list_rows])
    v_hat = np.column_stack([np.asarray(r[3], dtype=np.float64) for r in svd_list_rows])
    np.testing.assert_allclose(s_list, s_tbl, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(s_list, s_true, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose((u_hat * s_list) @ v_hat.T, A, rtol=1e-5, atol=1e-5)

    # Mixed CountSketchSRHT HSK2 + PureSparseStack HSK2 + legacy 88-byte HSK1 in same hsk_sketch_svd_list chunk
    hyb_hsk2_blob = con.execute(
        f"SELECT hsk_sketch_agg(r, c, v, {m}, {n}, {rank}, {seed}::UBIGINT) FROM ss_tbl;"
    ).fetchone()[0]
    assert hyb_hsk2_blob[:4] == b"HSK2"
    # Synthesize read-only legacy 88-byte HSK1 blob (same payload & checksum) and verify DuckDB reads it cleanly
    legacy_hsk1_blob = struct.pack("<II", 0x314B5348, 1) + hyb_hsk2_blob[8:80] + hyb_hsk2_blob[88:]
    assert legacy_hsk1_blob[:4] == b"HSK1" and len(legacy_hsk1_blob) == len(hyb_hsk2_blob) - 8

    mixed_svd = con.execute(
        """
        SELECT * FROM (
            SELECT id, UNNEST(hsk_sketch_svd_list(sk, 3), recursive := true)
            FROM (VALUES (0, ?::BLOB), (1, ?::BLOB), (2, ?::BLOB)) t(id, sk)
        ) u
        ORDER BY id, component_idx;
        """,
        [legacy_hsk1_blob, hyb_hsk2_blob, blob7],
    ).fetchall()
    assert len(mixed_svd) == 9
    s_v1 = [r[2] for r in mixed_svd if r[0] == 0]
    s_v2 = [r[2] for r in mixed_svd if r[0] == 1]
    np.testing.assert_allclose(s_v1, s_v2, rtol=1e-13, atol=1e-13)

    # Python <-> DuckDB PureSparseStack HSK2 parity (zeta=4 and zeta=6)
    if hsk.BACKEND == "native":
        py_ss4 = hsk.StreamingSketch(
            m, n, rank=rank, oversample=10, core_factor=4.0, seed=seed,
            sketch_family="sparsestack", zeta_omega=4, zeta_psi=4,
        )
        py_ss4.update_coo(rr, cc, vv)
        assert_hsk2_equiv(blob7, py_ss4.to_bytes(), "sparsestack zeta=4")

        py_ss6 = hsk.StreamingSketch(
            m, n, rank=rank, oversample=12, core_factor=4.0, seed=seed,
            sketch_family="sparsestack", zeta_omega=6, zeta_psi=6,
        )
        py_ss6.update_coo(rr, cc, vv)
        assert_hsk2_equiv(blob11, py_ss6.to_bytes(), "sparsestack zeta=6")

    # Cross-family merge (CountSketchSRHT HSK2 vs PureSparseStack HSK2) MUST raise via both scalar & agg merge.
    with pytest.raises(duckdb.Error):
        con.execute("SELECT hsk_sketch_merge(?, ?);", [hyb_hsk2_blob, blob7]).fetchall()
    with pytest.raises(duckdb.Error):
        con.execute(
            "SELECT hsk_sketch_merge_agg(sk) FROM (VALUES (?::BLOB), (?::BLOB)) t(sk);",
            [hyb_hsk2_blob, blob7],
        ).fetchall()

    # Invalid zeta (not in {4, 6}) MUST raise.
    with pytest.raises(duckdb.Error):
        con.execute(
            f"SELECT hsk_sketch_sparsestack_agg(r, c, v, {m}, {n}, {rank}, {seed}::UBIGINT, 10, 4.0, 5, 4) FROM ss_tbl;"
        ).fetchall()

    # Mismatched zeta_omega within a group MUST raise.
    with pytest.raises(duckdb.Error):
        con.execute(
            f"""
            SELECT hsk_sketch_sparsestack_agg(
                r, c, v, {m}, {n}, {rank}, {seed}::UBIGINT, 10, 4.0,
                CASE WHEN r = 0 THEN 6 ELSE 4 END::INTEGER, 4
            ) FROM ss_tbl;
            """
        ).fetchall()


# ---------------------------------------------------------------------------
# 8) Upgrade D: hsk_sketch_dense_agg (ARRAY & LIST, FLOAT & DOUBLE)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "sql_type,np_dtype",
    [
        ("DOUBLE[16]", np.float64),
        ("FLOAT[16]", np.float32),
        ("DOUBLE[]", np.float64),
        ("FLOAT[]", np.float32),
    ],
)
def test_hsk_sketch_dense_agg_byte_parity(ddb, sql_type: str, np_dtype):
    _require_native()
    _, con = ddb
    con.execute("SET threads = 1;")

    rng = np.random.default_rng(314)
    m, n, rank, seed = 96, 16, 4, 55
    arr = rng.standard_normal((m, n)).astype(np_dtype)

    con.execute(f"CREATE TABLE dense_t (row_id BIGINT, emb {sql_type});")
    con.executemany(
        "INSERT INTO dense_t VALUES (?, ?);",
        [(i, arr[i].tolist()) for i in range(m)],
    )

    sql_blob = con.execute(
        f"SELECT hsk_sketch_dense_agg(row_id, emb, {m}, {n}, {rank}, {seed}::UBIGINT) FROM dense_t;"
    ).fetchone()[0]
    py_sk = hsk.StreamingSketch(m, n, rank=rank, seed=seed)
    py_sk.update_dense(arr)
    assert_hsk2_equiv(sql_blob, py_sk.to_bytes(), sql_type)


def test_hsk_sketch_dense_agg_custom_overload_and_multichunk(ddb):
    _require_native()
    _, con = ddb
    con.execute("SET threads = 1;")

    rng = np.random.default_rng(2718)
    m, n, rank, seed = 64, 12, 3, 88
    arr_f64 = rng.standard_normal((m, n)).astype(np.float64)
    arr_f32 = rng.standard_normal((m, n)).astype(np.float32)

    con.execute(f"CREATE TABLE d64 (row_id BIGINT, emb DOUBLE[{n}]);")
    con.executemany("INSERT INTO d64 VALUES (?, ?);", [(i, arr_f64[i].tolist()) for i in range(m)])
    blob64 = con.execute(
        f"SELECT hsk_sketch_dense_agg(row_id, emb, {m}, {n}, {rank}, {seed}::UBIGINT, 8, 3.0, 12.0) FROM d64;"
    ).fetchone()[0]
    py64 = hsk.StreamingSketch(
        m, n, rank=rank, oversample=8, core_factor=3.0, c_factor=12.0, seed=seed
    )
    py64.update_dense(arr_f64)
    assert_hsk2_equiv(blob64, py64.to_bytes(), "dense 9-arg f64")

    con.execute("CREATE TABLE d32_list (row_id BIGINT, emb FLOAT[]);")
    con.executemany("INSERT INTO d32_list VALUES (?, ?);", [(i, arr_f32[i].tolist()) for i in range(m)])
    blob32 = con.execute(
        f"SELECT hsk_sketch_dense_agg(row_id, emb, {m}, {n}, {rank}, {seed}::UBIGINT, 8, 3.0, 12.0) FROM d32_list;"
    ).fetchone()[0]
    py32 = hsk.StreamingSketch(
        m, n, rank=rank, oversample=8, core_factor=3.0, c_factor=12.0, seed=seed
    )
    py32.update_dense(arr_f32)
    assert_hsk2_equiv(blob32, py32.to_bytes(), "dense 9-arg f32 list")

    # Multi-chunk (> 2048 rows) parity vs update_dense (machine precision) and chunked update_dense_block.
    m_big, n_big, rank_big = 2500, 8, 4
    big = rng.standard_normal((m_big, n_big)).astype(np.float64)
    con.execute(f"CREATE TABLE d_big (row_id BIGINT, emb DOUBLE[{n_big}]);")
    con.executemany("INSERT INTO d_big VALUES (?, ?);", [(i, big[i].tolist()) for i in range(m_big)])
    sql_big = con.execute(
        f"SELECT hsk_sketch_dense_agg(row_id, emb, {m_big}, {n_big}, {rank_big}, 11::UBIGINT) FROM d_big;"
    ).fetchone()[0]
    py_big_single = hsk.StreamingSketch(m_big, n_big, rank=rank_big, seed=11)
    py_big_single.update_dense(big)
    s_sql = hsk.StreamingSketch.from_bytes(sql_big).finalize(rank_big).S
    s_py = py_big_single.finalize(rank_big).S
    np.testing.assert_allclose(s_sql, s_py, rtol=1e-12, atol=1e-12)


def test_hsk_sketch_dense_agg_shuffled_multigroup_and_list_noncontig(ddb):
    _require_native()
    _, con = ddb
    con.execute("SET threads = 1;")

    rng = np.random.default_rng(1618)
    m, n, rank, seed = 40, 8, 3, 21
    n_groups = 5
    perm = rng.permutation(m)
    arr = rng.standard_normal((m, n)).astype(np.float64)
    grp = np.arange(m, dtype=np.int64) % n_groups

    con.execute(f"CREATE TABLE d_shuf (g BIGINT, row_id BIGINT, emb DOUBLE[{n}]);")
    con.executemany(
        "INSERT INTO d_shuf VALUES (?, ?, ?);",
        [(int(grp[p]), int(p), arr[p].tolist()) for p in perm],
    )
    sql_grps = con.execute(
        f"""
        SELECT g, hsk_sketch_dense_agg(row_id, emb, {m}, {n}, {rank}, {seed}::UBIGINT)
        FROM d_shuf GROUP BY g ORDER BY g;
        """
    ).fetchall()
    assert len(sql_grps) == n_groups
    for g_id, blob in sql_grps:
        py_sk = hsk.StreamingSketch(m, n, rank=rank, seed=seed)
        for p in perm:
            if grp[p] == g_id:
                py_sk.update_dense_block(arr[p : p + 1], row_offset=int(p), col_offset=0)
        assert_hsk2_equiv(blob, py_sk.to_bytes(), f"dense shuffled group {g_id}")

    # LIST with non-contiguous child offsets (interleaved extra rows skipped via CASE/WHERE).
    con.execute("CREATE TABLE d_list_raw (seq BIGINT, row_id BIGINT, emb DOUBLE[], keep_it BOOLEAN);")
    inserts = []
    for i in range(16):
        inserts.append((2 * i, i, arr[i].tolist(), True))
        # Extra dummy row sandwiched between valid rows produces non-contiguous list offsets.
        inserts.append((2 * i + 1, i, (arr[i] * 9.0).tolist(), False))
    con.executemany("INSERT INTO d_list_raw VALUES (?, ?, ?, ?);", inserts)
    sql_nc = con.execute(
        f"""
        SELECT hsk_sketch_dense_agg(row_id, emb, 16, {n}, {rank}, {seed}::UBIGINT)
        FROM (SELECT row_id, emb FROM d_list_raw WHERE keep_it ORDER BY seq);
        """
    ).fetchone()[0]
    py_nc = hsk.StreamingSketch(16, n, rank=rank, seed=seed)
    py_nc.update_dense(arr[:16])
    assert_hsk2_equiv(sql_nc, py_nc.to_bytes(), "dense non-contiguous list")


def test_hsk_sketch_dense_agg_nulls_and_error_cases(ddb):
    _require_native()
    duckdb, con = ddb
    con.execute("SET threads = 1;")

    con.execute(
        """
        CREATE TABLE d_null_ok (row_id BIGINT, emb DOUBLE[4]);
        INSERT INTO d_null_ok VALUES
            (0, [1.0, 2.0, 3.0, 4.0]),
            (NULL, [9.0, 9.0, 9.0, 9.0]),
            (1, NULL),
            (2, [5.0, 6.0, 7.0, 8.0]);
        """
    )
    sql_ok = con.execute(
        "SELECT hsk_sketch_dense_agg(row_id, emb, 4, 4, 2, 13::UBIGINT) FROM d_null_ok;"
    ).fetchone()[0]
    py_ok = hsk.StreamingSketch(4, 4, rank=2, seed=13)
    py_ok.update_dense_block(np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float64), row_offset=0)
    py_ok.update_dense_block(np.array([[5.0, 6.0, 7.0, 8.0]], dtype=np.float64), row_offset=2)
    assert_hsk2_equiv(sql_ok, py_ok.to_bytes(), "dense nulls")

    # All-NULL embeddings return NULL sketch.
    assert (
        con.execute(
            "SELECT hsk_sketch_dense_agg(row_id, NULL::DOUBLE[4], 4, 4, 2, 13::UBIGINT) FROM d_null_ok;"
        ).fetchone()[0]
        is None
    )

    # NULL element inside non-NULL ARRAY raises.
    con.execute("CREATE TABLE d_arr_null_elem (row_id BIGINT, emb DOUBLE[4]);")
    con.execute("INSERT INTO d_arr_null_elem VALUES (0, [1.0, NULL, 3.0, 4.0]);")
    with pytest.raises(duckdb.Error):
        con.execute(
            "SELECT hsk_sketch_dense_agg(row_id, emb, 2, 4, 2, 13::UBIGINT) FROM d_arr_null_elem;"
        ).fetchall()

    # NULL element inside non-NULL LIST raises.
    con.execute("CREATE TABLE d_list_null_elem (row_id BIGINT, emb DOUBLE[]);")
    con.execute("INSERT INTO d_list_null_elem VALUES (0, [1.0, 2.0, NULL, 4.0]);")
    with pytest.raises(duckdb.Error):
        con.execute(
            "SELECT hsk_sketch_dense_agg(row_id, emb, 2, 4, 2, 13::UBIGINT) FROM d_list_null_elem;"
        ).fetchall()

    # Wrong ARRAY length (D != n) raises.
    with pytest.raises(duckdb.Error):
        con.execute(
            "SELECT hsk_sketch_dense_agg(0::BIGINT, [1.0, 2.0, 3.0]::DOUBLE[3], 2, 4, 2, 13::UBIGINT);"
        ).fetchall()

    # Wrong LIST length (!= n) raises.
    with pytest.raises(duckdb.Error):
        con.execute(
            "SELECT hsk_sketch_dense_agg(0::BIGINT, [1.0, 2.0]::DOUBLE[], 2, 4, 2, 13::UBIGINT);"
        ).fetchall()

    # Unsupported element/column types raise.
    with pytest.raises(duckdb.Error):
        con.execute(
            "SELECT hsk_sketch_dense_agg(0::BIGINT, [1, 2, 3, 4]::INTEGER[4], 2, 4, 2, 13::UBIGINT);"
        ).fetchall()
    with pytest.raises(duckdb.Error):
        con.execute(
            "SELECT hsk_sketch_dense_agg(0::BIGINT, 'not_a_vector'::VARCHAR, 2, 4, 2, 13::UBIGINT);"
        ).fetchall()

    # Out-of-bounds row_id raises.
    with pytest.raises(duckdb.Error):
        con.execute(
            "SELECT hsk_sketch_dense_agg(4::BIGINT, [1.0, 2.0, 3.0, 4.0]::DOUBLE[4], 4, 4, 2, 13::UBIGINT);"
        ).fetchall()
    with pytest.raises(duckdb.Error):
        con.execute(
            "SELECT hsk_sketch_dense_agg(-1::BIGINT, [1.0, 2.0, 3.0, 4.0]::DOUBLE[4], 4, 4, 2, 13::UBIGINT);"
        ).fetchall()

    # NULL hyperparameter rejected even when emb is NULL.
    with pytest.raises(duckdb.Error):
        con.execute(
            "SELECT hsk_sketch_dense_agg(0::BIGINT, NULL::DOUBLE[4], 4, 4, NULL::INTEGER, 13::UBIGINT);"
        ).fetchall()

    # Mismatched hyperparameter within a group raises for hsk_sketch_dense_agg.
    with pytest.raises(duckdb.Error):
        con.execute(
            """
            SELECT hsk_sketch_dense_agg(
                i::BIGINT,
                [1.0, 2.0, 3.0, 4.0]::DOUBLE[4],
                4, 4,
                CASE WHEN i = 1 THEN 3 ELSE 2 END::INTEGER,
                13::UBIGINT
            )
            FROM range(4) t(i);
            """
        ).fetchall()
