# DuckDB `2.0.x` LTS SQL API Reference

`hsk.duckdb_extension` targets DuckDB's ABI-stable **Stable C Extension API v1** (`C_STRUCT`, `v1.2.0` floor, CI-verified on `duckdb==2.0.1`). Because DuckDB derives the entrypoint symbol `hsk_init_c_api` from the filename, always rename the downloaded binary to `hsk.duckdb_extension`.

```sql
-- Load unsigned release binary
LOAD '/path/to/hsk.duckdb_extension';
```

### Memory Limits

Per-sketch allocation is capped at `1 GiB` by default, configurable via environment variable `HSK_MAX_SKETCH_BYTES` (hard ceiling `3500 MiB` due to DuckDB `BLOB` size limits).

---

## SQL Functions

### 1. `hsk_sketch_agg` *(Aggregate)*

Aggregates 0-based sparse COO rows `(r, c, v)` into an `HSK1` `BLOB`.

```sql
-- 7-argument overload (defaults: oversample=10, core_factor=4.0, c_factor=8.0)
hsk_sketch_agg(r BIGINT, c BIGINT, v DOUBLE, m BIGINT, n BIGINT, rank INTEGER, seed UBIGINT) -> BLOB

-- 10-argument overload (custom hyperparameters)
hsk_sketch_agg(
    r BIGINT, c BIGINT, v DOUBLE, m BIGINT, n BIGINT, rank INTEGER, seed UBIGINT,
    oversample INTEGER, core_factor DOUBLE, c_factor DOUBLE
) -> BLOB
```

* `seed` must be cast to `UBIGINT` (e.g., `42::UBIGINT`).
* Rows with `NULL` in `r`, `c`, or `v` are skipped; empty groups return `NULL`.
* `NULL` or varying hyperparameters within a group, `NaN`/`Inf` values, or out-of-range indices raise SQL errors.

### 2. `hsk_sketch_merge` *(Scalar)* & `hsk_sketch_merge_agg` *(Aggregate)*

Associatively merges `HSK1` blobs with identical `(m, n, rank, oversample, core_factor, c_factor, seed)`.

```sql
SELECT hsk_sketch_merge(a.sk, b.sk) FROM shard_a a, shard_b b;
SELECT hsk_sketch_merge_agg(sk) FROM shard_sketches;
```

### 3. `hsk_sketch_svd_list` *(Scalar — Primary Non-Constant Path)*

Computes top-$k$ SVD from any table/CTE `BLOB` column, returning `LIST<STRUCT<component_idx INTEGER, singular_value DOUBLE, u_vec DOUBLE[], v_vec DOUBLE[]>>`.

```sql
WITH s AS (
    SELECT hsk_sketch_agg(r, c, v, 10000, 10000, 16, 42::UBIGINT) AS sk
    FROM entries
)
SELECT UNNEST(hsk_sketch_svd_list(s.sk, 5), recursive := true) FROM s;
```

### 4. `hsk_sketch_svd` *(Table Function — Constant-Blob Path)*

Accepts literal or bound-parameter `BLOB`s only (Stable C API v1 constraint):

```sql
SELECT component_idx, singular_value, u_vec, v_vec FROM hsk_sketch_svd($1, 5);
```