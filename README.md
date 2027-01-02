# hsk-sdk

Streaming, mergeable, deletable low-rank sketches (CountSketch + SRHT, after Halko–Martinsson–Tropp) and certified multi-pass Block Krylov SVD solvers.  
A native Eigen core ships two ways, with no server involved:

- **Python wheel** `hsk-sdk` (`import hsk`, CPython `3.11–3.15`)
- **DuckDB extension** `hsk` (standalone DuckDB `2.0.x` LTS Stable C Extension API v1: SQL aggregate, merge, and SVD functions)

Both read and write the same unified 96-byte `HSK2` sketch format, with automatic read-only compatibility for 88-byte `HSK1` blobs, so a sketch built in SQL can be finished in Python and vice versa across Linux, Windows, and macOS.

## What a sketch is

A sketch of an $m \times n$ matrix $A$ holds $Y^\top = (A\Omega)^\top$ ($l \times m$) and $W = \Psi A$ ($s \times n$). Every update is linear, which gives three properties:

- **One pass.** Feed `(row, col, value)` entries, CSR matrices, or dense sub-blocks in any order. The full matrix never needs to sit in memory.
- **Turnstile.** A negative value (`-val` or `scale = -1.0`) subtracts, so deleting entries is exact up to floating-point rounding.
- **Mergeable.** Sketches with equal `(m, n, rank, oversample, core_factor, c_factor, seed)` add together. Use this to shard work across threads, files, OSes, or SQL partitions.

`finalize(k)` turns a sketch into approximate top-$k$ factors $U$ ($m \times k$), $S$ ($k$), and $V$ ($n \times k$).

## Install

See the full **[Installation Guide](docs/installation.md)** for platform tags, DuckDB `2.0.x` LTS setup, CUDA wheels, optional ML extras, and source builds.

```bash
python -m pip install hsk-sdk                # core (numpy + scipy only)
python -m pip install "hsk-sdk[ml]"          # + sklearn, torch, arrow adapters
```

Prebuilt wheels for CPython `3.11–3.15` on Linux `x86_64`/`aarch64`, Windows `x64`, and macOS Apple Silicon. No C++ compiler needed.

PyPI distributes CPU wheels; prebuilt Linux CUDA wheels (`manylinux_2_34_x86_64`) are hosted on the [v0.4.0 GitHub Release](https://github.com/ArhaBhattacharya/hsk-sdk/releases/tag/v0.4.0) — see **[Linux CUDA Wheels](docs/installation.md#linux-cuda-wheels-optional-gpu-acceleration)**.

## Python quickstart

```python
import numpy as np
import hsk

rng = np.random.default_rng(0)
rows = rng.integers(0, 10_000, size=1_000, dtype=np.int32)
cols = rng.integers(0, 10_000, size=1_000, dtype=np.int32)
vals = rng.standard_normal(1_000).astype(np.float32)

sk = hsk.StreamingSketch(10_000, 10_000, rank=16, seed=42)
sk.update_coo(rows, cols, vals)                      # zero-copy for int32/int64 indices, float32/float64 vals
sk.update_coo(rows[:100], cols[:100], vals[:100], scale=-1.0)  # delete 100 entries
U, S, V = sk.finalize(16)                            # U: m x 16, S: (16,), V: n x 16

blob = sk.to_bytes()                                 # HSK2 blob (usable as a DuckDB BLOB)
sk2 = hsk.StreamingSketch.from_bytes(blob)
sk.merge(sk2)                                        # 7 sketch parameters must match
```

Sliding window with an anomaly score:

```python
import numpy as np
import hsk

rng = np.random.default_rng(0)
m, n = 1_000, 1_000
rs = hsk.RollingFactorStream(m, n, rank=8, window=50)
for _ in range(10):
    r = rng.integers(0, m, size=200, dtype=np.int64)
    c = rng.integers(0, n, size=200, dtype=np.int64)
    v = rng.standard_normal(200)
    score = rs.push(r, c, v)
U, S, V = rs.factors(8)
last_score = rs.anomaly_score()
```

## Python API (summary)

> Full API docs → **[Core](docs/api_core.md)** · **[Nyström](docs/api_nystrom.md)** · **[ML & Connectors](docs/api_ml.md)** · **[DuckDB SQL](docs/api_duckdb.md)** | Hub: **[API Reference](docs/api_reference.md)** | Math: **[Algorithms](docs/algorithms.md)**

```python
hsk.StreamingSketch(m, n, rank, ..., device="cpu")
  .update_coo()  .update_csr()  .update_dense()  .update_dense_block()
  .merge()  .finalize(k)  .to_bytes()  .from_bytes()  .create_memmap()  ...

hsk.RollingFactorStream(m, n, rank, window, ...)
  .push()  .factors()  .anomaly_score()  .rebuild()

hsk.rsvd_certified(A, rank, ..., method="krylov", device="cpu")
hsk.adaptive_rsvd(A, rel_tol, max_rank, ...)

hsk.implicit_nystrom_fit(X, kernel="rbf", ...)
hsk.nystrom_pcg_solve(X, b, lam, ...)  # PcgStatus in result
hsk.implicit_kernel_predict(X_test, X_train, alpha, ...)
hsk.RecycledSubspace(max_rank=8)       # earlier solutions, for Z= of the next PCG solve

hsk.ml.spd_solve(A, b, mu=mu, ...)            # differentiable, needs [torch]
hsk.ml.rbf_kernel_solve(X, b, mu, gamma=...)  # differentiable, needs [torch]
```

**Key notes:**
- **`finalize(k)` returns $V$ ($n \times k$), not $V^\top$.** Reconstruct as `U @ np.diag(S) @ V.T`.
- **Zero-copy input ingestion:** COO (`int32`/`int64` + `float32`/`float64`), CSR (SciPy), dense (C/Fortran order), and dense sub-blocks via `update_dense_block`.
- **Status & threading:** `hsk.PcgStatus` reports PCG outcomes; `hsk.set_num_threads()` / `hsk.get_num_threads()` control native CPU worker count.
- **Warm starts:** `rsvd_certified(V_init=...)` and the PCG solvers (`x0=`, `Z=`) start from earlier results. They are checked, not trusted: a stale start cannot weaken the certificate or raise the starting residual.
- **ML & CUDA:** `hsk.ml.rbf_kernel_matmul` exposes RBF products, and sparse CUDA `HSKPCA` is available through `hsk.ml`.
- **Error guarantees:** Bad input raises before any state mutation (`ValueError`, `IndexError`); malformed HSK2 or legacy HSK1 headers → `ValueError`; payload checksum mismatch → `RuntimeError`.

## DuckDB extension (`2.0.x` LTS)

Built against **DuckDB `2.0.x` LTS** (CI-verified on `duckdb==2.0.1`) via the ABI-stable **Stable C Extension API v1**. Prebuilt binaries for Windows, Linux, and macOS are attached to the [v0.4.0 GitHub Release](https://github.com/ArhaBhattacharya/hsk-sdk/releases/tag/v0.4.0). See **[Installation Guide — DuckDB section](docs/installation.md#duckdb-extension-20x-lts)** for download, rename, and loading instructions.

```sql
LOAD '/path/to/hsk.duckdb_extension';

-- 7-arg aggregate (default hyperparameters)
SELECT hsk_sketch_agg(row_idx, col_idx, val, 10000, 10000, 16, 42::UBIGINT) AS sk FROM entries;

-- 10-arg aggregate (custom oversample, core_factor, c_factor)
SELECT hsk_sketch_agg(row_idx, col_idx, val, 10000, 10000, 16, 42::UBIGINT, 20, 4.0, 16.0) AS sk FROM entries;

-- Merge & SVD
SELECT hsk_sketch_merge_agg(sk) FROM shard_sketches;
SELECT hsk_sketch_sparsestack_agg(row_idx, col_idx, val, 10000, 10000, 16, 42::UBIGINT) FROM entries;
SELECT hsk_sketch_dense_agg(row_vec, 10000, 10000, 16, 42::UBIGINT, 10) FROM dense_rows;
SELECT UNNEST(hsk_sketch_svd_list(s.sk, 5), recursive := true) FROM s;
```

Full SQL function reference → **[DuckDB SQL API Reference](docs/api_duckdb.md)**

## Verified T4 GPU Benchmarks (v0.2.0)

| Workload | Speedup / Result | Detail |
|---|---|---|
| Certified Block Krylov SVD (`12,000 × 3,000`, rank 32) | **5.74×** | `5.27 s → 0.92 s`, max rel S diff `3.10e-15` |
| GPU `StreamingSketch` + `update_dense_block(..., scale=-1.0)` (`1024 × 2048` f32) | **30.3 ms** | deletion parity `3.82e-15` vs CPU; GPU→`HSK1`→CPU round-trip `5.20e-15` |
| Implicit Kernel Nyström + Batched PCG (`N=4,000`, `D=64`, rank 128) | **24.38×** | `35.26 s → 1.45 s`, rel residual `9.79e-9` |
| Implicit Kernel Nyström + Batched PCG (`N=8,000`, `D=64`, rank 192) | **13.30×** | `68.06 s → 5.12 s`, rel residual `8.53e-9` |
| `4096 × 4096` 3-bit EoRA quantization repair | **3.5× lower error** | `0.3658` raw / `0.3545` naive SVD → `0.1039` EoRA |
| `hsk_preconditioner` Ridge CG (`4000 × 500`, rank 20) | **12.5× fewer iters** | `339 → 27` iterations, `0.567 s → 0.157 s` |

## Memory

- **In-RAM sketch state:** $8 \times (l \cdot m + s \cdot n)$ bytes, where $l = \min(\text{rank} + \text{oversample}, m, n)$ and $s = \min(m, \max(l, \lceil \gamma_{\mathrm{core}} \cdot l \rceil))$ ($\gamma_{\mathrm{core}}$ = `core_factor`). For $m = n = 10{,}000$, `rank = 8`: `6.87 MiB` state.
- **Serialized `HSK2` blobs:** state + 96-byte header, with automatic read-only `HSK1` compatibility.
- **Memmap-backed:** raw Fortran-ordered `.yt.f64` / `.w.f64` arrays + `.hsk.json` metadata.
- **DuckDB:** Each aggregate state holds a full sketch. Per-sketch cap defaults to `1 GiB` (`HSK_MAX_SKETCH_BYTES`, hard limit `3500 MiB`).

## Known limits & caveats

- **Coherent / hub-dominated matrices at larger rank:** CountSketch + SRHT can suffer bucket collisions. Raise `c_factor` to widen intermediate buckets.
- **Floating-point non-determinism across merges:** Multi-threaded merges are not byte-identical; compare factors with tolerances.
- **Sliding-window drift:** `RollingFactorStream` accumulates small FP residue over long runs. Set `rebuild_every` or call `rebuild()` periodically.
- **Memmap recovery:** Reopening a memmap restores sketch state but not the sliding window tick history.
- **Thread safety:** Sketches are not thread-safe for concurrent mutation. `cp314t`/`cp315t` free-threaded builds are skipped.
- **RNG & cross-OS portability:** Native sketches use `SplitMix64` only. Cross-OS HSK2 round-trips (Linux ↔ Windows ↔ macOS, Python ↔ DuckDB `2.0.1`) are CI-verified. Legacy HSK1 is read-only, and the `numpy` fallback cannot exchange native blobs.

## Repository layout

```text
native/hybrid_sketch.hpp              header-only C++17 engine (needs Eigen >= 3.3)
native/nystrom_cpu.hpp                tiled C++17 implicit kernel Nyström & batched PCG
native/hsk_cuda.cuh                   CUDA engine and sketch interfaces
native/bindings.cpp                   nanobind module hsk_native (zero-copy, HSK2)
native/cuda_bindings.cpp              optional nanobind CUDA module hsk_cuda (DLPack)
native/hsk_duckdb_extension.cpp       standalone DuckDB 2.0.x LTS extension (Stable C API v1)
native/thread_pool.hpp               internal std::thread worker pool
native/hsk_result.h                   shared result and status types
native/hsk_cuda_kernels.hpp/.cu       CUDA kernel declarations and implementations
Python source package (src tree)       engine, Nyström, optional hsk.ml adapters
docs/installation.md                  platform details, DuckDB 2.0.x setup, CUDA wheels, source builds
docs/algorithms.md                    mathematical & algorithmic foundations
docs/api_reference.md                 API reference hub / index
docs/api_core.md                      core Python API (StreamingSketch, RollingFactorStream, rsvd_certified)
docs/api_nystrom.md                   implicit kernel Nyström & batched PCG API (hsk.nystrom)
docs/api_ml.md                        optional ML adapters & connectors (sklearn, torch, Arrow/DuckDB)
docs/api_duckdb.md                    DuckDB 2.0.x LTS Stable C API v1 SQL function reference
scripts/check_docs_api.py             public Python API documentation consistency gate
tests/test_core_priorities.py         core regression suite
tests/test_v040_solvers.py            property tests: recycled PCG, warm-started SVD, v0.3.1 parity
tests/test_ml_solvers.py              gradient tests of the differentiable solves
CMakeLists.txt                        SDK, Python module, optional CUDA & standalone DuckDB targets
pyproject.toml                        scikit-build-core wheel configuration (v0.4.0, Python >= 3.11)
```

## License

Licensed under the [Apache License, Version 2.0](LICENSE).  
Copyright 2026 Arha Bhattacharya.
