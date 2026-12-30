# Changelog

All notable changes to `hsk-sdk` are documented in this file.

## [0.3.0] - 2026-12-30

### Breaking Changes
- `PcgResult` and `BatchedPcgResult` include `PcgStatus` (`status` / `col_status`), and CUDA `nystrom_pcg` returns a 7-tuple.
- `HSKTruncatedSVD`, `HSKPCA`, and `HSKDriftDetector` defer hyperparameter validation to `fit()` / `partial_fit()` for `clone()` safety.
- `HSKSparseIterableDataset` with `batch_size=None` yields full projected chunk tensors instead of single rows.
- Current native and DuckDB writers now emit the 96-byte `HSK2` format. Native readers retain compatibility for loading and inspecting 88-byte `HSK1` sketches. Merging different sketch families is rejected.
- The Python extension build now uses `nanobind >= 3.1`.

### Added
- Added Pure SparseStack CPU, CUDA, and DuckDB sketch support with deterministic balanced projections and zeta values 4 or 6.
- Added DuckDB dense-vector aggregation and configurable Pure SparseStack aggregation alongside the hybrid COO aggregate.
- Added CPU and CUDA implicit centering for supported dense and CSR Block Krylov paths, plus explicit PCG status results.
- Added differentiable PyTorch RBF kernel products, sparse CUDA Block Krylov support, and event-synchronized DLPack result transfer.
- Added Windows clang-cl SIMD wheel coverage and isolated experimental Windows ARM64 wheel builds.
- Added a source-to-document API parity check and release smoke coverage for optional-import behavior.

### Changed
- Nyström cosine products now normalize rows before the Gram product. Custom PCG factors reject invalid eigenvalues and use order-independent preconditioning.
- Scikit-learn estimators defer validation until fitting so they remain clone-compatible. DuckDB hydration executes against registered Arrow views, and Arrow readers stream batches without collecting them all at once.
- Current native CPU, CUDA, and DuckDB implementations share one HSK2 wire format. Legacy HSK1 is read-only compatibility.

### Fixed
- Corrected centered CPU and CUDA HSKPCA routing, drift-detector behavior for empty sparse windows, and per-column PCG status reporting.
- Added input and staging checks for sparse CUDA operations, including duplicate canonicalization and integer-range validation.

## [0.2.0]

### Added
- **Zero-copy ingestion & sub-block updates:**
  - `StreamingSketch.update_coo()` supports zero-copy ingestion for C-contiguous `int32`/`int64` index arrays and `float32`/`float64` values.
  - `StreamingSketch.update_csr()` accepts SciPy CSR matrices/arrays directly with zero-copy when C-contiguous.
  - `StreamingSketch.update_dense()` and `update_dense_block(D, row_offset=0, col_offset=0, scale=1.0)` accept both C-contiguous and Fortran-ordered `float32`/`float64` arrays without intermediate transpose allocations.
- **Certified multi-pass solvers (Block Krylov + TSQR):**
  - `rsvd_certified(..., method="krylov")` and `adaptive_rsvd(...)` with inter-pass TSQR orthonormalization for high-accuracy SVD on flat or noisy spectra.
- **Implicit Kernel Nyström & Preconditioned CG (`hsk.nystrom`):**
  - `implicit_nystrom_fit`, `nystrom_pcg_solve`, `nystrom_pcg_solve_batched`, and `implicit_kernel_predict` for tiled kernel approximation and ridge solves without materializing the $N \times N$ kernel matrix.
- **Optional Linux CUDA acceleration (`hsk_cuda`):**
  - `device="cuda"` support on `StreamingSketch`, `RollingFactorStream`, `rsvd_certified`, `adaptive_rsvd`, and `hsk.nystrom` functions.
  - Prebuilt `manylinux_2_34_x86_64` wheels (`sm_75`, `sm_80`, `sm_86`, `sm_89`) with automatic CUDA 12 pip runtime preloading on CUDA 13 hosts.
- **Optional ML & Data Connectors (`hsk.ml`):**
  - `hsk.ml.sklearn` (`hsk-sdk[sklearn]`): `HSKTruncatedSVD`, `HSKPCA`, `HSKDriftDetector`, `hsk_preconditioner`.
  - `hsk.ml.torch` (`hsk-sdk[torch]`): `TorchSparseStackActivationSketch`, `eora_quant_repair`, `init_pissa_adapter`, `compress_model_energy_budget`, `build_warmstart_projection`, `HSKSparseIterableDataset`.
  - `hsk.ml.connectors` (`hsk-sdk[arrow]`): `hydrate_from_duckdb`, `update_from_arrow` (PyArrow, Polars, Arrow PyCapsule).
- **DuckDB `2.0.1` Stable C Extension API v1 (`C_STRUCT`, `v1.2.0`):**
  - Standalone `hsk.duckdb_extension` built against DuckDB's ABI-stable C Extension API v1 (no DuckDB C++ source build required).
  - Supports 7-arg & 10-arg `hsk_sketch_agg`, `hsk_sketch_merge`, `hsk_sketch_merge_agg`, `hsk_sketch_svd_list` (`UNNEST(..., recursive := true)`), and `hsk_sketch_svd`.
- **Platform & Packaging:**
  - Prebuilt wheels for CPython `cp311`–`cp315` across Linux (`x86_64`, `aarch64`), Windows (`x64`), and macOS (`arm64`).
  - Cross-OS `HSK1` binary parity verified in CI across Linux ↔ Windows ↔ macOS and Python ↔ DuckDB `2.0.1`.

### Changed
- Minimum Python version raised to `>= 3.11` (CPython 3.9 and 3.10 retired).
- Core runtime dependencies remain strictly `numpy>=1.23` and `scipy>=1.9`.
