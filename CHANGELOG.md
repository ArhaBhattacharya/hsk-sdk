# Changelog

All notable changes to `hsk-sdk` are documented in this file.

## [0.4.0] - 2027-01-02

Solvers that start from earlier results, and linear solves that PyTorch can differentiate. Results without the new arguments are unchanged, and so is the `HSK2` format.

### Added
- **Recycled PCG:** `nystrom_pcg_solve` and `nystrom_pcg_solve_batched` accept a starting guess `x0` and a recycled basis `Z`, on the native, NumPy, and CUDA backends. A guess is used only if it lowers the residual recomputed from the current operator, so a solve never starts from a larger residual than before. `RecycledSubspace` collects `Z` from earlier solutions.
- **Differentiable solves:** `hsk.ml.spd_solve` for dense matrices and callable operators, and `hsk.ml.rbf_kernel_solve` for RBF kernels. Gradients of the right-hand side, the shift, and the matrix, operator, or kernel parameters come from a second solve with the same preconditioner and tolerance. A solve that misses `tol` raises `SpdSolveError`, in `backward()` too.
- **Warm-started SVD:** `rsvd_certified` accepts a right basis `V_init` on the native, NumPy, and CUDA backends. At least 4 fresh random columns always join it, and the certificate probes are independent of it.
- C++: `hsk::warm_start`, and optional `X0` and `Z0` arguments on the PCG solvers.
- Property tests with `hypothesis`, and `gradcheck` tests of every differentiable solve. `hypothesis` is now needed to run the test suite.

### Fixed
- **`rbf_kernel_matmul` on several GPUs:** tensors on a GPU other than the current one raised `BufferError` with recent PyTorch versions.

## [0.3.1] - 2027-01-01

A bugfix release. Most of these bugs returned a wrong answer, or hid a failure, without an error.

### Behavior Changes
- Certificates change for existing seeds, because their probes now come from a mixed copy of the seed. `U`, `S`, and `V` stay the same to rounding, unless a column had to be replaced after a rank drop.
- `unlearn` and `merge` are stricter in `HSKTruncatedSVD`, `HSKPCA`, and `TorchSparseStackActivationSketch`. Removing rows or tokens that are not held, and merging workers that share an ID, raise `ValueError`. After more than one batch, `unlearn` needs `row_ids`; the Torch sketch always needs `token_offset`. `HSKTruncatedSVD.merge` warns when it cannot tell whether rows overlap.
- `TorchSparseStackActivationSketch` state from v0.3.0 is rejected, because the token hashes changed. Rebuild it from the activations.
- An `HSKTruncatedSVD` pickled by v0.3.0 needs explicit `row_ids` from then on, and refuses `unlearn` if it uses `row_buckets`.
- Hybrid memmap sketches from before v0.3.1 do not record which backend made them. Open them with `rng="pcg64"` (NumPy) or `rng="splitmix64"` (native).
- PCG reports `MAX_ITERS` in cases where v0.3.0 reported `CONVERGED` without having reached `tol`. Each solve costs one more kernel product.
- These now raise instead of returning a plausible value: fewer than one probe or iteration in the norm estimators, chunk sources that change between passes, a non-empty `sketch` passed to `RollingFactorStream`, a non-finite drift score, `k_tile` below 1 in `rbf_kernel_matmul`, NaN passed to the native `rsvd_coo`, and finalizing, loading, or merging a sketch that is not finite.

### Added
- `StreamingSketch.rng`, and an `rng` argument on `open_memmap()` and `set_state()`.
- `TorchSparseStackActivationSketch.state_dict()`, `load_state_dict()`, and `HASH_VERSION`.

### Changed
- DuckDB `hsk_sketch_svd` and `hsk_sketch_svd_list` reuse cached test matrices, so scanning many sketches with equal parameters builds them once.
- `docs/installation.md` lists `nvidia-cusparse-cu12`, which `hsk_cuda` links directly.

### Fixed
- **Certificates:** with `seed=7`, the probes were the same random vectors as the test matrix, which could certify a wrong factorization as exact. `residual_spectral_estimate` had the same flaw at seed 11, and columns replaced after a rank drop could repeat the test matrix.
- **SVD of rank-deficient matrices:** the native backend could crash the process, or return NaN or wrong factors, on some matrices whose inner SVD has 16 or more columns. The cause was a bug in Eigen 3.4.0; wheels and extensions now use Eigen 3.4.1. If you build from source, use 3.4.1 too.
- **Hybrid sketch files:** state written by the NumPy backend opened under the native backend, and the reverse, and decoded to garbage. `HSKPCA` pickled under one backend and used under the other had the same problem.
- **Row IDs in `HSKTruncatedSVD` and `HSKPCA`:** rows added after `unlearn` landed on live rows, and merging two workers with default IDs added their rows together.
- **Row folding:** with `row_buckets`, dense rows that all fell in different buckets were stored in the wrong ones, so `unlearn` and mixed dense/sparse updates did not match.
- **`TorchSparseStackActivationSketch`:** token hashes depended on batch boundaries and on the device, so merging and unlearning gave wrong Gram matrices.
- **PCG (CPU, NumPy, CUDA):** `CONVERGED` is now decided on the true residual, with up to 3 restarts from it.
- **`rbf_kernel_matmul`:** `gamma` is captured in the forward pass, a double backward raises on CUDA, CUDA errors such as out-of-memory are no longer replaced by a dense fallback, and the PyTorch path works in tiles.
- **Atomic updates:** a batch rejected for NaN or infinity by the scikit-learn estimators no longer leaves its first rows in the sketch.
- **`HSKDriftDetector`:** anomalies near the floating-point limit scored 0. They are now scored correctly.
- **Extreme scales:** solvers and norm estimators no longer return zeros or stop early for matrices with entries near 1e-170 or 1e160.
- **Nyström:** the shift is relative to the kernel, so kernels with very small entries keep their eigenvalues.
- **`adaptive_rsvd`** warns when `max_rank` is reached before the target.
- **`recommend_topk`** fills slots it cannot fill with item `-1` and score `-inf`. It used to return excluded items.
- **Native worker pool:** it survives `fork()`, and no longer blocks interpreter exit on Windows (MinGW builds).
- **CUDA errors:** after a caught CUDA error such as out-of-memory, the next healthy call raised the same error again. Sparse updates from host arrays raised it after the data had been added, so a retry counted the data twice.
- **CUDA:** the dense staging buffer is kept per device.

### Removed
- The unused CUDA preview kernels.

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
