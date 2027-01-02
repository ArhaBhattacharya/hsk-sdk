# hsk-sdk Roadmap

Where `hsk-sdk` is heading, in priority order, along with what is deliberately not being built and why.

## Principles

- **Sketches stay compatible.** The unified 96-byte `HSK2` format shipped in v0.3.0. Readers retain automatic read-only compatibility for 88-byte `HSK1` sketches.
- **Exact merge and exact delete are kept.** Turnstile linearity (`merge` and `scale = -1.0` retraction) is a core invariant; any feature that weakens it is rejected.
- **Core stays dependency-light.** Core `hsk-sdk` requires only `numpy>=1.23` and `scipy>=1.9`. Framework adapters (`scikit-learn`, `torch`, `pyarrow`, `jax`) ship under optional extras.
- **Measure before claiming.** Performance claims are gated on precision-matched benchmarks against current code and real incumbents.
- **Honest spectral routing.** Single-pass `StreamingSketch` is inflated on noise-dominated or flat-spectrum matrices. For those regimes, certified multi-pass Block Krylov (`rsvd_certified` / `adaptive_rsvd`) is the default route.

---

## Shipped in v0.4.0

- **Recycled PCG:** `x0` and a recycled basis `Z` for sequences of related systems, accepted only if they lower the true residual.
- **Differentiable solves:** `hsk.ml.spd_solve` and `hsk.ml.rbf_kernel_solve`, with gradients from an adjoint solve that reuses the preconditioner and the residual test.
- **Warm-started certified SVD:** `rsvd_certified(V_init=...)`, with fresh random columns and certificate probes independent of the starting basis.
- **Property and gradient tests** across the native, NumPy, and CUDA backends. See [CHANGELOG.md](CHANGELOG.md).

## Shipped in v0.3.1

- Bugfix release: certificate probes independent of the test matrix for every seed, row and token IDs tracked across `merge` and `unlearn`, PCG convergence decided on the true residual, and atomic rejection of non-finite input. See [CHANGELOG.md](CHANGELOG.md).

## Shipped in v0.3.0

- Unified 96-byte `HSK2` serialization across CPU, CUDA, and DuckDB, with automatic read-only `HSK1` compatibility and cross-family merge rejection. Pure SparseStack is available across backends with `zeta` values 4 or 6.
- Migrated native Python bindings to `nanobind >= 3.1`, with event-synchronized zero-copy DLPack exchange.
- Added an internal `std::thread` pool, 2D-tiled CPU Nyström, PCG status reporting through `PcgStatus`, and native centered CPU `HSKPCA`.
- Added three-way CUDA implicit-kernel dispatch, register-fused RBF products, opt-in FP32 compute, and differentiable RBF VJP support through `hsk.ml.rbf_kernel_matmul`.
- Added sparse CUDA Block Krylov and `HSKPCA`, DuckDB `hsk_sketch_dense_agg` and configurable `hsk_sketch_sparsestack_agg`, a shared operator cache, and portable `manylinux_2_28` static DuckDB extensions.
- Added Windows `clang-cl` SIMD wheels, fast RSVD `eora_quant_repair`, clone-safe sklearn estimators, and the `scripts/check_docs_api.py` documentation gate.

## Shipped in v0.2.0 (Apache 2.0)

### 1. Open-source licensing, PyPI publishing & expanded platform matrix
- Adopted the **Apache License 2.0** with `CITATION.cff` metadata and PyPI Trusted Publishing.
- Expanded wheel matrix to CPython `3.11–3.15` (dropping EOL `3.9`/`3.10`) across Linux (`x86_64` & `aarch64`), Windows (`x64` & `arm64`), and macOS (`arm64`), with automated cross-OS and Python $\leftrightarrow$ DuckDB `HSK1` round-trip verification.

### 2. Zero-copy dense, block & typed-index ingestion
- **Zero-copy C/Fortran `float32`/`float64` dense & CSR paths:** Eliminated intermediate `float64` and transpose copies in `update_dense`, `update_csr`, and `rsvd_certified`.
- **Dense block streaming:** Added `update_dense_block(D, row_offset=0, col_offset=0, scale=1.0)` with atomic bounds/finiteness validation and exact block deletion.
- **Zero-copy `int32` COO & C++ header parity:** Added `int32`/`float32` `update_coo` overloads and mirrored `update_csr`, `update_coo`, and `update_dense_block` onto header-only `hsk::StreamingLowRank`.

### 3. Matrix-free Block Krylov SVD, Streaming TSQR & ergonomics
- **Matrix-free & out-of-core solvers:** Extended `rsvd_certified` and `adaptive_rsvd` to accept `scipy.sparse.linalg.LinearOperator`, `(matvec, rmatvec)` callables, and re-readable chunk iterators via Randomized Block Krylov (`method="krylov"`), single-pass fused $A^\top A$ row-block passes, and condition-safe Streaming TSQR.
- **`adaptive_rsvd(..., rigorous=True)` parity:** Skips redundant spectral-norm passes on each rank trial (matching C++ `hsk::adaptive_rsvd`).
- **Arity-preserving `NamedTuple` returns & diagnostics:** Added `CertifiedSVDResult`, `AdaptiveSVDResult`, and pickle-safe `SketchSVDResult` carrying `SketchDiagnostics` (`residual_frob`, `cond_psi_q`, `effective_rcond`, `effective_rank`), plus `pickle`/`joblib` support and `recommend_topk`.

### 4. CPU & CUDA Implicit Kernel Nyström + Batched PCG
- Added cache-tiled CPU (`native/nystrom_cpu.hpp`) and FP64 CUDA (`native/hsk_cuda.cuh`) Implicit Kernel Nyström (`RBF`, `Linear`, `Cosine`), single- and multi-RHS `nystrom_pcg_solve_batched`, and subspace-strict `implicit_kernel_predict` under a unified `device="cpu"|"cuda"` API (`hsk.nystrom`).
- Promoted `native/hsk_cuda.cuh` with `GpuStreamingSketch` parity (`update_csr`, `update_dense_block`, `.merge()`, `.merge_bytes()`), DLPack bindings, and `std::runtime_error` exception safety.

### 5. Optional `hsk.ml` ecosystem (`[sklearn]`, `[torch]`, `[arrow]`, `[ml]`)
- **`hsk.ml.sklearn`:** `HSKTruncatedSVD` (certified `fit` default, row-folded `partial_fit`, `.unlearn()`, `.merge()`), `HSKPCA` (implicit $O(m+n)$ mean/bias centering), `hsk_preconditioner`, and `HSKDriftDetector`.
- **`hsk.ml.torch`:** Pure-PyTorch `TorchSparseStackActivationSketch`, trace-damped `eora_quant_repair`, `init_pissa_adapter`, `compress_model_energy_budget`, and `HSKSparseIterableDataset`.
- **`hsk.ml.connectors`:** `hydrate_from_duckdb` and zero-copy `update_from_arrow`.

### 6. DuckDB `2.0.x` LTS via Stable C Extension API v1
- Migrated off EOL DuckDB `v1.1.2` C++ internals to standalone **DuckDB `2.0.x` LTS Stable C Extension API v1** (`duckdb_extension.h`), eliminating static multi-megabyte DuckDB builds.
- Added the 10-argument `hsk_sketch_agg(..., oversample, core_factor, c_factor)` overload and `hsk_sketch_svd_list(sk, k)` for `UNNEST(...)` over non-constant table columns.

---

## Shipped in v0.1.1

- Zero-copy `update_csr(A, scale=1.0)` with atomic pre-mutation validation, exact block deletion, and software prefetching (`HSK_PREFETCH_W`).
- DuckDB `hsk_sketch_svd` rank clamping parity and initial cross-platform Python/DuckDB release wheels.

---

## Next: v0.4.1 / v0.5.0

- `TallSkinnyStream`.
- General matrix-free operators (`hsk_operator_v1`).
- Unify backend capability reporting and routing policy.
- Drive workspace and tile sizing from memory budgets.
- Simplify the batch versus streaming sklearn estimator lifecycle.
- Optional `hsk.ml.jax`.

---

## Considered and Rejected

- **Breaking `HSK1` storage layout or hashing.** Invalidates every saved sketch and does not fix random-access costs; coherence improvements belong in opt-in `HSK2`.
- **Frequent Directions noise shrinkage.** Breaks linearity, so exact merge and exact delete would stop working. For noisy spectra, use multi-pass Block Krylov.
- **FP16 / BF16 accumulation in turnstile sketches (`HSK1`/`HSK2`).** Breaks exact deletion via range overflow and catastrophic cancellation under `-val` retractions.
- **Gram-matrix squaring (`eigh((AK)^T (AK))`) in multi-pass finalization.** Squares condition numbers ($\kappa(A)^2$) and destroys trailing singular values; replaced by Streaming TSQR.
- **DuckDB `2.0.x` unstable C API v2.** Patch-locked and unstable; `hsk-sdk` stays on ABI-stable C Extension API v1 (`duckdb_extension.h`).
- **Silent 1-pass routing on noisy batch data.** Defaulting batch `fit(X)` to 1-pass sketching hides tail inflation; batch estimators default to certified Block Krylov while 1-pass sketching is explicit (`partial_fit` / `mode="streaming"`).
