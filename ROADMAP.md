# hsk-sdk Roadmap

Where `hsk-sdk` is heading, in priority order, along with what is deliberately not being built and why.

## Principles

- **Sketches stay compatible.** A change that would make existing saved `HSK1` sketches unreadable or unmergeable requires an explicit opt-in format version bump (`HSK2`), and is avoided otherwise.
- **Exact merge and exact delete are kept.** Turnstile linearity (`merge` and `scale = -1.0` retraction) is a core invariant; any feature that weakens it is rejected.
- **Core stays dependency-light.** Core `hsk-sdk` requires only `numpy>=1.23` and `scipy>=1.9`. Framework adapters (`scikit-learn`, `torch`, `pyarrow`, `jax`) ship under optional extras.
- **Measure before claiming.** Performance claims are gated on precision-matched benchmarks against current code and real incumbents.
- **Honest spectral routing.** Single-pass `StreamingSketch` (`HSK1`) is inflated on noise-dominated or flat-spectrum matrices. For those regimes, certified multi-pass Block Krylov (`rsvd_certified` / `adaptive_rsvd`) is the default route.

---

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

## Next: v0.2.1 (Performance, Mixed Precision & Bugfix Patch)

Strictly backward-compatible patch; zero wire-format changes (88-byte `HSK1` stays frozen) and zero breaking return-signature changes.

### 7. DuckDB connector bugfix & `HSKDriftDetector` hardening
- Fix `hydrate_from_duckdb` so Arrow tables registered via `con.register(...)` on DuckDB `2.0.x` connections are visible directly without requiring `CREATE TABLE` materialization.
- Document `HSKDriftDetector.score_z()` / `predict()` return shapes explicitly and harden empty/all-zero sparse window handling.

### 8. CPU 2D-tiled Nyström & native centered CPU `HSKPCA`
- Replace 1D row-only tiling in `native/nystrom_cpu.hpp` with L2/L3-resident 2D block tiling (`k_tile_r x k_tile_c`) plus OpenMP (Linux/Windows) and `std::thread` (macOS) multi-threading.
- Add a native centered dense/CSR Krylov fast path for `HSKPCA(center=True, device="cpu")` to eliminate Python `LinearOperator` overhead.

### 9. Opt-in FP32 mixed-precision CUDA (Nyström + Krylov) & CUDA 13 wheels
- Add opt-in `compute_dtype="fp32"` (`"fp64"` remains default) to `hsk.nystrom` and `rsvd_certified(..., device="cuda")` to bypass Turing/Ampere FP64 cliffs, keeping core factorizations in FP64 and enforcing a mandatory final true-residual check on PCG exit.
- Eliminate CPU-side `float32 -> float64` widening in CUDA Block Krylov and its pinned ring-buffer slots (`native/hsk_cuda.cuh:2907` currently allocates `sizeof(double)` ring slots), and pipeline the HMT residual pass inside the double-buffered traversal.
- Add dual CUDA 12 + CUDA 13 Linux wheel support with un-suffixed CUDA 13 runtime preloading.

### 10. `eora_quant_repair` 5–10$\times$ GPU speedup & doc-to-code CI gate
- Default `eora_quant_repair` to tall-oriented FP32 GPU randomized SVD (`svd_method="rsvd"`, `power_iters=3`), cache thin QR-SVD whiteners on `TorchSparseStackActivationSketch` across shared activation streams, add optional `check_finite: bool = True` on `.update()`, and fix low-precision CUDA dtype dispatch.
- Enforce an automated zero-token AST doc-to-code auditor (`scripts/check_docs_api.py`) in CI.

---

## Next: v0.3.0 (`HSK2`, General Operators & Geometry-Aware Primitives)

### 11. Opt-in `HSK2` Pure SparseStack (CPU $\leftrightarrow$ CUDA $\leftrightarrow$ DuckDB)
- Ship coupled two-sided Pure SparseStack ($\zeta \in \lbrace 4, 6 \rbrace$, balanced blocks preserving $\mathbb{E}[S^\top S] = I$, bit-identical `SplitMix64` word-slicing) to eliminate rank collapse on extreme-coherence / hub-heavy streams and remove SRHT/FWHT overhead.
- Introduce a 96-byte little-endian `HSK2` binary header while keeping 88-byte `HSK1` 100% backward-compatible, and upgrade `HSKTruncatedSVD` row-folding to multi-hash ($\zeta \ge 4$).

### 12. General matrix-free NLA primitives
- Add matrix-free PSD Nyström (`nystrom_operator_fit`), variance-reduced trace/log-determinant estimation (`hutchpp_trace` / `nystrom_logdet`), and a certified symmetric Block Krylov eigensolver (`reigh_certified`, `which="LA"|"SA"`).
- Add automatic exact-SVD/eigh crossover guards when `rank + oversample >= 0.30 * min(m, n)` on in-memory dense matrices.

### 13. Geometry-aware streaming & ANNS primitives
- **`TallSkinnyStream`:** Exact online turnstile Gram tracking ($8 d^2$ bytes, zero sketching error) for tall-skinny streams ($P \gg d, d \le 2{,}048$).
- **`HSKPCA.orthogonal_rotation()`:** Full energy-sorted orthogonal basis export for progressive-pruning ANNS/HNSW engines.
- **`HSKDriftDetector` sampling-density guard & dense-stream mode.**

### 14. Optional `hsk.ml.jax` (TPU/multi-GPU), plugin registry & distribution
- Optional `hsk.ml.jax` extra (`pip install hsk-sdk[jax]`) with explicit `jax.shard_map` TSQR Block Krylov SVD and ring-`ppermute` 2D-tiled Implicit Nyström + static-shape batched PCG (`Precision.HIGHEST` default).
- Standard `importlib.metadata.entry_points` plugin registry (`hsk.backends`, `hsk.connectors`), macOS Accelerate evaluation, and DuckDB `2.0.x` custom/community extension distribution.

---

## Considered and Rejected

- **Breaking `HSK1` storage layout or hashing.** Invalidates every saved sketch and does not fix random-access costs; coherence improvements belong in opt-in `HSK2`.
- **Frequent Directions noise shrinkage.** Breaks linearity, so exact merge and exact delete would stop working. For noisy spectra, use multi-pass Block Krylov.
- **FP16 / BF16 accumulation in turnstile sketches (`HSK1`/`HSK2`).** Breaks exact deletion via range overflow and catastrophic cancellation under `-val` retractions.
- **Gram-matrix squaring (`eigh((AK)^T (AK))`) in multi-pass finalization.** Squares condition numbers ($\kappa(A)^2$) and destroys trailing singular values; replaced by Streaming TSQR.
- **DuckDB `2.0.x` unstable C API v2.** Patch-locked and unstable; `hsk-sdk` stays on ABI-stable C Extension API v1 (`duckdb_extension.h`).
- **Silent 1-pass routing on noisy batch data.** Defaulting batch `fit(X)` to 1-pass sketching hides tail inflation; batch estimators default to certified Block Krylov while 1-pass sketching is explicit (`partial_fit` / `mode="streaming"`).