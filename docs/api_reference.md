# `hsk-sdk` Documentation & API Reference (`v0.2.0`)

`hsk-sdk` documentation is split by module:

| Guide | Contents |
| :--- | :--- |
| **[Mathematical & Algorithmic Foundations](algorithms.md)** | Two-sided CountSketch + SRHT (`HSK1`), Block Krylov + Streaming TSQR, Randomized Nyström + PCG, and EoRA quantization repair. |
| **[Core Python API (`hsk`)](api_core.md)** | `StreamingSketch`, `RollingFactorStream`, `rsvd_certified`, `adaptive_rsvd`, `HybridSketch`, `recommend_topk`, `HSK1` serialization, and RNG/norm utilities. |
| **[Implicit Kernel Nyström & PCG (`hsk.nystrom`)](api_nystrom.md)** | `implicit_nystrom_fit`, `nystrom_pcg_solve`, `nystrom_pcg_solve_batched`, `implicit_kernel_matmul`, and `implicit_kernel_predict`. |
| **[ML Adapters & Connectors (`hsk.ml`)](api_ml.md)** | `hsk.ml.sklearn` (`HSKTruncatedSVD`, `HSKPCA`, `hsk_preconditioner`, `HSKDriftDetector`), `hsk.ml.torch`, and `hsk.ml.connectors` (DuckDB, Arrow/Polars). |
| **[DuckDB `2.0.x` LTS SQL API](api_duckdb.md)** <a id="duckdb-201-stable-c-api-v1-sql-functions"></a> | Stable C Extension API v1 SQL functions: `hsk_sketch_agg`, `hsk_sketch_merge`, `hsk_sketch_merge_agg`, `hsk_sketch_svd_list`, and `hsk_sketch_svd`. |
| **[Installation Guide](installation.md)** | Prebuilt Python wheels (`cp311–cp315`), Linux CUDA wheels, DuckDB `2.0.x` LTS binary setup, source builds, and troubleshooting. |
