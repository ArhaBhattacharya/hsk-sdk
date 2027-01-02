# `hsk-sdk` Documentation & API Reference (`v0.4.0`)

`hsk-sdk` documentation is split by module:

| Guide | Contents |
| :--- | :--- |
| **[Mathematical & Algorithmic Foundations](algorithms.md)** | Hybrid and Pure SparseStack projections, unified `HSK2` storage with read-only `HSK1` compatibility, Block Krylov + Streaming TSQR, implicit-kernel Nyström, and activation-weighted repair. |
| **[Core Python API (`hsk`)](api_core.md)** | `StreamingSketch`, `RollingFactorStream`, certified solvers, Pure SparseStack, `PcgStatus`, threading controls, and `HSK2` serialization. |
| **[Implicit Kernel Nyström & PCG (`hsk.nystrom`)](api_nystrom.md)** | CPU/CUDA kernel products, status-bearing PCG results, `rbf_kernel_matmul`, and Nyström feature workflows. |
| **[ML Adapters & Connectors (`hsk.ml`)](api_ml.md)** | Scikit-learn estimators, PyTorch RBF autograd and model tools, plus streaming Arrow and DuckDB connectors. |
| **[DuckDB `2.0.x` LTS SQL API](api_duckdb.md)** <a id="duckdb-201-stable-c-api-v1-sql-functions"></a> | `hsk_sketch_agg`, Pure SparseStack and dense aggregates, merge functions, and SVD functions using `HSK2`. |
| **[Installation Guide](installation.md)** | Prebuilt Python wheels (`cp311–cp315`), Linux CUDA wheels, DuckDB `2.0.x` LTS binary setup, source builds, and troubleshooting. |

The Python extension is built with `nanobind >= 3.1`. The default serialized format is the 96-byte `HSK2` header. Readers can inspect legacy 88-byte `HSK1` blobs, which are not emitted by current writers.
