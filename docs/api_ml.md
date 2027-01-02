# ML Ecosystem Adapters & Connectors (`hsk.ml`)

Submodules in `hsk.ml` are lazy-loaded via PEP 562 `__getattr__`, keeping core `hsk` dependencies strictly `numpy` and `scipy`.

---

## 1. scikit-learn & SciPy (`hsk.ml.sklearn`)

*Install:* `pip install "hsk-sdk[sklearn]"` (`scikit-learn>=1.2`)

### `HSKTruncatedSVD`

```python
HSKTruncatedSVD(
    n_components=32,
    *,
    mode="certified",
    oversample=10,
    power_iters=2,
    row_buckets=None,
    seed=0xC0FFEE,
    device="cpu",
    core_factor=4.0,
    c_factor=8.0,
    n_rows=None,
)
```

Drop-in `TruncatedSVD` estimator.

* `mode="certified"`: Batch Block Krylov SVD (`rsvd_certified`).
* `mode="streaming"`: Backed by `StreamingSketch`, supporting `.partial_fit(X, row_ids=None)`, `.unlearn(X, row_ids=None)`, and `.merge(other)`.
* **Row IDs** (also for `HSKPCA`):
  * Default IDs continue after the highest ID used so far. `unlearn` never frees them for reuse, so new rows cannot land on live ones. To reuse a freed ID, pass it in `row_ids`.
  * `unlearn` raises `ValueError` for rows the estimator does not hold. `row_ids` may be omitted only while the estimator holds a single batch that was itself added without `row_ids`.
  * `merge` raises `ValueError` if both estimators hold the same row ID, so give each worker its own `row_ids`. `HSKTruncatedSVD` warns instead when it does not know the IDs: for an estimator built from a sketch, one pickled by v0.3.0, or one that folded about a million scattered IDs.
  * An `HSKTruncatedSVD` pickled by v0.3.0 needs explicit `row_ids` from then on. If it uses `row_buckets`, it also refuses `unlearn`, because v0.3.0 could store dense rows in the wrong buckets. Refit it instead.
* **`row_buckets`**: Optional CountSketch row-folding dimension ($\ge \max(4096, 8 k^2)$ where $k$ = `n_components`) for unbounded multi-batch streaming without knowing total rows in advance. `None` leaves row folding disabled.
* Estimator parameter validation is lazy to preserve `sklearn.base.clone()` behavior. Validation and stream initialization occur in `fit()` or `partial_fit()`.
* **Fitted attributes:**
  * **`.components_`** : *ndarray of shape (k, n)* — Top-$k$ right singular vectors $V^\top$ (where $k$ is at most `n_components`).
  * **`.singular_values_`** : *ndarray of shape (k,)* — Singular values of the training data.
  * **`.explained_variance_`** : *ndarray of shape (k,)* — Variance explained by each component.
  * **`.explained_variance_ratio_`** : *ndarray of shape (k,)* — Fraction of total variance explained by each component.
  * Also `.n_features_in_`, `.n_samples_seen_`, and `.sketch_` (in streaming mode).

### `HSKPCA`

```python
HSKPCA(
    n_components=32,
    *,
    center=True,
    user_bias=False,
    item_bias=False,
    mode="certified",
    oversample=10,
    power_iters=2,
    seed=0xC0FFEE,
    device="cpu",
    core_factor=4.0,
    c_factor=8.0,
    n_rows=None,
)
```

Certified and streaming PCA with $O(m+n)$ implicit rank-1 mean centering and optional rank-2 collaborative-filtering bias probing (`user_bias`, `item_bias`).

* Centered sketch updates are deferred while `mean_`, `user_bias_`, and `item_bias_` are maintained immediately. `mode="certified", center=True` uses native centered CPU and dense/sparse CUDA solver paths. `user_bias=True` is CPU-only.
* **Fitted attributes:**
  * **`.components_`** : *ndarray of shape (k, n)* — Principal axes $V^\top$.
  * **`.singular_values_`** : *ndarray of shape (k,)* — Singular values corresponding to each component.
  * **`.explained_variance_`** : *ndarray of shape (k,)* — Variance explained per component ($S^2 / \max(1, n_{\text{active}} - 1)$).
  * **`.explained_variance_ratio_`** : *ndarray of shape (k,)* — Share of explained variance among the retained $k$ components (`explained_variance_ / explained_variance_.sum()`).
  * **`.mean_`** : *ndarray of shape (n,)* — Per-feature centering offset (`mu + item_bias_`; zeros when `center=False` and `item_bias=False`).
  * Also `.user_bias_` (shape `(m,)`), `.item_bias_` (shape `(n,)`), `.n_features_in_`, `.n_samples_seen_`, and `.raw_sketch_` / `.sketch_` (in streaming mode).

### `hsk_preconditioner(V, S, lam) -> LinearOperator`

Returns an SPD `scipy.sparse.linalg.LinearOperator` implementing $P^{-1} = (\sigma_k^2 + \lambda) V(\Sigma^2 + \lambda I)^{-1} V^\top + (I - V V^\top)$ for preconditioning `scipy.sparse.linalg.cg` on ridge regression.

### `HSKDriftDetector`

```python
HSKDriftDetector(
    m,
    n,
    rank=16,
    window=32,
    z_threshold=3.0,
    *,
    oversample=10,
    core_factor=4.0,
    c_factor=8.0,
    seed=0xC0FFEE,
    score_rank=None,
    refresh_every=1,
    rebuild_every=0,
    min_history=3,
    device="cpu",
)
```

Streaming spectral subspace drift detector wrapping `RollingFactorStream`.

Parameter checking and `RollingFactorStream` creation occur on the first `partial_fit()`. Calling scoring methods before fitting raises scikit-learn `NotFittedError`. `score_z()` and `predict()` return one-dimensional NumPy arrays, including shape `(1,)` for one batch. Use `.item()` when a scalar is needed. Empty and zero-valued sparse windows are handled safely. A score that overflows raises `FloatingPointError` rather than reading as normal. The detector has no `observe()` method.

* **`partial_fit(X, y=None)`**: Accepts `(rows, cols, vals)` tuple, SciPy sparse, or 2-D dense array of shape `(m, n)`.
* **`score_samples(X=None)` / `score_z(X=None)` / `predict(X=None)`**: Always return 1-D NumPy arrays (shape `(1,)` when `X=None` or single batch; use `.item()` for scalar extraction).

---

## 2. PyTorch Adapters (`hsk.ml.torch`)

*Install:* `pip install "hsk-sdk[torch]"` (`torch>=2.1`)

* **`compress_model_energy_budget(module, target_param_ratio, *, include_types=(nn.Linear, nn.Embedding), min_rank=1, oversample=8, power_iters=2, seed=42, inplace=False) -> nn.Module`**: Greedy water-filling low-rank factorization maximizing marginal Frobenius energy per parameter.
* **`init_pissa_adapter(linear_layer, rank, *, oversample=8, power_iters=2, seed=42) -> tuple[nn.Module, dict]`**: Principal Singular Values and Singular Vectors Adaptation ($W_{\text{frozen}} = W - B_0 A_0$).
* **`HSKSparseIterableDataset(csr_stream, V_proj, mean=None, dtype=torch.float32, *, batch_size=None)`**: Multi-worker-safe `IterableDataset` projecting SciPy CSR chunks via $V_{\text{proj}}$ without densifying.
* **`build_warmstart_projection(V, mean=None, freeze=False) -> nn.Linear`**: Constructs a linear layer computing $(x - \mu) V$.
* **`rbf_kernel_matmul(X_A, Omega, X_B=None, *, gamma=0.05, k_tile=1024)`**: Differentiable CPU/CUDA RBF kernel product with PyTorch autograd. CUDA tensors use `hsk_cuda`, which supports first-order gradients only: a double backward raises `RuntimeError`, and kernel errors, including out-of-memory, reach the caller. CPU tensors, and CUDA tensors when `hsk_cuda` is not installed, use plain PyTorch in tiles of at most `k_tile` by `k_tile` (`k_tile` must be at least 1).
* **`spd_solve`** and **`rbf_kernel_solve`**: Differentiable linear solves, described below.
* **`TorchSparseStackActivationSketch(in_features, sketch_size=1024, zeta=4, seed=42, device="cuda", dtype=torch.float64)`**: Supports `.update(x, scale=1.0, token_offset=None, check_finite=True)`, `.unlearn(x, token_offset=...)`, `.merge()`, `.clear()`, `.gram()`, `.state_dict()`, and `.load_state_dict()`. Its `_version` advances on mutation, `.get_whitener()` provides a cached thin whitener, and the default FP64 accumulator supports safer cancellation.
  * **Token IDs:** row `i` of a batch gets the global ID `token_offset + i`, and its hashes depend only on that ID and the seed. The sketch therefore does not depend on batch size or device. By default the offset continues after the highest ID used so far.
  * `unlearn` (and `update` with a negative `scale`) needs the `token_offset` the tokens were added with. Adding an ID twice, removing one that is not held, and merging sketches that share an ID raise `ValueError`, so give each worker its own range.
  * State carries `HASH_VERSION = 2`. Sketches saved by v0.3.0 used different hashes and are rejected; rebuild them from the activations.
* **`eora_quant_repair(W_fp, W_quant, act_sketch, rank=64, damping_ratio=0.1, *, svd_method="rsvd", oversample=16, power_iters=3, compute_dtype="auto", seed=42)`**: Returns `(B, A)`. Exact SVD is selected only when requested or when the target rank reaches the implementation's `0.30 * min(m, n)` crossover. `compute_dtype` selects automatic, FP32, or FP64 work precision.
* `HSKSparseIterableDataset(..., batch_size=None)` yields a full projected chunk tensor. When `batch_size` is set, row indices are sharded across workers. Projection uses FP32.

The Qwen2.5 32B/72B RHT plus 4-bit EoRA calibration recipe uses `s=1024`, `abits=4`, and `g=64`. The measured WT-2 perplexities were 5.1705 and 8.3515, and GSM8K TF-Acc (200) was 84.55% and 80.49%, respectively. Evaluation used simulated BF16.

### `spd_solve` and `rbf_kernel_solve`

```python
hsk.ml.spd_solve(
    A, b, *, mu=0.0, params=(), x0=None, Z=None, factors=None, rank=64, oversample=16,
    tol=None, max_iters=1000, seed=42, on_failure="raise", return_info=False,
)
hsk.ml.rbf_kernel_solve(
    X, b, mu, *, gamma=0.05, x0=None, Z=None, factors=None, rank=64, oversample=16,
    tol=None, max_iters=1000, k_tile=1024, seed=42, on_failure="raise", return_info=False,
)
```

`spd_solve` solves `(A + mu I) x = b`, and `rbf_kernel_solve` solves `(K + mu I) x = b` with `K_ij = exp(-gamma ||X_i - X_j||^2)`, by Nystrom-preconditioned CG. `b` has shape `(n,)` or `(n, num_rhs)`. Both support first-order PyTorch gradients.

```python
# A is a tensor, or a callable that multiplies by a symmetric operator.
def operator(V, F, d):
    return F @ (F.mT @ V) + d[:, None] * V

x = hsk.ml.spd_solve(operator, b, mu=mu, params=(F, d))
x.square().sum().backward()          # gradients of b, mu, F and d

x = hsk.ml.rbf_kernel_solve(X, y, mu, gamma=gamma)  # gradients of X, y, mu and gamma
```

* **Gradients** come from one more solve, `(A + mu I) y = grad`, not from differentiating the CG iterations. It reuses the preconditioner of the forward solve and must meet the same `tol`. The sketch only speeds up both solves. It adds no bias to `x` or to the gradients, unlike using the Nystrom approximation in place of `A`. A double backward raises `RuntimeError`.
* **Accuracy:** a solve succeeds only if the residual recomputed from the operator, relative to the right-hand side, is at most `tol`: by default `1e-10` in `float64` and `1e-5` in `float32`. The error of `x` can be larger by the condition number of `A + mu I`. Use `float64` and a smaller `tol` for `gradcheck`.
* **Failure:** if a solve stops short of `tol`, `SpdSolveError` is raised, from `backward()` too. Its `info` holds the status, iterations, and residual. `on_failure="warn"` warns and returns the best result instead.
* **Input matrix:** `A + mu I` must be symmetric positive definite. An asymmetric or non-finite `A` raises `ValueError`, and so does an indefinite one when the preconditioner's projection shows it. An indefinite matrix that escapes that test either fails in CG or still gives a solution with a residual within `tol`. For a dense `A`, the gradient is symmetric.
* **Callable `A`:** called as `A(V, *params)` with `V` of shape `(n, k)`. Tensors that need gradients must be passed through `params`; one used through a closure raises `ValueError` rather than losing its gradient.
* **Devices:** `rbf_kernel_solve` uses the native CPU engine, or `hsk_cuda` for CUDA tensors, and never stores `K`. It always works in `float64` and converts `float32` inputs and results. `spd_solve` runs in PyTorch on the device and in the dtype of `b`.
* **Speed:** `rank` is the preconditioner rank, and 0 turns it off. `x0` and `Z` start the solve as in `hsk.nystrom_pcg_solve`; `Z` also starts the backward solve. `factors=info.factors` reuses the preconditioner of an earlier call.
* With `return_info=True` the result is `(x, SpdSolveInfo)`, with fields `status`, `iters`, `rel_residual`, `col_status`, `col_iters`, `col_rel_residual`, and `factors`.

---

## 3. Arrow / Polars & DuckDB Connectors (`hsk.ml.connectors`)

*Install:* `pip install "hsk-sdk[arrow]"` (`pyarrow>=14.0`)

### `hydrate_from_duckdb`

```python
hydrate_from_duckdb(
    con_or_blob,
    estimator_or_cls=None,
    *,
    query=None,
    params=(),
    col=0,
    mode="streaming",
    **estimator_kwargs,
)
```

Hydrates a `StreamingSketch`, `HSKTruncatedSVD`, or `HSKPCA` from `HSK2` bytes or a DuckDB connection/relation/result. The native reader also accepts legacy `HSK1` bytes.

When passed a DuckDB connection and `query=...`, the connector executes through the connection directly. Registered Arrow views created with `con.register(...)` remain visible to that query.

### `update_from_arrow`

```python
update_from_arrow(
    sketch,
    arrow_batch_or_csr,
    *,
    row_col="row",
    col_col="col",
    val_col="val",
    scale=1.0,
)
```

Zero-copy COO ingestion from PyArrow `RecordBatch`/`Table`, Polars `DataFrame`, Arrow PyCapsule (`__arrow_c_stream__`/`__arrow_c_array__`), or SciPy CSR. Raises `ValueError` if any Arrow column contains nulls.

`pa.RecordBatchReader` and objects exposing `__arrow_c_stream__` are consumed batch by batch. The connector does not call `.read_all()` on streaming readers.
