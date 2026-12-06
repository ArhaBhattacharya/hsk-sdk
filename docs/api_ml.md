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
* **`row_buckets`**: Optional CountSketch row-folding dimension ($\ge \max(4096, 8 k^2)$ where $k$ = `n_components`) for unbounded multi-batch streaming without knowing total rows in advance.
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

* *CUDA Note:* `HSKPCA(mode="certified", device="cuda")` supports dense centering (materializing the centered matrix on host before GPU upload) and raises `ValueError` for centered sparse matrices (use `device="cpu"` or `HSKTruncatedSVD(device="cuda")`).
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

* **`partial_fit(X, y=None)`**: Accepts `(rows, cols, vals)` tuple, SciPy sparse, or 2-D dense array of shape `(m, n)`.
* **`score_samples(X=None)` / `score_z(X=None)` / `predict(X=None)`**: Always return 1-D NumPy arrays (shape `(1,)` when `X=None` or single batch; use `.item()` for scalar extraction).

---

## 2. PyTorch Adapters (`hsk.ml.torch`)

*Install:* `pip install "hsk-sdk[torch]"` (`torch>=2.1`)

* **`compress_model_energy_budget(module, target_param_ratio, *, include_types=(nn.Linear, nn.Embedding), min_rank=1, oversample=8, power_iters=2, seed=42, inplace=False) -> nn.Module`**: Greedy water-filling low-rank factorization maximizing marginal Frobenius energy per parameter.
* **`init_pissa_adapter(linear_layer, rank, *, oversample=8, power_iters=2, seed=42) -> tuple[nn.Module, dict]`**: Principal Singular Values and Singular Vectors Adaptation ($W_{\text{frozen}} = W - B_0 A_0$).
* **`HSKSparseIterableDataset(csr_stream, V_proj, mean=None, dtype=torch.float32, *, batch_size=None)`**: Multi-worker-safe `IterableDataset` projecting SciPy CSR chunks via $V_{\text{proj}}$ without densifying.
* **`build_warmstart_projection(V, mean=None, freeze=False) -> nn.Linear`**: Constructs a linear layer computing $(x - \mu) V$.
* **`TorchSparseStackActivationSketch(in_features, sketch_size=1024, zeta=4, seed=42, device="cuda", dtype=torch.float64)`**: Pure-PyTorch activation sketch (`index_add_`, autocast disabled) supporting `.update()`, `.unlearn()`, `.merge()`, `.clear()`, and `.gram()`.
* **`eora_quant_repair(W_fp, W_quant, act_sketch, rank=64, damping_ratio=0.1) -> tuple[Tensor, Tensor]`**: Returns `(B, A)` minimizing activation-weighted quantization error. Uses `float32` on CUDA when both `W_fp` and `act_sketch` are `float32` (and on MPS), else `float64`.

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

Hydrates a `StreamingSketch`, `HSKTruncatedSVD`, or `HSKPCA` from raw `HSK1` bytes or a DuckDB connection/relation/result.

* *v0.2.0 Note:* When passing a DuckDB connection with `query=...`, `v0.2.0` executes on a child `.cursor()`; materialize PyArrow tables via `CREATE TABLE t AS SELECT * FROM arrow_tbl` rather than `con.register(...)`.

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