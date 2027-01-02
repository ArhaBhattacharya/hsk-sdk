# Core API Reference (`hsk`)

All symbols below are exported at top-level `hsk` (`import hsk`). `hsk.BACKEND` is `"native"` when the compiled C++17/Eigen module (`hsk_native`) is loaded, or `"numpy"` for the pure-NumPy fallback (force via `HSK_BACKEND=numpy|native`). Current writers use the 96-byte `HSK2` format. The native reader also accepts and inspects 88-byte `HSK1` data.

---

## `hsk.StreamingSketch`

```python
class hsk.StreamingSketch(
    m,
    n,
    rank,
    oversample=10,
    core_factor=4.0,
    c_factor=8.0,
    seed=0xC0FFEE,
    *,
    yt=None,
    w=None,
    device="cpu",
    sketch_family="hybrid",
    zeta_omega=4,
    zeta_psi=4,
)
```

Single-pass, turnstile (insert/delete), mergeable low-rank matrix sketch.

### Parameters

* **m, n** : *int* â€” Matrix dimensions ($1 \le m, n \le 2^{31}-1$).
* **rank** : *int* â€” Target rank ($\ge 1$).
* **oversample** : *int, default=10* â€” Range oversampling parameter; $l = \min(\text{rank} + \text{oversample}, m, n)$.
* **core_factor** : *float, default=4.0* â€” Core oversampling multiplier in $[1.0, 16.0]$; $s = \min(m, \max(l, \lceil \gamma_{\mathrm{core}} \cdot l \rceil))$ where $\gamma_{\mathrm{core}}$ = `core_factor`.
* **c_factor** : *float, default=8.0* â€” CountSketch bucket width factor in $[2.0, 64.0]$. Raise on coherent/hub-dominated matrices.
* **seed** : *int, default=0xC0FFEE* â€” 64-bit unsigned RNG seed ($0 \le \text{seed} \lt 2^{64}$).
* **sketch_family** : *{"hybrid", "sparsestack"}, default="hybrid"* — Select the hybrid CountSketch/SRHT or Pure SparseStack family.
* **zeta_omega, zeta_psi** : *int, default=4* — Pure SparseStack projection sparsities, each set to 4 or 6.
* **yt, w** : *ndarray or np.memmap, optional* â€” Pre-allocated writeable Fortran-ordered `float64` arrays of shape `(l, m)` and `(s, n)` for zero-copy external/disk-backed state (`device="cpu"` only). Must pass both or neither.
* **device** : *{"cpu", "cuda"}, default="cpu"* â€” Execution device. `"cuda"` requires `hsk_cuda` and raises `RuntimeError` if unavailable.

### Attributes

* **p** : *SketchParams* â€” Parameters `(m, n, rank, oversample, core_factor, c_factor, seed, l, s, state_bytes)`.
* **yt** : *ndarray of shape (l, m)* â€” Read-only view (or host download on CUDA) of $Y^\top = (A\Omega)^\top$.
* **w** : *ndarray of shape (s, n)* â€” Read-only view (or host download on CUDA) of $W = \Psi A$.
* **blob_size** : *int* â€” Serialized `HSK2` byte length (`96 + 8*(l*m + s*n)`).
* **last_diagnostics** : *SketchDiagnostics or None* â€” Diagnostics from the most recent `finalize()` call (cleared on mutation).
* **rng** : *str* — Generator behind the test matrices: `"pcg64"` for hybrid sketches on the NumPy backend, otherwise `"splitmix64"`. `yt` and `w` only mean something together with the test matrices that made them, so state can only move between sketches with the same `rng`. `sketch_family="sparsestack"` is always `"splitmix64"` and portable between backends.

### Methods

| Method | Signature | Description |
| :--- | :--- | :--- |
| `update_coo` | `(I, J, V, scale=1.0)` | Add `scale * V[k]` at `(I[k], J[k])`. Zero-copy for C-contiguous `int32`/`int64` indices and `float32`/`float64` values. Atomic validation before mutation. `scale=-1.0` deletes entries. |
| `update_csr` | `(A, scale=1.0)` | Ingest a SciPy CSR matrix/array of shape `(m, n)`. Zero-copy when dtypes match. |
| `update_dense` | `(D, scale=1.0)` | Ingest a full `(m, n)` dense array (`float32`/`float64`, C or Fortran order) through contiguous buffer views without a conversion copy. |
| `update_dense_block` | `(D, row_offset=0, col_offset=0, scale=1.0)` | Ingest a 2-D dense sub-block at `(row_offset, col_offset)`. No intermediate transpose. |
| `merge` | `(other)` | Add `other` into `self` in-place. All sketch parameters, the family and the `rng` must match, and the sum must be finite. Otherwise it raises and `self` is unchanged. |
| `set_state` | `(yt, w, *, rng=None)` | Validate shapes `(l, m)` and `(s, n)` and finiteness, replace internal `yt` and `w` state, and clear `last_diagnostics` (on `device="cuda"`, packs via `HSK2` and requires the native CPU backend). Arrays cannot carry their `rng`, so pass the source sketch's `rng` to have it checked. |
| `clear` | `()` | Zero out `yt` and `w`. |
| `memory_bytes` | `() -> int` | Return in-RAM sketch state size in bytes (`8 * (l * m + s * n)`). |
| `finalize` | `(k, *, rcond=None) -> SketchSVDResult` | Compute approximate top-$k$ SVD. `k` is clamped to `min(rank, l)`. Returns `SketchSVDResult(U, S, V, diagnostics=...)` where **`V` has shape `(n, k)`** (not $V^\top$). Raises `ValueError` if the state is not finite. |
| `to_bytes` | `() -> bytes` | Serialize to a 96-byte-header `HSK2` blob (native/CUDA only). |
| `write_into` | `(buf) -> int` | Write an `HSK2` blob into a writable buffer; the buffer must expose contiguous memory. |
| `load_bytes` | `(data)` | Verify checksum and finiteness, then replace state from `HSK2` or legacy `HSK1` data. |
| `merge_bytes` | `(data)` | Verify checksum and finiteness, then merge a compatible `HSK2` or legacy `HSK1` blob. |
| `from_bytes` | `(data)` *(classmethod)* | Deserialize `HSK2` or legacy `HSK1` into a new `StreamingSketch`. |
| `inspect_bytes` | `(data) -> dict` *(staticmethod)* | Inspect an `HSK2` or `HSK1` header without checking its payload checksum (native CPU only). |
| `create_memmap` | `(path, m, n, rank, oversample=10, core_factor=4.0, c_factor=8.0, seed=0xC0FFEE, *, overwrite=False)` *(classmethod)* | Create disk-backed `<path>.yt.f64`, `<path>.w.f64`, and a companion metadata file, which also records the `rng`. |
| `open_memmap` | `(path, mode="r+", *, rng=None)` *(classmethod)* | Re-attach to memmap files (`"r+"` persists, `"c"` is copy-on-write). A hybrid sketch only opens under the backend that made it; anything else raises `ValueError`. Hybrid files written before v0.3.1 do not record their `rng`, so pass `rng="pcg64"` if the NumPy backend made them or `rng="splitmix64"` if the native backend did. |
| `flush` | `()` | Flush attached `np.memmap` backing files (`yt`, `w`) to disk. |
| `close` | `()` | Flush attached memmap backing files (`flush()`); also called automatically on exit when used as a `with` context manager. |

### Raises

* `ValueError` â€” Invalid dimensions, non-finite values, mismatched parameters/families, or malformed header.
* `IndexError` â€” Out-of-bounds COO/CSR indices or sub-block offsets (state remains unmutated).
* `RuntimeError` â€” Payload checksum mismatch or missing `hsk_cuda` when `device="cuda"`.

### Pure SparseStack

Use `sketch_family="sparsestack"` with `zeta_omega` and `zeta_psi` each set to 4 or 6. Blocks are balanced across output buckets and generated by deterministic `SplitMix64` word slicing. The hybrid family remains available with `sketch_family="hybrid"` and its `c_factor` parameter. SparseStack serializes in the same `HSK2` format. Cross-family merges raise `ValueError`.

`HEADER_BYTES` is 96 and `HEADER_BYTES_V1` is 88. `PcgStatus` is also exported at top level and defines `CONVERGED`, `MAX_ITERS`, `ZERO_RHS`, and `BREAKDOWN`.
* `NotImplementedError` â€” Calling `to_bytes`/`from_bytes` on the pure-NumPy fallback.

---

## `hsk.rsvd_certified`

```python
hsk.rsvd_certified(
    A,
    rank,
    oversample=10,
    power_iters=2,
    c_factor=8.0,
    seed=42,
    *,
    method="krylov",
    test_matrix="gaussian",
    init_sketch=None,
    shape=None,
    compute_u=True,
    device="cpu",
    col_mean=None,
    V_init=None,
) -> CertifiedSVDResult
```

Certified multi-pass randomized SVD via Block Krylov (or subspace iteration) with Streaming TSQR finalization.

### Parameters

* **A** : *ndarray, scipy.sparse matrix/array, LinearOperator, callable pair, or re-readable chunk iterable*
  * **Dense / CSR:** Zero-copy `float32`/`float64` ingestion. On CPU, falls back to exact thin SVD if `rank + oversample >= min(m, n)`.
  * **Callable pair:** `(matvec, rmatvec)` where each callable accepts a vector and returns the corresponding product; requires `shape=(m, n)`.
  * **Chunk iterable:** Re-readable iterable (not a single-shot generator) yielding 2-D dense/sparse row blocks or `(rows, cols, vals)` COO tuples. Every pass must return the same data; a pass with a different number of rows (or COO entries) raises `ValueError`.
  * *Note:* `device="cuda"` supports dense, CSR, or row-block chunk iterables via a 2-slot pinned ring buffer.
* **rank** : *int* â€” Target rank ($\ge 1$).
* **oversample** : *int, default=10* â€” Oversampling count ($\ge 0$).
* **power_iters** : *int, default=2* â€” Number of Krylov/subspace steps $q \ge 0$.
* **c_factor** : *float, default=8.0* â€” CountSketch width factor (used only when `test_matrix="hsk"`).
* **seed** : *int, default=42* â€” 64-bit RNG seed. The certificate draws its probes from a mixed copy of the seed, so they are independent of the test matrix for every seed.
* **method** : *{"krylov", "subspace"}, default="krylov"* â€” Block Krylov stacks all $q$ blocks; `"subspace"` keeps only the final block.
* **test_matrix** : *{"gaussian", "rademacher", "hsk"}, default="gaussian"* â€” Initial test matrix distribution.
* **init_sketch** : *StreamingSketch, optional* â€” Warm-start right singular subspace from an existing sketch.
* **V_init** : *array_like of shape (n, r), optional* - Right basis to start from, such as the `V` of an earlier solve on a similar matrix. Cannot be combined with `init_sketch`. See the note below.
* **shape** : *tuple of (int, int), optional* â€” Required for callable pairs and COO chunk iterables.
* **compute_u** : *bool, default=True* â€” If `False`, skips the final $A V$ pass and returns `U=None` (recommended when only right singular vectors $V$ are needed).
* **device** : *{"cpu", "cuda"}, default="cpu"* â€” Compute device.

### Returns

* **res** : *CertifiedSVDResult(U, S, V, certified_err)*
  * **U** : *ndarray of shape (m, k) or None* â€” Left singular vectors (or `None` if `compute_u=False`).
  * **S** : *ndarray of shape (k,)* â€” Descending singular values.
  * **V** : *ndarray of shape (n, k)* â€” Right singular vectors ($A \approx U \mathrm{diag}(S) V^\top$).
  * **certified_err** : *float* â€” HMT probabilistic upper bound on $\Vert{}(I - U U^\top) A\Vert{}_2$ (or $\Vert{}A(I - V V^\top)\Vert{}_2$ when `compute_u=False`).

### Warm start

```python
res = hsk.rsvd_certified(A0, 32)
res = hsk.rsvd_certified(A1, 32, power_iters=0, V_init=res.V)  # A1 is close to A0
```

The gain is in `power_iters`: from a good `V_init`, a smaller value reaches the accuracy of a cold solve with a larger one. With the same `power_iters` the cost is the same.

* `V_init` is not trusted. Its leading `rank` columns, made orthonormal, share the block with `max(oversample, 4)` fresh random columns, so a stale, zero, or rank-deficient basis cannot confine the search. A bad basis can still cost some accuracy compared with a cold solve, because the block then has fewer random columns than a cold one.
* `certified_err` remains a bound on the error. A hash of `V_init` is mixed into the seeds of the random columns and of the certificate probes, so a `V_init` built from the solver's own random numbers does not line up with either.

---

## `hsk.adaptive_rsvd`

```python
hsk.adaptive_rsvd(
    A,
    rel_tol,
    max_rank,
    oversample=10,
    power_iters=2,
    seed=42,
    rigorous=False,
    *,
    method="krylov",
    test_matrix="gaussian",
    shape=None,
    compute_u=True,
    device="cpu",
) -> AdaptiveSVDResult
```

Doubles rank starting from $k=8$ until the residual error is $\le \tau_{\mathrm{rel}} \cdot \Vert A \Vert_2$ ($\tau_{\mathrm{rel}}$ = `rel_tol`) or `max_rank` is reached.

* **rigorous=False** *(default)*: Stops using `residual_spectral_estimate` (tight power-iteration estimate).
* **rigorous=True**: Stops using the conservative HMT upper bound `bound`.
* **Returns:** `AdaptiveSVDResult(U, S, V, bound, est, norm)`. If `max_rank` is reached before the target, the result is still returned, with a `RuntimeWarning`. Compare `est` (or `bound` when `rigorous=True`) with `rel_tol * norm`.

---

## `hsk.RollingFactorStream`

```python
class hsk.RollingFactorStream(
    m,
    n,
    rank,
    window,
    *,
    oversample=10,
    core_factor=4.0,
    c_factor=8.0,
    seed=0xC0FFEE,
    score_rank=None,
    refresh_every=8,
    rebuild_every=0,
    sketch=None,
    device="cpu",
)
```

Sliding-window streaming SVD over the last `window` COO ticks with automatic turnstile retraction (`-vals`) and spectral residual anomaly scoring.

* **`push(rows, cols, vals) -> float`**: Scores the incoming batch against the *prior* window's top-`score_rank` column space as $\sqrt{\Vert (I - U U^\top) B \Vert_F^2 / \Vert B \Vert_F^2} \in [0, 1]$ (`NaN` if window or batch is empty), ingests the batch, and retracts expired ticks. `NaN` is reserved for a missing baseline: a score that cannot be computed raises `FloatingPointError`.
* **`rebuild()`**: Recomputes the sketch from the retained window deque to clear accumulated floating-point drift (triggered automatically every `rebuild_every` expired ticks if $\gt 0$). A `sketch` passed to the constructor must therefore be empty.
* **`factors(k=None)` / `singular_values(k=None)` / `anomaly_score(batch=None)`**: Access cached factors or score an external batch against a fresh subspace.

---

## `hsk.recommend_topk`, `hsk.HybridSketch` & Utilities

* **`hsk.recommend_topk(U, S, V, user_ids, k=10, *, exclude_csr=None, user_bias=None, item_bias=None, global_mean=0.0, chunk_size=1024) -> tuple[ndarray, ndarray]`**: Chunked top-$k$ item scoring `(U[u] * S) @ V.T` with optional biases and seen-item masking (`-inf`). Returns `(top_items, top_scores)` of shape `(len(user_ids), min(k, n))`. If `exclude_csr` leaves a user fewer items than that, the remaining slots hold item `-1` and score `-inf`.
* **`hsk.sketch_to_bytes(sk) -> bytes`**: Serialize a `StreamingSketch` to an `HSK2` binary `bytes` blob (`sk.to_bytes()`).
* **`hsk.sketch_from_bytes(data)`**: Deserialize an `HSK2` or legacy `HSK1` buffer into a new `StreamingSketch` (`StreamingSketch.from_bytes(data)`).
* **`hsk.estimate_sketch_bytes(m=None, n=None, rank=None, oversample=10, core_factor=4.0, c_factor=8.0, *, params=None, seed=None, blob=False) -> int`**: Exact RAM or `HSK2` blob byte count.
* **`hsk.spectral_norm_estimate(A, iters=12, seed=3, *, shape=None) -> float`**
* **`hsk.residual_norm_estimate(A, Q, r=10, seed=7, *, shape=None, right=False) -> float`**
* **`hsk.residual_spectral_estimate(A, Q, iters=20, seed=11, *, shape=None, right=False) -> float`**
  * `iters` and `r` must be at least 1. The two residual estimators mix `seed` before drawing from it, so it may equal the seed that produced `Q`.
* **`hsk.fill_gaussian_splitmix64(count, seed) -> ndarray`** / **`hsk.fill_rademacher_splitmix64(count, seed, scale=1.0) -> ndarray`**: Stateless `SplitMix64` RNG generators.

### `hsk.HybridSketch`

```python
class hsk.HybridSketch(n, l, c_factor=8.0, seed=1)
```

Standalone implicit $n \times l$ hybrid CountSketch + SRHT test matrix (`Omega`) in Python/NumPy.

* **`rows(js) -> ndarray`**: Materialize rows `Omega[js, :]` of shape `(len(js), l)`.
* **`apply(A, chunk=256) -> ndarray`**: Compute `A @ Omega` for a dense `ndarray` or SciPy sparse matrix `A` of shape `(m, n)`.
* **`apply_subblock_right(D, col_offset=0, scale=1.0, out=None) -> ndarray`**: Accumulate or return `scale * (D @ Omega[col_offset:col_offset+bn, :]).T` of shape `(l, bm)`.
* **`apply_subblock_left(D, row_offset=0, scale=1.0, out=None) -> ndarray`**: Accumulate or return `scale * (Psi[row_offset:row_offset+bm, :].T @ D)` of shape `(l, bn)`.
* **`dense() -> ndarray`**: Materialize the full `(n, l)` test matrix.

### Threading and environment controls

`hsk.set_num_threads(n)` sets the native worker count and `hsk.get_num_threads()` reports it. `HSK_NUM_THREADS` is read and cached during initialization, capped at 64. Builds defining `EIGEN_DONT_PARALLELIZE` use one Eigen thread. `HSK_BACKEND` selects the Python backend. `HSK_RUN_PERF=1` enables performance-marked tests. Build options include `HSK_BUILD_PYTHON`, `HSK_BUILD_TESTS`, `HSK_OMP_SIMD`, and `EIGEN_MPL2_ONLY`. The Python extension uses `nanobind >= 3.1` with `NB_STATIC NOMINSIZE`.
