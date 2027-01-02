# Implicit Kernel NystrÃ¶m & PCG API Reference (`hsk.nystrom`)

All functions and result types below are defined in `hsk.nystrom` and **re-exported at top-level `hsk.*`**.

Supported kernels:

* `"rbf"`: $K(x, y) = \exp(-\gamma \Vert{}x - y\Vert{}_2^2)$ ($\gamma \ge 0$)
* `"linear"`: $K(x, y) = x^\top y$
* `"cosine"`: $K(x, y) = \frac{x^\top y}{\Vert{}x\Vert{}_2 \Vert{}y\Vert{}_2}$, with scale-invariant row normalization before the Gram product.

---

## `hsk.implicit_nystrom_fit`

```python
hsk.implicit_nystrom_fit(
    X,
    *,
    kernel="rbf",
    gamma=0.05,
    rank=64,
    oversample=16,
    power_iters=0,
    shift_eps=1e-12,
    seed=42,
    k_tile=1024,
    device="cpu",
    compute_dtype="float64",
) -> NystromFactors
```

Computes stabilized randomized NystrÃ¶m factors $K(X, X) \approx U \mathrm{diag}(\Lambda) U^\top$ without materializing $K$.

### Parameters

* **X** : *array_like of shape (n, d)* â€” Feature matrix (cast to C-contiguous `float64`).
* **kernel** : *{"rbf", "linear", "cosine"}, default="rbf"* â€” PSD kernel function.
* **gamma** : *float, default=0.05* â€” RBF bandwidth parameter ($\ge 0$ for `"rbf"`).
* **rank** : *int, default=64* â€” Target approximation rank ($\ge 1$).
* **oversample** : *int, default=16* â€” Sketch oversampling ($\ge 0$).
* **power_iters** : *int, default=0* â€” Subspace power iterations for slow-decaying kernel spectra.
* **shift_eps** : *float, default=1e-12* â€” Relative shift $\nu_{\mathrm{base}} = \epsilon_{\mathrm{shift}} \cdot \Vert Y \Vert_F$ where $\epsilon_{\mathrm{shift}}$ = `shift_eps`.
* **seed** : *int, default=42* â€” 64-bit `SplitMix64` seed.
* **k_tile** : *int, default=1024* â€” Tile edge size for implicit kernel blocks.
* **device** : *{"cpu", "cuda"}, default="cpu"* â€” Compute device.

### Returns

* **factors** : *NystromFactors(U, Lambda, shift_used)*
  * **U** : *ndarray of shape (n, k)* â€” Orthonormal eigenvectors.
  * **Lambda** : *ndarray of shape (k,)* â€” Non-negative descending eigenvalues.
  * **shift_used** : *float* â€” Total shift ($\nu_{\text{base}} + \text{applied Cholesky jitter}$), or 0 for a zero kernel.

---

## `hsk.nystrom_pcg_solve` & `hsk.nystrom_pcg_solve_batched`

```python
hsk.nystrom_pcg_solve(
    X,
    b,
    lam,
    *,
    kernel="rbf",
    gamma=0.05,
    factors=None,
    tol=1e-8,
    max_iters=200,
    k_tile=1024,
    device="cpu",
    x0=None,
    Z=None,
) -> PcgResult

hsk.nystrom_pcg_solve_batched(
    X,
    B,
    lam,
    *,
    kernel="rbf",
    gamma=0.05,
    factors=None,
    tol=1e-8,
    max_iters=200,
    k_tile=1024,
    device="cpu",
    x0=None,
    Z=None,
) -> BatchedPcgResult
```

Solves $(K(X, X) + \lambda I) \alpha = b$ (single 1-D RHS) or $(K(X, X) + \lambda I) \text{Alpha} = B$ (2-D multi-RHS of shape `(n, num_rhs)`) using NystrÃ¶m-preconditioned Conjugate Gradient.

### Notes

* **`CONVERGED` means the true residual:** `rel_residual` and `col_rel_residual` are recomputed from the returned `alpha` as $\Vert b - (K + \lambda I) \alpha \Vert_2 / \Vert b \Vert_2$, which costs one extra kernel product. A column that only met `tol` on CG's running estimate restarts from its true residual, at most 3 times and within `max_iters`. If `tol` is below what `float64` can reach for the problem, the status is `MAX_ITERS` with the residual achieved. The check itself runs in `float64`: when `lam` is tiny and `alpha` is much larger than `b`, the exact residual can still be several times `tol`.
* **Per-Column Convergence Masking:** In `nystrom_pcg_solve_batched`, columns that reach $\Vert{}r_j\Vert{}_2 / \Vert{}b_j\Vert{}_2 \le \text{tol}$, are identically zero, or hit numerical breakdown are masked out so remaining columns continue safely.
* **Scale Invariance:** On CPU, columns are normalized by $\Vert{}b_j\Vert{}_2$ before iteration and rescaled on exit to prevent $r^\top z$ underflow/overflow at extreme scales.
* `factors=None` runs plain conjugate gradient. Custom `(U, Lambda)` factors require finite, non-negative eigenvalues and are order-invariant. At `lam=0`, a relative positivity floor is applied to active factors.
* `lam`, `tol`, and `max_iters` accept zero. Empty feature-column dimensions are rejected where a non-empty feature matrix is required. Inputs requiring a native buffer must be contiguous.
* **Returns:**
  * `PcgResult(alpha, iters, rel_residual, status)`
  * `BatchedPcgResult(alpha, iters, rel_residual, col_iters, col_rel_residual, status, col_status)`

`PcgStatus` values are `CONVERGED`, `MAX_ITERS`, `ZERO_RHS`, and `BREAKDOWN`. `PcgResult.status` reports the scalar solve status. The batched result includes an aggregate `status` and a per-column `col_status` tuple.

### Starting from earlier solutions

Both solvers accept two optional starting points, for sequences of related systems:

* **x0** : *array_like with the shape of the right-hand side* - A starting guess.
* **Z** : *array_like of shape (n, r)* - A recycled basis. With `A = K + lam I`, the solver starts from `x0 + Z (Z^T A Z)^-1 Z^T (b - A x0)`, where `x0` is 0 if it was not given or not accepted. `Z` does not need to be orthonormal or to have full rank. If the projected matrix `Z^T A Z` is not safely positive definite, `Z` is ignored.

Each guess is checked before use: the solver recomputes `b - A x` with the current operator and accepts the guess, per column, only if its norm is below `||b||`. Otherwise that column starts from 0, and its iterates are those of a solve without `x0` and `Z`. A solve therefore never starts from a larger residual than a cold one. This does not promise fewer iterations in every case, since a smaller starting residual can still be harder for CG to reduce. Each guess costs one extra kernel product, and `Z` one more product with `r` columns. The result does not say whether a guess was accepted; compare `iters`.

---

## `hsk.RecycledSubspace`

```python
hsk.RecycledSubspace(max_rank=8)
```

Keeps recent solutions and turns them into the `Z` argument of the PCG solvers.

```python
recycled = hsk.RecycledSubspace(max_rank=8)
for X, b in sequence:
    res = hsk.nystrom_pcg_solve(X, b, lam, Z=recycled.Z)
    recycled.add(res)
```

* `add(solution)`: Records an array of shape `(n,)` or `(n, num_rhs)`, or a `PcgResult` / `BatchedPcgResult`. The newest `max_rank` columns are kept. Zero columns are skipped.
* `Z`: Orthonormal basis of the stored solutions, or `None` while there are none.
* `clear()`: Forgets every solution. Needed before the number of rows changes.
* `len(recycled)`: Number of stored solutions.

---

## `hsk.implicit_kernel_matmul` & `hsk.implicit_kernel_predict`

```python
hsk.implicit_kernel_matmul(
    X_A,
    Omega,
    X_B=None,
    *,
    kernel="rbf",
    gamma=0.05,
    k_tile=1024,
    device="cpu",
    compute_dtype="float64",
) -> np.ndarray

hsk.implicit_kernel_predict(
    X_test,
    X_train,
    alpha,
    *,
    kernel="rbf",
    gamma=0.05,
    k_tile=1024,
    device="cpu",
    compute_dtype="float64",
) -> np.ndarray
```

* **`implicit_kernel_matmul`**: Computes $K(X_A, X_B) \Omega$. When `X_B=None`, uses the symmetric upper-triangular half-work path. Accepts 1-D or 2-D `Omega`.
* **`implicit_kernel_predict`**: Computes $\hat{Y} = K(X_{\text{test}}, X_{\text{train}}) \alpha$ tile-by-tile. Enforces `alpha.shape[0] == X_train.shape[0]`.

On CUDA, implicit products dispatch among factored Linear/Cosine products, a register-fused RBF path for FP32 when `d <= 128` and FP64 when `d <= 64` and `l <= 8`, and a two-GEMM fallback. CUDA supports opt-in `compute_dtype="float32"`; FP64 is the default. `return_device=True` returns an event-synchronized zero-copy DLPack result. The differentiable PyTorch CUDA/CPU RBF product is `hsk.ml.rbf_kernel_matmul`, and the native CUDA module provides the matching RBF vector-Jacobian product used by autograd.

CUDA accepts dense features and native sparse CSR Block Krylov input without converting CSR to a dense array. Sparse index staging is range-checked and duplicate indices are canonicalized. Unsupported CUDA keyword arguments raise `ValueError`.

## Empirical recipes and numerical caveats

For high-dimensional kernel ridge regression, compute a compact representation with `hsk.ml.HSKPCA(64)` and pass its projected features to `nystrom_pcg_solve` when that feature-space approximation matches the application.

**Woodbury warning.** Do not pass a raw low-rank NystrÃ¶m-Woodbury inverse result into exact `implicit_kernel_predict`. Components of the right-hand side orthogonal to the NystrÃ¶m subspace can be amplified by `1 / lam`. Prefer `nystrom_pcg_solve` or a NystrÃ¶m-feature prediction path.
