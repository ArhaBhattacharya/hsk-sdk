# Implicit Kernel Nyström & PCG API Reference (`hsk.nystrom`)

All functions and result types below are defined in `hsk.nystrom` and **re-exported at top-level `hsk.*`**.

Supported kernels:

* `"rbf"`: $K(x, y) = \exp(-\gamma \Vert{}x - y\Vert{}_2^2)$ ($\gamma \ge 0$)
* `"linear"`: $K(x, y) = x^\top y$
* `"cosine"`: $K(x, y) = \frac{x^\top y}{\Vert{}x\Vert{}_2 \Vert{}y\Vert{}_2}$ ($0$ when denominator $\le 10^{-30}$)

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
) -> NystromFactors
```

Computes stabilized randomized Nyström factors $K(X, X) \approx U \mathrm{diag}(\Lambda) U^\top$ without materializing $K$.

### Parameters

* **X** : *array_like of shape (n, d)* — Feature matrix (cast to C-contiguous `float64`).
* **kernel** : *{"rbf", "linear", "cosine"}, default="rbf"* — PSD kernel function.
* **gamma** : *float, default=0.05* — RBF bandwidth parameter ($\ge 0$ for `"rbf"`).
* **rank** : *int, default=64* — Target approximation rank ($\ge 1$).
* **oversample** : *int, default=16* — Sketch oversampling ($\ge 0$).
* **power_iters** : *int, default=0* — Subspace power iterations for slow-decaying kernel spectra.
* **shift_eps** : *float, default=1e-12* — Relative shift $\nu_{\mathrm{base}} = \max(10^{-14}, \epsilon_{\mathrm{shift}} \cdot \Vert Y \Vert_F)$ where $\epsilon_{\mathrm{shift}}$ = `shift_eps`.
* **seed** : *int, default=42* — 64-bit `SplitMix64` seed.
* **k_tile** : *int, default=1024* — Tile edge size for implicit kernel blocks.
* **device** : *{"cpu", "cuda"}, default="cpu"* — Compute device.

### Returns

* **factors** : *NystromFactors(U, Lambda, shift_used)*
  * **U** : *ndarray of shape (n, k)* — Orthonormal eigenvectors.
  * **Lambda** : *ndarray of shape (k,)* — Non-negative descending eigenvalues.
  * **shift_used** : *float* — Total shift ($\nu_{\text{base}} + \text{applied Cholesky jitter}$).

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
) -> BatchedPcgResult
```

Solves $(K(X, X) + \lambda I) \alpha = b$ (single 1-D RHS) or $(K(X, X) + \lambda I) \text{Alpha} = B$ (2-D multi-RHS of shape `(n, num_rhs)`) using Nyström-preconditioned Conjugate Gradient.

### Notes

* **Per-Column Convergence Masking:** In `nystrom_pcg_solve_batched`, columns that reach $\Vert{}r_j\Vert{}_2 / \Vert{}b_j\Vert{}_2 \le \text{tol}$, are identically zero, or hit numerical breakdown are masked out so remaining columns continue safely.
* **Scale Invariance:** On CPU, columns are normalized by $\Vert{}b_j\Vert{}_2$ before iteration and rescaled on exit to prevent $r^\top z$ underflow/overflow at extreme scales.
* **Returns:**
  * `PcgResult(alpha, iters, rel_residual)`
  * `BatchedPcgResult(alpha, iters, rel_residual, col_iters, col_rel_residual)`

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
) -> np.ndarray
```

* **`implicit_kernel_matmul`**: Computes $K(X_A, X_B) \Omega$. When `X_B=None`, uses the symmetric upper-triangular half-work path. Accepts 1-D or 2-D `Omega`.
* **`implicit_kernel_predict`**: Computes $\hat{Y} = K(X_{\text{test}}, X_{\text{train}}) \alpha$ tile-by-tile. Enforces `alpha.shape[0] == X_train.shape[0]`.