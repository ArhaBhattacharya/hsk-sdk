# Mathematical & Algorithmic Foundations

`hsk-sdk` implements randomized numerical linear algebra (RandNLA) primitives engineered for single-pass streaming, out-of-core memory hierarchies, and cross-boundary portability (`CPU` $\leftrightarrow$ `CUDA` $\leftrightarrow$ `DuckDB`).

---

## 1. Two-Sided Turnstile Matrix Sketching (`StreamingSketch`)

Given a matrix $A \in \mathbb{R}^{m \times n}$ arriving as a stream of linear updates $A \leftarrow A + \Delta A$, `StreamingSketch` maintains two linear projections following the Halko–Martinsson–Tropp (HMT) single-pass framework:

$$
Y^\top = (A \Omega)^\top \in \mathbb{R}^{l \times m}, \qquad W = \Psi A \in \mathbb{R}^{s \times n}
$$

where:

* $l = \min(\text{rank} + \text{oversample}, m, n)$ is the range sketch dimension.
* $s = \min(m, \max(l, \lceil \gamma_{\mathrm{core}} \cdot l \rceil))$ is the core sketch dimension ($\gamma_{\mathrm{core}}$ = `core_factor`).
* $\Omega \in \mathbb{R}^{n \times l}$ and $\Psi^\top \in \mathbb{R}^{m \times s}$ are independent **Hybrid CountSketch + Subsampled Randomized Hadamard Transform (SRHT)** test matrices.

### Hybrid Test Matrix Structure

Let $c = 2^{\lceil \log_2(\gamma_c \cdot l) \rceil}$ (where $\gamma_c$ = `c_factor`). If $c \lt n$, $\Omega$ is defined implicitly as:

$$
\Omega(j, t) = \frac{\sigma(j) d_{b(j)}}{\sqrt{l}} (-1)^{\mathrm{popcount}(b(j) \land r_t)}
$$

where $b(j) \in \lbrace 0, \dots, c-1 \rbrace$ is a Lemire fastrange hash bucket, $\sigma(j) \in \lbrace -1, +1 \rbrace$ is a random sign, $d \in \lbrace -1, +1 \rbrace^c$ is a Rademacher diagonal, and $\lbrace r_t \rbrace_{t=0}^{l-1}$ are $l$ distinct Walsh–Hadamard rows. If $c \ge n$, CountSketch is bypassed ($b(j) = j, \sigma(j) = 1$) and $N = 2^{\lceil \log_2 n \rceil}$.

* **Turnstile Linearity:** Subtracting an entry (`scale=-1.0`) is exact up to IEEE-754 rounding.
* **Associative Merging:** Sketches sharing `(m, n, rank, oversample, core_factor, c_factor, seed)` merge via $(Y_A^\top + Y_B^\top, W_A + W_B)$.
* **Finalization:** Given $(Y^\top, W)$, `finalize(k)` computes an orthonormal basis $Q = \mathrm{orth}(Y) \in \mathbb{R}^{m \times l}$, solves the overdetermined core least-squares problem via truncated SVD of $\Psi Q$ (cutoff `rcond` times $\sigma_{\max}(\Psi Q)$):

$$
X = \arg\min_{X \in \mathbb{R}^{l \times n}} \Vert (\Psi Q) X - W \Vert_F
$$

and lifts the thin SVD of $X^\top$ to $A \approx Q X \approx U_k \mathrm{diag}(S_k) V_k^\top$.

### Binary Wire Format (`HSK2`)

Native CPU, CUDA, and DuckDB backends write a 96-byte little-endian `HSK2` header followed by column-major FP64 payloads `Yt` ($l \times m$) and `W` ($s \times n$), protected by a 64-bit checksum. `HSK2` identifies the sketch family and stores either the hybrid `c_factor` or the Pure SparseStack pair `(zeta_omega, zeta_psi)` in its parameter field. Pure SparseStack supports zeta values 4 and 6 with balanced blocks and deterministic `SplitMix64` word slicing. Readers inspect and deserialize legacy 88-byte `HSK1` blobs. Current writers emit `HSK2`; merging different sketch families raises `ValueError`. FP64 payloads preserve accurate turnstile cancellation.

`HSK2` uses `magic = "HSK2"` and version 2. Python exposes `HEADER_BYTES = 96` and `HEADER_BYTES_V1 = 88`. CPU, CUDA, and DuckDB implementations share the wire layout and checksum semantics.

---

## 2. Certified Block Krylov SVD & Streaming TSQR (`rsvd_certified`)

For matrices with slow singular-value decay, standard subspace iteration discards intermediate iterates. `rsvd_certified(..., method="krylov")` builds the Krylov subspace:

$$
\mathcal{K}_q(A^\top A, \Omega) = \mathrm{span}\left\lbrace Q_1, (A^\top A) Q_1, \dots, (A^\top A)^{q-1} Q_1 \right\rbrace
$$

* **Fused Single-Pass $A^\top (A Q)$:** Dense and CSR matrices are tiled so each row block $A_i$ computes $Y_i = A_i Q$ and accumulates $Z \mathrel{+}= A_i^\top Y_i$ while $A_i$ resides in L2 cache or GPU VRAM, halving memory traffic per step.
* **Rank-Drop Guard:** To prevent zero or linearly dependent columns from leaking non-orthogonal basis vectors through Householder QR, `hsk` replaces columns with pre-QR norm $\le 10^{-13}\Vert A \Vert_F^2$ or post-QR diagonal $|R_{jj}| \le 10^{-13}\Vert A \Vert_F^2$ using fresh `SplitMix64` Gaussian vectors orthogonalized against previous blocks.
* **Streaming TSQR Finalization:** Rather than forming $W = A K \in \mathbb{R}^{m \times K_s}$ or squaring the condition number via $K^\top A^\top A K$, `hsk` streams row tiles $W_i = A_i K$ into a tall-skinny QR reduction yielding $R_{\mathrm{acc}} \in \mathbb{R}^{K_s \times K_s}$, then computes $\mathrm{SVD}(R_{\mathrm{acc}})$.
* **A Posteriori Certificate:** With probability $\ge 1 - 10^{-r}$ (default $r=10$), the HMT spectral error bound holds:

$$
\Vert (I - Q Q^\top) A \Vert_2 \le 10 \sqrt{\frac{2}{\pi}} \max_{i=1,\dots,r} \Vert (I - Q Q^\top) A g_i \Vert_2, \quad g_i \sim \mathcal{N}(0, I_n)
$$

The bound needs probes $g_i$ that are independent of $\Omega$: probes inside the range of $Q$ would certify any error as zero. They are therefore drawn from a mixed copy of the user seed.

* **Warm Start (`V_init`):** The starting block is $[\,\mathrm{orth}(V_{\mathrm{init}}),\ G\,]$ with at least 4 fresh Gaussian columns $G$, so directions missing from $V_{\mathrm{init}}$ still enter the Krylov subspace. The seeds of $G$ and of the probes $g_i$ also depend on a `SplitMix64` hash of $V_{\mathrm{init}}$. A $V_{\mathrm{init}}$ built from the random numbers of a given seed changes that hash, and with it the probes.

---

## 3. Implicit Kernel Randomized Nyström & PCG (`hsk.nystrom`)

For a symmetric positive semi-definite (PSD) kernel matrix $K \in \mathbb{R}^{n \times n}$ (RBF, Linear, or Cosine), `hsk.nystrom` never materializes $K$. Matrix-matrix products $Y = K \Omega$ are evaluated in $k_{\text{tile}} \times k_{\text{tile}}$ tiles, exploiting symmetry ($j_0 \ge i_0$) to halve $O(n^2 d)$ Gram GEMM and $\exp(\cdot)$ work when $X_A = X_B$.

### Stabilized Randomized Nyström (Frangella–Tropp–Udell 2023)

1. Draw $\Omega = \mathrm{orth}(G) \in \mathbb{R}^{n \times l}$ via `SplitMix64` Box–Muller Gaussians.
2. Compute $Y = K \Omega$ (with optional `power_iters`).
3. Shift $Y_\nu = Y + \nu \Omega$ where $\nu = \epsilon_{\mathrm{shift}} \cdot \Vert Y \Vert_F$ ($\epsilon_{\mathrm{shift}}$ = `shift_eps`), and form $B = \Omega^\top Y_\nu$.
4. Factor $B = R^\top R$ via Cholesky (applying consistent adaptive diagonal jitter to both $B$ and $Y_\nu$ if needed).
5. Solve $C = Y_\nu R^{-1}$ and compute thin SVD $C = U \Sigma V^\top$; set $\Lambda_i = \max(0, \Sigma_i^2 - \nu_{\text{total}})$.

### Nyström-Preconditioned Conjugate Gradient (PCG)

To solve $(K + \lambda I) \alpha = b$, `nystrom_pcg_solve` applies the spectral preconditioner:

$$
P^{-1} = (\lambda_k + \lambda) U (\Lambda + \lambda I)^{-1} U^\top + (I - U U^\top)
$$

which clusters all eigenvalues above $\lambda_k$ to $\approx 1$, reducing CG iterations from $O(\sqrt{\kappa})$ to typically $2\text{--}15$.

### Recycled Galerkin Start

For a sequence of related systems, a basis $Z$ of earlier solutions gives the starting point that is best in the energy norm of $A = K + \lambda I$ over the span of $Z$:

$$
x_0 = Z (Z^\top A Z)^{-1} Z^\top b
$$

$Z$ is made orthonormal first, and the small system is solved by Cholesky. Since $Z$ and $x_0$ may come from a different operator, $r_0 = b - A x_0$ is recomputed with the current one, and $x_0$ is used only if $\Vert r_0 \Vert_2 < \Vert b \Vert_2$.

### Differentiable Solves (`hsk.ml.spd_solve`, `hsk.ml.rbf_kernel_solve`)

For $x = (A + \mu I)^{-1} b$ and a loss with gradient $\bar{x}$, the adjoint solve $(A + \mu I) y = \bar{x}$ gives every gradient:

$$
\bar{b} = y, \qquad \bar{\mu} = -\langle y, x \rangle, \qquad \bar{A} = -\tfrac{1}{2} (y x^\top + x y^\top)
$$

For an operator or kernel with parameters $\theta$, $\bar{\theta}$ is the vector-Jacobian product of $A(\theta) x$ with $-y$. Both solves use the same preconditioner and the same true-residual test. Replacing $A$ by its Nyström approximation instead would leave an error of order $\lambda_{k+1} / \mu$ that no amount of iteration removes.

---

## 4. Activation-Weighted Quantization Repair (`eora_quant_repair`)

Given a full-precision weight $W_{\text{fp}} \in \mathbb{R}^{m \times n}$, a quantized weight $W_q$, and a SparseStack activation sketch $Y \in \mathbb{R}^{s \times n}$ approximating the calibration Hessian $\tilde{H} = Y^\top Y \approx X^\top X$, `eora_quant_repair` minimizes the damped activation-weighted error:

$$
\min_{\mathrm{rank}(BA) \le r} \Vert (\Delta W - B A) \tilde{H}_\delta^{1/2} \Vert_F^2, \qquad \tilde{H}_\delta = Y^\top Y + \delta I_n, \quad \delta = \gamma \frac{\mathrm{tr}(\tilde{H})}{n}
$$

Using a thin QR+SVD of $Y$ ($s \ll n$), $\tilde{H}_\delta^{\pm 1/2}$ is applied in $O(m n s)$ without ever forming the $n \times n$ Hessian.

---

## References

1. **Halko, N., Martinsson, P.-G., & Tropp, J. A. (2011).** *Finding structure with randomness: Probabilistic algorithms for constructing approximate matrix decompositions.* SIAM Review, 53(2), 217–288.
2. **Musco, C., & Musco, C. (2015).** *Randomized block Krylov methods for stronger and faster approximate singular value decomposition.* Advances in Neural Information Processing Systems (NeurIPS), 28.
3. **Tropp, J. A., Yurtsever, A., Udell, M., & Cevher, V. (2017).** *Practical sketching algorithms for low-rank matrix approximation.* SIAM Journal on Matrix Analysis and Applications (SIMAX), 38(4), 1454–1485.
4. **Frangella, Z., Tropp, J. A., & Udell, M. (2023).** *Randomized Nyström preconditioning.* SIAM Journal on Matrix Analysis and Applications (SIMAX), 44(2), 718–752.
5. **Meng, F., Wang, Z., & Zhang, M. (2024).** *PiSSA: Principal Singular Values and Singular Vectors Adaptation of Large Language Models.* NeurIPS 2024.
6. **Liu, S., et al. (2024).** *EoRA: Training-free Compensation for Compressed LLM with Eigenspace Low-Rank Approximation.* NVIDIA Research.
