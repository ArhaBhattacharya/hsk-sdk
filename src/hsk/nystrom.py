"""Track 1.6: implicit-kernel randomized Nystrom + Nystrom-preconditioned CG.

Never materializes the n x n kernel matrix: K(X_A, X_B) is evaluated in k_tile x k_tile tiles
(symmetric half-work path when X_B is X_A). Same algorithm on every backend:

* ``device="cpu"`` + native backend : ``hsk_native`` (``native/nystrom_cpu.hpp``), GIL released.
* ``device="cpu"`` + ``HSK_BACKEND=numpy`` : pure NumPy/SciPy port below.
* ``device="cuda"`` : ``hsk_cuda`` (``native/hsk_cuda.cuh`` Section 5); raises ``RuntimeError``
  with build instructions when the CUDA extension is not installed.

Nystrom (Frangella-Tropp-Udell 2023): Omega = orth(G) with G from the stateless SplitMix64
Box-Muller generator (same as C++/CUDA), Y = K Omega, nu = shift_eps*||Y||_F,
Y_nu = Y + nu Omega, B = Omega^T Y_nu = R^T R (adaptive jitter applied to B *and* Y_nu),
C = Y_nu R^-1 = U S V^T, K ~= U diag(max(0, S^2 - nu)) U^T.

PCG preconditioner: P^-1 = (lambda_k + lam) U (Lambda + lam I)^-1 U^T + (I - U U^T).
PCG may start from a guess x0 and a recycled basis Z (see ``RecycledSubspace``). Both are used only
where they lower the true residual, recomputed from K + lam I itself, below ||b||.
"""
from __future__ import annotations

from enum import IntEnum
import math
import operator
from typing import Literal, NamedTuple

import numpy as np
import scipy.linalg as sla

from . import engine as _engine
from .engine import _span_basis, fill_gaussian_splitmix64

KernelName = Literal["rbf", "linear", "cosine"]
_KERNELS = ("rbf", "linear", "cosine")

__all__ = [
    "NystromFactors", "PcgStatus", "PcgResult", "BatchedPcgResult",
    "set_num_threads", "get_num_threads",
    "implicit_kernel_matmul", "implicit_nystrom_fit",
    "nystrom_pcg_solve", "nystrom_pcg_solve_batched", "implicit_kernel_predict",
    "RecycledSubspace",
]


class PcgStatus(IntEnum):
    CONVERGED = 0   # the true residual ||b - (K + lam I) alpha|| / ||b|| is <= tol
    MAX_ITERS = 1   # it is not: max_iters ran out, or restarts stopped helping (rounding limit)
    ZERO_RHS = 2
    BREAKDOWN = 3


class NystromFactors(NamedTuple):
    U: np.ndarray          # n x k, orthonormal columns
    Lambda: np.ndarray     # k, descending, >= 0
    shift_used: float      # nu_base + applied Cholesky jitter (0 for a zero kernel)


class PcgResult(NamedTuple):
    alpha: np.ndarray
    iters: int
    rel_residual: float               # true residual of `alpha`, not CG's running estimate
    status: PcgStatus = PcgStatus.CONVERGED


class BatchedPcgResult(NamedTuple):
    alpha: np.ndarray                 # n x num_rhs
    iters: int
    rel_residual: float               # max over columns
    col_iters: np.ndarray             # per-column iterations
    col_rel_residual: np.ndarray      # per-column true ||b_j - (K + lam I) alpha_j|| / ||b_j||
    status: PcgStatus = PcgStatus.CONVERGED
    col_status: tuple[PcgStatus, ...] = ()


# ----------------------------------------------------------------------------
# validation helpers
# ----------------------------------------------------------------------------
def _native():
    return _engine._native


def _resolve_device(device: str) -> str:
    if device == "cpu":
        return "cpu"
    if device == "cuda":
        _engine._get_cuda_module()  # raises RuntimeError with install instructions if absent
        return "cuda"
    raise ValueError(f"device must be 'cpu' or 'cuda', got {device!r}")


def _check_kernel(kernel: str, gamma: float) -> tuple[str, float]:
    if kernel not in _KERNELS:
        raise ValueError(f"kernel must be one of {_KERNELS}, got {kernel!r}")
    g = float(gamma)
    if not math.isfinite(g) or (kernel == "rbf" and g < 0.0):
        raise ValueError("gamma must be finite (and >= 0 for 'rbf')")
    return kernel, g


def _as_features(X, name: str = "X", dtype=np.float64) -> np.ndarray:
    a = np.ascontiguousarray(X, dtype=dtype)
    if a.ndim != 2 or a.shape[0] < 1 or a.shape[1] < 1:
        raise ValueError(f"{name} must be a non-empty 2-D array (rows x d)")
    if not np.isfinite(a).all():
        raise ValueError(f"{name}: non-finite feature values")
    return a


def _compute_dtype_name(value: str, device: str) -> tuple[str, np.dtype]:
    aliases = {"float64": "float64", "fp64": "float64", "float32": "float32", "fp32": "float32"}
    try:
        name = aliases[value]
    except (KeyError, TypeError):
        raise ValueError("compute_dtype must be 'float64'/'fp64' or 'float32'/'fp32'") from None
    if name == "float32" and device == "cpu":
        raise ValueError("compute_dtype='float32' is supported only on device='cuda'")
    return name, np.dtype(name)


def _check_k_tile(k_tile: int) -> int:
    kt = int(k_tile)
    if kt < 1:
        raise ValueError("k_tile must be >= 1")
    return kt


# ----------------------------------------------------------------------------
# NumPy reference implementation (mirrors native/nystrom_cpu.hpp line for line)
# ----------------------------------------------------------------------------
def set_num_threads(n: int) -> None:
    """Set internal CPU workers (1..64, capped); NumPy runs without an HSK pool.

    This does not configure the thread count of NumPy's BLAS implementation.
    """
    n = operator.index(n)
    if n < 1:
        raise ValueError("num_threads must be >= 1")
    if _native() is not None:
        _native().set_num_threads(min(n, 64))


def get_num_threads() -> int:
    """Return internal CPU workers; NumPy and EIGEN_DONT_PARALLELIZE use 1."""
    return int(_native().get_num_threads()) if _native() is not None else 1


def _unit_rows(X):
    scale = np.max(np.abs(X), axis=1)
    S = X / np.where(scale > 0.0, scale, 1.0)[:, None]
    norms = np.sqrt(np.einsum("ij,ij->i", S, S))
    return S / np.where(norms > 0.0, norms, 1.0)[:, None]


def _np_prepare_kernel(kernel, XA, XB, symmetric):
    na = nb = None
    if kernel == "cosine":
        XA = _unit_rows(XA)
        XB = XA if symmetric else _unit_rows(XB)
    elif kernel == "rbf":
        with np.errstate(over="ignore", invalid="ignore"):
            na = np.einsum("ij,ij->i", XA, XA)
            nb = na if symmetric else np.einsum("ij,ij->i", XB, XB)
        if not (np.isfinite(na).all() and np.isfinite(nb).all()):
            raise ValueError("implicit_kernel_matmul: squared row norms overflowed / non-finite")
    return XA, XB, na, nb


def _gram_to_kernel(G: np.ndarray, kernel: str, na, nb, gamma: float) -> np.ndarray:
    if kernel != "rbf":  # cosine features already have unit norm
        return G
    with np.errstate(over="ignore", invalid="ignore"):
        d2 = na[:, None] + nb[None, :] - 2.0 * G
    if not np.isfinite(d2).all():
        raise ValueError("implicit_kernel_matmul: squared distances overflowed / non-finite")
    with np.errstate(over="ignore", under="ignore"):
        return np.exp(-gamma * np.maximum(0.0, d2))


def _np_kernel_matmul(kernel, XA, XB, gamma, Om, k_tile, symmetric, prepared=None):
    XA, XB, na, nb = (_np_prepare_kernel(kernel, XA, XB, symmetric)
                      if prepared is None else prepared)
    m, n = XA.shape[0], XB.shape[0]
    Y = np.zeros((m, Om.shape[1]), dtype=np.float64)
    if Om.shape[1] == 0:
        return Y
    if kernel != "rbf" and XA.shape[1] * (m + n) < m * n:
        return XA @ (XB.T @ Om)
    br, bc = min(k_tile, 256), min(k_tile, 512)
    for i0 in range(0, m, br):
        i1 = min(m, i0 + br)
        if symmetric:
            G = XA[i0:i1] @ XB[i0:i1].T
            G = _gram_to_kernel(G, kernel, None if na is None else na[i0:i1],
                                None if nb is None else nb[i0:i1], gamma)
            Y[i0:i1] += G @ Om[i0:i1]
        for j0 in range(i1 if symmetric else 0, n, bc):
            j1 = min(n, j0 + bc)
            G = XA[i0:i1] @ XB[j0:j1].T
            G = _gram_to_kernel(G, kernel, None if na is None else na[i0:i1],
                                None if nb is None else nb[j0:j1], gamma)
            Y[i0:i1] += G @ Om[j0:j1]
            if symmetric:
                Y[j0:j1] += G.T @ Om[i0:i1]
    return Y


def _safe_col_norms(M: np.ndarray) -> np.ndarray:
    """Column 2-norms without under/overflow (scale by max |entry| first, like LAPACK dnrm2)."""
    amax = np.max(np.abs(M), axis=0) if M.size else np.zeros(M.shape[1])
    safe = np.where(amax > 0.0, amax, 1.0)
    return amax * np.sqrt(np.einsum("ij,ij->j", M / safe, M / safe))


def _orth(M: np.ndarray) -> np.ndarray:
    Q, _ = np.linalg.qr(M, mode="reduced")
    return Q


def _np_nystrom_fit(X, kernel, gamma, rank, oversample, power_iters, shift_eps, seed, k_tile):
    n = X.shape[0]
    k = min(rank, n)
    l = min(k + oversample, n)
    Om = _orth(fill_gaussian_splitmix64(n * l, seed).reshape((n, l), order="F"))
    prepared = _np_prepare_kernel(kernel, X, X, True)
    for _ in range(power_iters):
        Y = _np_kernel_matmul(kernel, X, X, gamma, Om, k_tile, True, prepared)
        if not np.isfinite(Y).all():
            raise ValueError("implicit_nystrom_fit: sketch overflowed / non-finite")
        Om = _orth(Y)
    Y = _np_kernel_matmul(kernel, X, X, gamma, Om, k_tile, True, prepared)
    if not np.isfinite(Y).all():
        raise ValueError("implicit_nystrom_fit: sketch overflowed / non-finite")
    with np.errstate(over="ignore", invalid="ignore"):
        y_norm = float(_safe_col_norms(Y.reshape(-1, 1))[0])
        nu_base = shift_eps * y_norm
    if not (math.isfinite(y_norm) and math.isfinite(nu_base)):
        raise ValueError("implicit_nystrom_fit: shift overflowed / non-finite")
    if y_norm == 0.0:  # zero kernel: nothing to factor, and no scale to shift by
        return NystromFactors(np.ascontiguousarray(Om[:, :k]), np.zeros(k), 0.0)
    Y += nu_base * Om
    B = Om.T @ Y
    B = 0.5 * (B + B.T)

    jitter = applied = 0.0
    R = None
    for attempt in range(4):
        Bj = B
        if attempt > 0:
            jitter = max(1e-12 * y_norm, nu_base) if attempt == 1 else jitter * 100.0
            Bj = B + jitter * np.eye(l)
        try:
            L = np.linalg.cholesky(Bj)
        except np.linalg.LinAlgError:
            continue
        if np.isfinite(L).all() and (np.diag(L) > 0.0).all():
            R = L.T
            if jitter > 0.0:
                Y += jitter * Om
                applied = jitter
            break
    if R is None:
        raise RuntimeError("Nystrom Cholesky failed even after adaptive jitter")
    nu_total = nu_base + applied

    C = sla.solve_triangular(R, Y.T, trans="T", lower=False, check_finite=False).T  # C R = Y_nu
    Qz, Rz = np.linalg.qr(C, mode="reduced")
    Ur, S, _ = np.linalg.svd(Rz)
    U = Qz @ Ur[:, :k]
    Lam = np.maximum(0.0, S[:k] * S[:k] - nu_total)
    return NystromFactors(np.ascontiguousarray(U), Lam, float(nu_total))


# CG updates its residual by recursion, and rounding makes that drift below the true residual.
# A column that passes on the recursion but fails the check restarts from its true residual;
# past the first restart or two only the rounding limit is left, so this stays small.
_PCG_MAX_RESTARTS = 3


def _galerkin_step(apply, Q, R):
    """Q (Q^T A Q)^-1 Q^T R for an orthonormal Q. None if Q^T A Q is not safely positive definite."""
    with np.errstate(over="ignore", invalid="ignore"):
        H = Q.T @ apply(Q)
        H = 0.5 * (H + H.T)
    if not np.isfinite(H).all():
        return None
    try:
        L = np.linalg.cholesky(H)
    except np.linalg.LinAlgError:
        return None
    diag = np.diag(L)
    # The squared ratio bounds 1 / cond(H) from above.
    if not (diag.min() / diag.max()) ** 2 > 8.0 * np.finfo(float).eps * Q.shape[1]:
        return None
    return Q @ sla.cho_solve((L, True), Q.T @ R, check_finite=False)


def _np_pcg_start(apply, B, unit, nonzero, X0, Z):
    """Where each column of A X = B starts, as ``(X, R, rel, warm)``.

    X is the guess in the caller's units, and R and rel are its true residual divided by ||b_j||.
    X0 and Z may come from another operator, so a guess is used only if that residual is below the
    best one so far. For a cold column (warm = False, X = 0) that is ||b_j||.
    """
    X, R, rel = np.zeros_like(B), B / unit, nonzero.astype(np.float64)
    warm = np.zeros(B.shape[1], dtype=bool)

    def consider(C):
        C = np.where(np.isfinite(C).all(axis=0), C, 0.0)  # one bad column must not reject the batch
        with np.errstate(over="ignore", invalid="ignore"):
            T = B - apply(C)
            new = _safe_col_norms(T) / unit
        ok = nonzero & (new < rel)
        X[:, ok], R[:, ok], rel[ok] = C[:, ok], T[:, ok] / unit[ok], new[ok]
        warm[ok] = True

    if X0 is not None:
        consider(X0)
    if Z is not None and Z.shape[1]:
        D = _galerkin_step(apply, Z, R)
        if D is not None:
            with np.errstate(over="ignore", invalid="ignore"):
                C = X + D * unit
            consider(C)
    return X, R, rel, warm


def _np_pcg_batched(X, kernel, gamma, lam, B, U, Lam, tol, max_iters, k_tile, X0=None, Z0=None):
    n, num_rhs = B.shape
    prepared = _np_prepare_kernel(kernel, X, X, True)
    if U is not None:
        # S^2 - nu_total can leave positive roundoff in the numerical nullspace.
        # Match the native relative floor so this noise cannot determine mu.
        max_lam = float(Lam.max()) if Lam.size else 0.0
        eps_active = 1e-12 * max_lam + 1e-12 * lam
        selected = Lam + lam > eps_active
        if not selected.all():
            U, Lam = U[:, selected], Lam[selected]
    use_pc = U is not None and U.shape[1] > 0
    if use_pc:
        mu = float(Lam.min()) + lam
        pc_weight = mu / (Lam + lam)

    def precond(Rm):
        if not use_pc:
            return Rm.copy()
        T = U.T @ Rm
        return (Rm - U @ T) + U @ (pc_weight[:, None] * T)

    def apply(M):
        return _np_kernel_matmul(kernel, X, X, gamma, M, k_tile, True, prepared) + lam * M

    b_norm = _safe_col_norms(B)
    nonzero = b_norm > 0.0
    unit = np.where(nonzero, b_norm, 1.0)
    # Normalize columns so r^T z cannot underflow/overflow at extreme scales.
    R = B / unit
    A = np.zeros((n, num_rhs), dtype=np.float64)      # running answer for the normalized columns
    Alpha = np.zeros((n, num_rhs), dtype=np.float64)  # best checked answer, in the caller's units
    col_iters = np.zeros(num_rhs, dtype=np.int64)
    col_rel = np.where(nonzero, 1.0, 0.0)             # exact while alpha is 0
    broke = np.zeros(num_rhs, dtype=bool)
    active = nonzero.copy()
    warm = np.zeros(num_rhs, dtype=bool)
    if X0 is not None or Z0 is not None:
        Alpha, R, col_rel, warm = _np_pcg_start(apply, B, unit, nonzero, X0, Z0)
        A = Alpha / unit
        active &= ~warm | (col_rel > tol)
    iters = 0
    for cycle in range(1 + _PCG_MAX_RESTARTS):
        Z = precond(R)
        rz_old = np.einsum("ij,ij->j", R, Z)
        if cycle == 0:
            unsafe = use_pc and pc_weight.min() < 32 * np.finfo(float).eps
            if unsafe or np.any(active & ((rz_old <= 0.0) | ~np.isfinite(rz_old))):
                use_pc = False
                Z = R.copy()
                rz_old = np.einsum("ij,ij->j", R, R)
        P = Z.copy()
        rz_init = np.abs(rz_old)
        passed = np.zeros(num_rhs, dtype=bool)        # met tol on the recursion
        first_iter = iters
        while iters < max_iters:
            active &= np.isfinite(rz_old) & (rz_old > 0.0) & (rz_old > 1e-30 * rz_init)
            if not active.any():
                break
            Ap = apply(P)
            pAp = np.einsum("ij,ij->j", P, Ap)
            active &= np.isfinite(pAp) & (pAp > 0.0)
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                step = np.where(active, rz_old / np.where(active, pAp, 1.0), 0.0)
            active &= np.isfinite(step)
            if not active.any():
                break
            step = np.where(active, step, 0.0)
            A += P * step
            R -= Ap * step
            iters += 1
            col_iters[active] += 1
            cur = np.linalg.norm(R, axis=0)
            passed |= active & (cur <= tol)
            active &= np.isfinite(cur) & (cur > tol)
            if not active.any():
                break
            Z = precond(R)
            rz_new = np.einsum("ij,ij->j", R, Z)
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                beta = np.where(active, rz_new / np.where(active, rz_old, 1.0), 0.0)
            P = np.where(active[None, :], Z + P * beta, P)
            rz_old = np.where(active, rz_new, rz_old)

        if cycle == 0:
            broke = nonzero & ~active & ~passed
        if iters == first_iter:                       # nothing moved: the last verdict stands
            break
        # Judge the vector the caller will receive, not the recursion.
        with np.errstate(over="ignore", invalid="ignore"):
            V = A * unit
            lost = ~np.isfinite(V).all(axis=0)
            V[:, lost] = 0.0                          # never hand back inf/nan; 0 has residual 1
            T = B - apply(V)
            rel = _safe_col_norms(T) / unit
        unknown = ~np.isfinite(rel)
        broke |= nonzero & (lost | unknown)
        rel[unknown] = np.inf
        # CG lowers the energy norm, so its first answer is kept even if the residual grew.
        better = (nonzero & (~warm | (col_iters > 0))) | (rel < col_rel) if cycle == 0 else rel < col_rel
        active = passed & ~broke & (rel > tol) & ((cycle == 0) | (rel <= 0.5 * col_rel))
        Alpha[:, better] = V[:, better]
        col_rel = np.where(better, rel, col_rel)
        if iters >= max_iters or not active.any():
            break
        R = np.where(active[None, :], T / unit, 0.0)

    def status(j):
        if not nonzero[j]:
            return PcgStatus.ZERO_RHS
        if col_rel[j] <= tol:
            return PcgStatus.CONVERGED
        return PcgStatus.BREAKDOWN if broke[j] else PcgStatus.MAX_ITERS

    col_status = tuple(status(j) for j in range(num_rhs))
    agg_status = next((s for s in (PcgStatus.BREAKDOWN, PcgStatus.MAX_ITERS, PcgStatus.CONVERGED)
                       if s in col_status), PcgStatus.ZERO_RHS)
    return BatchedPcgResult(Alpha, int(iters), float(col_rel.max()), col_iters, col_rel,
                            agg_status, col_status)


# ----------------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------------
def implicit_kernel_matmul(
    X_A, Omega, X_B=None, *, kernel: KernelName = "rbf", gamma: float = 0.05,
    k_tile: int = 1024, device: Literal["cpu", "cuda"] = "cpu",
    compute_dtype: Literal["float64", "float32"] = "float64",
) -> np.ndarray:
    """Y = K(X_A, X_B) @ Omega without forming K. X_B=None uses the symmetric half-work path."""
    dev = _resolve_device(device)
    compute_dtype, np_dtype = _compute_dtype_name(compute_dtype, dev)
    kernel, gamma = _check_kernel(kernel, gamma)
    kt = _check_k_tile(k_tile)
    feature_dtype = np_dtype if dev == "cuda" else np.float64
    XA = _as_features(X_A, "X_A", dtype=feature_dtype)
    XB = XA if X_B is None else _as_features(X_B, "X_B", dtype=feature_dtype)
    if XB.shape[1] != XA.shape[1]:
        raise ValueError("X_A and X_B must have the same number of features")
    Om = np.asarray(Omega, dtype=np_dtype if dev == "cuda" else np.float64)
    vec = Om.ndim == 1
    Om2 = Om[:, None] if vec else Om
    if Om2.ndim != 2 or Om2.shape[0] != XB.shape[0]:
        raise ValueError("Omega must have X_B.shape[0] rows")
    if not np.isfinite(Om2).all():
        raise ValueError("Omega: non-finite values")
    if dev == "cuda":
        Y = np.asarray(_engine._get_cuda_module().kernel_matmul(
            XA, np.asfortranarray(Om2), None if X_B is None else XB, kernel, gamma, kt,
            compute_dtype=compute_dtype))
    elif _native() is not None:
        Y = np.asarray(_native().kernel_matmul(XA, np.asfortranarray(Om2),
                                               None if X_B is None else XB, kernel, gamma, kt))
    else:
        Y = _np_kernel_matmul(kernel, XA, XB, gamma, Om2, kt, X_B is None)
    return Y[:, 0] if vec else Y


def implicit_nystrom_fit(
    X, *, kernel: KernelName = "rbf", gamma: float = 0.05, rank: int = 64,
    oversample: int = 16, power_iters: int = 0, shift_eps: float = 1e-12, seed: int = 42,
    k_tile: int = 1024, device: Literal["cpu", "cuda"] = "cpu",
    compute_dtype: Literal["float64", "float32"] = "float64",
) -> NystromFactors:
    """Randomized Nystrom factors (U, Lambda, shift_used) of the PSD kernel matrix K(X, X)."""
    dev = _resolve_device(device)
    compute_dtype, np_dtype = _compute_dtype_name(compute_dtype, dev)
    kernel, gamma = _check_kernel(kernel, gamma)
    kt = _check_k_tile(k_tile)
    rank, oversample, power_iters = int(rank), int(oversample), int(power_iters)
    if rank < 1 or oversample < 0 or power_iters < 0:
        raise ValueError("rank must be >= 1, oversample >= 0 and power_iters >= 0")
    se = float(shift_eps)
    if not math.isfinite(se) or se < 0.0:
        raise ValueError("shift_eps must be finite and >= 0")
    sd = int(seed)
    if not 0 <= sd < 2**64:
        raise ValueError("seed must be in [0, 2**64)")
    Xa = _as_features(X, dtype=np_dtype if dev == "cuda" else np.float64)
    if dev == "cuda":
        U, L, nu = _engine._get_cuda_module().nystrom_fit(
            Xa, kernel, gamma, rank, oversample, power_iters, se, sd, kt,
            compute_dtype=compute_dtype)
        return NystromFactors(np.asarray(U), np.asarray(L), float(nu))
    if _native() is not None:
        U, L, nu = _native().nystrom_fit(Xa, kernel, gamma, rank, oversample, power_iters, se, sd, kt)
        return NystromFactors(np.asarray(U), np.asarray(L), float(nu))
    return _np_nystrom_fit(Xa, kernel, gamma, rank, oversample, power_iters, se, sd, kt)


class RecycledSubspace:
    """Orthonormal basis of recent solutions, for the `Z` argument of the PCG solvers.

    For a sequence of related systems, call ``add`` with each solution and pass ``Z=recycled.Z`` to the
    next solve. It then starts from the best combination of the earlier solutions instead of from 0.
    Solutions are kept by recency, at most `max_rank` columns of them.
    """

    def __init__(self, max_rank: int = 8):
        self.max_rank = operator.index(max_rank)
        if self.max_rank < 1:
            raise ValueError("max_rank must be >= 1")
        self._history: np.ndarray | None = None   # unit columns, newest first
        self._basis: np.ndarray | None = None

    def __len__(self) -> int:
        """Number of stored solutions."""
        return 0 if self._history is None else self._history.shape[1]

    def add(self, solution) -> None:
        """Record a solution: an array (n,) or (n, num_rhs), or a PcgResult / BatchedPcgResult."""
        a = solution.alpha if isinstance(solution, (PcgResult, BatchedPcgResult)) else solution
        a = np.asarray(a, dtype=np.float64)
        a = a[:, None] if a.ndim == 1 else a
        if a.ndim != 2 or a.shape[0] < 1 or not np.isfinite(a).all():
            raise ValueError("solution must be a finite array of shape (n,) or (n, num_rhs)")
        if self._history is not None and a.shape[0] != self._history.shape[0]:
            raise ValueError(f"solution has {a.shape[0]} rows, expected {self._history.shape[0]}; "
                             "call clear() before changing the problem size")
        norms = _safe_col_norms(a)
        if not (norms > 0.0).any():
            return
        new = a[:, norms > 0.0] / norms[norms > 0.0]
        kept = new if self._history is None else np.hstack([new, self._history])
        self._history, self._basis = kept[:, :self.max_rank].copy(), None

    def clear(self) -> None:
        """Forget every solution."""
        self._history = self._basis = None

    @property
    def Z(self) -> np.ndarray | None:
        """Orthonormal basis (n, r), or None while nothing is stored."""
        if self._basis is None and self._history is not None:
            self._basis = _span_basis(self._history)
        return self._basis


def _prep_start(x0, Z, shape):
    n, num_rhs = shape
    if x0 is not None:
        x0 = np.asfortranarray(x0, dtype=np.float64)
        if x0.shape != (n, num_rhs) or not np.isfinite(x0).all():
            raise ValueError("x0 must be finite and have the shape of the right-hand side")
    if Z is not None:
        Z = np.asarray(Z, dtype=np.float64)
        Z = Z[:, None] if Z.ndim == 1 else Z
        if Z.ndim != 2 or Z.shape[0] != n or not np.isfinite(Z).all():
            raise ValueError("Z must be a finite array with X.shape[0] rows")
        Z = _span_basis(Z)
    return x0, Z if Z is not None and Z.shape[1] else None


def _prep_pcg(X, B, lam, kernel, gamma, factors, tol, max_iters, k_tile):
    kernel, gamma = _check_kernel(kernel, gamma)
    kt = _check_k_tile(k_tile)
    Xa = _as_features(X)
    n = Xa.shape[0]
    lam = float(lam)
    if not math.isfinite(lam) or lam < 0.0:
        raise ValueError("lam must be finite and >= 0")
    tol = float(tol)
    if not math.isfinite(tol) or tol < 0.0:
        raise ValueError("tol must be finite and >= 0")
    max_iters = int(max_iters)
    if max_iters < 0:
        raise ValueError("max_iters must be >= 0")
    Bm = np.asarray(B, dtype=np.float64)
    if Bm.ndim != 2 or Bm.shape[0] != n or Bm.shape[1] < 1:
        raise ValueError("right-hand side must have X.shape[0] rows and >= 1 column")
    if not np.isfinite(Bm).all():
        raise ValueError("right-hand side: non-finite values")
    U = L = None
    if factors is not None:
        U = np.asarray(factors[0], dtype=np.float64)
        L = np.asarray(factors[1], dtype=np.float64).ravel()
        if U.ndim != 2 or U.shape[0] != n or L.shape[0] != U.shape[1]:
            raise ValueError("factors do not match X (U must be n x k, Lambda length k)")
        if not (np.isfinite(U).all() and np.isfinite(L).all()):
            raise ValueError("factors: non-finite values")
        if (L < 0.0).any():
            raise ValueError("factors: Lambda must be >= 0")
    return Xa, np.asfortranarray(Bm), lam, kernel, gamma, U, L, tol, max_iters, kt


def nystrom_pcg_solve_batched(
    X, B, lam: float, *, kernel: KernelName = "rbf", gamma: float = 0.05,
    factors: NystromFactors | None = None, tol: float = 1e-8, max_iters: int = 200,
    k_tile: int = 1024, device: Literal["cpu", "cuda"] = "cpu", x0=None, Z=None,
) -> BatchedPcgResult:
    """Solve (K + lam I) Alpha = B column-wise with per-column convergence masking.

    Every reported residual is recomputed from the returned Alpha (one extra kernel product), so
    CONVERGED means the true relative residual is <= tol. A column that only met tol on CG's
    running estimate restarts from its true residual, within max_iters. If tol is below what
    float64 can reach for this K + lam I, the status is MAX_ITERS with the residual achieved.

    `x0` (shaped like B) is a starting guess. `Z` (n x r) is a recycled basis, from which the solver adds
    the Galerkin step ``Z (Z^T A Z)^-1 Z^T (B - A x0)`` with A = K + lam I. Each is used per column, and
    only if it lowers the true residual; otherwise that column starts from 0, as without them.
    """
    dev = _resolve_device(device)
    Xa, Bm, lam, kernel, gamma, U, L, tol, max_iters, kt = _prep_pcg(
        X, B, lam, kernel, gamma, factors, tol, max_iters, k_tile)
    x0, Z = _prep_start(x0, Z, Bm.shape)
    if dev == "cuda" or _native() is not None:
        mod = _engine._get_cuda_module() if dev == "cuda" else _native()
        raw = mod.nystrom_pcg(
            Xa, kernel, gamma, lam, Bm,
            None if U is None else (np.asfortranarray(U) if dev == "cuda" else U), L, tol, max_iters, kt,
            x0=x0, Z=Z)
        if len(raw) == 7:
            A, it, rel, ci, cr, st, cs = raw
            status = PcgStatus(int(st))
            col_status = tuple(PcgStatus(int(x)) for x in cs)
        else:
            A, it, rel, ci, cr = raw
            cr_arr = np.asarray(cr, dtype=np.float64)
            b_zero = np.all(Bm == 0.0, axis=0)
            col_status = tuple(
                PcgStatus.ZERO_RHS if b_zero[j]
                else (PcgStatus.CONVERGED if cr_arr[j] <= tol else PcgStatus.MAX_ITERS)
                for j in range(Bm.shape[1])
            )
            if any(s == PcgStatus.MAX_ITERS for s in col_status):
                status = PcgStatus.MAX_ITERS
            elif all(s == PcgStatus.ZERO_RHS for s in col_status):
                status = PcgStatus.ZERO_RHS
            else:
                status = PcgStatus.CONVERGED
        return BatchedPcgResult(np.asarray(A), int(it), float(rel),
                                np.asarray(ci, dtype=np.int64), np.asarray(cr, dtype=np.float64),
                                status, col_status)
    return _np_pcg_batched(Xa, kernel, gamma, lam, np.array(Bm), U, L, tol, max_iters, kt, x0, Z)


def nystrom_pcg_solve(
    X, b, lam: float, *, kernel: KernelName = "rbf", gamma: float = 0.05,
    factors: NystromFactors | None = None, tol: float = 1e-8, max_iters: int = 200,
    k_tile: int = 1024, device: Literal["cpu", "cuda"] = "cpu", x0=None, Z=None,
) -> PcgResult:
    """Solve (K + lam I) alpha = b with the Nystrom preconditioner (single RHS).

    `x0` (n,) and `Z` (n x r) start the solve as in ``nystrom_pcg_solve_batched``.
    """
    bv = np.asarray(b, dtype=np.float64)
    if bv.ndim != 1:
        raise ValueError("b must be 1-D (use nystrom_pcg_solve_batched for multiple RHS)")
    if x0 is not None:
        x0 = np.asarray(x0, dtype=np.float64)
        if x0.shape != bv.shape:
            raise ValueError("x0 must have the shape of b")
        x0 = x0[:, None]
    r = nystrom_pcg_solve_batched(X, bv[:, None], lam, kernel=kernel, gamma=gamma, factors=factors,
                                  tol=tol, max_iters=max_iters, k_tile=k_tile, device=device, x0=x0, Z=Z)
    return PcgResult(r.alpha[:, 0].copy(), r.iters, r.rel_residual, r.status)


def implicit_kernel_predict(
    X_test, X_train, alpha, *, kernel: KernelName = "rbf", gamma: float = 0.05,
    k_tile: int = 1024, device: Literal["cpu", "cuda"] = "cpu",
    compute_dtype: Literal["float64", "float32"] = "float64",
) -> np.ndarray:
    """Yhat = K(X_test, X_train) @ alpha. Strict: alpha must have exactly X_train.shape[0] rows."""
    dev = _resolve_device(device)
    compute_dtype, np_dtype = _compute_dtype_name(compute_dtype, dev)
    kernel, gamma = _check_kernel(kernel, gamma)
    kt = _check_k_tile(k_tile)
    feature_dtype = np_dtype if dev == "cuda" else np.float64
    Xt = _as_features(X_test, "X_test", dtype=feature_dtype)
    Xr = _as_features(X_train, "X_train", dtype=feature_dtype)
    if dev == "cuda" and (Xt.ndim != 2 or Xt.shape[0] < 1 or Xt.shape[1] < 1):
        raise ValueError("X_test must be a non-empty 2-D array")
    if dev == "cuda" and (Xr.ndim != 2 or Xr.shape[0] < 1 or Xr.shape[1] < 1):
        raise ValueError("X_train must be a non-empty 2-D array")
    if dev == "cuda" and (not np.isfinite(Xt).all() or not np.isfinite(Xr).all()):
        raise ValueError("features: non-finite values")
    if Xt.shape[1] != Xr.shape[1]:
        raise ValueError("X_test and X_train must have the same number of features")
    a = np.asarray(alpha, dtype=np_dtype if dev == "cuda" else np.float64)
    vec = a.ndim == 1
    a2 = a[:, None] if vec else a
    if a2.ndim != 2 or a2.shape[0] != Xr.shape[0]:
        raise ValueError("alpha must have exactly X_train.shape[0] rows")
    if not np.isfinite(a2).all():
        raise ValueError("alpha: non-finite values")
    if dev == "cuda":
        Y = np.asarray(_engine._get_cuda_module().kernel_predict(Xt, Xr, kernel, gamma,
            np.asfortranarray(a2), kt, compute_dtype=compute_dtype))
    elif _native() is not None:
        Y = np.asarray(_native().kernel_predict(Xt, Xr, kernel, gamma, np.asfortranarray(a2), kt))
    else:
        Y = _np_kernel_matmul(kernel, Xt, Xr, gamma, a2, kt, False)
    return Y[:, 0] if vec else Y
