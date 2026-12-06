"""Track 1.6: implicit-kernel randomized Nystrom + Nystrom-preconditioned CG.

Never materializes the n x n kernel matrix: K(X_A, X_B) is evaluated in k_tile x k_tile tiles
(symmetric half-work path when X_B is X_A). Same algorithm on every backend:

* ``device="cpu"`` + native backend : ``hsk_native`` (``native/nystrom_cpu.hpp``), GIL released.
* ``device="cpu"`` + ``HSK_BACKEND=numpy`` : pure NumPy/SciPy port below.
* ``device="cuda"`` : ``hsk_cuda`` (``native/hsk_cuda.cuh`` Section 5); raises ``RuntimeError``
  with build instructions when the CUDA extension is not installed.

Nystrom (Frangella-Tropp-Udell 2023): Omega = orth(G) with G from the stateless SplitMix64
Box-Muller generator (bit-identical to C++/CUDA), Y = K Omega, nu = max(1e-14, shift_eps*||Y||_F),
Y_nu = Y + nu Omega, B = Omega^T Y_nu = R^T R (adaptive jitter applied to B *and* Y_nu),
C = Y_nu R^-1 = U S V^T, K ~= U diag(max(0, S^2 - nu)) U^T.

PCG preconditioner: P^-1 = (lambda_k + lam) U (Lambda + lam I)^-1 U^T + (I - U U^T).
"""
from __future__ import annotations

import math
from typing import Literal, NamedTuple

import numpy as np
import scipy.linalg as sla

from . import engine as _engine
from .engine import fill_gaussian_splitmix64

KernelName = Literal["rbf", "linear", "cosine"]
_KERNELS = ("rbf", "linear", "cosine")

__all__ = [
    "NystromFactors", "PcgResult", "BatchedPcgResult",
    "implicit_kernel_matmul", "implicit_nystrom_fit",
    "nystrom_pcg_solve", "nystrom_pcg_solve_batched", "implicit_kernel_predict",
]


class NystromFactors(NamedTuple):
    U: np.ndarray          # n x k, orthonormal columns
    Lambda: np.ndarray     # k, descending, >= 0
    shift_used: float      # nu_base + applied Cholesky jitter


class PcgResult(NamedTuple):
    alpha: np.ndarray
    iters: int
    rel_residual: float


class BatchedPcgResult(NamedTuple):
    alpha: np.ndarray            # n x num_rhs
    iters: int
    rel_residual: float          # max over columns
    col_iters: np.ndarray        # per-column iterations
    col_rel_residual: np.ndarray # per-column ||r_j|| / ||b_j||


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


def _as_features(X, name: str = "X") -> np.ndarray:
    a = np.ascontiguousarray(X, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] < 1 or a.shape[1] < 1:
        raise ValueError(f"{name} must be a non-empty 2-D array (rows x d)")
    if not np.isfinite(a).all():
        raise ValueError(f"{name}: non-finite feature values")
    return a


def _check_k_tile(k_tile: int) -> int:
    kt = int(k_tile)
    if kt < 1:
        raise ValueError("k_tile must be >= 1")
    return kt


# ----------------------------------------------------------------------------
# NumPy reference implementation (mirrors native/nystrom_cpu.hpp line for line)
# ----------------------------------------------------------------------------
def _gram_to_kernel(G: np.ndarray, kernel: str, na, nb, gamma: float) -> np.ndarray:
    if kernel == "linear":
        return G
    if kernel == "rbf":
        d2 = np.maximum(0.0, na[:, None] + nb[None, :] - 2.0 * G)
        return np.exp(-gamma * d2)
    denom = np.sqrt(na[:, None] * nb[None, :])
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(denom > 1e-30, G / np.where(denom > 1e-30, denom, 1.0), 0.0)


def _np_kernel_matmul(kernel, XA, XB, gamma, Om, k_tile, symmetric):
    m, n = XA.shape[0], XB.shape[0]
    Y = np.zeros((m, Om.shape[1]), dtype=np.float64)
    if Om.shape[1] == 0:
        return Y
    na = np.einsum("ij,ij->i", XA, XA) if kernel != "linear" else None
    nb = (na if symmetric else np.einsum("ij,ij->i", XB, XB)) if kernel != "linear" else None
    for i0 in range(0, m, k_tile):
        i1 = min(m, i0 + k_tile)
        j_start = i0 if symmetric else 0
        for j0 in range(j_start, n, k_tile):
            j1 = min(n, j0 + k_tile)
            G = XA[i0:i1] @ XB[j0:j1].T
            G = _gram_to_kernel(G, kernel, None if na is None else na[i0:i1],
                                None if nb is None else nb[j0:j1], gamma)
            Y[i0:i1] += G @ Om[j0:j1]
            if symmetric and j0 > i0:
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
    for _ in range(power_iters):
        Om = _orth(_np_kernel_matmul(kernel, X, X, gamma, Om, k_tile, True))
    Y = _np_kernel_matmul(kernel, X, X, gamma, Om, k_tile, True)
    nu_base = max(1e-14, shift_eps * float(np.linalg.norm(Y)))
    Y += nu_base * Om
    B = Om.T @ Y
    B = 0.5 * (B + B.T)

    jitter = applied = 0.0
    R = None
    for attempt in range(4):
        Bj = B
        if attempt > 0:
            jitter = max(1e-12, nu_base) if attempt == 1 else jitter * 100.0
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


def _np_pcg_batched(X, kernel, gamma, lam, B, U, Lam, tol, max_iters, k_tile):
    n, num_rhs = B.shape
    use_pc = U is not None and U.shape[1] > 0
    if use_pc:
        mu = max(0.0, float(Lam[-1])) + lam
        denom = Lam + lam
        with np.errstate(divide="ignore", invalid="ignore"):
            pc_scale = np.where(denom > 0.0, mu / np.where(denom > 0.0, denom, 1.0) - 1.0, 0.0)

    def precond(Rm):
        if not use_pc:
            return Rm.copy()
        T = U.T @ Rm
        T *= pc_scale[:, None]
        return Rm + U @ T

    Alpha = np.zeros((n, num_rhs), dtype=np.float64)
    b_norm = _safe_col_norms(B)
    # Normalize columns so r^T z cannot underflow/overflow at extreme scales; rescale at the end.
    R = B / np.where(b_norm > 0.0, b_norm, 1.0)
    active = b_norm > 0.0
    col_iters = np.zeros(num_rhs, dtype=np.int64)
    col_rel = np.where(active, 1.0, 0.0)
    if not active.any():
        return BatchedPcgResult(Alpha, 0, 0.0, col_iters, col_rel)

    Z = precond(R)
    P = Z.copy()
    rz_old = np.einsum("ij,ij->j", R, Z)
    rz_init = np.abs(rz_old)
    iters, rel = 0, 1.0
    for it in range(1, max_iters + 1):
        active &= ~((rz_init == 0.0) | (np.abs(rz_old) <= 1e-30 * rz_init))
        if not active.any():
            break
        Ap = _np_kernel_matmul(kernel, X, X, gamma, P, k_tile, True) + lam * P
        pAp = np.einsum("ij,ij->j", P, Ap)
        active &= (pAp > 0.0) & np.isfinite(pAp)
        if not active.any():
            break
        step = np.where(active, rz_old / np.where(active, pAp, 1.0), 0.0)
        Alpha += P * step
        R -= Ap * step
        iters = it
        cur = np.linalg.norm(R, axis=0)
        col_rel = np.where(active, cur, col_rel)
        col_iters = np.where(active, it, col_iters)
        active &= ~(col_rel <= tol)
        rel = float(col_rel.max())
        if not active.any():
            break
        Z = precond(R)
        rz_new = np.einsum("ij,ij->j", R, Z)
        beta = np.where(active, rz_new / np.where(active, rz_old, 1.0), 0.0)
        P = np.where(active[None, :], Z + P * beta, P)
        rz_old = np.where(active, rz_new, rz_old)
    Alpha *= b_norm[None, :]
    return BatchedPcgResult(Alpha, int(iters), float(rel), col_iters, col_rel)


# ----------------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------------
def implicit_kernel_matmul(
    X_A, Omega, X_B=None, *, kernel: KernelName = "rbf", gamma: float = 0.05,
    k_tile: int = 1024, device: Literal["cpu", "cuda"] = "cpu",
) -> np.ndarray:
    """Y = K(X_A, X_B) @ Omega without forming K. X_B=None uses the symmetric half-work path."""
    dev = _resolve_device(device)
    kernel, gamma = _check_kernel(kernel, gamma)
    kt = _check_k_tile(k_tile)
    XA = _as_features(X_A, "X_A")
    XB = XA if X_B is None else _as_features(X_B, "X_B")
    if XB.shape[1] != XA.shape[1]:
        raise ValueError("X_A and X_B must have the same number of features")
    Om = np.asarray(Omega, dtype=np.float64)
    vec = Om.ndim == 1
    Om2 = Om[:, None] if vec else Om
    if Om2.ndim != 2 or Om2.shape[0] != XB.shape[0]:
        raise ValueError("Omega must have X_B.shape[0] rows")
    if not np.isfinite(Om2).all():
        raise ValueError("Omega: non-finite values")
    if dev == "cuda":
        Y = np.asarray(_engine._get_cuda_module().kernel_matmul(
            XA, np.asfortranarray(Om2), None if X_B is None else XB, kernel, gamma, kt))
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
) -> NystromFactors:
    """Randomized Nystrom factors (U, Lambda, shift_used) of the PSD kernel matrix K(X, X)."""
    dev = _resolve_device(device)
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
    Xa = _as_features(X)
    if dev == "cuda":
        U, L, nu = _engine._get_cuda_module().nystrom_fit(
            Xa, kernel, gamma, rank, oversample, power_iters, se, sd, kt)
        return NystromFactors(np.asarray(U), np.asarray(L), float(nu))
    if _native() is not None:
        U, L, nu = _native().nystrom_fit(Xa, kernel, gamma, rank, oversample, power_iters, se, sd, kt)
        return NystromFactors(np.asarray(U), np.asarray(L), float(nu))
    return _np_nystrom_fit(Xa, kernel, gamma, rank, oversample, power_iters, se, sd, kt)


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
    return Xa, np.asfortranarray(Bm), lam, kernel, gamma, U, L, tol, max_iters, kt


def nystrom_pcg_solve_batched(
    X, B, lam: float, *, kernel: KernelName = "rbf", gamma: float = 0.05,
    factors: NystromFactors | None = None, tol: float = 1e-8, max_iters: int = 200,
    k_tile: int = 1024, device: Literal["cpu", "cuda"] = "cpu",
) -> BatchedPcgResult:
    """Solve (K + lam I) Alpha = B column-wise with per-column convergence masking."""
    dev = _resolve_device(device)
    Xa, Bm, lam, kernel, gamma, U, L, tol, max_iters, kt = _prep_pcg(
        X, B, lam, kernel, gamma, factors, tol, max_iters, k_tile)
    if dev == "cuda" or _native() is not None:
        mod = _engine._get_cuda_module() if dev == "cuda" else _native()
        A, it, rel, ci, cr = mod.nystrom_pcg(
            Xa, kernel, gamma, lam, Bm,
            None if U is None else np.asfortranarray(U), L, tol, max_iters, kt)
        return BatchedPcgResult(np.asarray(A), int(it), float(rel),
                                np.asarray(ci, dtype=np.int64), np.asarray(cr, dtype=np.float64))
    return _np_pcg_batched(Xa, kernel, gamma, lam, np.array(Bm), U, L, tol, max_iters, kt)


def nystrom_pcg_solve(
    X, b, lam: float, *, kernel: KernelName = "rbf", gamma: float = 0.05,
    factors: NystromFactors | None = None, tol: float = 1e-8, max_iters: int = 200,
    k_tile: int = 1024, device: Literal["cpu", "cuda"] = "cpu",
) -> PcgResult:
    """Solve (K + lam I) alpha = b with the Nystrom preconditioner (single RHS)."""
    bv = np.asarray(b, dtype=np.float64)
    if bv.ndim != 1:
        raise ValueError("b must be 1-D (use nystrom_pcg_solve_batched for multiple RHS)")
    r = nystrom_pcg_solve_batched(X, bv[:, None], lam, kernel=kernel, gamma=gamma, factors=factors,
                                  tol=tol, max_iters=max_iters, k_tile=k_tile, device=device)
    return PcgResult(r.alpha[:, 0].copy(), r.iters, r.rel_residual)


def implicit_kernel_predict(
    X_test, X_train, alpha, *, kernel: KernelName = "rbf", gamma: float = 0.05,
    k_tile: int = 1024, device: Literal["cpu", "cuda"] = "cpu",
) -> np.ndarray:
    """Yhat = K(X_test, X_train) @ alpha. Strict: alpha must have exactly X_train.shape[0] rows."""
    dev = _resolve_device(device)
    kernel, gamma = _check_kernel(kernel, gamma)
    kt = _check_k_tile(k_tile)
    Xt = _as_features(X_test, "X_test")
    Xr = _as_features(X_train, "X_train")
    if Xt.shape[1] != Xr.shape[1]:
        raise ValueError("X_test and X_train must have the same number of features")
    a = np.asarray(alpha, dtype=np.float64)
    vec = a.ndim == 1
    a2 = a[:, None] if vec else a
    if a2.ndim != 2 or a2.shape[0] != Xr.shape[0]:
        raise ValueError("alpha must have exactly X_train.shape[0] rows")
    if not np.isfinite(a2).all():
        raise ValueError("alpha: non-finite values")
    if dev == "cuda":
        Y = np.asarray(_engine._get_cuda_module().kernel_predict(Xt, Xr, kernel, gamma,
                                                                 np.asfortranarray(a2), kt))
    elif _native() is not None:
        Y = np.asarray(_native().kernel_predict(Xt, Xr, kernel, gamma, np.asfortranarray(a2), kt))
    else:
        Y = _np_kernel_matmul(kernel, Xt, Xr, gamma, a2, kt, False)
    return Y[:, 0] if vec else Y
