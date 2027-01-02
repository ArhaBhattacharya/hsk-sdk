"""PyTorch adapters (differentiable kernels and SPD solves, model compression, PiSSA, warmstart datasets, SparseStack activation sketch, EoRA)."""
from __future__ import annotations

import copy
import math
import operator
import warnings
from contextlib import nullcontext
from functools import partial
from typing import Iterable, Literal, NamedTuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import IterableDataset, get_worker_info

from .. import nystrom as ny
from ..engine import fill_gaussian_splitmix64
from ..nystrom import _PCG_MAX_RESTARTS, PcgStatus
from ._ids import IdLedger

__all__ = [
    "rbf_kernel_matmul",
    "rbf_kernel_solve",
    "spd_solve",
    "SpdSolveError",
    "SpdSolveInfo",
    "compress_model_energy_budget",
    "init_pissa_adapter",
    "HSKSparseIterableDataset",
    "build_warmstart_projection",
    "TorchSparseStackActivationSketch",
    "eora_quant_repair",
]


def _from_device_tensor(value):
    return torch.from_dlpack(value)


# Every tensor passed to hsk_cuda or the native engine goes through one of these two. DLPack refuses a
# tensor that requires grad, even under no_grad, and tensors saved by autograd still do in backward().
def _row_major(t: torch.Tensor | None) -> torch.Tensor | None:
    return None if t is None else t.detach().contiguous()


def _col_major(t: torch.Tensor | None) -> torch.Tensor | None:
    return None if t is None else t.detach().mT.contiguous().mT


def _call_cuda(fn, X: torch.Tensor, *args, **kwargs):
    """Call an hsk_cuda function with the device of `X` current: PyTorch exports no tensors of other devices."""
    with torch.cuda.device(X.device) if X.is_cuda else nullcontext():
        return fn(X, *args, **kwargs)


def _autocast_off(device: torch.device):
    dev = device.type if device.type in ("cuda", "cpu") else "cpu"
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(dev, enabled=False)
    if hasattr(torch, "autocast"):
        return torch.autocast(device_type=dev, enabled=False)
    return nullcontext()


class RBFKernelMatmul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, X_A, Omega, X_B, gamma, self_kernel: bool, k_tile: int):
        from hsk import engine
        cuda = engine._get_cuda_module()
        xa, omega = _row_major(X_A), _col_major(Omega)
        xb = None if self_kernel else _row_major(X_B)
        gamma_value = float(gamma.detach().item())
        out = _call_cuda(
            cuda.kernel_matmul, xa, omega, xb, "rbf", gamma_value, int(k_tile),
            return_device=True, compute_dtype="float32" if xa.dtype == torch.float32 else "float64")
        ctx.cuda = cuda
        ctx.self_kernel = bool(self_kernel)
        ctx.k_tile = int(k_tile)
        # The value, not the tensor: changing gamma in place before backward() must not change the VJP.
        ctx.gamma_value = gamma_value
        ctx.gamma_dtype, ctx.gamma_device = gamma.dtype, gamma.device
        ctx.save_for_backward(xa, omega, None if X_B is None else X_B.detach())
        out_t = _from_device_tensor(out)
        return out_t

    @staticmethod
    def backward(ctx, grad_output):
        # Grad mode is only on here under create_graph=True. once_differentiable misses the case where
        # the loss has other differentiable terms, and the second derivative is then silently wrong.
        if torch.is_grad_enabled():
            raise RuntimeError(
                "double backward is not supported by the CUDA RBF kernel; use create_graph=False, "
                "or CPU tensors, whose PyTorch path supports higher derivatives")
        xa, omega, xb_saved = ctx.saved_tensors
        xa, omega, h = _row_major(xa), _col_major(omega), _col_major(grad_output)
        xb = None if ctx.self_kernel else _row_major(xb_saved)
        dtype = "float32" if xa.dtype == torch.float32 else "float64"
        da, db, dom, dg = _call_cuda(
            ctx.cuda.rbf_vjp, xa, omega, h, xb, ctx.gamma_value, ctx.k_tile,
            compute_dtype=dtype, return_device=True)
        da_t = _from_device_tensor(da)
        db_t = None if db is None else _from_device_tensor(db)
        dom_t = _from_device_tensor(dom)
        dg_t = torch.as_tensor(dg, dtype=ctx.gamma_dtype, device=ctx.gamma_device)
        return da_t, dom_t, db_t if not ctx.self_kernel else None, dg_t, None, None


def rbf_kernel_matmul(X_A: torch.Tensor, Omega: torch.Tensor, X_B: torch.Tensor | None = None,
                      *, gamma: float | torch.Tensor = 0.05, k_tile: int = 1024) -> torch.Tensor:
    """Compute ``exp(-gamma ||x-y||²) @ Omega`` with PyTorch gradients.

    CUDA tensors use the ``hsk_cuda`` kernel, which supports first-order gradients only; its errors,
    including out-of-memory, reach the caller. Other inputs, and CUDA tensors when the extension is
    not installed, use plain PyTorch in tiles of at most ``k_tile x k_tile``.
    """
    k_tile = operator.index(k_tile)
    if k_tile < 1:
        raise ValueError("k_tile must be >= 1")
    if X_A.ndim != 2 or Omega.ndim not in (1, 2):
        raise ValueError("X_A must be 2-D and Omega must be 1-D or 2-D")
    self_kernel = X_B is None
    xb = X_A if self_kernel else X_B
    if xb.ndim != 2 or xb.shape[1] != X_A.shape[1] or Omega.shape[0] != xb.shape[0]:
        raise ValueError("X_B and Omega dimensions must match X_A")
    vector = Omega.ndim == 1
    om = Omega[:, None] if vector else Omega
    gamma_t = gamma if isinstance(gamma, torch.Tensor) else torch.tensor(float(gamma), dtype=X_A.dtype, device=X_A.device)
    if gamma_t.numel() != 1:
        raise ValueError("gamma must be a Python float or scalar tensor")
    can_cuda = (
        X_A.is_cuda and Omega.is_cuda and xb.is_cuda
        and X_A.dtype in (torch.float32, torch.float64)
        and Omega.dtype == X_A.dtype and xb.dtype == X_A.dtype
        and X_A.device == Omega.device == xb.device
    )
    if can_cuda:
        from hsk import engine
        try:
            engine._get_cuda_module()
        except RuntimeError:  # extension not installed
            can_cuda = False
    if can_cuda:
        # Outside the try: a kernel error must not turn into a silent dense fallback.
        out = RBFKernelMatmul.apply(X_A, om, xb, gamma_t.reshape(()), self_kernel, k_tile)
    else:
        out = _rbf_matmul_torch(X_A, om, xb, gamma_t, k_tile)
    return out[:, 0] if vector else out


def _rbf_matmul_torch(X_A, Omega, X_B, gamma, k_tile: int = 1024):
    """RBF product in plain PyTorch, k_tile² kernel entries at a time (autograd keeps all m x n)."""
    dtype = torch.promote_types(X_A.dtype, X_B.dtype)
    wide = torch.promote_types(dtype, torch.float32)
    # A common shift leaves distances alone and keeps ||x||² + ||y||² - 2xy accurate far from the origin.
    shift = X_B.detach().to(wide).mean(dim=0)
    xa, xb = X_A.to(wide) - shift, X_B.to(wide) - shift
    na, nb = (xa * xa).sum(dim=1, keepdim=True), (xb * xb).sum(dim=1)
    rows = []
    for i in range(0, xa.shape[0], k_tile):
        acc = 0.0
        for j in range(0, xb.shape[0], k_tile):
            with _autocast_off(xa.device):  # a half-precision product would cancel to noise here
                dist2 = na[i:i + k_tile] + nb[j:j + k_tile] - 2.0 * (xa[i:i + k_tile] @ xb[j:j + k_tile].mT)
            acc = acc + torch.exp(-gamma * dist2).to(dtype) @ Omega[j:j + k_tile]
        rows.append(acc)
    return torch.cat(rows)


# ---------------------------------------------------------------------------
# Differentiable SPD solves
# ---------------------------------------------------------------------------
class SpdSolveInfo(NamedTuple):
    """Outcome of the forward solve. Residuals are true ones, ``||b_j - (A + mu I) x_j|| / ||b_j||``."""
    status: PcgStatus
    iters: int
    rel_residual: float
    col_status: tuple[PcgStatus, ...]
    col_iters: tuple[int, ...]
    col_rel_residual: tuple[float, ...]
    factors: tuple[torch.Tensor, torch.Tensor] | None   # (U, Lambda) of A, to reuse as `factors`


class SpdSolveError(RuntimeError):
    """A forward or adjoint solve did not reach `tol`. ``info`` is that solve's ``SpdSolveInfo``."""

    def __init__(self, message: str, info: SpdSolveInfo):
        super().__init__(message)
        self.info = info


def _col_norms(M: torch.Tensor) -> torch.Tensor:
    """Column 2-norms whose squares cannot overflow or vanish."""
    peak = M.abs().amax(dim=0)
    safe = torch.where(peak > 0, peak, torch.ones_like(peak))
    return peak * torch.linalg.vector_norm(M / safe, dim=0)


def _torch_span_basis(Z: torch.Tensor) -> torch.Tensor | None:
    """Orthonormal basis of span(Z) without directions that are dependent to rounding. None if empty."""
    norms = _col_norms(Z)
    Z = Z[:, norms > 0] / norms[norms > 0]
    if Z.shape[1] == 0:
        return None
    U, S, _ = torch.linalg.svd(Z, full_matrices=False)
    return U[:, S > (1e-10 if Z.dtype == torch.float64 else 1e-5) * S[0]]


def _torch_nystrom(apply_a, like: torch.Tensor, mu: float, rank: int, oversample: int, seed: int):
    """Randomized Nystrom factors (U, Lambda) of a symmetric operator, or None if there is nothing to use.

    The small projected matrix also exposes operators that are not symmetric or not positive definite:
    its smallest eigenvalue is never below that of A.
    """
    n, eps = like.shape[0], torch.finfo(like.dtype).eps
    cols = min(rank + oversample, n)
    G = torch.from_numpy(fill_gaussian_splitmix64(n * cols, seed).reshape(cols, n)).to(like)
    Omega, _ = torch.linalg.qr(G.mT)
    Y = apply_a(Omega)
    H = Omega.mT @ Y
    _check_projection(H)
    w, V = torch.linalg.eigh(0.5 * (H + H.mT))
    scale = float(w.abs().max())
    if float(w[0]) + mu < -1e3 * eps * cols * scale:
        raise ValueError("the operator A + mu I is not positive definite")
    keep = w > cols * eps * scale
    if rank == 0 or not bool(keep.any()):
        return None
    U, S, _ = torch.linalg.svd(Y @ (V[:, keep] / w[keep].sqrt()), full_matrices=False)
    return U[:, :rank], S[:rank] ** 2


def _check_projection(H: torch.Tensor) -> None:
    if not bool(torch.isfinite(H).all()):
        raise ValueError("the operator returned non-finite values")
    if float((H - H.mT).abs().max()) > math.sqrt(torch.finfo(H.dtype).eps) * float(H.abs().max()):
        raise ValueError("the operator is not symmetric")


def _torch_pcg(apply_op, B, mu, factors, tol, max_iters, X0=None, Z0=None):
    """`hsk.nystrom`'s batched PCG for any SPD operator on any device; `Z0` must be orthonormal.

    Mirrors ``_np_pcg_batched``: guesses are used only if they lower the true residual, and only the
    true residual sets CONVERGED. Returns ``(X, iters, col_iters, col_rel, col_status)``.
    """
    num_rhs, eps = B.shape[1], torch.finfo(B.dtype).eps
    U = weight = None
    if factors is not None:
        U, Lam = factors
        floor = 1e-12 if B.dtype == torch.float64 else 1e-6
        use = Lam + mu > floor * (float(Lam.max()) + mu) if Lam.numel() else Lam > 0
        U, Lam = U[:, use], Lam[use]
        if Lam.numel():
            weight = ((Lam.min() + mu) / (Lam + mu))[:, None]
        if weight is None or float(weight.min()) < 32 * eps:
            U = None

    def precond(R):
        if U is None:
            return R.clone()
        T = U.mT @ R
        return (R - U @ T) + U @ (weight * T)

    def dots(a, b):
        return (a * b).sum(dim=0)

    b_norm = _col_norms(B)
    nonzero = b_norm > 0
    unit = torch.where(nonzero, b_norm, torch.ones_like(b_norm))
    R = B / unit
    best = torch.zeros_like(B)                       # best checked answer, in the caller's units
    rel = nonzero.to(B.dtype)                        # its true residual: 1 while the answer is 0
    warm = torch.zeros_like(nonzero)

    def consider(C):
        nonlocal best, R, rel, warm
        C = torch.where(torch.isfinite(C).all(dim=0), C, torch.zeros_like(C))
        T = B - apply_op(C)
        new = _col_norms(T) / unit
        ok = nonzero & (new < rel)
        best, R = torch.where(ok, C, best), torch.where(ok, T / unit, R)
        rel, warm = torch.where(ok, new, rel), warm | ok

    if X0 is not None:
        consider(X0)
    if Z0 is not None:
        H = Z0.mT @ apply_op(Z0)
        L, failed = torch.linalg.cholesky_ex(0.5 * (H + H.mT))
        d = L.diagonal()
        if int(failed) == 0 and float(d.min() / d.max()) ** 2 > 8 * eps * d.numel():
            consider(best + (Z0 @ torch.cholesky_solve(Z0.mT @ R, L)) * unit)

    A = best / unit                                  # running answer for the normalized columns
    active = nonzero & (~warm | (rel > tol))
    broke = torch.zeros_like(nonzero)
    col_iters = torch.zeros(num_rhs, dtype=torch.int64, device=B.device)
    iters = 0
    for cycle in range(1 + _PCG_MAX_RESTARTS):
        Z = precond(R)
        rz = dots(R, Z)
        if cycle == 0 and U is not None and bool((active & ~(torch.isfinite(rz) & (rz > 0))).any()):
            U = None                                 # lost positivity through cancellation: plain CG
            Z = R.clone()
            rz = dots(R, R)
        P, rz_init = Z, rz.abs()
        passed = torch.zeros_like(nonzero)           # met tol on the recursion
        first_iter = iters
        while iters < max_iters:
            active = active & torch.isfinite(rz) & (rz > 0) & (rz > 1e-30 * rz_init)
            if not bool(active.any()):
                break
            Ap = apply_op(P)
            pAp = dots(P, Ap)
            step = rz / pAp
            active = active & (pAp > 0) & torch.isfinite(pAp) & torch.isfinite(step)
            if not bool(active.any()):
                break
            step = torch.where(active, step, torch.zeros_like(step))
            A = A + torch.where(active, P * step, torch.zeros_like(P))
            R = R - torch.where(active, Ap * step, torch.zeros_like(P))
            iters += 1
            col_iters += active
            cur = torch.linalg.vector_norm(R, dim=0)
            passed = passed | (active & (cur <= tol))
            active = active & torch.isfinite(cur) & (cur > tol)
            if not bool(active.any()):
                break
            Z = precond(R)
            rz_new = dots(R, Z)
            P = torch.where(active, Z + P * (rz_new / rz), torch.zeros_like(P))
            rz = torch.where(active, rz_new, rz)
        if cycle == 0:
            broke = nonzero & ~active & ~passed
        if iters == first_iter:
            break
        V = A * unit
        lost = ~torch.isfinite(V).all(dim=0)
        V = torch.where(lost, torch.zeros_like(V), V)
        T = B - apply_op(V)
        new = _col_norms(T) / unit
        unknown = ~torch.isfinite(new)
        broke = broke | (nonzero & (lost | unknown))
        new = torch.where(unknown, torch.full_like(new, math.inf), new)
        better = new < rel
        if cycle == 0:                               # CG's first answer is kept even if the residual grew
            better = better | (nonzero & (~warm | (col_iters > 0)))
        active = passed & ~broke & (new > tol) & ((cycle == 0) | (new <= 0.5 * rel))
        best, rel = torch.where(better, V, best), torch.where(better, new, rel)
        if iters >= max_iters or not bool(active.any()):
            break
        R = torch.where(active, T / unit, torch.zeros_like(T))

    col_rel, col_broke, col_nonzero = rel.tolist(), broke.tolist(), nonzero.tolist()
    col_status = tuple(
        PcgStatus.ZERO_RHS if not col_nonzero[j] else
        PcgStatus.CONVERGED if col_rel[j] <= tol else
        PcgStatus.BREAKDOWN if col_broke[j] else PcgStatus.MAX_ITERS for j in range(num_rhs))
    return best, iters, tuple(col_iters.tolist()), tuple(col_rel), col_status


class _SolvePlan:
    """What the forward and the adjoint solve share: operator, preconditioner, recycled basis and limits."""

    saved: int | None = None                         # how many leading tensors the adjoint reads; None: all

    def __init__(self, *, tol, max_iters, rank, oversample, seed, factors, Z, on_failure):
        self.tol, self.max_iters = tol, max_iters
        self.rank, self.oversample, self.seed = rank, oversample, seed
        self.factors, self.Z, self.on_failure = factors, Z, on_failure
        self.fitted = factors is not None
        self.info: SpdSolveInfo | None = None

    def solve(self, tensors, B, mu, x0=None, where="forward"):
        with torch.no_grad(), _autocast_off(B.device):
            X, iters, col_iters, col_rel, col_status = self._run(tensors, B, mu, x0)
        status = next((s for s in (PcgStatus.BREAKDOWN, PcgStatus.MAX_ITERS, PcgStatus.CONVERGED)
                       if s in col_status), PcgStatus.ZERO_RHS)
        info = SpdSolveInfo(status, int(iters), max(col_rel), col_status, col_iters, col_rel, self.factors)
        if status in (PcgStatus.BREAKDOWN, PcgStatus.MAX_ITERS):
            hint = ("the operator may not be positive definite" if status == PcgStatus.BREAKDOWN else
                    "raise max_iters, rank or mu" if info.iters >= self.max_iters else
                    "rounding allows no smaller residual here, so use a larger tol or mu")
            message = (f"the {where} solve stopped with {status.name} after {info.iters} iterations: relative "
                       f"residual {info.rel_residual:.3g}, tol {self.tol:.3g}; {hint}")
            if self.on_failure == "raise":
                raise SpdSolveError(message, info)
            warnings.warn(message, RuntimeWarning, stacklevel=2)
        return X, info

    def _run(self, tensors, B, mu, x0):
        apply_a = self._operator(tensors)
        if not self.fitted:
            # Without a preconditioner, a small projection still checks the operator.
            self.factors = _torch_nystrom(apply_a, B, mu, self.rank, self.oversample if self.rank else 2, self.seed)
            self.fitted = True
        return _torch_pcg(lambda V: apply_a(V) + mu * V, B, mu, self.factors, self.tol, self.max_iters, x0, self.Z)


class _DensePlan(_SolvePlan):
    def _operator(self, tensors):
        A = tensors[0]
        skew = float((A - A.mT).abs().max())
        if skew > math.sqrt(torch.finfo(A.dtype).eps) * float(A.abs().max()):
            raise ValueError("A must be symmetric")
        sym = A if skew == 0.0 else 0.5 * (A + A.mT)
        return lambda V: sym @ V

    def vjp(self, tensors, X, cotangent, needed):
        G = cotangent @ X.mT
        return (0.5 * (G + G.mT),)


class _CallablePlan(_SolvePlan):
    def __init__(self, fn, **kwargs):
        super().__init__(**kwargs)
        self.fn = fn

    def _call(self, V, tensors):
        out = self.fn(V, *tensors)
        if not isinstance(out, torch.Tensor) or out.shape != V.shape or out.dtype != V.dtype or out.device != V.device:
            raise ValueError("the operator must map an (n, k) tensor to one of the same shape, dtype and device")
        return out

    def _operator(self, tensors):
        return lambda V: self._call(V, tensors)

    def check(self, tensors, B):
        """Projection test for the operator, and a probe for gradients that would be lost silently."""
        G = torch.from_numpy(fill_gaussian_splitmix64(2 * B.shape[0], self.seed).reshape(2, -1)).to(B)
        with torch.enable_grad(), _autocast_off(B.device):
            out = self._call(G.mT, tensors)
        if out.requires_grad:
            raise ValueError("the operator uses a tensor that requires grad but is not in `params`, so its "
                             "gradient would be lost; pass it through `params`")
        _check_projection(G @ out)

    def vjp(self, tensors, X, cotangent, needed):
        with torch.enable_grad(), _autocast_off(X.device):
            leaves = [t.detach().requires_grad_(need) for t, need in zip(tensors, needed)]
            out = self._call(X, leaves)
            wanted = [t for t, need in zip(leaves, needed) if need]
            grads = iter(torch.autograd.grad(out, wanted, grad_outputs=cotangent, allow_unused=True)
                         if out.requires_grad else [None] * len(wanted))
        return tuple(next(grads) if need else None for need in needed)


class _RbfPlan(_SolvePlan):
    """K(X, X) with an RBF kernel. Solves run in float64 on the native or CUDA engine."""

    saved = 1                                        # X; gamma is kept as a float

    def __init__(self, gamma, k_tile, **kwargs):
        super().__init__(**kwargs)
        self.gamma, self.k_tile = gamma, k_tile

    def _operator(self, tensors):
        X = tensors[0].double()
        return lambda V: rbf_kernel_matmul(X, V, gamma=self.gamma, k_tile=self.k_tile)

    def _run(self, tensors, B, mu, x0):
        dtype, X, B = B.dtype, _row_major(tensors[0].double()), B.double()
        cuda = _cuda_module_or_none() if X.is_cuda else None
        if not X.is_cuda and X.device.type != "cpu" or X.is_cuda and cuda is None:
            result = super()._run((X,), B, mu, x0)
        else:
            result = self._run_engine(cuda, X, B, mu, x0)
        return (result[0].to(dtype), *result[1:])

    def _run_engine(self, cuda, X, B, mu, x0):
        """Native CPU engine when `cuda` is None."""
        X, B = _row_major(X), _col_major(B)
        x0, Z = (None if t is None else _col_major(t.double()) for t in (x0, self.Z))
        fit = dict(rank=self.rank, oversample=self.oversample, seed=self.seed, k_tile=self.k_tile)
        if not self.fitted and self.rank:
            if cuda is None:
                f = ny.implicit_nystrom_fit(X.numpy(), gamma=self.gamma, **fit)
                self.factors = torch.from_numpy(np.array(f.U)), torch.from_numpy(np.array(f.Lambda))
            else:
                U, Lam, _ = _call_cuda(cuda.nystrom_fit, X, "rbf", self.gamma, return_device=True, **fit)
                self.factors = _from_device_tensor(U), _from_device_tensor(Lam)
        self.fitted = True
        U, Lam = (None, None) if self.factors is None else (f.double() for f in self.factors)
        U, Lam = _col_major(U), _row_major(Lam)
        if cuda is None:
            r = ny.nystrom_pcg_solve_batched(
                X.numpy(), B.numpy(), mu, gamma=self.gamma, tol=self.tol, max_iters=self.max_iters, k_tile=self.k_tile,
                factors=None if U is None else ny.NystromFactors(U.numpy(), Lam.numpy(), 0.0),
                x0=None if x0 is None else x0.numpy(), Z=None if Z is None else Z.numpy())
            return (torch.from_numpy(np.array(r.alpha)), r.iters, tuple(map(int, r.col_iters)),
                    tuple(map(float, r.col_rel_residual)), r.col_status)
        alpha, iters, _, col_iters, col_rel, _, col_status = _call_cuda(
            cuda.nystrom_pcg_batched, X, "rbf", self.gamma, mu, B, U, Lam, self.tol, self.max_iters, self.k_tile,
            return_device=True, x0=x0, Z=Z)
        return (_from_device_tensor(alpha), iters, tuple(map(int, col_iters)), tuple(map(float, col_rel)),
                tuple(PcgStatus(int(s)) for s in col_status))

    def vjp(self, tensors, X, cotangent, needed):
        dtype, X, cotangent = tensors[0].dtype, X.double(), cotangent.double()
        grads = [None, None]
        with torch.enable_grad():
            leaves = [tensors[0].detach().double().contiguous().requires_grad_(needed[0]),
                      torch.tensor(self.gamma, dtype=torch.float64, device=X.device, requires_grad=needed[1])]
            wanted = [i for i in (0, 1) if needed[i]]
            features, gamma = leaves
            n = features.shape[0]
            # One row tile at a time, so the PyTorch path never holds the graph of the whole kernel.
            step = n if features.is_cuda and _cuda_module_or_none() is not None else self.k_tile
            for i in range(0, n if wanted else 0, step):
                rows = features if step >= n else features[i:i + step]
                out = rbf_kernel_matmul(rows, X, None if step >= n else features, gamma=gamma, k_tile=self.k_tile)
                for w, g in zip(wanted, torch.autograd.grad(out, [leaves[w] for w in wanted],
                                                            grad_outputs=cotangent[i:i + step])):
                    grads[w] = g if grads[w] is None else grads[w] + g
        return tuple(None if g is None else g.to(dtype) for g in grads)


class _SpdSolve(torch.autograd.Function):
    """x = (A + mu I)^-1 b. The adjoint solves with the same operator, preconditioner and residual test."""

    @staticmethod
    def forward(ctx, plan, x0, b, mu, *tensors):
        ctx.plan, ctx.mu = plan, float(mu.detach())           # values, not tensors: later in-place edits must not matter
        ctx.scalars = [(t.dtype, t.device) if t.ndim == 0 else None for t in (mu, *tensors)]
        X, plan.info = plan.solve([t.detach() for t in tensors], b.detach(), ctx.mu, x0)
        ctx.save_for_backward(X, *tensors[:plan.saved])
        return X

    @staticmethod
    def backward(ctx, grad_output):
        if torch.is_grad_enabled():
            raise RuntimeError("double backward is not supported by the SPD solves; use create_graph=False")
        # Raises if a saved tensor was edited in place. Saved leaves still require grad here.
        X, *tensors = (t.detach() for t in ctx.saved_tensors)
        _, _, need_b, need_mu, *needed = ctx.needs_input_grad
        adjoint, _ = ctx.plan.solve(tensors, grad_output.detach(), ctx.mu, where="adjoint")
        grads = ctx.plan.vjp(tensors, X, -adjoint, needed) if any(needed) else [None] * len(needed)
        g_mu = None
        if need_mu:
            dtype, device = ctx.scalars[0]
            g_mu = -(adjoint * X).sum().to(device=device, dtype=dtype)
        grads = [g if g is None or where is None else g.to(device=where[1], dtype=where[0])
                 for g, where in zip(grads, ctx.scalars[1:])]
        return None, None, adjoint if need_b else None, g_mu, *grads


def _cuda_module_or_none():
    from hsk import engine
    try:
        return engine._get_cuda_module()
    except RuntimeError:                             # extension not installed
        return None


def _scalar(value, name: str, like: torch.Tensor) -> torch.Tensor:
    t = value if isinstance(value, torch.Tensor) else torch.tensor(float(value), dtype=torch.float64)
    if t.numel() != 1 or not t.is_floating_point():
        raise ValueError(f"{name} must be a float or a scalar tensor")
    number = float(t.detach())
    if not (math.isfinite(number) and number >= 0.0):
        raise ValueError(f"{name} must be finite and >= 0")
    return t.reshape(())


def _run_solve(make_plan, b, mu, tensors, *, x0, Z, factors, rank, oversample, tol, max_iters, seed,
               on_failure, return_info, check=False):
    if not isinstance(b, torch.Tensor) or b.dtype not in (torch.float32, torch.float64):
        raise TypeError("b must be a float32 or float64 tensor")
    if b.ndim not in (1, 2) or b.numel() == 0:
        raise ValueError("b must be non-empty, with shape (n,) or (n, num_rhs)")
    n, vector = b.shape[0], b.ndim == 1
    B = b[:, None] if vector else b
    if not bool(torch.isfinite(B).all()):
        raise ValueError("b has non-finite values")
    rank, oversample, max_iters = map(operator.index, (rank, oversample, max_iters))
    if rank < 0 or oversample < 0 or max_iters < 0:
        raise ValueError("rank, oversample and max_iters must be >= 0")
    seed = operator.index(seed)
    if not 0 <= seed < 2 ** 64:
        raise ValueError("seed must be in [0, 2**64)")
    tol = (1e-10 if b.dtype == torch.float64 else 1e-5) if tol is None else float(tol)
    if not math.isfinite(tol) or tol <= 0.0:
        raise ValueError("tol must be finite and > 0")
    if on_failure not in ("raise", "warn"):
        raise ValueError("on_failure must be 'raise' or 'warn'")

    def start(value, name, shape):
        if value is None:
            return None
        t = torch.as_tensor(value).detach().to(B)
        t = t[:, None] if t.ndim == 1 else t
        if t.ndim != 2 or t.shape[0] != n or (shape is not None and t.shape != shape) or not bool(torch.isfinite(t).all()):
            raise ValueError(f"{name} must be finite and match the shape of b")
        return t

    x0 = start(x0, "x0", B.shape)
    Z = start(Z, "Z", None)
    if factors is not None:
        U, Lam = (torch.as_tensor(f).detach().to(B) for f in factors[:2])
        if U.ndim != 2 or U.shape[0] != n or Lam.shape != U.shape[1:] or not bool(
                torch.isfinite(U).all() and torch.isfinite(Lam).all() and (Lam >= 0).all()):
            raise ValueError("factors must be a finite (U, Lambda) with U of shape (n, k) and Lambda >= 0")
        factors = U, Lam
    plan = make_plan(tol=tol, max_iters=max_iters, rank=rank, oversample=oversample, seed=seed, factors=factors,
                     Z=None if Z is None else _torch_span_basis(Z), on_failure=on_failure)
    if check:
        plan.check([t.detach() for t in tensors], B.detach())
    X = _SpdSolve.apply(plan, x0, B, _scalar(mu, "mu", B), *tensors)
    X = X[:, 0] if vector else X
    return (X, plan.info) if return_info else X


def spd_solve(A, b: torch.Tensor, *, mu: float | torch.Tensor = 0.0, params: Iterable[torch.Tensor] = (),
              x0=None, Z=None, factors=None, rank: int = 64, oversample: int = 16, tol: float | None = None,
              max_iters: int = 1000, seed: int = 42, on_failure: Literal["raise", "warn"] = "raise",
              return_info: bool = False):
    """Solve ``(A + mu I) x = b`` by Nystrom-preconditioned CG, with gradients for `b`, `mu` and `A`.

    `A` is a symmetric (n, n) tensor, or a callable ``A(V, *params)`` that returns the product of a
    symmetric operator with an (n, k) tensor. The callable's differentiable tensors must go through
    `params`. ``A + mu I`` must be positive definite.

    backward() runs one more solve, ``(A + mu I) y = grad``, with the same preconditioner. Both solves are
    accepted only if the residual recomputed from the operator is <= `tol` (default 1e-10 in float64, 1e-5
    in float32) relative to the right-hand side. Otherwise they raise ``SpdSolveError``, or warn with
    ``on_failure="warn"``. For a dense `A` the gradient is symmetric.

    `x0` and `Z` start the forward solve as in ``hsk.nystrom_pcg_solve``; `Z` also starts the adjoint.
    `factors` reuses ``info.factors`` of an earlier call. With `return_info`, returns ``(x, SpdSolveInfo)``.
    """
    options = dict(x0=x0, Z=Z, factors=factors, rank=rank, oversample=oversample, tol=tol, max_iters=max_iters,
                   seed=seed, on_failure=on_failure, return_info=return_info)
    params = tuple(params)
    if not isinstance(A, torch.Tensor):
        if not callable(A):
            raise TypeError("A must be a tensor or a callable")
        if not all(isinstance(p, torch.Tensor) for p in params):
            raise TypeError("params must be tensors")
        return _run_solve(partial(_CallablePlan, A), b, mu, params, check=True, **options)
    if params:
        raise ValueError("params is only for a callable A")
    if A.ndim != 2 or A.shape[0] != A.shape[1] or not isinstance(b, torch.Tensor) or b.ndim < 1 or b.shape[0] != A.shape[0]:
        raise ValueError("A must be square, with as many rows as b")
    if A.dtype != b.dtype or A.device != b.device:
        raise ValueError("A and b must have the same dtype and device")
    if A.dtype not in (torch.float32, torch.float64):
        raise TypeError("A must be a float32 or float64 tensor")
    if not bool(torch.isfinite(A).all()):
        raise ValueError("A has non-finite values")
    if float(A.detach().diagonal().min()) + float(_scalar(mu, "mu", A).detach()) <= 0.0:
        raise ValueError("A + mu I is not positive definite: it has a diagonal entry <= 0")
    return _run_solve(_DensePlan, b, mu, (A,), **options)


def rbf_kernel_solve(X: torch.Tensor, b: torch.Tensor, mu: float | torch.Tensor, *,
                     gamma: float | torch.Tensor = 0.05, x0=None, Z=None, factors=None, rank: int = 64,
                     oversample: int = 16, tol: float | None = None, max_iters: int = 1000, k_tile: int = 1024,
                     seed: int = 42, on_failure: Literal["raise", "warn"] = "raise", return_info: bool = False):
    """Solve ``(K + mu I) x = b`` for the RBF kernel ``K_ij = exp(-gamma ||X_i - X_j||²)``.

    Differentiable in `X`, `b`, `mu` and `gamma`, without storing K. The solves run in float64 on the
    native CPU engine, or on ``hsk_cuda`` for CUDA tensors; float32 inputs are converted and the results
    converted back. Everything else is as in ``spd_solve``.
    """
    if not isinstance(X, torch.Tensor) or X.dtype not in (torch.float32, torch.float64):
        raise TypeError("X must be a float32 or float64 tensor")
    if X.ndim != 2 or X.numel() == 0 or not isinstance(b, torch.Tensor) or b.ndim < 1 or b.shape[0] != X.shape[0]:
        raise ValueError("X must be a non-empty (n, d) tensor, with as many rows as b")
    if X.device != b.device:
        raise ValueError("X and b must be on the same device")
    if not bool(torch.isfinite(X).all()):
        raise ValueError("X has non-finite values")
    k_tile = operator.index(k_tile)
    if k_tile < 1:
        raise ValueError("k_tile must be >= 1")
    gamma_t = _scalar(gamma, "gamma", X)
    return _run_solve(partial(_RbfPlan, float(gamma_t.detach()), k_tile), b, mu, (X, gamma_t), x0=x0, Z=Z,
                      factors=factors, rank=rank, oversample=oversample, tol=tol, max_iters=max_iters,
                      seed=seed, on_failure=on_failure, return_info=return_info)


def _torch_rsvd(
    W: torch.Tensor,
    rank: int,
    *,
    oversample: int = 8,
    power_iters: int = 2,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-PyTorch randomized SVD in float64 (or float32 fallback) returning U (m x r), S (r,), V (n x r)."""
    m, n = W.shape
    min_mn = min(m, n)
    r = min(int(rank), min_mn)
    l = min(r + max(0, int(oversample)), min_mn)
    work_dtype = torch.float64 if W.device.type != "mps" else torch.float32
    W_work = W.detach().to(dtype=work_dtype)

    if l >= min_mn:
        U_full, S_full, Vh_full = torch.linalg.svd(W_work, full_matrices=False)
        return U_full[:, :r], S_full[:r], Vh_full[:r, :].T

    gen = torch.Generator(device=W_work.device)
    gen.manual_seed(int(seed) & 0x7FFFFFFFFFFFFFFF)
    Omega = torch.randn((n, l), generator=gen, device=W_work.device, dtype=work_dtype)
    Y = W_work @ Omega
    Q, _ = torch.linalg.qr(Y, mode="reduced")
    for _ in range(max(0, int(power_iters))):
        Z = W_work.T @ Q
        Qz, _ = torch.linalg.qr(Z, mode="reduced")
        Y = W_work @ Qz
        Q, _ = torch.linalg.qr(Y, mode="reduced")
    B = Q.T @ W_work
    Ub, S_b, Vhb = torch.linalg.svd(B, full_matrices=False)
    U = Q @ Ub[:, :r]
    S = S_b[:r]
    V = Vhb[:r, :].T
    return U, S, V


def _tall_svd_lowrank(
    mat: torch.Tensor,
    rank: int,
    *,
    svd_method: str,
    oversample: int,
    power_iters: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Low-rank SVD in mat.dtype returning U (m x r), S (r,), Vh (r x n) via tall-oriented RSVD.

    Automatically crosses over to exact ``torch.linalg.svd(..., full_matrices=False)`` when
    ``svd_method == "exact"`` or ``rank + oversample >= 0.30 * min(m, n)`` (or ``>= min(m, n)``),
    since at high rank fractions 7 GEMMs + QRs are slower and less accurate than exact SVD.
    """
    m, n = int(mat.shape[0]), int(mat.shape[1])
    min_mn = min(m, n)
    r = min(int(rank), min_mn)
    ov = max(0, int(oversample))
    l = r + ov
    if svd_method == "exact" or l >= min_mn or l >= 0.30 * min_mn:
        U_e, S_e, Vh_e = torch.linalg.svd(mat, full_matrices=False)
        return U_e[:, :r], S_e[:r], Vh_e[:r, :]

    transposed = m < n
    A = mat.T if transposed else mat
    cols = int(A.shape[1])
    gen = torch.Generator(device=A.device)
    gen.manual_seed(int(seed) & 0x7FFFFFFFFFFFFFFF)
    Omega = torch.randn((cols, l), generator=gen, device=A.device, dtype=A.dtype)
    Y = A @ Omega
    Q, _ = torch.linalg.qr(Y, mode="reduced")
    for _ in range(max(0, int(power_iters))):
        Z = A.T @ Q
        Qz, _ = torch.linalg.qr(Z, mode="reduced")
        Y = A @ Qz
        Q, _ = torch.linalg.qr(Y, mode="reduced")
    B = Q.T @ A
    Ub, Sb, Vhb = torch.linalg.svd(B, full_matrices=False)
    U_a = Q @ Ub[:, :r]
    S_a = Sb[:r]
    Vh_a = Vhb[:r, :]
    if transposed:
        return Vh_a.T, S_a, U_a.T
    return U_a, S_a, Vh_a


def _compute_thin_whitener(
    Y: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute thin QR+SVD whitener (V_y, s_y, tr_H) without forming n x n Y^T Y."""
    s, n = int(Y.shape[0]), int(Y.shape[1])
    tr_H = (Y * Y).sum()
    if s >= n:
        _, R_y = torch.linalg.qr(Y, mode="reduced")
        _, S_y, Vh_y = torch.linalg.svd(R_y, full_matrices=False)
        V_y = Vh_y.T
    else:
        Q_y, R_y = torch.linalg.qr(Y.T, mode="reduced")
        _, S_y, Vh_ry = torch.linalg.svd(R_y.T, full_matrices=False)
        V_y = Q_y @ Vh_ry.T
    return V_y, S_y, tr_H


def _replace_submodule(root: nn.Module, qualname: str, new_mod: nn.Module) -> None:
    parts = qualname.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_mod)


def compress_model_energy_budget(
    module: nn.Module,
    target_param_ratio: float,
    *,
    include_types: tuple[type[nn.Module], ...] = (nn.Linear, nn.Embedding),
    min_rank: int = 1,
    oversample: int = 8,
    power_iters: int = 2,
    seed: int = 42,
    inplace: bool = False,
) -> nn.Module:
    """Factorize eligible Linear/Embedding layers by marginal spectral energy per parameter."""
    ratio = float(target_param_ratio)
    if not math.isfinite(ratio) or not (0.0 < ratio <= 1.0):
        raise ValueError("target_param_ratio must be in (0, 1]")
    min_r = max(1, int(min_rank))
    model = module if inplace else copy.deepcopy(module)

    layers = []
    for name, mod in model.named_modules():
        if isinstance(mod, include_types) and hasattr(mod, "weight"):
            W = mod.weight
            if W.ndim == 2 and min(W.shape) >= 2:
                layers.append((name, mod))

    if not layers or ratio >= 1.0:
        return model

    orig_total_params = sum(int(mod.weight.numel()) for _, mod in layers)
    budget = max(1, int(math.floor(ratio * orig_total_params)))

    candidates = []
    for idx, (name, mod) in enumerate(layers):
        W = mod.weight.detach()
        m, n = int(W.shape[0]), int(W.shape[1])
        max_r = min(m, n, max(1, (m * n) // (m + n)))
        if max_r < min_r:
            max_r = min(m, n, 1)
        U, S, V = _torch_rsvd(W, max_r, oversample=oversample, power_iters=power_iters, seed=seed + idx)
        candidates.append(
            {
                "name": name,
                "mod": mod,
                "m": m,
                "n": n,
                "cost_per_rank": m + n,
                "max_r": max_r,
                "U": U,
                "S": S,
                "V": V,
                "rank": min(min_r, max_r),
            }
        )

    for c in candidates:
        c["S_cpu"] = c["S"].detach().to(device="cpu", dtype=torch.float64).tolist()

    used_params = sum(c["rank"] * c["cost_per_rank"] for c in candidates)
    # If even min_rank exceeds budget, trim highest-cost lowest-energy ranks down to 1
    while used_params > budget:
        reducible = [c for c in candidates if c["rank"] > 1]
        if not reducible:
            break
        best = min(
            reducible,
            key=lambda c: (c["S_cpu"][c["rank"] - 1] ** 2) / c["cost_per_rank"],
        )
        best["rank"] -= 1
        used_params -= best["cost_per_rank"]

    # Water-filling greedy allocation maximizing marginal Frobenius energy per parameter
    while True:
        best_c = None
        best_gain = -1.0
        for c in candidates:
            r = c["rank"]
            if r < c["max_r"] and used_params + c["cost_per_rank"] <= budget:
                s_list = c["S_cpu"]
                s_val = s_list[r] if r < len(s_list) else 0.0
                gain = (s_val * s_val) / c["cost_per_rank"]
                if gain > best_gain:
                    best_gain = gain
                    best_c = c
        if best_c is None:
            break
        best_c["rank"] += 1
        used_params += best_c["cost_per_rank"]

    for c in candidates:
        mod = c["mod"]
        r = c["rank"]
        m, n = c["m"], c["n"]
        if r * (m + n) >= m * n:
            continue
        W = mod.weight
        dtype, device = W.dtype, W.device
        sqrt_S = torch.sqrt(torch.clamp(c["S"][:r], min=0.0)).to(dtype=dtype, device=device)
        U_r = c["U"][:, :r].to(dtype=dtype, device=device)
        V_r = c["V"][:, :r].to(dtype=dtype, device=device)

        if isinstance(mod, nn.Linear):
            first = nn.Linear(n, r, bias=False, device=device, dtype=dtype)
            second = nn.Linear(r, m, bias=(mod.bias is not None), device=device, dtype=dtype)
            with torch.no_grad():
                torch.mul(V_r.T, sqrt_S[:, None], out=first.weight)
                torch.mul(U_r, sqrt_S[None, :], out=second.weight)
                if mod.bias is not None and second.bias is not None:
                    second.bias.copy_(mod.bias.detach())
            replacement = nn.Sequential(first, second)
        elif isinstance(mod, nn.Embedding):
            S_r = c["S"][:r].to(dtype=dtype, device=device)
            emb = nn.Embedding(
                m,
                r,
                padding_idx=mod.padding_idx,
                max_norm=mod.max_norm,
                norm_type=mod.norm_type,
                scale_grad_by_freq=mod.scale_grad_by_freq,
                sparse=mod.sparse,
                device=device,
                dtype=dtype,
            )
            proj = nn.Linear(r, n, bias=False, device=device, dtype=dtype)
            with torch.no_grad():
                torch.mul(U_r, S_r[None, :], out=emb.weight)
                proj.weight.copy_(V_r)
            replacement = nn.Sequential(emb, proj)
        else:
            continue

        if c["name"] == "":
            model = replacement
        else:
            _replace_submodule(model, c["name"], replacement)

    return model


class _PiSSALinear(nn.Module):
    def __init__(
        self,
        W_frozen: torch.Tensor,
        A_0: torch.Tensor,
        B_0: torch.Tensor,
        bias: torch.Tensor | None = None,
    ):
        super().__init__()
        self.register_buffer("weight", W_frozen.detach().clone())
        if bias is not None:
            self.bias = nn.Parameter(bias.detach().clone())
        else:
            self.register_parameter("bias", None)
        self.lora_A = nn.Parameter(A_0.detach().clone())
        self.lora_B = nn.Parameter(B_0.detach().clone())

    @property
    def W_frozen(self) -> torch.Tensor:
        return self.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = F.linear(x, self.weight, self.bias)
        delta = F.linear(F.linear(x, self.lora_A), self.lora_B)
        return base + delta


def init_pissa_adapter(
    linear_layer: nn.Linear,
    rank: int,
    *,
    oversample: int = 8,
    power_iters: int = 2,
    seed: int = 42,
) -> tuple[nn.Module, dict]:
    """Initialize a PiSSA adapter: W_frozen = W - B_0 @ A_0 from top-rank singular subspace."""
    if not isinstance(linear_layer, nn.Linear):
        raise TypeError("init_pissa_adapter expects an nn.Linear layer")
    W = linear_layer.weight.detach()
    m, n = int(W.shape[0]), int(W.shape[1])
    r = int(rank)
    if r < 1 or r > min(m, n):
        raise ValueError(f"rank must be in [1, {min(m, n)}], got {r}")

    U, S, V = _torch_rsvd(W, r, oversample=oversample, power_iters=power_iters, seed=seed)
    sqrt_S = torch.sqrt(torch.clamp(S, min=0.0)).to(dtype=W.dtype, device=W.device)
    U_r = U.to(dtype=W.dtype, device=W.device)
    V_r = V.to(dtype=W.dtype, device=W.device)
    B_0 = U_r * sqrt_S[None, :]
    A_0 = sqrt_S[:, None] * V_r.T
    W_frozen = W - (B_0 @ A_0)

    if W_frozen.dtype in (torch.float16, torch.bfloat16):
        norm_sq = torch.zeros((), dtype=torch.float32, device=W_frozen.device)
        row_chunk = max(1, min(int(W_frozen.shape[0]), 256))
        for r0 in range(0, int(W_frozen.shape[0]), row_chunk):
            chunk_f32 = W_frozen[r0 : r0 + row_chunk].to(dtype=torch.float32)
            norm_sq = norm_sq + (chunk_f32 * chunk_f32).sum()
        residual_frob = float(torch.sqrt(norm_sq).item())
    else:
        residual_frob = float(torch.linalg.norm(W_frozen).item())

    adapter = _PiSSALinear(W_frozen, A_0, B_0, bias=linear_layer.bias)
    meta = {
        "rank": r,
        "singular_values": S.to(dtype=W.dtype, device=W.device),
        "A_0": A_0,
        "B_0": B_0,
        "W_frozen": W_frozen,
        "residual_frob": residual_frob,
    }
    return adapter, meta


class HSKSparseIterableDataset(IterableDataset):
    """Stream scipy CSR chunks, projecting each chunk via V_proj (and optional mean) without densifying X."""

    def __init__(
        self,
        csr_stream: Iterable,
        V_proj,
        mean=None,
        dtype: torch.dtype = torch.float32,
        *,
        batch_size: int | None = None,
    ):
        super().__init__()
        self.csr_stream = csr_stream
        self.dtype = dtype
        self.batch_size = None if batch_size is None else max(1, int(batch_size))

        if isinstance(V_proj, torch.Tensor):
            V_np = V_proj.detach().cpu().numpy()
        else:
            V_np = np.asarray(V_proj)
        if V_np.ndim != 2:
            raise ValueError("V_proj must be 2-D (n_features x rank)")
        self._proj_np_dtype = (
            np.float32
            if self.dtype in (torch.float16, torch.bfloat16, torch.float32)
            else np.float64
        )
        self._V_np = np.ascontiguousarray(V_np, dtype=self._proj_np_dtype)

        if mean is not None:
            m_np = mean.detach().cpu().numpy() if isinstance(mean, torch.Tensor) else np.asarray(mean)
            m_np = np.asarray(m_np, dtype=self._proj_np_dtype).ravel()
            if m_np.shape[0] != self._V_np.shape[0]:
                raise ValueError("mean length must match V_proj.shape[0]")
            self._mean_proj = np.asarray(m_np @ self._V_np, dtype=self._proj_np_dtype)
        else:
            self._mean_proj = None

    def __iter__(self):
        worker = get_worker_info()
        w_id = worker.id if worker is not None else 0
        n_workers = worker.num_workers if worker is not None else 1

        if (
            hasattr(self.csr_stream, "__len__")
            and hasattr(self.csr_stream, "__getitem__")
            and not isinstance(self.csr_stream, (dict, set))
        ):
            item_iter = (self.csr_stream[i] for i in range(w_id, len(self.csr_stream), n_workers))
        else:
            item_iter = (
                item
                for idx, item in enumerate(self.csr_stream)
                if n_workers <= 1 or (idx % n_workers) == w_id
            )

        for item in item_iter:
            if isinstance(item, tuple) and len(item) == 2:
                blk, y = item
            else:
                blk, y = item, None
            if getattr(blk, "format", None) != "csr" and hasattr(blk, "tocsr"):
                blk = blk.tocsr()
            if self._proj_np_dtype == np.float32 and getattr(blk, "dtype", None) != np.float32:
                blk = blk.astype(np.float32)
            proj = np.asarray(blk @ self._V_np, dtype=self._proj_np_dtype)
            if self._mean_proj is not None:
                proj = proj - self._mean_proj[None, :]
            t_proj = torch.as_tensor(proj, dtype=self.dtype)
            t_y = None if y is None else torch.as_tensor(y)

            if self.batch_size is not None:
                n_rows = t_proj.shape[0]
                for r0 in range(0, n_rows, self.batch_size):
                    r1 = min(n_rows, r0 + self.batch_size)
                    if t_y is None:
                        yield t_proj[r0:r1]
                    else:
                        yield t_proj[r0:r1], t_y[r0:r1]
            else:
                if t_y is None:
                    yield t_proj
                else:
                    yield t_proj, t_y


def build_warmstart_projection(V, mean=None, freeze: bool = False) -> nn.Linear:
    """Build an nn.Linear(n_features, rank) layer computing (x - mean) @ V."""
    V_t = V if isinstance(V, torch.Tensor) else torch.as_tensor(np.asarray(V), dtype=torch.float32)
    if V_t.ndim != 2:
        raise ValueError("V must be 2-D (n_features x rank)")
    if not V_t.is_floating_point():
        V_t = V_t.to(dtype=torch.float32)
    n_features, rank = int(V_t.shape[0]), int(V_t.shape[1])

    has_mean = mean is not None
    layer = nn.Linear(n_features, rank, bias=has_mean, device=V_t.device, dtype=V_t.dtype)
    with torch.no_grad():
        layer.weight.copy_(V_t.T)
        if has_mean and layer.bias is not None:
            mean_t = mean if isinstance(mean, torch.Tensor) else torch.as_tensor(np.asarray(mean), dtype=V_t.dtype)
            mean_t = mean_t.to(device=V_t.device, dtype=V_t.dtype).ravel()
            if mean_t.shape[0] != n_features:
                raise ValueError("mean length must match V.shape[0]")
            layer.bias.copy_(-(V_t.T @ mean_t))
    if freeze:
        for p in layer.parameters():
            p.requires_grad_(False)
    return layer


def _i64(v: int) -> int:
    """The int64 with the same 64 bits as `v` (PyTorch has no complete uint64 arithmetic)."""
    v &= 0xFFFFFFFFFFFFFFFF
    return v - (1 << 64) if v >> 63 else v


def _splitmix64(z: torch.Tensor) -> torch.Tensor:
    """``engine._splitmix64`` on int64 tensors: products wrap, and right shifts are masked to be logical."""
    z = z + _i64(0x9E3779B97F4A7C15)
    z = (z ^ ((z >> 30) & ((1 << 34) - 1))) * _i64(0xBF58476D1CE4E5B9)
    z = (z ^ ((z >> 27) & ((1 << 37) - 1))) * _i64(0x94D049BB133111EB)
    return z ^ ((z >> 31) & ((1 << 33) - 1))


class TorchSparseStackActivationSketch:
    """Pure-PyTorch SparseStack activation sketch via index_add_ with autocast disabled.

    Every token has a global integer ID, and its hashes depend only on that ID and the seed, so the
    sketch does not depend on how the data was batched or on which device it was built. Workers
    that will be merged must use distinct IDs (`token_offset`).
    """

    #: Version of the token hashes. v0.3.0 (version 1) seeded a generator per batch instead.
    HASH_VERSION = 2

    def __init__(
        self,
        in_features: int,
        sketch_size: int = 1024,
        zeta: int = 4,
        seed: int = 42,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.float64,
    ):
        self.in_features = int(in_features)
        self.sketch_size = int(sketch_size)
        self.zeta = int(zeta)
        self.seed = int(seed)
        self.device = torch.device(device)
        self.dtype = dtype

        if self.in_features < 1:
            raise ValueError("in_features must be >= 1")
        if self.zeta < 1:
            raise ValueError("zeta must be >= 1")
        if self.sketch_size < self.zeta:
            raise ValueError("sketch_size must be >= zeta")
        if self.dtype not in (torch.float32, torch.float64):
            raise ValueError("TorchSparseStackActivationSketch accumulator dtype must be float32 or float64")

        self.sketch = torch.zeros((self.sketch_size, self.in_features), device=self.device, dtype=self.dtype)
        self.device = self.sketch.device
        self.n_tokens: int = 0            # tokens currently held
        self._token_cursor: int = 0       # one past the highest ID ever used; unlearn never lowers it
        self._live = IdLedger()           # token ID -> weight held
        self._hash_version: int = self.HASH_VERSION
        self._version: int = 0            # mutation counter, for the whitener cache
        self._whitener_cache_key: tuple[int, torch.dtype, torch.device] | None = None
        self._whitener_cache: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self._inv_sqrt_zeta = 1.0 / math.sqrt(self.zeta)

        self._block_sizes: list[int] = []
        self._block_offsets: list[int] = []
        off = 0
        for t in range(self.zeta):
            bt = (self.sketch_size // self.zeta) + (1 if t < (self.sketch_size % self.zeta) else 0)
            self._block_sizes.append(bt)
            self._block_offsets.append(off)
            off += bt
        steps = torch.tensor([_i64((t + 1) * 0xBF58476D1CE4E5B9) for t in range(self.zeta)], dtype=torch.int64)
        self._row_seeds: list[int] = _splitmix64(steps ^ _i64(self.seed)).tolist()

    def _bump_version(self) -> None:
        self._version += 1
        self._whitener_cache_key = None
        self._whitener_cache = None

    def get_whitener(
        self,
        target_dtype: torch.dtype,
        target_device: str | torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return cached thin QR+SVD whitener (V_y, s_y, trace) for (version, target_dtype, target_device)."""
        dev = torch.device(target_device)
        if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
            dev = torch.device("cuda", torch.cuda.current_device())
        key = (self._version, target_dtype, dev)
        if self._whitener_cache_key == key and self._whitener_cache is not None:
            return self._whitener_cache
        self._whitener_cache_key = None
        self._whitener_cache = None
        Y = self.sketch.detach().to(device=dev, dtype=target_dtype)
        whitener = _compute_thin_whitener(Y)
        self._whitener_cache_key = key
        self._whitener_cache = whitener
        return whitener

    def _batch_hashes(
        self, n_rows: int, token_offset: int, t: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dev = self.device if self.device.type in ("cpu", "cuda") else torch.device("cpu")
        ids = torch.arange(token_offset, token_offset + n_rows, dtype=torch.int64, device=dev)
        h = _splitmix64((ids * _i64(0x9E3779B97F4A7C15)) ^ self._row_seeds[t])
        buckets = ((((h >> 32) & 0xFFFFFFFF) * self._block_sizes[t]) >> 32) + self._block_offsets[t]
        signs = 1.0 - 2.0 * (h & 1).to(self.dtype)
        return buckets.to(self.device), signs.to(self.device)

    def update(
        self,
        x: torch.Tensor,
        scale: float = 1.0,
        *,
        token_offset: int | None = None,
        check_finite: bool = True,
    ) -> None:
        """Add ``scale * x``. Token ``i`` of the batch gets the global ID ``token_offset + i``.

        The default offset continues after the highest ID used so far. A negative `scale` takes
        weight away from tokens added earlier, and needs the `token_offset` they were added with.
        """
        s = float(scale)
        if not math.isfinite(s):
            raise ValueError("scale must be finite")
        if token_offset is None and s < 0.0:
            raise ValueError("a negative scale removes tokens, so it needs their token_offset")
        self._apply(x, s, self._token_cursor if token_offset is None else token_offset, check_finite)

    def unlearn(
        self,
        x: torch.Tensor,
        *,
        token_offset: int,
        check_finite: bool = True,
    ) -> None:
        """Remove tokens that were added with scale 1. `token_offset` is the ID of the first row of `x`."""
        self._apply(x, -1.0, token_offset, check_finite, remove_all=True)

    def _apply(self, x, s: float, token_offset: int, check_finite: bool, remove_all: bool = False) -> None:
        if x.ndim < 2 or x.shape[-1] != self.in_features:
            raise ValueError(f"Expected activation tensor with last dim {self.in_features}")
        off = operator.index(token_offset)
        x_2d = x.reshape(-1, self.in_features)
        n_rows = int(x_2d.shape[0])
        if off < 0 or off + n_rows >= 1 << 63:
            raise ValueError("token IDs must be in [0, 2**63 - 1)")
        if n_rows == 0:
            return
        if check_finite and not torch.isfinite(x_2d).all():
            raise ValueError("Activation tensor contains non-finite values")
        if s == 0.0:
            return
        ids = range(off, off + n_rows)
        held = self._live.weights(ids)
        if s > 0.0 and held.any():
            raise ValueError(
                f"token IDs [{off}, {off + n_rows}) overlap tokens that are already in the sketch; "
                "give every token its own ID with token_offset")
        if s < 0.0 and ((held != -s) if remove_all else (held < -s)).any():
            raise ValueError(
                f"token IDs [{off}, {off + n_rows}) are not all live with weight {-s:g}: remove tokens "
                "with the token_offset and scale they were added with")

        with _autocast_off(self.device):
            x_acc = x_2d.detach().to(device=self.device, dtype=self.dtype)
            coeff = s * self._inv_sqrt_zeta
            for t in range(self.zeta):
                buckets, signs = self._batch_hashes(n_rows, off, t)
                self.sketch.index_add_(0, buckets, x_acc * (signs[:, None] * coeff))

        self._live.add(ids, s)
        self._token_cursor = max(self._token_cursor, off + n_rows)
        self.n_tokens = self.n_tokens + n_rows if s > 0.0 else self._live.count()
        self._bump_version()

    def merge(self, other: "TorchSparseStackActivationSketch") -> "TorchSparseStackActivationSketch":
        """Add another worker's sketch. The two must hold different token IDs."""
        if not isinstance(other, TorchSparseStackActivationSketch):
            raise TypeError("other must be a TorchSparseStackActivationSketch")
        if self._params() != other._params():
            raise ValueError("Incompatible activation sketch parameters")
        shared = self._live.first_shared(other._live)
        if shared is not None:
            raise ValueError(
                f"token IDs overlap: both sketches hold token {shared}. Give each worker its own "
                "token_offset range in update()")
        self.sketch += other.sketch.to(device=self.device, dtype=self.dtype)
        self._live.update(other._live)
        self._token_cursor = max(self._token_cursor, other._token_cursor)
        self.n_tokens += other.n_tokens
        self._bump_version()
        return self

    def clear(self) -> None:
        self.sketch.zero_()
        self.n_tokens = 0
        self._token_cursor = 0
        self._live = IdLedger()
        self._bump_version()

    def _params(self) -> tuple[int, int, int, int]:
        return self.in_features, self.sketch_size, self.zeta, self.seed

    @classmethod
    def _check_hash_version(cls, version) -> None:
        if version != cls.HASH_VERSION:
            raise ValueError(
                f"activation-sketch state has token-hash version {version!r}, expected {cls.HASH_VERSION}. "
                "State saved by v0.3.0 (untagged) used different hashes and cannot be continued; "
                "rebuild it from the activations")

    def state_dict(self) -> dict:
        """Versioned state, made of tensors and integers (loadable with ``weights_only=True``)."""
        pos, weight = self._live.compact()
        return {
            "hash_version": self._hash_version,
            "in_features": self.in_features,
            "sketch_size": self.sketch_size,
            "zeta": self.zeta,
            "seed": self.seed,
            "sketch": self.sketch.detach().clone(),
            "token_cursor": self._token_cursor,
            "live_pos": torch.from_numpy(pos.astype(np.int64)),
            "live_weight": torch.from_numpy(weight.copy()),
        }

    def load_state_dict(self, state: dict) -> None:
        """Replace the contents with `state`. The sketch parameters must match."""
        self._check_hash_version(state.get("hash_version"))
        if self._params() != tuple(state[k] for k in ("in_features", "sketch_size", "zeta", "seed")):
            raise ValueError("Incompatible activation sketch parameters")
        sketch = state["sketch"]
        if sketch.shape != self.sketch.shape:
            raise ValueError(f"sketch must have shape {tuple(self.sketch.shape)}")
        live = IdLedger.from_arrays(state["live_pos"].cpu().numpy(), state["live_weight"].cpu().numpy())
        self.sketch.copy_(sketch)
        self._live = live
        self._token_cursor = int(state["token_cursor"])
        self.n_tokens = live.count()
        self._bump_version()

    def __setstate__(self, state: dict) -> None:
        self._check_hash_version(state.get("_hash_version"))
        self.__dict__.update(state)

    def gram(self) -> torch.Tensor:
        return self.sketch.T @ self.sketch


def eora_quant_repair(
    W_fp: torch.Tensor,
    W_quant: torch.Tensor,
    act_sketch: TorchSparseStackActivationSketch | torch.Tensor,
    rank: int = 64,
    damping_ratio: float = 0.1,
    *,
    svd_method: Literal["rsvd", "exact"] = "rsvd",
    oversample: int = 16,
    power_iters: int = 3,
    compute_dtype: Literal["auto", "fp32", "fp64"] = "auto",
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """EoRA quantization error repair via cached thin whitener + tall-oriented RSVD / exact SVD."""
    if W_fp.shape != W_quant.shape or W_fp.ndim != 2:
        raise ValueError("W_fp and W_quant must be 2-D tensors of identical shape")
    m, n = int(W_fp.shape[0]), int(W_fp.shape[1])
    r = int(rank)
    if r < 1 or r > min(m, n):
        raise ValueError(f"rank must be in [1, {min(m, n)}], got {r}")
    damp = float(damping_ratio)
    if not math.isfinite(damp) or damp < 0.0:
        raise ValueError("damping_ratio must be finite and >= 0")
    if svd_method not in ("rsvd", "exact"):
        raise ValueError(f"svd_method must be 'rsvd' or 'exact', got {svd_method!r}")
    if compute_dtype not in ("auto", "fp32", "fp64"):
        raise ValueError(f"compute_dtype must be 'auto', 'fp32', or 'fp64', got {compute_dtype!r}")

    is_sketch_obj = isinstance(act_sketch, TorchSparseStackActivationSketch)
    Y_raw = act_sketch.sketch if is_sketch_obj else act_sketch
    if Y_raw.ndim != 2 or Y_raw.shape[1] != n:
        raise ValueError(f"act_sketch must have shape (s, {n})")

    out_dtype = W_fp.dtype
    out_device = W_fp.device

    # Working precision for the dense decompositions. On CUDA with fp16/bf16/fp32 weights and a
    # non-fp64 activation sketch, compute_dtype="auto" runs in float32 to avoid Turing/Ampere FP64
    # throughput cliffs. On CPU "auto" stays float64 for accuracy; on MPS it falls back to float32.
    if compute_dtype == "fp32":
        work_dtype = torch.float32
    elif compute_dtype == "fp64":
        work_dtype = torch.float32 if out_device.type == "mps" else torch.float64
    elif out_device.type == "mps":
        work_dtype = torch.float32
    elif (
        out_device.type == "cuda"
        and W_fp.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and Y_raw.dtype != torch.float64
    ):
        work_dtype = torch.float32
    else:
        work_dtype = torch.float64

    dW = W_fp.detach().to(dtype=work_dtype) - W_quant.detach().to(device=out_device, dtype=work_dtype)

    if damp == 0.0:
        U_r, S_r, Vh_r = _tall_svd_lowrank(
            dW, r, svd_method=svd_method, oversample=oversample, power_iters=power_iters, seed=seed
        )
        sqrt_S = torch.sqrt(torch.clamp(S_r, min=0.0))
        B = (U_r * sqrt_S[None, :]).to(dtype=out_dtype, device=out_device)
        A = (sqrt_S[:, None] * Vh_r).to(dtype=out_dtype, device=out_device)
        return B, A

    if is_sketch_obj:
        V_y, S_y, tr_H = act_sketch.get_whitener(work_dtype, out_device)
    else:
        Y = Y_raw.detach().to(device=out_device, dtype=work_dtype)
        V_y, S_y, tr_H = _compute_thin_whitener(Y)

    # Device-side zero-trace guard (avoids host-syncing tr_H.item()): when delta <= 0,
    # delta_safe = 1 and s_y_sq = 0, so eig_sqrt == sqrt_delta == 1 and E_tilde == dW.
    delta = damp * (tr_H / float(n))
    is_pos = delta > 0.0
    delta_safe = torch.where(is_pos, delta, torch.ones_like(delta))
    sqrt_delta = torch.sqrt(delta_safe)
    inv_sqrt_delta = 1.0 / sqrt_delta
    s_y_sq = torch.where(is_pos, S_y * S_y, torch.zeros_like(S_y))
    eig_sqrt = torch.sqrt(s_y_sq + delta_safe)
    inv_eig_sqrt = 1.0 / eig_sqrt

    # dW @ H_delta^{1/2} = sqrt_delta * dW + (dW @ V_y) @ diag(eig_sqrt - sqrt_delta) @ V_y^T
    w_proj = dW @ V_y
    E_tilde = sqrt_delta * dW + (w_proj * (eig_sqrt - sqrt_delta)[None, :]) @ V_y.T

    U_r, S_r, Vh_r = _tall_svd_lowrank(
        E_tilde, r, svd_method=svd_method, oversample=oversample, power_iters=power_iters, seed=seed
    )
    sqrt_Se = torch.sqrt(torch.clamp(S_r, min=0.0))

    B = U_r * sqrt_Se[None, :]
    # Vh_r @ H_delta^{-1/2} = inv_sqrt_delta * Vh_r + (Vh_r @ V_y) @ diag(inv_eig_sqrt - inv_sqrt_delta) @ V_y^T
    v_proj = Vh_r @ V_y
    A_right = inv_sqrt_delta * Vh_r + (v_proj * (inv_eig_sqrt - inv_sqrt_delta)[None, :]) @ V_y.T
    A = sqrt_Se[:, None] * A_right

    return B.to(dtype=out_dtype, device=out_device), A.to(dtype=out_dtype, device=out_device)
