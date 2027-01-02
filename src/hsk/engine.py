"""Low-rank engine: CountSketch + SRHT hybrid and Pure SparseStack (HMT-style), native or pure-NumPy backend.

* "native": the Eigen/C++ module `hsk_native` (nanobind >= 3.1). Fast path. Sketch blobs use the
            unified 96-byte HSK2 binary format (with read-only 88-byte HSK1 auto-detection),
            byte-compatible with the C++ SDK and the DuckDB extension (hsk_sketch_agg / _merge / _svd).
* "numpy" : pure NumPy/SciPy port of the same algorithm. Same API, but its HybridSketch RNG differs
            from C++, so it cannot read or write binary blobs (to_bytes / from_bytes raise NotImplementedError).
Force a backend with env HSK_BACKEND=numpy|native.

State layout is identical to C++ in both backends:  Yt = (A Omega)^T is (l x m),  W = Psi A is (s x n).

Persistence:
* to_bytes() / from_bytes(): 96-byte HSK2 blob, raw buffer (reads legacy 88-byte HSK1 transparently).
* create_memmap() / open_memmap(): Yt and W live in Fortran-ordered np.memmap files that the native
  sketch mutates in place, with no serialization. Durability is the OS page cache plus flush(); a
  crash mid-update can leave a partially applied entry. Take periodic to_bytes() snapshots if you
  need atomic recovery points.
"""
from __future__ import annotations

import inspect
import json
import math
import os
import sys
import warnings
from collections import deque
from collections.abc import Iterable, Iterator
from typing import Literal, NamedTuple

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla

_native = None
_forced = os.environ.get("HSK_BACKEND", "").lower()
if _forced != "numpy":
    try:
        from . import hsk_native as _native  # installed next to this file in the wheel
    except ImportError:
        try:
            import hsk_native as _native
        except ImportError:
            _native = None
    if _native is None and _forced == "native":
        raise ImportError("HSK_BACKEND=native but hsk_native is not built")

BACKEND = "native" if _native is not None else "numpy"
HEADER_BYTES = 96
HEADER_BYTES_V1 = 88

_U64 = np.uint64
_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
_MMAP_FORMAT = "hsk-mmap-1"


def _is_scipy_sparse(A) -> bool:
    sparray = getattr(sp, "sparray", ())
    return sp.issparse(A) or isinstance(A, sparray)


_CUDA12_PRELOAD_SONAMES = (
    "libnvJitLink.so.12",
    "libcudart.so.12",
    "libcublasLt.so.12",
    "libcublas.so.12",
    "libcusparse.so.12",
    "libcusolver.so.11",
)
_cuda12_preload_done = False


def _preload_pip_cuda12_libs() -> None:
    """Best-effort: preload pip-installed NVIDIA CUDA 12 shared libs into the global namespace.

    On a CUDA 13 host (e.g. Colab with PyTorch cu130), importing ``hsk_cuda`` can fail with
    ``ImportError: libcudart.so.12: cannot open shared object file`` even when the
    ``nvidia-*-cu12`` pip wheels are installed, because their ``nvidia/**/lib`` directories are
    not on the dynamic loader path. We scan the site-packages ``nvidia`` trees and dlopen the
    required sonames (in dependency order) with RTLD_GLOBAL so a subsequent ``hsk_cuda`` import
    can resolve them. Wrapped in a broad try/except so this never masks the real error.
    """
    import ctypes
    import glob
    import os
    import site

    site_dirs: list[str] = []
    try:
        site_dirs.extend(site.getsitepackages())
    except Exception:
        pass
    getusersite = getattr(site, "getusersitepackages", None)
    if getusersite is not None:
        try:
            user_site = getusersite()
            if isinstance(user_site, str):
                site_dirs.append(user_site)
            else:
                site_dirs.extend(user_site)
        except Exception:
            pass

    for soname in _CUDA12_PRELOAD_SONAMES:
        for base in site_dirs:
            if not base:
                continue
            pattern = os.path.join(base, "nvidia", "**", "lib", soname)
            matches = glob.glob(pattern, recursive=True)
            loaded = False
            for path in matches:
                try:
                    ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
                    loaded = True
                    break
                except Exception:
                    continue
            if loaded:
                break


def _get_cuda_module():
    try:
        from . import hsk_cuda as _cuda_mod  # type: ignore[attr-defined]
        return _cuda_mod
    except ImportError:
        try:
            import hsk_cuda as _cuda_mod  # type: ignore[import-not-found]
            return _cuda_mod
        except ImportError as exc:
            global _cuda12_preload_done
            if sys.platform.startswith("linux") and not _cuda12_preload_done:
                _cuda12_preload_done = True
                try:
                    _preload_pip_cuda12_libs()
                except Exception:
                    pass
                try:
                    from . import hsk_cuda as _cuda_mod  # type: ignore[attr-defined]
                    return _cuda_mod
                except ImportError:
                    try:
                        import hsk_cuda as _cuda_mod  # type: ignore[import-not-found]
                        return _cuda_mod
                    except ImportError:
                        pass
            raise RuntimeError(
                "device='cuda' requested, but the CUDA extension `hsk_cuda` is not installed. "
                "Install a CUDA-enabled hsk-sdk package or build from source with -DHSK_BUILD_CUDA=ON."
            ) from exc


def _check_device(device: str) -> str:
    if device == "cpu":
        return "cpu"
    if device == "cuda":
        _get_cuda_module()
        return "cuda"
    raise ValueError(f"device must be 'cpu' or 'cuda', got {device!r}")


class CertifiedSVDResult(NamedTuple):
    U: np.ndarray | None
    S: np.ndarray
    V: np.ndarray
    certified_err: float


class AdaptiveSVDResult(NamedTuple):
    U: np.ndarray | None
    S: np.ndarray
    V: np.ndarray
    bound: float
    est: float
    norm: float


class SketchDiagnostics(NamedTuple):
    residual_frob: float     # ||(Psi Q) X - W||_F (explicit residual, no norm-sq subtraction)
    cond_psi_q: float        # sigma_max(Psi Q) / sigma_min(Psi Q), inf if rank-deficient
    effective_rcond: float   # applied cutoff ratio (default eps * max(s, l))
    effective_rank: int      # count(sigma_i(Psi Q) > effective_rcond * sigma_max)


_SketchSVDBase = NamedTuple(
    "_SketchSVDBase", [("U", np.ndarray), ("S", np.ndarray), ("V", np.ndarray)]
)


def _rebuild_sketch_svd_result(U, S, V, diagnostics):
    return SketchSVDResult(U, S, V, diagnostics=diagnostics)


class SketchSVDResult(_SketchSVDBase):
    # NOTE: Do NOT define non-empty __slots__ (CPython raises TypeError on tuple subtypes).
    def __new__(
        cls,
        U: np.ndarray,
        S: np.ndarray,
        V: np.ndarray,
        diagnostics: SketchDiagnostics | None = None,
    ):
        self = super().__new__(cls, U, S, V)
        self._diagnostics = diagnostics
        return self

    @property
    def diagnostics(self) -> SketchDiagnostics | None:
        return self._diagnostics

    def __reduce__(self):
        return (_rebuild_sketch_svd_result, (self.U, self.S, self.V, self._diagnostics))


__all__ = [
    "BACKEND", "HEADER_BYTES", "HEADER_BYTES_V1",
    "StreamingSketch", "RollingFactorStream", "SketchParams",
    "CertifiedSVDResult", "AdaptiveSVDResult", "SketchDiagnostics", "SketchSVDResult",
    "sketch_to_bytes", "sketch_from_bytes", "estimate_sketch_bytes",
    "rsvd_certified", "adaptive_rsvd", "recommend_topk", "HybridSketch",
    "residual_norm_estimate", "residual_spectral_estimate", "spectral_norm_estimate",
    "fill_gaussian_splitmix64", "fill_rademacher_splitmix64",
]


# ----------------------------------------------------------------------------
# NumPy port of HybridSketch (fallback backend only)
# ----------------------------------------------------------------------------
def _splitmix64(x: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        x = x + _U64(0x9E3779B97F4A7C15)
        x = (x ^ (x >> _U64(30))) * _U64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> _U64(27))) * _U64(0x94D049BB133111EB)
        return x ^ (x >> _U64(31))


_CERT_SALT = 0xC3A5C85C97CB3127      # certificate probes (same value in hybrid_sketch.hpp)
_SPECTRAL_SALT = 0x9AE16A3B2F90404F  # residual power iteration
_WARM_SKETCH_SALT = 0xA24BAED4963EE407  # random columns of a warm start
_WARM_PROBE_SALT = 0x9FB21C651E98DF25   # its certificate probes
_WARM_SAFETY_COLS = 4                   # fresh random columns that always join V_init


def _mix_seed(seed: int, salt: int = 0) -> int:
    """SplitMix64 of ``seed ^ salt``: a seed whose stream is unrelated to the one `seed` gives.

    XOR alone is not enough. The per-column salts are XORs of the same constants, so they can cancel.
    """
    return int(_splitmix64(_U64((int(seed) ^ int(salt)) & 0xFFFFFFFFFFFFFFFF)))


_SCALE_LIMIT = 2.0 ** 200  # values in [1/limit, limit] can be squared twice and summed safely


def _peak(x) -> float:
    """max |x| without a temporary copy. NaN if any entry is NaN."""
    with np.errstate(invalid="ignore"):
        return max(float(x.max(initial=0.0)), -float(x.min(initial=0.0)))


def _pow2_scale(peak: float) -> float:
    """A power of two near `peak` when squares of such values are unsafe, else 1. Dividing by it is exact."""
    if peak == 0.0 or not math.isfinite(peak) or 1.0 / _SCALE_LIMIT <= peak <= _SCALE_LIMIT:
        return 1.0
    return math.ldexp(1.0, math.frexp(peak)[1] - 1)


def _norm(x: np.ndarray, axis: int | None = None):
    """np.linalg.norm (2-norm or Frobenius) whose squares cannot overflow or vanish."""
    s = _pow2_scale(_peak(x))
    return np.linalg.norm(x, axis=axis) if s == 1.0 else s * np.linalg.norm(x / s, axis=axis)


def _power_sigma(matvec, rmatvec, x: np.ndarray, iters: int) -> float:
    """Largest singular value by power iteration, normalizing after each half step.

    ``||M^T M x||`` lives at the square of M's scale, which overflows (or reads as 0) near 1e±154.
    """
    sigma = 0.0
    for _ in range(iters):
        y = matvec(x)
        ny = float(_norm(y))
        if ny == 0.0:
            break
        z = rmatvec(y / ny)
        nz = float(_norm(z))
        if nz == 0.0:
            break
        sigma = math.sqrt(ny) * math.sqrt(nz)
        x = z / nz
    return sigma


def fill_gaussian_splitmix64(count: int, seed: int) -> np.ndarray:
    """Stateless counter-based SplitMix64 Box-Muller generator.

    C++ and CUDA draw the same counters, but `log`, `sin` and `cos` may differ in the last bits.
    """
    cnt = int(count)
    if cnt < 0:
        raise ValueError("count must be >= 0")
    if cnt == 0:
        return np.empty(0, dtype=np.float64)
    sd = _U64(int(seed) & 0xFFFFFFFFFFFFFFFF)
    golden = _U64(0x9E3779B97F4A7C15)
    inv_2p53 = 1.0 / 9007199254740992.0  # 0x1.0p-53
    two_pi = 6.283185307179586476925286766559
    out = np.empty(cnt, dtype=np.float64)
    total_pairs = (cnt + 1) // 2
    pair_chunk = 16384  # <= 256 KB temporaries per chunk
    for p0 in range(0, total_pairs, pair_chunk):
        p1 = min(total_pairs, p0 + pair_chunk)
        idx = np.arange(2 * p0, 2 * p1, dtype=np.uint64)
        with np.errstate(over="ignore"):
            s = _splitmix64(sd ^ (idx * golden))
        u = (s >> _U64(11)).astype(np.float64) * inv_2p53
        u1 = np.maximum(1e-300, u[0::2])
        u2 = u[1::2]
        r = np.sqrt(-2.0 * np.log(u1))
        theta = two_pi * u2
        e0 = 2 * p0
        e1 = min(cnt, 2 * p1)
        span = e1 - e0
        out[e0:e1:2] = r * np.cos(theta)
        if span > 1:
            n_odd = span // 2
            out[e0 + 1 : e0 + 1 + 2 * n_odd : 2] = r[:n_odd] * np.sin(theta[:n_odd])
    return out


def fill_rademacher_splitmix64(count: int, seed: int, scale: float = 1.0) -> np.ndarray:
    """Stateless counter-based SplitMix64 Rademacher (+-scale) generator (bit-identical to C++)."""
    cnt = int(count)
    if cnt < 0:
        raise ValueError("count must be >= 0")
    if cnt == 0:
        return np.empty(0, dtype=np.float64)
    sd = _U64(int(seed) & 0xFFFFFFFFFFFFFFFF)
    golden = _U64(0x9E3779B97F4A7C15)
    sc = float(scale)
    out = np.empty(cnt, dtype=np.float64)
    chunk = 32768
    for i0 in range(0, cnt, chunk):
        i1 = min(cnt, i0 + chunk)
        idx = np.arange(i0, i1, dtype=np.uint64)
        with np.errstate(over="ignore"):
            s = _splitmix64(sd ^ (idx * golden))
        out[i0:i1] = np.where((s & _U64(1)) != 0, -sc, sc)
    return out


def _parity32(x: np.ndarray) -> np.ndarray:
    x = x ^ (x >> 16)
    x = x ^ (x >> 8)
    x = x ^ (x >> 4)
    x = x ^ (x >> 2)
    x = x ^ (x >> 1)
    return (x & 1).astype(np.float64)


def fwht_rows(Z: np.ndarray) -> np.ndarray:
    """Unnormalized Walsh-Hadamard transform of every row; row length must be 2^k."""
    r, N = Z.shape
    h = 1
    while h < N:
        Z = Z.reshape(r, N // (2 * h), 2, h)
        a, b = Z[:, :, 0, :], Z[:, :, 1, :]
        Z = np.stack((a + b, a - b), axis=2)
        h *= 2
    return Z.reshape(r, N)


class HybridSketch:
    """Implicit n x l test matrix: Omega(j,t) = sg(j) d(b(j)) (-1)^{popcount(b(j)&r_t)} / sqrt(l)."""

    def __init__(self, n: int, l: int, c_factor: float = 8.0, seed: int = 1):
        if n < 1 or l < 1:
            raise ValueError("bad dims")
        rng = np.random.default_rng(seed)
        self.n, self.l = int(n), int(l)
        c = 1 << max(0, int(math.ceil(c_factor * l)) - 1).bit_length()
        self.use_cs = c < n
        self.N = c if self.use_cs else 1 << max(0, n - 1).bit_length()
        if l > self.N:
            raise ValueError("l > N")
        self.hash_seed = _U64(rng.integers(0, 2**63, dtype=np.int64))
        self.d = rng.choice([-1.0, 1.0], self.N)
        self.samples = np.sort(rng.choice(self.N, self.l, replace=False)).astype(np.uint32)
        self.scale = 1.0 / math.sqrt(l)
        self._cs_mat = None

    def _bucket_sign(self, js: np.ndarray):
        js = np.asarray(js)
        if not self.use_cs:
            return js.astype(np.uint32), np.ones(js.shape, dtype=np.float64)
        with np.errstate(over="ignore"):
            h = _splitmix64(self.hash_seed ^ (js.astype(np.uint64) * _U64(0x9E3779B97F4A7C15)))
            b = (((h >> _U64(32)) * _U64(self.N)) >> _U64(32)).astype(np.uint32)
        sg = 1.0 - 2.0 * (h & _U64(1)).astype(np.float64)
        return b, sg

    def rows(self, js: np.ndarray) -> np.ndarray:
        """Omega[js, :]  (len(js) x l)."""
        b, sg = self._bucket_sign(js)
        par = _parity32(b[:, None] & self.samples[None, :])
        return (sg * self.d[b] * self.scale)[:, None] * (1.0 - 2.0 * par)

    def _cs(self) -> sp.csr_matrix:  # n x N sparse CountSketch (transposed)
        if self._cs_mat is None:
            b, sg = self._bucket_sign(np.arange(self.n))
            self._cs_mat = sp.csr_matrix((sg, (np.arange(self.n), b)), shape=(self.n, self.N))
        return self._cs_mat

    def apply(self, A, chunk: int = 256) -> np.ndarray:
        """A @ Omega for dense ndarray or scipy sparse A (m x n)."""
        if A.shape[1] != self.n:
            raise ValueError("A.shape[1] != n")
        if _is_scipy_sparse(A):
            if A.format != "csr":
                A = A.tocsr()
            m = A.shape[0]
            out = np.empty((m, self.l), dtype=np.float64)
            C = self._cs() if self.use_cs else None
            for r0 in range(0, m, chunk):
                blk = A[r0:r0 + chunk]
                if blk.dtype != np.float64:
                    blk = blk.astype(np.float64)
                if self.use_cs:
                    Z = blk @ C
                    Z = Z.toarray() if _is_scipy_sparse(Z) else np.asarray(Z, dtype=np.float64)
                else:
                    Z = np.zeros((blk.shape[0], self.N), dtype=np.float64)
                    Z[:, :self.n] = blk.toarray()
                Z *= self.d
                out[r0:r0 + blk.shape[0]] = fwht_rows(Z)[:, self.samples] * self.scale
            return out
        return self.apply_subblock_right(A, col_offset=0, scale=1.0).T

    def apply_subblock_right(
        self, D: np.ndarray, col_offset: int = 0, scale: float = 1.0, out: np.ndarray | None = None
    ) -> np.ndarray:
        """Accumulates/returns scale * (D @ Omega[col_offset:col_offset+bn, :])^T of shape (l, bm)."""
        bm, bn = D.shape
        Yt_out = np.zeros((self.l, bm), dtype=np.float64, order="F") if out is None else out
        if bm == 0 or bn == 0 or scale == 0.0:
            return Yt_out
        if col_offset < 0 or col_offset > self.n - bn:
            raise IndexError("col_offset out of bounds")
        row_tile = 256
        col_tile = 512
        log_n = max(1, self.N.bit_length() - 1)
        if bn * self.l <= self.N * log_n:
            for c0 in range(0, bn, col_tile):
                clen = min(col_tile, bn - c0)
                om_t = (scale * self.rows(np.arange(col_offset + c0, col_offset + c0 + clen))).T  # l x clen
                for r0 in range(0, bm, row_tile):
                    rlen = min(row_tile, bm - r0)
                    sub = np.asarray(D[r0:r0 + rlen, c0:c0 + clen], dtype=np.float64)
                    Yt_out[:, r0:r0 + rlen] += om_t @ sub.T
            return Yt_out

        for r0 in range(0, bm, row_tile):
            rlen = min(row_tile, bm - r0)
            Z = np.zeros((rlen, self.N), dtype=np.float64)
            for c0 in range(0, bn, col_tile):
                clen = min(col_tile, bn - c0)
                sub = np.asarray(D[r0:r0 + rlen, c0:c0 + clen], dtype=np.float64)
                if self.use_cs:
                    b, sg = self._bucket_sign(np.arange(col_offset + c0, col_offset + c0 + clen))
                    C_sub = sp.csr_matrix((sg * scale, (np.arange(clen), b)), shape=(clen, self.N))
                    Z += sub @ C_sub
                else:
                    Z[:, col_offset + c0:col_offset + c0 + clen] += scale * sub
            Z *= self.d
            Yt_out[:, r0:r0 + rlen] += (fwht_rows(Z)[:, self.samples] * self.scale).T
        return Yt_out

    def apply_subblock_left(
        self, D: np.ndarray, row_offset: int = 0, scale: float = 1.0, out: np.ndarray | None = None
    ) -> np.ndarray:
        """Accumulates/returns scale * (Psi[row_offset:row_offset+bm, :]^T @ D) of shape (l, bn)."""
        bm, bn = D.shape
        W_out = np.zeros((self.l, bn), dtype=np.float64, order="F") if out is None else out
        if bm == 0 or bn == 0 or scale == 0.0:
            return W_out
        if row_offset < 0 or row_offset > self.n - bm:
            raise IndexError("row_offset out of bounds")
        col_slab = 256
        row_tile = 512
        log_n = max(1, self.N.bit_length() - 1)
        if bm * self.l <= self.N * log_n:
            for r0 in range(0, bm, row_tile):
                rlen = min(row_tile, bm - r0)
                psi_t = (scale * self.rows(np.arange(row_offset + r0, row_offset + r0 + rlen))).T  # l x rlen
                for c0 in range(0, bn, col_slab):
                    clen = min(col_slab, bn - c0)
                    sub = np.asarray(D[r0:r0 + rlen, c0:c0 + clen], dtype=np.float64)
                    W_out[:, c0:c0 + clen] += psi_t @ sub
            return W_out

        for c0 in range(0, bn, col_slab):
            clen = min(col_slab, bn - c0)
            Zc = np.zeros((clen, self.N), dtype=np.float64)
            for r0 in range(0, bm, row_tile):
                rlen = min(row_tile, bm - r0)
                sub = np.asarray(D[r0:r0 + rlen, c0:c0 + clen], dtype=np.float64)
                if self.use_cs:
                    b, sg = self._bucket_sign(np.arange(row_offset + r0, row_offset + r0 + rlen))
                    C_sub = sp.csr_matrix((sg * scale, (np.arange(rlen), b)), shape=(rlen, self.N))
                    Zc += sub.T @ C_sub
                else:
                    Zc[:, row_offset + r0:row_offset + r0 + rlen] += scale * sub.T
            Zc *= self.d
            W_out[:, c0:c0 + clen] += (fwht_rows(Zc)[:, self.samples] * self.scale).T
        return W_out

    def dense(self) -> np.ndarray:
        return self.rows(np.arange(self.n))


class _SparseStackSketch:
    """Pure-NumPy port of C++ hsk::SparseStackSketch (zeta in {4, 6}, bit-identical SplitMix64 hash)."""

    def __init__(self, n: int, dim: int, zeta: int = 4, hash_seed: int = 1):
        self.n, self.l = int(n), int(dim)
        self.zeta = int(zeta)
        if self.n < 1 or self.l < 1:
            raise ValueError("SparseStackSketch: bad dims")
        if self.zeta not in (4, 6):
            raise ValueError("SparseStackSketch: zeta must be 4 or 6")
        if self.l < self.zeta:
            raise ValueError("SparseStackSketch: out_dim must be >= zeta")
        self.hash_seed = _U64(int(hash_seed) & 0xFFFFFFFFFFFFFFFF)
        self.scale = 1.0 / math.sqrt(self.zeta)
        q, rem = divmod(self.l, self.zeta)
        self.b = [q + (1 if t < rem else 0) for t in range(self.zeta)]
        self.off = []
        run = 0
        for bt in self.b:
            self.off.append(run)
            run += bt

    def locate(self, js: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        js_u = np.asarray(js, dtype=np.uint64)
        cnt = js_u.shape[0]
        idx = np.empty((cnt, self.zeta), dtype=np.int64)
        sgn = np.empty((cnt, self.zeta), dtype=np.float64)
        golden = _U64(0x9E3779B97F4A7C15)
        with np.errstate(over="ignore"):
            jg = js_u * golden
            for p in range(self.zeta // 2):
                w = _splitmix64(self.hash_seed ^ (jg + _U64(p)))
                lo = w & _U64(0xFFFFFFFF)
                hi = w >> _U64(32)
                t0, t1 = 2 * p, 2 * p + 1
                idx[:, t0] = self.off[t0] + ((lo * _U64(self.b[t0])) >> _U64(32)).astype(np.int64)
                sgn[:, t0] = np.where((lo & _U64(1)) != 0, -self.scale, self.scale)
                idx[:, t1] = self.off[t1] + ((hi * _U64(self.b[t1])) >> _U64(32)).astype(np.int64)
                sgn[:, t1] = np.where((hi & _U64(1)) != 0, -self.scale, self.scale)
        return idx, sgn

    def rows(self, js: np.ndarray) -> np.ndarray:
        idx, sgn = self.locate(js)
        out = np.zeros((idx.shape[0], self.l), dtype=np.float64)
        r_ix = np.arange(idx.shape[0])[:, None]
        out[r_ix, idx] = sgn
        return out

    def apply(self, A) -> np.ndarray:
        if A.shape[1] != self.n:
            raise ValueError("SparseStackSketch::apply: A.shape[1] != n")
        A_arr = A.toarray() if _is_scipy_sparse(A) else np.asarray(A, dtype=np.float64)
        idx, sgn = self.locate(np.arange(self.n, dtype=np.int64))
        out = np.zeros((A_arr.shape[0], self.l), dtype=np.float64)
        for t in range(self.zeta):
            for j in range(self.n):
                out[:, idx[j, t]] += sgn[j, t] * A_arr[:, j]
        return out

    def apply_subblock_right(
        self, D: np.ndarray, col_offset: int = 0, scale: float = 1.0, out: np.ndarray | None = None
    ) -> np.ndarray:
        bm, bn = D.shape
        Yt_out = np.zeros((self.l, bm), dtype=np.float64, order="F") if out is None else out
        if bm == 0 or bn == 0 or scale == 0.0:
            return Yt_out
        if col_offset < 0 or col_offset > self.n - bn:
            raise IndexError("col_offset out of bounds")
        idx, sgn = self.locate(np.arange(col_offset, col_offset + bn, dtype=np.int64))
        D64 = np.asarray(D, dtype=np.float64)
        for t in range(self.zeta):
            w_t = sgn[:, t] * scale
            for c in range(bn):
                Yt_out[idx[c, t], :] += w_t[c] * D64[:, c]
        return Yt_out

    def apply_subblock_left(
        self, D: np.ndarray, row_offset: int = 0, scale: float = 1.0, out: np.ndarray | None = None
    ) -> np.ndarray:
        bm, bn = D.shape
        W_out = np.zeros((self.l, bn), dtype=np.float64, order="F") if out is None else out
        if bm == 0 or bn == 0 or scale == 0.0:
            return W_out
        if row_offset < 0 or row_offset > self.n - bm:
            raise IndexError("row_offset out of bounds")
        idx, sgn = self.locate(np.arange(row_offset, row_offset + bm, dtype=np.int64))
        D64 = np.asarray(D, dtype=np.float64)
        for t in range(self.zeta):
            w_t = sgn[:, t] * scale
            for r in range(bm):
                W_out[idx[r, t], :] += w_t[r] * D64[r, :]
        return W_out


# ----------------------------------------------------------------------------
# Shared numerics (two-pass randomized SVD and error estimates)
# ----------------------------------------------------------------------------
def _svd_from_Bt(Q: np.ndarray, Bt: np.ndarray, k: int):
    """A ~= Q B with B^T = Bt (n x l). Returns U (m x k), S (k), V (n x k)."""
    Qb, Rb = np.linalg.qr(Bt)
    Ur, S, Vrt = np.linalg.svd(Rb)
    k = min(k, S.shape[0])
    return Q @ Vrt.T[:, :k], S[:k], Qb @ Ur[:, :k]


def _safe_matmul(A, B: np.ndarray) -> np.ndarray:
    """Computes A @ B in float64 without allocating a full-matrix float64 copy of float32 A."""
    B = np.asarray(B, dtype=np.float64)
    is_vec = B.ndim == 1
    B2 = B[:, None] if is_vec else B
    m, n = A.shape
    k = B2.shape[1]
    if _is_scipy_sparse(A):
        if A.dtype == np.float64:
            out = np.asarray(A @ B2, dtype=np.float64)
        else:
            A_csr = A if A.format == "csr" else A.tocsr()
            out = np.empty((m, k), dtype=np.float64)
            for r0 in range(0, m, 512):
                r1 = min(m, r0 + 512)
                out[r0:r1] = A_csr[r0:r1].astype(np.float64) @ B2
        return out[:, 0] if is_vec else out
    if isinstance(A, np.ndarray) and A.dtype == np.float64:
        out = A @ B2
        return out[:, 0] if is_vec else out
    out = np.zeros((m, k), dtype=np.float64)
    for r0 in range(0, m, 128):
        r1 = min(m, r0 + 128)
        acc = np.zeros((r1 - r0, k), dtype=np.float64)
        for c0 in range(0, n, 512):
            c1 = min(n, c0 + 512)
            acc += np.asarray(A[r0:r1, c0:c1], dtype=np.float64) @ B2[c0:c1]
        out[r0:r1] = acc
    return out[:, 0] if is_vec else out


def _safe_rmatmul(A, B: np.ndarray) -> np.ndarray:
    """Computes A.T @ B in float64 without allocating a full-matrix float64 copy of float32 A."""
    B = np.asarray(B, dtype=np.float64)
    is_vec = B.ndim == 1
    B2 = B[:, None] if is_vec else B
    m, n = A.shape
    k = B2.shape[1]
    if _is_scipy_sparse(A):
        if A.dtype == np.float64:
            out = np.asarray(A.T @ B2, dtype=np.float64)
        else:
            A_csr = A if A.format == "csr" else A.tocsr()
            out = np.zeros((n, k), dtype=np.float64)
            for r0 in range(0, m, 512):
                r1 = min(m, r0 + 512)
                out += A_csr[r0:r1].astype(np.float64).T @ B2[r0:r1]
        return out[:, 0] if is_vec else out
    if isinstance(A, np.ndarray) and A.dtype == np.float64:
        out = A.T @ B2
        return out[:, 0] if is_vec else out
    out = np.zeros((n, k), dtype=np.float64)
    for c0 in range(0, n, 512):
        c1 = min(n, c0 + 512)
        acc = np.zeros((c1 - c0, k), dtype=np.float64)
        for r0 in range(0, m, 128):
            r1 = min(m, r0 + 128)
            acc += np.asarray(A[r0:r1, c0:c1], dtype=np.float64).T @ B2[r0:r1]
        out[c0:c1] = acc
    return out[:, 0] if is_vec else out


def _is_callable_pair(A) -> bool:
    return isinstance(A, tuple) and len(A) == 2 and callable(A[0]) and callable(A[1])


def _is_chunk_iterable_candidate(A) -> bool:
    if isinstance(A, (np.ndarray, bytes, bytearray, memoryview, str, dict)):
        return False
    if _is_scipy_sparse(A) or isinstance(A, spla.LinearOperator) or _is_callable_pair(A):
        return False
    if inspect.isgenerator(A) or isinstance(A, Iterator):
        return True
    if isinstance(A, (list, tuple)):
        if len(A) == 0:
            return True
        first = A[0]
        if _is_scipy_sparse(first):
            return True
        if isinstance(first, np.ndarray) and first.ndim == 2:
            return True
        if isinstance(first, tuple) and len(first) == 3:
            return True
        if isinstance(first, tuple) and len(first) == 2 and isinstance(first[0], (int, np.integer)):
            return True
        return False
    return isinstance(A, Iterable)


class _LinearOpAdapter:
    """Unified zero-copy / streaming operator adapter for Dense, CSR, LinearOperator, callables, and chunks."""

    def __init__(self, A, shape: tuple[int, int] | None = None, *, caller: str = "rsvd_certified"):
        self.caller = caller
        self.raw = A
        self.kind: str = ""
        self.can_fused_ata: bool = False
        self.peak: float = 1.0  # max |A_ij|; stays 1 for operators, whose entries cannot be read

        if isinstance(A, _LinearOpAdapter):
            self.kind = A.kind
            self.shape = A.shape
            self.can_fused_ata = A.can_fused_ata
            self.raw = A.raw
            self._matvec_fn = getattr(A, "_matvec_fn", None)
            self._rmatvec_fn = getattr(A, "_rmatvec_fn", None)
            self._csr = getattr(A, "_csr", None)
            self._dense = getattr(A, "_dense", None)
            self._chunks_iterable = getattr(A, "_chunks_iterable", None)
            self._chunk_mode = getattr(A, "_chunk_mode", None)
            self._coo_entries = getattr(A, "_coo_entries", 0)
            self.peak = A.peak
            if shape is not None and tuple(shape) != self.shape:
                raise ValueError(f"{caller}: shape {shape} does not match {self.shape}")
            return

        if isinstance(A, spla.LinearOperator):
            m, n = int(A.shape[0]), int(A.shape[1])
            if m < 1 or n < 1:
                raise ValueError(f"{caller}: m and n must be >= 1")
            if shape is not None and (int(shape[0]), int(shape[1])) != (m, n):
                raise ValueError(f"{caller}: shape {shape} does not match A.shape {(m, n)}")
            self.kind = "linop"
            self.shape = (m, n)
            self.can_fused_ata = False
            return

        if _is_callable_pair(A):
            if shape is None or len(shape) != 2:
                raise ValueError(f"{caller}: shape=(m, n) is required for (matvec, rmatvec) callables")
            m, n = int(shape[0]), int(shape[1])
            if m < 1 or n < 1:
                raise ValueError(f"{caller}: m and n must be >= 1")
            self.kind = "callables"
            self.shape = (m, n)
            self._matvec_fn, self._rmatvec_fn = A
            self.can_fused_ata = False
            return

        if _is_scipy_sparse(A):
            m, n = int(A.shape[0]), int(A.shape[1])
            if m < 1 or n < 1:
                raise ValueError(f"{caller}: m and n must be >= 1")
            if shape is not None and (int(shape[0]), int(shape[1])) != (m, n):
                raise ValueError(f"{caller}: shape {shape} does not match A.shape {(m, n)}")
            ip, ix, data = _csr_arrays(A, m, n, caller=caller)
            if data.size:
                if ix.min() < 0 or ix.max() >= n:
                    raise IndexError(f"{caller}: column index outside [0, n)")
            self.peak = 0.0
            self._see(data, "non-finite values")
            self.kind = "csr"
            self.shape = (m, n)
            self._csr = (ip, ix, data, sp.csr_matrix((data, ix, ip), shape=(m, n), copy=False))
            self.can_fused_ata = True
            return

        if _is_chunk_iterable_candidate(A):
            if inspect.isgenerator(A) or isinstance(A, Iterator) or (iter(A) is A):
                raise ValueError(
                    f"{caller}: chunk source must be a re-readable iterable, not a single-shot iterator/generator"
                )
            self._init_chunks(A, shape, caller)
            return

        arr = A if (isinstance(A, np.ndarray) and A.dtype in (np.float32, np.float64)) else np.asarray(A, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
            raise ValueError(f"{caller}: expected a non-empty 2-D array")
        m, n = int(arr.shape[0]), int(arr.shape[1])
        if shape is not None and (int(shape[0]), int(shape[1])) != (m, n):
            raise ValueError(f"{caller}: shape {shape} does not match A.shape {(m, n)}")
        self.peak = 0.0
        for r0 in range(0, m, 128):
            r1 = min(m, r0 + 128)
            for c0 in range(0, n, 512):
                self._see(arr[r0:r1, c0:min(n, c0 + 512)], "non-finite values")
        self.kind = "dense"
        self.shape = (m, n)
        self._dense = arr
        self.can_fused_ata = True

    def _see(self, values: np.ndarray, error: str) -> None:
        p = _peak(values)
        if not math.isfinite(p):
            raise ValueError(f"{self.caller}: {error}")
        self.peak = max(self.peak, p)

    def _init_chunks(self, iterable, shape: tuple[int, int] | None, caller: str):
        self.peak = 0.0
        self._coo_entries = 0
        it1 = iter(iterable)
        if it1 is iterable:
            raise ValueError(f"{caller}: single-shot iterators/generators are not supported")
        total_rows = 0
        inferred_n: int | None = None
        mode: str | None = None
        count = 0

        for item in it1:
            count += 1
            if isinstance(item, tuple) and len(item) == 3:
                if mode not in (None, "coo"):
                    raise ValueError(f"{caller}: cannot mix COO tuples with row-block chunks")
                mode = "coo"
                if shape is None or len(shape) != 2:
                    raise ValueError(f"{caller}: shape=(m, n) is required for COO chunk iterables")
                m_req, n_req = int(shape[0]), int(shape[1])
                r = _as_index_array(item[0], "rows")
                c = _as_index_array(item[1], "cols")
                v = _as_val_array(item[2], "vals")
                if not (r.shape == c.shape == v.shape):
                    raise ValueError(f"{caller}: COO rows/cols/vals must have equal length")
                if v.size:
                    if r.min() < 0 or r.max() >= m_req or c.min() < 0 or c.max() >= n_req:
                        raise IndexError(f"{caller}: COO index outside [0, m) x [0, n)")
                    self._see(v, "non-finite values in COO chunk")
                    self._coo_entries += v.size
            else:
                if mode == "coo":
                    raise ValueError(f"{caller}: cannot mix COO tuples with row-block chunks")
                mode = "row_blocks"
                if _is_scipy_sparse(item):
                    bm, bn = int(item.shape[0]), int(item.shape[1])
                    ip, ix, data = _csr_arrays(item, bm, bn, caller=caller)
                    if data.size:
                        if ix.min() < 0 or ix.max() >= bn:
                            raise IndexError(f"{caller}: column index outside [0, n)")
                        self._see(data, "non-finite values in sparse chunk")
                else:
                    blk = (
                        item
                        if (isinstance(item, np.ndarray) and item.dtype in (np.float32, np.float64))
                        else np.asarray(item, dtype=np.float64)
                    )
                    if blk.ndim != 2:
                        raise ValueError(f"{caller}: expected 2-D row-block chunks")
                    bm, bn = int(blk.shape[0]), int(blk.shape[1])
                    self._see(blk, "non-finite values in dense chunk")
                if inferred_n is None:
                    inferred_n = bn
                elif bn != inferred_n:
                    raise ValueError(f"{caller}: inconsistent chunk column counts ({bn} != {inferred_n})")
                total_rows += bm

        if count == 0:
            raise ValueError(f"{caller}: chunk iterable is empty")

        if mode == "coo":
            assert shape is not None
            m, n = int(shape[0]), int(shape[1])
            if m < 1 or n < 1:
                raise ValueError(f"{caller}: m and n must be >= 1")
            self.kind = "chunks"
            self._chunk_mode = "coo"
            self.shape = (m, n)
            self._chunks_iterable = iterable
            self.can_fused_ata = False
        else:
            assert inferred_n is not None
            m, n = total_rows, inferred_n
            if m < 1 or n < 1:
                raise ValueError(f"{caller}: m and n must be >= 1")
            if shape is not None and (int(shape[0]), int(shape[1])) != (m, n):
                raise ValueError(f"{caller}: shape {shape} does not match chunked shape {(m, n)}")
            self.kind = "chunks"
            self._chunk_mode = "row_blocks"
            self.shape = (m, n)
            self._chunks_iterable = iterable
            self.can_fused_ata = True

    def _row_blocks(self):
        """One pass over the non-empty row blocks, as ``(r0, block)``. The source must still have m rows."""
        m, r0 = self.shape[0], 0
        for item in self._chunks_iterable:
            if not _is_scipy_sparse(item) and not (
                    isinstance(item, np.ndarray) and item.dtype in (np.float32, np.float64)):
                item = np.asarray(item, dtype=np.float64)
            bm = int(item.shape[0])
            if 0 < bm <= m - r0:
                yield r0, item
            r0 += bm
        if r0 != m:
            raise ValueError(
                f"{self.caller}: the chunk source returned {r0} rows on a later pass, expected {m}; "
                "every pass must return the same rows")

    def _coo_blocks(self):
        """One pass over the non-empty COO chunks, as CSR. The source must still have as many entries."""
        seen = 0
        for r_raw, c_raw, v_raw in self._chunks_iterable:
            r = _as_index_array(r_raw, "rows")
            c = _as_index_array(c_raw, "cols")
            v = _as_val_array(v_raw, "vals")
            seen += v.size
            if v.size:
                yield sp.coo_matrix((np.asarray(v, dtype=np.float64), (r, c)), shape=self.shape).tocsr()
        if seen != self._coo_entries:
            raise ValueError(
                f"{self.caller}: the COO chunk source returned {seen} entries on a later pass, expected "
                f"{self._coo_entries}; every pass must return the same entries")

    def divided_by(self, s: float):
        """This stored matrix with every entry divided by `s`, as input for a solver."""
        if self.kind == "dense":
            return np.asarray(self._dense, dtype=np.float64) / s
        if self.kind == "csr":
            ip, ix, data, _ = self._csr
            return sp.csr_matrix((np.asarray(data, dtype=np.float64) / s, ix, ip), shape=self.shape, copy=False)
        return _LinearOpAdapter(_DividedChunks(self._chunks_iterable, s), shape=self.shape, caller=self.caller)

    def matvec(self, x: np.ndarray) -> np.ndarray:
        x1 = np.asarray(x, dtype=np.float64).ravel()
        if x1.shape[0] != self.shape[1]:
            raise ValueError("matvec dimension mismatch")
        if self.kind == "linop":
            return np.asarray(self.raw.matvec(x1), dtype=np.float64).ravel()
        if self.kind == "callables":
            return np.asarray(self._matvec_fn(x1), dtype=np.float64).ravel()
        return self.matmat(x1[:, None])[:, 0]

    def rmatvec(self, y: np.ndarray) -> np.ndarray:
        y1 = np.asarray(y, dtype=np.float64).ravel()
        if y1.shape[0] != self.shape[0]:
            raise ValueError("rmatvec dimension mismatch")
        if self.kind == "linop":
            return np.asarray(self.raw.rmatvec(y1), dtype=np.float64).ravel()
        if self.kind == "callables":
            return np.asarray(self._rmatvec_fn(y1), dtype=np.float64).ravel()
        return self.rmatmat(y1[:, None])[:, 0]

    def matmat(self, B: np.ndarray) -> np.ndarray:
        B2 = np.asarray(B, dtype=np.float64)
        if B2.ndim == 1:
            return self.matvec(B2)
        m, n = self.shape
        k = B2.shape[1]
        if B2.shape[0] != n:
            raise ValueError("matmat dimension mismatch")
        if self.kind == "linop":
            return np.asarray(self.raw.matmat(B2), dtype=np.float64)
        if self.kind == "callables":
            out = np.empty((m, k), dtype=np.float64)
            for j in range(k):
                out[:, j] = np.asarray(self._matvec_fn(B2[:, j]), dtype=np.float64).ravel()
            return out
        if self.kind == "csr":
            ip, ix, data, csr_mat = self._csr
            if _native is not None:
                return np.asarray(_native.csr_matmul(m, n, ip, ix, data, np.asfortranarray(B2), False), dtype=np.float64)
            return _safe_matmul(csr_mat, B2)
        if self.kind == "dense":
            if _native is not None:
                return np.asarray(_native.dense_matmul(self._dense, np.asfortranarray(B2), False), dtype=np.float64)
            return _safe_matmul(self._dense, B2)
        # chunks
        if self._chunk_mode == "coo":
            out = np.zeros((m, k), dtype=np.float64)
            for blk in self._coo_blocks():
                out += blk @ B2
            return out
        out = np.empty((m, k), dtype=np.float64)
        B_f = np.asfortranarray(B2) if _native is not None else B2
        for r0, blk in self._row_blocks():
            out[r0:r0 + blk.shape[0]] = self._block_matmul(blk, B_f, False)
        return out

    def _block_matmul(self, blk, B_f: np.ndarray, transpose: bool) -> np.ndarray:
        if _native is None:
            return _safe_rmatmul(blk, B_f) if transpose else _safe_matmul(blk, B_f)
        if _is_scipy_sparse(blk):
            bm, n = int(blk.shape[0]), self.shape[1]
            ip, ix, data = _csr_arrays(blk, bm, n, caller=self.caller)
            return np.asarray(_native.csr_matmul(bm, n, ip, ix, data, B_f, transpose), dtype=np.float64)
        return np.asarray(_native.dense_matmul(blk, B_f, transpose), dtype=np.float64)

    def rmatmat(self, B: np.ndarray) -> np.ndarray:
        B2 = np.asarray(B, dtype=np.float64)
        if B2.ndim == 1:
            return self.rmatvec(B2)
        m, n = self.shape
        k = B2.shape[1]
        if B2.shape[0] != m:
            raise ValueError("rmatmat dimension mismatch")
        if self.kind == "linop":
            return np.asarray(self.raw.rmatmat(B2), dtype=np.float64)
        if self.kind == "callables":
            out = np.empty((n, k), dtype=np.float64)
            for j in range(k):
                out[:, j] = np.asarray(self._rmatvec_fn(B2[:, j]), dtype=np.float64).ravel()
            return out
        if self.kind == "csr":
            ip, ix, data, csr_mat = self._csr
            if _native is not None:
                return np.asarray(_native.csr_matmul(m, n, ip, ix, data, np.asfortranarray(B2), True), dtype=np.float64)
            return _safe_rmatmul(csr_mat, B2)
        if self.kind == "dense":
            if _native is not None:
                return np.asarray(_native.dense_matmul(self._dense, np.asfortranarray(B2), True), dtype=np.float64)
            return _safe_rmatmul(self._dense, B2)
        # chunks
        out = np.zeros((n, k), dtype=np.float64)
        if self._chunk_mode == "coo":
            for blk in self._coo_blocks():
                out += blk.T @ B2
            return out
        for r0, blk in self._row_blocks():
            B_sub = B2[r0:r0 + blk.shape[0]]
            out += self._block_matmul(blk, np.asfortranarray(B_sub) if _native is not None else B_sub, True)
        return out

    def fused_ata(self, Q: np.ndarray, *, compute_frob: bool = False) -> tuple[np.ndarray, float]:
        """Single-pass Z = A^T (A Q) and optional exact ||A||_F^2 over row-chunks / CSR / Dense."""
        m, n = self.shape
        l = Q.shape[1]
        Q_f = np.asfortranarray(Q, dtype=np.float64)
        Z_f = np.zeros((n, l), dtype=np.float64, order="F")
        frob_sq = 0.0

        if self.kind == "csr":
            ip, ix, data, csr_mat = self._csr
            if _native is not None:
                frob_sq = float(_native.csr_fused_ata(m, n, ip, ix, data, Q_f, Z_f, compute_frob))
                return Z_f, frob_sq
            if compute_frob and data.size:
                for p0 in range(0, data.size, 65536):
                    dv = np.asarray(data[p0:p0 + 65536], dtype=np.float64)
                    frob_sq += float(np.dot(dv, dv))
            for r0 in range(0, m, 512):
                r1 = min(m, r0 + 512)
                sub = csr_mat[r0:r1].astype(np.float64, copy=False)
                W = sub @ Q_f
                Z_f += sub.T @ W
            return Z_f, frob_sq

        if self.kind == "dense":
            arr = self._dense
            if _native is not None:
                frob_sq = float(_native.dense_fused_ata(arr, Q_f, Z_f, compute_frob))
                return Z_f, frob_sq
            if arr.dtype == np.float64:
                for r0 in range(0, m, 256):
                    r1 = min(m, r0 + 256)
                    sub = arr[r0:r1]
                    if compute_frob:
                        frob_sq += float(np.einsum("ij,ij->", sub, sub))
                    W = sub @ Q_f
                    Z_f += sub.T @ W
            else:
                for r0 in range(0, m, 128):
                    r1 = min(m, r0 + 128)
                    W = np.zeros((r1 - r0, l), dtype=np.float64)
                    for c0 in range(0, n, 512):
                        c1 = min(n, c0 + 512)
                        sub = np.asarray(arr[r0:r1, c0:c1], dtype=np.float64)
                        if compute_frob:
                            frob_sq += float(np.einsum("ij,ij->", sub, sub))
                        W += sub @ Q_f[c0:c1]
                    for c0 in range(0, n, 512):
                        c1 = min(n, c0 + 512)
                        sub = np.asarray(arr[r0:r1, c0:c1], dtype=np.float64)
                        Z_f[c0:c1] += sub.T @ W
            return Z_f, frob_sq

        assert self.kind == "chunks" and self._chunk_mode == "row_blocks"
        for _, blk in self._row_blocks():
            bm = int(blk.shape[0])
            if _is_scipy_sparse(blk):
                ip, ix, data = _csr_arrays(blk, bm, n, caller=self.caller)
                if _native is not None:
                    frob_sq += float(_native.csr_fused_ata(bm, n, ip, ix, data, Q_f, Z_f, compute_frob))
                else:
                    if compute_frob and data.size:
                        dv = np.asarray(data, dtype=np.float64)
                        frob_sq += float(np.dot(dv, dv))
                    csr_sub = sp.csr_matrix((data, ix, ip), shape=(bm, n), copy=False).astype(np.float64, copy=False)
                    W = csr_sub @ Q_f
                    Z_f += csr_sub.T @ W
            else:
                if _native is not None:
                    frob_sq += float(_native.dense_fused_ata(blk, Q_f, Z_f, compute_frob))
                elif blk.dtype == np.float64:
                    for r0 in range(0, bm, 256):
                        sub = blk[r0:r0 + 256]
                        if compute_frob:
                            frob_sq += float(np.einsum("ij,ij->", sub, sub))
                        W = sub @ Q_f
                        Z_f += sub.T @ W
                else:
                    for r0 in range(0, bm, 256):
                        r1 = min(bm, r0 + 256)
                        W = np.zeros((r1 - r0, l), dtype=np.float64)
                        for c0 in range(0, n, 1024):
                            c1 = min(n, c0 + 1024)
                            sub = np.asarray(blk[r0:r1, c0:c1], dtype=np.float64)
                            if compute_frob:
                                frob_sq += float(np.einsum("ij,ij->", sub, sub))
                            W += sub @ Q_f[c0:c1]
                        for c0 in range(0, n, 1024):
                            c1 = min(n, c0 + 1024)
                            sub = np.asarray(blk[r0:r1, c0:c1], dtype=np.float64)
                            Z_f[c0:c1] += sub.T @ W
        return Z_f, frob_sq

    def iter_row_matmul(self, B: np.ndarray):
        """Yields (r0, W_block) row-tiles of A @ B without materializing full m x cols."""
        m, n = self.shape
        B_f = np.asfortranarray(B, dtype=np.float64)
        row_tile = max(256, 2 * B_f.shape[1])

        if self.kind == "csr":
            _, _, _, csr_mat = self._csr
            for r0 in range(0, m, row_tile):
                r1 = min(m, r0 + row_tile)
                sub = csr_mat[r0:r1]
                if _native is not None:
                    ip, ix, data = _csr_arrays(sub, r1 - r0, n, caller=self.caller)
                    yield r0, np.asarray(_native.csr_matmul(r1 - r0, n, ip, ix, data, B_f, False), dtype=np.float64)
                else:
                    yield r0, _safe_matmul(sub, B_f)
            return

        if self.kind == "dense":
            arr = self._dense
            for r0 in range(0, m, row_tile):
                r1 = min(m, r0 + row_tile)
                sub = arr[r0:r1]
                if _native is not None:
                    yield r0, np.asarray(_native.dense_matmul(sub, B_f, False), dtype=np.float64)
                else:
                    yield r0, _safe_matmul(sub, B_f)
            return

        if self.kind == "chunks" and self._chunk_mode == "row_blocks":
            for r0, blk in self._row_blocks():
                yield r0, self._block_matmul(blk, B_f, False)
            return

        W_full = self.matmat(B_f)
        for r0 in range(0, m, row_tile):
            r1 = min(m, r0 + row_tile)
            yield r0, W_full[r0:r1]


class _DividedChunks:
    """Re-readable view of a chunk source with every value divided by `s`."""

    def __init__(self, source, s: float):
        self.source, self.s = source, s

    def __iter__(self):
        for item in self.source:
            if isinstance(item, tuple) and len(item) == 3:
                yield item[0], item[1], np.asarray(item[2], dtype=np.float64) / self.s
            elif _is_scipy_sparse(item):
                blk = sp.csr_matrix(item, dtype=np.float64, copy=True)
                blk.data /= self.s
                yield blk
            else:
                yield np.asarray(item, dtype=np.float64) / self.s


def _try_native_matrix_parts(A, shape: tuple[int, int] | None, caller: str):
    """If `_native` is available and `A` is in-memory Dense or CSR, return ('dense', arr) or ('csr', m, n, ip, ix, data)."""
    if _native is None:
        return None
    if isinstance(A, _LinearOpAdapter):
        if A.kind == "dense":
            return ("dense", A._dense)
        if A.kind == "csr":
            m, n = A.shape
            ip, ix, data, _ = A._csr
            return ("csr", m, n, ip, ix, data)
        return None
    if isinstance(A, spla.LinearOperator) or _is_callable_pair(A) or _is_chunk_iterable_candidate(A):
        return None
    if _is_scipy_sparse(A):
        m, n = int(A.shape[0]), int(A.shape[1])
        if m < 1 or n < 1:
            raise ValueError(f"{caller}: m and n must be >= 1")
        if shape is not None and (int(shape[0]), int(shape[1])) != (m, n):
            raise ValueError(f"{caller}: shape {shape} does not match A.shape {(m, n)}")
        ip, ix, data = _csr_arrays(A, m, n, caller=caller)
        return ("csr", m, n, ip, ix, data)
    arr = A if (isinstance(A, np.ndarray) and A.dtype in (np.float32, np.float64)) else np.asarray(A, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"{caller}: expected a non-empty 2-D array")
    m, n = int(arr.shape[0]), int(arr.shape[1])
    if shape is not None and (int(shape[0]), int(shape[1])) != (m, n):
        raise ValueError(f"{caller}: shape {shape} does not match A.shape {(m, n)}")
    return ("dense", arr)


def residual_norm_estimate(
    A,
    Q: np.ndarray,
    r: int = 10,
    seed: int = 7,
    *,
    shape: tuple[int, int] | None = None,
    right: bool = False,
) -> float:
    """With prob >= 1-10^-r:  ||A - QQ^T A||_2 <= this  (HMT eq. 4.3).

    The bound only holds if the probes are independent of Q: probes inside range(Q) would certify any
    error as ~0. `seed` is therefore mixed first, and may equal the seed that produced Q.
    """
    r_int = int(r)
    if r_int < 1:
        raise ValueError("residual_norm_estimate: r must be >= 1")
    sd = int(seed)
    if not (0 <= sd < 2**64):
        raise ValueError("residual_norm_estimate: seed must be in [0, 2**64)")
    parts = _try_native_matrix_parts(A, shape, "residual_norm_estimate")
    if parts is not None:
        Q_arg = None if Q is None else np.asarray(Q, dtype=np.float64)
        if parts[0] == "dense":
            return float(_native.residual_norm_estimate_dense(parts[1], Q_arg, r_int, sd, bool(right)))
        _, m, n, ip, ix, data = parts
        return float(_native.residual_norm_estimate_csr(m, n, ip, ix, data, Q_arg, r_int, sd, bool(right)))

    op = A if isinstance(A, _LinearOpAdapter) else _LinearOpAdapter(A, shape=shape, caller="residual_norm_estimate")
    m, n = op.shape
    G = fill_gaussian_splitmix64(n * r_int, _mix_seed(sd, _CERT_SALT)).reshape((n, r_int), order="F")
    if right:
        if Q is not None and Q.size > 0:
            G = G - Q @ (Q.T @ G)
        AG = op.matmat(G)
    else:
        AG = op.matmat(G)
        if Q is not None and Q.size > 0:
            AG = AG - Q @ (Q.T @ AG)
    return 10.0 * _SQRT_2_OVER_PI * float(_norm(AG, axis=0).max())


def spectral_norm_estimate(
    A,
    iters: int = 12,
    seed: int = 3,
    *,
    shape: tuple[int, int] | None = None,
) -> float:
    it = int(iters)
    if it < 1:
        raise ValueError("spectral_norm_estimate: iters must be >= 1")
    sd = int(seed)
    if not (0 <= sd < 2**64):
        raise ValueError("spectral_norm_estimate: seed must be in [0, 2**64)")
    parts = _try_native_matrix_parts(A, shape, "spectral_norm_estimate")
    if parts is not None:
        if parts[0] == "dense":
            return float(_native.spectral_norm_estimate_dense(parts[1], it, sd))
        _, m, n, ip, ix, data = parts
        return float(_native.spectral_norm_estimate_csr(m, n, ip, ix, data, it, sd))

    op = A if isinstance(A, _LinearOpAdapter) else _LinearOpAdapter(A, shape=shape, caller="spectral_norm_estimate")
    x = fill_gaussian_splitmix64(op.shape[1], sd)
    return _power_sigma(op.matvec, op.rmatvec, x / np.linalg.norm(x), it)


def residual_spectral_estimate(
    A,
    Q: np.ndarray,
    iters: int = 20,
    seed: int = 11,
    *,
    shape: tuple[int, int] | None = None,
    right: bool = False,
    col_mean: np.ndarray | None = None,
) -> float:
    """Power-iteration estimate of ||(I - QQ^T) A||_2 (tight in practice, no guarantee).

    As in `residual_norm_estimate`, `seed` may equal the seed that produced Q.
    """
    it = int(iters)
    if it < 1:
        raise ValueError("residual_spectral_estimate: iters must be >= 1")
    sd = int(seed)
    if not (0 <= sd < 2**64):
        raise ValueError("residual_spectral_estimate: seed must be in [0, 2**64)")
    if col_mean is not None and not right:
        raise ValueError("residual_spectral_estimate: col_mean is only supported with right=True")
    parts = _try_native_matrix_parts(A, shape, "residual_spectral_estimate")
    if parts is not None:
        Q_arg = None if Q is None else np.asarray(Q, dtype=np.float64)
        cm_arg = None if col_mean is None else np.asarray(col_mean, dtype=np.float64)
        if parts[0] == "dense":
            return float(
                _native.residual_spectral_estimate_dense(parts[1], Q_arg, it, sd, bool(right), cm_arg)
            )
        _, m, n, ip, ix, data = parts
        return float(
            _native.residual_spectral_estimate_csr(
                m, n, ip, ix, data, Q_arg, it, sd, bool(right), cm_arg
            )
        )

    op = A if isinstance(A, _LinearOpAdapter) else _LinearOpAdapter(A, shape=shape, caller="residual_spectral_estimate")
    m, n = op.shape
    if col_mean is not None:
        cm = np.asarray(col_mean, dtype=np.float64)
        if cm.ndim != 1 or cm.shape[0] != n or not np.isfinite(cm).all():
            raise ValueError("residual_spectral_estimate: col_mean must be finite 1-D of length n")
        op = _make_centered_np_linop(op, cm)
    has_q = Q is not None and Q.size > 0

    def project_out(v: np.ndarray, passes: int) -> np.ndarray:
        for _ in range(passes if has_q else 0):
            v = v - Q @ (Q.T @ v)
        return v

    x = fill_gaussian_splitmix64(n, _mix_seed(sd, _SPECTRAL_SALT))
    if right:
        x = project_out(x, 2)
    xn = float(np.linalg.norm(x))
    if xn == 0.0:
        return 0.0
    if right:
        return _power_sigma(op.matvec, lambda y: project_out(op.rmatvec(y), 2), x / xn, it)
    return _power_sigma(lambda v: project_out(op.matvec(v), 1), op.rmatvec, x / xn, it)


def _fill_test_matrix_cols(
    n: int, cols: int, test_matrix: str, c_factor: float, seed: int
) -> np.ndarray:
    if cols <= 0:
        return np.empty((n, 0), dtype=np.float64, order="F")
    if test_matrix == "gaussian":
        return fill_gaussian_splitmix64(n * cols, seed).reshape((n, cols), order="F")
    if test_matrix == "rademacher":
        sc = 1.0 / math.sqrt(cols)
        return fill_rademacher_splitmix64(n * cols, seed, sc).reshape((n, cols), order="F")
    if test_matrix == "hsk":
        if _native is not None:
            return np.asarray(
                _native.fill_hsk_test_matrix(int(n), int(cols), float(c_factor), int(seed) & 0xFFFFFFFFFFFFFFFF),
                dtype=np.float64,
            )
        return HybridSketch(n, cols, c_factor, seed).dense()
    raise ValueError(f"test_matrix must be 'gaussian', 'rademacher', or 'hsk', got {test_matrix!r}")


def _span_basis(Z: np.ndarray) -> np.ndarray:
    """Orthonormal basis of span(Z), leaving out zero columns and columns that depend on the others."""
    peak = np.abs(Z).max(axis=0, initial=0.0)
    M = Z[:, peak > 0.0] / peak[peak > 0.0]
    if M.size == 0:
        return np.empty((Z.shape[0], 0), dtype=np.float64, order="F")
    Q, R, _ = sla.qr(M / np.linalg.norm(M, axis=0), mode="economic", pivoting=True, check_finite=False)
    diag = np.abs(np.diag(R))
    return np.asfortranarray(Q[:, :int(np.count_nonzero(diag > 1e-10 * diag[0]))])


def _matrix_hash(M: np.ndarray) -> int:
    """Hash of the values and their positions (-0.0 counts as 0.0), as detail::matrix_hash."""
    bits = (np.asarray(M, dtype=np.float64) + 0.0).ravel(order="F").view(np.uint64)
    return int(np.bitwise_xor.reduce(_splitmix64(bits ^ _splitmix64(np.arange(bits.size, dtype=np.uint64))),
                                     initial=_U64(0)))


def _check_v_init(V_init, n: int) -> np.ndarray:
    V = np.asarray(V_init, dtype=np.float64)
    if V.ndim != 2 or V.shape[0] != n:
        raise ValueError(f"rsvd_certified: V_init must be 2-D with n ({n}) rows, got shape {V.shape}")
    if not np.isfinite(V).all():
        raise ValueError("rsvd_certified: V_init has non-finite values")
    return V


def _warm_start(V: np.ndarray, rank: int, oversample: int, seed: int, m: int, n: int):
    """``(seed_V, oversample, sketch_seed, certificate_seed)`` for a start from V, as hsk::warm_start.

    V is never trusted: fresh random columns always join the block, so a stale or rank-deficient V
    cannot confine the search. The hash of V goes into both seeds, so neither those columns nor the
    certificate probes can be aligned with it in advance.
    """
    oversample = max(oversample, _WARM_SAFETY_COLS)
    width = min(rank + oversample, m, n)
    used = min(V.shape[1], rank, max(0, width - _WARM_SAFETY_COLS))
    h = _matrix_hash(V)
    return (_span_basis(V[:, :used]), oversample,
            _mix_seed(_mix_seed(seed, _WARM_SKETCH_SALT), h), _mix_seed(_mix_seed(seed, _WARM_PROBE_SALT), h))


def _guarded_orth_against(
    Z: np.ndarray, K_prev: np.ndarray, tol: float, base_salt: int
) -> np.ndarray:
    """2-stage SplitMix64 rank-drop guarded QR orthogonalization against K_prev."""
    n, cols = Z.shape
    k_filled = K_prev.shape[1]
    max_orth = min(cols, n - k_filled)
    Z_work = np.array(Z, dtype=np.float64, order="F", copy=True)
    s = _pow2_scale(_peak(Z_work))
    if s != 1.0:  # the basis does not depend on scale, but the norms below do
        Z_work /= s
        tol /= s
    base = _mix_seed(base_salt)  # mixed first: base_salt ^ (counter * constant) can cancel to the user seed
    salt_ctr = 1

    def _project_out(B: np.ndarray) -> np.ndarray:
        if k_filled > 0:
            for _ in range(2):
                B = B - K_prev @ (K_prev.T @ B)
        return B

    # Pre-QR guard: replace columns with ||Z[:, j]||_2 <= tol
    col_norms = np.linalg.norm(Z_work[:, :max_orth], axis=0)
    for j in range(max_orth):
        if col_norms[j] <= tol:
            s_j = _mix_seed(base, salt_ctr * 0x9E3779B97F4A7C15)
            salt_ctr += 1
            g = fill_gaussian_splitmix64(n, s_j)
            Z_work[:, j] = _project_out(g[:, None])[:, 0]

    Q_out, R = sla.qr(Z_work, mode="economic", overwrite_a=True, check_finite=False)

    # Post-QR guard: check |R[j, j]| <= tol
    need_reqr = False
    for j in range(max_orth):
        if j >= R.shape[0] or abs(float(R[j, j])) <= tol:
            s_j = _mix_seed(base, salt_ctr * 0xBF58476D1CE4E5B9)
            salt_ctr += 1
            g = fill_gaussian_splitmix64(n, s_j)
            Q_out[:, j] = _project_out(g[:, None])[:, 0]
            need_reqr = True
    if need_reqr:
        Q_out, R = sla.qr(
            np.array(Q_out, dtype=np.float64, order="F", copy=True),
            mode="economic",
            overwrite_a=True,
            check_finite=False,
        )

    # Polish orthogonality against K_prev so ||K_prev^T Q_out|| < 1e-15 even after small R[j,j]
    if k_filled > 0 and max_orth > 0:
        Q_sub = np.asfortranarray(_project_out(Q_out[:, :max_orth]))
        Q_pol, R_pol = sla.qr(Q_sub, mode="economic", overwrite_a=True, check_finite=False)
        deg = False
        for j in range(max_orth):
            if j >= R_pol.shape[0] or abs(float(R_pol[j, j])) <= 1e-12:
                s_j = _mix_seed(base, salt_ctr * 0x94D049BB133111EB)
                salt_ctr += 1
                g = fill_gaussian_splitmix64(n, s_j)
                Q_pol[:, j] = _project_out(g[:, None])[:, 0]
                deg = True
        if deg:
            Q_pol = np.asfortranarray(_project_out(Q_pol))
            Q_pol, _ = sla.qr(Q_pol, mode="economic", overwrite_a=True, check_finite=False)
        Q_out[:, :max_orth] = Q_pol

    return Q_out


def _build_condition_safe_u(
    W_u: np.ndarray, S: np.ndarray, m: int, seed: int
) -> np.ndarray:
    """Condition-safe left singular vector construction from W_u = A @ V without dividing by 0."""
    k = S.shape[0]
    U = np.empty((m, k), dtype=np.float64)
    s0 = float(S[0]) if k > 0 else 0.0
    abs_floor = 1e-15 * s0
    salt_ctr = 1
    W_work = np.array(W_u, dtype=np.float64, copy=True)

    for j in range(k):
        w = W_work[:, j]
        pre_nrm = float(_norm(w))
        if j > 0:
            U_prev = U[:, :j]
            for _ in range(2):
                w = w - U_prev @ (U_prev.T @ w)
        nrm = float(_norm(w))
        if s0 <= 0.0 or float(S[j]) <= abs_floor or nrm <= abs_floor or nrm <= 1e-13 * pre_nrm:
            for _ in range(4):
                s_j = (int(seed) ^ 0xD1B54A32D192ED03 ^ (salt_ctr * 0x9E3779B97F4A7C15)) & 0xFFFFFFFFFFFFFFFF
                salt_ctr += 1
                g = fill_gaussian_splitmix64(m, s_j)
                if j > 0:
                    U_prev = U[:, :j]
                    for _ in range(2):
                        g = g - U_prev @ (U_prev.T @ g)
                gn = float(np.linalg.norm(g))
                if gn > 1e-12:
                    U[:, j] = g / gn
                    break
        else:
            u_col = w / nrm
            if j > 0 and nrm < 1e-4 * pre_nrm:
                U_prev = U[:, :j]
                u_col = u_col - U_prev @ (U_prev.T @ u_col)
                gn = float(np.linalg.norm(u_col))
                if gn > 0.0:
                    u_col = u_col / gn
            U[:, j] = u_col
    return U


def _streaming_tsqr_finalize(
    op: _LinearOpAdapter,
    K_used: np.ndarray,
    k_out: int,
    *,
    seed: int,
    compute_u: bool = True,
) -> tuple[np.ndarray | None, np.ndarray, np.ndarray]:
    """Condition-safe Streaming TSQR finalization over W_i = A_i @ K_used (never eigh((AK)^T(AK)))."""
    m, n = op.shape
    Ks = K_used.shape[1]
    R_acc: np.ndarray | None = None
    cached_W_full: np.ndarray | None = None

    if not op.can_fused_ata:
        # Matrix-free LinearOperator / callables / COO: one matmat(K_used) pass, then row-tile TSQR
        cached_W_full = op.matmat(K_used)
        row_tile = max(256, 2 * Ks)
        blocks_iter = ((r0, cached_W_full[r0:min(m, r0 + row_tile)]) for r0 in range(0, m, row_tile))
    else:
        blocks_iter = op.iter_row_matmul(K_used)

    for _, Wi in blocks_iter:
        if Wi.shape[0] == 0:
            continue
        Ri = np.linalg.qr(Wi, mode="r") if Wi.shape[0] > Ks else Wi
        if R_acc is None:
            R_acc = np.linalg.qr(Ri, mode="r")
        else:
            stacked = np.vstack((R_acc, Ri))
            R_acc = np.linalg.qr(stacked, mode="r")

    if R_acc is None:
        S_zero = np.zeros(k_out, dtype=np.float64)
        U_zero = np.eye(m, k_out, dtype=np.float64) if compute_u else None
        return U_zero, S_zero, np.eye(n, k_out, dtype=np.float64)

    _, S_r, Vt_r = sla.svd(R_acc, full_matrices=False, check_finite=False)
    k_eff = min(k_out, S_r.shape[0])
    S = np.zeros(k_out, dtype=np.float64)
    S[:k_eff] = S_r[:k_eff]

    if k_out > 0 and S[0] == 0.0:
        U_zero = np.eye(m, k_out, dtype=np.float64) if compute_u else None
        return U_zero, S, np.eye(n, k_out, dtype=np.float64)

    V = np.zeros((n, k_out), dtype=np.float64)
    V[:, :k_eff] = K_used @ Vt_r[:k_eff, :].T
    if k_eff < k_out:
        Z_rem = fill_gaussian_splitmix64(n * (k_out - k_eff), int(seed) ^ 0x33333333).reshape(
            (n, k_out - k_eff), order="F"
        )
        for _ in range(2):
            Z_rem = Z_rem - V[:, :k_eff] @ (V[:, :k_eff].T @ Z_rem)
        V[:, k_eff:] = _guarded_orth_against(Z_rem, V[:, :k_eff], 1e-13, int(seed) ^ 0x44444444)

    if not compute_u:
        return None, S, V

    if cached_W_full is not None:
        W_u = np.zeros((m, k_out), dtype=np.float64)
        W_u[:, :k_eff] = cached_W_full @ Vt_r[:k_eff, :].T
    else:
        W_u = np.empty((m, k_out), dtype=np.float64)
        for r0, blk_u in op.iter_row_matmul(V):
            W_u[r0:r0 + blk_u.shape[0]] = blk_u
    U = _build_condition_safe_u(W_u, S, m, seed)
    return U, S, V


def _block_krylov_tsqr(
    op: _LinearOpAdapter,
    *,
    rank: int,
    oversample: int,
    power_iters: int,
    method: str,
    test_matrix: str,
    c_factor: float,
    seed: int,
    compute_u: bool,
    seed_V: np.ndarray | None = None,
) -> tuple[np.ndarray | None, np.ndarray, np.ndarray]:
    m, n = op.shape
    min_mn = min(m, n)
    k_out = min(rank, min_mn)
    l = min(rank + oversample, min_mn)
    q = int(power_iters)
    sd = int(seed) & 0xFFFFFFFFFFFFFFFF
    has_seed = seed_V is not None and seed_V.shape[1] > 0

    Q_init = np.empty((n, l), dtype=np.float64, order="F")
    k0 = 0
    if has_seed:
        assert seed_V is not None
        k0 = min(seed_V.shape[1], l)
        Q_init[:, :k0] = seed_V[:, :k0]
    if k0 < l:
        fill_sd = (sd ^ 0x5EED5EED5EED5EED) if has_seed else sd
        Q_init[:, k0:l] = _fill_test_matrix_cols(n, l - k0, test_matrix, c_factor, fill_sd)

    K_empty = np.empty((n, 0), dtype=np.float64)
    Q = _guarded_orth_against(Q_init, K_empty, 1e-13, sd ^ 0xA1B2C3D4E5F60718)
    del Q_init

    blocks = max(1, q + (1 if has_seed else 0)) if method == "krylov" else (2 if has_seed else 1)
    K_cap = min(blocks * l, min_mn)
    K = np.empty((n, K_cap), dtype=np.float64)
    k_filled = 0

    if has_seed or q == 0:
        take0 = min(l, K_cap)
        K[:, :take0] = Q[:, :take0]
        k_filled = take0

    frob_A_sq = frob_A = 0.0
    for t in range(q):
        step_salt = (sd ^ ((t + 1) * 0x9E3779B97F4A7C15)) & 0xFFFFFFFFFFFFFFFF
        if op.can_fused_ata:
            Z, step_frob_sq = op.fused_ata(Q, compute_frob=(t == 0))
            if t == 0:
                frob_A_sq = step_frob_sq
                if frob_A_sq == 0.0:
                    U0 = np.eye(m, k_out, dtype=np.float64) if compute_u else None
                    return U0, np.zeros(k_out, dtype=np.float64), np.eye(n, k_out, dtype=np.float64)
            tol = 1e-13 * frob_A_sq
        else:
            # Alternating 2-pass LinearOperator / unsorted COO path: Y = A Q -> QR -> Z = A^T Q_Y
            Y = op.matmat(Q)
            if t == 0:
                frob_A = math.sqrt(n / max(1, l)) * float(_norm(Y))
                if frob_A == 0.0:
                    U0 = np.eye(m, k_out, dtype=np.float64) if compute_u else None
                    return U0, np.zeros(k_out, dtype=np.float64), np.eye(n, k_out, dtype=np.float64)
            tol = 1e-13 * frob_A
            Q_Y, _ = np.linalg.qr(Y, mode="reduced")
            Z = op.rmatmat(Q_Y)

        if method == "krylov":
            if k_filled >= K_cap:
                break
            if k_filled > 0:
                K_cur = K[:, :k_filled]
                for _ in range(2):
                    Z = Z - K_cur @ (K_cur.T @ Z)
                if float(_norm(Z)) <= tol:
                    break
            Q_next = _guarded_orth_against(Z, K[:, :k_filled], tol, step_salt)
            take = min(l, K_cap - k_filled)
            K[:, k_filled:k_filled + take] = Q_next[:, :take]
            k_filled += take
            Q = Q_next
        else:
            Q = _guarded_orth_against(Z, K_empty, tol, step_salt)

    if method == "subspace" and q > 0:
        if has_seed and k_filled < K_cap:
            Z_sub = Q
            for _ in range(2):
                Z_sub = Z_sub - K[:, :k_filled] @ (K[:, :k_filled].T @ Z_sub)
            if float(np.linalg.norm(Z_sub, ord="fro")) > 1e-13:
                Q_next = _guarded_orth_against(Z_sub, K[:, :k_filled], 1e-13, sd ^ 0x7777)
                take = min(l, K_cap - k_filled)
                K[:, k_filled:k_filled + take] = Q_next[:, :take]
                k_filled += take
        elif not has_seed:
            take = min(l, K_cap)
            K[:, :take] = Q[:, :take]
            k_filled = take

    return _streaming_tsqr_finalize(op, K[:, :k_filled], k_out, seed=sd, compute_u=compute_u)


def _rsvd_certified_cuda(A, rank, oversample, power_iters, seed, method, compute_u, shape,
                         tile_rows: int = 4096, col_mean: np.ndarray | None = None,
                         V_init: np.ndarray | None = None) -> CertifiedSVDResult:
    """device='cuda': out-of-core pipelined Block Krylov over a 2-slot pinned ring buffer.

    Dense / SciPy-sparse in-memory inputs and re-readable row-block chunk iterables are supported.
    The certificate is computed on the host with the same SplitMix64 estimator as the CPU path.
    """
    cuda = _get_cuda_module()
    rank, oversample, power_iters, seed = int(rank), int(oversample), int(power_iters), int(seed)
    if rank < 1 or oversample < 0 or power_iters < 0:
        raise ValueError("rsvd_certified: rank >= 1, oversample >= 0, power_iters >= 0 required")
    if method not in ("krylov", "subspace"):
        raise ValueError(f"rsvd_certified: method must be 'krylov' or 'subspace', got {method!r}")
    op = A if isinstance(A, _LinearOpAdapter) else _LinearOpAdapter(A, shape=shape, caller="rsvd_certified")
    if not op.can_fused_ata:
        raise ValueError("rsvd_certified(device='cuda'): needs dense, CSR, or row-block chunk input")
    m, n = op.shape
    cm = None if col_mean is None else np.asarray(col_mean, dtype=np.float64)
    if cm is not None and (cm.ndim != 1 or cm.shape[0] != n or not np.isfinite(cm).all()):
        raise ValueError("rsvd_certified: col_mean must be finite 1-D of length n")
    scaled = _rsvd_rescaled(op, cm, rank=rank, oversample=oversample, power_iters=power_iters, seed=seed,
                            method=method, compute_u=compute_u, device="cuda", V_init=V_init)
    if scaled is not None:
        return scaled
    cert_seed, warm = seed, {}
    if V_init is not None:
        V0, oversample, seed, cert_seed = _warm_start(
            _check_v_init(V_init, n), rank, oversample, seed, m, n)
        if V0.shape[1]:
            warm["seed_v"] = V0
    if op.kind in ("dense", "csr"):
        def fill(_t, r0, rows):
            if op.kind == "dense":
                tile = np.ascontiguousarray(op._dense[r0:r0 + rows], dtype=np.float64)
                if cm is not None:
                    tile = tile - cm[None, :]
                return tile
            raise RuntimeError("CUDA extension lacks the native CSR Block Krylov entry point")
    else:
        def fill(_t, r0, rows):
            out = np.empty((rows, n), dtype=np.float64)
            r1 = r0 + rows
            for pos, item in op._row_blocks():
                end = pos + int(item.shape[0])
                lo, hi = max(pos, r0), min(end, r1)
                if lo < hi:
                    if _is_scipy_sparse(item):
                        item = item.tocsr()
                    blk = item[lo - pos:hi - pos]
                    out[lo - r0:hi - r0] = blk.toarray() if _is_scipy_sparse(blk) else np.asarray(blk, dtype=np.float64)
                if end >= r1 and r1 < m:  # the last tile reads to the end, which checks the row total
                    break
            if cm is not None:
                out -= cm[None, :]
            return out
    if op.kind == "csr":
        if not hasattr(cuda, "pipelined_block_krylov_csr"):
            raise RuntimeError("CUDA extension lacks the native CSR Block Krylov entry point")
        # Canonicalize duplicate column entries before native staging. This preserves
        # SciPy CSR's summed-duplicate semantics while keeping the input sparse.
        csr_native = op._csr[3].copy()
        if not csr_native.has_canonical_format:
            csr_native.sum_duplicates()
        ip, ix, data = _csr_arrays(csr_native, m, n, caller="rsvd_certified")
        U, S, V = cuda.pipelined_block_krylov_csr(
            m, n, ip, ix, data, rank, oversample, power_iters, method, seed,
            bool(compute_u), int(min(tile_rows, m)), cm, **warm)
    else:
        U, S, V = cuda.pipelined_block_krylov_stream(
            m, n, int(min(tile_rows, m)), fill, rank, oversample, power_iters, method, seed, bool(compute_u),
            **warm)
    U = None if U is None else np.asarray(U)
    S, V = np.asarray(S), np.asarray(V)
    cert_op = _make_centered_np_linop(op, cm) if cm is not None else op
    cert = residual_norm_estimate(cert_op, U if compute_u else V, seed=cert_seed, right=not compute_u)
    return CertifiedSVDResult(U, S, V, float(cert))


def _rsvd_rescaled(op: _LinearOpAdapter, cm: np.ndarray | None, **kwargs) -> CertifiedSVDResult | None:
    """Solve for A / s when squares of A's entries would overflow or vanish. None if they are safe."""
    s = _pow2_scale(max(op.peak, 0.0 if cm is None else _peak(cm)))
    if s == 1.0:
        return None
    U, S, V, cert = rsvd_certified(op.divided_by(s), col_mean=None if cm is None else cm / s, **kwargs)
    return CertifiedSVDResult(U, S * s, V, cert * s)


def _make_centered_np_linop(op: _LinearOpAdapter, cm: np.ndarray) -> _LinearOpAdapter:
    """Cancellation-safe pure-NumPy adapter for (A - 1 * cm^T) without densifying sparse A."""
    m, n = op.shape
    if op.kind == "dense":
        arr = op._dense

        def _mv_dense(B):
            B_arr = np.asarray(B, dtype=np.float64)
            is_1d = B_arr.ndim == 1
            B2 = B_arr[:, None] if is_1d else B_arr
            out = np.empty((m, B2.shape[1]), dtype=np.float64)
            for r0 in range(0, m, 256):
                r1 = min(m, r0 + 256)
                sub = np.asarray(arr[r0:r1], dtype=np.float64) - cm[None, :]
                out[r0:r1] = sub @ B2
            return out[:, 0] if is_1d else out

        def _rmv_dense(W):
            W_arr = np.asarray(W, dtype=np.float64)
            is_1d = W_arr.ndim == 1
            W2 = W_arr[:, None] if is_1d else W_arr
            out = np.zeros((n, W2.shape[1]), dtype=np.float64)
            for r0 in range(0, m, 256):
                r1 = min(m, r0 + 256)
                sub = np.asarray(arr[r0:r1], dtype=np.float64) - cm[None, :]
                out += sub.T @ W2[r0:r1]
            return out[:, 0] if is_1d else out

        lo = spla.LinearOperator((m, n), matvec=_mv_dense, rmatvec=_rmv_dense,
                                 matmat=_mv_dense, rmatmat=_rmv_dense, dtype=np.float64)
        return _LinearOpAdapter(lo, shape=(m, n), caller=op.caller)

    if op.kind == "csr":
        ip, ix, data, _ = op._csr
        data64 = np.asarray(data, dtype=np.float64)
        mu_hit = cm[ix]
        A_diff = sp.csr_matrix((data64 - mu_hit, ix, ip), shape=(m, n), copy=False)
        A_mu = sp.csr_matrix((mu_hit, ix, ip), shape=(m, n), copy=False)

        def _mv_csr(B):
            B_arr = np.asarray(B, dtype=np.float64)
            is_1d = B_arr.ndim == 1
            B2 = B_arr[:, None] if is_1d else B_arr
            muB = cm @ B2  # (k,)
            out = np.asarray(A_diff @ B2, dtype=np.float64) - (muB[None, :] - np.asarray(A_mu @ B2, dtype=np.float64))
            return out[:, 0] if is_1d else out

        A_one = sp.csr_matrix((np.ones_like(data64), ix, ip), shape=(m, n), copy=False)

        def _rmv_csr(W):
            W_arr = np.asarray(W, dtype=np.float64)
            is_1d = W_arr.ndim == 1
            W2 = W_arr[:, None] if is_1d else W_arr
            w_total = W2.sum(axis=0)  # (k,)
            w_hit = np.asarray(A_one.T @ W2, dtype=np.float64)
            out = np.asarray(A_diff.T @ W2, dtype=np.float64) - cm[:, None] * (w_total[None, :] - w_hit)
            return out[:, 0] if is_1d else out

        lo = spla.LinearOperator((m, n), matvec=_mv_csr, rmatvec=_rmv_csr,
                                 matmat=_mv_csr, rmatmat=_rmv_csr, dtype=np.float64)
        return _LinearOpAdapter(lo, shape=(m, n), caller=op.caller)

    def _mv_gen(B):
        B_arr = np.asarray(B, dtype=np.float64)
        is_1d = B_arr.ndim == 1
        B2 = B_arr[:, None] if is_1d else B_arr
        out = op.matmat(B2) - (cm @ B2)[None, :]
        return out[:, 0] if is_1d else out

    def _rmv_gen(W):
        W_arr = np.asarray(W, dtype=np.float64)
        is_1d = W_arr.ndim == 1
        W2 = W_arr[:, None] if is_1d else W_arr
        out = op.rmatmat(W2) - cm[:, None] * W2.sum(axis=0)[None, :]
        return out[:, 0] if is_1d else out

    lo = spla.LinearOperator((m, n), matvec=_mv_gen, rmatvec=_rmv_gen,
                             matmat=_mv_gen, rmatmat=_rmv_gen, dtype=np.float64)
    return _LinearOpAdapter(lo, shape=(m, n), caller=op.caller)


def rsvd_certified(
    A,
    rank: int,
    oversample: int = 10,
    power_iters: int = 2,
    c_factor: float = 8.0,
    seed: int = 42,
    *,
    method: Literal["krylov", "subspace"] = "krylov",
    test_matrix: Literal["gaussian", "rademacher", "hsk"] = "gaussian",
    init_sketch: _StreamingBase | None = None,
    shape: tuple[int, int] | None = None,
    compute_u: bool = True,
    device: Literal["cpu", "cuda"] = "cpu",
    col_mean: np.ndarray | None = None,
    V_init: np.ndarray | None = None,
) -> CertifiedSVDResult:
    """Certified multi-pass randomized SVD (Block Krylov / Subspace + Streaming TSQR).

    `V_init` (n x r) warm-starts from a right basis, such as the ``V`` of an earlier, similar matrix.
    Its leading `rank` columns join at least 4 fresh random ones, so a stale or wrong basis costs
    accuracy at worst, and the certificate still bounds the error: its probes depend on `V_init` only
    through a hash. With a good `V_init`, a smaller `power_iters` reaches the same accuracy.
    """
    _check_device(device)
    if V_init is not None and init_sketch is not None:
        raise ValueError("rsvd_certified: pass either init_sketch or V_init, not both")
    if device == "cuda":
        if init_sketch is not None:
            raise ValueError("rsvd_certified(device='cuda'): init_sketch is not supported on CUDA")
        if test_matrix != "gaussian":
            raise ValueError(
                f"rsvd_certified(device='cuda'): only test_matrix='gaussian' is supported, got {test_matrix!r}"
            )
        if float(c_factor) != 8.0 and test_matrix != "gaussian":
            raise ValueError("rsvd_certified(device='cuda'): non-default c_factor is not supported on CUDA")
        return _rsvd_certified_cuda(A, rank, oversample, power_iters, seed, method, compute_u, shape,
                                    col_mean=col_mean, V_init=V_init)
    rank = int(rank)
    oversample = int(oversample)
    power_iters = int(power_iters)
    c_factor = float(c_factor)
    seed = int(seed)
    compute_u = bool(compute_u)

    if rank < 1:
        raise ValueError("rsvd_certified: rank must be >= 1")
    if oversample < 0:
        raise ValueError("rsvd_certified: oversample must be >= 0")
    if power_iters < 0:
        raise ValueError("rsvd_certified: power_iters must be >= 0")
    if not (2.0 <= c_factor <= 64.0):
        raise ValueError("rsvd_certified: c_factor must be in [2, 64]")
    if not (0 <= seed < 2**64):
        raise ValueError("rsvd_certified: seed must be in [0, 2**64)")
    if method not in ("krylov", "subspace"):
        raise ValueError(f"rsvd_certified: method must be 'krylov' or 'subspace', got {method!r}")
    if test_matrix not in ("gaussian", "rademacher", "hsk"):
        raise ValueError(f"rsvd_certified: test_matrix must be 'gaussian', 'rademacher', or 'hsk', got {test_matrix!r}")
    if init_sketch is not None and not isinstance(init_sketch, _StreamingBase):
        raise TypeError("rsvd_certified: init_sketch must be a StreamingSketch instance")

    cm_vec: np.ndarray | None = None
    if col_mean is not None:
        cm_vec = np.asarray(col_mean, dtype=np.float64)
        if cm_vec.ndim != 1:
            raise ValueError("rsvd_certified: col_mean must be a 1-D array")
        if not np.isfinite(cm_vec).all():
            raise ValueError("rsvd_certified: col_mean must be finite")

    # Fast native dispatch for in-memory CSR and Dense inputs
    if not isinstance(A, _LinearOpAdapter) and not isinstance(A, spla.LinearOperator) and not _is_callable_pair(A) and not _is_chunk_iterable_candidate(A):
        if _is_scipy_sparse(A):
            m, n = int(A.shape[0]), int(A.shape[1])
            if m < 1 or n < 1:
                raise ValueError("rsvd_certified: m and n must be >= 1")
            if shape is not None and (int(shape[0]), int(shape[1])) != (m, n):
                raise ValueError(f"rsvd_certified: shape {shape} does not match A.shape {(m, n)}")
            if cm_vec is not None and cm_vec.shape[0] != n:
                raise ValueError(f"rsvd_certified: col_mean length {cm_vec.shape[0]} != n ({n})")
            if V_init is not None:
                V_init = _check_v_init(V_init, n)
            seed_V = None
            if init_sketch is not None:
                if (init_sketch.p.m, init_sketch.p.n) != (m, n):
                    raise ValueError("rsvd_certified: init_sketch shape does not match A")
                l_eff = min(rank + oversample, m, n)
                k0 = min(init_sketch.p.rank, l_eff)
                seed_V = init_sketch.finalize(k0).V
            if _native is not None:
                ip, ix, data = _csr_arrays(A, m, n, caller="rsvd_certified")
                U, S, V, cert = _native.block_krylov_csr(
                    m, n, ip, ix, data, rank, oversample, power_iters,
                    method, test_matrix, c_factor, seed, compute_u, seed_V, cm_vec, V_init,
                )
                return CertifiedSVDResult(U, S, V, float(cert))
        else:
            arr = A if (isinstance(A, np.ndarray) and A.dtype in (np.float32, np.float64)) else np.asarray(A, dtype=np.float64)
            if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
                raise ValueError("rsvd_certified: expected a non-empty 2-D array")
            m, n = int(arr.shape[0]), int(arr.shape[1])
            if shape is not None and (int(shape[0]), int(shape[1])) != (m, n):
                raise ValueError(f"rsvd_certified: shape {shape} does not match A.shape {(m, n)}")
            if cm_vec is not None and cm_vec.shape[0] != n:
                raise ValueError(f"rsvd_certified: col_mean length {cm_vec.shape[0]} != n ({n})")
            if init_sketch is not None and (init_sketch.p.m, init_sketch.p.n) != (m, n):
                raise ValueError("rsvd_certified: init_sketch shape does not match A")
            if V_init is not None:
                V_init = _check_v_init(V_init, n)
            if _native is not None:
                seed_V = None
                if init_sketch is not None and (rank + oversample < min(m, n)):
                    l_eff = min(rank + oversample, m, n)
                    k0 = min(init_sketch.p.rank, l_eff)
                    seed_V = init_sketch.finalize(k0).V
                U, S, V, cert = _native.block_krylov_dense(
                    arr, rank, oversample, power_iters,
                    method, test_matrix, c_factor, seed, compute_u, seed_V, cm_vec, V_init,
                )
                return CertifiedSVDResult(U, S, V, float(cert))
            # Pure-NumPy / SciPy exact thin-SVD crossover for in-memory dense arrays
            min_mn = min(m, n)
            if rank + oversample >= min_mn:
                for r0 in range(0, m, 128):
                    r1 = min(m, r0 + 128)
                    for c0 in range(0, n, 512):
                        if not np.isfinite(arr[r0:r1, c0:min(n, c0 + 512)]).all():
                            raise ValueError("rsvd_certified: non-finite values")
                A64 = np.array(arr, dtype=np.float64, copy=True)
                if cm_vec is not None:
                    A64 -= cm_vec[None, :]
                U_full, S_full, Vt_full = sla.svd(A64, full_matrices=False, check_finite=False)
                k_eff = min(rank, min_mn)
                cert = float(S_full[k_eff]) if k_eff < len(S_full) else 0.0
                U_out = U_full[:, :k_eff] if compute_u else None
                V_out = Vt_full[:k_eff, :].T
                return CertifiedSVDResult(U_out, S_full[:k_eff], V_out, cert)

    op = A if isinstance(A, _LinearOpAdapter) else _LinearOpAdapter(A, shape=shape, caller="rsvd_certified")
    m, n = op.shape
    if cm_vec is not None:
        if cm_vec.shape[0] != n:
            raise ValueError(f"rsvd_certified: col_mean length {cm_vec.shape[0]} != n ({n})")
    scaled = _rsvd_rescaled(op, cm_vec, rank=rank, oversample=oversample, power_iters=power_iters,
                            c_factor=c_factor, seed=seed, method=method, test_matrix=test_matrix,
                            init_sketch=init_sketch, compute_u=compute_u, V_init=V_init)
    if scaled is not None:
        return scaled
    if cm_vec is not None:
        op = _make_centered_np_linop(op, cm_vec)
    seed_V = None
    if init_sketch is not None:
        if (init_sketch.p.m, init_sketch.p.n) != (m, n):
            raise ValueError("rsvd_certified: init_sketch shape does not match A")
        l_eff = min(rank + oversample, m, n)
        k0 = min(init_sketch.p.rank, l_eff)
        seed_V = init_sketch.finalize(k0).V
    cert_seed = seed
    if V_init is not None:
        seed_V, oversample, seed, cert_seed = _warm_start(
            _check_v_init(V_init, n), rank, oversample, seed, m, n)

    U, S, V = _block_krylov_tsqr(
        op,
        rank=rank,
        oversample=oversample,
        power_iters=power_iters,
        method=method,
        test_matrix=test_matrix,
        c_factor=c_factor,
        seed=seed,
        compute_u=compute_u,
        seed_V=seed_V,
    )
    cert = residual_norm_estimate(op, U if compute_u else V, seed=cert_seed, right=not compute_u)
    return CertifiedSVDResult(U, S, V, float(cert))


def adaptive_rsvd(
    A,
    rel_tol: float,
    max_rank: int,
    oversample: int = 10,
    power_iters: int = 2,
    seed: int = 42,
    rigorous: bool = False,
    *,
    method: Literal["krylov", "subspace"] = "krylov",
    test_matrix: Literal["gaussian", "rademacher", "hsk"] = "gaussian",
    shape: tuple[int, int] | None = None,
    compute_u: bool = True,
    device: Literal["cpu", "cuda"] = "cpu",
) -> AdaptiveSVDResult:
    """Double the rank until the residual is <= rel_tol * ||A||_2.

    Returns AdaptiveSVDResult(U, S, V, bound, est, norm). If `max_rank` is reached first, the result
    is still returned, with a RuntimeWarning: compare `est` (or `bound`) with ``rel_tol * norm``.
    """
    _check_device(device)
    rel_tol = float(rel_tol)
    max_rank = int(max_rank)
    if not math.isfinite(rel_tol) or rel_tol < 0.0:
        raise ValueError("adaptive_rsvd: rel_tol must be finite and >= 0")
    if max_rank < 1:
        raise ValueError("adaptive_rsvd: max_rank must be >= 1")

    op = A if isinstance(A, _LinearOpAdapter) else _LinearOpAdapter(A, shape=shape, caller="adaptive_rsvd")
    is_in_memory = op.kind in ("dense", "csr")
    A_pass = A if is_in_memory else op
    s = _pow2_scale(op.peak)
    if s != 1.0:
        U, S, V, bound, est, norm = adaptive_rsvd(
            op.divided_by(s), rel_tol, max_rank, oversample, power_iters, seed, rigorous,
            method=method, test_matrix=test_matrix, compute_u=compute_u, device=device)
        return AdaptiveSVDResult(U, S * s, V, bound * s, est * s, norm * s)

    norm = spectral_norm_estimate(op)
    target = rel_tol * norm
    kmax = min(max_rank, *op.shape)
    k = 8
    while True:
        k = min(k, kmax)
        U, S, V, bound = rsvd_certified(
            A_pass,
            k,
            oversample=oversample,
            power_iters=power_iters,
            seed=seed,
            method=method,
            test_matrix=test_matrix,
            shape=op.shape,
            compute_u=compute_u,
            device=device,
        )
        if rigorous:
            est = bound
        else:
            est = residual_spectral_estimate(op, U if compute_u else V, seed=seed, right=not compute_u)
        met = est <= target
        if met or k >= kmax:
            if not met and k < min(op.shape):  # at full rank the factorization is exact up to rounding
                warnings.warn(
                    f"adaptive_rsvd: max_rank={max_rank} reached with a residual {'bound' if rigorous else 'estimate'}"
                    f" of {est:.3g}, above the target {target:.3g}", RuntimeWarning, stacklevel=2)
            return AdaptiveSVDResult(U, S, V, float(bound), float(est), float(norm))
        k *= 2


# ----------------------------------------------------------------------------
# Streaming sketches (single pass, turnstile, mergeable)
# ----------------------------------------------------------------------------
class _Params:
    def __init__(
        self,
        m,
        n,
        rank,
        oversample=10,
        core_factor=4.0,
        c_factor=8.0,
        seed=0xC0FFEE,
        *,
        sketch_family: Literal["hybrid", "sparsestack"] = "hybrid",
        zeta_omega: int = 4,
        zeta_psi: int = 4,
    ):
        self.m, self.n, self.rank = int(m), int(n), int(rank)
        self.oversample, self.core_factor = int(oversample), float(core_factor)
        self.seed = int(seed)
        if sketch_family not in ("hybrid", "sparsestack"):
            raise ValueError(f"sketch_family must be 'hybrid' or 'sparsestack', got {sketch_family!r}")
        self.sketch_family: Literal["hybrid", "sparsestack"] = sketch_family
        if min(self.m, self.n, self.rank) < 1 or self.oversample < 0:
            raise ValueError("m, n, rank must be >= 1 and oversample >= 0")
        if not (1.0 <= self.core_factor <= 16.0):
            raise ValueError("core_factor must be in [1, 16]")
        if not 0 <= self.seed < 2**64:
            raise ValueError("seed must be in [0, 2**64)")
        # same derivation as hsk::detail::make_dims
        self.l = min(self.rank + self.oversample, self.m, self.n)
        self.s = min(self.m, max(self.l, int(math.ceil(self.core_factor * self.l))))
        if self.sketch_family == "hybrid":
            self.c_factor = float(c_factor)
            if not (2.0 <= self.c_factor <= 64.0):
                raise ValueError("c_factor must be in [2, 64]")
            self.zeta_omega = 0
            self.zeta_psi = 0
        else:
            zo, zp = int(zeta_omega), int(zeta_psi)
            if zo not in (4, 6) or zp not in (4, 6):
                raise ValueError("PureSparseStack zeta_omega and zeta_psi must be 4 or 6")
            if self.l < zo or self.s < zp:
                raise ValueError("PureSparseStack requires l >= zeta_omega and s >= zeta_psi")
            self.c_factor = 0.0
            self.zeta_omega = zo
            self.zeta_psi = zp

    def as_dict(self):
        if self.sketch_family == "sparsestack":
            return dict(
                m=self.m,
                n=self.n,
                rank=self.rank,
                oversample=self.oversample,
                core_factor=self.core_factor,
                seed=self.seed,
                sketch_family="sparsestack",
                zeta_omega=self.zeta_omega,
                zeta_psi=self.zeta_psi,
            )
        return dict(
            m=self.m,
            n=self.n,
            rank=self.rank,
            oversample=self.oversample,
            core_factor=self.core_factor,
            c_factor=self.c_factor,
            seed=self.seed,
        )

    @property
    def state_bytes(self) -> int:  # Yt + W payload
        return 8 * (self.l * self.m + self.s * self.n)

    def __eq__(self, other):
        if not isinstance(other, _Params):
            return NotImplemented
        return self.as_dict() == other.as_dict()

    def __repr__(self) -> str:
        d = ", ".join(f"{k}={v!r}" for k, v in self.as_dict().items())
        return f"SketchParams({d})"


SketchParams = _Params


def _mmap_paths(path):
    base = os.fspath(path)
    return base + ".yt.f64", base + ".w.f64", base + ".hsk.json"


def _as_index_array(x, name: str) -> np.ndarray:
    if isinstance(x, np.ndarray) and x.ndim == 1 and x.dtype in (np.int32, np.int64) and x.flags.c_contiguous:
        return x
    a = np.asarray(x)
    if a.ndim != 1:
        raise ValueError(f"{name} must be 1-D")
    if a.size and not np.issubdtype(a.dtype, np.integer):
        raise TypeError(f"{name} must be an integer array")
    if a.dtype in (np.int32, np.int64):
        return np.ascontiguousarray(a)
    return np.ascontiguousarray(a, dtype=np.int64)


_as_int_array = _as_index_array


def _as_val_array(x, name: str = "vals") -> np.ndarray:
    if isinstance(x, np.ndarray) and x.ndim == 1 and x.dtype in (np.float32, np.float64) and x.flags.c_contiguous:
        return x
    a = np.asarray(x)
    if a.ndim != 1:
        raise ValueError(f"{name} must be 1-D")
    if a.dtype in (np.float32, np.float64):
        return np.ascontiguousarray(a)
    return np.ascontiguousarray(a, dtype=np.float64)


def _csr_arrays(A, m: int, n: int, caller: str = "update_csr"):
    """(indptr, indices, data) of a scipy CSR matrix/array, zero-copy when dtypes already fit."""
    if not _is_scipy_sparse(A):
        raise TypeError(f"{caller} expects a scipy.sparse matrix or array")
    if A.shape != (m, n):
        raise ValueError(f"{caller}: shape {A.shape} does not match ({m}, {n})")
    if A.format != "csr":
        A = A.tocsr()
    ip, ix = A.indptr, A.indices
    if ip.ndim != 1 or ix.ndim != 1 or A.data.ndim != 1:
        raise ValueError(f"{caller}: CSR arrays (indptr, indices, data) must be 1-D")
    if ip.shape[0] != m + 1:
        raise ValueError(f"{caller}: CSR indptr length must equal m + 1")
    if ip.dtype != ix.dtype or ip.dtype not in (np.int32, np.int64):
        ip = np.ascontiguousarray(ip, dtype=np.int64)
        ix = np.ascontiguousarray(ix, dtype=np.int64)
    else:
        if not ip.flags.c_contiguous:
            ip = np.ascontiguousarray(ip)
        if not ix.flags.c_contiguous:
            ix = np.ascontiguousarray(ix)
    if ip[0] != 0 or np.any(ip[1:] < ip[:-1]):
        raise ValueError(f"{caller}: indptr must start at 0 and be non-decreasing")
    nnz = int(ip[-1])  # scipy may hold spare capacity past indptr[-1]
    if nnz > ix.shape[0] or nnz > A.data.shape[0]:
        raise ValueError(f"{caller}: indptr[m] exceeds indices/data length")
    data_slice = A.data[:nnz]
    if data_slice.dtype in (np.float32, np.float64):
        data_out = data_slice if data_slice.flags.c_contiguous else np.ascontiguousarray(data_slice)
    else:
        data_out = np.ascontiguousarray(data_slice, dtype=np.float64)
    return ip, ix[:nnz], data_out


def _sum_is_finite(a: np.ndarray, b: np.ndarray, block: int = 4096) -> bool:
    """Whether every a + b is finite, a block of columns at a time (the state may be a memmap)."""
    with np.errstate(over="ignore", invalid="ignore"):
        return all(np.isfinite(a[:, j:j + block] + b[:, j:j + block]).all() for j in range(0, a.shape[1], block))


class _StreamingBase:
    """Common construction, memmap persistence and lifecycle."""

    _hybrid_rng = "splitmix64"  # what draws the hybrid test matrices; the NumPy backend differs
    p: _Params
    _attached: tuple = ()
    _last_diagnostics: SketchDiagnostics | None = None
    device: str = "cpu"

    def __new__(cls, *args, **kwargs):
        # StreamingSketch(..., device="cuda") transparently returns a GPU-resident sketch.
        if kwargs.get("device", "cpu") == "cuda" and cls is not _CudaStreaming:
            _check_device("cuda")  # RuntimeError with install instructions if hsk_cuda is absent
            return _CudaStreaming(*args, **kwargs)
        return super().__new__(cls)

    @property
    def last_diagnostics(self) -> SketchDiagnostics | None:
        return self._last_diagnostics

    @property
    def rng(self) -> str:
        """Generator behind the test matrices: 'pcg64' for NumPy hybrid sketches, else 'splitmix64'.

        yt and w only mean something together with the test matrices that made them, so state can
        only move between sketches whose `rng` is equal.
        """
        return self._rng_for(self.p)

    @classmethod
    def _rng_for(cls, p: _Params) -> str:
        return cls._hybrid_rng if p.sketch_family == "hybrid" else "splitmix64"

    @classmethod
    def _check_rng(cls, p: _Params, rng: str | None, caller: str) -> None:
        if rng not in (None, "pcg64", "splitmix64"):
            raise ValueError(f"{caller}: rng must be 'pcg64' or 'splitmix64', got {rng!r}")
        own = cls._rng_for(p)
        if rng is not None and rng != own and p.sketch_family == "hybrid":
            raise ValueError(
                f"{caller}: this state was built with rng={rng!r}, but this backend draws its hybrid test "
                f"matrices with rng={own!r}, so it would decode to garbage. Use it with "
                f"HSK_BACKEND={'numpy' if rng == 'pcg64' else 'native'}; sketch_family='sparsestack' "
                "is portable between the two.")

    @classmethod
    def create_memmap(
        cls,
        path,
        m,
        n,
        rank,
        oversample=10,
        core_factor=4.0,
        c_factor=8.0,
        seed=0xC0FFEE,
        *,
        overwrite=False,
        sketch_family: Literal["hybrid", "sparsestack"] = "hybrid",
        zeta_omega: int = 4,
        zeta_psi: int = 4,
    ):
        """Create a zeroed, disk-backed sketch. Files: <path>.yt.f64, <path>.w.f64, <path>.hsk.json."""
        p = _Params(
            m, n, rank, oversample, core_factor, c_factor, seed,
            sketch_family=sketch_family, zeta_omega=zeta_omega, zeta_psi=zeta_psi,
        )
        yt_p, w_p, meta_p = _mmap_paths(path)
        if not overwrite:
            for f in (yt_p, w_p, meta_p):
                if os.path.exists(f):
                    raise FileExistsError(f)
        yt = np.memmap(yt_p, dtype=np.float64, mode="w+", shape=(p.l, p.m), order="F")
        w = np.memmap(w_p, dtype=np.float64, mode="w+", shape=(p.s, p.n), order="F")
        with open(meta_p, "w") as f:
            json.dump({"format": _MMAP_FORMAT, "layout": "column-major",
                       "yt_shape": [p.l, p.m], "w_shape": [p.s, p.n], "params": p.as_dict(),
                       "rng": cls._rng_for(p)}, f)
        return cls(**p.as_dict(), yt=yt, w=w)

    @classmethod
    def open_memmap(cls, path, mode="r+", *, rng: Literal["pcg64", "splitmix64"] | None = None):
        """Re-attach to files made by create_memmap. mode 'r+' persists updates; 'c' is copy-on-write.

        A hybrid sketch only opens under the backend that made it. Files from before v0.3.1 do not
        say which one that was, so pass rng='pcg64' (NumPy) or rng='splitmix64' (native) for them.
        """
        if mode not in ("r+", "c"):
            raise ValueError("mode must be 'r+' (persist) or 'c' (copy-on-write)")
        yt_p, w_p, meta_p = _mmap_paths(path)
        with open(meta_p) as f:
            meta = json.load(f)
        if meta.get("format") != _MMAP_FORMAT:
            raise ValueError("not an hsk memmap sketch")
        p = _Params(**meta["params"])
        if meta["yt_shape"] != [p.l, p.m] or meta["w_shape"] != [p.s, p.n]:
            raise ValueError("memmap metadata is inconsistent with its parameters")
        cls._check_rng(p, rng, "open_memmap")
        if p.sketch_family == "hybrid":  # SparseStack hashes the same way on every backend
            tag = meta.get("rng")
            if tag is None and rng is None:
                raise ValueError(
                    f"open_memmap: {meta_p} predates v0.3.1 and does not record its rng. Pass rng='pcg64' if "
                    "the NumPy backend created it, or rng='splitmix64' if the native backend did")
            cls._check_rng(p, tag, "open_memmap")
        if os.path.getsize(yt_p) != 8 * p.l * p.m or os.path.getsize(w_p) != 8 * p.s * p.n:
            raise ValueError("memmap file size does not match the recorded shape")
        yt = np.memmap(yt_p, dtype=np.float64, mode=mode, shape=(p.l, p.m), order="F")
        w = np.memmap(w_p, dtype=np.float64, mode=mode, shape=(p.s, p.n), order="F")
        return cls(**p.as_dict(), yt=yt, w=w)

    def flush(self):
        for a in self._attached:
            if isinstance(a, np.memmap):
                a.flush()

    def close(self):
        self.flush()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def memory_bytes(self) -> int:
        return self.p.state_bytes


def _rebuild_native_streaming(blob: bytes, last_diag: SketchDiagnostics | None):
    sk = _NativeStreaming.from_bytes(blob)
    sk._last_diagnostics = last_diag
    return sk


class _NativeStreaming(_StreamingBase):
    def __init__(
        self,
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
        device: Literal["cpu", "cuda"] = "cpu",
        sketch_family: Literal["hybrid", "sparsestack"] = "hybrid",
        zeta_omega: int = 4,
        zeta_psi: int = 4,
    ):
        self.device = _check_device(device)
        self.p = _Params(
            m, n, rank, oversample, core_factor, c_factor, seed,
            sketch_family=sketch_family, zeta_omega=zeta_omega, zeta_psi=zeta_psi,
        )
        p = self.p
        cf = p.c_factor if p.sketch_family == "hybrid" else 8.0
        zo = p.zeta_omega if p.sketch_family == "sparsestack" else 4
        zp = p.zeta_psi if p.sketch_family == "sparsestack" else 4
        self.s_ = _native.StreamingLowRank(
            p.m, p.n, p.rank, p.oversample, p.core_factor, cf, p.seed, yt, w,
            p.sketch_family, zo, zp,
        )
        self._attached = tuple(a for a in (yt, w) if a is not None)
        self._last_diagnostics = None

    # ---- updates -----------------------------------------------------------
    def update_coo(self, I, J, V, scale: float = 1.0):
        s = float(scale)
        if not math.isfinite(s):
            raise ValueError("update_coo: scale must be finite")
        self.s_.update_coo(_as_index_array(I, "rows"), _as_index_array(J, "cols"),
                           _as_val_array(V, "vals"), s)
        self._last_diagnostics = None

    def update_csr(self, A, scale: float = 1.0):
        """Ingest a scipy CSR matrix: A_ij += scale * A[i, j]. scale=-1.0 deletes the block exactly."""
        s = float(scale)
        if not math.isfinite(s):
            raise ValueError("update_csr: scale must be finite")
        ip, ix, data = _csr_arrays(A, self.p.m, self.p.n)
        self.s_.update_csr(ip, ix, data, s)
        self._last_diagnostics = None

    def update_dense(self, D, scale: float = 1.0):
        s = float(scale)
        if not math.isfinite(s):
            raise ValueError("update_dense: scale must be finite")
        arr = D if (isinstance(D, np.ndarray) and D.dtype in (np.float32, np.float64)) else np.asarray(D, dtype=np.float64)
        self.s_.update_dense(arr, s)
        self._last_diagnostics = None

    def update_dense_block(self, D, row_offset: int = 0, col_offset: int = 0, scale: float = 1.0):
        s = float(scale)
        if not math.isfinite(s):
            raise ValueError("update_dense_block: scale must be finite")
        arr = D if (isinstance(D, np.ndarray) and D.dtype in (np.float32, np.float64)) else np.asarray(D, dtype=np.float64)
        self.s_.update_dense_block(arr, int(row_offset), int(col_offset), s)
        self._last_diagnostics = None

    def merge(self, other):
        self.s_.merge(other.s_)
        self._last_diagnostics = None

    def clear(self):
        self.s_.clear()
        self._last_diagnostics = None

    def finalize(self, k: int, *, rcond: float | None = None) -> SketchSVDResult:
        rc = None
        if rcond is not None:
            rc = float(rcond)
            if not math.isfinite(rc) or rc < 0.0:
                raise ValueError("finalize: rcond must be finite and >= 0")
        U, S, V, res_frob, cond_pq, eff_rcond, eff_rank = self.s_.finalize_with_diagnostics(int(k), rc)
        diag = SketchDiagnostics(float(res_frob), float(cond_pq), float(eff_rcond), int(eff_rank))
        self._last_diagnostics = diag
        return SketchSVDResult(U, S, V, diagnostics=diag)

    # ---- state (standardized shapes: Yt is l x m, W is s x n) --------------
    @property
    def yt(self):
        return self.s_.yt

    @property
    def w(self):
        return self.s_.w

    def set_state(self, yt, w, *, rng: str | None = None):
        """Replace yt and w. Pass the source sketch's `rng` to have it checked: arrays cannot carry it."""
        self._check_rng(self.p, rng, "set_state")
        self.s_.set_state(np.asarray(yt, dtype=np.float64), np.asarray(w, dtype=np.float64))
        self._last_diagnostics = None

    # ---- HSK2 binary buffers (reads legacy HSK1 transparently) -------------
    def to_bytes(self) -> bytes:
        return self.s_.serialize()

    def write_into(self, buf) -> int:
        """Serialize into a pre-allocated writable buffer (bytearray, mmap, uint8 array)."""
        return self.s_.serialize_into(buf)

    def load_bytes(self, data):
        self.s_.load_from_buffer(data)
        self._last_diagnostics = None

    def merge_bytes(self, data):
        self.s_.merge_from_buffer(data)
        self._last_diagnostics = None

    @property
    def blob_size(self) -> int:
        return self.s_.blob_size

    @classmethod
    def from_bytes(cls, data):
        s = _native.StreamingLowRank.deserialize_from_buffer(data)
        self = cls.__new__(cls)
        self.device = "cpu"
        fam = getattr(s, "sketch_family", "hybrid")
        if fam == "sparsestack":
            self.p = _Params(
                s.m, s.n, s.rank, s.oversample, s.core_factor, 8.0, s.seed,
                sketch_family="sparsestack", zeta_omega=s.zeta_omega, zeta_psi=s.zeta_psi,
            )
        else:
            self.p = _Params(s.m, s.n, s.rank, s.oversample, s.core_factor, s.c_factor, s.seed)
        self.s_ = s
        self._attached = ()
        self._last_diagnostics = None
        return self

    @staticmethod
    def inspect_bytes(data) -> dict:
        return _native.StreamingLowRank.inspect_buffer(data)

    def __reduce_ex__(self, protocol):
        return (_rebuild_native_streaming, (self.to_bytes(), self._last_diagnostics))


class _NumpyStreaming(_StreamingBase):
    _hybrid_rng = "pcg64"

    def __init__(
        self,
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
        device: Literal["cpu", "cuda"] = "cpu",
        sketch_family: Literal["hybrid", "sparsestack"] = "hybrid",
        zeta_omega: int = 4,
        zeta_psi: int = 4,
    ):
        self.device = _check_device(device)
        self.p = _Params(
            m, n, rank, oversample, core_factor, c_factor, seed,
            sketch_family=sketch_family, zeta_omega=zeta_omega, zeta_psi=zeta_psi,
        )
        p = self.p
        if p.sketch_family == "sparsestack":
            self.om = _SparseStackSketch(p.n, p.l, p.zeta_omega, p.seed)
            self.psi = _SparseStackSketch(p.m, p.s, p.zeta_psi, p.seed ^ 0xA5A5A5A5DEADBEEF)
        else:
            self.om = HybridSketch(p.n, p.l, p.c_factor, p.seed)
            self.psi = HybridSketch(p.m, p.s, p.c_factor, p.seed ^ 0xA5A5A5A5DEADBEEF)
        self._last_diagnostics = None
        if (yt is None) != (w is None):
            raise ValueError("pass both yt and w, or neither")
        if yt is None:
            self.Yt = np.zeros((p.l, p.m), order="F")
            self.W = np.zeros((p.s, p.n), order="F")
        else:
            for name, a, shape in (("yt", yt, (p.l, p.m)), ("w", w, (p.s, p.n))):
                if a.dtype != np.float64 or a.shape != shape or not a.flags.writeable:
                    raise ValueError(f"{name} must be a writeable float64 array of shape {shape}")
            self.Yt, self.W = yt, w
            self._attached = (yt, w)

    def update_coo(self, I, J, V, scale: float = 1.0, *, chunk: int = 2048):
        s = float(scale)
        if not math.isfinite(s):
            raise ValueError("update_coo: scale must be finite")
        p = self.p
        I, J = _as_index_array(I, "rows"), _as_index_array(J, "cols")
        V = _as_val_array(V, "vals")
        if not (I.shape == J.shape == V.shape):
            raise ValueError("rows/cols/vals must have equal length")
        if V.size == 0:
            self._last_diagnostics = None
            return
        if I.min() < 0 or I.max() >= p.m or J.min() < 0 or J.max() >= p.n:
            raise IndexError("update_coo: index outside [0,m) x [0,n)")
        if not np.isfinite(V).all():
            raise ValueError("update_coo: value must be finite")
        if not (math.isfinite(float(V.min()) * s) and math.isfinite(float(V.max()) * s)):
            raise ValueError("update_coo: value must be finite")
        self._last_diagnostics = None
        if s == 0.0:
            return
        for a in range(0, len(V), chunk):
            i, j = I[a:a + chunk], J[a:a + chunk]
            v = np.asarray(V[a:a + chunk], dtype=np.float64) * s
            om_j = self.om.rows(j)
            om_j *= v[:, None]
            np.add.at(self.Yt.T, i, om_j)
            psi_i = self.psi.rows(i)
            psi_i *= v[:, None]
            np.add.at(self.W.T, j, psi_i)

    def update_csr(self, A, scale: float = 1.0):
        """Ingest a scipy CSR matrix: A_ij += scale * A[i, j]. scale=-1.0 deletes the block exactly."""
        s = float(scale)
        if not math.isfinite(s):
            raise ValueError("update_csr: scale must be finite")
        ip, ix, data = _csr_arrays(A, self.p.m, self.p.n)
        nnz = int(data.size)
        if nnz == 0:
            self._last_diagnostics = None
            return
        if ix.min() < 0 or ix.max() >= self.p.n:
            raise IndexError("update_csr: column index outside [0,n)")
        if not np.isfinite(data).all():
            raise ValueError("update_csr: value must be finite")
        if not (math.isfinite(float(data.min()) * s) and math.isfinite(float(data.max()) * s)):
            raise ValueError("update_csr: value must be finite")
        self._last_diagnostics = None
        if s == 0.0:
            return
        ip_end = ip[1:]
        step = 2048
        for p0 in range(0, nnz, step):
            p1 = min(nnz, p0 + step)
            sub_i = np.searchsorted(ip_end, np.arange(p0, p1, dtype=ip.dtype), side="right")
            sub_j = ix[p0:p1]
            sub_v = np.asarray(data[p0:p1], dtype=np.float64) * s
            om_j = self.om.rows(sub_j)
            om_j *= sub_v[:, None]
            np.add.at(self.Yt.T, sub_i, om_j)
            psi_i = self.psi.rows(sub_i)
            psi_i *= sub_v[:, None]
            np.add.at(self.W.T, sub_j, psi_i)

    def update_dense_block(self, D, row_offset: int = 0, col_offset: int = 0, scale: float = 1.0):
        s = float(scale)
        if not math.isfinite(s):
            raise ValueError("update_dense_block: scale must be finite")
        arr = D if (isinstance(D, np.ndarray) and D.dtype in (np.float32, np.float64)) else np.asarray(D, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError("update_dense_block: expected a 2-D array")
        bm, bn = int(arr.shape[0]), int(arr.shape[1])
        r0, c0 = int(row_offset), int(col_offset)
        if bm > self.p.m or bn > self.p.n:
            raise IndexError("update_dense_block: block dimensions exceed sketch shape")
        if r0 < 0 or c0 < 0 or r0 > self.p.m - bm or c0 > self.p.n - bn:
            raise IndexError("update_dense_block: block offset outside sketch bounds")
        if bm == 0 or bn == 0:
            self._last_diagnostics = None
            return
        for rt in range(0, bm, 256):
            sub = arr[rt:rt + 256]
            if not np.isfinite(sub).all():
                raise ValueError("update_dense_block: non-finite values")
            if not (math.isfinite(float(sub.min()) * s) and math.isfinite(float(sub.max()) * s)):
                raise ValueError("update_dense_block: non-finite values")
        self._last_diagnostics = None
        if s == 0.0:
            return
        self.om.apply_subblock_right(arr, col_offset=c0, scale=s, out=self.Yt[:, r0:r0 + bm])
        self.psi.apply_subblock_left(arr, row_offset=r0, scale=s, out=self.W[:, c0:c0 + bn])

    def update_dense(self, D, scale: float = 1.0):
        s = float(scale)
        if not math.isfinite(s):
            raise ValueError("update_dense: scale must be finite")
        arr = D if (isinstance(D, np.ndarray) and D.dtype in (np.float32, np.float64)) else np.asarray(D, dtype=np.float64)
        if arr.ndim != 2 or arr.shape != (self.p.m, self.p.n):
            raise ValueError("update_dense: bad shape or non-finite values")
        self.update_dense_block(arr, 0, 0, s)

    def merge(self, other):
        if other.p.as_dict() != self.p.as_dict() or other.rng != self.rng:
            raise ValueError("incompatible sketches")
        if not (_sum_is_finite(self.Yt, other.yt) and _sum_is_finite(self.W, other.w)):
            raise ValueError("merge: the merged sketch would not be finite")
        self.Yt += other.yt
        self.W += other.w
        self._last_diagnostics = None

    def clear(self):
        self.Yt[:] = 0.0
        self.W[:] = 0.0
        self._last_diagnostics = None

    def finalize(self, k: int, *, rcond: float | None = None) -> SketchSVDResult:
        k = int(k)
        if k < 1:
            raise ValueError("finalize: k must be >= 1")
        if rcond is not None:
            rc = float(rcond)
            if not math.isfinite(rc) or rc < 0.0:
                raise ValueError("finalize: rcond must be finite and >= 0")
            eff_rcond = rc
        else:
            eff_rcond = float(np.finfo(np.float64).eps * max(self.p.s, self.p.l))

        if not (np.isfinite(self.Yt).all() and np.isfinite(self.W).all()):
            raise ValueError("finalize: sketch state is not finite")
        k = min(k, self.p.rank, self.p.l)
        Q, _ = np.linalg.qr(self.Yt.T, mode="reduced")
        PQ = self.psi.apply(Q.T).T  # s x l (= Psi Q)
        U_pq, s_pq, Vt_pq = np.linalg.svd(PQ, full_matrices=False)
        smax = float(s_pq[0]) if s_pq.size else 0.0
        cutoff = eff_rcond * smax
        eff_rank = int(np.sum(s_pq > cutoff))
        cond_pq = (
            float("inf")
            if (eff_rank < self.p.l or smax <= 0.0 or float(s_pq[-1]) <= cutoff)
            else float(smax / float(s_pq[-1]))
        )
        if eff_rank == 0:
            X = np.zeros((self.p.l, self.p.n), dtype=np.float64)
        else:
            X = (Vt_pq[:eff_rank].T / s_pq[:eff_rank]) @ (U_pq[:, :eff_rank].T @ self.W)
        res_frob = float(_norm(PQ @ X - self.W))
        U, S, V = _svd_from_Bt(Q, X.T, k)
        diag = SketchDiagnostics(res_frob, cond_pq, eff_rcond, eff_rank)
        self._last_diagnostics = diag
        return SketchSVDResult(U, S, V, diagnostics=diag)

    @property
    def yt(self):
        v = self.Yt.view()
        v.flags.writeable = False
        return v

    @property
    def w(self):
        v = self.W.view()
        v.flags.writeable = False
        return v

    def set_state(self, yt, w, *, rng: str | None = None):
        """Replace yt and w. Pass the source sketch's `rng` to have it checked: arrays cannot carry it."""
        self._check_rng(self.p, rng, "set_state")
        yt, w = np.asarray(yt, dtype=np.float64), np.asarray(w, dtype=np.float64)
        if yt.shape != self.Yt.shape or w.shape != self.W.shape:
            raise ValueError("set_state: wrong shapes")
        if not (np.isfinite(yt).all() and np.isfinite(w).all()):
            raise ValueError("set_state: non-finite values")
        self.Yt[:] = yt
        self.W[:] = w
        self._last_diagnostics = None

    def __getstate__(self):
        return {
            "params": self.p.as_dict(),
            "Yt": np.array(self.Yt, dtype=np.float64, order="F", copy=True),
            "W": np.array(self.W, dtype=np.float64, order="F", copy=True),
            "last_diagnostics": self._last_diagnostics,
        }

    def __setstate__(self, state):
        self.__init__(**state["params"])
        self.Yt[:] = state["Yt"]
        self.W[:] = state["W"]
        self._last_diagnostics = state.get("last_diagnostics")

    def _no_blob(self, *_a, **_k):
        raise NotImplementedError("HSK2/HSK1 blobs need the native backend (the NumPy RNG differs from C++)")

    to_bytes = write_into = load_bytes = merge_bytes = _no_blob

    @property
    def blob_size(self) -> int:
        return HEADER_BYTES + self.p.state_bytes

    @classmethod
    def from_bytes(cls, data):
        raise NotImplementedError("HSK2/HSK1 blobs need the native backend (the NumPy RNG differs from C++)")

    @staticmethod
    def inspect_bytes(data) -> dict:
        raise NotImplementedError("HSK2/HSK1 blobs need the native backend")


StreamingSketch = _NativeStreaming if _native is not None else _NumpyStreaming


def _rebuild_cuda_streaming(blob: bytes, last_diag: SketchDiagnostics | None):
    sk = _CudaStreaming.from_bytes(blob)
    sk._last_diagnostics = last_diag
    return sk


class _CudaStreaming(_StreamingBase):
    """GPU-resident streaming sketch backed by ``hsk_cuda.GpuStreamingSketch`` (FP64 state on device).

    Inputs may be host NumPy arrays or device arrays exposing ``__cuda_array_interface__``.
    """

    def __init__(
        self,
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
        device: Literal["cpu", "cuda"] = "cuda",
        sketch_family: Literal["hybrid", "sparsestack"] = "hybrid",
        zeta_omega: int = 4,
        zeta_psi: int = 4,
    ):
        if yt is not None or w is not None:
            raise ValueError("device='cuda' sketches do not support memmap-attached yt/w state")
        self._cuda = _get_cuda_module()
        self.device = "cuda"
        self.p = _Params(
            m, n, rank, oversample, core_factor, c_factor, seed,
            sketch_family=sketch_family, zeta_omega=zeta_omega, zeta_psi=zeta_psi,
        )
        p = self.p
        self.s_ = self._cuda.GpuStreamingSketch(p.m, p.n, p.rank, p.oversample, p.core_factor,
                                                p.c_factor, p.seed, p.sketch_family,
                                                p.zeta_omega, p.zeta_psi)
        self._attached = ()
        self._last_diagnostics = None

    @staticmethod
    def _dev_or_host(x, conv):
        return x if hasattr(x, "__cuda_array_interface__") else conv(x)

    def update_coo(self, I, J, V, scale: float = 1.0):
        s = float(scale)
        if not math.isfinite(s):
            raise ValueError("update_coo: scale must be finite")
        I = self._dev_or_host(I, lambda a: _as_index_array(a, "rows"))
        J = self._dev_or_host(J, lambda a: _as_index_array(a, "cols"))
        V = self._dev_or_host(V, lambda a: _as_val_array(a, "vals"))
        if isinstance(I, np.ndarray) and isinstance(J, np.ndarray) and I.dtype != J.dtype:
            I, J = I.astype(np.int64), J.astype(np.int64)
        self.s_.update_coo(I, J, V, s)
        self._last_diagnostics = None

    def update_csr(self, A, scale: float = 1.0):
        s = float(scale)
        if not math.isfinite(s):
            raise ValueError("update_csr: scale must be finite")
        ip, ix, data = _csr_arrays(A, self.p.m, self.p.n)
        self.s_.update_csr(ip, ix, data, s)
        self._last_diagnostics = None

    def _dense_arg(self, D):
        if hasattr(D, "__cuda_array_interface__"):
            return D
        return D if (isinstance(D, np.ndarray) and D.dtype in (np.float32, np.float64)) else np.asarray(D, dtype=np.float64)

    def update_dense(self, D, scale: float = 1.0):
        s = float(scale)
        if not math.isfinite(s):
            raise ValueError("update_dense: scale must be finite")
        arr = self._dense_arg(D)
        shape = tuple(arr.shape) if not hasattr(arr, "__cuda_array_interface__") else tuple(
            arr.__cuda_array_interface__["shape"])
        if shape != (self.p.m, self.p.n):
            raise ValueError("update_dense: shape mismatch")
        self.s_.update_dense_block(arr, 0, 0, s)
        self._last_diagnostics = None

    def update_dense_block(self, D, row_offset: int = 0, col_offset: int = 0, scale: float = 1.0):
        s = float(scale)
        if not math.isfinite(s):
            raise ValueError("update_dense_block: scale must be finite")
        self.s_.update_dense_block(self._dense_arg(D), int(row_offset), int(col_offset), s)
        self._last_diagnostics = None

    def merge(self, other):
        if not isinstance(other, _CudaStreaming):
            if other.p.as_dict() != self.p.as_dict():
                raise ValueError("incompatible sketches")
            self.merge_bytes(other.to_bytes())
            return
        self.s_.merge(other.s_)
        self._last_diagnostics = None

    def merge_bytes(self, data):
        self.s_.merge_bytes(data)
        self._last_diagnostics = None

    def load_bytes(self, data):
        self.s_.load_bytes(data)
        self._last_diagnostics = None

    def clear(self):
        self.s_.clear()
        self._last_diagnostics = None

    def set_state(self, yt, w, *, rng: str | None = None):
        """Replace yt and w. Pass the source sketch's `rng` to have it checked: arrays cannot carry it."""
        self._check_rng(self.p, rng, "set_state")
        yt = np.asfortranarray(yt, dtype=np.float64)
        w = np.asfortranarray(w, dtype=np.float64)
        if yt.shape != (self.p.l, self.p.m) or w.shape != (self.p.s, self.p.n):
            raise ValueError("set_state: wrong shapes")
        if not (np.isfinite(yt).all() and np.isfinite(w).all()):
            raise ValueError("set_state: non-finite values")
        cpu = _NativeStreaming(**self.p.as_dict()) if _native is not None else None
        if cpu is None:
            raise RuntimeError("set_state on device='cuda' requires the native CPU backend for HSK1 packing")
        cpu.set_state(yt, w)
        self.load_bytes(cpu.to_bytes())

    def finalize(self, k: int, *, rcond: float | None = None,
                 return_device: bool = False) -> SketchSVDResult:
        rc = None
        if rcond is not None:
            rc = float(rcond)
            if not math.isfinite(rc) or rc < 0.0:
                raise ValueError("finalize: rcond must be finite and >= 0")
        U, S, V, res_frob, cond_pq, eff_rcond, eff_rank = self.s_.finalize_with_diagnostics(
            int(k), rc, bool(return_device))
        diag = SketchDiagnostics(float(res_frob), float(cond_pq), float(eff_rcond), int(eff_rank))
        self._last_diagnostics = diag
        if return_device:
            return SketchSVDResult(U, S, V, diagnostics=diag)
        return SketchSVDResult(np.asarray(U), np.asarray(S), np.asarray(V), diagnostics=diag)

    @property
    def yt(self):
        a = np.asarray(self.s_.yt)
        a.flags.writeable = False
        return a

    @property
    def w(self):
        a = np.asarray(self.s_.w)
        a.flags.writeable = False
        return a

    def to_bytes(self) -> bytes:
        return self.s_.serialize()

    def write_into(self, buf) -> int:
        blob = self.to_bytes()
        mv = memoryview(buf).cast("B")
        if len(mv) < len(blob):
            raise ValueError(f"write_into: buffer too small (need {len(blob)} bytes)")
        mv[: len(blob)] = blob
        return len(blob)

    @property
    def blob_size(self) -> int:
        return int(self.s_.blob_size)

    @classmethod
    def from_bytes(cls, data):
        cuda = _get_cuda_module()
        s = cuda.GpuStreamingSketch.deserialize(data)
        self = object.__new__(cls)
        self._cuda = cuda
        self.device = "cuda"
        family = getattr(s, "sketch_family", "hybrid")
        self.p = _Params(
            s.m, s.n, s.rank, s.oversample, s.core_factor, s.c_factor, s.seed,
            sketch_family=family,
            zeta_omega=getattr(s, "zeta_omega", 4),
            zeta_psi=getattr(s, "zeta_psi", 4),
        )
        self.s_ = s
        self._attached = ()
        self._last_diagnostics = None
        return self

    def __reduce_ex__(self, protocol):
        return (_rebuild_cuda_streaming, (self.to_bytes(), self._last_diagnostics))


def sketch_to_bytes(sk) -> bytes:
    """HSK2 blob (raw binary; 96-byte header)."""
    return sk.to_bytes()


def sketch_from_bytes(data):
    return StreamingSketch.from_bytes(data)


def estimate_sketch_bytes(
    m: int | None = None,
    n: int | None = None,
    rank: int | None = None,
    oversample: int = 10,
    core_factor: float = 4.0,
    c_factor: float = 8.0,
    *,
    params: SketchParams | None = None,
    seed: int | None = None,
    blob: bool = False,
    sketch_family: Literal["hybrid", "sparsestack"] = "hybrid",
    zeta_omega: int = 4,
    zeta_psi: int = 4,
) -> int:
    """Bytes of sketch state, 8*(l*m + s*n). With blob=True add the 96-byte HSK2 header."""
    if seed is not None:
        sd = int(seed)
        if not (0 <= sd < 2**64):
            raise ValueError("seed must be in [0, 2**64)")
    else:
        sd = 0
    if params is not None:
        if not isinstance(params, _Params):
            raise TypeError("params must be a SketchParams instance")
        if m is not None or n is not None or rank is not None:
            raise ValueError("pass either (m, n, rank, ...) or params=..., not both")
        p = params
    else:
        if m is None or n is None or rank is None:
            raise ValueError("m, n, and rank are required when params is not supplied")
        p = _Params(
            m, n, rank, oversample, core_factor, c_factor, sd,
            sketch_family=sketch_family, zeta_omega=zeta_omega, zeta_psi=zeta_psi,
        )
    return p.state_bytes + (HEADER_BYTES if blob else 0)


def recommend_topk(
    U: np.ndarray,
    S: np.ndarray,
    V: np.ndarray,
    user_ids,
    k: int = 10,
    *,
    exclude_csr=None,
    user_bias=None,
    item_bias=None,
    global_mean: float = 0.0,
    chunk_size: int = 1024,
) -> tuple[np.ndarray, np.ndarray]:
    """Chunked top-k item recommendation from low-rank SVD factors (U, S, V).

    Returns `(top_items, top_scores)` of shape `(len(user_ids), min(k, n))`, sorted descending by score.
    When `exclude_csr` leaves a user fewer items than that, the remaining slots hold item -1 and score -inf.
    """
    U_arr = np.asarray(U, dtype=np.float64)
    S_arr = np.asarray(S, dtype=np.float64)
    V_arr = np.asarray(V, dtype=np.float64)
    if U_arr.ndim != 2 or S_arr.ndim != 1 or V_arr.ndim != 2:
        raise ValueError("recommend_topk: expected U (2-D), S (1-D), V (2-D)")
    m, r = U_arr.shape
    n, rv = V_arr.shape
    if S_arr.shape[0] != r or rv != r:
        raise ValueError("recommend_topk: incompatible factor shapes")
    k = int(k)
    if k < 1:
        raise ValueError("recommend_topk: k must be >= 1")
    if n < 1 or m < 1:
        raise ValueError("recommend_topk: m and n must be >= 1")
    chunk_size = max(1, int(chunk_size))
    gmean = float(global_mean)

    uids = _as_index_array(user_ids, "user_ids")
    if uids.size and (uids.min() < 0 or uids.max() >= m):
        raise IndexError("recommend_topk: user_ids outside [0, m)")

    ub = None
    if user_bias is not None:
        ub = np.asarray(user_bias, dtype=np.float64)
        if ub.shape != (m,):
            raise ValueError(f"recommend_topk: user_bias must have shape ({m},)")
    ib = None
    if item_bias is not None:
        ib = np.asarray(item_bias, dtype=np.float64)
        if ib.shape != (n,):
            raise ValueError(f"recommend_topk: item_bias must have shape ({n},)")

    excl_mat = None
    excl_by_batch = False
    if exclude_csr is not None:
        if not _is_scipy_sparse(exclude_csr):
            raise TypeError("recommend_topk: exclude_csr must be a scipy sparse matrix/array")
        excl_mat = exclude_csr if exclude_csr.format == "csr" else exclude_csr.tocsr()
        if excl_mat.shape == (m, n):
            excl_by_batch = False
        elif excl_mat.shape == (uids.shape[0], n):
            excl_by_batch = True
        else:
            raise ValueError(
                f"recommend_topk: exclude_csr shape {excl_mat.shape} must be ({m}, {n}) or ({uids.shape[0]}, {n})"
            )

    k_eff = min(k, n)
    num_users = int(uids.shape[0])
    top_items = np.empty((num_users, k_eff), dtype=np.int64)
    top_scores = np.empty((num_users, k_eff), dtype=np.float64)
    if num_users == 0:
        return top_items, top_scores

    Vt = np.ascontiguousarray(V_arr.T)
    for b0 in range(0, num_users, chunk_size):
        b1 = min(num_users, b0 + chunk_size)
        u_sub = uids[b0:b1]
        scores = (U_arr[u_sub] * S_arr[None, :]) @ Vt
        if gmean != 0.0:
            scores += gmean
        if ub is not None:
            scores += ub[u_sub, None]
        if ib is not None:
            scores += ib[None, :]
        if excl_mat is not None:
            sub_csr = excl_mat[b0:b1] if excl_by_batch else excl_mat[u_sub]
            ip, ix = sub_csr.indptr, sub_csr.indices
            for r_idx in range(b1 - b0):
                p_start, p_end = int(ip[r_idx]), int(ip[r_idx + 1])
                if p_end > p_start:
                    scores[r_idx, ix[p_start:p_end]] = -np.inf

        if k_eff < n:
            part_idx = np.argpartition(-scores, k_eff - 1, axis=1)[:, :k_eff]
            part_scores = np.take_along_axis(scores, part_idx, axis=1)
            # Sort descending by score, breaking ties by smaller item index
            order = np.lexsort((part_idx, -part_scores), axis=1)
            sorted_idx = np.take_along_axis(part_idx, order, axis=1)
            sorted_scores = np.take_along_axis(part_scores, order, axis=1)
        else:
            all_idx = np.broadcast_to(np.arange(n, dtype=np.int64), scores.shape)
            order = np.lexsort((all_idx, -scores), axis=1)
            sorted_idx = order
            sorted_scores = np.take_along_axis(scores, order, axis=1)

        top_items[b0:b1] = sorted_idx
        top_scores[b0:b1] = sorted_scores
        if excl_mat is not None:  # fewer than k items left: say so instead of returning excluded ones
            top_items[b0:b1][np.isneginf(sorted_scores)] = -1

    return top_items, top_scores


# ----------------------------------------------------------------------------
# RollingFactorStream : sliding-window low-rank factors + spectral residual anomaly score
# ----------------------------------------------------------------------------
def _residual_fraction(U: np.ndarray, rows, cols, vals, m: int) -> float:
    """sqrt(||(I - U U^T) B||_F^2 / ||B||_F^2) for the sparse batch B. 0 = inside the subspace, 1 = orthogonal."""
    uc, inv = np.unique(cols, return_inverse=True)
    vals = np.asarray(vals, dtype=np.float64)
    peak = float(np.abs(vals).max(initial=0.0))
    if peak == 0.0:
        return 0.0
    # The fraction does not depend on scale, so divide it out before squaring. Dividing again after
    # duplicates are summed covers batches whose largest entries cancel.
    B = sp.coo_matrix((vals / peak, (rows, inv.ravel())), shape=(m, uc.size)).tocsr()  # duplicates sum
    peak = float(np.abs(B.data).max(initial=0.0))
    if peak == 0.0:
        return 0.0
    B.data /= peak
    total = float(B.multiply(B).sum())
    P = np.asarray(B.T @ U)                          # (#distinct cols) x k
    proj = float(np.einsum("ij,ij->", P, P))
    return math.sqrt(max(total - proj, 0.0) / total)


class RollingFactorStream:
    """Sliding window of matrix updates over a StreamingSketch.

    Each push() is one tick: a COO batch (rows, cols, vals). The window holds the last `window` ticks.
    Ticks that fall out are retracted with v = -val (exact up to floating-point rounding).

    anomaly_score(): for the most recent push, the fraction of the batch's Frobenius energy that lies
    outside the rank-`score_rank` column space of the window *before* that batch was added. It is in [0, 1];
    NaN while the window is empty or the batch is empty. The subspace is cached and refreshed every
    `refresh_every` ticks, so it can lag by that many ticks. Use refresh_every=1 for exact but
    slower scoring (one finalize per tick).

    Drift control: cancellation leaves small rounding residue. rebuild_every=N rebuilds the sketch from
    the retained window every N expired ticks (cost O(window nnz)); 0 disables it. rebuild() does it on demand.

    Memory: the window stores copies of its COO batches, so it is O(nnz in window) beyond the sketch.
    The window is not persisted when the sketch is memmap-backed. Reopening the sketch restores the
    sketch state but not the deque, so retraction of old ticks is lost; keep your own tick log if you need that.
    """

    def __init__(self, m, n, rank, window, *, oversample=10, core_factor=4.0, c_factor=8.0,
                 seed=0xC0FFEE, score_rank=None, refresh_every=8, rebuild_every=0, sketch=None,
                 device: Literal["cpu", "cuda"] = "cpu"):
        self.device = _check_device(device)
        if int(window) < 1:
            raise ValueError("window must be >= 1 tick")
        if sketch is None:
            sketch = StreamingSketch(m, n, rank, oversample, core_factor, c_factor, seed, device=device)
        elif (sketch.p.m, sketch.p.n, sketch.p.rank) != (int(m), int(n), int(rank)):
            raise ValueError("sketch parameters do not match (m, n, rank)")
        elif np.any(sketch.yt) or np.any(sketch.w):
            raise ValueError(
                "sketch must be empty: rebuild() recreates it from the window alone, so data it already "
                "holds would be lost")
        self.sketch = sketch
        self.m, self.n, self.rank = sketch.p.m, sketch.p.n, sketch.p.rank
        self.window = int(window)
        self.score_rank = self.rank if score_rank is None else int(score_rank)
        self.refresh_every = max(1, int(refresh_every))
        self.rebuild_every = max(0, int(rebuild_every))
        self._win: deque = deque()
        self._ticks = 0
        self._version = 0
        self._expired = 0
        self._fcache = None
        self._basis = None          # (U, S0) used for scoring
        self._basis_tick = 0
        self._last_score = float("nan")

    # ---- helpers -----------------------------------------------------------
    def _coerce(self, rows, cols, vals):
        r = _as_int_array(rows, "rows").copy()
        c = _as_int_array(cols, "cols").copy()
        v = np.array(vals, dtype=np.float64, copy=True).ravel()
        if not (r.shape == c.shape == v.shape):
            raise ValueError("rows/cols/vals must have equal length")
        if v.size:
            if r.min() < 0 or r.max() >= self.m or c.min() < 0 or c.max() >= self.n:
                raise IndexError("index outside [0,m) x [0,n)")
            if not np.isfinite(v).all():
                raise ValueError("values must be finite")
        return r, c, v

    def _ensure_basis(self, force=False):
        if not self._win:
            return None
        if force or self._basis is None or self._ticks - self._basis_tick >= self.refresh_every:
            U, S, _ = self.factors(self.score_rank)
            self._basis = (U, float(S[0]) if S.size else 0.0)
            self._basis_tick = self._ticks
        return self._basis

    def _score(self, r, c, v, force=False) -> float:
        if r.size == 0:
            return float("nan")
        basis = self._ensure_basis(force)
        if basis is None or basis[1] <= 0.0:
            return float("nan")
        score = _residual_fraction(basis[0], r, c, v, self.m)
        if not math.isfinite(score):  # NaN is reserved for "no baseline", so do not return it for a failure
            raise FloatingPointError("RollingFactorStream: the anomaly score is not finite")
        return score

    # ---- streaming ---------------------------------------------------------
    def push(self, rows, cols, vals) -> float:
        """Ingest one tick (may be empty) and expire old ticks. Returns this batch's anomaly score."""
        r, c, v = self._coerce(rows, cols, vals)
        score = self._score(r, c, v)           # against the window as it was before this tick
        if r.size:
            self.sketch.update_coo(r, c, v)    # validates before mutating, so a failure leaves state intact
        self._win.append((r, c, v))
        self._ticks += 1
        self._version += 1
        while len(self._win) > self.window:
            er, ec, ev = self._win.popleft()
            if er.size:
                self.sketch.update_coo(er, ec, -ev)   # turnstile retraction: v = -val
            self._expired += 1
        if self.rebuild_every and self._expired >= self.rebuild_every:
            self.rebuild()
        self._last_score = score
        return score

    def rebuild(self):
        """Recompute the sketch exactly from the retained window (removes accumulated rounding drift)."""
        self.sketch.clear()
        non_empty = [b for b in self._win if b[0].size]
        if len(non_empty) == 1:
            r, c, v = non_empty[0]
            self.sketch.update_coo(r, c, v)
        elif len(non_empty) > 1:
            all_r = np.concatenate([b[0] for b in non_empty])
            all_c = np.concatenate([b[1] for b in non_empty])
            all_v = np.concatenate([b[2] for b in non_empty])
            self.sketch.update_coo(all_r, all_c, all_v)
        self._expired = 0
        self._version += 1
        self._basis = None
        self._fcache = None

    # ---- outputs -----------------------------------------------------------
    def factors(self, k=None):
        """Top-k factors of the window: (U m x k, S k, V n x k). k is clamped to the sketch rank."""
        k = self.rank if k is None else int(k)
        if k < 1:
            raise ValueError("k must be >= 1")
        kk = min(k, self.rank, self.sketch.p.l)
        if not self._win:
            return np.zeros((self.m, kk)), np.zeros(kk), np.zeros((self.n, kk))
        key = (self._version, k)
        if self._fcache is not None and self._fcache[0] == key:
            return self._fcache[1]
        res = self.sketch.finalize(k)
        self._fcache = (key, res)
        return res

    def singular_values(self, k=None) -> np.ndarray:
        return self.factors(k)[1]

    def anomaly_score(self, batch=None) -> float:
        """Score of the latest push, or of `batch=(rows, cols, vals)` against the current window (fresh subspace)."""
        if batch is None:
            return self._last_score
        r, c, v = self._coerce(*batch)
        return self._score(r, c, v, force=True)

    @property
    def ticks_in_window(self) -> int:
        return len(self._win)

    @property
    def total_ticks(self) -> int:
        return self._ticks

    def __getstate__(self):
        return {
            "sketch": self.sketch,
            "m": self.m,
            "n": self.n,
            "rank": self.rank,
            "window": self.window,
            "score_rank": self.score_rank,
            "refresh_every": self.refresh_every,
            "rebuild_every": self.rebuild_every,
            "device": getattr(self, "device", "cpu"),
            "_win": list(self._win),
            "_ticks": self._ticks,
            "_version": self._version,
            "_expired": self._expired,
            "_fcache": self._fcache,
            "_basis": self._basis,
            "_basis_tick": self._basis_tick,
            "_last_score": self._last_score,
        }

    def __setstate__(self, state):
        self.sketch = state["sketch"]
        self.m = state["m"]
        self.n = state["n"]
        self.rank = state["rank"]
        self.window = state["window"]
        self.score_rank = state["score_rank"]
        self.refresh_every = state["refresh_every"]
        self.rebuild_every = state["rebuild_every"]
        self.device = state.get("device", "cpu")
        self._win = deque(state["_win"])
        self._ticks = state["_ticks"]
        self._version = state["_version"]
        self._expired = state["_expired"]
        self._fcache = state["_fcache"]
        self._basis = state["_basis"]
        self._basis_tick = state["_basis_tick"]
        self._last_score = state["_last_score"]
