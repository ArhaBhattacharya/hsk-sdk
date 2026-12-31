"""Scikit-learn & SciPy numerical adapters built on hsk."""
from __future__ import annotations

import math
import warnings
from collections import deque
from typing import Literal

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ..engine import (
    RollingFactorStream,
    StreamingSketch,
    _as_index_array,
    _is_scipy_sparse,
    _splitmix64,
    rsvd_certified,
)
from ._ids import IdLedger

try:
    from sklearn.base import BaseEstimator, TransformerMixin
    from sklearn.exceptions import NotFittedError
except ImportError:  # pragma: no cover - optional extra
    class NotFittedError(ValueError, AttributeError):
        pass

    class BaseEstimator:  # type: ignore[no-redef]
        def get_params(self, deep: bool = True) -> dict:
            import inspect

            sig = inspect.signature(self.__init__)
            return {
                name: getattr(self, name)
                for name, param in sig.parameters.items()
                if name != "self" and param.kind != inspect.Parameter.VAR_KEYWORD
            }

        def set_params(self, **params):
            for key, value in params.items():
                if not hasattr(self, key):
                    raise ValueError(f"Invalid parameter {key!r} for estimator {type(self).__name__}")
                setattr(self, key, value)
            return self

    class TransformerMixin:  # type: ignore[no-redef]
        def fit_transform(self, X, y=None, **fit_params):
            return self.fit(X, y, **fit_params).transform(X)


__all__ = [
    "HSKTruncatedSVD",
    "HSKPCA",
    "hsk_preconditioner",
    "HSKDriftDetector",
]

_FOLD_SALT = 0xF01DF01DF01DF01D
_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_U64 = np.uint64
_MAX_ID_BREAKS = 1 << 21  # 32 MB: past this, a folded estimator stops recording which rows it holds


def _validate_2d_input(X, caller: str) -> tuple[int, int, bool]:
    is_sp = _is_scipy_sparse(X)
    if is_sp:
        if X.ndim != 2:
            raise ValueError(f"{caller}: expected 2-D sparse matrix")
        m, n = int(X.shape[0]), int(X.shape[1])
    else:
        # NOTE: np.asarray never copies an existing ndarray (and is a no-op for a
        # C-contiguous float64 ndarray), so dimension validation here is allocation-free
        # for the common dense-float64 fast path. We intentionally do NOT route through
        # sklearn's check_array, which would force a full float64 copy of the input.
        arr = X if isinstance(X, np.ndarray) else np.asarray(X)
        if arr.ndim != 2:
            raise ValueError(f"{caller}: expected 2-D array")
        m, n = int(arr.shape[0]), int(arr.shape[1])
    if m < 1 or n < 1:
        raise ValueError(f"{caller}: input must have shape >= (1, 1)")
    return m, n, is_sp


def _as_contig_f64_no_copy(X) -> np.ndarray:
    """Return X as a C-contiguous float64 ndarray, avoiding a copy when already compliant."""
    arr = X if isinstance(X, np.ndarray) else np.asarray(X, dtype=np.float64)
    if arr.dtype == np.float64 and arr.flags["C_CONTIGUOUS"]:
        return arr
    return np.ascontiguousarray(arr, dtype=np.float64)


def _row_col_sums(X, is_sp: bool) -> tuple[np.ndarray, np.ndarray]:
    if is_sp:
        X_csr = X if getattr(X, "format", None) == "csr" else X.tocsr()
        m, n = int(X_csr.shape[0]), int(X_csr.shape[1])
        indptr = X_csr.indptr
        if m == 0 or n == 0 or X_csr.data.size == 0:
            return np.zeros(m, dtype=np.float64), np.zeros(n, dtype=np.float64)
        nnz_end = int(indptr[-1])
        if nnz_end == 0:
            return np.zeros(m, dtype=np.float64), np.zeros(n, dtype=np.float64)
        data = np.asarray(X_csr.data[:nnz_end], dtype=np.float64)
        indices = X_csr.indices[:nnz_end]
        cs = np.bincount(indices, weights=data, minlength=n)
        nonempty = np.diff(indptr) > 0
        rs = np.zeros(m, dtype=np.float64)
        if np.any(nonempty):
            starts = indptr[:-1][nonempty]
            rs[nonempty] = np.add.reduceat(data, starts)
        return rs, cs
    arr = np.asarray(X, dtype=np.float64)
    return arr.sum(axis=1, dtype=np.float64), arr.sum(axis=0, dtype=np.float64)


def _sparse_col_sum_and_sum_sq(X, n: int) -> tuple[np.ndarray, np.ndarray]:
    X_csr = X if getattr(X, "format", None) == "csr" else X.tocsr()
    if not X_csr.has_canonical_format:
        X_csr = X_csr.copy()
        X_csr.sum_duplicates()
    if X_csr.data.size == 0:
        return np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64)
    d = np.asarray(X_csr.data, dtype=np.float64)
    ix = X_csr.indices
    cs = np.bincount(ix, weights=d, minlength=n)
    cs_sq = np.bincount(ix, weights=d * d, minlength=n)
    return cs, cs_sq


def _update_dense_row_runs(
    sketch,
    mat: np.ndarray,
    row_ids: np.ndarray,
    scale: float,
    *,
    is_sorted: bool = False,
) -> None:
    bm = int(mat.shape[0])
    if bm == 0:
        return
    if bm == 1:
        sketch.update_dense_block(mat, row_offset=int(row_ids[0]), col_offset=0, scale=scale)
        return
    r0 = int(row_ids[0])
    if np.array_equal(row_ids, np.arange(r0, r0 + bm, dtype=row_ids.dtype)):
        sketch.update_dense_block(mat, row_offset=r0, col_offset=0, scale=scale)
        return
    if is_sorted or not np.any(np.diff(row_ids) < 0):
        r_sorted = row_ids
        mat_sorted = mat
    else:
        order = np.argsort(row_ids, kind="mergesort")
        r_sorted = row_ids[order]
        mat_sorted = mat[order]
    breaks = np.flatnonzero(np.diff(r_sorted) != 1) + 1
    if breaks.size == 0:
        sketch.update_dense_block(mat_sorted, row_offset=int(r_sorted[0]), col_offset=0, scale=scale)
        return
    # Each run is a separate update, so check all of them before the first one changes the sketch.
    with np.errstate(invalid="ignore"):
        peak = max(abs(float(mat.max())), abs(float(mat.min())))  # NaN if any entry is NaN
    if not math.isfinite(peak * abs(scale)):
        raise ValueError("values must be finite")
    prev = 0
    for brk in breaks:
        b = int(brk)
        sketch.update_dense_block(
            mat_sorted[prev:b], row_offset=int(r_sorted[prev]), col_offset=0, scale=scale
        )
        prev = b
    sketch.update_dense_block(
        mat_sorted[prev:], row_offset=int(r_sorted[prev]), col_offset=0, scale=scale
    )


def _fold_rows_splitmix64(
    row_ids: np.ndarray, row_buckets: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    fold_seed = _U64((int(seed) ^ _FOLD_SALT) & 0xFFFFFFFFFFFFFFFF)
    rids = row_ids.astype(np.uint64, copy=False)
    with np.errstate(over="ignore"):
        h = _splitmix64(fold_seed ^ (rids * _GOLDEN))
        buckets = (((h >> _U64(32)) * _U64(row_buckets)) >> _U64(32)).astype(np.int64)
    signs = 1.0 - 2.0 * (h & _U64(1)).astype(np.float64)
    return buckets, signs


def _update_sketch_dense_or_sparse(
    sketch, X, is_sp: bool, row_ids: np.ndarray | None, scale: float
) -> None:
    if is_sp:
        if row_ids is None:
            sketch.update_csr(X, scale=scale)
            return
        coo = X.tocoo()
        if coo.nnz == 0:
            return
        r_mapped = row_ids[coo.row]
        sketch.update_coo(r_mapped, coo.col, coo.data, scale=scale)
        return

    arr = (
        X
        if (isinstance(X, np.ndarray) and X.dtype in (np.float32, np.float64))
        else np.asarray(X, dtype=np.float64)
    )
    bm = arr.shape[0]
    if row_ids is None:
        if bm == sketch.p.m:
            sketch.update_dense(arr, scale=scale)
        else:
            sketch.update_dense_block(arr, row_offset=0, col_offset=0, scale=scale)
        return

    _update_dense_row_runs(sketch, arr, row_ids, scale=scale)


def _update_folded_sketch(
    sketch,
    X,
    is_sp: bool,
    row_ids: np.ndarray,
    row_buckets: int,
    seed: int,
    scale: float,
    fold_cache: dict | None = None,
) -> None:
    buckets, signs = _fold_rows_splitmix64(row_ids, row_buckets, seed)
    if is_sp:
        X_csr = X if getattr(X, "format", None) == "csr" else X.tocsr()
        indptr = X_csr.indptr
        nnz_end = int(indptr[-1])
        if nnz_end == 0 or X_csr.data.size == 0:
            return
        nnz_per_row = np.diff(indptr)
        r_b = np.repeat(buckets, nnz_per_row)
        data_view = X_csr.data if X_csr.data.size == nnz_end else X_csr.data[:nnz_end]
        indices_view = X_csr.indices if X_csr.indices.size == nnz_end else X_csr.indices[:nnz_end]
        v_s = np.asarray(data_view, dtype=np.float64) * np.repeat(signs, nnz_per_row)
        sketch.update_coo(r_b, indices_view, v_s, scale=scale)
        return

    arr = np.asarray(X, dtype=np.float64)
    bm, n = arr.shape
    if bm == 0:
        return
    uniq_b, inv = np.unique(buckets, return_inverse=True)
    if uniq_b.size == bm:
        agg = np.empty_like(arr)
        agg[inv] = arr * signs[:, None]  # uniq_b is sorted, so each row moves to its own bucket's place
    else:
        P = sp.csr_matrix(
            (signs, (inv, np.arange(bm, dtype=np.int64))),
            shape=(uniq_b.size, bm),
        )
        agg = P @ arr
    if uniq_b.size > row_buckets // 2:
        if fold_cache is not None:
            buf = fold_cache.get("buf")
            if buf is None or buf.shape != (row_buckets, n) or buf.dtype != np.float64:
                buf = np.zeros((row_buckets, n), dtype=np.float64)
                fold_cache["buf"] = buf
            else:
                prev_rows = fold_cache.get("prev_uniq_b")
                if prev_rows is not None and prev_rows.size:
                    buf[prev_rows] = 0.0
            fold_cache["prev_uniq_b"] = uniq_b
            buf[uniq_b] = agg
        else:
            buf = np.zeros((row_buckets, n), dtype=np.float64)
            buf[uniq_b] = agg
        sketch.update_dense(buf, scale=scale)
    else:
        _update_dense_row_runs(sketch, agg, uniq_b, scale=scale, is_sorted=True)


def _check_row_ids(row_ids, bm: int) -> np.ndarray:
    rids = _as_index_array(row_ids, "row_ids")
    if rids.shape[0] != bm:
        raise ValueError("row_ids length must match X.shape[0]")
    if rids.size and rids.min() < 0:
        raise IndexError("row_ids must be non-negative")
    return rids


def _id_counts(rids: np.ndarray):
    """Distinct IDs and how often each occurs, in the form `IdLedger` takes."""
    lo, hi = int(rids[0]), int(rids[-1])
    if hi - lo == rids.size - 1 and bool((rids[1:] > rids[:-1]).all()):
        return range(lo, hi + 1), 1.0
    return np.unique(rids, return_counts=True)


class _RowIds:
    """Row-ID rules shared by the streaming estimators.

    Default IDs continue after the highest ID ever used, so rows added after an `unlearn` cannot land
    on live ones. `unlearn` may omit `row_ids` only while a single default batch is held, because
    that is the only case where "rows 0..b-1" is unambiguous.
    """

    def _reset_row_ids(self, n_default: int = 0) -> None:
        self._next_row_id: int | None = n_default  # None: unknown (state saved by v0.3.0)
        self._sole_batch_rows: int = n_default

    def _ids_to_add(self, row_ids, bm: int) -> np.ndarray:
        if row_ids is not None:
            return _check_row_ids(row_ids, bm)
        if self._next_row_id is None:
            raise ValueError(
                "this estimator was saved by v0.3.0, which did not record which row IDs were used; pass row_ids")
        return np.arange(self._next_row_id, self._next_row_id + bm, dtype=np.int64)

    def _ids_to_remove(self, row_ids, bm: int) -> np.ndarray:
        if row_ids is not None:
            return _check_row_ids(row_ids, bm)
        if bm > self._sole_batch_rows:
            raise ValueError(
                "unlearn() needs row_ids: it can only default to rows 0..b-1 while the estimator holds "
                "one batch that was added without row_ids")
        return np.arange(bm, dtype=np.int64)

    def _note_added(self, row_ids, rids: np.ndarray) -> None:
        first_default = row_ids is None and self._next_row_id == 0
        self._sole_batch_rows = int(rids.size) if first_default else 0
        if self._next_row_id is not None:
            self._next_row_id = max(self._next_row_id, int(rids.max()) + 1)

    def _note_merged(self, other: "_RowIds") -> None:
        a, b = self._next_row_id, other._next_row_id
        self._next_row_id = None if a is None or b is None else max(a, b)
        self._sole_batch_rows = 0


_ROWS_OVERLAP = ("row_ids overlap: both estimators hold row {}. Merging would add those rows together; give each "
                 "worker its own row_ids in partial_fit()")
_ROWS_NOT_HELD = "row_ids include rows this estimator does not hold (never added, or already unlearned)"


class HSKTruncatedSVD(_RowIds, TransformerMixin, BaseEstimator):
    """Truncated SVD backed by hsk certified Block Krylov (batch) and StreamingSketch (streaming/unlearning)."""

    def __init__(
        self,
        n_components: int = 32,
        *,
        mode: Literal["certified", "streaming"] = "certified",
        oversample: int = 10,
        power_iters: int = 2,
        row_buckets: int | None = None,
        seed: int = 0xC0FFEE,
        device: Literal["cpu", "cuda"] = "cpu",
        core_factor: float = 4.0,
        c_factor: float = 8.0,
        n_rows: int | None = None,
    ):
        self.n_components = n_components
        self.mode = mode
        self.oversample = oversample
        self.power_iters = power_iters
        self.row_buckets = row_buckets
        self.seed = seed
        self.device = device
        self.core_factor = core_factor
        self.c_factor = c_factor
        self.n_rows = n_rows

    def _validate_params(self) -> dict:
        n_components = int(self.n_components)
        oversample = int(self.oversample)
        power_iters = int(self.power_iters)
        seed = int(self.seed)
        core_factor = float(self.core_factor)
        c_factor = float(self.c_factor)
        row_buckets = None if self.row_buckets is None else int(self.row_buckets)
        n_rows = None if self.n_rows is None else int(self.n_rows)
        if n_components < 1:
            raise ValueError("n_components must be >= 1")
        if self.mode not in ("certified", "streaming"):
            raise ValueError(f"mode must be 'certified' or 'streaming', got {self.mode!r}")
        if row_buckets is not None:
            min_buckets = max(4096, 8 * (n_components ** 2))
            if row_buckets < min_buckets:
                raise ValueError(
                    f"row_buckets={row_buckets} must be >= max(4096, 8 * n_components**2) = {min_buckets}"
                )
        return {
            "n_components": n_components,
            "mode": self.mode,
            "oversample": oversample,
            "power_iters": power_iters,
            "row_buckets": row_buckets,
            "seed": seed,
            "device": self.device,
            "core_factor": core_factor,
            "c_factor": c_factor,
            "n_rows": n_rows,
        }

    def _reset_fit_state(self):
        self.sketch_: StreamingSketch | None = None
        self.n_features_in_: int | None = None
        self.n_samples_seen_: int = 0
        self._col_sum: np.ndarray | None = None
        self._col_sum_sq: np.ndarray | None = None
        self._components: np.ndarray | None = None
        self._singular_values: np.ndarray | None = None
        self._explained_variance: np.ndarray | None = None
        self._explained_variance_ratio: np.ndarray | None = None
        self._reset_row_ids()
        self._rows: IdLedger | None = IdLedger()  # row ID -> times added; None: not known
        self._fold_cache: dict = {}
        self._dirty: bool = False
        self._fitted: bool = False

    def _ensure_finalized(self):
        if not getattr(self, "_fitted", False):
            raise NotFittedError(f"This {type(self).__name__} instance is not fitted yet.")
        if not self._dirty:
            return
        if self.sketch_ is None:
            raise RuntimeError("No sketch state available to finalize")
        k_req = min(int(self.n_components), self.sketch_.p.rank, self.sketch_.p.l)
        _, S, V = self.sketch_.finalize(k_req)
        self._singular_values = S
        self._components = V.T
        if self._col_sum is not None and self._col_sum_sq is not None and self.n_samples_seen_ > 0:
            n_samp = float(self.n_samples_seen_)
            mean = self._col_sum / n_samp
            mean_sq_proj = (mean @ V) ** 2
            exp_var = np.maximum(0.0, (S ** 2) / n_samp - mean_sq_proj)
            total_var = float(np.maximum(0.0, self._col_sum_sq / n_samp - mean ** 2).sum())
            self._explained_variance = exp_var
            self._explained_variance_ratio = exp_var / total_var if total_var > 0.0 else np.zeros_like(exp_var)
        else:
            self._explained_variance = np.zeros_like(S)
            self._explained_variance_ratio = np.zeros_like(S)
        self._dirty = False

    @property
    def components_(self) -> np.ndarray:
        if not getattr(self, "_fitted", False):
            raise AttributeError("components_ is not available before fit()")
        self._ensure_finalized()
        assert self._components is not None
        return self._components

    @property
    def singular_values_(self) -> np.ndarray:
        if not getattr(self, "_fitted", False):
            raise AttributeError("singular_values_ is not available before fit()")
        self._ensure_finalized()
        assert self._singular_values is not None
        return self._singular_values

    @property
    def explained_variance_(self) -> np.ndarray:
        if not getattr(self, "_fitted", False):
            raise AttributeError("explained_variance_ is not available before fit()")
        self._ensure_finalized()
        assert self._explained_variance is not None
        return self._explained_variance

    @property
    def explained_variance_ratio_(self) -> np.ndarray:
        if not getattr(self, "_fitted", False):
            raise AttributeError("explained_variance_ratio_ is not available before fit()")
        self._ensure_finalized()
        assert self._explained_variance_ratio is not None
        return self._explained_variance_ratio

    def _hydrate_from_sketch(self, sketch) -> "HSKTruncatedSVD":
        self._reset_fit_state()
        self.sketch_ = sketch
        self.n_features_in_ = sketch.p.n
        self.n_samples_seen_ = sketch.p.m
        self.n_components = sketch.p.rank
        self._reset_row_ids(sketch.p.m)
        self._sole_batch_rows = 0
        self._rows = None
        self._col_sum = None
        self._col_sum_sq = None
        self._fitted = True
        self._dirty = True
        return self

    def fit(self, X, y=None):
        p = self._validate_params()
        m, n, is_sp = _validate_2d_input(X, "HSKTruncatedSVD.fit")
        self._reset_fit_state()

        if p["mode"] == "certified":
            # Reuse a single C-contiguous float64 view for both the SVD and the total-variance
            # pass; for an already C-contiguous float64 ndarray this is copy-free (rsvd_certified
            # likewise consumes dense float64 arrays without re-copying).
            X_op = X if is_sp else _as_contig_f64_no_copy(X)
            U, S, V, _ = rsvd_certified(
                X_op,
                rank=p["n_components"],
                oversample=p["oversample"],
                power_iters=p["power_iters"],
                c_factor=p["c_factor"],
                seed=p["seed"],
                compute_u=True,
                device=p["device"],
            )
            assert U is not None
            X_trans = U * S[None, :]
            exp_var = np.var(X_trans, axis=0)
            if is_sp:
                cs, cs_sq = _sparse_col_sum_and_sum_sq(X, n)
                mean = cs / float(m)
                mean_sq = cs_sq / float(m)
                total_var = float(np.maximum(0.0, mean_sq - mean ** 2).sum())
            else:
                total_var = float(np.var(X_op, axis=0).sum())
            self.n_features_in_ = n
            self.n_samples_seen_ = m
            self._components = V.T
            self._singular_values = S
            self._explained_variance = exp_var
            self._explained_variance_ratio = exp_var / total_var if total_var > 0.0 else np.zeros_like(exp_var)
            self._dirty = False
            self._fitted = True
            return self

        # Explicit streaming mode
        m_sk = p["row_buckets"] if p["row_buckets"] is not None else m
        sk = StreamingSketch(
            m_sk,
            n,
            p["n_components"],
            oversample=p["oversample"],
            core_factor=p["core_factor"],
            c_factor=p["c_factor"],
            seed=p["seed"],
            device=p["device"],
        )
        if p["row_buckets"] is not None:
            rids = np.arange(m, dtype=np.int64)
            _update_folded_sketch(
                sk, X, is_sp, rids, p["row_buckets"], p["seed"], scale=1.0, fold_cache=self._fold_cache
            )
        else:
            _update_sketch_dense_or_sparse(sk, X, is_sp, None, scale=1.0)

        self.sketch_ = sk
        self.n_features_in_ = n
        self.n_samples_seen_ = m
        self._reset_row_ids(m)
        self._rows.add(range(m), 1.0)
        if is_sp:
            self._col_sum, self._col_sum_sq = _sparse_col_sum_and_sum_sq(X, n)
        else:
            arr64 = np.asarray(X, dtype=np.float64)
            self._col_sum = arr64.sum(axis=0)
            self._col_sum_sq = np.einsum("ij,ij->j", arr64, arr64)
        self._dirty = True
        self._fitted = True
        self._ensure_finalized()
        return self

    def partial_fit(self, X, row_ids=None, y=None):
        p = self._validate_params()
        bm, n, is_sp = _validate_2d_input(X, "HSKTruncatedSVD.partial_fit")
        first = getattr(self, "sketch_", None) is None
        if first:
            if getattr(self, "_fitted", False):
                raise RuntimeError("Cannot partial_fit after certified fit; re-initialize with mode='streaming'")
            self._reset_fit_state()
        elif n != self.n_features_in_:
            raise ValueError(f"X has {n} features, expected {self.n_features_in_}")
        rids = self._ids_to_add(row_ids, bm)

        # The estimator itself changes only after the sketch has accepted the whole batch.
        sk = self.sketch_
        if first:
            if p["row_buckets"] is not None:
                m_sk = p["row_buckets"]
            elif p["n_rows"] is not None:
                m_sk = p["n_rows"]
            else:
                m_sk = max(bm, int(rids.max()) + 1)
            sk = StreamingSketch(
                m_sk,
                n,
                p["n_components"],
                oversample=p["oversample"],
                core_factor=p["core_factor"],
                c_factor=p["c_factor"],
                seed=p["seed"],
                device=p["device"],
            )
        if p["row_buckets"] is not None:
            if not hasattr(self, "_fold_cache"):
                self._fold_cache = {}
            _update_folded_sketch(
                sk,
                X,
                is_sp,
                rids,
                p["row_buckets"],
                p["seed"],
                scale=1.0,
                fold_cache=self._fold_cache,
            )
        else:
            if rids.max() >= sk.p.m:
                raise IndexError(
                    f"row_ids max ({int(rids.max())}) >= sketch rows ({sk.p.m}); pass row_buckets or n_rows for "
                    "multi-batch streaming, or row_ids to reuse IDs that unlearn() has freed"
                )
            _update_sketch_dense_or_sparse(sk, X, is_sp, rids, scale=1.0)

        if first:
            self.sketch_ = sk
            self.n_features_in_ = n
            self._col_sum = np.zeros(n, dtype=np.float64)
            self._col_sum_sq = np.zeros(n, dtype=np.float64)
        self._note_added(row_ids, rids)
        self._track_rows(*_id_counts(rids))
        self.n_samples_seen_ += bm
        if self._col_sum is not None and self._col_sum_sq is not None:
            if is_sp:
                cs, cs_sq = _sparse_col_sum_and_sum_sq(X, n)
                self._col_sum += cs
                self._col_sum_sq += cs_sq
            else:
                arr64 = np.asarray(X, dtype=np.float64)
                self._col_sum += arr64.sum(axis=0)
                self._col_sum_sq += np.einsum("ij,ij->j", arr64, arr64)
        self._dirty = True
        self._fitted = True
        return self

    def _track_rows(self, ids, count) -> None:
        if self._rows is not None:
            self._rows.add(ids, count)
            self._bound_row_tracking()

    def _bound_row_tracking(self) -> None:
        # Folded row IDs come from an unbounded range, so exact tracking has to stop somewhere.
        if self.row_buckets is not None and self._rows.size > _MAX_ID_BREAKS:
            self._rows = None

    def unlearn(self, X, row_ids=None):
        """Remove rows added earlier. `row_ids` may be omitted only while a single default batch is held."""
        if getattr(self, "sketch_", None) is None:
            raise RuntimeError("unlearn requires a streaming sketch (mode='streaming' or partial_fit)")
        p = self._validate_params()
        bm, n, is_sp = _validate_2d_input(X, "HSKTruncatedSVD.unlearn")
        if n != self.n_features_in_:
            raise ValueError(f"X has {n} features, expected {self.n_features_in_}")

        rids = self._ids_to_remove(row_ids, bm)
        if p["row_buckets"] is not None and self._next_row_id is None:
            raise RuntimeError(
                "this folded estimator holds rows saved by v0.3.0, which could store dense rows in the wrong "
                "buckets, so they cannot be removed reliably; refit it from the remaining rows")
        if p["row_buckets"] is None and rids.max() >= self.sketch_.p.m:
            raise IndexError("row_ids outside [0, m)")
        ids, count = _id_counts(rids)
        if self._rows is not None and (self._rows.weights(ids) < count).any():
            raise ValueError(_ROWS_NOT_HELD)

        if p["row_buckets"] is not None:
            if not hasattr(self, "_fold_cache"):
                self._fold_cache = {}
            _update_folded_sketch(
                self.sketch_,
                X,
                is_sp,
                rids,
                p["row_buckets"],
                p["seed"],
                scale=-1.0,
                fold_cache=self._fold_cache,
            )
        else:
            _update_sketch_dense_or_sparse(self.sketch_, X, is_sp, rids, scale=-1.0)

        self._sole_batch_rows = 0
        self._track_rows(ids, -count)
        self.n_samples_seen_ = max(0, self.n_samples_seen_ - bm)
        if self._col_sum is not None and self._col_sum_sq is not None:
            if is_sp:
                cs, cs_sq = _sparse_col_sum_and_sum_sq(X, n)
                self._col_sum -= cs
                self._col_sum_sq = np.maximum(0.0, self._col_sum_sq - cs_sq)
            else:
                arr64 = np.asarray(X, dtype=np.float64)
                self._col_sum -= arr64.sum(axis=0)
                self._col_sum_sq = np.maximum(0.0, self._col_sum_sq - np.einsum("ij,ij->j", arr64, arr64))
        self._dirty = True
        return self

    def merge(self, other: "HSKTruncatedSVD") -> "HSKTruncatedSVD":
        if not isinstance(other, HSKTruncatedSVD):
            raise TypeError("other must be an HSKTruncatedSVD instance")
        if getattr(self, "sketch_", None) is None or getattr(other, "sketch_", None) is None:
            raise RuntimeError("Both estimators must hold streaming sketches to merge")
        if self._rows is None or other._rows is None:
            warnings.warn(
                "cannot check that the two estimators hold different rows (row IDs are not recorded for an "
                "estimator built from a sketch, saved by v0.3.0, or folding over about a million scattered "
                "IDs); rows present in both would be added together", RuntimeWarning, stacklevel=2)
        else:
            shared = self._rows.first_shared(other._rows)
            if shared is not None:
                raise ValueError(_ROWS_OVERLAP.format(shared))
        self.sketch_.merge(other.sketch_)
        self._note_merged(other)
        if self._rows is not None and other._rows is not None:
            self._rows.update(other._rows)
            self._bound_row_tracking()
        else:
            self._rows = None
        self.n_samples_seen_ += other.n_samples_seen_
        if self._col_sum is not None and other._col_sum is not None:
            self._col_sum = self._col_sum + other._col_sum
        else:
            self._col_sum = None
        if self._col_sum_sq is not None and other._col_sum_sq is not None:
            self._col_sum_sq = self._col_sum_sq + other._col_sum_sq
        else:
            self._col_sum_sq = None
        self._dirty = True
        return self

    def transform(self, X) -> np.ndarray:
        self._ensure_finalized()
        assert self._components is not None
        _, n, is_sp = _validate_2d_input(X, "HSKTruncatedSVD.transform")
        if n != self.n_features_in_:
            raise ValueError(f"X has {n} features, expected {self.n_features_in_}")
        if is_sp:
            return np.asarray(X @ self._components.T, dtype=np.float64)
        return np.asarray(X, dtype=np.float64) @ self._components.T

    def inverse_transform(self, X) -> np.ndarray:
        self._ensure_finalized()
        assert self._components is not None
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != self._components.shape[0]:
            raise ValueError(f"Expected 2-D array with {self._components.shape[0]} columns")
        return arr @ self._components

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_fold_cache", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update({"_next_row_id": None, "_sole_batch_rows": 0, "_rows": None})  # absent in v0.3.0
        self.__dict__.update(state)
        self._fold_cache = {}


class HSKPCA(_RowIds, TransformerMixin, BaseEstimator):
    """Streaming & certified PCA with O(m+n) implicit rank-1 mean / rank-2 recommender bias probing."""

    def __init__(
        self,
        n_components: int = 32,
        *,
        center: bool = True,
        user_bias: bool = False,
        item_bias: bool = False,
        mode: Literal["certified", "streaming"] = "certified",
        oversample: int = 10,
        power_iters: int = 2,
        seed: int = 0xC0FFEE,
        device: Literal["cpu", "cuda"] = "cpu",
        core_factor: float = 4.0,
        c_factor: float = 8.0,
        n_rows: int | None = None,
    ):
        self.n_components = n_components
        self.center = center
        self.user_bias = user_bias
        self.item_bias = item_bias
        self.mode = mode
        self.oversample = oversample
        self.power_iters = power_iters
        self.seed = seed
        self.device = device
        self.core_factor = core_factor
        self.c_factor = c_factor
        self.n_rows = n_rows

    def _validate_params(self) -> dict:
        n_components = int(self.n_components)
        center = bool(self.center)
        user_bias = bool(self.user_bias)
        item_bias = bool(self.item_bias)
        oversample = int(self.oversample)
        power_iters = int(self.power_iters)
        seed = int(self.seed)
        core_factor = float(self.core_factor)
        c_factor = float(self.c_factor)
        n_rows = None if self.n_rows is None else int(self.n_rows)
        if n_components < 1:
            raise ValueError("n_components must be >= 1")
        if self.mode not in ("certified", "streaming"):
            raise ValueError(f"mode must be 'certified' or 'streaming', got {self.mode!r}")
        return {
            "n_components": n_components,
            "center": center,
            "user_bias": user_bias,
            "item_bias": item_bias,
            "mode": self.mode,
            "oversample": oversample,
            "power_iters": power_iters,
            "seed": seed,
            "device": self.device,
            "core_factor": core_factor,
            "c_factor": c_factor,
            "n_rows": n_rows,
        }

    def _reset_fit_state(self):
        self.raw_sketch_: StreamingSketch | None = None
        self.sketch_: StreamingSketch | None = None
        self._probe_sketch: StreamingSketch | None = None
        self.n_features_in_: int | None = None
        self.n_samples_seen_: int = 0
        self._row_sum: np.ndarray | None = None
        self._col_sum: np.ndarray | None = None
        self._row_refcount: np.ndarray | None = None
        self.mean_: np.ndarray | None = None
        self.user_bias_: np.ndarray | None = None
        self.item_bias_: np.ndarray | None = None
        self._components: np.ndarray | None = None
        self._singular_values: np.ndarray | None = None
        self._explained_variance: np.ndarray | None = None
        self._explained_variance_ratio: np.ndarray | None = None
        self._reset_row_ids()
        self._centering_dirty: bool = False
        self._dirty: bool = False
        self._fitted: bool = False

    def _compute_biases(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert self.n_features_in_ is not None
        assert self._row_sum is not None and self._col_sum is not None and self._row_refcount is not None
        m = self._row_sum.shape[0]
        n = self.n_features_in_
        active_mask = (self._row_refcount > 0).astype(np.float64)
        n_active = float(active_mask.sum())

        if n_active <= 0.0:
            z_n = np.zeros(n, dtype=np.float64)
            z_m = np.zeros(m, dtype=np.float64)
            self.mean_ = z_n
            self.user_bias_ = z_m
            self.item_bias_ = z_n
            return z_n, z_m, active_mask

        center = bool(self.center)
        user_bias = bool(self.user_bias)
        item_bias = bool(self.item_bias)

        mu = (self._col_sum / n_active) if center else np.zeros(n, dtype=np.float64)
        if user_bias:
            mu_sum = float(mu.sum())
            b_u = np.where(active_mask > 0.0, (self._row_sum - mu_sum) / float(n), 0.0)
        else:
            b_u = np.zeros(m, dtype=np.float64)

        if item_bias:
            if center:
                b_i = np.full(n, -float(b_u.sum()) / n_active, dtype=np.float64)
            else:
                b_i = (self._col_sum - float(b_u.sum())) / n_active
        else:
            b_i = np.zeros(n, dtype=np.float64)

        u1 = mu + b_i
        self.mean_ = u1
        self.user_bias_ = b_u
        self.item_bias_ = b_i
        return u1, b_u, active_mask

    def _apply_implicit_centering_to_sketch(self) -> None:
        assert self.raw_sketch_ is not None and self.sketch_ is not None
        u1, u2, active_mask = self._compute_biases()
        has_u1 = bool(np.any(u1 != 0.0))
        has_u2 = bool(np.any(u2 != 0.0))
        if not has_u1 and not has_u2:
            self.sketch_.set_state(self.raw_sketch_.yt, self.raw_sketch_.w, rng=self.raw_sketch_.rng)
            return

        p = self.sketch_.p
        if self._probe_sketch is None or self._probe_sketch.p != p:
            # Same class as the data: an unpickled estimator may come from the other backend.
            self._probe_sketch = type(self.raw_sketch_)(
                p.m, p.n, p.rank, p.oversample, p.core_factor, p.c_factor, p.seed, device=self.device
            )
        probe = self._probe_sketch

        yt_c = np.array(self.raw_sketch_.yt, dtype=np.float64, order="F", copy=True)
        w_c = np.array(self.raw_sketch_.w, dtype=np.float64, order="F", copy=True)

        if has_u1:
            probe.clear()
            probe.update_dense_block(u1[None, :], row_offset=0, col_offset=0, scale=1.0)
            om_u1 = np.array(probe.yt[:, 0], dtype=np.float64, copy=True)
            probe.clear()
            probe.update_dense_block(active_mask[:, None], row_offset=0, col_offset=0, scale=1.0)
            psi_act = np.array(probe.w[:, 0], dtype=np.float64, copy=True)
            yt_c -= om_u1[:, None] * active_mask[None, :]
            w_c -= psi_act[:, None] * u1[None, :]

        if has_u2:
            probe.clear()
            probe.update_dense_block(np.ones((1, p.n), dtype=np.float64), row_offset=0, col_offset=0, scale=1.0)
            om_ones = np.array(probe.yt[:, 0], dtype=np.float64, copy=True)
            probe.clear()
            probe.update_dense_block(u2[:, None], row_offset=0, col_offset=0, scale=1.0)
            psi_u2 = np.array(probe.w[:, 0], dtype=np.float64, copy=True)
            yt_c -= om_ones[:, None] * u2[None, :]
            w_c -= psi_u2[:, None] * np.ones((1, p.n), dtype=np.float64)

        self.sketch_.set_state(yt_c, w_c, rng=self.raw_sketch_.rng)

    def _ensure_finalized(self):
        if not getattr(self, "_fitted", False):
            raise NotFittedError(f"This {type(self).__name__} instance is not fitted yet.")
        if not self._dirty and not getattr(self, "_centering_dirty", False):
            return
        if getattr(self, "_centering_dirty", False) and self.raw_sketch_ is not None:
            self._apply_implicit_centering_to_sketch()
            self._centering_dirty = False
        if self.sketch_ is None:
            raise RuntimeError("No sketch state available to finalize")
        k_req = min(int(self.n_components), self.sketch_.p.rank, self.sketch_.p.l)
        _, S, V = self.sketch_.finalize(k_req)
        self._singular_values = S
        self._components = V.T
        n_active = float(np.sum(self._row_refcount > 0)) if self._row_refcount is not None else float(self.n_samples_seen_)
        denom = max(1.0, n_active - 1.0) if n_active > 1.0 else 1.0
        self._explained_variance = (S ** 2) / denom
        tot = float(self._explained_variance.sum())
        self._explained_variance_ratio = self._explained_variance / tot if tot > 0.0 else np.zeros_like(S)
        self._dirty = False

    @property
    def components_(self) -> np.ndarray:
        if not getattr(self, "_fitted", False):
            raise AttributeError("components_ is not available before fit()")
        self._ensure_finalized()
        assert self._components is not None
        return self._components

    @property
    def singular_values_(self) -> np.ndarray:
        if not getattr(self, "_fitted", False):
            raise AttributeError("singular_values_ is not available before fit()")
        self._ensure_finalized()
        assert self._singular_values is not None
        return self._singular_values

    @property
    def explained_variance_(self) -> np.ndarray:
        if not getattr(self, "_fitted", False):
            raise AttributeError("explained_variance_ is not available before fit()")
        self._ensure_finalized()
        assert self._explained_variance is not None
        return self._explained_variance

    @property
    def explained_variance_ratio_(self) -> np.ndarray:
        if not getattr(self, "_fitted", False):
            raise AttributeError("explained_variance_ratio_ is not available before fit()")
        self._ensure_finalized()
        assert self._explained_variance_ratio is not None
        return self._explained_variance_ratio

    def _hydrate_from_sketch(self, sketch) -> "HSKPCA":
        self._reset_fit_state()
        self.sketch_ = sketch
        self.raw_sketch_ = None
        self.n_features_in_ = sketch.p.n
        self.n_samples_seen_ = sketch.p.m
        self.n_components = sketch.p.rank
        self.mean_ = np.zeros(sketch.p.n, dtype=np.float64)
        self.user_bias_ = np.zeros(sketch.p.m, dtype=np.float64)
        self.item_bias_ = np.zeros(sketch.p.n, dtype=np.float64)
        self._centering_dirty = False
        self._fitted = True
        self._dirty = True
        return self

    def fit(self, X, y=None):
        p = self._validate_params()
        m, n, is_sp = _validate_2d_input(X, "HSKPCA.fit")
        self._reset_fit_state()
        self.n_features_in_ = n
        self.n_samples_seen_ = m
        rs, cs = _row_col_sums(X, is_sp)
        self._row_sum = rs
        self._col_sum = cs
        self._row_refcount = np.ones(m, dtype=np.int64)
        self._reset_row_ids(m)

        if p["mode"] == "certified":
            X_mat = X if (is_sp or isinstance(X, np.ndarray)) else np.asarray(X, dtype=np.float64)
            u1, u2, active_mask = self._compute_biases()
            has_u1 = bool(np.any(u1 != 0.0))
            has_u2 = bool(np.any(u2 != 0.0))
            col_mean_arg: np.ndarray | None = None

            if p["device"] == "cuda" and has_u1 and not has_u2 and bool(np.all(active_mask == 1.0)):
                # Certified CUDA accepts column means as an implicit rank-one correction.
                op = X_mat
                col_mean_arg = u1
            elif p["device"] == "cuda" and (has_u1 or has_u2):
                raise ValueError(
                    "HSKPCA(mode='certified', device='cuda') supports column-mean centering; "
                    "row-bias centering is not available on this CUDA path."
                )
            elif not has_u1 and not has_u2:
                op = X_mat
            elif p["device"] == "cpu" and has_u1 and not has_u2 and bool(np.all(active_mask == 1.0)):
                # Native/fast centered Block Krylov path (zero LinearOperator overhead).
                op = X_mat
                col_mean_arg = u1
            else:
                def _mv(v):
                    v1 = np.asarray(v, dtype=np.float64)
                    out = np.asarray(X_mat @ v1, dtype=np.float64)
                    if has_u1:
                        if v1.ndim == 1:
                            out = out - active_mask * float(u1 @ v1)
                        else:
                            out = out - active_mask[:, None] * (u1 @ v1)[None, :]
                    if has_u2:
                        if v1.ndim == 1:
                            out = out - u2 * float(v1.sum())
                        else:
                            out = out - u2[:, None] * v1.sum(axis=0)[None, :]
                    return out

                def _rmv(w):
                    w1 = np.asarray(w, dtype=np.float64)
                    out = np.asarray(X_mat.T @ w1, dtype=np.float64)
                    if has_u1:
                        if w1.ndim == 1:
                            out = out - u1 * float(active_mask @ w1)
                        else:
                            out = out - u1[:, None] * (active_mask @ w1)[None, :]
                    if has_u2:
                        if w1.ndim == 1:
                            out = out - float(u2 @ w1)
                        else:
                            out = out - (u2 @ w1)[None, :]
                    return out

                op = spla.LinearOperator(
                    shape=(m, n), matvec=_mv, rmatvec=_rmv, matmat=_mv, rmatmat=_rmv, dtype=np.float64
                )

            rsvd_kwargs = dict(
                rank=p["n_components"],
                oversample=p["oversample"],
                power_iters=p["power_iters"],
                c_factor=p["c_factor"],
                seed=p["seed"],
                compute_u=True,
                device=p["device"],
            )
            if col_mean_arg is not None:
                rsvd_kwargs["col_mean"] = col_mean_arg
            _, S, V, _ = rsvd_certified(op, **rsvd_kwargs)
            self._components = V.T
            self._singular_values = S
            denom = max(1.0, float(m - 1)) if m > 1 else 1.0
            self._explained_variance = (S ** 2) / denom
            tot = float(self._explained_variance.sum())
            self._explained_variance_ratio = self._explained_variance / tot if tot > 0.0 else np.zeros_like(S)
            self._dirty = False
            self._centering_dirty = False
            self._fitted = True
            return self

        # Streaming mode
        self.raw_sketch_ = StreamingSketch(
            m, n, p["n_components"], oversample=p["oversample"],
            core_factor=p["core_factor"], c_factor=p["c_factor"], seed=p["seed"], device=p["device"]
        )
        self.sketch_ = StreamingSketch(
            m, n, p["n_components"], oversample=p["oversample"],
            core_factor=p["core_factor"], c_factor=p["c_factor"], seed=p["seed"], device=p["device"]
        )
        _update_sketch_dense_or_sparse(self.raw_sketch_, X, is_sp, None, scale=1.0)
        self._compute_biases()
        self._centering_dirty = True
        self._dirty = True
        self._fitted = True
        self._ensure_finalized()
        return self

    def partial_fit(self, X, row_ids=None, y=None):
        p = self._validate_params()
        bm, n, is_sp = _validate_2d_input(X, "HSKPCA.partial_fit")
        first = getattr(self, "raw_sketch_", None) is None
        if first:
            if getattr(self, "_fitted", False):
                raise RuntimeError("Cannot partial_fit after certified fit; re-initialize with mode='streaming'")
            self._reset_fit_state()
        elif n != self.n_features_in_:
            raise ValueError(f"X has {n} features, expected {self.n_features_in_}")
        rids = self._ids_to_add(row_ids, bm)

        # The estimator itself changes only after the sketch has accepted the whole batch.
        raw = self.raw_sketch_
        if first:
            m_sk = p["n_rows"] if p["n_rows"] is not None else max(bm, int(rids.max()) + 1)
            raw, centred = (
                StreamingSketch(
                    m_sk, n, p["n_components"], oversample=p["oversample"],
                    core_factor=p["core_factor"], c_factor=p["c_factor"], seed=p["seed"], device=p["device"]
                )
                for _ in range(2)
            )
        if rids.max() >= raw.p.m:
            if row_ids is not None:
                raise IndexError("row_ids outside [0, m)")
            raise IndexError(
                "batch exceeds sketch rows; pass n_rows, or row_ids to reuse IDs that unlearn() has freed")
        _update_sketch_dense_or_sparse(raw, X, is_sp, rids, scale=1.0)

        if first:
            self.raw_sketch_, self.sketch_ = raw, centred
            self.n_features_in_ = n
            self._row_sum = np.zeros(m_sk, dtype=np.float64)
            self._col_sum = np.zeros(n, dtype=np.float64)
            self._row_refcount = np.zeros(m_sk, dtype=np.int64)
        assert self._row_sum is not None and self._col_sum is not None and self._row_refcount is not None
        self._note_added(row_ids, rids)
        rs, cs = _row_col_sums(X, is_sp)
        np.add.at(self._row_sum, rids, rs)
        self._col_sum += cs
        np.add.at(self._row_refcount, rids, 1)
        self.n_samples_seen_ = int(np.sum(self._row_refcount > 0))
        self._compute_biases()
        self._centering_dirty = True
        self._dirty = True
        self._fitted = True
        return self

    def unlearn(self, X, row_ids=None):
        """Remove rows added earlier. `row_ids` may be omitted only while a single default batch is held."""
        if getattr(self, "raw_sketch_", None) is None or getattr(self, "sketch_", None) is None:
            raise RuntimeError("HSKPCA.unlearn() requires streaming state (mode='streaming' or partial_fit)")
        bm, n, is_sp = _validate_2d_input(X, "HSKPCA.unlearn")
        if n != self.n_features_in_:
            raise ValueError(f"X has {n} features, expected {self.n_features_in_}")

        assert self._row_sum is not None and self._col_sum is not None and self._row_refcount is not None
        rids = self._ids_to_remove(row_ids, bm)
        if rids.max() >= self.raw_sketch_.p.m:
            raise IndexError("row_ids outside [0, m)")
        uniq, count = np.unique(rids, return_counts=True)
        if (self._row_refcount[uniq] < count).any():
            raise ValueError(_ROWS_NOT_HELD)

        _update_sketch_dense_or_sparse(self.raw_sketch_, X, is_sp, rids, scale=-1.0)
        self._sole_batch_rows = 0
        rs, cs = _row_col_sums(X, is_sp)
        np.add.at(self._row_sum, rids, -rs)
        self._col_sum -= cs
        self._row_refcount[uniq] -= count
        self.n_samples_seen_ = int(np.sum(self._row_refcount > 0))
        self._compute_biases()
        self._centering_dirty = True
        self._dirty = True
        return self

    def merge(self, other: "HSKPCA") -> "HSKPCA":
        if not isinstance(other, HSKPCA):
            raise TypeError("other must be an HSKPCA instance")
        if getattr(self, "raw_sketch_", None) is None or getattr(other, "raw_sketch_", None) is None:
            raise RuntimeError("Both HSKPCA estimators must hold streaming state to merge")
        assert self._row_sum is not None and other._row_sum is not None
        assert self._col_sum is not None and other._col_sum is not None
        assert self._row_refcount is not None and other._row_refcount is not None
        if self._row_refcount.shape == other._row_refcount.shape:
            shared = np.flatnonzero((self._row_refcount > 0) & (other._row_refcount > 0))
            if shared.size:
                raise ValueError(_ROWS_OVERLAP.format(int(shared[0])))
        self.raw_sketch_.merge(other.raw_sketch_)
        self._note_merged(other)
        self._row_sum = self._row_sum + other._row_sum
        self._col_sum = self._col_sum + other._col_sum
        self._row_refcount = self._row_refcount + other._row_refcount
        self.n_samples_seen_ = int(np.sum(self._row_refcount > 0))
        self._compute_biases()
        self._centering_dirty = True
        self._dirty = True
        return self

    def transform(self, X) -> np.ndarray:
        self._ensure_finalized()
        assert self._components is not None
        _, n, is_sp = _validate_2d_input(X, "HSKPCA.transform")
        if n != self.n_features_in_:
            raise ValueError(f"X has {n} features, expected {self.n_features_in_}")
        proj = np.asarray(X @ self._components.T, dtype=np.float64) if is_sp else (np.asarray(X, dtype=np.float64) @ self._components.T)
        if self.mean_ is not None and np.any(self.mean_ != 0.0):
            proj = proj - (self.mean_ @ self._components.T)[None, :]
        return proj

    def inverse_transform(self, X) -> np.ndarray:
        self._ensure_finalized()
        assert self._components is not None
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != self._components.shape[0]:
            raise ValueError(f"Expected 2-D array with {self._components.shape[0]} columns")
        out = arr @ self._components
        if self.mean_ is not None and np.any(self.mean_ != 0.0):
            out = out + self.mean_[None, :]
        return out

    def __getstate__(self):
        return self.__dict__.copy()

    def __setstate__(self, state):
        self.__dict__.update(state)
        if "_next_row_id" not in state:  # saved by v0.3.0; the reference counts still say which rows are live
            count = state.get("_row_refcount")
            live = np.flatnonzero(count) if count is not None else np.zeros(0)
            self._reset_row_ids(int(live[-1]) + 1 if live.size else 0)
            self._sole_batch_rows = 0


def hsk_preconditioner(V: np.ndarray, S: np.ndarray, lam: float) -> spla.LinearOperator:
    """SPD spectral preconditioner: P^{-1} = (sigma_k^2 + lam) V (Sigma^2 + lam I)^{-1} V^T + (I - V V^T)."""
    V_arr = np.asarray(V, dtype=np.float64)
    S_arr = np.asarray(S, dtype=np.float64)
    lam_f = float(lam)
    if V_arr.ndim != 2 or S_arr.ndim != 1:
        raise ValueError("hsk_preconditioner: expected V (n x k) and S (k,)")
    n, k = V_arr.shape
    if n < 1:
        raise ValueError("hsk_preconditioner: n must be >= 1")
    if S_arr.shape[0] != k:
        raise ValueError("hsk_preconditioner: V.shape[1] must equal len(S)")
    if not math.isfinite(lam_f) or lam_f < 0.0:
        raise ValueError("hsk_preconditioner: lam must be finite and >= 0")
    s_sq = S_arr * S_arr
    if k > 0 and np.any(s_sq + lam_f <= 0.0):
        raise ValueError("hsk_preconditioner: S**2 + lam must be strictly positive")

    sigma_k_sq = float(np.min(s_sq)) if k > 0 else 0.0
    weights = ((sigma_k_sq + lam_f) / (s_sq + lam_f)) - 1.0 if k > 0 else np.empty(0, dtype=np.float64)
    Vt = np.ascontiguousarray(V_arr.T)

    def _matvec(x):
        x1 = np.asarray(x, dtype=np.float64).ravel()
        if x1.shape[0] != n:
            raise ValueError(f"Expected vector of length {n}, got {x1.shape[0]}")
        if k == 0:
            return x1.copy()
        return x1 + V_arr @ (weights * (Vt @ x1))

    def _matmat(X):
        X2 = np.asarray(X, dtype=np.float64)
        if X2.ndim == 1:
            return _matvec(X2)
        if X2.shape[0] != n:
            raise ValueError(f"Expected matrix with {n} rows, got {X2.shape[0]}")
        if k == 0:
            return X2.copy()
        return X2 + V_arr @ (weights[:, None] * (Vt @ X2))

    return spla.LinearOperator(
        shape=(n, n), matvec=_matvec, rmatvec=_matvec, matmat=_matmat, rmatmat=_matmat, dtype=np.float64
    )


class HSKDriftDetector(BaseEstimator):
    """Streaming spectral subspace drift detector wrapping RollingFactorStream."""

    def __init__(
        self,
        m: int,
        n: int,
        rank: int = 16,
        window: int = 32,
        z_threshold: float = 3.0,
        *,
        oversample: int = 10,
        core_factor: float = 4.0,
        c_factor: float = 8.0,
        seed: int = 0xC0FFEE,
        score_rank: int | None = None,
        refresh_every: int = 1,
        rebuild_every: int = 0,
        min_history: int = 3,
        device: Literal["cpu", "cuda"] = "cpu",
    ):
        self.m = m
        self.n = n
        self.rank = rank
        self.window = window
        self.z_threshold = z_threshold
        self.oversample = oversample
        self.core_factor = core_factor
        self.c_factor = c_factor
        self.seed = seed
        self.score_rank = score_rank
        self.refresh_every = refresh_every
        self.rebuild_every = rebuild_every
        self.min_history = min_history
        self.device = device

    def _validate_params(self) -> dict:
        m = int(self.m)
        n = int(self.n)
        rank = int(self.rank)
        window = int(self.window)
        z_threshold = float(self.z_threshold)
        oversample = int(self.oversample)
        core_factor = float(self.core_factor)
        c_factor = float(self.c_factor)
        seed = int(self.seed)
        score_rank = None if self.score_rank is None else int(self.score_rank)
        refresh_every = int(self.refresh_every)
        rebuild_every = int(self.rebuild_every)
        min_history = max(2, int(self.min_history))
        if m < 1 or n < 1:
            raise ValueError("m and n must be >= 1")
        if rank < 1:
            raise ValueError("rank must be >= 1")
        if window < 1:
            raise ValueError("window must be >= 1")
        if not math.isfinite(z_threshold) or z_threshold <= 0.0:
            raise ValueError("z_threshold must be finite and > 0")
        return {
            "m": m,
            "n": n,
            "rank": rank,
            "window": window,
            "z_threshold": z_threshold,
            "oversample": oversample,
            "core_factor": core_factor,
            "c_factor": c_factor,
            "seed": seed,
            "score_rank": score_rank,
            "refresh_every": refresh_every,
            "rebuild_every": rebuild_every,
            "min_history": min_history,
            "device": self.device,
        }

    def _ensure_fitted(self) -> None:
        if not getattr(self, "_fitted", False) or getattr(self, "stream_", None) is None:
            raise NotFittedError(f"This {type(self).__name__} instance is not fitted yet.")

    def _to_coo(self, batch, m: int | None = None, n: int | None = None):
        em = self._m if m is None else m
        en = self._n if n is None else n
        if isinstance(batch, tuple) and len(batch) == 3:
            return batch[0], batch[1], batch[2]
        if _is_scipy_sparse(batch):
            if batch.shape != (em, en):
                raise ValueError(f"Expected shape {(em, en)}, got {batch.shape}")
            coo = batch.tocoo()
            return coo.row, coo.col, coo.data
        arr = np.asarray(batch, dtype=np.float64)
        if arr.ndim != 2 or arr.shape != (em, en):
            raise ValueError(f"Expected 2-D array of shape {(em, en)}")
        rr, cc = np.nonzero(arr)
        return rr, cc, arr[rr, cc]

    @staticmethod
    def _checked(score: float) -> float:
        """Pass a finite score, or NaN ("no baseline yet"). An overflow must never read as "normal"."""
        if math.isinf(score):
            raise FloatingPointError("HSKDriftDetector: the anomaly score is not finite")
        return score

    @staticmethod
    def _sanitize_score(score: float) -> float:
        return 0.0 if math.isnan(score) else score

    def _compute_z(self, score: float) -> float:
        if math.isnan(score) or len(self._score_history) < self._min_history:
            return 0.0
        hist = np.asarray(self._score_history, dtype=np.float64)
        mu = float(np.mean(hist))
        sd = max(float(np.std(hist)), 1e-6)
        return (score - mu) / sd

    def partial_fit(self, X, y=None):
        p = self._validate_params()
        r, c, v = self._to_coo(X, p["m"], p["n"])
        if getattr(self, "stream_", None) is None:
            self.stream_ = RollingFactorStream(
                p["m"],
                p["n"],
                p["rank"],
                p["window"],
                oversample=p["oversample"],
                core_factor=p["core_factor"],
                c_factor=p["c_factor"],
                seed=p["seed"],
                score_rank=p["score_rank"],
                refresh_every=p["refresh_every"],
                rebuild_every=p["rebuild_every"],
                device=p["device"],
            )
            self._score_history: deque[float] = deque(maxlen=max(p["window"], 32))
            self.last_score_: float = 0.0
            self.last_z_score_: float = 0.0
            self.drift_detected_: bool = False
            self._fitted: bool = False
        self._m = p["m"]
        self._n = p["n"]
        self._z_threshold = p["z_threshold"]
        self._min_history = p["min_history"]

        raw_score = self._checked(float(self.stream_.push(r, c, v)))
        v_arr = np.asarray(v, dtype=np.float64)
        has_nonzero = bool(v_arr.size > 0 and np.any(v_arr != 0.0))
        score = self._sanitize_score(raw_score) if has_nonzero else 0.0
        z = self._compute_z(raw_score) if has_nonzero else 0.0
        self.last_score_ = score
        self.last_z_score_ = z
        self.drift_detected_ = bool(z > self._z_threshold)
        if has_nonzero and math.isfinite(raw_score):
            self._score_history.append(raw_score)
        self._fitted = True
        return self

    def _score_single(self, batch) -> tuple[float, bool]:
        coo = self._to_coo(batch)
        raw_score = self._checked(float(self.stream_.anomaly_score(coo)))
        v_arr = np.asarray(coo[2], dtype=np.float64)
        has_nonzero = bool(v_arr.size > 0 and np.any(v_arr != 0.0))
        return raw_score, has_nonzero

    def score_samples(self, X=None) -> np.ndarray:
        self._ensure_fitted()
        if X is None:
            return np.array([self._sanitize_score(self.last_score_)], dtype=np.float64)
        if isinstance(X, list):
            out = []
            for b in X:
                raw_score, has_nonzero = self._score_single(b)
                out.append(self._sanitize_score(raw_score) if has_nonzero else 0.0)
            return np.array(out, dtype=np.float64)
        raw_score, has_nonzero = self._score_single(X)
        return np.array([self._sanitize_score(raw_score) if has_nonzero else 0.0], dtype=np.float64)

    def score_z(self, X=None) -> np.ndarray:
        self._ensure_fitted()
        if X is None:
            return np.array([self.last_z_score_], dtype=np.float64)
        if isinstance(X, list):
            out = []
            for b in X:
                raw_score, has_nonzero = self._score_single(b)
                out.append(self._compute_z(raw_score) if has_nonzero else 0.0)
            return np.array(out, dtype=np.float64)
        raw_score, has_nonzero = self._score_single(X)
        return np.array([self._compute_z(raw_score) if has_nonzero else 0.0], dtype=np.float64)

    def predict(self, X=None) -> np.ndarray:
        self._ensure_fitted()
        if X is None:
            return np.array([bool(self.drift_detected_)], dtype=bool)
        zs = self.score_z(X)
        return zs > self._z_threshold
