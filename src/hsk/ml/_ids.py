"""Which integer IDs (rows or tokens) a linear sketch currently holds, and with what weight."""
from __future__ import annotations

import numpy as np

# A step function is a pair (pos, level): level[i] applies to the IDs in [pos[i], pos[i + 1]),
# everything below pos[0] is 0, and the last level is 0.


def _level(level: np.ndarray, seen: np.ndarray) -> np.ndarray:
    """Level after passing `seen` breakpoints. Index -1 (none passed) reads the final 0."""
    return level[seen - 1] if level.size else np.zeros(seen.shape)


def _tidy(pos: np.ndarray, level: np.ndarray):
    keep = np.diff(level, prepend=0.0) != 0.0
    return pos[keep], level[keep]


def _align(a, b):
    """Common breakpoints of two step functions, and the level each has there."""
    pos = np.concatenate((a[0], b[0]))
    order = np.argsort(pos, kind="stable")  # linear time on two sorted runs
    seen_a = np.cumsum(order < a[0].size)
    seen_b = np.arange(1, pos.size + 1) - seen_a
    pos = pos[order]
    last = np.append(pos[1:] != pos[:-1], True)[:pos.size]
    return pos[last], _level(a[1], seen_a[last]), _level(b[1], seen_b[last])


class IdLedger:
    """Weight per non-negative integer ID, stored as runs.

    Contiguous batches collapse into one run, however many IDs they cover; a scattered ID costs at
    most 32 bytes. Runs are merged in size-balanced steps, so many small scattered batches stay
    O(N log N) in total.
    """

    def __init__(self) -> None:
        self._steps: list = []

    @property
    def size(self) -> int:
        """Number of stored breakpoints (16 bytes each)."""
        return sum(pos.size for pos, _ in self._steps)

    def add(self, ids: range | np.ndarray, weight) -> None:
        """Add `weight` to each ID. An array must be sorted and unique; `weight` may match its length."""
        if isinstance(ids, range):
            if self._steps:
                pos, level = self._steps[-1]
                if pos.size and int(pos[-1]) == ids.start and level[-2] == weight:
                    pos[-1] = ids.stop  # extends the newest run
                    return
            pos = np.array([ids.start, ids.stop], dtype=np.uint64)
            level = np.array([weight, 0.0], dtype=np.float64)
        else:
            uniq = np.asarray(ids).astype(np.uint64)
            pos = np.union1d(uniq, uniq + np.uint64(1))
            level = np.zeros(pos.size)
            level[np.searchsorted(pos, uniq)] = weight
        self._push(_tidy(pos, level))

    def _push(self, step) -> None:
        self._steps.append(step)
        while len(self._steps) > 1 and self._steps[-2][0].size <= 2 * self._steps[-1][0].size:
            self._merge_last_two()

    def _merge_last_two(self) -> None:
        b, a = self._steps.pop(), self._steps.pop()
        pos, level_a, level_b = _align(a, b)
        self._steps.append(_tidy(pos, level_a + level_b))

    def compact(self) -> tuple[np.ndarray, np.ndarray]:
        """The whole step function as ``(pos, level)``. Treat both arrays as read-only."""
        while len(self._steps) > 1:
            self._merge_last_two()
        return self._steps[0] if self._steps else (np.zeros(0, dtype=np.uint64), np.zeros(0))

    def weights(self, ids: range | np.ndarray) -> np.ndarray:
        """Weight of each ID, or, for a non-empty ``range``, of each constant piece inside it."""
        if isinstance(ids, range):
            lo, hi = np.array([ids.start, ids.stop], dtype=np.uint64)
            inner = [pos[np.searchsorted(pos, lo, "right"):np.searchsorted(pos, hi, "left")]
                     for pos, _ in self._steps]
            at = np.unique(np.concatenate([np.array([lo], dtype=np.uint64), *inner]))
        else:
            at = np.asarray(ids).astype(np.uint64)
        out = np.zeros(at.size)
        for pos, level in self._steps:
            out += _level(level, np.searchsorted(pos, at, side="right"))
        return out

    def first_shared(self, other: "IdLedger") -> int | None:
        """Smallest ID that both ledgers hold, or None."""
        pos, mine, theirs = _align(self.compact(), other.compact())
        both = np.flatnonzero((mine != 0.0) & (theirs != 0.0))
        return int(pos[both[0]]) if both.size else None

    def count(self) -> int:
        """Number of IDs with a non-zero weight."""
        pos, level = self.compact()
        return int(np.diff(pos)[level[:-1] != 0.0].sum())

    def update(self, other: "IdLedger") -> None:
        """Add every weight held by `other`."""
        pos, level = other.compact()
        self._push((pos.copy(), level.copy()))

    @classmethod
    def from_arrays(cls, pos, level) -> "IdLedger":
        """Rebuild a ledger from the output of `compact`."""
        pos, level = np.asarray(pos), np.asarray(level, dtype=np.float64)
        if pos.ndim != 1 or pos.shape != level.shape or (pos.size and pos.min() < 0):
            raise ValueError("invalid ID ledger")
        pos = pos.astype(np.uint64)
        if pos.size and (not np.isfinite(level).all() or level[-1] != 0.0 or (pos[1:] <= pos[:-1]).any()):
            raise ValueError("invalid ID ledger")
        out = cls()
        if pos.size:
            out._steps.append(_tidy(pos, level))
        return out
