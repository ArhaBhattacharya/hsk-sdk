"""v0.3.1 regressions for ``hsk.ml.torch`` (rows 4, 6, 7 and 8).

The CUDA kernel is replaced by a CPU stand-in, so the real autograd wrapper is exercised without a
GPU. The kernel itself still needs a live CUDA run (tests/test_cuda_v030.py).
"""
from __future__ import annotations

import copy
import io
import pickle
from contextlib import nullcontext

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from hsk import engine  # noqa: E402
from hsk.ml import torch as mt  # noqa: E402
from hsk.ml.torch import TorchSparseStackActivationSketch as Sketch  # noqa: E402
from hsk.ml.torch import rbf_kernel_matmul  # noqa: E402


# ---------------------------------------------------------------------------
# Row 4: one global hash per token
# ---------------------------------------------------------------------------
def _sk(d=16, s=256, **kw):
    return Sketch(d, sketch_size=s, zeta=4, seed=9, device="cpu", **kw)


def _tokens(n=96, d=16, seed=0):
    return torch.randn(n, d, dtype=torch.float64, generator=torch.Generator().manual_seed(seed))


@pytest.mark.parametrize("split", [1, 7, 32, 95])
def test_row4_hashes_do_not_depend_on_the_batch_split(split):
    X = _tokens()
    one, parts = _sk(), _sk()
    one.update(X)
    for r0 in range(0, 96, split):
        parts.update(X[r0:r0 + split])
    torch.testing.assert_close(parts.sketch, one.sketch, rtol=0, atol=1e-12)
    assert parts.n_tokens == one.n_tokens == 96


def test_row4_hashes_are_splitmix64_and_match_numpy():
    sk = _sk()
    ids = np.array([0, 1, 2, 12345, 2**31, 2**40 + 7, 2**62], dtype=np.int64)
    golden = np.uint64(0x9E3779B97F4A7C15)
    for t in range(4):
        with np.errstate(over="ignore"):
            row_seed = engine._splitmix64(np.uint64(9) ^ (np.uint64(t + 1) * np.uint64(0xBF58476D1CE4E5B9)))
            h = engine._splitmix64(row_seed ^ (ids.astype(np.uint64) * golden))
            bucket = ((h >> np.uint64(32)) * np.uint64(64)) >> np.uint64(32)
        sign = 1.0 - 2.0 * (h & np.uint64(1)).astype(np.float64)
        for i, tok in enumerate(ids):
            b, sg = sk._batch_hashes(1, int(tok), t)
            assert int(b[0]) == int(bucket[i]) + 64 * t
            assert float(sg[0]) == sign[i]


def test_row4_buckets_and_signs_are_balanced():
    sk = _sk(s=256)
    for t in range(4):
        b, sg = sk._batch_hashes(64000, 0, t)
        counts = torch.bincount(b - 64 * t, minlength=64).double()
        assert int(b.min()) >= 64 * t and int(b.max()) < 64 * (t + 1)
        assert float(((counts - 1000) ** 2 / 1000).sum()) < 120      # chi-square, 63 dof
        assert abs(float(sg.mean())) < 0.02


def test_row4_merge_of_disjoint_workers_equals_one_pass():
    X = _tokens()
    one, a, b = _sk(), _sk(), _sk()
    one.update(X)
    a.update(X[:40])
    b.update(X[40:], token_offset=40)
    a.merge(b)
    torch.testing.assert_close(a.sketch, one.sketch, rtol=0, atol=1e-12)
    assert a.n_tokens == 96
    a.update(X)                                       # default offset continues past both workers
    one.update(X)
    torch.testing.assert_close(a.sketch, one.sketch, rtol=0, atol=1e-12)


def test_row4_overlapping_merge_is_rejected_atomically():
    X = _tokens()
    a, b = _sk(), _sk()
    a.update(X[:48])
    b.update(X[48:])                                  # both start at token 0
    keep, ver = a.sketch.clone(), a._version
    with pytest.raises(ValueError, match="overlap"):
        a.merge(b)
    assert torch.equal(a.sketch, keep) and a._version == ver and a.n_tokens == 48


def test_row4_unlearn_needs_an_offset_and_restores_the_right_batch():
    X = _tokens()
    sk, ref = _sk(), _sk()
    sk.update(X[:40])
    sk.update(X[40:])
    keep = sk.sketch.clone()
    with pytest.raises(TypeError):
        sk.unlearn(X[40:])
    with pytest.raises((TypeError, ValueError)):
        sk.unlearn(X[40:], token_offset=None)
    assert torch.equal(sk.sketch, keep) and sk.n_tokens == 96
    sk.unlearn(X[40:], token_offset=40)
    ref.update(X[:40])
    torch.testing.assert_close(sk.sketch, ref.sketch, rtol=0, atol=1e-12)
    assert sk.n_tokens == 40


def test_row4_unlearn_rejects_tokens_that_are_not_live():
    X = _tokens()
    sk = _sk()
    sk.update(X[:40])
    keep = sk.sketch.clone()
    for off in (40, 20, 1000):
        with pytest.raises(ValueError, match="live"):
            sk.unlearn(X[:30], token_offset=off)
    sk.unlearn(X[:40], token_offset=0)
    with pytest.raises(ValueError, match="live"):
        sk.unlearn(X[:40], token_offset=0)            # a second deletion would go negative
    assert sk.n_tokens == 0
    assert not torch.equal(sk.sketch, keep)


def test_row4_cursor_never_reuses_explicit_or_unlearned_offsets():
    X = _tokens()
    sk = _sk()
    sk.update(X[:10], token_offset=50)
    assert sk.n_tokens == 10
    sk.update(X[10:20])                               # must land at 60, not 0
    sk.unlearn(X[10:20], token_offset=60)
    sk.update(X[20:30])                               # must land at 70, not 60
    ref = _sk()
    ref.update(X[:10], token_offset=50)
    ref.update(X[20:30], token_offset=70)
    torch.testing.assert_close(sk.sketch, ref.sketch, rtol=0, atol=1e-12)


def test_row4_adding_a_live_token_twice_is_rejected():
    X = _tokens()
    sk = _sk()
    sk.update(X[:40])
    keep = sk.sketch.clone()
    with pytest.raises(ValueError, match="overlap"):
        sk.update(X[:10], token_offset=35)
    assert torch.equal(sk.sketch, keep) and sk.n_tokens == 40


def test_row4_scaled_tokens_are_only_removed_with_their_own_scale():
    X = _tokens()
    sk = _sk()
    sk.update(X[:40], scale=2.0)
    keep = sk.sketch.clone()
    with pytest.raises(ValueError, match="live"):
        sk.unlearn(X[:40], token_offset=0)            # would leave weight 1 behind
    with pytest.raises(ValueError, match="live"):
        sk.update(X[:40], scale=-3.0, token_offset=0)
    with pytest.raises(ValueError, match="token_offset"):
        sk.update(X[:40], scale=-2.0)                 # v0.3.0 subtracted unrelated hashes
    assert torch.equal(sk.sketch, keep) and sk.n_tokens == 40
    sk.update(X[:10], scale=-0.5, token_offset=0)     # reweighting stays linear
    assert sk.n_tokens == 40
    sk.update(X[:10], scale=-1.5, token_offset=0)
    sk.update(X[10:40], scale=-2.0, token_offset=10)
    assert sk.n_tokens == 0
    torch.testing.assert_close(sk.sketch, torch.zeros_like(sk.sketch), rtol=0, atol=1e-12)


@pytest.mark.parametrize("bad", [-1, 2**63 - 10])
def test_row4_token_ids_outside_int64_are_rejected(bad):
    sk = _sk()
    with pytest.raises(ValueError, match="token IDs"):
        sk.update(_tokens(20), token_offset=bad)
    assert not sk.sketch.any() and sk.n_tokens == 0


def test_row4_state_dict_loads_with_weights_only():
    sk = _sk()
    sk.update(_tokens(30))
    sk.unlearn(_tokens(30)[5:9], token_offset=5)
    buf = io.BytesIO()
    torch.save(sk.state_dict(), buf)
    buf.seek(0)
    other = _sk()
    other.load_state_dict(torch.load(buf, weights_only=True))
    assert torch.equal(other.sketch, sk.sketch) and other.n_tokens == sk.n_tokens == 26
    with pytest.raises(ValueError, match="live"):
        other.unlearn(_tokens(30)[5:9], token_offset=5)


def test_row4_state_is_versioned():
    X = _tokens()
    sk = _sk()
    sk.update(X[:40])
    state = sk.state_dict()
    assert state["hash_version"] == Sketch.HASH_VERSION == 2
    other = _sk()
    other.load_state_dict(copy.deepcopy(state))
    for clone in (other, pickle.loads(pickle.dumps(sk)), copy.deepcopy(sk)):
        assert torch.equal(clone.sketch, sk.sketch)
        assert clone.n_tokens == 40
        clone.update(X[40:])
        one = _sk()
        one.update(X)
        torch.testing.assert_close(clone.sketch, one.sketch, rtol=0, atol=1e-12)
        with pytest.raises(ValueError, match="overlap"):
            clone.merge(sk)

    fresh = _sk()
    for bad in ({k: v for k, v in state.items() if k != "hash_version"}, {**state, "hash_version": 1}):
        with pytest.raises(ValueError, match="v0.3.0"):
            fresh.load_state_dict(bad)
    with pytest.raises(ValueError, match="parameters"):
        Sketch(16, sketch_size=256, zeta=4, seed=10, device="cpu").load_state_dict(state)
    assert not fresh.sketch.any()

    legacy = Sketch.__new__(Sketch)                   # what unpickling a v0.3.0 object does
    old = {k: v for k, v in sk.__dict__.items() if k not in ("_live", "_hash_version")}
    with pytest.raises(ValueError, match="v0.3.0"):
        legacy.__setstate__(old)


# ---------------------------------------------------------------------------
# Rows 6-8: the CUDA autograd wrapper, driven by a CPU stand-in kernel
# ---------------------------------------------------------------------------
class _FakeCuda:
    """Same signatures and semantics as hsk_cuda.kernel_matmul / rbf_vjp, computed on the CPU."""

    def __init__(self, error=None):
        self.gammas, self.error = [], error

    def kernel_matmul(self, xa, omega, xb, kernel, gamma, k_tile, return_device, compute_dtype):
        if self.error is not None:
            raise self.error
        self.gammas.append(("fwd", gamma))
        xb = xa if xb is None else xb
        return torch.exp(-gamma * torch.cdist(xa, xb) ** 2) @ omega

    def rbf_vjp(self, xa, omega, h, xb, gamma, k_tile, compute_dtype, return_device):
        self.gammas.append(("bwd", gamma))
        self_kernel = xb is None
        a = xa.clone().requires_grad_()
        b = a if self_kernel else xb.clone().requires_grad_()
        om = omega.clone().requires_grad_()
        g = torch.tensor(gamma, dtype=xa.dtype, requires_grad=True)
        with torch.enable_grad():
            d2 = (a[:, None] - b[None]).pow(2).sum(-1)
            out = ((torch.exp(-g * d2) @ om) * h).sum()
        leaves = (a, om, g) if self_kernel else (a, om, g, b)
        grads = torch.autograd.grad(out, leaves)
        return grads[0], None if self_kernel else grads[3], grads[1], float(grads[2])


@pytest.fixture
def fake_cuda(monkeypatch):
    fake = _FakeCuda()
    monkeypatch.setattr(engine, "_get_cuda_module", lambda: fake)
    monkeypatch.setattr(mt, "_from_device_tensor", lambda v: v)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())      # the tensors are on the CPU
    return fake


def _apply(X, Om, gamma, Xb=None):
    return mt.RBFKernelMatmul.apply(X, Om, X if Xb is None else Xb, gamma, Xb is None, 1024)


def _problem():
    X = _tokens(12, 3, 1).requires_grad_()
    Om = _tokens(12, 2, 2).requires_grad_()
    return X, Om


def test_row6_backward_uses_the_gamma_seen_by_forward(fake_cuda):
    X, Om = _problem()
    gamma = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)
    want = torch.autograd.grad(_apply(X, Om, gamma).sum(), (X, Om, gamma))
    out = _apply(X, Om, gamma).sum()
    with torch.no_grad():
        gamma.fill_(3.0)                              # e.g. an optimizer step before backward
    got = torch.autograd.grad(out, (X, Om, gamma))
    for a, b in zip(got, want):
        torch.testing.assert_close(a, b)
    assert {g for _, g in fake_cuda.gammas} == {0.3}


def test_row6_gamma_gradient_keeps_dtype_and_shape(fake_cuda):
    X, Om = _problem()
    gamma = torch.tensor(0.3, dtype=torch.float32, requires_grad=True)
    g, = torch.autograd.grad(_apply(X, Om, gamma).sum(), gamma)
    assert g.dtype == torch.float32 and g.shape == gamma.shape


def test_row7_double_backward_raises_even_when_mixed_with_other_terms(fake_cuda):
    X, Om = _problem()
    gamma = torch.tensor(0.3, dtype=torch.float64)
    loss = _apply(X, Om, gamma).sum() + (X ** 3).sum()
    with pytest.raises(RuntimeError, match="double backward"):
        torch.autograd.grad(loss, X, create_graph=True)


def test_row7_first_order_gradients_still_work(fake_cuda):
    X, Om = _problem()
    gamma = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)
    for xb in (None, _tokens(12, 3, 5).requires_grad_()):
        leaves = [X, Om, gamma] + ([] if xb is None else [xb])
        got = torch.autograd.grad(_apply(X, Om, gamma, xb).square().sum(), leaves)
        ref = torch.autograd.grad(
            mt._rbf_matmul_torch(X, Om, X if xb is None else xb, gamma).square().sum(), leaves)
        for a, b in zip(got, ref):
            torch.testing.assert_close(a, b)


class _CudaLike(torch.Tensor):
    """A CPU tensor that claims to live on the GPU, so the public wrapper takes the CUDA branch."""

    is_cuda = True


def _public_cuda_call(**kw):
    X, Om = (t.detach().as_subclass(_CudaLike) for t in _problem())
    assert X.is_cuda
    return rbf_kernel_matmul(X, Om, gamma=0.3, **kw)


def test_row8_kernel_errors_propagate(fake_cuda, monkeypatch):
    dense = []
    real = mt._rbf_matmul_torch
    monkeypatch.setattr(mt, "_rbf_matmul_torch", lambda *a, **k: (dense.append(1), real(*a, **k))[1])
    fake_cuda.error = RuntimeError("CUDA error: out of memory")
    with pytest.raises(RuntimeError, match="out of memory"):
        _public_cuda_call()
    assert not dense, "an out-of-memory kernel fell back to the dense m x n x d path"


def test_row8_missing_extension_still_falls_back(monkeypatch):
    def absent():
        raise RuntimeError("the CUDA extension `hsk_cuda` is not installed")

    monkeypatch.setattr(engine, "_get_cuda_module", absent)
    X, Om = (t.detach() for t in _problem())
    torch.testing.assert_close(torch.Tensor(_public_cuda_call()).double(),
                               mt._rbf_matmul_torch(X, Om, X, torch.tensor(0.3, dtype=torch.float64)))


@pytest.mark.parametrize("k_tile", [1, 5, 1024])
def test_row8_torch_fallback_is_tiled(k_tile, monkeypatch):
    X, Z, Om = _tokens(23, 4, 1), _tokens(17, 4, 2), _tokens(17, 3, 3)
    biggest = [0]
    real_exp = torch.exp

    def spy(t):
        biggest[0] = max(biggest[0], t.numel())
        return real_exp(t)

    want = real_exp(-0.3 * torch.cdist(X, Z) ** 2) @ Om
    monkeypatch.setattr(torch, "exp", spy)
    got = rbf_kernel_matmul(X, Om, Z, gamma=0.3, k_tile=k_tile)
    torch.testing.assert_close(got, want, rtol=1e-12, atol=1e-12)
    assert 0 < biggest[0] <= min(k_tile, 23) * min(k_tile, 17)


@pytest.mark.parametrize("k_tile", [3, 1024])
@pytest.mark.parametrize("self_kernel", [True, False])
def test_row8_tiled_fallback_passes_gradcheck(k_tile, self_kernel):
    X = _tokens(7, 2, 1).requires_grad_()
    Z = None if self_kernel else _tokens(5, 2, 2).requires_grad_()
    Om = _tokens(7 if self_kernel else 5, 2, 3).requires_grad_()
    gamma = torch.tensor(0.4, dtype=torch.float64, requires_grad=True)
    leaves = (X, Om, gamma) if self_kernel else (X, Om, gamma, Z)

    def fn(x, om, g, z=None):
        return rbf_kernel_matmul(x, om, z, gamma=g, k_tile=k_tile)

    assert torch.autograd.gradcheck(fn, leaves)
    assert torch.autograd.gradgradcheck(fn, leaves)   # the pure-Torch path does support this


@pytest.mark.parametrize("mode", ["float32", "float16", "bfloat16", "autocast", "mixed"])
def test_row8_tiled_fallback_is_as_accurate_as_direct_differences(mode):
    """The inner-product form must not lose accuracy for data far from the origin or in low precision."""
    X, Z, Om = _tokens(40, 5, 1).float() + 300.0, _tokens(30, 5, 2).float() + 300.0, _tokens(30, 2, 3).float()
    tol = 1e-5
    if mode in ("float16", "bfloat16"):
        X, Z, Om, tol = (*(t.to(getattr(torch, mode)) for t in (X - 300.0, Z - 300.0, Om)), 0.05)
    elif mode == "mixed":
        Z, Om = Z.double(), Om.double()
    d2 = ((X[:, None].double() - Z[None].double()) ** 2).sum(-1)
    want = torch.exp(-0.3 * d2) @ Om.double()
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=mode == "autocast"):
        got = rbf_kernel_matmul(X, Om, Z, gamma=0.3, k_tile=16)
    if mode == "autocast":
        tol = 0.05                                    # K @ Omega itself follows the caller's autocast
    else:
        assert got.dtype == Om.dtype
    assert float((got.double() - want).abs().max()) <= tol * float(want.abs().max())


def test_row8_invalid_tile_is_rejected():
    with pytest.raises(ValueError, match="k_tile"):
        rbf_kernel_matmul(_tokens(4, 2), _tokens(4, 1), k_tile=0)
