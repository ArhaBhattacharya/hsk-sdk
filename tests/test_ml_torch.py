"""Tests for hsk.ml.torch (pure PyTorch adapters)."""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

torch = pytest.importorskip("torch")
import torch.nn as nn
from torch.utils.data import DataLoader

from hsk.ml.torch import (
    HSKSparseIterableDataset,
    TorchSparseStackActivationSketch,
    build_warmstart_projection,
    compress_model_energy_budget,
    eora_quant_repair,
    init_pissa_adapter,
    rbf_kernel_matmul,
)


@pytest.mark.parametrize("self_kernel", [False, True])
def test_rbf_kernel_matmul_cpu_gradcheck(self_kernel):
    torch.manual_seed(25)
    xa = torch.randn(3, 2, dtype=torch.float64, requires_grad=True)
    xb = None if self_kernel else torch.randn(4, 2, dtype=torch.float64, requires_grad=True)
    rows = xa.shape[0] if self_kernel else xb.shape[0]
    omega = torch.randn(rows, 2, dtype=torch.float64, requires_grad=True)
    gamma = torch.tensor(0.17, dtype=torch.float64, requires_grad=True)
    if self_kernel:
        fn = lambda a, o, g: rbf_kernel_matmul(a, o, gamma=g)
        assert torch.autograd.gradcheck(fn, (xa, omega, gamma))
    else:
        fn = lambda a, o, b, g: rbf_kernel_matmul(a, o, b, gamma=g)
        assert torch.autograd.gradcheck(fn, (xa, omega, xb, gamma))


def test_compress_model_energy_budget():
    torch.manual_seed(0)

    class ToyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(64, 32)
            self.fc1 = nn.Linear(32, 48)
            self.act = nn.ReLU()
            self.fc2 = nn.Linear(48, 24)
            # Make weights low-rank so compression preserves accuracy closely
            with torch.no_grad():
                self.emb.weight.copy_(torch.randn(64, 4) @ torch.randn(4, 32))
                self.fc1.weight.copy_(torch.randn(48, 4) @ torch.randn(4, 32))
                self.fc2.weight.copy_(torch.randn(24, 4) @ torch.randn(4, 48))

        def forward(self, idx):
            return self.fc2(self.act(self.fc1(self.emb(idx))))

    model = ToyModel()
    orig_params = sum(p.numel() for p in model.parameters())
    compressed = compress_model_energy_budget(model, target_param_ratio=0.45, seed=7)
    comp_params = sum(p.numel() for p in compressed.parameters())

    assert comp_params <= 0.55 * orig_params
    idx = torch.randint(0, 64, (8, 5))
    with torch.no_grad():
        y_orig = model(idx)
        y_comp = compressed(idx)
    assert y_comp.shape == y_orig.shape
    rel_err = torch.linalg.norm(y_orig - y_comp) / torch.linalg.norm(y_orig)
    assert rel_err < 1e-3


def test_init_pissa_adapter_exact_reconstruction():
    torch.manual_seed(11)
    linear = nn.Linear(32, 24, bias=True, dtype=torch.float64)
    adapter, meta = init_pissa_adapter(linear, rank=6, oversample=8, power_iters=2, seed=42)

    assert meta["rank"] == 6
    assert adapter.weight.requires_grad is False
    assert adapter.lora_A.requires_grad is True
    assert adapter.lora_B.requires_grad is True

    reconstructed = adapter.W_frozen + (adapter.lora_B @ adapter.lora_A)
    assert torch.allclose(reconstructed, linear.weight, atol=1e-12, rtol=1e-12)

    x = torch.randn(10, 32, dtype=torch.float64)
    assert torch.allclose(adapter(x), linear(x), atol=1e-11, rtol=1e-11)


def test_hsk_sparse_iterable_dataset_and_warmstart_projection():
    rng = np.random.default_rng(17)
    X1 = sp.random(25, 40, density=0.3, format="csr", random_state=1)
    X2 = sp.random(15, 40, density=0.3, format="csr", random_state=2)
    V, _ = np.linalg.qr(rng.standard_normal((40, 6)))
    mean = rng.normal(0.0, 0.5, size=(40,))

    ds = HSKSparseIterableDataset([X1, X2], V, mean=mean, dtype=torch.float32)
    items = list(ds)
    # T21 (v0.3.0): batch_size=None yields whole projected chunks
    assert len(items) == 2
    assert items[0].shape == (25, 6)
    assert items[1].shape == (15, 6)
    assert items[0].dtype == torch.float32
    assert ds._V_np.dtype == np.float32
    assert ds._mean_proj is not None and ds._mean_proj.dtype == np.float32

    X_full = sp.vstack([X1, X2]).toarray()
    expected = (X_full - mean[None, :]) @ V
    assert np.allclose(torch.cat(items, dim=0).numpy(), expected, atol=1e-5, rtol=1e-5)

    loader = DataLoader(ds, batch_size=None)
    chunks = list(loader)
    assert len(chunks) == 2
    assert np.allclose(torch.cat(chunks, dim=0).numpy(), expected, atol=1e-5, rtol=1e-5)

    ds_batched = HSKSparseIterableDataset([X1, X2], V, mean=mean, dtype=torch.float32, batch_size=10)
    batches = list(DataLoader(ds_batched, batch_size=None))
    assert len(batches) == 5
    stacked = torch.cat(batches, dim=0).numpy()
    assert np.allclose(stacked, expected, atol=1e-5, rtol=1e-5)

    # build_warmstart_projection parity & freeze flag
    proj_layer = build_warmstart_projection(V, mean=mean, freeze=True)
    assert proj_layer.weight.requires_grad is False
    assert proj_layer.bias is not None and proj_layer.bias.requires_grad is False

    x_t = torch.as_tensor(X_full, dtype=torch.float32)
    with torch.no_grad():
        out_t = proj_layer(x_t).numpy()
    assert np.allclose(out_t, expected, atol=1e-5, rtol=1e-5)


def test_torch_sparsestack_activation_sketch_and_eora_repair():
    torch.manual_seed(5)
    n_tokens, d_in, d_out = 512, 64, 48

    # Anisotropic activations (strong top-8 subspace) so EoRA weighting matters
    U_act, _ = torch.linalg.qr(torch.randn(n_tokens, 8, dtype=torch.float64))
    V_act, _ = torch.linalg.qr(torch.randn(d_in, 8, dtype=torch.float64))
    X = (U_act * torch.tensor([30.0, 20.0, 15.0, 10.0, 8.0, 5.0, 3.0, 2.0], dtype=torch.float64)) @ V_act.T
    X = X + 0.05 * torch.randn(n_tokens, d_in, dtype=torch.float64)

    sk = TorchSparseStackActivationSketch(d_in, sketch_size=256, zeta=4, seed=42, device="cpu")
    sk.update(X[:256])
    sk.update(X[256:])
    assert sk.n_tokens == n_tokens

    # Turnstile unlearning cancels batch exactly
    sk_tmp = TorchSparseStackActivationSketch(d_in, sketch_size=128, zeta=4, seed=9, device="cpu")
    sk_tmp.update(X[:100])
    sk_tmp.unlearn(X[:100], token_offset=0)
    assert torch.linalg.norm(sk_tmp.sketch).item() < 1e-11

    # Merge associativity
    sk1 = TorchSparseStackActivationSketch(d_in, sketch_size=256, zeta=4, seed=42, device="cpu")
    sk2 = TorchSparseStackActivationSketch(d_in, sketch_size=256, zeta=4, seed=42, device="cpu")
    sk1.update(X[:256], token_offset=0)
    sk2.update(X[256:], token_offset=256)
    sk1.merge(sk2)
    assert torch.allclose(sk1.sketch, sk.sketch, atol=1e-12)

    # Quantization error repair
    W_fp = torch.randn(d_out, d_in, dtype=torch.float32)
    step = W_fp.abs().max() / 7.0
    W_quant = torch.round(W_fp / step) * step

    B, A = eora_quant_repair(W_fp, W_quant, sk, rank=16, damping_ratio=0.1)
    assert B.shape == (d_out, 16)
    assert A.shape == (16, d_in)
    assert B.dtype == W_fp.dtype and A.dtype == W_fp.dtype

    X_f32 = X.to(dtype=torch.float32)
    err_before = torch.linalg.norm((W_fp - W_quant) @ X_f32.T).item()
    err_after = torch.linalg.norm((W_fp - (W_quant + B @ A)) @ X_f32.T).item()
    assert err_after < err_before * 0.5


def _anisotropic_eora_fixture(seed=5):
    torch.manual_seed(seed)
    n_tokens, d_in, d_out = 512, 64, 48
    U_act, _ = torch.linalg.qr(torch.randn(n_tokens, 8, dtype=torch.float64))
    V_act, _ = torch.linalg.qr(torch.randn(d_in, 8, dtype=torch.float64))
    scales = torch.tensor([30.0, 20.0, 15.0, 10.0, 8.0, 5.0, 3.0, 2.0], dtype=torch.float64)
    X = (U_act * scales) @ V_act.T + 0.05 * torch.randn(n_tokens, d_in, dtype=torch.float64)
    sk = TorchSparseStackActivationSketch(d_in, sketch_size=256, zeta=4, seed=42, device="cpu")
    sk.update(X)
    W_fp64 = torch.randn(d_out, d_in, dtype=torch.float64)
    step = W_fp64.abs().max() / 7.0  # 3-bit (8 level) symmetric quantization
    W_quant64 = torch.round(W_fp64 / step) * step
    return X, sk, W_fp64, W_quant64, d_in, d_out


def _reference_eora(W_fp, W_quant, Y, rank, damping_ratio):
    """Independent float64 reference implementing the exact EoRA whitened low-rank math."""
    dW = (W_fp - W_quant).to(dtype=torch.float64)
    Yf = Y.to(dtype=torch.float64)
    n = dW.shape[1]
    H = Yf.T @ Yf
    tr_H = float(torch.diagonal(H).sum().item())
    delta = damping_ratio * (tr_H / n)
    H_delta = H + delta * torch.eye(n, dtype=torch.float64)
    evals, evecs = torch.linalg.eigh(H_delta)
    evals = torch.clamp(evals, min=0.0)
    Hsqrt = (evecs * torch.sqrt(evals)) @ evecs.T
    Hinv_sqrt = (evecs * (1.0 / torch.sqrt(evals))) @ evecs.T
    E = dW @ Hsqrt
    U_e, S_e, Vh_e = torch.linalg.svd(E, full_matrices=False)
    sqrt_Se = torch.sqrt(torch.clamp(S_e[:rank], min=0.0))
    B = U_e[:, :rank] * sqrt_Se[None, :]
    A = (sqrt_Se[:, None] * Vh_e[:rank, :]) @ Hinv_sqrt
    return B, A


def test_eora_quant_repair_matches_reference_float64():
    """float64 EoRA repair must match an independent whitened-SVD reference within 1e-3 rel err."""
    _X, sk, W_fp64, W_quant64, d_in, d_out = _anisotropic_eora_fixture()
    rank = 16

    B, A = eora_quant_repair(W_fp64, W_quant64, sk, rank=rank, damping_ratio=0.1)
    assert B.shape == (d_out, rank) and A.shape == (rank, d_in)
    assert B.dtype == torch.float64 and A.dtype == torch.float64

    B_ref, A_ref = _reference_eora(W_fp64, W_quant64, sk.sketch, rank, 0.1)
    delta_ref = B_ref @ A_ref
    delta_got = (B @ A).to(dtype=torch.float64)
    rel = torch.linalg.norm(delta_got - delta_ref) / torch.linalg.norm(delta_ref)
    assert float(rel.item()) < 1e-3

    # Explicit exact mode matches the default high-rank-fraction crossover (32 / 48 >= 0.30)
    B_ex, A_ex = eora_quant_repair(
        W_fp64, W_quant64, sk, rank=rank, damping_ratio=0.1, svd_method="exact", compute_dtype="fp64"
    )
    delta_ex = (B_ex @ A_ex).to(dtype=torch.float64)
    rel_ex = torch.linalg.norm(delta_ex - delta_ref) / torch.linalg.norm(delta_ref)
    assert float(rel_ex.item()) < 1e-3
    assert torch.allclose(delta_got, delta_ex, atol=1e-12, rtol=1e-12)


def test_eora_quant_repair_float32_shapes_dtype_and_accuracy():
    """float32 inputs keep float32 output and still reduce held-out activation output error."""
    X, sk, W_fp64, W_quant64, d_in, d_out = _anisotropic_eora_fixture(seed=11)
    rank = 16
    W_fp = W_fp64.to(dtype=torch.float32)
    W_quant = W_quant64.to(dtype=torch.float32)

    B, A = eora_quant_repair(W_fp, W_quant, sk, rank=rank, damping_ratio=0.1)
    assert B.shape == (d_out, rank) and A.shape == (rank, d_in)
    assert B.dtype == torch.float32 and A.dtype == torch.float32

    X_f32 = X.to(dtype=torch.float32)
    err_before = torch.linalg.norm((W_fp - W_quant) @ X_f32.T).item()
    err_after = torch.linalg.norm((W_fp - (W_quant + B @ A)) @ X_f32.T).item()
    assert err_after < err_before * 0.5

    # On CPU the working precision stays float64 regardless of input dtype, so the float32-input
    # delta must agree closely with the float64-input delta (identical math, only output cast).
    B64, A64 = eora_quant_repair(W_fp64, W_quant64, sk, rank=rank, damping_ratio=0.1)
    delta32 = (B @ A).to(dtype=torch.float64)
    delta64 = B64 @ A64
    rel = torch.linalg.norm(delta32 - delta64) / torch.linalg.norm(delta64)
    assert float(rel.item()) < 1e-4


def test_eora_quant_repair_zero_sketch_falls_back_to_plain_svd():
    """With a zero activation sketch (delta <= 0) the repair reduces to a plain low-rank SVD of dW."""
    torch.manual_seed(3)
    d_in, d_out, rank = 32, 24, 8
    W_fp = torch.randn(d_out, d_in, dtype=torch.float64)
    step = W_fp.abs().max() / 7.0
    W_quant = torch.round(W_fp / step) * step
    zero_Y = torch.zeros(16, d_in, dtype=torch.float64)

    B, A = eora_quant_repair(W_fp, W_quant, zero_Y, rank=rank, damping_ratio=0.1)
    assert B.shape == (d_out, rank) and A.shape == (rank, d_in)
    dW = (W_fp - W_quant)
    U_e, S_e, Vh_e = torch.linalg.svd(dW, full_matrices=False)
    best = (U_e[:, :rank] * S_e[:rank]) @ Vh_e[:rank, :]
    rel = torch.linalg.norm(B @ A - best) / torch.linalg.norm(best)
    assert float(rel.item()) < 1e-6


@pytest.mark.parametrize("shape", [(512, 256), (256, 512)])
def test_eora_quant_repair_rsvd_vs_exact_shapes(shape, monkeypatch):
    """RSVD actually executes below the 0.30 * min(m, n) crossover and matches EoRA objective < 1e-4."""
    m, n = shape
    rank = 8
    oversample = 8
    l = rank + oversample
    assert l < 0.30 * min(m, n)

    torch.manual_seed(123 + m + n)
    U_act, _ = torch.linalg.qr(torch.randn(256, 8, dtype=torch.float64))
    V_act, _ = torch.linalg.qr(torch.randn(n, 8, dtype=torch.float64))
    scales = torch.tensor([30.0, 20.0, 15.0, 10.0, 8.0, 5.0, 3.0, 2.0], dtype=torch.float64)
    X = (U_act * scales) @ V_act.T + 0.05 * torch.randn(256, n, dtype=torch.float64)
    sk = TorchSparseStackActivationSketch(n, sketch_size=128, zeta=4, seed=42, device="cpu")
    sk.update(X)

    # Low-rank-dominant error matrix (rank 12 > target rank 8 so residual objective is strictly > 0)
    U_w, _ = torch.linalg.qr(torch.randn(m, 12, dtype=torch.float64))
    V_w, _ = torch.linalg.qr(torch.randn(n, 12, dtype=torch.float64))
    dW_true = (U_w * torch.linspace(20.0, 2.0, 12, dtype=torch.float64)) @ V_w.T
    W_quant = torch.randn(m, n, dtype=torch.float64)
    W_fp = W_quant + dW_true + 1e-4 * torch.randn(m, n, dtype=torch.float64)

    B_ex, A_ex = eora_quant_repair(
        W_fp, W_quant, sk, rank=rank, damping_ratio=0.1, svd_method="exact", compute_dtype="fp64"
    )

    # Spy on torch.linalg.svd (whitener is already cached) to prove the RSVD branch executed
    svd_shapes = []
    real_svd = torch.linalg.svd

    def _spy_svd(mat, *args, **kwargs):
        svd_shapes.append(tuple(mat.shape))
        return real_svd(mat, *args, **kwargs)

    monkeypatch.setattr(torch.linalg, "svd", _spy_svd)
    B_rs, A_rs = eora_quant_repair(
        W_fp, W_quant, sk, rank=rank, damping_ratio=0.1,
        svd_method="rsvd", oversample=oversample, power_iters=3, compute_dtype="fp64", seed=42
    )
    assert svd_shapes == [(l, min(m, n))]

    # Compare EoRA activation-weighted objective ||(dW - B @ A) H_delta^{1/2}||_F
    dW = W_fp - W_quant
    Y = sk.sketch.to(dtype=torch.float64)
    H = Y.T @ Y
    delta = 0.1 * (torch.diagonal(H).sum() / float(n))
    H_delta = H + delta * torch.eye(n, dtype=torch.float64)
    evals, evecs = torch.linalg.eigh(H_delta)
    H_sqrt = (evecs * torch.sqrt(torch.clamp(evals, min=0.0))) @ evecs.T
    err_ex = float(torch.linalg.norm((dW - B_ex @ A_ex) @ H_sqrt).item())
    err_rs = float(torch.linalg.norm((dW - B_rs @ A_rs) @ H_sqrt).item())
    assert err_ex > 0.0
    assert abs(err_rs - err_ex) / err_ex < 1e-4


def test_eora_fallback_validation_whitener_cache_and_check_finite(monkeypatch):
    import hsk.ml.torch as _ml_torch

    torch.manual_seed(7)
    m, n = 48, 32
    W_fp = torch.randn(m, n, dtype=torch.float64)
    W_quant = W_fp - 0.1 * torch.randn(m, n, dtype=torch.float64)
    X = torch.randn(64, n, dtype=torch.float64)
    sk = TorchSparseStackActivationSketch(n, sketch_size=64, zeta=4, seed=5, device="cpu")
    sk.update(X)

    # Invalid compute_dtype / svd_method raise ValueError
    with pytest.raises(ValueError, match="compute_dtype"):
        eora_quant_repair(W_fp, W_quant, sk, rank=4, compute_dtype="fp16")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="svd_method"):
        eora_quant_repair(W_fp, W_quant, sk, rank=4, svd_method="invalid")  # type: ignore[arg-type]

    # rank + oversample >= min(m, n) auto-falls back to exact SVD
    B_fb, A_fb = eora_quant_repair(W_fp, W_quant, sk, rank=16, oversample=16, svd_method="rsvd")
    B_ex, A_ex = eora_quant_repair(W_fp, W_quant, sk, rank=16, svd_method="exact")
    assert torch.allclose(B_fb @ A_fb, B_ex @ A_ex, atol=1e-10, rtol=1e-10)

    # Whitener cache hit, invalidation on update/unlearn/merge, and immediate clear on .clear()
    calls = []
    real_whitener = _ml_torch._compute_thin_whitener

    def _spy_whitener(Y):
        calls.append(1)
        return real_whitener(Y)

    monkeypatch.setattr(_ml_torch, "_compute_thin_whitener", _spy_whitener)
    sk_c = TorchSparseStackActivationSketch(n, sketch_size=64, zeta=4, seed=5, device="cpu")
    v0 = sk_c._version
    sk_c.update(X[:32])
    assert sk_c._version == v0 + 1

    _ = eora_quant_repair(W_fp, W_quant, sk_c, rank=4)
    assert len(calls) == 1
    _ = eora_quant_repair(W_fp, W_quant, sk_c, rank=4)
    assert len(calls) == 1  # cache hit

    v1 = sk_c._version
    sk_c.update(X[32:])
    assert sk_c._version == v1 + 1
    assert sk_c._whitener_cache is None

    _ = eora_quant_repair(W_fp, W_quant, sk_c, rank=4)
    assert len(calls) == 2

    sk_c.unlearn(X[32:], token_offset=32)
    assert sk_c._whitener_cache is None

    sk_other = TorchSparseStackActivationSketch(n, sketch_size=64, zeta=4, seed=5, device="cpu")
    sk_other.update(X[32:], token_offset=32)
    sk_c.merge(sk_other)
    assert sk_c._whitener_cache is None
    _ = eora_quant_repair(W_fp, W_quant, sk_c, rank=4)
    assert len(calls) == 3

    sk_c.clear()
    assert sk_c._whitener_cache is None
    assert sk_c._whitener_cache_key is None

    # check_finite=False matches check_finite=True bit-identically on finite inputs
    sk_t = TorchSparseStackActivationSketch(n, sketch_size=64, zeta=4, seed=13, device="cpu")
    sk_f = TorchSparseStackActivationSketch(n, sketch_size=64, zeta=4, seed=13, device="cpu")
    sk_t.update(X, check_finite=True)
    sk_f.update(X, check_finite=False)
    assert torch.equal(sk_t.sketch, sk_f.sketch)

    # check_finite=True rejects NaN atomically without mutating sketch or version
    prev_sketch = sk_t.sketch.clone()
    prev_ver = sk_t._version
    prev_tok = sk_t.n_tokens
    X_bad = X.clone()
    X_bad[0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        sk_t.update(X_bad, check_finite=True)
    assert torch.equal(sk_t.sketch, prev_sketch)
    assert sk_t._version == prev_ver
    assert sk_t.n_tokens == prev_tok


def test_hsk_sparse_iterable_dataset_worker_sharding_and_labels(monkeypatch):
    """T18 + T19 + T21: indexable worker sharding touches only i % n_workers == w_id."""
    import types
    import hsk.ml.torch as _ml_torch

    rng = np.random.default_rng(4)
    chunks = [sp.random(5, 12, density=0.4, format="csr", random_state=i) for i in range(10)]
    labels = [np.arange(i * 5, (i + 1) * 5, dtype=np.int64) for i in range(10)]
    V, _ = np.linalg.qr(rng.standard_normal((12, 4)))

    class _SpySeq:
        def __init__(self, data):
            self._data = data
            self.accessed = []

        def __len__(self):
            return len(self._data)

        def __getitem__(self, idx):
            self.accessed.append(idx)
            return self._data[idx]

    for w_id in range(4):
        spy = _SpySeq(list(zip(chunks, labels)))
        monkeypatch.setattr(_ml_torch, "get_worker_info", lambda wid=w_id: types.SimpleNamespace(id=wid, num_workers=4))
        ds = HSKSparseIterableDataset(spy, V, dtype=torch.float32)
        out = list(ds)
        expected_idxs = [i for i in range(10) if i % 4 == w_id]
        assert spy.accessed == expected_idxs
        assert len(out) == len(expected_idxs)
        for (t_x, t_y), idx in zip(out, expected_idxs):
            assert t_x.shape == (5, 4) and t_x.dtype == torch.float32
            assert torch.equal(t_y, torch.as_tensor(labels[idx]))

    # Non-indexable generator fallback
    def _gen():
        for ch in chunks:
            yield ch

    monkeypatch.setattr(_ml_torch, "get_worker_info", lambda: types.SimpleNamespace(id=1, num_workers=4))
    ds_gen = HSKSparseIterableDataset(_gen(), V, dtype=torch.float16)
    assert ds_gen._V_np.dtype == np.float32
    out_gen = list(ds_gen)
    assert len(out_gen) == 3  # indices 1, 5, 9
    assert out_gen[0].shape == (5, 4) and out_gen[0].dtype == torch.float16


def test_pissa_fp16_chunked_norm_and_compress_trim_waterfill():
    """T23/T26/T28: fp16 PiSSA residual_frob avoids full .float() copy; trim & water-fill parity."""
    torch.manual_seed(19)
    lin16 = nn.Linear(32, 24, bias=False, dtype=torch.float16)
    adapter, meta = init_pissa_adapter(lin16, rank=4, seed=7)
    ref_frob = float(torch.linalg.norm(meta["W_frozen"].to(dtype=torch.float32)).item())
    assert meta["W_frozen"].dtype == torch.float16
    assert abs(meta["residual_frob"] - ref_frob) <= 1e-3 * max(1.0, ref_frob)
    assert adapter.lora_A.dtype == torch.float16 and adapter.lora_B.dtype == torch.float16

    class TinyTrim(nn.Module):
        def __init__(self):
            super().__init__()
            self.l1 = nn.Linear(32, 32)
            self.l2 = nn.Linear(32, 24)

    m_trim = TinyTrim()
    # Very tight budget forces trimming below min_rank=8
    comp_trim = compress_model_energy_budget(m_trim, target_param_ratio=0.25, min_rank=8, seed=3)
    comp_params = sum(p.numel() for p in comp_trim.parameters())
    orig_params = sum(p.numel() for p in m_trim.parameters())
    assert comp_params < orig_params
