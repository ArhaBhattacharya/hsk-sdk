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
)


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
    assert len(items) == 40
    assert items[0].shape == (6,)
    assert items[0].dtype == torch.float32

    loader = DataLoader(ds, batch_size=10)
    batches = list(loader)
    assert len(batches) == 4
    stacked = torch.cat(batches, dim=0).numpy()

    X_full = sp.vstack([X1, X2]).toarray()
    expected = (X_full - mean[None, :]) @ V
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
