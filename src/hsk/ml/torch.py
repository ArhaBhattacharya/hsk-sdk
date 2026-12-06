"""Pure-PyTorch adapters (model compression, PiSSA, warmstart datasets, SparseStack activation sketch, EoRA)."""
from __future__ import annotations

import copy
import math
from contextlib import nullcontext
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import IterableDataset, get_worker_info

__all__ = [
    "compress_model_energy_budget",
    "init_pissa_adapter",
    "HSKSparseIterableDataset",
    "build_warmstart_projection",
    "TorchSparseStackActivationSketch",
    "eora_quant_repair",
]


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

    used_params = sum(c["rank"] * c["cost_per_rank"] for c in candidates)
    # If even min_rank exceeds budget, trim highest-cost lowest-energy ranks down to 1
    while used_params > budget:
        reducible = [c for c in candidates if c["rank"] > 1]
        if not reducible:
            break
        best = min(
            reducible,
            key=lambda c: float(c["S"][c["rank"] - 1].item() ** 2) / c["cost_per_rank"],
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
                s_val = float(c["S"][r].item()) if r < c["S"].shape[0] else 0.0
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
        U_r = c["U"][:, :r]
        S_r = c["S"][:r]
        V_r = c["V"][:, :r]
        sqrt_S = torch.sqrt(torch.clamp(S_r, min=0.0))

        if isinstance(mod, nn.Linear):
            first = nn.Linear(n, r, bias=False, device=device, dtype=dtype)
            second = nn.Linear(r, m, bias=(mod.bias is not None), device=device, dtype=dtype)
            with torch.no_grad():
                first.weight.copy_((V_r * sqrt_S[None, :]).T.to(dtype=dtype, device=device))
                second.weight.copy_((U_r * sqrt_S[None, :]).to(dtype=dtype, device=device))
                if mod.bias is not None and second.bias is not None:
                    second.bias.copy_(mod.bias.detach())
            replacement = nn.Sequential(first, second)
        elif isinstance(mod, nn.Embedding):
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
                emb.weight.copy_((U_r * S_r[None, :]).to(dtype=dtype, device=device))
                proj.weight.copy_(V_r.to(dtype=dtype, device=device))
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
    sqrt_S = torch.sqrt(torch.clamp(S, min=0.0))
    B_0 = (U * sqrt_S[None, :]).to(dtype=W.dtype, device=W.device)
    A_0 = (sqrt_S[:, None] * V.T).to(dtype=W.dtype, device=W.device)
    W_frozen = (W - (B_0 @ A_0)).to(dtype=W.dtype, device=W.device)

    adapter = _PiSSALinear(W_frozen, A_0, B_0, bias=linear_layer.bias)
    meta = {
        "rank": r,
        "singular_values": S.to(dtype=W.dtype, device=W.device),
        "A_0": A_0,
        "B_0": B_0,
        "W_frozen": W_frozen,
        "residual_frob": float(torch.linalg.norm(W_frozen.float()).item()),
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
        self._V_np = np.ascontiguousarray(V_np, dtype=np.float64)

        if mean is not None:
            m_np = mean.detach().cpu().numpy() if isinstance(mean, torch.Tensor) else np.asarray(mean)
            m_np = np.asarray(m_np, dtype=np.float64).ravel()
            if m_np.shape[0] != self._V_np.shape[0]:
                raise ValueError("mean length must match V_proj.shape[0]")
            self._mean_proj = m_np @ self._V_np
        else:
            self._mean_proj = None

    def __iter__(self):
        worker = get_worker_info()
        w_id = worker.id if worker is not None else 0
        n_workers = worker.num_workers if worker is not None else 1

        for idx, item in enumerate(self.csr_stream):
            if n_workers > 1 and (idx % n_workers) != w_id:
                continue
            if isinstance(item, tuple) and len(item) == 2:
                blk, y = item
            else:
                blk, y = item, None
            if getattr(blk, "format", None) != "csr" and hasattr(blk, "tocsr"):
                blk = blk.tocsr()
            proj = np.asarray(blk @ self._V_np, dtype=np.float64)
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
                for i in range(t_proj.shape[0]):
                    if t_y is None:
                        yield t_proj[i]
                    else:
                        yield t_proj[i], t_y[i]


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


class TorchSparseStackActivationSketch:
    """Pure-PyTorch SparseStack activation sketch via index_add_ with autocast disabled."""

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
        self.n_tokens: int = 0
        self._token_cursor: int = 0
        self._inv_sqrt_zeta = 1.0 / math.sqrt(self.zeta)

        self._block_sizes: list[int] = []
        self._block_offsets: list[int] = []
        off = 0
        for t in range(self.zeta):
            bt = (self.sketch_size // self.zeta) + (1 if t < (self.sketch_size % self.zeta) else 0)
            self._block_sizes.append(bt)
            self._block_offsets.append(off)
            off += bt

    def _batch_hashes(
        self, n_rows: int, token_offset: int, t: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        gen = torch.Generator(device=self.device)
        batch_seed = (self.seed ^ ((token_offset + 1) * 0x9E3779B97F4A7C15) ^ (t * 0xBF58476D1CE4E5B9)) & 0x7FFFFFFFFFFFFFFF
        gen.manual_seed(batch_seed)
        bt = self._block_sizes[t]
        off = self._block_offsets[t]
        buckets = torch.randint(0, bt, (n_rows,), generator=gen, device=self.device, dtype=torch.int64) + off
        signs_bit = torch.randint(0, 2, (n_rows,), generator=gen, device=self.device, dtype=torch.int64)
        signs = (signs_bit.to(dtype=self.dtype) * 2.0) - 1.0
        return buckets, signs

    def update(self, x: torch.Tensor, scale: float = 1.0, *, token_offset: int | None = None) -> None:
        s = float(scale)
        if not math.isfinite(s):
            raise ValueError("scale must be finite")
        if x.ndim < 2 or x.shape[-1] != self.in_features:
            raise ValueError(f"Expected activation tensor with last dim {self.in_features}")
        x_2d = x.reshape(-1, self.in_features)
        n_rows = int(x_2d.shape[0])
        if n_rows == 0:
            return
        if not torch.isfinite(x_2d).all():
            raise ValueError("Activation tensor contains non-finite values")
        if s == 0.0:
            return

        tok_off = self._token_cursor if token_offset is None else int(token_offset)
        autocast_dev = self.device.type if self.device.type in ("cuda", "cpu") else "cpu"
        if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
            ctx = torch.amp.autocast(autocast_dev, enabled=False)
        elif hasattr(torch, "autocast"):
            ctx = torch.autocast(device_type=autocast_dev, enabled=False)
        else:
            ctx = nullcontext()
        with ctx:
            x_acc = x_2d.detach().to(device=self.device, dtype=self.dtype)
            coeff = s * self._inv_sqrt_zeta
            for t in range(self.zeta):
                buckets, signs = self._batch_hashes(n_rows, tok_off, t)
                self.sketch.index_add_(0, buckets, x_acc * (signs[:, None] * coeff))

        if token_offset is None and s > 0.0:
            self._token_cursor += n_rows
            self.n_tokens += n_rows

    def unlearn(self, x: torch.Tensor, *, token_offset: int = 0) -> None:
        self.update(x, scale=-1.0, token_offset=token_offset)
        n_rows = int(x.reshape(-1, self.in_features).shape[0])
        self.n_tokens = max(0, self.n_tokens - n_rows)

    def merge(self, other: "TorchSparseStackActivationSketch") -> "TorchSparseStackActivationSketch":
        if not isinstance(other, TorchSparseStackActivationSketch):
            raise TypeError("other must be a TorchSparseStackActivationSketch")
        if (self.in_features, self.sketch_size, self.zeta, self.seed) != (
            other.in_features,
            other.sketch_size,
            other.zeta,
            other.seed,
        ):
            raise ValueError("Incompatible activation sketch parameters")
        self.sketch += other.sketch.to(device=self.device, dtype=self.dtype)
        self.n_tokens += other.n_tokens
        return self

    def clear(self) -> None:
        self.sketch.zero_()
        self.n_tokens = 0
        self._token_cursor = 0

    def gram(self) -> torch.Tensor:
        return self.sketch.T @ self.sketch


def eora_quant_repair(
    W_fp: torch.Tensor,
    W_quant: torch.Tensor,
    act_sketch: TorchSparseStackActivationSketch | torch.Tensor,
    rank: int = 64,
    damping_ratio: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """EoRA quantization error repair via QR thin SVD + trace-proportional ridge delta = damping_ratio * tr(H_tilde)/n."""
    if W_fp.shape != W_quant.shape or W_fp.ndim != 2:
        raise ValueError("W_fp and W_quant must be 2-D tensors of identical shape")
    m, n = int(W_fp.shape[0]), int(W_fp.shape[1])
    r = int(rank)
    if r < 1 or r > min(m, n):
        raise ValueError(f"rank must be in [1, {min(m, n)}], got {r}")
    damp = float(damping_ratio)
    if not math.isfinite(damp) or damp < 0.0:
        raise ValueError("damping_ratio must be finite and >= 0")

    Y_raw = act_sketch.sketch if isinstance(act_sketch, TorchSparseStackActivationSketch) else act_sketch
    if Y_raw.ndim != 2 or Y_raw.shape[1] != n:
        raise ValueError(f"act_sketch must have shape (s, {n})")

    out_dtype = W_fp.dtype
    out_device = W_fp.device

    # Working precision for the dense decompositions. On NVIDIA Turing (T4, sm_75) FP64 LAPACK
    # (QR/SVD) runs at ~1/32 of FP32 throughput, so forcing float64 for a 4096x4096 layer makes
    # the GPU solve dominate end-to-end time (~80s). When BOTH the weight delta and the activation
    # sketch are already float32 we keep the CUDA decompositions in float32 (preserving the exact
    # same ridge / damping_ratio math), which recovers full FP32 GPU throughput. On CPU we keep
    # float64 for accuracy; on MPS (no float64) we fall back to float32.
    if out_device.type == "mps":
        work_dtype = torch.float32
    elif out_device.type == "cuda" and W_fp.dtype == torch.float32 and Y_raw.dtype == torch.float32:
        work_dtype = torch.float32
    else:
        work_dtype = torch.float64

    dW = W_fp.detach().to(dtype=work_dtype) - W_quant.detach().to(device=out_device, dtype=work_dtype)
    Y = Y_raw.detach().to(device=out_device, dtype=work_dtype)
    s = int(Y.shape[0])

    tr_H = float((Y * Y).sum().item())
    delta = damp * (tr_H / float(n))

    if tr_H <= 0.0 or delta <= 0.0:
        U_e, S_e, Vh_e = torch.linalg.svd(dW, full_matrices=False)
        sqrt_S = torch.sqrt(torch.clamp(S_e[:r], min=0.0))
        B = (U_e[:, :r] * sqrt_S[None, :]).to(dtype=out_dtype, device=out_device)
        A = (sqrt_S[:, None] * Vh_e[:r, :]).to(dtype=out_dtype, device=out_device)
        return B, A

    # Thin SVD of Y without forming n x n H_tilde = Y^T Y
    if s >= n:
        _, R_y = torch.linalg.qr(Y, mode="reduced")  # n x n
        _, S_y, Vh_y = torch.linalg.svd(R_y, full_matrices=False)
        V_y = Vh_y.T  # n x n
    else:
        Q_y, R_y = torch.linalg.qr(Y.T, mode="reduced")  # Q_y: n x s, R_y: s x s
        # Note Y^T = Q_y R_y => Y = R_y^T Q_y^T; SVD(R_y^T) = U_r diag(S_y) Vh_ry => V_y = Q_y Vh_ry^T
        _, S_y, Vh_ry = torch.linalg.svd(R_y.T, full_matrices=False)
        V_y = Q_y @ Vh_ry.T  # n x s

    sqrt_delta = math.sqrt(delta)
    inv_sqrt_delta = 1.0 / sqrt_delta
    eig_sqrt = torch.sqrt(S_y * S_y + delta)
    inv_eig_sqrt = 1.0 / eig_sqrt

    # dW @ H_delta^{1/2} = sqrt_delta * dW + (dW @ V_y) @ diag(eig_sqrt - sqrt_delta) @ V_y^T
    w_proj = dW @ V_y
    E_tilde = sqrt_delta * dW + (w_proj * (eig_sqrt - sqrt_delta)[None, :]) @ V_y.T

    U_e, S_e, Vh_e = torch.linalg.svd(E_tilde, full_matrices=False)
    sqrt_Se = torch.sqrt(torch.clamp(S_e[:r], min=0.0))

    B = U_e[:, :r] * sqrt_Se[None, :]
    Vh_r = Vh_e[:r, :]  # r x n
    # Vh_r @ H_delta^{-1/2} = inv_sqrt_delta * Vh_r + (Vh_r @ V_y) @ diag(inv_eig_sqrt - inv_sqrt_delta) @ V_y^T
    v_proj = Vh_r @ V_y
    A_right = inv_sqrt_delta * Vh_r + (v_proj * (inv_eig_sqrt - inv_sqrt_delta)[None, :]) @ V_y.T
    A = sqrt_Se[:, None] * A_right

    return B.to(dtype=out_dtype, device=out_device), A.to(dtype=out_dtype, device=out_device)
