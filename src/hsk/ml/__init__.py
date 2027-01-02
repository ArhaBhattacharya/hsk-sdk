"""Optional ML ecosystem adapters & connectors for hsk (lazy-loaded)."""
from __future__ import annotations

import importlib
from typing import Any

_SUBMODULES = ("sklearn", "torch", "connectors")

_EXPORTS: dict[str, tuple[str, str]] = {
    # sklearn
    "HSKTruncatedSVD": ("sklearn", "HSKTruncatedSVD"),
    "HSKPCA": ("sklearn", "HSKPCA"),
    "hsk_preconditioner": ("sklearn", "hsk_preconditioner"),
    "HSKDriftDetector": ("sklearn", "HSKDriftDetector"),
    # torch
    "compress_model_energy_budget": ("torch", "compress_model_energy_budget"),
    "init_pissa_adapter": ("torch", "init_pissa_adapter"),
    "HSKSparseIterableDataset": ("torch", "HSKSparseIterableDataset"),
    "build_warmstart_projection": ("torch", "build_warmstart_projection"),
    "TorchSparseStackActivationSketch": ("torch", "TorchSparseStackActivationSketch"),
    "eora_quant_repair": ("torch", "eora_quant_repair"),
    "rbf_kernel_matmul": ("torch", "rbf_kernel_matmul"),
    "rbf_kernel_solve": ("torch", "rbf_kernel_solve"),
    "spd_solve": ("torch", "spd_solve"),
    "SpdSolveError": ("torch", "SpdSolveError"),
    "SpdSolveInfo": ("torch", "SpdSolveInfo"),
    # connectors
    "hydrate_from_duckdb": ("connectors", "hydrate_from_duckdb"),
    "update_from_arrow": ("connectors", "update_from_arrow"),
}

__all__ = [*_SUBMODULES, *_EXPORTS.keys()]


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        mod = importlib.import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    if name in _EXPORTS:
        submod_name, attr_name = _EXPORTS[name]
        mod = importlib.import_module(f".{submod_name}", __name__)
        val = getattr(mod, attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))
