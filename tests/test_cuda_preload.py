"""Task 2 regression: engine._get_cuda_module() pip CUDA-12 preload helper on CUDA-13 hosts."""
from __future__ import annotations

import os
import types

import pytest

import hsk.engine as engine


def test_preload_scans_site_packages_and_dlopens(tmp_path, monkeypatch):
    """_preload_pip_cuda12_libs scans nvidia/**/lib/<soname> and dlopens each via RTLD_GLOBAL."""
    # Lay out a fake pip NVIDIA tree: <site>/nvidia/<pkg>/lib/<soname>
    site_dir = tmp_path / "site-packages"
    created = []
    for pkg, soname in [
        ("cuda_runtime", "libcudart.so.12"),
        ("cublas", "libcublas.so.12"),
        ("cublas", "libcublasLt.so.12"),
        ("cusolver", "libcusolver.so.11"),
    ]:
        libdir = site_dir / "nvidia" / pkg / "lib"
        libdir.mkdir(parents=True, exist_ok=True)
        p = libdir / soname
        p.write_bytes(b"\x00")
        created.append(str(p))

    import site as _site

    monkeypatch.setattr(_site, "getsitepackages", lambda: [str(site_dir)], raising=False)
    monkeypatch.setattr(_site, "getusersitepackages", lambda: str(tmp_path / "user-site"), raising=False)

    loaded_paths = []

    class _FakeCDLL:
        def __init__(self, path, mode=0):
            loaded_paths.append((path, mode))

    import ctypes as _ctypes

    monkeypatch.setattr(_ctypes, "CDLL", _FakeCDLL)

    engine._preload_pip_cuda12_libs()

    # Every soname we planted should have been dlopened with RTLD_GLOBAL.
    opened = {os.path.basename(p) for (p, _m) in loaded_paths}
    assert {"libcudart.so.12", "libcublas.so.12", "libcublasLt.so.12", "libcusolver.so.11"} <= opened
    for _p, mode in loaded_paths:
        assert mode == _ctypes.RTLD_GLOBAL


def test_preload_never_raises_on_broken_site(monkeypatch):
    """A broken site module / ctypes error must be swallowed (never masks the RuntimeError)."""
    import site as _site

    def _boom():
        raise RuntimeError("no site")

    monkeypatch.setattr(_site, "getsitepackages", _boom, raising=False)
    monkeypatch.setattr(_site, "getusersitepackages", _boom, raising=False)
    # Should return cleanly even though everything throws.
    engine._preload_pip_cuda12_libs()


def test_get_cuda_module_retries_after_preload(monkeypatch):
    """On Linux, a failing hsk_cuda import triggers the preload helper, then a successful retry."""
    monkeypatch.setattr(engine.sys, "platform", "linux")
    monkeypatch.setattr(engine, "_cuda12_preload_done", False, raising=False)

    state = {"preloaded": False, "preload_calls": 0}
    fake_mod = types.ModuleType("hsk_cuda")

    def _fake_preload():
        state["preload_calls"] += 1
        state["preloaded"] = True

    monkeypatch.setattr(engine, "_preload_pip_cuda12_libs", _fake_preload)

    import builtins

    real_import = builtins.__import__

    def _is_hsk_cuda(name, kwargs):
        return (
            name == "hsk_cuda"
            or name.endswith(".hsk_cuda")
            or (name == "hsk" and "hsk_cuda" in (kwargs.get("fromlist") or ()))
        )

    def _fake_import(name, *args, **kwargs):
        if _is_hsk_cuda(name, kwargs):
            # Fail every hsk_cuda import until the preload helper has run, then succeed.
            if not state["preloaded"]:
                raise ImportError("libcudart.so.12: cannot open shared object file")
            if name == "hsk":
                mod = types.ModuleType("hsk")
                mod.hsk_cuda = fake_mod
                return mod
            return fake_mod
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _fake_import)

    mod = engine._get_cuda_module()
    assert mod is fake_mod
    assert state["preload_calls"] == 1  # preload invoked exactly once before the retry


def test_get_cuda_module_raises_runtimeerror_when_preload_fails(monkeypatch):
    """If hsk_cuda still can't import after preload, the original RuntimeError is raised."""
    monkeypatch.setattr(engine.sys, "platform", "linux")
    monkeypatch.setattr(engine, "_cuda12_preload_done", False, raising=False)
    monkeypatch.setattr(engine, "_preload_pip_cuda12_libs", lambda: None)

    import builtins

    real_import = builtins.__import__

    def _always_fail(name, *args, **kwargs):
        if name == "hsk_cuda" or name.endswith(".hsk_cuda") or (
            name == "hsk" and kwargs.get("fromlist") == ("hsk_cuda",)
        ):
            raise ImportError("libcudart.so.12: cannot open shared object file")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _always_fail)

    with pytest.raises(RuntimeError, match="hsk_cuda` is not installed"):
        engine._get_cuda_module()
