# Installation

Install the **`hsk`** Python SDK (`v0.3.1`, Python `>= 3.11`) or standalone **DuckDB `2.0.x` LTS** extension for streaming matrix sketching and certified randomized SVD.

> [!NOTE]
> The distribution name for `pip` is **`hsk-sdk`**, while the Python import name is **`hsk`**. Prebuilt wheel users do **not** need Eigen or a C++ compiler installed.

---

## Quick Start: Python SDK

### 1. Install `hsk-sdk`

Install from PyPI (CPython **3.11–3.15** on Windows `x64`, Linux `x86_64` & `aarch64`, and macOS Apple Silicon `arm64`):

```bash
python -m pip install hsk-sdk
```

Optional framework integrations (`hsk.ml`) keep core dependencies strictly `numpy>=1.23` and `scipy>=1.9`:

```bash
python -m pip install "hsk-sdk[sklearn]"   # scikit-learn>=1.2 adapters
python -m pip install "hsk-sdk[torch]"     # torch>=2.1 compression / PiSSA / EoRA helpers
python -m pip install "hsk-sdk[arrow]"     # pyarrow>=14.0 zero-copy RecordBatch ingestion
python -m pip install "hsk-sdk[ml]"        # all optional ML & Arrow adapters
```

### Linux CUDA Wheels (Optional GPU Acceleration)

Windows x64 SIMD wheels use `clang-cl`. Experimental Windows ARM64 wheels are built separately and excluded from PyPI uploads. Portable DuckDB extensions use static `manylinux_2_28` builds.

Prebuilt Linux GPU wheels (`hsk_cuda` alongside `hsk_native`) target **`manylinux_2_34_x86_64`** (`x86_64` Linux, `glibc >= 2.34`), CPython **`cp311`–`cp315`** (GIL-enabled), and CUDA architectures **`sm_75` (T4)**, **`sm_80` (A100)**, **`sm_86` (A10G / RTX 30xx)**, and **`sm_89` (L4 / RTX 40xx)**.

> [!IMPORTANT]
> Prebuilt Linux CUDA wheels are hosted on the **[v0.3.1 GitHub Release](https://github.com/ArhaBhattacharya/hsk-sdk/releases/tag/v0.3.1)**, **not on PyPI**. Running `pip install hsk-sdk` from PyPI installs the CPU-only wheel.

#### Google Colab / Kaggle (GPU runtime)

Select a GPU runtime first (e.g., T4, L4, or A100), then install the wheel matching your CPython version (`cp311`–`cp315`):

```python
import sys

tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
assert tag in {"cp311", "cp312", "cp313", "cp314", "cp315"}, f"Unsupported Python: {sys.version}"
wheel_url = (
    f"https://github.com/ArhaBhattacharya/hsk-sdk/releases/download/v0.3.1/"
    f"hsk_sdk-0.3.1-{tag}-{tag}-manylinux_2_34_x86_64.whl"
)

%pip install {wheel_url}
# If the CPU wheel (hsk-sdk==0.3.1) from PyPI was already installed, use --force-reinstall:
# %pip install --force-reinstall --no-deps {wheel_url}
```

*(Using `--force-reinstall --no-deps` replaces `hsk-sdk` without reinstalling preinstalled `numpy`/`scipy` in Colab or Kaggle; omit `--no-deps` in a fresh environment without `numpy>=1.23` and `scipy>=1.9`.)*

#### Plain Linux (`x86_64`, glibc ≥ 2.34)

```bash
# Example for Python 3.12 (replace both cp312 tags with cp311–cp315 to match your interpreter)
python -m pip install https://github.com/ArhaBhattacharya/hsk-sdk/releases/download/v0.3.1/hsk_sdk-0.3.1-cp312-cp312-manylinux_2_34_x86_64.whl

# If the CPU wheel (hsk-sdk==0.3.1) from PyPI was already installed:
python -m pip install --force-reinstall --no-deps https://github.com/ArhaBhattacharya/hsk-sdk/releases/download/v0.3.1/hsk_sdk-0.3.1-cp312-cp312-manylinux_2_34_x86_64.whl
```

#### CUDA 12 vs. CUDA 13 runtime requirements

The `hsk_cuda` wheel uses CUDA 12 shared-library ABI names. On CUDA 12 hosts, system CUDA 12 libraries on the loader path are sufficient. On CUDA 13 hosts without CUDA 12 libraries, install the CUDA 12 PyPI runtime packages `nvidia-cuda-runtime-cu12`, `nvidia-cublas-cu12`, `nvidia-cusparse-cu12`, and `nvidia-cusolver-cu12` for the `hsk_cuda` wheel, which links `libcusparse.so.12` directly. `nvidia-cusolver-cu12` already pulls in `nvidia-cusparse-cu12`, so naming it only matters when dependencies are skipped (`--no-deps`). CUDA 13 PyTorch environments use the un-suffixed PyPI packages `nvidia-cuda-runtime`, `nvidia-cublas`, `nvidia-cusparse`, and `nvidia-cusolver`.

Do not load a `cu12` `hsk_cuda` wheel and `cu13` PyTorch in the same process. `hsk.ml.torch` runs cleanly with the Linux CPU wheel under `cu13` PyTorch when CUDA acceleration from `hsk_cuda` is not needed.

On Linux, the first `device="cuda"` call lazily scans installed NVIDIA package library directories, loads the required runtime libraries globally, and retries the CUDA extension import. This preload does not run on `import hsk` alone. Make a `device="cuda"` call before importing `from hsk import hsk_cuda` directly on hosts that use pip CUDA runtime packages.

#### Verify & Run on GPU

`hsk` does not define a separate public `CUDA` availability flag (`hsk.BACKEND` only reports `"native"` vs `"numpy"` for the CPU core). Passing `device="cuda"` loads `hsk.hsk_cuda` (raising `RuntimeError` if unavailable); once loaded, `from hsk import hsk_cuda` also exposes `hsk_cuda.device_count()`:

```python
import numpy as np
import hsk

rng = np.random.default_rng(0)
A = rng.standard_normal((2000, 20)) @ rng.standard_normal((20, 1500))  # exact rank 20

# 1) Certified Block Krylov SVD on GPU -> CertifiedSVDResult(U, S, V, certified_err)
#    First device="cuda" call loads hsk.hsk_cuda (and preloads pip CUDA 12 libs on CUDA 13 hosts).
U, S, V, bound = hsk.rsvd_certified(A, 20, device="cuda")
print("Version:", hsk.__version__, "| CPU Backend:", hsk.BACKEND)
print("Krylov GPU rel error:", np.linalg.norm(A - (U * S) @ V.T) / np.linalg.norm(A), "| Bound:", bound)

# 2) StreamingSketch on GPU -> SketchSVDResult(U, S, V) with .diagnostics
sk = hsk.StreamingSketch(2000, 1500, rank=20, seed=42, device="cuda")
sk.update_dense(A)
U_sk, S_sk, V_sk = sk.finalize(20)
print("Streaming GPU rel error:", np.linalg.norm(A - (U_sk * S_sk) @ V_sk.T) / np.linalg.norm(A))

# 3) Optional: inspect visible CUDA devices after hsk.hsk_cuda is loaded
from hsk import hsk_cuda
print("CUDA devices:", hsk_cuda.device_count())
```

See **[Core API Reference](api_core.md)** (`StreamingSketch`, `RollingFactorStream`, `rsvd_certified`, `adaptive_rsvd`) and **[Implicit Kernel Nyström & PCG API Reference](api_nystrom.md)** (`implicit_nystrom_fit`, `nystrom_pcg_solve`, `nystrom_pcg_solve_batched`, `implicit_kernel_matmul`, `implicit_kernel_predict`) for full `device="cuda"` options and return types.

- **DuckDB compatibility:** DuckDB `2.0.1` extensions are identical for CPU and CUDA users (both exchange the unified `HSK2` wire format with read-only `HSK1` compatibility).
- **Building CUDA from source:** Pass `-DHSK_BUILD_CUDA=ON` (and `CMAKE_CUDA_ARCHITECTURES="75;80;86;89"`):
  ```bash
  CMAKE_ARGS="-DHSK_BUILD_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75;80;86;89 -DHSK_EIGEN_INCLUDE_DIR=/path/to/eigen" python -m pip install .
  ```

> [!TIP]
> **Using Jupyter, Google Colab, or multiple Python environments?** Always invoke `python -m pip` with your target interpreter—or use `%pip install ...` inside a notebook—so `pip` installs into the active environment.

<details>
<summary><strong>Wheel filename reference, GitHub Release URLs &amp; offline installation</strong></summary>

#### Supported wheel tags (`v0.3.1`)
Prebuilt wheels follow the format `hsk_sdk-0.3.1-<py>-<py>-<platform>.whl`:

| System | Platform tag | Supported Python tags (GIL-enabled) |
|---|---|---|
| Windows (64-bit x64, clang-cl SIMD wheel builds) | `win_amd64` | `cp311`, `cp312`, `cp313`, `cp314`, `cp315` |
| Windows (ARM64, experimental, separate wheels excluded from PyPI uploads) | `win_arm64` | `cp311`, `cp312`, `cp313`, `cp314`, `cp315` *(experimental)* |
| Linux (`x86_64`, glibc ≥ 2.28) | `manylinux_2_28_x86_64` | `cp311`, `cp312`, `cp313`, `cp314`, `cp315` |
| Linux CUDA (`x86_64`, glibc ≥ 2.34) | `manylinux_2_34_x86_64` | `cp311`, `cp312`, `cp313`, `cp314`, `cp315` |
| Linux (`aarch64`, glibc ≥ 2.28) | `manylinux_2_28_aarch64` | `cp311`, `cp312`, `cp313`, `cp314`, `cp315` |
| macOS (Apple Silicon, 11+) | `macosx_11_0_arm64` | `cp311`, `cp312`, `cp313`, `cp314`, `cp315` |

*Notes:*
- *Python 3.9 and 3.10 are retired in `v0.3.0` (`requires-python = ">=3.11"`).*
- *Free-threaded CPython builds (`cp314t`, `cp315t`) are intentionally skipped because `hsk_native` is explicitly GIL-requiring (`StreamingSketch` is not thread-safe for concurrent mutation).*
- *CPU wheels are hosted on PyPI; Linux CUDA wheels (`manylinux_2_34_x86_64`) are hosted on the [v0.3.1 GitHub Release](https://github.com/ArhaBhattacharya/hsk-sdk/releases/tag/v0.3.1).*
- *On Alpine/`musl` Linux, Intel Macs, or PyPy, [build from source](#build-python-sdk-from-source).*

#### Installing from a GitHub Release or local wheelhouse
If installing a Linux CUDA wheel directly from the [v0.3.1 GitHub Release](https://github.com/ArhaBhattacharya/hsk-sdk/releases/tag/v0.3.1) or a CPU wheel from a local download (examples for Python 3.12):

```bash
# Linux CUDA (x86_64, glibc >= 2.34) — hosted on the v0.3.1 GitHub Release
python -m pip install https://github.com/ArhaBhattacharya/hsk-sdk/releases/download/v0.3.1/hsk_sdk-0.3.1-cp312-cp312-manylinux_2_34_x86_64.whl

# Local CPU wheel download example (Windows x64 — CPU wheels are hosted on PyPI)
python -m pip install ./hsk_sdk-0.3.1-cp312-cp312-win_amd64.whl
```

To let `pip` pick the matching wheel from a local directory (ensure `numpy>=1.23` and `scipy>=1.9` are already installed or present in `./wheelhouse`):
```bash
python -m pip install --no-index --find-links ./wheelhouse hsk-sdk
```
*(Avoid passing shell globs like `hsk_sdk-*.whl` to `pip install`, as your shell will expand all files and attempt to install incompatible wheels.)*

#### Verify download checksums (optional)
Compare your downloaded file against the SHA-256 digest listed on the Release page:
```bash
sha256sum <file>                       # Linux
shasum -a 256 <file>                   # macOS
```
```powershell
Get-FileHash <file> -Algorithm SHA256  # Windows
```
</details>

### 2. Verify the installation

Confirm that the compiled C++ backend loaded (rather than the pure-Python fallback) and run a quick certified Block Krylov SVD check:

```python
import numpy as np
import hsk

print("Version:", hsk.__version__, "| Backend:", hsk.BACKEND)  # Must print: 0.3.1 | native

rng = np.random.default_rng(0)
A = rng.standard_normal((2000, 20)) @ rng.standard_normal((20, 1500))  # exact rank 20
U, S, V, bound = hsk.rsvd_certified(A, 20)
print("Relative error:", np.linalg.norm(A - (U * S) @ V.T) / np.linalg.norm(A))
# Expected: Backend: native | Relative error: ~3e-15
```

If `hsk.BACKEND` prints `numpy`, the native module failed to import—see [Troubleshooting](#troubleshooting).

---

## DuckDB Extension (`2.0.x` LTS)

> [!IMPORTANT]
> **DuckDB `2.0.x` LTS Stable C Extension API v1 (`C_STRUCT`, `v1.2.0`):** Starting in `v0.3.0`, `hsk.duckdb_extension` is compiled against DuckDB's ABI-stable C Extension API v1 (`C_STRUCT` with C API floor `v1.2.0`, CI-verified against **`duckdb==2.0.1`**). Unlike `v0.1.1` (which pinned to DuckDB `v1.1.2`'s internal C++ ABI), the `C_STRUCT` binary loads across DuckDB releases supporting Stable C API `v1.2.0+` (`2.0.x` LTS).

### 1. Download and rename

Standalone extension binaries are attached to the [v0.3.1 GitHub Release](https://github.com/ArhaBhattacharya/hsk-sdk/releases/tag/v0.3.1). Because DuckDB derives the C API entrypoint symbol (`hsk_init_c_api`) from the **filename**, the downloaded asset **must be renamed to `hsk.duckdb_extension`**:

```powershell
# Windows (64-bit x64 -> windows_amd64)
Invoke-WebRequest -Uri "https://github.com/ArhaBhattacharya/hsk-sdk/releases/download/v0.3.1/hsk-Windows.duckdb_extension" -OutFile hsk.duckdb_extension
```

```bash
# Linux (x86_64 -> linux_amd64)
curl -fL "https://github.com/ArhaBhattacharya/hsk-sdk/releases/download/v0.3.1/hsk-Linux.duckdb_extension" -o hsk.duckdb_extension

# Linux (ARM64 -> linux_arm64)
curl -fL "https://github.com/ArhaBhattacharya/hsk-sdk/releases/download/v0.3.1/hsk-Linux-arm64.duckdb_extension" -o hsk.duckdb_extension

# macOS (Apple Silicon -> osx_arm64)
curl -fL "https://github.com/ArhaBhattacharya/hsk-sdk/releases/download/v0.3.1/hsk-macOS.duckdb_extension" -o hsk.duckdb_extension
```

### 2. Load and verify

Because GitHub Release binaries are unsigned, enable unsigned extensions when connecting:

**From Python (`python -m pip install "duckdb==2.0.1"`):**
```python
import duckdb

con = duckdb.connect(config={"allow_unsigned_extensions": "true"})
con.execute("LOAD 'C:/path/to/hsk.duckdb_extension'")

con.execute("""
    CREATE TABLE e AS
    SELECT
        (i % 1000)::BIGINT AS r,
        ((i * 7) % 500)::BIGINT AS c,
        (i % 13)::DOUBLE AS v,
        (i % 4)::INTEGER AS part
    FROM range(100000) t(i);
""")

# 1) 7-arg default hsk_sketch_agg (oversample=10, core_factor=4.0, c_factor=8.0)
blob7 = con.execute(
    "SELECT hsk_sketch_agg(r, c, v, 1000, 500, 5, 42::UBIGINT) FROM e;"
).fetchone()[0]
print("7-arg blob bytes:", len(blob7))

# 2) 10-arg custom hyperparameter hsk_sketch_agg (oversample=16, core_factor=4.0, c_factor=16.0)
blob10 = con.execute(
    "SELECT hsk_sketch_agg(r, c, v, 1000, 500, 5, 42::UBIGINT, 16, 4.0, 16.0) FROM e;"
).fetchone()[0]
print("10-arg blob bytes:", len(blob10))

# 3) Partition merge via hsk_sketch_merge_agg (aggregate) or hsk_sketch_merge (2-arg scalar)
merged = con.execute("""
    WITH shards AS (
        SELECT part, hsk_sketch_agg(r, c, v, 1000, 500, 5, 42::UBIGINT) AS sk
        FROM e GROUP BY part
    )
    SELECT hsk_sketch_merge_agg(sk) FROM shards;
""").fetchone()[0]

# 4) Primary non-constant SQL SVD path: UNNEST(hsk_sketch_svd_list(s.sk, k), recursive := true)
print(con.execute("""
    WITH s AS (SELECT hsk_sketch_agg(r, c, v, 1000, 500, 5, 42::UBIGINT) AS sk FROM e),
         u AS (SELECT UNNEST(hsk_sketch_svd_list(s.sk, 5), recursive := true) FROM s)
    SELECT component_idx, singular_value
    FROM u;
""").fetchall())

# 5) Constant-blob table function path: hsk_sketch_svd(?, k)
print(con.execute(
    "SELECT component_idx, singular_value FROM hsk_sketch_svd(?, 5);",
    [merged],
).fetchall())
```

**From the DuckDB `2.0.x` CLI (`duckdb -unsigned`):**
```sql
LOAD '/path/to/hsk.duckdb_extension';

CREATE TABLE e AS
SELECT (i % 1000)::BIGINT AS r, ((i * 7) % 500)::BIGINT AS c, (i % 13)::DOUBLE AS v
FROM range(100000) t(i);

WITH s AS (SELECT hsk_sketch_agg(r, c, v, 1000, 500, 5, 42::UBIGINT) AS sk FROM e)
SELECT UNNEST(hsk_sketch_svd_list(s.sk, 5), recursive := true) FROM s;
```

---

## Building from Source

### Requirements

| Component | Python Wheel | Standalone DuckDB Extension |
|---|---|---|
| **Compiler & Build** | C++17 compiler, CMake ≥ 3.15 | C++17 compiler, CMake ≥ 3.15 |
| **Dependencies** | Eigen ≥ 3.3 (CI and wheels use `3.4.1`; its SVD can crash or be wrong for rank-deficient matrices before that), `numpy>=1.23`, `scipy>=1.9` | Eigen ≥ 3.3 (fetched automatically if needed), Python 3 (for footer script) |
| **DuckDB Source Needed?** | N/A | **No** — vendored Stable C API v1 headers live in `native/duckdb_c_api/` |
| **Python** | CPython 3.11 – 3.15 (GIL-requiring) | Any Python 3 interpreter (runs `scripts/append_extension_metadata.py`) |

### Build Python SDK from source

`pyproject.toml` sets `HSK_FETCH_EIGEN=OFF` for reproducible offline-safe wheel builds, so either have Eigen `>= 3.3` installed system-wide or pass `-DHSK_EIGEN_INCLUDE_DIR=<dir>`:

```bash
# Linux / macOS
git clone https://github.com/ArhaBhattacharya/hsk-sdk.git && cd hsk-sdk
git clone --depth 1 --branch 3.4.1 https://gitlab.com/libeigen/eigen.git /tmp/eigen
CMAKE_ARGS="-DHSK_EIGEN_INCLUDE_DIR=/tmp/eigen" python -m pip install .
```

```powershell
# Windows (run inside Developer PowerShell for VS so MSVC is on PATH)
git clone https://github.com/ArhaBhattacharya/hsk-sdk.git; cd hsk-sdk
git clone --depth 1 --branch 3.4.1 https://gitlab.com/libeigen/eigen.git C:\src\eigen
$env:CMAKE_ARGS = "-DHSK_EIGEN_INCLUDE_DIR=C:/src/eigen"
python -m pip install .
```

To build a redistributable wheel offline (with pre-installed `scikit-build-core nanobind numpy scipy`):
```bash
CMAKE_ARGS="-DHSK_EIGEN_INCLUDE_DIR=/path/to/eigen" python -m pip wheel . --no-build-isolation --no-deps -w dist/
```

### Build standalone DuckDB `2.0.x` LTS extension from source

Because `v0.3.1` targets DuckDB's **Stable C Extension API v1** (`native/duckdb_c_api/duckdb_extension.h`), building `hsk.duckdb_extension` takes **seconds** and requires **no DuckDB repository checkout**:

```bash
cmake -S . -B build-ext -DCMAKE_BUILD_TYPE=Release -DHSK_BUILD_DUCKDB_EXTENSION=ON
cmake --build build-ext --config Release --target duckdb_hsk --parallel 4
# Output: build-ext/hsk.duckdb_extension (with 512-byte C_STRUCT / v1.2.0 metadata footer attached)
```

*(Optional CMake flags: `-DHSK_FETCH_EIGEN=OFF -DHSK_EIGEN_INCLUDE_DIR=/path/to/eigen` for offline builds, or `-DHSK_DUCKDB_PLATFORM=linux_amd64|linux_arm64|osx_arm64|osx_amd64|windows_amd64|windows_arm64` when cross-compiling.)*

---

## Troubleshooting

### Installation & Loading Issues

| Symptom | Cause & Fix |
|---|---|
| `pip show hsk` returns *not found* | The package name is `hsk-sdk`, not `hsk`, or `pip` points to a different Python environment. Run `python -m pip show -f hsk-sdk`. |
| `No matching distribution found` / `not a supported wheel` | Check that you are running **CPython 3.11–3.15** (standard GIL-enabled interpreter, not free-threaded `3.14t`/`3.15t` or EOL Python 3.9/3.10) and upgrade `pip` (`python -m pip install --upgrade pip`). For Linux CUDA wheels (`manylinux_2_34_x86_64`), also verify `x86_64` Linux with `glibc >= 2.34`. |
| `hsk.BACKEND` prints `numpy` | The C++ extension failed to load and fell back to pure Python. Run `import hsk.hsk_native` to inspect the import error, or set `HSK_BACKEND=native` before importing to raise a hard error. |
| ``RuntimeError: device='cuda' requested, but the CUDA extension `hsk_cuda` is not installed`` | Either the CPU-only PyPI wheel (`pip install hsk-sdk`) is installed instead of the `manylinux_2_34_x86_64` wheel from the [v0.3.1 GitHub Release](https://github.com/ArhaBhattacharya/hsk-sdk/releases/tag/v0.3.1) (reinstall with `--force-reinstall --no-deps <wheel_url>`), or `hsk.hsk_cuda` failed to resolve CUDA 12 shared libraries on a CUDA 13 host—install `nvidia-cuda-runtime-cu12 nvidia-cublas-cu12 nvidia-cusparse-cu12 nvidia-cusolver-cu12`. |
| `ImportError: libcudart.so.12: cannot open shared object file` (or `libcublas.so.12` / `libcusparse.so.12` / `libcusolver.so.11`) | On CUDA 13 hosts (e.g., Google Colab) without system CUDA 12 runtime libs, install `nvidia-cuda-runtime-cu12 nvidia-cublas-cu12 nvidia-cusparse-cu12 nvidia-cusolver-cu12` and trigger a `device="cuda"` call (e.g., `hsk.rsvd_certified(..., device="cuda")` or `hsk.StreamingSketch(..., device="cuda")`) before running `from hsk import hsk_cuda` directly so `hsk` preloads the `.so` files with `RTLD_GLOBAL`. |
| `RuntimeError: HSK CUDA error ...` (e.g., `no CUDA-capable device is detected`) | Attach an NVIDIA GPU runtime (Colab/Kaggle GPU) with a CUDA 12+-compatible driver and `sm_75`+ architecture (`T4`, `A100`, `A10G`, `L4`, `RTX 30xx/40xx`) for prebuilt wheels, or build from source with `-DCMAKE_CUDA_ARCHITECTURES=<arch>`. |
| Extension refuses to load as *unsigned* | Initialize DuckDB with `config={"allow_unsigned_extensions": "true"}` or launch the CLI with `duckdb -unsigned`. |
| Extension loads, but entry point `*_init_c_api` is not found | Rename the downloaded binary to `hsk.duckdb_extension`. |
| Non-constant column rejected by `hsk_sketch_svd(s.sk, 5)` | Under Stable C API v1, `hsk_sketch_svd(blob, k)` is a constant-parameter table function. For table/CTE columns, use `SELECT UNNEST(hsk_sketch_svd_list(s.sk, 5), recursive := true) FROM s;`. |

### Runtime & Usage Caveats

| Behavior / Error | Explanation |
|---|---|
| `Binder Error: No function matches ... hsk_sketch_agg` | Ensure `seed` is cast to `UBIGINT` (`42::UBIGINT`). For the 10-arg overload, pass `(r, c, v, m, n, rank, seed::UBIGINT, oversample::INTEGER, core_factor::DOUBLE, c_factor::DOUBLE)`. |
| `sketch parameters ... must be constant within each group` | Hyperparameters `(m, n, rank, seed, oversample, core_factor, c_factor)` must not be `NULL` or vary across rows in an aggregate group. |
| `sketch would need N bytes, above the limit` | Sketch size exceeds the default `1 GiB` per-sketch cap. Reduce `m`, `n`, or `rank`, or increase `HSK_MAX_SKETCH_BYTES` (hard cap: `3500 MiB`). |
| Binary blob interoperability | Native Python and DuckDB `2.0.x` share the 96-byte `HSK2` binary format with automatic read-only 88-byte `HSK1` compatibility and cross-OS parity verified in CI across Linux, Windows, and macOS. Sketches merge iff all 7 parameters `(m, n, rank, oversample, core_factor, c_factor, seed)` match. The pure-Python `numpy` fallback cannot read, write, or merge native sketch blobs. |

---

## Release & Platform Support Matrix (`v0.3.1`)

`.github/workflows/release.yml` builds, tests, and cross-verifies Python wheels, portable `manylinux_2_28` static DuckDB `2.0.x` LTS extensions, and cross-OS `HSK2` round-trips, publishing release wheels to PyPI via Trusted Publishing on published GitHub Releases:

| Component | Runners / Targets | Verification Scope |
|---|---|---|
| **Python wheels (`cp311–cp315`, GIL-requiring)** | `ubuntu-latest` (`x86_64`), `ubuntu-24.04-arm` (`aarch64`), `windows-latest` (`x64`), `macos-latest` (`arm64`) | Built via `cibuildwheel@v4.3.5` and tested with `hsk.BACKEND == 'native'` + `pytest tests/test_core_priorities.py` |
| **Python wheels (Windows ARM64)** | `windows-11-arm` (`win_arm64`) | Experimental in `cibuildwheel` (`continue-on-error: true` in release CI) |
| **DuckDB `2.0.x` LTS C API v1 extension** | `Linux` (`linux_amd64`), `Linux-arm64` (`linux_arm64`), `Windows` (`windows_amd64`), `macOS` (`osx_arm64`) | Standalone `C_STRUCT` (`v1.2.0`) shared binary smoke-tested against `duckdb==2.0.1` (`7-arg` & `10-arg` `hsk_sketch_agg`, `hsk_sketch_merge`, `hsk_sketch_merge_agg`, `UNNEST(hsk_sketch_svd_list(...), recursive := true)`, `k=999` clamp, `hsk_sketch_svd`) |
| **Cross-OS `HSK2` round-trip (`cross-os-hsk2-roundtrip`)** | Linux $\leftrightarrow$ Windows $\leftrightarrow$ macOS, Python $\leftrightarrow$ DuckDB `2.0.1` | Verifies bit-identical single-pass HSK2 serialization and numerical SVD parity across cross-OS merged shards |
