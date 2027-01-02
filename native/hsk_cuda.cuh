// =============================================================================
//  hsk_cuda.cuh : Single-header FP64 CUDA engine for hsk-sdk (Tracks 3 & 4)
//  v4 (Post-Third-Audit):
//    - DeviceBuf::zero_n(n) bounds check (throws std::out_of_range on n > count_).
//    - ImplicitKernelWorkspace Option A: removed unsafe pointer-equality norm
//      caching (always recomputes row norms for non-Linear kernels) + runtime
//      configurable kTile (default 1024) + clamped row-norm grid (<= 65535).
//    - Rule-of-Five (move-only + destructors) on SvdResultGpu, NystromFactorsGpu,
//      DensePinnedTiles, and CsrPinnedTiles (idempotent free_all()).
//    - Zero-sync ReusableQrWorkspace::d_info[capacity] array + info_cursor
//      with post-pipeline check_all_info() across every TSQR tile.
//    - block_krylov_tsqr_core & finalize() guards (k/rank >= 1, oversample >= 0),
//      conditional d_proj allocation, and mid-loop rank-drop handling via pre-QR
//      column norms and post-QR |R(j,j)| <= 1e-13 * frob_A_sq replacement.
//    - Active-device cudaGetDevice + cudaFuncSetAttribute for CSR smem > 48 KB,
//      warp-rounded tpb in CSR kernels, and atomic CSR pre-validation before
//      pinned memory allocation.
//    - Stream-safe serialize_hsk1(stream) & small_svd_f64, plus atomic GPU COO
//      pre-validation kernel (kernel_validate_coo, 64-bit safe) on
//      GpuStreamingSketch::update_coo.
//    - Scale-invariant rz_init guards in nystrom_pcg_solve + multi-RHS
//      nystrom_pcg_solve_batched with per-column convergence masking and
//      restarts from the true residual, which is also what it reports.
// =============================================================================
//  Build:
//    nvcc -std=c++17 -O3 -arch=sm_75 your_driver.cu -o app -lcublas -lcusolver
//    (Requires CUDA >= 11.0, sm_60+ for native FP64 atomicAdd & __shfl_sync.)
// =============================================================================
#pragma once

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cusolverDn.h>
#include <cusparse.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

// -----------------------------------------------------------------------------
//  Exception-based error checking (never calls std::abort() inside Python/SQL)
// -----------------------------------------------------------------------------
namespace hsk_cuda {
// The CUDA runtime keeps an error until cudaGetLastError() reads it, and the check after each kernel
// launch reads it. Clear it before throwing, or the next healthy launch reports this error again.
[[noreturn]] inline void throw_gpu_error(const char* library, const char* file, int line,
                                         const std::string& what) {
    (void)cudaGetLastError();
    throw std::runtime_error(std::string("HSK ") + library + " error at " + file + ":" +
                             std::to_string(line) + ": " + what);
}
}  // namespace hsk_cuda

#define HSK_CUDA_CHECK(call)                                                   \
    do {                                                                       \
        cudaError_t _err = (call);                                             \
        if (_err != cudaSuccess) {                                             \
            ::hsk_cuda::throw_gpu_error("CUDA", __FILE__, __LINE__,            \
                cudaGetErrorString(_err));                                     \
        }                                                                      \
    } while (0)

#define HSK_CUBLAS_CHECK(call)                                                 \
    do {                                                                       \
        cublasStatus_t _st = (call);                                           \
        if (_st != CUBLAS_STATUS_SUCCESS) {                                    \
            ::hsk_cuda::throw_gpu_error("cuBLAS", __FILE__, __LINE__,          \
                "code " + std::to_string(static_cast<int>(_st)));              \
        }                                                                      \
    } while (0)

#define HSK_CUSOLVER_CHECK(call)                                               \
    do {                                                                       \
        cusolverStatus_t _st = (call);                                         \
        if (_st != CUSOLVER_STATUS_SUCCESS) {                                  \
            ::hsk_cuda::throw_gpu_error("cuSOLVER", __FILE__, __LINE__,        \
                "code " + std::to_string(static_cast<int>(_st)));              \
        }                                                                      \
    } while (0)

#define HSK_CUSPARSE_CHECK(call)                                               \
    do {                                                                       \
        cusparseStatus_t _st = (call);                                         \
        if (_st != CUSPARSE_STATUS_SUCCESS) {                                  \
            ::hsk_cuda::throw_gpu_error("cuSPARSE", __FILE__, __LINE__,        \
                "code " + std::to_string(static_cast<int>(_st)));              \
        }                                                                      \
    } while (0)

namespace hsk_cuda {

inline std::size_t mul_size_t(std::size_t a, std::size_t b) {
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a)
        throw std::length_error("CUDA allocation size overflow");
    return a * b;
}

inline int checked_i32(std::int64_t value) {
    if (value < 0 || value > std::numeric_limits<int>::max())
        throw std::length_error("CUDA dimension does not fit int32");
    return static_cast<int>(value);
}

// =============================================================================
//  SECTION 0: RAII GPU Resource Wrappers & Reusable Context
// =============================================================================
template <typename T>
class DeviceBuf {
public:
    DeviceBuf() = default;
    explicit DeviceBuf(std::size_t count) { alloc(count); }
    ~DeviceBuf() { free(); }

    DeviceBuf(const DeviceBuf&) = delete;
    DeviceBuf& operator=(const DeviceBuf&) = delete;

    DeviceBuf(DeviceBuf&& o) noexcept : ptr_(o.ptr_), count_(o.count_) {
        o.ptr_ = nullptr;
        o.count_ = 0;
    }
    DeviceBuf& operator=(DeviceBuf&& o) noexcept {
        if (this != &o) {
            free();
            ptr_ = o.ptr_;
            count_ = o.count_;
            o.ptr_ = nullptr;
            o.count_ = 0;
        }
        return *this;
    }

    void alloc(std::size_t count) {
        if (count == 0) { free(); return; }
        if (count <= count_ && ptr_ != nullptr) return;  // reuse existing capacity
        free();
        HSK_CUDA_CHECK(cudaMalloc(&ptr_, mul_size_t(sizeof(T), count)));
        count_ = count;
    }

    void realloc_exact(std::size_t count) {
        free();
        if (count > 0) {
            HSK_CUDA_CHECK(cudaMalloc(&ptr_, mul_size_t(sizeof(T), count)));
            count_ = count;
        }
    }

    void zero(cudaStream_t stream = 0) {
        if (ptr_ && count_ > 0) {
            HSK_CUDA_CHECK(cudaMemsetAsync(ptr_, 0, sizeof(T) * count_, stream));
        }
    }

    void zero_n(std::size_t n, cudaStream_t stream = 0) {
        if (n > count_) {
            throw std::out_of_range("DeviceBuf::zero_n: n (" + std::to_string(n) +
                                    ") exceeds allocation (" + std::to_string(count_) + ")");
        }
        if (ptr_ && n > 0) {
            HSK_CUDA_CHECK(cudaMemsetAsync(ptr_, 0, sizeof(T) * n, stream));
        }
    }

    void free() noexcept {
        if (ptr_) {
            cudaFree(ptr_);
            ptr_ = nullptr;
            count_ = 0;
        }
    }

    T* release() noexcept {
        T* p = ptr_;
        ptr_ = nullptr;
        count_ = 0;
        return p;
    }

    T* get() noexcept { return ptr_; }
    const T* get() const noexcept { return ptr_; }
    std::size_t size() const noexcept { return count_; }
    explicit operator bool() const noexcept { return ptr_ != nullptr; }

private:
    T* ptr_ = nullptr;
    std::size_t count_ = 0;
};

class CudaStream {
public:
    CudaStream() { HSK_CUDA_CHECK(cudaStreamCreateWithFlags(&s_, cudaStreamNonBlocking)); }
    ~CudaStream() { if (s_) cudaStreamDestroy(s_); }
    CudaStream(const CudaStream&) = delete;
    CudaStream& operator=(const CudaStream&) = delete;
    cudaStream_t get() const noexcept { return s_; }
    operator cudaStream_t() const noexcept { return s_; }
private:
    cudaStream_t s_ = nullptr;
};

class CudaEvent {
public:
    explicit CudaEvent(unsigned int flags = cudaEventDisableTiming) {
        HSK_CUDA_CHECK(cudaEventCreateWithFlags(&e_, flags));
    }
    ~CudaEvent() { if (e_) cudaEventDestroy(e_); }
    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;
    cudaEvent_t get() const noexcept { return e_; }
    operator cudaEvent_t() const noexcept { return e_; }
private:
    cudaEvent_t e_ = nullptr;
};

// Reusable cuBLAS + cuSOLVER context — hoist once and pass into all hot calls!
struct CudaContext {
    cublasHandle_t     blas   = nullptr;
    cusolverDnHandle_t solver = nullptr;
    cusparseHandle_t   sparse = nullptr;

    CudaContext() {
        HSK_CUBLAS_CHECK(cublasCreate(&blas));
        try {
            HSK_CUSOLVER_CHECK(cusolverDnCreate(&solver));
            try {
                HSK_CUSPARSE_CHECK(cusparseCreate(&sparse));
            } catch (...) {
                cusolverDnDestroy(solver);
                solver = nullptr;
                throw;
            }
        } catch (...) {
            cublasDestroy(blas);
            blas = nullptr;
            throw;
        }
    }
    ~CudaContext() {
        if (sparse) cusparseDestroy(sparse);
        if (solver) cusolverDnDestroy(solver);
        if (blas)   cublasDestroy(blas);
    }
    CudaContext(CudaContext&& other) noexcept
        : blas(other.blas), solver(other.solver), sparse(other.sparse) {
        other.blas = nullptr;
        other.solver = nullptr;
        other.sparse = nullptr;
    }
    CudaContext& operator=(CudaContext&& other) noexcept {
        if (this != &other) {
            if (sparse) cusparseDestroy(sparse);
            if (solver) cusolverDnDestroy(solver);
            if (blas) cublasDestroy(blas);
            blas = other.blas;
            solver = other.solver;
            sparse = other.sparse;
            other.blas = nullptr;
            other.solver = nullptr;
            other.sparse = nullptr;
        }
        return *this;
    }
    CudaContext(const CudaContext&) = delete;
    CudaContext& operator=(const CudaContext&) = delete;
};

namespace detail {
// Borrows caller's CudaContext if non-null, otherwise creates a local RAII context
class ScopedContext {
public:
    explicit ScopedContext(CudaContext* external) : ptr_(external) {
        if (!ptr_) {
            owned_ = new CudaContext();
            ptr_ = owned_;
        }
    }
    ~ScopedContext() { delete owned_; }
    ScopedContext(const ScopedContext&) = delete;
    ScopedContext& operator=(const ScopedContext&) = delete;
    CudaContext& ref() { return *ptr_; }
    cublasHandle_t blas() { return ptr_->blas; }
    cusolverDnHandle_t solver() { return ptr_->solver; }
private:
    CudaContext* owned_ = nullptr;
    CudaContext* ptr_   = nullptr;
};
}  // namespace detail

// =============================================================================
//  SECTION 1: Exact HSK1 Pure Helpers & SplitMix64 (Host + Device)
//  Bit-exact parity with native/hybrid_sketch.hpp in ArhaBhattacharya/hsk-sdk
// =============================================================================
namespace hsk1 {

constexpr std::int64_t  kMaxDim         = 2147483647LL;
constexpr std::uint32_t kMagic          = 0x314B5348u;  // "HSK1"
constexpr std::uint32_t kFormatVersion  = 1;
constexpr std::size_t   kHeaderBytes    = 88;
constexpr std::size_t   kChecksumOffset = 80;

__host__ __device__ __forceinline__ std::uint64_t splitmix64(std::uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

class SplitMix64 {
public:
    explicit SplitMix64(std::uint64_t seed) : s_(seed) {}
    std::uint64_t next() {
        const std::uint64_t out = splitmix64(s_);
        s_ += 0x9E3779B97F4A7C15ULL;
        return out;
    }
    std::uint64_t bounded(std::uint64_t bound) {
        const std::uint64_t threshold = (0ULL - bound) % bound;
        for (;;) {
            const std::uint64_t r = next();
            if (r >= threshold) return r % bound;
        }
    }
private:
    std::uint64_t s_;
};

inline std::size_t next_pow2(std::size_t x) {
    std::size_t p = 1;
    while (p < x) p <<= 1;
    return p;
}

template <typename T>
inline T load_pod(const std::uint8_t* p, std::size_t off) {
    T v;
    std::memcpy(&v, p + off, sizeof(T));
    return v;
}

template <typename T>
inline void store_pod(std::uint8_t* p, std::size_t off, T v) {
    std::memcpy(p + off, &v, sizeof(T));
}

inline std::uint64_t rotl64(std::uint64_t x, int r) {
    return (x << r) | (x >> (64 - r));
}

class Checksum {
public:
    void word(std::uint64_t w) {
        h_ = rotl64(h_ ^ (w * kK1), 27) * kK2;
        ++n_;
    }
    void doubles(const double* p, std::size_t count) {
        for (std::size_t i = 0; i < count; ++i) {
            std::uint64_t w;
            std::memcpy(&w, p + i, sizeof(w));
            word(w);
        }
    }
    void bytes(const std::uint8_t* p, std::size_t ndoubles) {
        for (std::size_t i = 0; i < ndoubles; ++i) {
            std::uint64_t w;
            std::memcpy(&w, p + 8 * i, sizeof(w));
            word(w);
        }
    }
    std::uint64_t digest() const {
        std::uint64_t x = h_ ^ (n_ * kK1);
        x ^= x >> 33; x *= kK1; x ^= x >> 29; x *= kK2; x ^= x >> 32;
        return x;
    }
private:
    static constexpr std::uint64_t kK1 = 0xFF51AFD7ED558CCDULL;
    static constexpr std::uint64_t kK2 = 0xC4CEB9FE1A85EC53ULL;
    std::uint64_t h_ = 0x243F6A8885A308D3ULL;
    std::uint64_t n_ = 0;
};

struct BlobHeader {
    std::uint32_t format_version = kFormatVersion;
    std::int64_t  m = 0, n = 0, rank = 0, oversample = 0, l = 0, s = 0;
    double        core_factor = 0.0, c_factor = 0.0;
    std::uint64_t seed = 0, checksum = 0;
};

struct Dims { std::int64_t l, s; };

inline Dims make_dims(std::int64_t m, std::int64_t n, std::int64_t rank,
                      std::int64_t oversample, double core_factor, double c_factor) {
    if (m < 1 || n < 1 || m > kMaxDim || n > kMaxDim)
        throw std::invalid_argument("m and n must be in [1, 2147483647]");
    if (rank < 1 || rank > kMaxDim)
        throw std::invalid_argument("rank must be in [1, 2147483647]");
    if (oversample < 0 || oversample > kMaxDim)
        throw std::invalid_argument("oversample must be in [0, 2147483647]");
    if (!(core_factor >= 1.0 && core_factor <= 16.0))
        throw std::invalid_argument("core_factor must be in [1, 16]");
    if (!(c_factor >= 2.0 && c_factor <= 64.0))
        throw std::invalid_argument("c_factor must be in [2, 64]");
    const std::int64_t l = std::min<std::int64_t>(rank + oversample, std::min(m, n));
    const double want = std::ceil(core_factor * static_cast<double>(l));
    const std::int64_t s = std::min<std::int64_t>(
        m, std::max<std::int64_t>(l, static_cast<std::int64_t>(want)));
    return Dims{l, s};
}

inline std::size_t payload_doubles(const BlobHeader& h) {
    return static_cast<std::size_t>(h.l) * static_cast<std::size_t>(h.m) +
           static_cast<std::size_t>(h.s) * static_cast<std::size_t>(h.n);
}

inline std::size_t blob_bytes(const BlobHeader& h) {
    return kHeaderBytes + payload_doubles(h) * 8;
}

inline void write_header(std::uint8_t* dst, const BlobHeader& h) {
    store_pod<std::uint32_t>(dst, 0,  kMagic);
    store_pod<std::uint32_t>(dst, 4,  kFormatVersion);
    store_pod<std::int64_t> (dst, 8,  h.m);
    store_pod<std::int64_t> (dst, 16, h.n);
    store_pod<std::int64_t> (dst, 24, h.rank);
    store_pod<std::int64_t> (dst, 32, h.oversample);
    store_pod<std::int64_t> (dst, 40, h.l);
    store_pod<std::int64_t> (dst, 48, h.s);
    store_pod<double>       (dst, 56, h.core_factor);
    store_pod<double>       (dst, 64, h.c_factor);
    store_pod<std::uint64_t>(dst, 72, h.seed);
    store_pod<std::uint64_t>(dst, kChecksumOffset, h.checksum);
}

inline BlobHeader read_header(const std::uint8_t* buf, std::size_t size) {
    if (!buf || size < kHeaderBytes)
        throw std::invalid_argument("hsk blob: truncated header");
    if (load_pod<std::uint32_t>(buf, 0) != kMagic)
        throw std::invalid_argument("hsk blob: bad magic");
    if (load_pod<std::uint32_t>(buf, 4) != kFormatVersion)
        throw std::invalid_argument("hsk blob: unsupported version");
    BlobHeader h;
    h.m           = load_pod<std::int64_t> (buf, 8);
    h.n           = load_pod<std::int64_t> (buf, 16);
    h.rank        = load_pod<std::int64_t> (buf, 24);
    h.oversample  = load_pod<std::int64_t> (buf, 32);
    h.l           = load_pod<std::int64_t> (buf, 40);
    h.s           = load_pod<std::int64_t> (buf, 48);
    h.core_factor = load_pod<double>       (buf, 56);
    h.c_factor    = load_pod<double>       (buf, 64);
    h.seed        = load_pod<std::uint64_t>(buf, 72);
    h.checksum    = load_pod<std::uint64_t>(buf, kChecksumOffset);
    const Dims d = make_dims(h.m, h.n, h.rank, h.oversample, h.core_factor, h.c_factor);
    if (d.l != h.l || d.s != h.s)
        throw std::invalid_argument("hsk blob: inconsistent dims");
    if (blob_bytes(h) != size)
        throw std::invalid_argument("hsk blob: size mismatch");
    return h;
}

// Name of the first differing parameter, or nullptr if mergeable (mirrors hsk::detail).
inline const char* first_param_mismatch(const BlobHeader& a, const BlobHeader& b) {
    if (a.m != b.m) return "m";
    if (a.n != b.n) return "n";
    if (a.rank != b.rank) return "rank";
    if (a.oversample != b.oversample) return "oversample";
    if (a.core_factor != b.core_factor) return "core_factor";
    if (a.c_factor != b.c_factor) return "c_factor";
    if (a.seed != b.seed) return "seed";
    return nullptr;
}

constexpr std::uint64_t kPsiSalt = 0xA5A5A5A5DEADBEEFULL;

}  // namespace hsk1

namespace hsk2 {

constexpr std::uint32_t kMagic = 0x324B5348u;
constexpr std::uint32_t kFormatVersion = 2;
constexpr std::size_t kHeaderBytes = 96;
constexpr std::size_t kChecksumOffset = 88;

enum class SketchFamily : std::uint8_t { CountSketchSRHT = 0, PureSparseStack = 1 };

struct BlobHeader {
    std::uint32_t format_version = kFormatVersion;
    std::int64_t m = 0, n = 0, rank = 0, oversample = 0, l = 0, s = 0;
    double core_factor = 0.0, c_factor = 0.0;
    std::int32_t zeta_omega = 0, zeta_psi = 0;
    std::uint64_t seed = 0, flags = 0, checksum = 0;
    SketchFamily family = SketchFamily::CountSketchSRHT;
    std::size_t header_bytes() const {
        return format_version == hsk1::kFormatVersion ? hsk1::kHeaderBytes : kHeaderBytes;
    }
};

inline std::uint64_t pack_double(double v) {
    std::uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

inline std::size_t payload_doubles(const BlobHeader& h) {
    const std::size_t yt = mul_size_t(static_cast<std::size_t>(h.l), static_cast<std::size_t>(h.m));
    const std::size_t w = mul_size_t(static_cast<std::size_t>(h.s), static_cast<std::size_t>(h.n));
    if (w > std::numeric_limits<std::size_t>::max() - yt)
        throw std::length_error("HSK2 payload size overflow");
    return yt + w;
}

inline std::size_t blob_bytes(const BlobHeader& h) {
    const std::size_t payload = mul_size_t(payload_doubles(h), sizeof(double));
    if (payload > std::numeric_limits<std::size_t>::max() - kHeaderBytes)
        throw std::length_error("HSK2 blob size overflow");
    return kHeaderBytes + payload;
}

inline hsk1::Dims make_dims_sparse_stack(std::int64_t m, std::int64_t n,
                                         std::int64_t rank, std::int64_t oversample,
                                         double core_factor, int zeta_omega, int zeta_psi) {
    if ((zeta_omega != 4 && zeta_omega != 6) || (zeta_psi != 4 && zeta_psi != 6))
        throw std::invalid_argument("PureSparseStack zeta_omega and zeta_psi must be 4 or 6");
    const hsk1::Dims d = hsk1::make_dims(m, n, rank, oversample, core_factor, 8.0);
    if (d.l < zeta_omega || d.s < zeta_psi)
        throw std::invalid_argument("PureSparseStack requires l >= zeta_omega and s >= zeta_psi");
    return d;
}

inline hsk1::Dims make_dims(SketchFamily family, std::int64_t m, std::int64_t n,
                            std::int64_t rank, std::int64_t oversample,
                            double core_factor, double c_factor,
                            int zeta_omega, int zeta_psi) {
    if (family == SketchFamily::CountSketchSRHT)
        return hsk1::make_dims(m, n, rank, oversample, core_factor, c_factor);
    if (family == SketchFamily::PureSparseStack)
        return make_dims_sparse_stack(m, n, rank, oversample, core_factor, zeta_omega, zeta_psi);
    throw std::invalid_argument("GpuStreamingSketch: unknown sketch family");
}

inline void write_header(std::uint8_t* dst, const BlobHeader& h) {
    const std::uint64_t param = h.family == SketchFamily::CountSketchSRHT
        ? pack_double(h.c_factor)
        : (static_cast<std::uint64_t>(static_cast<std::uint32_t>(h.zeta_omega)) |
           (static_cast<std::uint64_t>(static_cast<std::uint32_t>(h.zeta_psi)) << 32));
    hsk1::store_pod<std::uint32_t>(dst, 0, kMagic);
    hsk1::store_pod<std::uint32_t>(dst, 4, kFormatVersion);
    hsk1::store_pod<std::int64_t>(dst, 8, h.m);
    hsk1::store_pod<std::int64_t>(dst, 16, h.n);
    hsk1::store_pod<std::int64_t>(dst, 24, h.rank);
    hsk1::store_pod<std::int64_t>(dst, 32, h.oversample);
    hsk1::store_pod<std::int64_t>(dst, 40, h.l);
    hsk1::store_pod<std::int64_t>(dst, 48, h.s);
    hsk1::store_pod<double>(dst, 56, h.core_factor);
    hsk1::store_pod<std::uint64_t>(dst, 64, param);
    hsk1::store_pod<std::uint64_t>(dst, 72, h.seed);
    hsk1::store_pod<std::uint64_t>(dst, 80, static_cast<std::uint64_t>(h.family));
    hsk1::store_pod<std::uint64_t>(dst, kChecksumOffset, h.checksum);
}

inline BlobHeader read_header_v2(const std::uint8_t* buf, std::size_t size) {
    if (!buf || size < kHeaderBytes) throw std::invalid_argument("hsk blob: truncated header");
    if (hsk1::load_pod<std::uint32_t>(buf, 0) != kMagic ||
        hsk1::load_pod<std::uint32_t>(buf, 4) != kFormatVersion)
        throw std::invalid_argument("hsk blob: invalid HSK2 magic or version");
    BlobHeader h;
    h.m = hsk1::load_pod<std::int64_t>(buf, 8);
    h.n = hsk1::load_pod<std::int64_t>(buf, 16);
    h.rank = hsk1::load_pod<std::int64_t>(buf, 24);
    h.oversample = hsk1::load_pod<std::int64_t>(buf, 32);
    h.l = hsk1::load_pod<std::int64_t>(buf, 40);
    h.s = hsk1::load_pod<std::int64_t>(buf, 48);
    h.core_factor = hsk1::load_pod<double>(buf, 56);
    const std::uint64_t param = hsk1::load_pod<std::uint64_t>(buf, 64);
    h.seed = hsk1::load_pod<std::uint64_t>(buf, 72);
    h.flags = hsk1::load_pod<std::uint64_t>(buf, 80);
    h.checksum = hsk1::load_pod<std::uint64_t>(buf, kChecksumOffset);
    if ((h.flags >> 4) != 0 || ((h.flags >> 2) & 0x3) != 0)
        throw std::invalid_argument("hsk blob: unsupported HSK2 flags or dtype");
    const std::uint64_t family = h.flags & 0x3;
    hsk1::Dims dims{};
    if (family == static_cast<std::uint64_t>(SketchFamily::CountSketchSRHT)) {
        h.family = SketchFamily::CountSketchSRHT;
        std::memcpy(&h.c_factor, &param, sizeof(param));
        dims = hsk1::make_dims(h.m, h.n, h.rank, h.oversample, h.core_factor, h.c_factor);
    } else if (family == static_cast<std::uint64_t>(SketchFamily::PureSparseStack)) {
        h.family = SketchFamily::PureSparseStack;
        h.zeta_omega = static_cast<std::int32_t>(static_cast<std::uint32_t>(param));
        h.zeta_psi = static_cast<std::int32_t>(static_cast<std::uint32_t>(param >> 32));
        dims = make_dims_sparse_stack(h.m, h.n, h.rank, h.oversample, h.core_factor,
                                      h.zeta_omega, h.zeta_psi);
    } else {
        throw std::invalid_argument("hsk blob: unknown sketch family in HSK2 header");
    }
    if (dims.l != h.l || dims.s != h.s) throw std::invalid_argument("hsk blob: inconsistent dimensions");
    if (blob_bytes(h) != size) throw std::invalid_argument("hsk blob: size does not match header");
    return h;
}

inline BlobHeader read_header_any(const std::uint8_t* buf, std::size_t size) {
    if (!buf || size < sizeof(std::uint32_t)) throw std::invalid_argument("hsk blob: truncated header");
    const std::uint32_t magic = hsk1::load_pod<std::uint32_t>(buf, 0);
    if (magic == kMagic) return read_header_v2(buf, size);
    if (magic == hsk1::kMagic) {
        const hsk1::BlobHeader old = hsk1::read_header(buf, size);
        BlobHeader h;
        h.format_version = hsk1::kFormatVersion;
        h.m = old.m; h.n = old.n; h.rank = old.rank; h.oversample = old.oversample;
        h.l = old.l; h.s = old.s; h.core_factor = old.core_factor;
        h.c_factor = old.c_factor; h.seed = old.seed; h.checksum = old.checksum;
        h.family = SketchFamily::CountSketchSRHT;
        return h;
    }
    throw std::invalid_argument("hsk blob: bad magic (not an hsk sketch)");
}

inline const char* first_param_mismatch(const BlobHeader& a, const BlobHeader& b) {
    if (a.family != b.family) return "family";
    if (a.m != b.m) return "m";
    if (a.n != b.n) return "n";
    if (a.rank != b.rank) return "rank";
    if (a.oversample != b.oversample) return "oversample";
    if (a.core_factor != b.core_factor) return "core_factor";
    if (a.family == SketchFamily::CountSketchSRHT) {
        if (a.c_factor != b.c_factor) return "c_factor";
    } else if (a.zeta_omega != b.zeta_omega || a.zeta_psi != b.zeta_psi) {
        return "zeta";
    }
    if (a.seed != b.seed) return "seed";
    return nullptr;
}

}  // namespace hsk2

// Diagnostics of the two-sided core solve (Psi Q) X ~= W (mirrors hsk::SketchDiagnostics).
struct SketchDiagnostics {
    double residual_frob   = 0.0;   // ||(Psi Q) X - W||_F (explicit residual)
    double cond_psi_q      = 1.0;   // sigma_max / sigma_min of Psi Q, inf if rank-deficient
    double effective_rcond = 0.0;   // applied cutoff ratio (default eps * max(s, l))
    std::int64_t effective_rank = 0;
};

// =============================================================================
//  SECTION 2: Shared 64-Bit-Safe GPU Kernels & Zero-Sync cuSOLVER Utilities
// =============================================================================
namespace detail {

// The Box-Muller pair (idx, idx + 1), idx even. Word-for-word mirror of
// hsk::detail::fill_gaussian_splitmix64 (native/hybrid_sketch.hpp):
//   s0 = splitmix64(seed ^ (idx * golden)), s1 = splitmix64(seed ^ ((idx + 1) * golden)),
//   u1 = max(1e-300, (s0 >> 11) * 2^-53), u2 = (s1 >> 11) * 2^-53.
__device__ inline void gaussian_pair_f64(std::uint64_t seed, std::size_t idx, double& a, double& b) {
    constexpr double kInv2p53 = 1.0 / 9007199254740992.0;
    constexpr std::uint64_t kGolden = 0x9E3779B97F4A7C15ULL;
    const std::uint64_t r1 = hsk1::splitmix64(seed ^ (static_cast<std::uint64_t>(idx) * kGolden));
    const std::uint64_t r2 = hsk1::splitmix64(seed ^ (static_cast<std::uint64_t>(idx + 1) * kGolden));
    const double u1 = fmax(1e-300, static_cast<double>(r1 >> 11) * kInv2p53);
    const double u2 = static_cast<double>(r2 >> 11) * kInv2p53;
    const double mag = sqrt(-2.0 * log(u1));
    const double ang = 6.28318530717958647692 * u2;
    a = mag * cos(ang);
    b = mag * sin(ang);
}

template <typename T>
__global__ void kernel_fill_gaussian_f64(T* __restrict__ A,
                                         std::size_t total,
                                         std::uint64_t seed) {
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t pair = tid; pair * 2 < total; pair += stride) {
        const std::size_t idx = pair * 2;
        double a, b;
        gaussian_pair_f64(seed, idx, a, b);
        A[idx] = static_cast<T>(a);
        if (idx + 1 < total) A[idx + 1] = static_cast<T>(b);
    }
}

inline unsigned int kernel_grid(std::size_t count) {
    const std::size_t blocks = count / 256 + (count % 256 != 0);
    return static_cast<unsigned int>(std::max<std::size_t>(1, std::min<std::size_t>(blocks, 65535)));
}

// Sets *bad when data[i], or data[i] + plus[i] if plus is given, is not finite.
template <typename T>
__global__ void kernel_flag_nonfinite(const T* data, const T* plus, std::size_t count, int* bad) {
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += stride) {
        if (!isfinite(plus ? data[i] + plus[i] : data[i])) {
            atomicExch(bad, 1);
            return;
        }
    }
}

// Throws unless every entry of data, or of data + plus if plus is given, is finite.
template <typename T>
inline void require_finite(const T* data, const T* plus, std::size_t count, const char* message,
                           cudaStream_t stream) {
    DeviceBuf<int> bad(1);
    bad.zero(stream);
    kernel_flag_nonfinite<T><<<kernel_grid(count), 256, 0, stream>>>(data, plus, count, bad.get());
    HSK_CUDA_CHECK(cudaGetLastError());
    int flag = 0;
    HSK_CUDA_CHECK(cudaMemcpyAsync(&flag, bad.get(), sizeof(flag), cudaMemcpyDeviceToHost, stream));
    HSK_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (flag) throw std::invalid_argument(message);
}

// 64-bit-safe device sum-of-squares accumulator (no 32-bit int overflow, zero host sync)
__global__ void kernel_accum_frob_sq_f64(const double* __restrict__ data,
                                         std::size_t count,
                                         double* __restrict__ d_out) {
    __shared__ double sdata[256];
    double acc = 0.0;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += stride) {
        const double v = data[i];
        acc += v * v;
    }
    sdata[threadIdx.x] = acc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) sdata[threadIdx.x] += sdata[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0 && sdata[0] != 0.0) {
        atomicAdd(d_out, sdata[0]);
    }
}

// 64-bit-safe vector AXPY: y[i] += alpha * x[i] for arbitrary std::size_t count > 2^31
__global__ void kernel_axpy_f64(std::size_t count, double alpha,
                                const double* __restrict__ x,
                                double* __restrict__ y) {
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += stride) {
        y[i] += alpha * x[i];
    }
}

inline void device_axpy_f64(std::size_t count, double alpha,
                            const double* d_x, double* d_y,
                            cudaStream_t stream = 0) {
    if (count == 0 || alpha == 0.0) return;
    const unsigned int blks = static_cast<unsigned int>(
        std::min<std::size_t>((count + 255) / 256, 65535u));
    kernel_axpy_f64<<<std::max(1u, blks), 256, 0, stream>>>(count, alpha, d_x, d_y);
    HSK_CUDA_CHECK(cudaGetLastError());
}

inline double device_frob_norm_f64(const double* d_data, std::size_t count,
                                   cudaStream_t stream = 0) {
    if (count == 0) return 0.0;
    DeviceBuf<double> d_acc(1);
    d_acc.zero(stream);
    const unsigned int blks = static_cast<unsigned int>(
        std::min<std::size_t>((count + 255) / 256, 1024u));
    kernel_accum_frob_sq_f64<<<std::max(1u, blks), 256, 0, stream>>>(d_data, count, d_acc.get());
    HSK_CUDA_CHECK(cudaGetLastError());
    double h_sq = 0.0;
    HSK_CUDA_CHECK(cudaMemcpyAsync(&h_sq, d_acc.get(), sizeof(double), cudaMemcpyDeviceToHost, stream));
    HSK_CUDA_CHECK(cudaStreamSynchronize(stream));
    return std::sqrt(std::max(0.0, h_sq));
}

template <typename T>
__global__ void kernel_extract_upper_f64(const T* __restrict__ A, int lda,
                                         T* __restrict__ R, int r_out, int cols) {
    for (int col = blockIdx.y * blockDim.y + threadIdx.y; col < cols; col += gridDim.y * blockDim.y) {
        for (int row = blockIdx.x * blockDim.x + threadIdx.x; row < r_out; row += gridDim.x * blockDim.x) {
            R[static_cast<std::size_t>(col) * r_out + row] =
                (row <= col) ? A[static_cast<std::size_t>(col) * lda + row] : 0.0;
        }
    }
}

__global__ void kernel_vstack_f64(const double* __restrict__ top, int r_top,
                                  const double* __restrict__ bot, int r_bot,
                                  double* __restrict__ dst, int cols) {
    const int h = r_top + r_bot;
    for (int col = blockIdx.y * blockDim.y + threadIdx.y; col < cols; col += gridDim.y * blockDim.y) {
        for (int row = blockIdx.x * blockDim.x + threadIdx.x; row < h; row += gridDim.x * blockDim.x) {
            const double v = (row < r_top)
                ? top[static_cast<std::size_t>(col) * r_top + row]
                : bot[static_cast<std::size_t>(col) * r_bot + (row - r_top)];
            dst[static_cast<std::size_t>(col) * h + row] = v;
        }
    }
}

// Coalesced shared-memory tiled transpose: col-major A [rows x cols] -> col-major At [cols x rows]
__global__ void kernel_transpose_f64(const double* __restrict__ A, int rows, int cols,
                                     double* __restrict__ At) {
    constexpr int T = 16;
    __shared__ double tile[T][T + 1];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    for (int c0 = blockIdx.y * T; c0 < cols; c0 += gridDim.y * T) {
        for (int r0 = blockIdx.x * T; r0 < rows; r0 += gridDim.x * T) {
            const int r_in = r0 + tx;
            const int c_in = c0 + ty;
            if (r_in < rows && c_in < cols) {
                tile[ty][tx] = A[static_cast<std::size_t>(c_in) * rows + r_in];
            }
            __syncthreads();
            const int c_out = c0 + tx;
            const int r_out = r0 + ty;
            if (c_out < cols && r_out < rows) {
                At[static_cast<std::size_t>(r_out) * cols + c_out] = tile[tx][ty];
            }
            __syncthreads();
        }
    }
}

inline void launch_transpose_f64(const double* d_A, int rows, int cols,
                                 double* d_At, cudaStream_t stream = 0) {
    dim3 blk(16, 16);
    const unsigned int gx = static_cast<unsigned int>(std::min((rows + 15) / 16, 65535));
    const unsigned int gy = static_cast<unsigned int>(std::min((cols + 15) / 16, 65535));
    dim3 grd(std::max(1u, gx), std::max(1u, gy));
    kernel_transpose_f64<<<grd, blk, 0, stream>>>(d_A, rows, cols, d_At);
    HSK_CUDA_CHECK(cudaGetLastError());
}

template <typename T>
__global__ void kernel_symmetrize_f64(T* __restrict__ B, int l) {
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    const std::size_t count = static_cast<std::size_t>(l) * l;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += stride) {
        const std::size_t r = i % l;
        const std::size_t c = i / l;
        if (r >= c) continue;
        const std::size_t j = r * l + c;
        const T v = T(0.5) * B[i] + T(0.5) * B[j];
        B[i] = v;
        B[j] = v;
    }
}

template <typename T>
__global__ void kernel_add_diag_f64(T* __restrict__ B, int l, T jitter) {
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < static_cast<std::size_t>(l); i += stride) {
        B[i * l + i] += jitter;
    }
}

template <typename T>
__global__ void kernel_nystrom_eigs_f64(const T* __restrict__ S,
                                        T* __restrict__ Lambda,
                                        int k, T nu) {
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < static_cast<std::size_t>(k); i += stride) {
        const double s = static_cast<double>(S[i]);
        const double val = s * s - static_cast<double>(nu);
        Lambda[i] = val > 0.0 ? static_cast<T>(val) : T(0);
    }
}

__global__ void kernel_precond_scale_f64(const double* __restrict__ Lambda,
                                         double* __restrict__ t,
                                         int k, double mu, double lam) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < k) {
        const double denom = Lambda[j] + lam;
        t[j] *= (denom > 0.0) ? (mu / denom - 1.0) : 0.0;
    }
}

__global__ void kernel_precond_scale_batched_f64(const double* __restrict__ weights,
                                                 double* __restrict__ T,
                                                 int k, int num_rhs) {
    for (std::size_t j = blockIdx.y * blockDim.y + threadIdx.y;
         j < static_cast<std::size_t>(num_rhs); j += gridDim.y * blockDim.y) {
        for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
             i < static_cast<std::size_t>(k); i += gridDim.x * blockDim.x) {
            T[j * k + i] *= weights[i];
        }
    }
}

// Column-wise dot products: out[j] = dot(A[:, j], B[:, j]) for j in [0, num_rhs).
// Must be launched with blockDim.x == 256.
__global__ void kernel_col_dots_f64(const double* __restrict__ A,
                                    const double* __restrict__ B,
                                    int n, int num_rhs,
                                    double* __restrict__ out) {
    __shared__ double sdata[256];
    for (int j = blockIdx.x; j < num_rhs; j += gridDim.x) {
        const double* a_col = A + static_cast<std::size_t>(j) * n;
        const double* b_col = B + static_cast<std::size_t>(j) * n;
        double acc = 0.0;
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            acc += a_col[i] * b_col[i];
        }
        sdata[threadIdx.x] = acc;
        __syncthreads();
        for (unsigned int s = 128; s > 0; s >>= 1) {
            if (threadIdx.x < s) sdata[threadIdx.x] += sdata[threadIdx.x + s];
            __syncthreads();
        }
        if (threadIdx.x == 0) out[j] = sdata[0];
        __syncthreads();
    }
}

// Column-wise L2 norms: out[j] = ||A[:, j]||_2 for j in [0, num_rhs).
// Must be launched with blockDim.x == 256.
__global__ void kernel_col_norms_f64(const double* __restrict__ A,
                                     int n, int num_rhs,
                                     double* __restrict__ out) {
    __shared__ double sdata[256];
    for (int j = blockIdx.x; j < num_rhs; j += gridDim.x) {
        const double* a_col = A + static_cast<std::size_t>(j) * n;
        double acc = 0.0;
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const double v = a_col[i];
            acc += v * v;
        }
        sdata[threadIdx.x] = acc;
        __syncthreads();
        for (unsigned int s = 128; s > 0; s >>= 1) {
            if (threadIdx.x < s) sdata[threadIdx.x] += sdata[threadIdx.x + s];
            __syncthreads();
        }
        if (threadIdx.x == 0) out[j] = sqrt(sdata[0]);
        __syncthreads();
    }
}

// Refills every column with ctr[col] != 0 of col-major [rows x cols] matrix M with Gaussian entries.
// Seeds as in guarded_orth_against (native/hybrid_sketch.hpp): `base` is already mixed, and the
// second mix keeps an XOR of the same constants from cancelling to the user's seed.
__global__ void kernel_replace_cols_gaussian_f64(double* __restrict__ M,
                                                 int rows, int cols,
                                                 const int* __restrict__ ctr,
                                                 std::uint64_t base, std::uint64_t salt) {
    const std::size_t len = static_cast<std::size_t>(rows);
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (int col = blockIdx.y; col < cols; col += gridDim.y) {
        if (ctr[col] == 0) continue;
        double* col_ptr = M + static_cast<std::size_t>(col) * len;
        const std::uint64_t seed =
            hsk1::splitmix64(base ^ (static_cast<std::uint64_t>(ctr[col]) * salt));
        for (std::size_t pair = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             pair * 2 < len; pair += stride) {
            const std::size_t idx = pair * 2;
            double a, b;
            gaussian_pair_f64(seed, idx, a, b);
            col_ptr[idx] = a;
            if (idx + 1 < len) col_ptr[idx + 1] = b;
        }
    }
}

// Per-column masked PCG Alpha and R update:
//   Alpha[:, j] += step[j] * P[:, j],  R[:, j] -= step[j] * Ap[:, j]  for active[j] != 0.
__global__ void kernel_batched_pcg_step_alpha_r_f64(
        int n, int num_rhs,
        const int*    __restrict__ active,
        const double* __restrict__ step,
        const double* __restrict__ P,
        const double* __restrict__ Ap,
        double*       __restrict__ Alpha,
        double*       __restrict__ R) {
    for (int j = blockIdx.y; j < num_rhs; j += gridDim.y) {
        if (active[j] == 0) continue;
        const double a = step[j];
        const std::size_t off = static_cast<std::size_t>(j) * n;
        const double* p_col  = P  + off;
        const double* ap_col = Ap + off;
        double* alpha_col    = Alpha + off;
        double* r_col        = R     + off;
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
             i += gridDim.x * blockDim.x) {
            alpha_col[i] += a * p_col[i];
            r_col[i]     -= a * ap_col[i];
        }
    }
}

// Per-column masked PCG direction update:
//   P[:, j] = Z[:, j] + beta[j] * P[:, j]  for active[j] != 0.
__global__ void kernel_batched_pcg_update_p_f64(
        int n, int num_rhs,
        const int*    __restrict__ active,
        const double* __restrict__ beta,
        const double* __restrict__ Z,
        double*       __restrict__ P) {
    for (int j = blockIdx.y; j < num_rhs; j += gridDim.y) {
        if (active[j] == 0) continue;
        const double b = beta[j];
        const std::size_t off = static_cast<std::size_t>(j) * n;
        const double* z_col = Z + off;
        double* p_col       = P + off;
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
             i += gridDim.x * blockDim.x) {
            p_col[i] = z_col[i] + b * p_col[i];
        }
    }
}

// 64-bit-safe atomic COO pre-validation kernel (zero mutation on bad input).
// Uses unsigned long long (never uint64_t) for Linux/Windows nvcc atomicMin portability.
// Templated over IT in {int32_t, int64_t} and ValT in {float, double}; also rejects
// non-finite v * scale (even when scale == 0.0 the raw value must be finite).
template <typename IT, typename ValT>
__global__ void kernel_validate_coo(const IT*   __restrict__ rows,
                                    const IT*   __restrict__ cols,
                                    const ValT* __restrict__ vals,
                                    std::size_t nnz,
                                    std::int64_t m, std::int64_t n, double scale,
                                    unsigned long long* __restrict__ d_bad_oob,
                                    unsigned long long* __restrict__ d_bad_nan) {
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t e = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         e < nnz; e += stride) {
        const std::int64_t r = static_cast<std::int64_t>(rows[e]);
        const std::int64_t c = static_cast<std::int64_t>(cols[e]);
        if (r < 0 || r >= m || c < 0 || c >= n) {
            atomicMin(d_bad_oob, static_cast<unsigned long long>(e));
        }
        const double v = static_cast<double>(vals[e]);
        if (!isfinite(v) || !isfinite(v * scale)) {
            atomicMin(d_bad_nan, static_cast<unsigned long long>(e));
        }
    }
}

// Reads back two atomicMin flags and throws (out_of_range wins ties, matching CPU scan order).
inline void throw_on_bad_flags(const unsigned long long* d_bad, cudaStream_t stream,
                               const char* what_oob, const char* what_nan) {
    unsigned long long h_bad[2] = {~0ULL, ~0ULL};
    HSK_CUDA_CHECK(cudaMemcpyAsync(h_bad, d_bad, sizeof(unsigned long long) * 2,
                                   cudaMemcpyDeviceToHost, stream));
    HSK_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (h_bad[0] != ~0ULL && (h_bad[1] == ~0ULL || h_bad[0] <= h_bad[1])) {
        throw std::out_of_range(std::string(what_oob) + " at e=" + std::to_string(h_bad[0]));
    }
    if (h_bad[1] != ~0ULL) {
        throw std::invalid_argument(std::string(what_nan) + " at e=" + std::to_string(h_bad[1]));
    }
}

template <typename IT, typename ValT>
inline void validate_coo(const IT* d_rows, const IT* d_cols, const ValT* d_vals,
                         std::size_t nnz, std::int64_t m, std::int64_t n,
                         double scale = 1.0, cudaStream_t stream = 0) {
    if (m < 1 || n < 1) {
        throw std::invalid_argument("validate_coo: m and n must be >= 1");
    }
    if (nnz == 0) return;
    if (!d_rows || !d_cols || !d_vals) {
        throw std::invalid_argument("validate_coo: null device pointer");
    }
    DeviceBuf<unsigned long long> d_bad(2);
    HSK_CUDA_CHECK(cudaMemsetAsync(d_bad.get(), 0xFF, sizeof(unsigned long long) * 2, stream));
    const unsigned int blocks = static_cast<unsigned int>(
        std::min<std::size_t>((nnz + 255) / 256, 65535u));
    kernel_validate_coo<IT, ValT><<<std::max(1u, blocks), 256, 0, stream>>>(
        d_rows, d_cols, d_vals, nnz, m, n, scale, d_bad.get(), d_bad.get() + 1);
    HSK_CUDA_CHECK(cudaGetLastError());
    throw_on_bad_flags(d_bad.get(), stream,
                       "update_coo: index outside [0, m) x [0, n)",
                       "update_coo: non-finite value");
}

__global__ void kernel_scale_cols_inv_f64(double* __restrict__ M, int mr, int k,
                                          const double* __restrict__ S, double eps) {
    for (int c = blockIdx.y * blockDim.y + threadIdx.y; c < k; c += gridDim.y * blockDim.y) {
        const double s = S[c];
        const double inv = (s > eps) ? (1.0 / s) : 0.0;
        for (int r = blockIdx.x * blockDim.x + threadIdx.x; r < mr; r += gridDim.x * blockDim.x) {
            M[static_cast<std::size_t>(c) * mr + r] *= inv;
        }
    }
}

// Preallocated, RAII, ZERO-SYNC QR workspace for hot streaming loops (Streaming TSQR)
struct ReusableQrWorkspace {
    DeviceBuf<double> d_work;
    DeviceBuf<double> d_tau;
    DeviceBuf<int>    d_info;
    int               lwork = 0;
    int               max_k = 0;
    int               info_capacity = 0;
    int               info_cursor = 0;
    bool              need_q_ = false;

    void init(cusolverDnHandle_t solver, int max_m, int max_n, bool need_q,
              int max_num_tiles = 1, cudaStream_t stream = 0) {
        if (max_m < 1 || max_n < 1 || max_num_tiles < 1) {
            throw std::invalid_argument("ReusableQrWorkspace::init: dimensions and max_num_tiles must be >= 1");
        }
        max_k = std::min(max_m, max_n);
        need_q_ = need_q;
        d_tau.alloc(static_cast<std::size_t>(std::max(1, max_k)));

        info_capacity = std::max(1, max_num_tiles * (need_q ? 2 : 1));
        info_cursor = 0;
        d_info.alloc(static_cast<std::size_t>(info_capacity));
        d_info.zero(stream);

        DeviceBuf<double> d_dummy(1);
        int lwork_qr = 0, lwork_q = 0;
        HSK_CUSOLVER_CHECK(cusolverDnDgeqrf_bufferSize(
            solver, max_m, max_n, d_dummy.get(), max_m, &lwork_qr));
        if (need_q) {
            HSK_CUSOLVER_CHECK(cusolverDnDorgqr_bufferSize(
                solver, max_m, max_k, max_k, d_dummy.get(), max_m, d_tau.get(), &lwork_q));
        }
        lwork = std::max(1, std::max(lwork_qr, lwork_q));
        d_work.alloc(static_cast<std::size_t>(lwork));
    }

    void qr_async(cusolverDnHandle_t solver, double* d_A, int m, int n,
                  bool form_q, double* d_R_out, cudaStream_t stream) {
        if (form_q && !need_q_) {
            throw std::invalid_argument("ReusableQrWorkspace::qr_async: form_q=true requires init(..., need_q=true)");
        }
        const int slots_needed = form_q ? 2 : 1;
        if (info_cursor + slots_needed > info_capacity) {
            throw std::out_of_range("ReusableQrWorkspace::qr_async: d_info capacity (" +
                                    std::to_string(info_capacity) + ") exceeded");
        }
        const int k = std::min(m, n);
        int* slot_qrf   = d_info.get() + info_cursor++;
        int* slot_orgqr = form_q ? (d_info.get() + info_cursor++) : nullptr;

        HSK_CUSOLVER_CHECK(cusolverDnSetStream(solver, stream));
        HSK_CUSOLVER_CHECK(cusolverDnDgeqrf(
            solver, m, n, d_A, m, d_tau.get(),
            d_work.get(), lwork, slot_qrf));
        if (d_R_out) {
            dim3 blk(16, 16);
            const unsigned int gx = static_cast<unsigned int>(std::min((k + 15) / 16, 65535));
            const unsigned int gy = static_cast<unsigned int>(std::min((n + 15) / 16, 65535));
            dim3 grd(std::max(1u, gx), std::max(1u, gy));
            kernel_extract_upper_f64<<<grd, blk, 0, stream>>>(d_A, m, d_R_out, k, n);
            HSK_CUDA_CHECK(cudaGetLastError());
        }
        if (form_q) {
            HSK_CUSOLVER_CHECK(cusolverDnDorgqr(
                solver, m, k, k, d_A, m, d_tau.get(),
                d_work.get(), lwork, slot_orgqr));
        }
    }

    void check_all_info(cudaStream_t stream = 0) const {
        if (info_cursor == 0) return;
        std::vector<int> h_info(static_cast<std::size_t>(info_cursor));
        HSK_CUDA_CHECK(cudaMemcpyAsync(h_info.data(), d_info.get(),
                                       sizeof(int) * static_cast<std::size_t>(info_cursor),
                                       cudaMemcpyDeviceToHost, stream));
        HSK_CUDA_CHECK(cudaStreamSynchronize(stream));
        for (int i = 0; i < info_cursor; ++i) {
            if (h_info[i] != 0) {
                throw std::runtime_error("cuSOLVER QR failed at op " +
                    std::to_string(i) + " with info = " + std::to_string(h_info[i]));
            }
        }
    }
};

inline void qr_inplace_f64(cusolverDnHandle_t solver, double* d_A, int m, int n,
                           bool form_q, double* d_R_out = nullptr,
                           cudaStream_t stream = 0) {
    ReusableQrWorkspace ws;
    ws.init(solver, m, n, form_q, 1, stream);
    ws.qr_async(solver, d_A, m, n, form_q, d_R_out, stream);
    ws.check_all_info(stream);
}

inline void small_svd_f64(cusolverDnHandle_t solver, double* d_A, int m, int n,
                          double* d_U, double* d_S, double* d_Vt,
                          cudaStream_t stream = 0) {
    if (m < 1 || n < 1) throw std::invalid_argument("small_svd_f64 requires m >= 1 and n >= 1");
    if (m < n) throw std::invalid_argument("small_svd_f64 requires m >= n");
    HSK_CUSOLVER_CHECK(cusolverDnSetStream(solver, stream));

    int lwork = 0;
    HSK_CUSOLVER_CHECK(cusolverDnDgesvd_bufferSize(solver, m, n, &lwork));
    DeviceBuf<double> d_work(static_cast<std::size_t>(std::max(1, lwork)));
    DeviceBuf<double> d_rwork(static_cast<std::size_t>(std::max(1, 5 * n)));
    DeviceBuf<int>    d_info(1);

    HSK_CUSOLVER_CHECK(cusolverDnDgesvd(
        solver, 'S', 'S', m, n, d_A, m, d_S, d_U, m, d_Vt, n,
        d_work.get(), lwork, d_rwork.get(), d_info.get()));

    int h_info = 0;
    HSK_CUDA_CHECK(cudaMemcpyAsync(&h_info, d_info.get(), sizeof(int), cudaMemcpyDeviceToHost, stream));
    HSK_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (h_info != 0) {
        throw std::runtime_error("cuSOLVER Dgesvd failed with info = " + std::to_string(h_info));
    }
}

}  // namespace detail

// =============================================================================
//  SECTION 3: Track 3.3 & Track 4 — Fused Shared-Memory FWHT, Row-Chunked
//             Transpose-Free HSK1 GPU Sketch, Warp-Per-Nonzero COO Kernel,
//             and Guarded HSK2 Pure SparseStack (FP64 Turnstile)
// =============================================================================

__global__ void kernel_srht_fused_sram_f64(const double* __restrict__ d_Z,
                                           int rows, int N,
                                           const double* __restrict__ d_signs,
                                           const std::uint32_t* __restrict__ d_samples,
                                           int l, double scale,
                                           double* __restrict__ d_Yt,
                                           bool accumulate) {
    extern __shared__ double sbuf[];
    const int half = N >> 1;

    for (int r = blockIdx.x; r < rows; r += gridDim.x) {
        const double* zrow = d_Z + static_cast<std::size_t>(r) * N;
        for (int c = threadIdx.x; c < N; c += blockDim.x) {
            sbuf[c] = zrow[c] * d_signs[c];
        }
        __syncthreads();

        for (int stage = 0, h = 1; h < N; ++stage, h <<= 1) {
            for (int p = threadIdx.x; p < half; p += blockDim.x) {
                const int i0 = ((p >> stage) << (stage + 1)) | (p & (h - 1));
                const int i1 = i0 + h;
                const double a = sbuf[i0];
                const double b = sbuf[i1];
                sbuf[i0] = a + b;
                sbuf[i1] = a - b;
            }
            __syncthreads();
        }

        double* dst = d_Yt + static_cast<std::size_t>(r) * l;
        for (int t = threadIdx.x; t < l; t += blockDim.x) {
            const double val = scale * sbuf[d_samples[t]];
            if (accumulate) dst[t] += val;
            else            dst[t]  = val;
        }
        __syncthreads();
    }
}

__global__ void kernel_fwht_global_stage_f64(double* __restrict__ d_buf,
                                             int rows, int N, int stage, int h) {
    const int half = N >> 1;
    for (int r = blockIdx.x; r < rows; r += gridDim.x) {
        double* x = d_buf + static_cast<std::size_t>(r) * N;
        for (int p = blockIdx.y * blockDim.x + threadIdx.x; p < half; p += gridDim.y * blockDim.x) {
            const int i0 = ((p >> stage) << (stage + 1)) | (p & (h - 1));
            const int i1 = i0 + h;
            const double a = x[i0];
            const double b = x[i1];
            x[i0] = a + b;
            x[i1] = a - b;
        }
    }
}

__global__ void kernel_srht_prep_f64(const double* __restrict__ d_Z,
                                     const double* __restrict__ d_signs,
                                     double* __restrict__ d_buf,
                                     int rows, int N) {
    for (int r = blockIdx.x; r < rows; r += gridDim.x) {
        const std::size_t base = static_cast<std::size_t>(r) * N;
        for (int c = blockIdx.y * blockDim.x + threadIdx.x; c < N; c += gridDim.y * blockDim.x) {
            d_buf[base + c] = d_Z[base + c] * d_signs[c];
        }
    }
}

__global__ void kernel_srht_gather_f64(const double* __restrict__ d_buf,
                                       const std::uint32_t* __restrict__ d_samples,
                                       int rows, int N, int l, double scale,
                                       double* __restrict__ d_Yt, bool accumulate) {
    for (int r = blockIdx.x; r < rows; r += gridDim.x) {
        const double* src = d_buf + static_cast<std::size_t>(r) * N;
        double* dst = d_Yt + static_cast<std::size_t>(r) * l;
        for (int t = blockIdx.y * blockDim.x + threadIdx.x; t < l; t += gridDim.y * blockDim.x) {
            const double val = scale * src[d_samples[t]];
            if (accumulate) dst[t] += val;
            else            dst[t]  = val;
        }
    }
}

// CountSketch scatter for dense row-major A [rows x n] -> Z [rows x N]
__global__ void kernel_countsketch_dense_f64(const double* __restrict__ A,
                                             int rows, int n, int N,
                                             bool use_cs, std::uint64_t hash_seed,
                                             double* __restrict__ Z) {
    for (int r = blockIdx.x; r < rows; r += gridDim.x) {
        const double* arow = A + static_cast<std::size_t>(r) * n;
        double* zrow = Z + static_cast<std::size_t>(r) * N;
        for (int j = blockIdx.y * blockDim.x + threadIdx.x; j < n; j += gridDim.y * blockDim.x) {
            const double v = arow[j];
            if (!use_cs) {
                zrow[j] = v;
            } else {
                const std::uint64_t h = hsk1::splitmix64(
                    hash_seed ^ (static_cast<std::uint64_t>(j) * 0x9E3779B97F4A7C15ULL));
                const std::uint32_t bkt = static_cast<std::uint32_t>(
                    ((h >> 32) * static_cast<std::uint64_t>(N)) >> 32);
                const double sg = (h & 1u) ? -1.0 : 1.0;
                atomicAdd(&zrow[bkt], sg * v);
            }
        }
    }
}

// Transpose-free CountSketch scatter along rows of A [m x n] for column chunk [c0, c0+bc):
//   Reads A[r, c0 + cl] coalesced along cl, hashes r ONCE per row (uniform across warp),
//   writes coalesced into Z_T [N x bc] row-major (= [bc x N] col-major).
//   Eliminates allocating an O(m*n) transpose buffer for Psi * A!
__global__ void kernel_countsketch_dense_T_f64(const double* __restrict__ A,
                                               int m, int n, int c0, int bc, int N,
                                               bool use_cs, std::uint64_t hash_seed,
                                               double* __restrict__ Z_T) {
    for (int r = blockIdx.x; r < m; r += gridDim.x) {
        std::uint32_t bkt = static_cast<std::uint32_t>(r);
        double sg = 1.0;
        if (use_cs) {
            const std::uint64_t h = hsk1::splitmix64(
                hash_seed ^ (static_cast<std::uint64_t>(r) * 0x9E3779B97F4A7C15ULL));
            bkt = static_cast<std::uint32_t>(
                ((h >> 32) * static_cast<std::uint64_t>(N)) >> 32);
            sg = (h & 1u) ? -1.0 : 1.0;
        }
        const double* arow = A + static_cast<std::size_t>(r) * n + c0;
        double* zrow = Z_T + static_cast<std::size_t>(bkt) * bc;
        for (int cl = blockIdx.y * blockDim.x + threadIdx.x; cl < bc; cl += gridDim.y * blockDim.x) {
            const double v = arow[cl];
            if (!use_cs) {
                zrow[cl] = v;
            } else {
                atomicAdd(&zrow[cl], sg * v);
            }
        }
    }
}

// Warp-per-nonzero HSK1 turnstile COO update kernel (FP64 atomicAdd, scale = -1.0 exact)
// Zero __syncthreads(), zero shared memory: lane 0 hashes and broadcasts via __shfl_sync!
// Templated over IT in {int32_t, int64_t} and ValT in {float, double}; state is always FP64.
template <typename IT, typename ValT>
__global__ void kernel_hsk1_update_coo(
        const IT*   __restrict__ rows,
        const IT*   __restrict__ cols,
        const ValT* __restrict__ vals,
        std::size_t nnz, double global_scale,
        int l, int N_om, bool cs_om, std::uint64_t hseed_om, double scale_om,
        const double* __restrict__ d_om, const std::uint32_t* __restrict__ smp_om,
        double* __restrict__ d_Yt,
        int s, int N_psi, bool cs_psi, std::uint64_t hseed_psi, double scale_psi,
        const double* __restrict__ d_psi, const std::uint32_t* __restrict__ smp_psi,
        double* __restrict__ d_W) {
    constexpr unsigned int kFullMask = 0xFFFFFFFFu;
    const int lane = threadIdx.x & 31;
    const std::size_t warp_id =
        (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const std::size_t total_warps =
        (static_cast<std::size_t>(gridDim.x) * blockDim.x) >> 5;

    for (std::size_t e = warp_id; e < nnz; e += total_warps) {
        long long i_ll = 0, j_ll = 0;
        unsigned int b_om = 0, b_psi = 0;
        double w_om = 0.0, w_psi = 0.0;

        if (lane == 0) {
            const std::int64_t i = static_cast<std::int64_t>(rows[e]);
            const std::int64_t j = static_cast<std::int64_t>(cols[e]);
            const double v = static_cast<double>(vals[e]) * global_scale;
            i_ll = static_cast<long long>(i);
            j_ll = static_cast<long long>(j);

            b_om = static_cast<unsigned int>(j);
            double sg_om = 1.0;
            if (cs_om) {
                const std::uint64_t h = hsk1::splitmix64(
                    hseed_om ^ (static_cast<std::uint64_t>(j) * 0x9E3779B97F4A7C15ULL));
                b_om  = static_cast<unsigned int>(((h >> 32) * static_cast<std::uint64_t>(N_om)) >> 32);
                sg_om = (h & 1u) ? -1.0 : 1.0;
            }
            w_om = v * sg_om * d_om[b_om] * scale_om;

            b_psi = static_cast<unsigned int>(i);
            double sg_psi = 1.0;
            if (cs_psi) {
                const std::uint64_t h = hsk1::splitmix64(
                    hseed_psi ^ (static_cast<std::uint64_t>(i) * 0x9E3779B97F4A7C15ULL));
                b_psi  = static_cast<unsigned int>(((h >> 32) * static_cast<std::uint64_t>(N_psi)) >> 32);
                sg_psi = (h & 1u) ? -1.0 : 1.0;
            }
            w_psi = v * sg_psi * d_psi[b_psi] * scale_psi;
        }

        i_ll  = __shfl_sync(kFullMask, i_ll,  0);
        j_ll  = __shfl_sync(kFullMask, j_ll,  0);
        b_om  = __shfl_sync(kFullMask, b_om,  0);
        w_om  = __shfl_sync(kFullMask, w_om,  0);
        b_psi = __shfl_sync(kFullMask, b_psi, 0);
        w_psi = __shfl_sync(kFullMask, w_psi, 0);

        double* y_col = d_Yt + static_cast<std::size_t>(i_ll) * l;
        for (int t = lane; t < l; t += 32) {
            const int par = __popc(b_om & smp_om[t]) & 1;
            atomicAdd(&y_col[t], par ? -w_om : w_om);
        }

        double* w_col = d_W + static_cast<std::size_t>(j_ll) * s;
        for (int t = lane; t < s; t += 32) {
            const int par = __popc(b_psi & smp_psi[t]) & 1;
            atomicAdd(&w_col[t], par ? -w_psi : w_psi);
        }
    }
}

// -----------------------------------------------------------------------------
// Warp-cooperative single-entry HSK1 accumulation shared by the CSR and dense-block
// kernels. All 32 lanes compute the (cheap) hash redundantly, so no shuffles are
// needed. `y_col` belongs exclusively to the calling warp (one row per warp), so it
// is updated without atomics; W columns are shared across rows and use atomicAdd.
// -----------------------------------------------------------------------------
struct Hsk1DeviceSide {
    int dim;              // l (Omega) or s (Psi)
    int N;
    bool cs;
    std::uint64_t hseed;
    double scale;
    const double* d_signs;
    const std::uint32_t* d_samples;
};

__device__ __forceinline__ void hsk1_locate(const Hsk1DeviceSide& sd, std::int64_t j,
                                            unsigned int& bkt, double& sg) {
    bkt = static_cast<unsigned int>(j);
    sg = 1.0;
    if (sd.cs) {
        const std::uint64_t h = hsk1::splitmix64(
            sd.hseed ^ (static_cast<std::uint64_t>(j) * 0x9E3779B97F4A7C15ULL));
        bkt = static_cast<unsigned int>(((h >> 32) * static_cast<std::uint64_t>(sd.N)) >> 32);
        sg = (h & 1u) ? -1.0 : 1.0;
    }
}

__device__ __forceinline__ void hsk1_add_bucket(const Hsk1DeviceSide& sd, unsigned int bkt,
                                                double w, double* __restrict__ dst,
                                                int lane, bool atomic) {
    for (int t = lane; t < sd.dim; t += 32) {
        const int par = __popc(bkt & sd.d_samples[t]) & 1;
        const double val = par ? -w : w;
        if (atomic) atomicAdd(&dst[t], val);
        else        dst[t] += val;
    }
}

// Warp-per-row CSR turnstile update: entry (i, indices[p]) += scale * data[p].
template <typename IT, typename ValT>
__global__ void kernel_hsk1_update_csr(const IT* __restrict__ indptr,
                                       const IT* __restrict__ indices,
                                       const ValT* __restrict__ data,
                                       std::int64_t m, std::int64_t row_offset,
                                       double global_scale,
                                       Hsk1DeviceSide om, double* __restrict__ d_Yt,
                                       Hsk1DeviceSide psi, double* __restrict__ d_W) {
    const int lane = threadIdx.x & 31;
    const std::int64_t warp_id =
        static_cast<std::int64_t>((static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5);
    const std::int64_t total_warps =
        static_cast<std::int64_t>((static_cast<std::size_t>(gridDim.x) * blockDim.x) >> 5);
    for (std::int64_t i = warp_id; i < m; i += total_warps) {
        const std::int64_t b = static_cast<std::int64_t>(indptr[i]);
        const std::int64_t e = static_cast<std::int64_t>(indptr[i + 1]);
        if (b == e) continue;
        unsigned int b_psi; double sg_psi;
        const std::int64_t global_i = row_offset + i;
        hsk1_locate(psi, global_i, b_psi, sg_psi);
        const double psi_base = sg_psi * psi.d_signs[b_psi] * psi.scale;
        double* y_col = d_Yt + static_cast<std::size_t>(global_i) * om.dim;
        for (std::int64_t p = b; p < e; ++p) {
            const std::int64_t j = static_cast<std::int64_t>(indices[p]);
            const double v = static_cast<double>(data[p]) * global_scale;
            if (v == 0.0) continue;
            unsigned int b_om; double sg_om;
            hsk1_locate(om, j, b_om, sg_om);
            hsk1_add_bucket(om, b_om, v * sg_om * om.d_signs[b_om] * om.scale, y_col, lane, false);
            hsk1_add_bucket(psi, b_psi, v * psi_base,
                            d_W + static_cast<std::size_t>(j) * psi.dim, lane, true);
        }
    }
}

struct SparseStackDeviceSide {
    int dim;
    int zeta;
    std::uint64_t seed;
};

__device__ __forceinline__ void sparse_stack_locate(
        SparseStackDeviceSide side, std::int64_t input,
        std::uint32_t* indices, double* signs) {
    const std::uint64_t q = static_cast<std::uint64_t>(side.dim / side.zeta);
    const std::uint64_t rem = static_cast<std::uint64_t>(side.dim % side.zeta);
    const double scale = 1.0 / sqrt(static_cast<double>(side.zeta));
    const std::uint64_t jg = static_cast<std::uint64_t>(input) * 0x9E3779B97F4A7C15ULL;
    std::uint32_t offset = 0;
    for (int pair = 0; pair < side.zeta / 2; ++pair) {
        const std::uint64_t word = hsk1::splitmix64(side.seed ^ (jg + static_cast<std::uint64_t>(pair)));
        const std::uint32_t low = static_cast<std::uint32_t>(word);
        const std::uint32_t high = static_cast<std::uint32_t>(word >> 32);
        const int t0 = pair * 2;
        const int t1 = t0 + 1;
        const std::uint64_t b0 = q + (static_cast<std::uint64_t>(t0) < rem ? 1ULL : 0ULL);
        const std::uint64_t b1 = q + (static_cast<std::uint64_t>(t1) < rem ? 1ULL : 0ULL);
        indices[t0] = offset + static_cast<std::uint32_t>((static_cast<std::uint64_t>(low) * b0) >> 32);
        signs[t0] = (low & 1U) ? -scale : scale;
        offset += static_cast<std::uint32_t>(b0);
        indices[t1] = offset + static_cast<std::uint32_t>((static_cast<std::uint64_t>(high) * b1) >> 32);
        signs[t1] = (high & 1U) ? -scale : scale;
        offset += static_cast<std::uint32_t>(b1);
    }
}

template <typename IT, typename ValT>
__global__ void kernel_sparsestack_update_coo(
        const IT* __restrict__ rows, const IT* __restrict__ cols,
        const ValT* __restrict__ vals, std::size_t nnz, double global_scale,
        int l, int s, SparseStackDeviceSide om, SparseStackDeviceSide psi,
        double* __restrict__ d_Yt, double* __restrict__ d_W) {
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t e = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         e < nnz; e += stride) {
        const std::int64_t i = static_cast<std::int64_t>(rows[e]);
        const std::int64_t j = static_cast<std::int64_t>(cols[e]);
        const double v = static_cast<double>(vals[e]) * global_scale;
        if (v == 0.0) continue;
        std::uint32_t om_idx[6], psi_idx[6];
        double om_sign[6], psi_sign[6];
        sparse_stack_locate(om, j, om_idx, om_sign);
        sparse_stack_locate(psi, i, psi_idx, psi_sign);
        double* yt_row = d_Yt + static_cast<std::size_t>(i) * l;
        double* w_col = d_W + static_cast<std::size_t>(j) * s;
        for (int z = 0; z < om.zeta; ++z) atomicAdd(yt_row + om_idx[z], v * om_sign[z]);
        for (int z = 0; z < psi.zeta; ++z) atomicAdd(w_col + psi_idx[z], v * psi_sign[z]);
    }
}

template <typename IT, typename ValT>
__global__ void kernel_sparsestack_update_csr(
        const IT* __restrict__ indptr, const IT* __restrict__ indices,
        const ValT* __restrict__ vals, std::int64_t rows, std::int64_t row_offset,
        double global_scale, int l, int s, SparseStackDeviceSide om,
        SparseStackDeviceSide psi, double* __restrict__ d_Yt, double* __restrict__ d_W) {
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t r = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         r < rows; r += stride) {
        const std::int64_t global_i = row_offset + r;
        std::uint32_t psi_idx[6];
        double psi_sign[6];
        sparse_stack_locate(psi, global_i, psi_idx, psi_sign);
        double* yt_row = d_Yt + static_cast<std::size_t>(global_i) * l;
        for (std::int64_t p = static_cast<std::int64_t>(indptr[r]);
             p < static_cast<std::int64_t>(indptr[r + 1]); ++p) {
            const std::int64_t j = static_cast<std::int64_t>(indices[p]);
            const double v = static_cast<double>(vals[p]) * global_scale;
            if (v == 0.0) continue;
            std::uint32_t om_idx[6];
            double om_sign[6];
            sparse_stack_locate(om, j, om_idx, om_sign);
            double* w_col = d_W + static_cast<std::size_t>(j) * s;
            for (int z = 0; z < om.zeta; ++z) atomicAdd(yt_row + om_idx[z], v * om_sign[z]);
            for (int z = 0; z < psi.zeta; ++z) atomicAdd(w_col + psi_idx[z], v * psi_sign[z]);
        }
    }
}

template <typename ValT>
__global__ void kernel_sparsestack_update_dense_block(
        const ValT* __restrict__ data, std::int64_t bm, std::int64_t bn,
        std::int64_t row_stride, std::int64_t col_stride,
        std::int64_t row_offset, std::int64_t col_offset, double global_scale,
        int l, int s, SparseStackDeviceSide om, SparseStackDeviceSide psi,
        double* __restrict__ d_Yt, double* __restrict__ d_W) {
    const std::size_t total = static_cast<std::size_t>(bm) * static_cast<std::size_t>(bn);
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t e = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         e < total; e += stride) {
        const std::int64_t r = static_cast<std::int64_t>(e / static_cast<std::size_t>(bn));
        const std::int64_t c = static_cast<std::int64_t>(e % static_cast<std::size_t>(bn));
        const std::int64_t i = row_offset + r;
        const std::int64_t j = col_offset + c;
        const double v = static_cast<double>(data[r * row_stride + c * col_stride]) * global_scale;
        if (v == 0.0) continue;
        std::uint32_t om_idx[6], psi_idx[6];
        double om_sign[6], psi_sign[6];
        sparse_stack_locate(om, j, om_idx, om_sign);
        sparse_stack_locate(psi, i, psi_idx, psi_sign);
        double* yt_row = d_Yt + static_cast<std::size_t>(i) * l;
        double* w_col = d_W + static_cast<std::size_t>(j) * s;
        for (int z = 0; z < om.zeta; ++z) atomicAdd(yt_row + om_idx[z], v * om_sign[z]);
        for (int z = 0; z < psi.zeta; ++z) atomicAdd(w_col + psi_idx[z], v * psi_sign[z]);
    }
}

__global__ void kernel_sparsestack_apply_dense(
        const double* __restrict__ Q, std::int64_t rows, int cols,
        SparseStackDeviceSide psi, double* __restrict__ out) {
    const std::size_t total = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t e = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         e < total; e += stride) {
        const std::int64_t r = static_cast<std::int64_t>(e % static_cast<std::size_t>(rows));
        const int c = static_cast<int>(e / static_cast<std::size_t>(rows));
        std::uint32_t indices[6];
        double signs[6];
        sparse_stack_locate(psi, r, indices, signs);
        const double value = Q[e];
        for (int z = 0; z < psi.zeta; ++z)
            atomicAdd(out + static_cast<std::size_t>(c) * psi.dim + indices[z], value * signs[z]);
    }
}

// Warp-per-row strided dense sub-block update:
//   A[row_offset + r, col_offset + c] += scale * D[r * row_stride + c * col_stride].
template <typename ValT>
__global__ void kernel_hsk1_update_dense_block(const ValT* __restrict__ D,
                                               std::int64_t bm, std::int64_t bn,
                                               std::int64_t row_stride, std::int64_t col_stride,
                                               std::int64_t row_offset, std::int64_t col_offset,
                                               double global_scale,
                                               Hsk1DeviceSide om, double* __restrict__ d_Yt,
                                               Hsk1DeviceSide psi, double* __restrict__ d_W) {
    const int lane = threadIdx.x & 31;
    const std::int64_t warp_id =
        static_cast<std::int64_t>((static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5);
    const std::int64_t total_warps =
        static_cast<std::int64_t>((static_cast<std::size_t>(gridDim.x) * blockDim.x) >> 5);
    for (std::int64_t r = warp_id; r < bm; r += total_warps) {
        const std::int64_t i = row_offset + r;
        unsigned int b_psi; double sg_psi;
        hsk1_locate(psi, i, b_psi, sg_psi);
        const double psi_base = sg_psi * psi.d_signs[b_psi] * psi.scale;
        double* y_col = d_Yt + static_cast<std::size_t>(i) * om.dim;
        const ValT* drow = D + r * row_stride;
        for (std::int64_t c = 0; c < bn; ++c) {
            const double v = static_cast<double>(drow[c * col_stride]) * global_scale;
            if (v == 0.0) continue;
            const std::int64_t j = col_offset + c;
            unsigned int b_om; double sg_om;
            hsk1_locate(om, j, b_om, sg_om);
            hsk1_add_bucket(om, b_om, v * sg_om * om.d_signs[b_om] * om.scale, y_col, lane, false);
            hsk1_add_bucket(psi, b_psi, v * psi_base,
                            d_W + static_cast<std::size_t>(j) * psi.dim, lane, true);
        }
    }
}

// Atomic CSR pre-validation: structure (indptr monotone, indptr[0]==0, indptr[m]==nnz),
// column bounds, and finiteness of data and data*scale. flags[0] = first OOB index position,
// flags[1] = first non-finite position, flags[2] = first structural violation row.
template <typename IT, typename ValT>
__global__ void kernel_validate_csr(const IT* __restrict__ indptr,
                                    const IT* __restrict__ indices,
                                    const ValT* __restrict__ data,
                                    std::int64_t m, std::int64_t n, std::size_t nnz, double scale,
                                    unsigned long long* __restrict__ flags) {
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = tid; i < static_cast<std::size_t>(m); i += stride) {
        if (static_cast<std::int64_t>(indptr[i + 1]) < static_cast<std::int64_t>(indptr[i])) {
            atomicMin(&flags[2], static_cast<unsigned long long>(i));
        }
    }
    if (tid == 0) {
        if (static_cast<std::int64_t>(indptr[0]) != 0 ||
            static_cast<std::int64_t>(indptr[m]) != static_cast<std::int64_t>(nnz)) {
            atomicMin(&flags[2], 0ULL);
        }
    }
    for (std::size_t p = tid; p < nnz; p += stride) {
        const std::int64_t c = static_cast<std::int64_t>(indices[p]);
        if (c < 0 || c >= n) atomicMin(&flags[0], static_cast<unsigned long long>(p));
        const double v = static_cast<double>(data[p]);
        if (!isfinite(v) || !isfinite(v * scale)) atomicMin(&flags[1], static_cast<unsigned long long>(p));
    }
}

template <typename ValT>
__global__ void kernel_validate_dense_block(const ValT* __restrict__ D,
                                            std::int64_t bm, std::int64_t bn,
                                            std::int64_t row_stride, std::int64_t col_stride,
                                            double scale, unsigned long long* __restrict__ flag) {
    const std::size_t total = static_cast<std::size_t>(bm) * static_cast<std::size_t>(bn);
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t e = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         e < total; e += stride) {
        const std::int64_t r = static_cast<std::int64_t>(e / static_cast<std::size_t>(bn));
        const std::int64_t c = static_cast<std::int64_t>(e % static_cast<std::size_t>(bn));
        const double v = static_cast<double>(D[r * row_stride + c * col_stride]);
        if (!isfinite(v) || !isfinite(v * scale)) atomicMin(flag, static_cast<unsigned long long>(e));
    }
}

// Device-resident FP64 merge with fused validation-free add (params checked on host).
__global__ void kernel_add_f64(std::size_t count, const double* __restrict__ src,
                               double* __restrict__ dst) {
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += stride) {
        dst[i] += src[i];
    }
}

class GpuHybridSketch {
public:
    GpuHybridSketch(int n, int l, double c_factor = 8.0, std::uint64_t seed = 1)
        : n_(n), l_(l) {
        if (n < 1 || l < 1) {
            throw std::invalid_argument("GpuHybridSketch: n and l must be >= 1");
        }
        if (!(c_factor >= 2.0 && c_factor <= 64.0)) {
            throw std::invalid_argument("GpuHybridSketch: c_factor must be in [2, 64]");
        }
        hsk1::SplitMix64 rng(seed);
        hash_seed_ = rng.next();
        const std::size_t c = hsk1::next_pow2(
            static_cast<std::size_t>(std::ceil(c_factor * static_cast<double>(l))));
        use_cs_ = (c < static_cast<std::size_t>(n));   // size_t compare: no int narrowing
        const std::size_t N = use_cs_ ? c : hsk1::next_pow2(static_cast<std::size_t>(n));
        if (static_cast<std::size_t>(l) > N) {
            throw std::invalid_argument("GpuHybridSketch: l > transform size N");
        }
        if (N > static_cast<std::size_t>(1) << 30) {
            throw std::invalid_argument("GpuHybridSketch: transform size too large for device kernels");
        }
        N_ = static_cast<int>(N);
        scale_ = 1.0 / std::sqrt(static_cast<double>(l));

        std::vector<double> h_d(N_);
        for (int i = 0; i < N_; ++i) h_d[i] = (rng.next() & 1u) ? -1.0 : 1.0;

        std::vector<std::uint32_t> perm(N_);
        std::iota(perm.begin(), perm.end(), 0u);
        for (int t = 0; t < l; ++t) {
            const std::size_t j = static_cast<std::size_t>(t) +
                static_cast<std::size_t>(rng.bounded(static_cast<std::size_t>(N_ - t)));
            std::swap(perm[t], perm[j]);
        }
        std::vector<std::uint32_t> h_samples(perm.begin(), perm.begin() + l);
        std::sort(h_samples.begin(), h_samples.end());

        d_signs_.alloc(N_);
        d_samples_.alloc(l_);
        HSK_CUDA_CHECK(cudaMemcpy(d_signs_.get(),   h_d.data(),       sizeof(double) * N_,        cudaMemcpyHostToDevice));
        HSK_CUDA_CHECK(cudaMemcpy(d_samples_.get(), h_samples.data(), sizeof(std::uint32_t) * l_, cudaMemcpyHostToDevice));
    }

    GpuHybridSketch(const GpuHybridSketch&) = delete;
    GpuHybridSketch& operator=(const GpuHybridSketch&) = delete;
    GpuHybridSketch(GpuHybridSketch&&) noexcept = default;
    GpuHybridSketch& operator=(GpuHybridSketch&&) noexcept = default;

    // Row-chunked dense apply: Yt_out [l x rows] (+)= (A_rowmajor [rows x n] * Omega)^T
    // Caps scratch VRAM to <= ~32 MB regardless of `rows`!
    void apply_dense_rowmajor(const double* d_A, int rows, double* d_Yt_out,
                              bool accumulate = false, cudaStream_t stream = 0) const {
        const int row_chunk = std::max(1, std::min(rows, std::max(64, (4 * 1024 * 1024) / std::max(1, N_))));
        DeviceBuf<double> d_Z(static_cast<std::size_t>(row_chunk) * N_);
        DeviceBuf<double> d_buf;
        if (N_ > 4096) d_buf.alloc(static_cast<std::size_t>(row_chunk) * N_);

        for (int r0 = 0; r0 < rows; r0 += row_chunk) {
            const int br = std::min(row_chunk, rows - r0);
            d_Z.zero_n(static_cast<std::size_t>(br) * N_, stream);

            const unsigned int gx = static_cast<unsigned int>(std::min(br, 65535));
            const unsigned int gy = static_cast<unsigned int>(
                std::min<std::size_t>((static_cast<std::size_t>(n_) + 255) / 256, 65535));
            kernel_countsketch_dense_f64<<<dim3(std::max(1u, gx), std::max(1u, gy)), 256, 0, stream>>>(
                d_A + static_cast<std::size_t>(r0) * n_, br, n_, N_, use_cs_, hash_seed_, d_Z.get());
            HSK_CUDA_CHECK(cudaGetLastError());

            run_srht_on_Z(d_Z.get(), d_buf.get(), br,
                          d_Yt_out + static_cast<std::size_t>(r0) * l_, accumulate, stream);
        }
        HSK_CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    // Transpose-free column-chunked apply: W_out [l x n_cols] (+)= (A_rowmajor^T * Omega)^T
    // where A_rowmajor is [n_ x n_cols] (this sketch's in_dim() == m == A's rows).
    // Never allocates an O(m * n_cols) transpose! Caps scratch VRAM to <= ~64 MB.
    void apply_dense_transposed_rowmajor(const double* d_A_rowmajor, int n_cols,
                                         double* d_W_out, bool accumulate = false,
                                         cudaStream_t stream = 0) const {
        const int col_chunk = std::max(1, std::min(n_cols, std::max(64, (2 * 1024 * 1024) / std::max(1, N_))));
        DeviceBuf<double> d_ZT(static_cast<std::size_t>(N_) * col_chunk);
        DeviceBuf<double> d_Z(static_cast<std::size_t>(col_chunk) * N_);
        DeviceBuf<double> d_buf;
        if (N_ > 4096) d_buf.alloc(static_cast<std::size_t>(col_chunk) * N_);

        for (int c0 = 0; c0 < n_cols; c0 += col_chunk) {
            const int bc = std::min(col_chunk, n_cols - c0);
            d_ZT.zero_n(static_cast<std::size_t>(N_) * bc, stream);

            const unsigned int gx = static_cast<unsigned int>(std::min(n_, 65535));
            const unsigned int gy = static_cast<unsigned int>(std::min((bc + 255) / 256, 65535));
            kernel_countsketch_dense_T_f64<<<dim3(std::max(1u, gx), std::max(1u, gy)), 256, 0, stream>>>(
                d_A_rowmajor, n_, n_cols, c0, bc, N_, use_cs_, hash_seed_, d_ZT.get());
            HSK_CUDA_CHECK(cudaGetLastError());

            // d_ZT is col-major [bc x N_] -> transpose to col-major [N_ x bc] == row-major [bc x N_]
            detail::launch_transpose_f64(d_ZT.get(), bc, N_, d_Z.get(), stream);

            run_srht_on_Z(d_Z.get(), d_buf.get(), bc,
                          d_W_out + static_cast<std::size_t>(c0) * l_, accumulate, stream);
        }
        HSK_CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    int in_dim()  const { return n_; }
    int out_dim() const { return l_; }
    int transform_size() const { return N_; }
    bool uses_cs() const { return use_cs_; }
    double scale() const { return scale_; }
    std::uint64_t hash_seed() const { return hash_seed_; }
    const double* d_signs() const { return d_signs_.get(); }
    const std::uint32_t* d_samples() const { return d_samples_.get(); }

private:
    void run_srht_on_Z(const double* d_Z, double* d_buf, int rows,
                       double* d_Yt_out, bool accumulate, cudaStream_t stream) const {
        const unsigned int gx = static_cast<unsigned int>(std::max(1, std::min(rows, 65535)));
        if (N_ <= 4096) {
            const int tpb = std::min(256, std::max(32, N_ / 2));
            const std::size_t smem = sizeof(double) * static_cast<std::size_t>(N_);
            kernel_srht_fused_sram_f64<<<gx, tpb, smem, stream>>>(
                d_Z, rows, N_, d_signs_.get(), d_samples_.get(), l_, scale_, d_Yt_out, accumulate);
            HSK_CUDA_CHECK(cudaGetLastError());
        } else {
            const unsigned int gy_n = static_cast<unsigned int>(
                std::min<std::size_t>((static_cast<std::size_t>(N_) + 255) / 256, 65535));
            kernel_srht_prep_f64<<<dim3(gx, std::max(1u, gy_n)), 256, 0, stream>>>(
                d_Z, d_signs_.get(), d_buf, rows, N_);
            const int half = N_ >> 1;
            const unsigned int gy_h = static_cast<unsigned int>(
                std::min<std::size_t>((static_cast<std::size_t>(half) + 255) / 256, 65535));
            for (int stage = 0, h = 1; h < N_; ++stage, h <<= 1) {
                kernel_fwht_global_stage_f64<<<dim3(gx, std::max(1u, gy_h)), 256, 0, stream>>>(
                    d_buf, rows, N_, stage, h);
            }
            const unsigned int gy_l = static_cast<unsigned int>(
                std::min<std::size_t>((static_cast<std::size_t>(l_) + 255) / 256, 65535));
            kernel_srht_gather_f64<<<dim3(gx, std::max(1u, gy_l)), 256, 0, stream>>>(
                d_buf, d_samples_.get(), rows, N_, l_, scale_, d_Yt_out, accumulate);
            HSK_CUDA_CHECK(cudaGetLastError());
        }
    }

    int n_, l_, N_;
    bool use_cs_;
    double scale_;
    std::uint64_t hash_seed_;
    DeviceBuf<double>        d_signs_;
    DeviceBuf<std::uint32_t> d_samples_;
};

// SVD Result Container (Device FP64, Column-Major)
// NOTE on d_U when computed via U = (A * V) * S^{-1} in Block Krylov:
//   Exact for low-rank reconstruction U * diag(S) * V^T, but for tiny singular
//   values (sigma_j <= 1e-8 * sigma_1) cancellation in A*V divided by sigma_j
//   can weaken column orthogonality, and columns with sigma_j <= eps are zeroed.
struct SvdResultGpu {
    double* d_U = nullptr;
    double* d_S = nullptr;
    double* d_V = nullptr;
    int m = 0, n = 0, k = 0;
    double frob_A = 0.0;
    double rel_frob_error = -1.0;

    SvdResultGpu() = default;
    ~SvdResultGpu() { free_all(); }

    SvdResultGpu(const SvdResultGpu&) = delete;
    SvdResultGpu& operator=(const SvdResultGpu&) = delete;

    SvdResultGpu(SvdResultGpu&& o) noexcept
        : d_U(o.d_U), d_S(o.d_S), d_V(o.d_V),
          m(o.m), n(o.n), k(o.k),
          frob_A(o.frob_A), rel_frob_error(o.rel_frob_error) {
        o.d_U = nullptr; o.d_S = nullptr; o.d_V = nullptr;
        o.m = 0; o.n = 0; o.k = 0;
        o.frob_A = 0.0; o.rel_frob_error = -1.0;
    }

    SvdResultGpu& operator=(SvdResultGpu&& o) noexcept {
        if (this != &o) {
            free_all();
            d_U = o.d_U; d_S = o.d_S; d_V = o.d_V;
            m = o.m; n = o.n; k = o.k;
            frob_A = o.frob_A; rel_frob_error = o.rel_frob_error;
            o.d_U = nullptr; o.d_S = nullptr; o.d_V = nullptr;
            o.m = 0; o.n = 0; o.k = 0;
            o.frob_A = 0.0; o.rel_frob_error = -1.0;
        }
        return *this;
    }

    void free_all() noexcept {
        if (d_U) { cudaFree(d_U); d_U = nullptr; }
        if (d_S) { cudaFree(d_S); d_S = nullptr; }
        if (d_V) { cudaFree(d_V); d_V = nullptr; }
    }
};

class GpuStreamingSketch {
public:
    GpuStreamingSketch(int m, int n, int rank, int oversample = 10,
                       double core_factor = 4.0, double c_factor = 8.0,
                       std::uint64_t seed = 0xC0FFEEULL,
                       hsk2::SketchFamily family = hsk2::SketchFamily::CountSketchSRHT,
                       int zeta_omega = 4, int zeta_psi = 4)
        : m_(m), n_(n), rank_(rank), oversample_(oversample), family_(family),
          core_factor_(core_factor),
          c_factor_(family == hsk2::SketchFamily::CountSketchSRHT ? c_factor : 0.0),
          zeta_omega_(family == hsk2::SketchFamily::PureSparseStack ? zeta_omega : 0),
          zeta_psi_(family == hsk2::SketchFamily::PureSparseStack ? zeta_psi : 0), seed_(seed),
          dims_(hsk2::make_dims(family, m, n, rank, oversample, core_factor, c_factor,
                                zeta_omega, zeta_psi)),
          l_(static_cast<int>(dims_.l)), s_(static_cast<int>(dims_.s)),
          om_(n, l_, family == hsk2::SketchFamily::CountSketchSRHT ? c_factor : 8.0, seed),
          psi_(m, s_, family == hsk2::SketchFamily::CountSketchSRHT ? c_factor : 8.0,
               seed ^ hsk1::kPsiSalt),
          d_Yt_(static_cast<std::size_t>(l_) * static_cast<std::size_t>(m_)),
          d_W_(static_cast<std::size_t>(s_) * static_cast<std::size_t>(n_)) {
        clear();
        HSK_CUDA_CHECK(cudaStreamSynchronize(0));
    }

    GpuStreamingSketch(const GpuStreamingSketch&) = delete;
    GpuStreamingSketch& operator=(const GpuStreamingSketch&) = delete;
    GpuStreamingSketch(GpuStreamingSketch&&) noexcept = default;
    GpuStreamingSketch& operator=(GpuStreamingSketch&&) noexcept = default;

    void clear(cudaStream_t stream = 0) {
        d_Yt_.zero(stream);
        d_W_.zero(stream);
    }

    // ---- updates (all device pointers; validated atomically before any mutation) ----

    // Warp-per-nonzero COO update (4 warps = 128 threads per block).
    // IT in {int32_t, int64_t}, ValT in {float, double}; accumulation is FP64.
    template <typename IT, typename ValT>
    void update_coo(const IT* d_rows, const IT* d_cols, const ValT* d_vals,
                    std::size_t nnz, double scale = 1.0, cudaStream_t stream = 0,
                    bool skip_validation = false) {
        static_assert(std::is_same<IT, std::int32_t>::value || std::is_same<IT, std::int64_t>::value,
                      "update_coo: IT must be int32_t or int64_t");
        static_assert(std::is_same<ValT, float>::value || std::is_same<ValT, double>::value,
                      "update_coo: ValT must be float or double");
        if (!std::isfinite(scale)) {
            throw std::invalid_argument("GpuStreamingSketch::update_coo: scale must be finite");
        }
        if (nnz == 0) return;
        if (!d_rows || !d_cols || !d_vals) {
            throw std::invalid_argument("GpuStreamingSketch::update_coo: null input pointer");
        }
        if (!skip_validation) {
            detail::validate_coo<IT, ValT>(d_rows, d_cols, d_vals, nnz, m_, n_, scale, stream);
        }
        if (scale == 0.0) return;
        constexpr int kWarpsPerBlock = 4;
        constexpr int kThreads = kWarpsPerBlock * 32;
        const unsigned int blocks = static_cast<unsigned int>(
            std::min<std::size_t>((nnz + kWarpsPerBlock - 1) / kWarpsPerBlock, 65535u));
        if (family_ == hsk2::SketchFamily::PureSparseStack) {
            kernel_sparsestack_update_coo<IT, ValT><<<std::max(1u, blocks), kThreads, 0, stream>>>(
                d_rows, d_cols, d_vals, nnz, scale, l_, s_, om_stack_side(), psi_stack_side(),
                d_Yt_.get(), d_W_.get());
        } else {
            kernel_hsk1_update_coo<IT, ValT><<<std::max(1u, blocks), kThreads, 0, stream>>>(
                d_rows, d_cols, d_vals, nnz, scale,
                l_, om_.transform_size(), om_.uses_cs(), om_.hash_seed(), om_.scale(),
                om_.d_signs(), om_.d_samples(), d_Yt_.get(),
                s_, psi_.transform_size(), psi_.uses_cs(), psi_.hash_seed(), psi_.scale(),
                psi_.d_signs(), psi_.d_samples(), d_W_.get());
        }
        HSK_CUDA_CHECK(cudaGetLastError());
    }

    // Backward-compatible untemplated overload (int64 / f64).
    void update_coo(const std::int64_t* d_rows, const std::int64_t* d_cols,
                    const double* d_vals, std::size_t nnz,
                    double scale = 1.0, cudaStream_t stream = 0,
                    bool skip_validation = false) {
        update_coo<std::int64_t, double>(d_rows, d_cols, d_vals, nnz, scale, stream, skip_validation);
    }

    // CSR (m_ + 1 indptr): entry (i, indices[p]) += scale * data[p]. Warp-per-row.
    template <typename IT, typename ValT>
    void update_csr(const IT* d_indptr, const IT* d_indices, const ValT* d_data,
                    std::size_t nnz, double scale = 1.0, cudaStream_t stream = 0,
                    std::int64_t row_offset = 0, bool skip_validation = false,
                    std::int64_t row_count = -1) {
        static_assert(std::is_same<IT, std::int32_t>::value || std::is_same<IT, std::int64_t>::value,
                      "update_csr: IT must be int32_t or int64_t");
        static_assert(std::is_same<ValT, float>::value || std::is_same<ValT, double>::value,
                      "update_csr: ValT must be float or double");
        if (!std::isfinite(scale)) {
            throw std::invalid_argument("GpuStreamingSketch::update_csr: scale must be finite");
        }
        if (!d_indptr || (nnz > 0 && (!d_indices || !d_data))) {
            throw std::invalid_argument("GpuStreamingSketch::update_csr: null input pointer");
        }
        const std::int64_t rows = row_count < 0 ? m_ : row_count;
        if (rows < 0 || row_offset < 0 || row_offset > m_ || rows > m_ - row_offset) {
            throw std::out_of_range("GpuStreamingSketch::update_csr: row range outside sketch bounds");
        }
        if (rows == 0) return;
        if (!skip_validation) {
            DeviceBuf<unsigned long long> d_flags(3);
            HSK_CUDA_CHECK(cudaMemsetAsync(d_flags.get(), 0xFF, sizeof(unsigned long long) * 3, stream));
            const std::size_t work = std::max<std::size_t>(nnz, static_cast<std::size_t>(rows));
            const unsigned int blocks = static_cast<unsigned int>(
                std::max<std::size_t>(1, std::min<std::size_t>((work + 255) / 256, 65535u)));
            kernel_validate_csr<IT, ValT><<<blocks, 256, 0, stream>>>(
                d_indptr, d_indices, d_data, rows, n_, nnz, scale, d_flags.get());
            HSK_CUDA_CHECK(cudaGetLastError());
            unsigned long long h_flags[3] = {~0ULL, ~0ULL, ~0ULL};
            HSK_CUDA_CHECK(cudaMemcpyAsync(h_flags, d_flags.get(), sizeof(h_flags),
                                           cudaMemcpyDeviceToHost, stream));
            HSK_CUDA_CHECK(cudaStreamSynchronize(stream));
            if (h_flags[2] != ~0ULL) {
                throw std::invalid_argument(
                    "update_csr: indptr must start at 0, be non-decreasing, and end at nnz");
            }
            if (h_flags[0] != ~0ULL && (h_flags[1] == ~0ULL || h_flags[0] <= h_flags[1])) {
                throw std::out_of_range("update_csr: column index outside [0,n) at p=" +
                                        std::to_string(h_flags[0]));
            }
            if (h_flags[1] != ~0ULL) {
                throw std::invalid_argument("update_csr: value must be finite at p=" +
                                            std::to_string(h_flags[1]));
            }
        }
        if (nnz == 0 || scale == 0.0) return;
        constexpr int kThreads = 128;  // 4 warps -> 4 rows per block
        const unsigned int blocks = static_cast<unsigned int>(
            std::max<std::size_t>(1, std::min<std::size_t>((static_cast<std::size_t>(rows) + 3) / 4, 65535u)));
        if (family_ == hsk2::SketchFamily::PureSparseStack) {
            kernel_sparsestack_update_csr<IT, ValT><<<blocks, kThreads, 0, stream>>>(
                d_indptr, d_indices, d_data, rows, row_offset, scale, l_, s_,
                om_stack_side(), psi_stack_side(), d_Yt_.get(), d_W_.get());
        } else {
            kernel_hsk1_update_csr<IT, ValT><<<blocks, kThreads, 0, stream>>>(
                d_indptr, d_indices, d_data, rows, row_offset, scale,
                om_side(), d_Yt_.get(), psi_side(), d_W_.get());
        }
        HSK_CUDA_CHECK(cudaGetLastError());
    }

    // Strided dense sub-block: A[row_offset:+bm, col_offset:+bn] += scale * D, where
    // D(r, c) = d_D[r * row_stride + c * col_stride] (element strides; C- and F-order both work).
    template <typename ValT>
    void update_dense_block(const ValT* d_D, std::int64_t bm, std::int64_t bn,
                            std::int64_t row_stride, std::int64_t col_stride,
                            std::int64_t row_offset = 0, std::int64_t col_offset = 0,
                            double scale = 1.0, cudaStream_t stream = 0) {
        static_assert(std::is_same<ValT, float>::value || std::is_same<ValT, double>::value,
                      "update_dense_block: ValT must be float or double");
        if (!std::isfinite(scale)) {
            throw std::invalid_argument("update_dense_block: scale must be finite");
        }
        // Dimension checks BEFORE offset arithmetic: prevents m_ - bm underflow.
        if (bm < 0 || bn < 0) {
            throw std::invalid_argument("update_dense_block: block dimensions must be >= 0");
        }
        if (bm > m_ || bn > n_) {
            throw std::out_of_range("update_dense_block: block dimensions exceed sketch shape");
        }
        if (row_offset < 0 || col_offset < 0 || row_offset > m_ - bm || col_offset > n_ - bn) {
            throw std::out_of_range("update_dense_block: block offset outside sketch bounds");
        }
        if (bm == 0 || bn == 0) return;
        if (!d_D) throw std::invalid_argument("update_dense_block: null data");
        {
            DeviceBuf<unsigned long long> d_flag(1);
            HSK_CUDA_CHECK(cudaMemsetAsync(d_flag.get(), 0xFF, sizeof(unsigned long long), stream));
            const std::size_t total = static_cast<std::size_t>(bm) * static_cast<std::size_t>(bn);
            const unsigned int blocks = static_cast<unsigned int>(
                std::max<std::size_t>(1, std::min<std::size_t>((total + 255) / 256, 65535u)));
            kernel_validate_dense_block<ValT><<<blocks, 256, 0, stream>>>(
                d_D, bm, bn, row_stride, col_stride, scale, d_flag.get());
            HSK_CUDA_CHECK(cudaGetLastError());
            unsigned long long h_flag = ~0ULL;
            HSK_CUDA_CHECK(cudaMemcpyAsync(&h_flag, d_flag.get(), sizeof(h_flag),
                                           cudaMemcpyDeviceToHost, stream));
            HSK_CUDA_CHECK(cudaStreamSynchronize(stream));
            if (h_flag != ~0ULL) {
                throw std::invalid_argument("update_dense_block: non-finite values");
            }
        }
        if (scale == 0.0) return;
        constexpr int kThreads = 128;
        const unsigned int blocks = static_cast<unsigned int>(
            std::max<std::size_t>(1, std::min<std::size_t>((static_cast<std::size_t>(bm) + 3) / 4, 65535u)));
        if (family_ == hsk2::SketchFamily::PureSparseStack) {
            kernel_sparsestack_update_dense_block<ValT><<<blocks, 256, 0, stream>>>(
                d_D, bm, bn, row_stride, col_stride, row_offset, col_offset, scale,
                l_, s_, om_stack_side(), psi_stack_side(), d_Yt_.get(), d_W_.get());
        } else {
            kernel_hsk1_update_dense_block<ValT><<<blocks, kThreads, 0, stream>>>(
                d_D, bm, bn, row_stride, col_stride, row_offset, col_offset, scale,
                om_side(), d_Yt_.get(), psi_side(), d_W_.get());
        }
        HSK_CUDA_CHECK(cudaGetLastError());
    }

    // Bounded-VRAM row/column-chunked dense update (zero O(m*n) transpose!). Unvalidated fast path.
    void update_dense_rowmajor(const double* d_A_rowmajor, cudaStream_t stream = 0) {
        om_.apply_dense_rowmajor(d_A_rowmajor, m_, d_Yt_.get(), /*accumulate=*/true, stream);
        psi_.apply_dense_transposed_rowmajor(d_A_rowmajor, n_, d_W_.get(), /*accumulate=*/true, stream);
    }

    // ---- merging (device-resident) ----
    bool same_params(const GpuStreamingSketch& o) const {
        return hsk2::first_param_mismatch(header_v2(0), o.header_v2(0)) == nullptr;
    }

    void merge(const GpuStreamingSketch& o, cudaStream_t stream = 0) {
        if (const char* bad = hsk2::first_param_mismatch(header_v2(0), o.header_v2(0))) {
            throw std::invalid_argument(std::string("incompatible sketches: parameter '") + bad + "' differs");
        }
        add_checked(o.d_Yt_.get(), o.d_W_.get(), stream);
    }

    // Adds an HSK1 or HSK2 host blob. Structure, params, and checksum are verified first.
    void merge_bytes(const std::uint8_t* buf, std::size_t size, cudaStream_t stream = 0) {
        const hsk2::BlobHeader h = verify_any(buf, size);
        const std::size_t header_bytes = h.family == hsk2::SketchFamily::CountSketchSRHT &&
            hsk1::load_pod<std::uint32_t>(buf, 0) == hsk1::kMagic
            ? hsk1::kHeaderBytes : hsk2::kHeaderBytes;
        // Both halves are uploaded before either is added, so a rejected merge changes nothing.
        DeviceBuf<double> d_tmp(hsk2::payload_doubles(h));
        HSK_CUDA_CHECK(cudaMemcpyAsync(d_tmp.get(), buf + header_bytes, d_tmp.size() * 8,
                                       cudaMemcpyHostToDevice, stream));
        add_checked(d_tmp.get(), d_tmp.get() + d_Yt_.size(), stream);
    }

    // Replaces state with an HSK1 or HSK2 host blob (params and checksum checked first).
    void load_bytes(const std::uint8_t* buf, std::size_t size, cudaStream_t stream = 0) {
        const hsk2::BlobHeader h = verify_any(buf, size);
        const std::size_t header_bytes = h.family == hsk2::SketchFamily::CountSketchSRHT &&
            hsk1::load_pod<std::uint32_t>(buf, 0) == hsk1::kMagic
            ? hsk1::kHeaderBytes : hsk2::kHeaderBytes;
        require_finite_payload(buf + header_bytes, hsk2::payload_doubles(h));
        HSK_CUDA_CHECK(cudaMemcpyAsync(d_Yt_.get(), buf + header_bytes, d_Yt_.size() * 8,
                                       cudaMemcpyHostToDevice, stream));
        HSK_CUDA_CHECK(cudaMemcpyAsync(d_W_.get(), buf + header_bytes + d_Yt_.size() * 8,
                                       d_W_.size() * 8, cudaMemcpyHostToDevice, stream));
        HSK_CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    // ---- serialization ----
    std::size_t blob_size() const { return hsk2::blob_bytes(header_v2(0)); }

    std::vector<std::uint8_t> serialize(cudaStream_t stream = 0) const {
        const std::size_t ny = d_Yt_.size();
        const std::size_t nw = d_W_.size();
        hsk2::BlobHeader h = header_v2(0);
        std::vector<std::uint8_t> blob(hsk2::blob_bytes(h));
        std::vector<double> h_yt(ny), h_w(nw);
        HSK_CUDA_CHECK(cudaMemcpyAsync(h_yt.data(), d_Yt_.get(), ny * sizeof(double), cudaMemcpyDeviceToHost, stream));
        HSK_CUDA_CHECK(cudaMemcpyAsync(h_w.data(), d_W_.get(), nw * sizeof(double), cudaMemcpyDeviceToHost, stream));
        HSK_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::uint8_t* payload = blob.data() + hsk2::kHeaderBytes;
        std::memcpy(payload, h_yt.data(), ny * sizeof(double));
        std::memcpy(payload + ny * sizeof(double), h_w.data(), nw * sizeof(double));
        hsk1::Checksum checksum;
        checksum.doubles(h_yt.data(), ny);
        checksum.doubles(h_w.data(), nw);
        h.checksum = checksum.digest();
        hsk2::write_header(blob.data(), h);
        return blob;
    }

    static GpuStreamingSketch from_bytes(const std::uint8_t* buf, std::size_t size) {
        const hsk2::BlobHeader h = hsk2::read_header_any(buf, size);
        hsk1::Checksum checksum;
        checksum.bytes(buf + h.header_bytes(), hsk2::payload_doubles(h));
        if (checksum.digest() != h.checksum) throw std::runtime_error("hsk blob corrupt (checksum mismatch)");
        require_finite_payload(buf + h.header_bytes(), hsk2::payload_doubles(h));
        GpuStreamingSketch sk(checked_i32(h.m), checked_i32(h.n), checked_i32(h.rank),
                              checked_i32(h.oversample), h.core_factor, h.c_factor, h.seed,
                              h.family, h.zeta_omega, h.zeta_psi);
        const std::size_t ny = sk.d_Yt_.size();
        const std::size_t nw = sk.d_W_.size();
        HSK_CUDA_CHECK(cudaMemcpy(sk.d_Yt_.get(), buf + h.header_bytes(), ny * sizeof(double), cudaMemcpyHostToDevice));
        HSK_CUDA_CHECK(cudaMemcpy(sk.d_W_.get(), buf + h.header_bytes() + ny * sizeof(double), nw * sizeof(double), cudaMemcpyHostToDevice));
        return sk;
    }

    hsk2::BlobHeader inspect() const { return header_v2(0); }
    static hsk2::BlobHeader inspect(const std::uint8_t* buf, std::size_t size) {
        return hsk2::read_header_any(buf, size);
    }

    void merge_from_bytes(const std::uint8_t* buf, std::size_t size, cudaStream_t stream = 0) {
        merge_bytes(buf, size, stream);
    }

    std::vector<std::uint8_t> serialize_hsk1(cudaStream_t stream = 0) const {
        const std::size_t ny = d_Yt_.size();
        const std::size_t nw = d_W_.size();
        hsk1::BlobHeader h = header(0);
        std::vector<std::uint8_t> blob(hsk1::blob_bytes(h));

        std::vector<double> h_yt(ny), h_w(nw);
        HSK_CUDA_CHECK(cudaMemcpyAsync(h_yt.data(), d_Yt_.get(), ny * 8, cudaMemcpyDeviceToHost, stream));
        HSK_CUDA_CHECK(cudaMemcpyAsync(h_w.data(),  d_W_.get(),  nw * 8, cudaMemcpyDeviceToHost, stream));
        HSK_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::uint8_t* p = blob.data() + hsk1::kHeaderBytes;
        std::memcpy(p,          h_yt.data(), ny * 8);
        std::memcpy(p + ny * 8, h_w.data(),  nw * 8);

        hsk1::Checksum cs;
        cs.doubles(h_yt.data(), ny);
        cs.doubles(h_w.data(),  nw);
        h.checksum = cs.digest();
        hsk1::write_header(blob.data(), h);
        return blob;
    }

    static GpuStreamingSketch deserialize_hsk1(const std::uint8_t* buf, std::size_t size) {
        const hsk1::BlobHeader h = hsk1::read_header(buf, size);
        hsk1::Checksum cs;
        cs.bytes(buf + hsk1::kHeaderBytes, hsk1::payload_doubles(h));
        if (cs.digest() != h.checksum) {
            throw std::runtime_error("hsk1 blob corrupt (checksum mismatch)");
        }
        require_finite_payload(buf + hsk1::kHeaderBytes, hsk1::payload_doubles(h));
        GpuStreamingSketch sk(static_cast<int>(h.m), static_cast<int>(h.n),
                              static_cast<int>(h.rank), static_cast<int>(h.oversample),
                              h.core_factor, h.c_factor, h.seed);
        const std::size_t ny = static_cast<std::size_t>(h.l) * static_cast<std::size_t>(h.m);
        const std::size_t nw = static_cast<std::size_t>(h.s) * static_cast<std::size_t>(h.n);
        HSK_CUDA_CHECK(cudaMemcpy(sk.d_Yt_.get(), buf + hsk1::kHeaderBytes,          ny * 8, cudaMemcpyHostToDevice));
        HSK_CUDA_CHECK(cudaMemcpy(sk.d_W_.get(),  buf + hsk1::kHeaderBytes + ny * 8, nw * 8, cudaMemcpyHostToDevice));
        return sk;
    }

    // ---- factorization ----
    // k is clamped to min(rank, l) (components past `rank` are mostly noise), matching CPU.
    // rcond < 0 => default eps * max(s, l). Optional diagnostics mirror hsk::SketchDiagnostics.
    SvdResultGpu finalize(int k, cudaStream_t stream = 0, CudaContext* ctx = nullptr,
                          double rcond = -1.0, SketchDiagnostics* diag = nullptr) const {
        if (k < 1) {
            throw std::invalid_argument("GpuStreamingSketch::finalize: k must be >= 1");
        }
        if (!std::isfinite(rcond)) {
            throw std::invalid_argument("GpuStreamingSketch::finalize: rcond must be finite");
        }
        for (const DeviceBuf<double>* part : {&d_Yt_, &d_W_})
            detail::require_finite<double>(part->get(), nullptr, part->size(),
                                           "finalize: sketch state is not finite", stream);
        k = std::min(k, std::min(rank_, l_));
        detail::ScopedContext H(ctx);
        HSK_CUBLAS_CHECK(cublasSetStream(H.blas(), stream));
        const std::size_t ml = static_cast<std::size_t>(m_) * static_cast<std::size_t>(l_);
        const std::size_t sl = static_cast<std::size_t>(s_) * static_cast<std::size_t>(l_);
        const std::size_t nl = static_cast<std::size_t>(n_) * static_cast<std::size_t>(l_);
        const std::size_t ll = static_cast<std::size_t>(l_) * static_cast<std::size_t>(l_);

        DeviceBuf<double> d_Q(ml);
        detail::launch_transpose_f64(d_Yt_.get(), l_, m_, d_Q.get(), stream);
        detail::qr_inplace_f64(H.solver(), d_Q.get(), m_, l_, /*form_q=*/true, nullptr, stream);

        DeviceBuf<double> d_PQ(sl);
        if (family_ == hsk2::SketchFamily::PureSparseStack) {
            HSK_CUDA_CHECK(cudaMemsetAsync(d_PQ.get(), 0, sl * sizeof(double), stream));
            kernel_sparsestack_apply_dense<<<
                std::max(1u, static_cast<unsigned int>(std::min<std::size_t>((ml + 255) / 256, 65535u))),
                256, 0, stream>>>(d_Q.get(), m_, l_, psi_stack_side(), d_PQ.get());
            HSK_CUDA_CHECK(cudaGetLastError());
        } else {
            psi_.apply_dense_rowmajor(d_Q.get(), l_, d_PQ.get(), /*accumulate=*/false, stream);
        }
        DeviceBuf<double> d_PQ_keep;
        if (diag) {
            d_PQ_keep.alloc(sl);
            HSK_CUDA_CHECK(cudaMemcpyAsync(d_PQ_keep.get(), d_PQ.get(), sl * 8,
                                           cudaMemcpyDeviceToDevice, stream));
        }

        DeviceBuf<double> d_Upq(sl);
        DeviceBuf<double> d_Spq(l_);
        DeviceBuf<double> d_Vtpq(ll);
        detail::small_svd_f64(H.solver(), d_PQ.get(), s_, l_, d_Upq.get(), d_Spq.get(), d_Vtpq.get(), stream);
        d_PQ.free();

        std::vector<double> h_spq(static_cast<std::size_t>(l_));
        HSK_CUDA_CHECK(cudaMemcpyAsync(h_spq.data(), d_Spq.get(), sizeof(double) * l_,
                                       cudaMemcpyDeviceToHost, stream));
        HSK_CUDA_CHECK(cudaStreamSynchronize(stream));
        const double eff_rcond = (rcond < 0.0)
            ? std::numeric_limits<double>::epsilon() * static_cast<double>(std::max(s_, l_))
            : rcond;
        const double smax = h_spq.empty() ? 0.0 : h_spq[0];
        const double cutoff = eff_rcond * smax;
        std::int64_t eff_rank = 0;
        for (double v : h_spq) if (v > cutoff) ++eff_rank;

        DeviceBuf<double> d_T(nl);
        const double one = 1.0, zero = 0.0, neg_one = -1.0;
        HSK_CUBLAS_CHECK(cublasDgemm(H.blas(), CUBLAS_OP_T, CUBLAS_OP_N,
                                     l_, n_, s_, &one, d_Upq.get(), s_, d_W_.get(), s_, &zero, d_T.get(), l_));
        d_Upq.free();

        DeviceBuf<double> d_Tt(nl);
        detail::launch_transpose_f64(d_T.get(), l_, n_, d_Tt.get(), stream);
        d_T.free();
        {
            // Truncated pseudo-inverse: columns with sigma <= cutoff are zeroed (same as CPU eff_rank).
            dim3 blk(16, 16);
            dim3 grd(std::max(1, std::min((n_ + 15) / 16, 65535)), std::max(1, std::min((l_ + 15) / 16, 65535)));
            detail::kernel_scale_cols_inv_f64<<<grd, blk, 0, stream>>>(
                d_Tt.get(), n_, l_, d_Spq.get(), cutoff);
            HSK_CUDA_CHECK(cudaGetLastError());
        }
        d_Spq.free();

        DeviceBuf<double> d_Xt(nl);   // X^T (n x l), X = argmin ||(Psi Q) X - W||
        HSK_CUBLAS_CHECK(cublasDgemm(H.blas(), CUBLAS_OP_N, CUBLAS_OP_N,
                                     n_, l_, l_, &one, d_Tt.get(), n_, d_Vtpq.get(), l_, &zero, d_Xt.get(), n_));
        d_Tt.free();
        d_Vtpq.free();

        if (diag) {
            // R = (Psi Q) X - W  (s x n), explicit residual (no norm-squared subtraction)
            const std::size_t sn = static_cast<std::size_t>(s_) * static_cast<std::size_t>(n_);
            DeviceBuf<double> d_Res(sn);
            HSK_CUDA_CHECK(cudaMemcpyAsync(d_Res.get(), d_W_.get(), sn * 8, cudaMemcpyDeviceToDevice, stream));
            HSK_CUBLAS_CHECK(cublasDgemm(H.blas(), CUBLAS_OP_N, CUBLAS_OP_T,
                                         s_, n_, l_, &one, d_PQ_keep.get(), s_, d_Xt.get(), n_,
                                         &neg_one, d_Res.get(), s_));
            diag->residual_frob = detail::device_frob_norm_f64(d_Res.get(), sn, stream);
            const double smin = h_spq.empty() ? 0.0 : h_spq.back();
            diag->cond_psi_q = (eff_rank < l_ || smax <= 0.0 || smin <= cutoff)
                                   ? std::numeric_limits<double>::infinity()
                                   : smax / smin;
            diag->effective_rcond = eff_rcond;
            diag->effective_rank = eff_rank;
        }
        d_PQ_keep.free();

        DeviceBuf<double> d_Rb(ll);
        detail::qr_inplace_f64(H.solver(), d_Xt.get(), n_, l_, /*form_q=*/true, d_Rb.get(), stream);

        DeviceBuf<double> d_Urb(ll);
        DeviceBuf<double> d_Srb(l_);
        DeviceBuf<double> d_Vtrb(ll);
        detail::small_svd_f64(H.solver(), d_Rb.get(), l_, l_, d_Urb.get(), d_Srb.get(), d_Vtrb.get(), stream);

        DeviceBuf<double> out_U(static_cast<std::size_t>(m_) * k);
        DeviceBuf<double> out_S(k);
        DeviceBuf<double> out_V(static_cast<std::size_t>(n_) * k);

        HSK_CUDA_CHECK(cudaMemcpyAsync(out_S.get(), d_Srb.get(), sizeof(double) * k, cudaMemcpyDeviceToDevice, stream));
        HSK_CUBLAS_CHECK(cublasDgemm(H.blas(), CUBLAS_OP_N, CUBLAS_OP_N,
                                     n_, k, l_, &one, d_Xt.get(), n_, d_Urb.get(), l_, &zero, out_V.get(), n_));
        HSK_CUBLAS_CHECK(cublasDgemm(H.blas(), CUBLAS_OP_N, CUBLAS_OP_T,
                                     m_, k, l_, &one, d_Q.get(), m_, d_Vtrb.get(), l_, &zero, out_U.get(), m_));
        HSK_CUDA_CHECK(cudaStreamSynchronize(stream));

        SvdResultGpu res;
        res.m = m_; res.n = n_; res.k = k;
        res.d_U = out_U.release();
        res.d_S = out_S.release();
        res.d_V = out_V.release();
        return res;
    }

    int m() const { return m_; }
    int n() const { return n_; }
    int rank() const { return rank_; }
    int oversample() const { return oversample_; }
    double core_factor() const { return core_factor_; }
    double c_factor() const { return c_factor_; }
    std::uint64_t seed() const { return seed_; }
    int l() const { return l_; }
    int s() const { return s_; }
    hsk2::SketchFamily family() const { return family_; }
    int zeta_omega() const { return zeta_omega_; }
    int zeta_psi() const { return zeta_psi_; }
    bool uses_cs_omega() const { return om_.uses_cs(); }
    bool uses_cs_psi()   const { return psi_.uses_cs(); }
    const double* d_yt() const { return d_Yt_.get(); }
    const double* d_w()  const { return d_W_.get();  }
    double* d_yt_mut() { return d_Yt_.get(); }
    double* d_w_mut()  { return d_W_.get();  }

private:
    SparseStackDeviceSide om_stack_side() const {
        return SparseStackDeviceSide{l_, zeta_omega_, seed_};
    }
    SparseStackDeviceSide psi_stack_side() const {
        return SparseStackDeviceSide{s_, zeta_psi_, seed_ ^ hsk1::kPsiSalt};
    }

    hsk2::BlobHeader header_v2(std::uint64_t cs) const {
        hsk2::BlobHeader h;
        h.m = m_; h.n = n_; h.rank = rank_; h.oversample = oversample_;
        h.l = l_; h.s = s_; h.core_factor = core_factor_; h.c_factor = c_factor_;
        h.zeta_omega = zeta_omega_; h.zeta_psi = zeta_psi_;
        h.seed = seed_; h.checksum = cs; h.family = family_;
        h.flags = static_cast<std::uint64_t>(family_);
        return h;
    }

    hsk2::BlobHeader verify_any(const std::uint8_t* buf, std::size_t size) const {
        hsk2::BlobHeader h = hsk2::read_header_any(buf, size);
        if (const char* bad = hsk2::first_param_mismatch(header_v2(0), h))
            throw std::invalid_argument(std::string("incompatible sketches: parameter '") + bad + "' differs");
        hsk1::Checksum checksum;
        checksum.bytes(buf + h.header_bytes(), hsk2::payload_doubles(h));
        if (checksum.digest() != h.checksum) throw std::runtime_error("hsk blob corrupt (checksum mismatch)");
        return h;
    }

    hsk1::BlobHeader header(std::uint64_t cs) const {
        hsk1::BlobHeader h;
        h.m = m_; h.n = n_; h.rank = rank_; h.oversample = oversample_;
        h.l = l_; h.s = s_; h.core_factor = core_factor_; h.c_factor = c_factor_;
        h.seed = seed_; h.checksum = cs;
        return h;
    }

    hsk1::BlobHeader verify(const std::uint8_t* buf, std::size_t size) const {
        const hsk1::BlobHeader h = hsk1::read_header(buf, size);
        if (const char* bad = hsk1::first_param_mismatch(header(0), h)) {
            throw std::invalid_argument(std::string("incompatible sketches: parameter '") + bad + "' differs");
        }
        hsk1::Checksum cs;
        cs.bytes(buf + hsk1::kHeaderBytes, hsk1::payload_doubles(h));
        if (cs.digest() != h.checksum) {
            throw std::runtime_error("hsk blob: corrupt (checksum mismatch)");
        }
        return h;
    }

    static void add_device(const double* src, double* dst, std::size_t count, cudaStream_t stream) {
        if (count == 0) return;
        const unsigned int blocks = static_cast<unsigned int>(
            std::max<std::size_t>(1, std::min<std::size_t>((count + 255) / 256, 65535u)));
        kernel_add_f64<<<blocks, 256, 0, stream>>>(count, src, dst);
        HSK_CUDA_CHECK(cudaGetLastError());
    }

    // Adds another sketch's state, or changes nothing if the sum would not be finite.
    void add_checked(const double* d_yt, const double* d_w, cudaStream_t stream) {
        const char* message = "merge: the merged sketch would not be finite";
        detail::require_finite<double>(d_Yt_.get(), d_yt, d_Yt_.size(), message, stream);
        detail::require_finite<double>(d_W_.get(), d_w, d_W_.size(), message, stream);
        add_device(d_yt, d_Yt_.get(), d_Yt_.size(), stream);
        add_device(d_w, d_W_.get(), d_W_.size(), stream);
        HSK_CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    static void require_finite_payload(const std::uint8_t* payload, std::size_t ndoubles) {
        for (std::size_t i = 0; i < ndoubles; ++i)
            if (!std::isfinite(hsk1::load_pod<double>(payload, i * 8)))
                throw std::invalid_argument("hsk blob: sketch state is not finite");
    }

    Hsk1DeviceSide om_side() const {
        return Hsk1DeviceSide{l_, om_.transform_size(), om_.uses_cs(), om_.hash_seed(), om_.scale(),
                              om_.d_signs(), om_.d_samples()};
    }
    Hsk1DeviceSide psi_side() const {
        return Hsk1DeviceSide{s_, psi_.transform_size(), psi_.uses_cs(), psi_.hash_seed(), psi_.scale(),
                              psi_.d_signs(), psi_.d_samples()};
    }

    int m_, n_, rank_, oversample_;
    hsk2::SketchFamily family_;
    double core_factor_, c_factor_;
    int zeta_omega_, zeta_psi_;
    std::uint64_t seed_;
    hsk1::Dims dims_;
    int l_, s_;
    GpuHybridSketch om_, psi_;
    DeviceBuf<double> d_Yt_, d_W_;
};

// =============================================================================
//  SECTION 4: Track 3.1 — Out-of-Core Pipelined FP64 Fused Block Krylov SVD
//             (RAII, Reusable CudaContext, Scale-Invariant Early-Stop, TSQR)
// =============================================================================

__global__ void kernel_csr_fused_ata_f64(const int*    __restrict__ indptr,
                                         const int*    __restrict__ indices,
                                         const double* __restrict__ vals,
                                         int tile_rows, int n, int l,
                                         const double* __restrict__ d_Qt,
                                         double*       __restrict__ d_Zt,
                                         double*       __restrict__ d_Yt,
                                         const double* __restrict__ d_mu,
                                         const double* __restrict__ d_mu_q,
                                         double*       __restrict__ d_sum_y,
                                         double*       __restrict__ d_Yhit,
                                         double*       __restrict__ d_frob_sq) {
    for (int r = blockIdx.x; r < tile_rows; r += gridDim.x) {
        double* y_r = d_Yt + static_cast<std::size_t>(r) * l;
        const int start = indptr[r];
        const int end   = indptr[r + 1];
        double local_frob_sq = 0.0;

        for (int t = threadIdx.x; t < l; t += blockDim.x) {
            double diff_acc = 0.0;
            double mu_hit_acc = 0.0;
            for (int p = start; p < end; ++p) {
                const int c = indices[p];
                const double v = vals[p];
                const double q = d_Qt[static_cast<std::size_t>(c) * l + t];
                if (d_mu) {
                    diff_acc += (v - d_mu[c]) * q;
                    mu_hit_acc += d_mu[c] * q;
                } else {
                    diff_acc += v * q;
                }
            }
            y_r[t] = d_mu_q ? diff_acc - (d_mu_q[t] - mu_hit_acc) : diff_acc;
        }
        if (threadIdx.x == 0 && d_frob_sq) {
            for (int p = start; p < end; ++p) {
                const double v = vals[p];
                local_frob_sq += v * v;
            }
            atomicAdd(d_frob_sq, local_frob_sq);
        }
        if (d_sum_y) {
            for (int t = threadIdx.x; t < l; t += blockDim.x)
                atomicAdd(&d_sum_y[t], y_r[t]);
        }
        __syncthreads();

        for (int p = start; p < end; ++p) {
            const int c = indices[p];
            const double v = vals[p];
            double* z_row = d_Zt + static_cast<std::size_t>(c) * l;
            double* y_hit_row = d_Yhit ? d_Yhit + static_cast<std::size_t>(c) * l : nullptr;
            for (int t = threadIdx.x; t < l; t += blockDim.x) {
                atomicAdd(&z_row[t], (d_mu ? v - d_mu[c] : v) * y_r[t]);
                if (y_hit_row) atomicAdd(&y_hit_row[t], y_r[t]);
            }
        }
        __syncthreads();
    }
}

__global__ void kernel_csr_center_correction_f64(double* d_Zt, int n, int l,
                                                  const double* d_mu,
                                                  const double* d_sum_y,
                                                  const double* d_Yhit) {
    const std::size_t total = static_cast<std::size_t>(n) * l;
    for (std::size_t p = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         p < total; p += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        const int c = static_cast<int>(p / l);
        const int t = static_cast<int>(p % l);
        d_Zt[p] -= d_mu[c] * (d_sum_y[t] - d_Yhit[p]);
    }
}

__global__ void kernel_csr_mu_dot_f64(const double* d_mu, const double* d_Xt,
                                      int n, int cols, double* d_mu_x) {
    for (int t = blockIdx.x; t < cols; t += gridDim.x) {
        double acc = 0.0;
        for (int c = threadIdx.x; c < n; c += blockDim.x)
            acc += d_mu[c] * d_Xt[static_cast<std::size_t>(c) * cols + t];
        __shared__ double partial[256];
        partial[threadIdx.x] = acc;
        __syncthreads();
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) partial[threadIdx.x] += partial[threadIdx.x + s];
            __syncthreads();
        }
        if (threadIdx.x == 0) d_mu_x[t] = partial[0];
        __syncthreads();
    }
}

__global__ void kernel_csr_spmm_transposed_f64(const int*    __restrict__ indptr,
                                               const int*    __restrict__ indices,
                                               const double* __restrict__ vals,
                                               int tile_rows, int Ks,
                                               const double* __restrict__ d_Kt,
                                               double*       __restrict__ d_Wi_t,
                                               const double* __restrict__ d_mu_x,
                                               const double* __restrict__ d_mu) {
    for (int r = blockIdx.x; r < tile_rows; r += gridDim.x) {
        const int start = indptr[r];
        const int end   = indptr[r + 1];
        double* out_row = d_Wi_t + static_cast<std::size_t>(r) * Ks;
        for (int t = threadIdx.x; t < Ks; t += blockDim.x) {
            double diff_acc = 0.0;
            double mu_hit_acc = 0.0;
            for (int p = start; p < end; ++p) {
                const int c = indices[p];
                const double x = d_Kt[static_cast<std::size_t>(c) * Ks + t];
                if (d_mu_x) {
                    diff_acc += (vals[p] - d_mu[c]) * x;
                    mu_hit_acc += d_mu[c] * x;
                } else {
                    diff_acc += vals[p] * x;
                }
            }
            out_row[t] = d_mu_x ? diff_acc - (d_mu_x[t] - mu_hit_acc) : diff_acc;
        }
    }
}

struct DensePinnedTiles {
    int m = 0, n = 0, tile_rows = 0, num_tiles = 0;
    double* h_pinned_data = nullptr;
    bool owns_memory = false;

    DensePinnedTiles() = default;
    ~DensePinnedTiles() { free_all(); }

    DensePinnedTiles(const DensePinnedTiles&) = delete;
    DensePinnedTiles& operator=(const DensePinnedTiles&) = delete;

    DensePinnedTiles(DensePinnedTiles&& o) noexcept
        : m(o.m), n(o.n), tile_rows(o.tile_rows), num_tiles(o.num_tiles),
          h_pinned_data(o.h_pinned_data), owns_memory(o.owns_memory) {
        o.m = 0; o.n = 0; o.tile_rows = 0; o.num_tiles = 0;
        o.h_pinned_data = nullptr; o.owns_memory = false;
    }

    DensePinnedTiles& operator=(DensePinnedTiles&& o) noexcept {
        if (this != &o) {
            free_all();
            m = o.m; n = o.n; tile_rows = o.tile_rows; num_tiles = o.num_tiles;
            h_pinned_data = o.h_pinned_data; owns_memory = o.owns_memory;
            o.m = 0; o.n = 0; o.tile_rows = 0; o.num_tiles = 0;
            o.h_pinned_data = nullptr; o.owns_memory = false;
        }
        return *this;
    }

    void allocate(int rows, int cols, int max_tile_r) {
        if (rows < 1 || cols < 1 || max_tile_r < 1) {
            throw std::invalid_argument("DensePinnedTiles::allocate: rows, cols, max_tile_r must be >= 1");
        }
        free_all();
        m = rows; n = cols; tile_rows = std::min(max_tile_r, rows);
        num_tiles = checked_i32(
            (static_cast<std::int64_t>(m) + tile_rows - 1) / tile_rows);
        try {
            HSK_CUDA_CHECK(cudaMallocHost(&h_pinned_data,
                sizeof(double) * static_cast<std::size_t>(m) * n));
            owns_memory = true;
        } catch (...) {
            free_all();
            throw;
        }
    }
    int rows_in_tile(int t) const {
        return std::min(tile_rows, m - t * tile_rows);
    }
    const double* tile_ptr(int t) const {
        return h_pinned_data + static_cast<std::size_t>(t) * tile_rows * n;
    }
    void free_all() noexcept {
        if (owns_memory && h_pinned_data) cudaFreeHost(h_pinned_data);
        h_pinned_data = nullptr;
        owns_memory = false;
        m = 0; n = 0; tile_rows = 0; num_tiles = 0;
    }
};

struct CsrPinnedTiles {
    int m = 0, n = 0, tile_rows = 0, num_tiles = 0;
    int max_tile_nnz = 0;
    std::vector<int>     tile_row_counts;
    std::vector<int>     tile_nnz_counts;
    std::vector<int*>    h_indptr;
    std::vector<int*>    h_indices;
    std::vector<double*> h_vals;

    CsrPinnedTiles() = default;
    ~CsrPinnedTiles() { free_all(); }

    CsrPinnedTiles(const CsrPinnedTiles&) = delete;
    CsrPinnedTiles& operator=(const CsrPinnedTiles&) = delete;

    CsrPinnedTiles(CsrPinnedTiles&& o) noexcept
        : m(o.m), n(o.n), tile_rows(o.tile_rows), num_tiles(o.num_tiles),
          max_tile_nnz(o.max_tile_nnz),
          tile_row_counts(std::move(o.tile_row_counts)),
          tile_nnz_counts(std::move(o.tile_nnz_counts)),
          h_indptr(std::move(o.h_indptr)),
          h_indices(std::move(o.h_indices)),
          h_vals(std::move(o.h_vals)) {
        o.m = 0; o.n = 0; o.tile_rows = 0; o.num_tiles = 0; o.max_tile_nnz = 0;
        o.tile_row_counts.clear(); o.tile_nnz_counts.clear();
        o.h_indptr.clear(); o.h_indices.clear(); o.h_vals.clear();
    }

    CsrPinnedTiles& operator=(CsrPinnedTiles&& o) noexcept {
        if (this != &o) {
            free_all();
            m = o.m; n = o.n; tile_rows = o.tile_rows; num_tiles = o.num_tiles;
            max_tile_nnz = o.max_tile_nnz;
            tile_row_counts = std::move(o.tile_row_counts);
            tile_nnz_counts = std::move(o.tile_nnz_counts);
            h_indptr = std::move(o.h_indptr);
            h_indices = std::move(o.h_indices);
            h_vals = std::move(o.h_vals);
            o.m = 0; o.n = 0; o.tile_rows = 0; o.num_tiles = 0; o.max_tile_nnz = 0;
            o.tile_row_counts.clear(); o.tile_nnz_counts.clear();
            o.h_indptr.clear(); o.h_indices.clear(); o.h_vals.clear();
        }
        return *this;
    }

    void build_from_csr(int rows, int cols, int max_tile_r,
                        const int* indptr, const int* indices, const double* vals) {
        if (rows < 1 || cols < 1 || max_tile_r < 1) {
            throw std::invalid_argument("CsrPinnedTiles: rows, cols, max_tile_r must be >= 1");
        }
        if (!indptr) {
            throw std::invalid_argument("CsrPinnedTiles: indptr must not be null");
        }
        if (indptr[0] != 0) {
            throw std::invalid_argument("CsrPinnedTiles: indptr[0] must be 0");
        }
        for (int i = 0; i < rows; ++i) {
            if (indptr[i + 1] < indptr[i]) {
                throw std::invalid_argument(
                    "CsrPinnedTiles: indptr not monotonic at row " + std::to_string(i));
            }
        }
        const int total_nnz = indptr[rows];
        if (total_nnz > 0 && (!indices || !vals)) {
            throw std::invalid_argument(
                "CsrPinnedTiles: indices and vals must not be null when nnz > 0");
        }
        for (int p = 0; p < total_nnz; ++p) {
            if (indices[p] < 0 || indices[p] >= cols) {
                throw std::out_of_range(
                    "CsrPinnedTiles: column index out of bounds at p=" + std::to_string(p));
            }
            if (!std::isfinite(vals[p])) {
                throw std::invalid_argument(
                    "CsrPinnedTiles: non-finite value at p=" + std::to_string(p));
            }
        }

        free_all();
        m = rows; n = cols; tile_rows = std::min(max_tile_r, rows);
        num_tiles = (m + tile_rows - 1) / tile_rows;
        max_tile_nnz = 0;
        try {
            for (int t = 0; t < num_tiles; ++t) {
                const int r0 = t * tile_rows;
                const int mr = std::min(tile_rows, m - r0);
                const int p0 = indptr[r0];
                const int p1 = indptr[r0 + mr];
                const int nnz_t = p1 - p0;
                max_tile_nnz = std::max(max_tile_nnz, nnz_t);
                tile_row_counts.push_back(mr);
                tile_nnz_counts.push_back(nnz_t);

                int *hp = nullptr, *hi = nullptr;
                double* hv = nullptr;
                HSK_CUDA_CHECK(cudaMallocHost(
                    &hp, mul_size_t(sizeof(int), static_cast<std::size_t>(mr) + 1)));
                h_indptr.push_back(hp);
                HSK_CUDA_CHECK(cudaMallocHost(
                    &hi, mul_size_t(sizeof(int), static_cast<std::size_t>(std::max(1, nnz_t)))));
                h_indices.push_back(hi);
                HSK_CUDA_CHECK(cudaMallocHost(
                    &hv, mul_size_t(sizeof(double), static_cast<std::size_t>(std::max(1, nnz_t)))));
                h_vals.push_back(hv);
                for (int r = 0; r <= mr; ++r) hp[r] = indptr[r0 + r] - p0;
                if (nnz_t > 0) {
                    std::memcpy(hi, indices + p0, sizeof(int) * nnz_t);
                    std::memcpy(hv, vals    + p0, sizeof(double) * nnz_t);
                }
            }
        } catch (...) {
            free_all();
            throw;
        }
    }

    void free_all() noexcept {
        for (auto* p : h_indptr)  if (p) cudaFreeHost(p);
        for (auto* p : h_indices) if (p) cudaFreeHost(p);
        for (auto* p : h_vals)    if (p) cudaFreeHost(p);
        h_indptr.clear(); h_indices.clear(); h_vals.clear();
        tile_row_counts.clear(); tile_nnz_counts.clear();
        max_tile_nnz = 0; num_tiles = 0; m = 0; n = 0; tile_rows = 0;
    }
};

struct BlockKrylovConfig {
    int  rank          = 32;
    int  oversample    = 12;
    int  krylov_steps  = 2;
    bool use_krylov    = true;
    // Forms U = (A * V) * diag(1/S) in 1 streaming pass. Exact for U*diag(S)*V^T
    // reconstruction; tiny S_j <= 1e-8 * S_0 may lose strict U^T U = I orthogonality.
    bool compute_U     = true;
    std::uint64_t seed = 42ULL;
    const double* d_seed_V = nullptr;
    int seed_cols          = 0;
};

namespace detail {

template <typename CopyFn, typename ComputeFn>
inline void run_double_buffered_pipeline(int num_tiles,
                                         cudaStream_t copy_stream,
                                         cudaStream_t compute_stream,
                                         CopyFn&& copy_fn,
                                         ComputeFn&& compute_fn) {
    CudaEvent ev_ready[2], ev_done[2];
    for (int t = 0; t < num_tiles; ++t) {
        const int cur = t & 1;
        if (t >= 2) {
            HSK_CUDA_CHECK(cudaStreamWaitEvent(copy_stream, ev_done[cur], 0));
        }
        copy_fn(t, cur, copy_stream);
        HSK_CUDA_CHECK(cudaEventRecord(ev_ready[cur], copy_stream));

        HSK_CUDA_CHECK(cudaStreamWaitEvent(compute_stream, ev_ready[cur], 0));
        compute_fn(t, cur, compute_stream);
        HSK_CUDA_CHECK(cudaEventRecord(ev_done[cur], compute_stream));
    }
    HSK_CUDA_CHECK(cudaStreamSynchronize(compute_stream));
    HSK_CUDA_CHECK(cudaStreamSynchronize(copy_stream));
}

template <typename FusedAtAFn, typename TileApplyFn>
inline SvdResultGpu block_krylov_tsqr_core(int m, int n, int max_tile_rows, int num_tiles,
                                           const BlockKrylovConfig& cfg,
                                           CudaContext* ctx,
                                           cudaStream_t stream,
                                           FusedAtAFn&& fused_ata_pass,
                                           TileApplyFn&& streaming_apply_pass) {
    if (m < 1 || n < 1 || max_tile_rows < 1 || num_tiles < 1) {
        throw std::invalid_argument("block_krylov_tsqr_core: m, n, max_tile_rows, num_tiles must be >= 1");
    }
    if (cfg.rank < 1) {
        throw std::invalid_argument("BlockKrylovConfig: rank must be >= 1");
    }
    if (cfg.oversample < 0) {
        throw std::invalid_argument("BlockKrylovConfig: oversample must be >= 0");
    }
    if (cfg.krylov_steps < 0) {
        throw std::invalid_argument("BlockKrylovConfig: krylov_steps must be >= 0");
    }
    const int k = std::min(cfg.rank, std::min(m, n));
    const int l = std::min(k + cfg.oversample, std::min(m, n));
    const int q = cfg.krylov_steps;
    const bool has_seed = (cfg.d_seed_V != nullptr && cfg.seed_cols > 0);
    const int seed_k = has_seed ? std::min(cfg.seed_cols, l) : 0;

    const int max_blocks = cfg.use_krylov ? std::max(1, q + (has_seed ? 1 : 0)) : 1;
    const int Ks = std::min(max_blocks * l, std::min(m, n));

    ScopedContext H(ctx);
    HSK_CUBLAS_CHECK(cublasSetStream(H.blas(), stream));
    HSK_CUSOLVER_CHECK(cusolverDnSetStream(H.solver(), stream));
    const double one = 1.0, zero = 0.0, neg_one = -1.0;

    DeviceBuf<double> d_Q(static_cast<std::size_t>(n) * l);
    DeviceBuf<double> d_Z(static_cast<std::size_t>(n) * l);
    {
        const std::size_t total = static_cast<std::size_t>(n) * l;
        const int blocks = static_cast<int>(std::min<std::size_t>(((total + 1) / 2 + 255) / 256, 65535));
        kernel_fill_gaussian_f64<<<std::max(1, blocks), 256, 0, stream>>>(d_Q.get(), total, cfg.seed);
        HSK_CUDA_CHECK(cudaGetLastError());
    }
    if (has_seed) {
        HSK_CUDA_CHECK(cudaMemcpyAsync(d_Q.get(), cfg.d_seed_V,
                                       mul_size_t(sizeof(double), mul_size_t(static_cast<std::size_t>(n), static_cast<std::size_t>(seed_k))),
                                       cudaMemcpyDeviceToDevice, stream));
    }
    qr_inplace_f64(H.solver(), d_Q.get(), n, l, /*form_q=*/true, nullptr, stream);

    DeviceBuf<double> d_K(static_cast<std::size_t>(n) * Ks);
    int k_filled = 0;

    if ((cfg.use_krylov && has_seed) || q == 0) {
        const int take = std::min(l, Ks - k_filled);
        HSK_CUDA_CHECK(cudaMemcpyAsync(d_K.get(), d_Q.get(),
                                       mul_size_t(sizeof(double), mul_size_t(static_cast<std::size_t>(n), static_cast<std::size_t>(take))),
                                       cudaMemcpyDeviceToDevice, stream));
        k_filled += take;
    }

    double frob_A_sq = 0.0;
    DeviceBuf<double> d_proj;
    if (cfg.use_krylov) {
        d_proj.alloc(static_cast<std::size_t>(Ks) * l);
    }
    DeviceBuf<double> d_R(static_cast<std::size_t>(l) * l);
    DeviceBuf<double> d_col_norms(l);
    DeviceBuf<int>    d_mask(l);
    std::vector<double> h_col_norms(l);
    std::vector<double> h_rdiag(l);
    std::vector<int>    h_mask(l);

    auto reorth_against_K = [&](double* d_mat) {
        if (cfg.use_krylov && k_filled > 0 && k_filled < n) {
            HSK_CUBLAS_CHECK(cublasSetStream(H.blas(), stream));
            for (int reorth = 0; reorth < 2; ++reorth) {
                HSK_CUBLAS_CHECK(cublasDgemm(H.blas(), CUBLAS_OP_T, CUBLAS_OP_N,
                                             k_filled, l, n, &one, d_K.get(), n, d_mat, n,
                                             &zero, d_proj.get(), k_filled));
                HSK_CUBLAS_CHECK(cublasDgemm(H.blas(), CUBLAS_OP_N, CUBLAS_OP_N,
                                             n, l, k_filled, &neg_one, d_K.get(), n, d_proj.get(), k_filled,
                                             &one, d_mat, n));
            }
        }
    };

    // Refills the columns of d_mat whose norm is <= tol with new directions orthogonal to d_K.
    int refills = 0;  // counts over one step, so no two refilled columns share a stream
    auto refill_dropped = [&](double* d_mat, const std::vector<double>& norms, double tol,
                              std::uint64_t base, std::uint64_t salt) {
        const int before = refills;
        for (int j = 0; j < l; ++j) h_mask[j] = std::abs(norms[j]) <= tol ? ++refills : 0;
        if (refills == before) return false;
        HSK_CUDA_CHECK(cudaMemcpyAsync(d_mask.get(), h_mask.data(),
                                       sizeof(int) * l, cudaMemcpyHostToDevice, stream));
        const unsigned int gx = kernel_grid(static_cast<std::size_t>(n) / 2 + n % 2);
        const unsigned int gy = static_cast<unsigned int>(std::min(l, 65535));
        kernel_replace_cols_gaussian_f64<<<dim3(gx, gy), 256, 0, stream>>>(
            d_mat, n, l, d_mask.get(), base, salt);
        HSK_CUDA_CHECK(cudaGetLastError());
        reorth_against_K(d_mat);
        return true;
    };

    for (int step = 0; step < q; ++step) {
        double pass_frob_sq = 0.0;
        fused_ata_pass(d_Q.get(), l, d_Z.get(), (step == 0 ? &pass_frob_sq : nullptr));
        if (step == 0) {
            frob_A_sq = pass_frob_sq;
            // Exact zero-matrix guard (handled independently of scale)
            if (frob_A_sq == 0.0) {
                if (k_filled < k) {
                    const int take = std::min(l, Ks);
                    HSK_CUDA_CHECK(cudaMemcpyAsync(d_K.get(), d_Q.get(),
                                                   mul_size_t(sizeof(double), mul_size_t(static_cast<std::size_t>(n), static_cast<std::size_t>(take))),
                                                   cudaMemcpyDeviceToDevice, stream));
                    k_filled = take;
                }
                break;
            }
        }

        reorth_against_K(d_Z.get());

        // Scale-invariant early-stop (no 1.0 floor!) using 64-bit-safe device Frobenius norm
        const double z_frob = device_frob_norm_f64(d_Z.get(), mul_size_t(static_cast<std::size_t>(n), static_cast<std::size_t>(l)), stream);
        const double z_tol = 1e-13 * frob_A_sq;
        if (cfg.use_krylov && k_filled >= k && z_frob <= z_tol) {
            break;
        }

        // Mid-loop rank-drop guard (4b):
        // 1) Replace any pre-QR zero columns in d_Z before Householder QR so orgqr
        //    cannot pollute later columns with arbitrary e_j directions.
        const double r_tol = 1e-13 * frob_A_sq;
        const std::uint64_t base = hsk1::splitmix64(
            cfg.seed ^ (static_cast<std::uint64_t>(step + 1) * 0x9E3779B97F4A7C15ULL));
        refills = 0;
        const unsigned int col_grd = static_cast<unsigned int>(std::min(l, 65535));
        kernel_col_norms_f64<<<std::max(1u, col_grd), 256, 0, stream>>>(d_Z.get(), n, l, d_col_norms.get());
        HSK_CUDA_CHECK(cudaGetLastError());
        HSK_CUDA_CHECK(cudaMemcpyAsync(h_col_norms.data(), d_col_norms.get(),
                                       sizeof(double) * l, cudaMemcpyDeviceToHost, stream));
        HSK_CUDA_CHECK(cudaStreamSynchronize(stream));
        refill_dropped(d_Z.get(), h_col_norms, r_tol, base, 0x9E3779B97F4A7C15ULL);

        qr_inplace_f64(H.solver(), d_Z.get(), n, l, /*form_q=*/true, d_R.get(), stream);
        std::swap(d_Q, d_Z);

        // 2) Check |R(j, j)| (NOT post-orgqr norms of d_Q, which are always 1.0) to
        //    replace linearly dependent nullspace columns with fresh directions orthogonal to d_K.
        HSK_CUDA_CHECK(cudaMemcpy2DAsync(
            h_rdiag.data(), sizeof(double),
            d_R.get(), sizeof(double) * (static_cast<std::size_t>(l) + 1),
            sizeof(double), static_cast<std::size_t>(l),
            cudaMemcpyDeviceToHost, stream));
        HSK_CUDA_CHECK(cudaStreamSynchronize(stream));
        if (refill_dropped(d_Q.get(), h_rdiag, r_tol, base, 0xBF58476D1CE4E5B9ULL))
            qr_inplace_f64(H.solver(), d_Q.get(), n, l, /*form_q=*/true, nullptr, stream);

        if (cfg.use_krylov && k_filled < Ks) {
            const int take = std::min(l, Ks - k_filled);
            HSK_CUDA_CHECK(cudaMemcpyAsync(d_K.get() + static_cast<std::size_t>(k_filled) * n, d_Q.get(),
                                           mul_size_t(sizeof(double), mul_size_t(static_cast<std::size_t>(n), static_cast<std::size_t>(take))),
                                           cudaMemcpyDeviceToDevice, stream));
            k_filled += take;
        }
    }

    if (!cfg.use_krylov) {
        k_filled = std::min(l, Ks);
        HSK_CUDA_CHECK(cudaMemcpyAsync(d_K.get(), d_Q.get(),
                                       mul_size_t(sizeof(double), mul_size_t(static_cast<std::size_t>(n), static_cast<std::size_t>(k_filled))),
                                       cudaMemcpyDeviceToDevice, stream));
    }

    d_proj.free();
    d_R.free();
    d_col_norms.free();
    d_mask.free();
    d_Q.free();
    d_Z.free();

    const int kw = k_filled;
    if (kw > l) {
        qr_inplace_f64(H.solver(), d_K.get(), n, kw, /*form_q=*/true, nullptr, stream);
    }

    // Zero-Sync Streaming TSQR
    DeviceBuf<double> d_R_acc(static_cast<std::size_t>(kw) * kw);
    DeviceBuf<double> d_stack(static_cast<std::size_t>(kw + max_tile_rows) * kw);

    ReusableQrWorkspace tsqr_ws;
    tsqr_ws.init(H.solver(), kw + max_tile_rows, kw, /*need_q=*/false, num_tiles, stream);
    int r_cur = 0;

    streaming_apply_pass(d_K.get(), kw, [&](int /*tile_idx*/, int /*row_off*/, int mr,
                                            const double* d_Wi, cudaStream_t cstream) {
        const int h = r_cur + mr;
        dim3 blk(16, 16);
        const unsigned int gx = static_cast<unsigned int>(std::min((h + 15) / 16, 65535));
        const unsigned int gy = static_cast<unsigned int>(std::min((kw + 15) / 16, 65535));
        dim3 grd(std::max(1u, gx), std::max(1u, gy));
        kernel_vstack_f64<<<grd, blk, 0, cstream>>>(d_R_acc.get(), r_cur, d_Wi, mr, d_stack.get(), kw);
        HSK_CUDA_CHECK(cudaGetLastError());

        tsqr_ws.qr_async(H.solver(), d_stack.get(), h, kw, /*form_q=*/false, d_R_acc.get(), cstream);
        r_cur = std::min(h, kw);
    });
    tsqr_ws.check_all_info(stream);
    d_stack.free();

    DeviceBuf<double> d_Ur(static_cast<std::size_t>(r_cur) * kw);
    DeviceBuf<double> d_Sr(kw);
    DeviceBuf<double> d_Vtr(static_cast<std::size_t>(kw) * kw);
    small_svd_f64(H.solver(), d_R_acc.get(), r_cur, kw, d_Ur.get(), d_Sr.get(), d_Vtr.get(), stream);
    d_R_acc.free();
    d_Ur.free();

    DeviceBuf<double> out_S(k);
    DeviceBuf<double> out_V(static_cast<std::size_t>(n) * k);
    HSK_CUDA_CHECK(cudaMemcpyAsync(out_S.get(), d_Sr.get(), sizeof(double) * k,
                                   cudaMemcpyDeviceToDevice, stream));
    HSK_CUBLAS_CHECK(cublasSetStream(H.blas(), stream));
    HSK_CUBLAS_CHECK(cublasDgemm(H.blas(), CUBLAS_OP_N, CUBLAS_OP_T,
                                 n, k, kw, &one, d_K.get(), n, d_Vtr.get(), kw, &zero, out_V.get(), n));
    d_K.free(); d_Sr.free(); d_Vtr.free();

    std::vector<double> h_S(k);
    HSK_CUDA_CHECK(cudaMemcpyAsync(h_S.data(), out_S.get(), sizeof(double) * k,
                                   cudaMemcpyDeviceToHost, stream));
    HSK_CUDA_CHECK(cudaStreamSynchronize(stream));
    double captured_sq = 0.0;
    for (int j = 0; j < k; ++j) captured_sq += h_S[j] * h_S[j];

    DeviceBuf<double> out_U;
    if (cfg.compute_U) {
        out_U.alloc(static_cast<std::size_t>(m) * k);
        // Scale-invariant singular-value threshold (no 1.0 floor!)
        const double eps = 1e-14 * (h_S.empty() ? 0.0 : h_S[0]);
        streaming_apply_pass(out_V.get(), k, [&](int /*tile_idx*/, int row_off, int mr,
                                                 const double* d_Wi, cudaStream_t cstream) {
            HSK_CUDA_CHECK(cudaMemcpy2DAsync(
                out_U.get() + row_off, sizeof(double) * m,
                d_Wi,                  sizeof(double) * mr,
                sizeof(double) * mr, k,
                cudaMemcpyDeviceToDevice, cstream));
        });
        dim3 blk(16, 16);
        dim3 grd(std::min((m + 15) / 16, 65535), std::min((k + 15) / 16, 65535));
        kernel_scale_cols_inv_f64<<<grd, blk, 0, stream>>>(out_U.get(), m, k, out_S.get(), eps);
        HSK_CUDA_CHECK(cudaGetLastError());
        HSK_CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    SvdResultGpu res;
    res.m = m; res.n = n; res.k = k;
    res.frob_A = std::sqrt(std::max(0.0, frob_A_sq));
    res.rel_frob_error = (frob_A_sq > 0.0)
        ? std::sqrt(std::max(0.0, frob_A_sq - captured_sq) / frob_A_sq)
        : 0.0;
    res.d_U = out_U.release();
    res.d_S = out_S.release();
    res.d_V = out_V.release();
    return res;
}

}  // namespace detail

inline SvdResultGpu pipelined_block_krylov_svd(const DensePinnedTiles& tiles,
                                               const BlockKrylovConfig& cfg,
                                               CudaContext* ctx = nullptr) {
    if (tiles.m < 1 || tiles.n < 1 || tiles.tile_rows < 1 || tiles.num_tiles < 1 || !tiles.h_pinned_data) {
        throw std::invalid_argument("pipelined_block_krylov_svd(Dense): tiles not allocated");
    }
    if (cfg.rank < 1 || cfg.oversample < 0) {
        throw std::invalid_argument("BlockKrylovConfig: rank must be >= 1 and oversample >= 0");
    }
    const int m = tiles.m, n = tiles.n, max_mr = tiles.tile_rows;
    CudaStream copy_stream, compute_stream;
    detail::ScopedContext H(ctx);
    HSK_CUBLAS_CHECK(cublasSetStream(H.blas(), compute_stream));

    DeviceBuf<double> d_tile[2];
    for (int i = 0; i < 2; ++i) {
        d_tile[i].alloc(static_cast<std::size_t>(max_mr) * n);
    }

    auto fused_ata = [&](const double* d_Q, int l, double* d_Z, double* frob_sq_out) {
        DeviceBuf<double> d_Yi(static_cast<std::size_t>(max_mr) * l);
        DeviceBuf<double> d_frob;
        HSK_CUDA_CHECK(cudaMemsetAsync(d_Z, 0, sizeof(double) * static_cast<std::size_t>(n) * l, compute_stream));
        if (frob_sq_out) {
            d_frob.alloc(1);
            d_frob.zero(compute_stream);
        }
        HSK_CUBLAS_CHECK(cublasSetStream(H.blas(), compute_stream));
        const double one = 1.0, zero = 0.0;

        detail::run_double_buffered_pipeline(
            tiles.num_tiles, copy_stream, compute_stream,
            [&](int t, int slot, cudaStream_t st) {
                const int mr = tiles.rows_in_tile(t);
                HSK_CUDA_CHECK(cudaMemcpyAsync(
                    d_tile[slot].get(), tiles.tile_ptr(t),
                    sizeof(double) * static_cast<std::size_t>(mr) * n,
                    cudaMemcpyHostToDevice, st));
            },
            [&](int t, int slot, cudaStream_t st) {
                const int mr = tiles.rows_in_tile(t);
                if (d_frob) {
                    const std::size_t cnt = static_cast<std::size_t>(mr) * n;
                    const int blks = static_cast<int>(std::min<std::size_t>((cnt + 255) / 256, 1024));
                    detail::kernel_accum_frob_sq_f64<<<std::max(1, blks), 256, 0, st>>>(
                        d_tile[slot].get(), cnt, d_frob.get());
                }
                HSK_CUBLAS_CHECK(cublasDgemm(H.blas(), CUBLAS_OP_T, CUBLAS_OP_N,
                                             mr, l, n, &one, d_tile[slot].get(), n, d_Q, n,
                                             &zero, d_Yi.get(), mr));
                HSK_CUBLAS_CHECK(cublasDgemm(H.blas(), CUBLAS_OP_N, CUBLAS_OP_N,
                                             n, l, mr, &one, d_tile[slot].get(), n, d_Yi.get(), mr,
                                             &one, d_Z, n));
            });

        if (frob_sq_out) {
            HSK_CUDA_CHECK(cudaMemcpy(frob_sq_out, d_frob.get(), sizeof(double), cudaMemcpyDeviceToHost));
        }
        HSK_CUBLAS_CHECK(cublasSetStream(H.blas(), 0));
    };

    auto stream_apply = [&](const double* d_X, int cols,
                            std::function<void(int, int, int, const double*, cudaStream_t)> consume) {
        DeviceBuf<double> d_Wi(static_cast<std::size_t>(max_mr) * cols);
        HSK_CUBLAS_CHECK(cublasSetStream(H.blas(), compute_stream));
        const double one = 1.0, zero = 0.0;

        detail::run_double_buffered_pipeline(
            tiles.num_tiles, copy_stream, compute_stream,
            [&](int t, int slot, cudaStream_t st) {
                const int mr = tiles.rows_in_tile(t);
                HSK_CUDA_CHECK(cudaMemcpyAsync(
                    d_tile[slot].get(), tiles.tile_ptr(t),
                    sizeof(double) * static_cast<std::size_t>(mr) * n,
                    cudaMemcpyHostToDevice, st));
            },
            [&](int t, int slot, cudaStream_t st) {
                const int mr = tiles.rows_in_tile(t);
                HSK_CUBLAS_CHECK(cublasDgemm(H.blas(), CUBLAS_OP_T, CUBLAS_OP_N,
                                             mr, cols, n, &one, d_tile[slot].get(), n, d_X, n,
                                             &zero, d_Wi.get(), mr));
                consume(t, t * max_mr, mr, d_Wi.get(), st);
            });
        HSK_CUBLAS_CHECK(cublasSetStream(H.blas(), 0));
    };

    return detail::block_krylov_tsqr_core(
        m, n, max_mr, tiles.num_tiles, cfg, &H.ref(), compute_stream, fused_ata, stream_apply);
}

inline SvdResultGpu pipelined_block_krylov_svd(const CsrPinnedTiles& tiles,
                                               const BlockKrylovConfig& cfg,
                                               CudaContext* ctx = nullptr,
                                               const double* h_col_mean = nullptr) {
    if (tiles.m < 1 || tiles.n < 1 || tiles.tile_rows < 1 || tiles.num_tiles < 1) {
        throw std::invalid_argument("pipelined_block_krylov_svd(CSR): tiles not initialized");
    }
    if (cfg.rank < 1 || cfg.oversample < 0) {
        throw std::invalid_argument("BlockKrylovConfig: rank must be >= 1 and oversample >= 0");
    }
    const int m = tiles.m, n = tiles.n, max_mr = tiles.tile_rows;
    const int max_nnz = std::max(1, tiles.max_tile_nnz);
    CudaStream copy_stream, compute_stream;
    detail::ScopedContext H(ctx);

    DeviceBuf<int>    d_indptr[2], d_indices[2];
    DeviceBuf<double> d_vals[2];
    for (int i = 0; i < 2; ++i) {
        d_indptr[i].alloc(max_mr + 1);
        d_indices[i].alloc(max_nnz);
        d_vals[i].alloc(max_nnz);
    }
    DeviceBuf<double> d_mu;
    if (h_col_mean) {
        d_mu.alloc(n);
        HSK_CUDA_CHECK(cudaMemcpyAsync(d_mu.get(), h_col_mean, sizeof(double) * static_cast<std::size_t>(n),
                                       cudaMemcpyHostToDevice, compute_stream));
    }
    double centered_frob_sq_host = 0.0;
    if (h_col_mean) {
        long double mu_sq = 0.0L;
        for (int c = 0; c < n; ++c) mu_sq += static_cast<long double>(h_col_mean[c]) * h_col_mean[c];
        long double total = static_cast<long double>(m) * mu_sq;
        for (int t = 0; t < tiles.num_tiles; ++t) {
            const int mr = tiles.tile_row_counts[t];
            const int nnz_t = tiles.tile_nnz_counts[t];
            const int* hp = tiles.h_indptr[t];
            const int* hi = tiles.h_indices[t];
            const double* hv = tiles.h_vals[t];
            for (int r = 0; r < mr; ++r) {
                for (int p = hp[r]; p < hp[r + 1]; ++p) {
                    const int c = hi[p];
                    const long double v = hv[p];
                    const long double mu = h_col_mean[c];
                    total += (v - mu) * (v - mu) - mu * mu;
                }
            }
            (void)nnz_t;
        }
        centered_frob_sq_host = static_cast<double>(std::max(0.0L, total));
    }

    auto fused_ata = [&](const double* d_Q, int l, double* d_Z, double* frob_sq_out) {
        DeviceBuf<double> d_Qt(static_cast<std::size_t>(l) * n);
        DeviceBuf<double> d_Zt(static_cast<std::size_t>(l) * n);
        DeviceBuf<double> d_Yt(static_cast<std::size_t>(max_mr) * l);
        DeviceBuf<double> d_mu_q, d_sum_y, d_Yhit;
        DeviceBuf<double> d_frob;
        d_Zt.zero(compute_stream);
        if (d_mu) {
            d_mu_q.alloc(l);
            d_sum_y.alloc(l);
            d_sum_y.zero(compute_stream);
            d_Yhit.alloc(static_cast<std::size_t>(n) * l);
            d_Yhit.zero(compute_stream);
            const double one = 1.0, zero = 0.0;
            HSK_CUBLAS_CHECK(cublasSetStream(H.blas(), compute_stream));
            HSK_CUBLAS_CHECK(cublasDgemv(H.blas(), CUBLAS_OP_T, n, l, &one, d_Q, n,
                                         d_mu.get(), 1, &zero, d_mu_q.get(), 1));
            HSK_CUBLAS_CHECK(cublasSetStream(H.blas(), 0));
        }
        if (frob_sq_out && !d_mu) {
            d_frob.alloc(1);
            d_frob.zero(compute_stream);
        }
        if (frob_sq_out && d_mu) *frob_sq_out = centered_frob_sq_host;
        detail::launch_transpose_f64(d_Q, n, l, d_Qt.get(), compute_stream);

        const int tpb = std::min(256, std::max(32, ((std::min(l, 256) + 31) / 32) * 32));
        detail::run_double_buffered_pipeline(
            tiles.num_tiles, copy_stream, compute_stream,
            [&](int t, int slot, cudaStream_t st) {
                const int mr = tiles.tile_row_counts[t];
                const int nnz_t = tiles.tile_nnz_counts[t];
                HSK_CUDA_CHECK(cudaMemcpyAsync(d_indptr[slot].get(), tiles.h_indptr[t],
                                               sizeof(int) * (mr + 1), cudaMemcpyHostToDevice, st));
                if (nnz_t > 0) {
                    HSK_CUDA_CHECK(cudaMemcpyAsync(d_indices[slot].get(), tiles.h_indices[t],
                                                   sizeof(int) * nnz_t, cudaMemcpyHostToDevice, st));
                    HSK_CUDA_CHECK(cudaMemcpyAsync(d_vals[slot].get(), tiles.h_vals[t],
                                                   sizeof(double) * nnz_t, cudaMemcpyHostToDevice, st));
                }
            },
            [&](int t, int slot, cudaStream_t st) {
                const int mr = tiles.tile_row_counts[t];
                const unsigned int grid_mr = static_cast<unsigned int>(std::max(1, std::min(mr, 65535)));
                kernel_csr_fused_ata_f64<<<grid_mr, tpb, 0, st>>>(
                    d_indptr[slot].get(), d_indices[slot].get(), d_vals[slot].get(),
                    mr, n, l, d_Qt.get(), d_Zt.get(), d_Yt.get(), d_mu ? d_mu.get() : nullptr,
                    d_mu_q ? d_mu_q.get() : nullptr, d_sum_y ? d_sum_y.get() : nullptr,
                    d_Yhit ? d_Yhit.get() : nullptr, d_frob.get());
                HSK_CUDA_CHECK(cudaGetLastError());
            });

        if (d_mu) {
            const std::size_t total = static_cast<std::size_t>(n) * l;
            const unsigned int blocks = static_cast<unsigned int>(std::min<std::size_t>((total + 255) / 256, 65535));
            kernel_csr_center_correction_f64<<<std::max(1u, blocks), 256, 0, compute_stream>>>(
                d_Zt.get(), n, l, d_mu.get(), d_sum_y.get(), d_Yhit.get());
            HSK_CUDA_CHECK(cudaGetLastError());
        }

        detail::launch_transpose_f64(d_Zt.get(), l, n, d_Z, compute_stream);
        HSK_CUDA_CHECK(cudaStreamSynchronize(compute_stream));
        if (frob_sq_out && !d_mu) {
            HSK_CUDA_CHECK(cudaMemcpy(frob_sq_out, d_frob.get(), sizeof(double), cudaMemcpyDeviceToHost));
        }
    };

    auto stream_apply = [&](const double* d_X, int cols,
                            std::function<void(int, int, int, const double*, cudaStream_t)> consume) {
        DeviceBuf<double> d_Xt(static_cast<std::size_t>(cols) * n);
        DeviceBuf<double> d_Wi_t(static_cast<std::size_t>(cols) * max_mr);
        DeviceBuf<double> d_Wi(static_cast<std::size_t>(max_mr) * cols);
        DeviceBuf<double> d_mu_x;
        detail::launch_transpose_f64(d_X, n, cols, d_Xt.get(), compute_stream);
        if (d_mu) {
            d_mu_x.alloc(cols);
            kernel_csr_mu_dot_f64<<<std::max(1, std::min(cols, 65535)), 256, 0, compute_stream>>>(
                d_mu.get(), d_Xt.get(), n, cols, d_mu_x.get());
            HSK_CUDA_CHECK(cudaGetLastError());
        }
        const int tpb = std::min(256, std::max(32, ((std::min(cols, 256) + 31) / 32) * 32));

        detail::run_double_buffered_pipeline(
            tiles.num_tiles, copy_stream, compute_stream,
            [&](int t, int slot, cudaStream_t st) {
                const int mr = tiles.tile_row_counts[t];
                const int nnz_t = tiles.tile_nnz_counts[t];
                HSK_CUDA_CHECK(cudaMemcpyAsync(d_indptr[slot].get(), tiles.h_indptr[t],
                                               sizeof(int) * (mr + 1), cudaMemcpyHostToDevice, st));
                if (nnz_t > 0) {
                    HSK_CUDA_CHECK(cudaMemcpyAsync(d_indices[slot].get(), tiles.h_indices[t],
                                                   sizeof(int) * nnz_t, cudaMemcpyHostToDevice, st));
                    HSK_CUDA_CHECK(cudaMemcpyAsync(d_vals[slot].get(), tiles.h_vals[t],
                                                   sizeof(double) * nnz_t, cudaMemcpyHostToDevice, st));
                }
            },
            [&](int t, int slot, cudaStream_t st) {
                const int mr = tiles.tile_row_counts[t];
                const unsigned int grid_mr = static_cast<unsigned int>(std::max(1, std::min(mr, 65535)));
                kernel_csr_spmm_transposed_f64<<<grid_mr, tpb, 0, st>>>(
                    d_indptr[slot].get(), d_indices[slot].get(), d_vals[slot].get(),
                    mr, cols, d_Xt.get(), d_Wi_t.get(), d_mu_x ? d_mu_x.get() : nullptr,
                    d_mu ? d_mu.get() : nullptr);
                HSK_CUDA_CHECK(cudaGetLastError());
                detail::launch_transpose_f64(d_Wi_t.get(), cols, mr, d_Wi.get(), st);
                consume(t, t * max_mr, mr, d_Wi.get(), st);
            });
    };

    return detail::block_krylov_tsqr_core(
        m, n, max_mr, tiles.num_tiles, cfg, &H.ref(), compute_stream, fused_ata, stream_apply);
}

// -----------------------------------------------------------------------------
// Out-of-core dense stream via a 2-slot pinned-host ring buffer.
//   fill(tile_idx, row_offset, rows, h_dst) must write the row-major [rows x n] FP64 tile
//   A[row_offset : row_offset + rows, :] into the pinned slot h_dst (capacity tile_rows * n).
//   It is called once per tile per pass, so the source must be re-readable (memmap,
//   Parquet row groups, ...). While the GPU consumes one slot, the host fills the other —
//   at most 2 * tile_rows * n doubles of pinned memory regardless of m.
// Exceptions thrown inside `fill` propagate out unchanged (after streams are drained).
// -----------------------------------------------------------------------------
using DenseTileFillFn = std::function<void(int tile_idx, int row_offset, int rows, double* h_dst)>;

inline SvdResultGpu pipelined_block_krylov_svd(int m, int n, int tile_rows,
                                               const DenseTileFillFn& fill,
                                               const BlockKrylovConfig& cfg,
                                               CudaContext* ctx = nullptr) {
    if (m < 1 || n < 1 || tile_rows < 1) {
        throw std::invalid_argument("pipelined_block_krylov_svd(ring): m, n, tile_rows must be >= 1");
    }
    if (!fill) {
        throw std::invalid_argument("pipelined_block_krylov_svd(ring): fill callback is empty");
    }
    if (cfg.rank < 1 || cfg.oversample < 0) {
        throw std::invalid_argument("BlockKrylovConfig: rank must be >= 1 and oversample >= 0");
    }
    const int max_mr = std::min(tile_rows, m);
    const int num_tiles = (m + max_mr - 1) / max_mr;
    const std::size_t slot_elems = static_cast<std::size_t>(max_mr) * static_cast<std::size_t>(n);
    CudaStream copy_stream, compute_stream;
    detail::ScopedContext H(ctx);

    struct PinnedRing {
        double* slot[2] = {nullptr, nullptr};
        ~PinnedRing() { for (double* p : slot) if (p) cudaFreeHost(p); }
    } ring;
    for (int i = 0; i < 2; ++i) {
        HSK_CUDA_CHECK(cudaMallocHost(&ring.slot[i], sizeof(double) * slot_elems));
    }
    DeviceBuf<double> d_tile[2];
    for (int i = 0; i < 2; ++i) d_tile[i].alloc(slot_elems);

    auto rows_in_tile = [&](int t) { return std::min(max_mr, m - t * max_mr); };
    // The host must not overwrite a pinned slot while its previous H2D copy is in flight:
    // run_double_buffered_pipeline already makes copy_stream wait on ev_done[slot]; we also
    // drain copy_stream before the host-side fill (compute keeps overlapping with the fill).
    auto copy_tile = [&](int t, int slot, cudaStream_t st) {
        HSK_CUDA_CHECK(cudaStreamSynchronize(st));
        const int mr = rows_in_tile(t);
        fill(t, t * max_mr, mr, ring.slot[slot]);
        HSK_CUDA_CHECK(cudaMemcpyAsync(d_tile[slot].get(), ring.slot[slot],
                                       sizeof(double) * static_cast<std::size_t>(mr) * n,
                                       cudaMemcpyHostToDevice, st));
    };
    auto drain = [&]() noexcept {
        cudaStreamSynchronize(copy_stream);
        cudaStreamSynchronize(compute_stream);
        cublasSetStream(H.blas(), 0);
    };

    auto fused_ata = [&](const double* d_Q, int l, double* d_Z, double* frob_sq_out) {
        DeviceBuf<double> d_Yi(static_cast<std::size_t>(max_mr) * l);
        DeviceBuf<double> d_frob;
        HSK_CUDA_CHECK(cudaMemsetAsync(d_Z, 0, sizeof(double) * static_cast<std::size_t>(n) * l, compute_stream));
        if (frob_sq_out) {
            d_frob.alloc(1);
            d_frob.zero(compute_stream);
        }
        HSK_CUBLAS_CHECK(cublasSetStream(H.blas(), compute_stream));
        const double one = 1.0, zero = 0.0;
        try {
            detail::run_double_buffered_pipeline(
                num_tiles, copy_stream, compute_stream, copy_tile,
                [&](int t, int slot, cudaStream_t st) {
                    const int mr = rows_in_tile(t);
                    if (d_frob) {
                        const std::size_t cnt = static_cast<std::size_t>(mr) * n;
                        const int blks = static_cast<int>(std::min<std::size_t>((cnt + 255) / 256, 1024));
                        detail::kernel_accum_frob_sq_f64<<<std::max(1, blks), 256, 0, st>>>(
                            d_tile[slot].get(), cnt, d_frob.get());
                        HSK_CUDA_CHECK(cudaGetLastError());
                    }
                    HSK_CUBLAS_CHECK(cublasDgemm(H.blas(), CUBLAS_OP_T, CUBLAS_OP_N,
                                                 mr, l, n, &one, d_tile[slot].get(), n, d_Q, n,
                                                 &zero, d_Yi.get(), mr));
                    HSK_CUBLAS_CHECK(cublasDgemm(H.blas(), CUBLAS_OP_N, CUBLAS_OP_N,
                                                 n, l, mr, &one, d_tile[slot].get(), n, d_Yi.get(), mr,
                                                 &one, d_Z, n));
                });
        } catch (...) {
            drain();
            throw;
        }
        if (frob_sq_out) {
            HSK_CUDA_CHECK(cudaMemcpy(frob_sq_out, d_frob.get(), sizeof(double), cudaMemcpyDeviceToHost));
        }
        HSK_CUBLAS_CHECK(cublasSetStream(H.blas(), 0));
    };

    auto stream_apply = [&](const double* d_X, int cols,
                            std::function<void(int, int, int, const double*, cudaStream_t)> consume) {
        DeviceBuf<double> d_Wi(static_cast<std::size_t>(max_mr) * cols);
        HSK_CUBLAS_CHECK(cublasSetStream(H.blas(), compute_stream));
        const double one = 1.0, zero = 0.0;
        try {
            detail::run_double_buffered_pipeline(
                num_tiles, copy_stream, compute_stream, copy_tile,
                [&](int t, int slot, cudaStream_t st) {
                    const int mr = rows_in_tile(t);
                    HSK_CUBLAS_CHECK(cublasDgemm(H.blas(), CUBLAS_OP_T, CUBLAS_OP_N,
                                                 mr, cols, n, &one, d_tile[slot].get(), n, d_X, n,
                                                 &zero, d_Wi.get(), mr));
                    consume(t, t * max_mr, mr, d_Wi.get(), st);
                });
        } catch (...) {
            drain();
            throw;
        }
        HSK_CUBLAS_CHECK(cublasSetStream(H.blas(), 0));
    };

    return detail::block_krylov_tsqr_core(
        m, n, max_mr, num_tiles, cfg, &H.ref(), compute_stream, fused_ata, stream_apply);
}

// =============================================================================
//  SECTION 5: Track 3.2 — Hoisted-Workspace Symmetric Tiled Implicit Kernel
//             Randomized Nystrom (Frangella-Tropp-Udell) & Nystrom-PCG Solver
// =============================================================================
enum class KernelType : int { RBF = 0, Linear = 1, Cosine = 2 };

namespace detail {

inline void check_kernel_config(KernelType kt, double gamma) {
    if (kt != KernelType::RBF && kt != KernelType::Linear && kt != KernelType::Cosine)
        throw std::invalid_argument("unknown kernel type");
    if (!std::isfinite(gamma) || (kt == KernelType::RBF && gamma < 0.0))
        throw std::invalid_argument("gamma must be finite (>= 0 for RBF)");
}

template <typename T>
inline void kernel_gemm(cublasHandle_t blas, cublasOperation_t op_a, cublasOperation_t op_b,
                        int m, int n, int k, T alpha, const T* a, int lda,
                        const T* b, int ldb, T beta, T* c, int ldc) {
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>,
                  "kernel_gemm requires float or double");
    if constexpr (std::is_same_v<T, float>) {
        HSK_CUBLAS_CHECK(cublasSgemm(blas, op_a, op_b, m, n, k,
                                     &alpha, a, lda, b, ldb, &beta, c, ldc));
    } else {
        HSK_CUBLAS_CHECK(cublasDgemm(blas, op_a, op_b, m, n, k,
                                     &alpha, a, lda, b, ldb, &beta, c, ldc));
    }
}

template <typename T>
__device__ __forceinline__ T rbf_fma(T a, T b, T c) {
    if constexpr (std::is_same_v<T, float>) return fmaf(a, b, c);
    else return fma(a, b, c);
}

template <typename T>
__device__ __forceinline__ T rbf_exp(T scaled_sq) {
    if constexpr (std::is_same_v<T, float>) return expf(-scaled_sq);
    else return exp(-scaled_sq);
}

template <typename T>
inline T rbf_native_root(double root_gamma) {
    if constexpr (std::is_same_v<T, float>) {
        // Zero marks a root that needs widening (or gamma == 0).
        if (root_gamma < std::numeric_limits<float>::min() ||
            root_gamma > std::numeric_limits<float>::max()) return 0.0f;
    }
    return static_cast<T>(root_gamma);
}

// A 256-thread block prepares one row at a time. Scale before normalising
// so finite, non-zero rows can be normalised even at extreme magnitudes.
template <typename T, bool Normalize>
__global__ void kernel_prepare_rows(const T* __restrict__ X, int rows, int d,
                                     T* __restrict__ normalized,
                                     T* __restrict__ norms_sq) {
    using Acc = std::conditional_t<Normalize, double, T>;
    __shared__ Acc partial[256];
    const unsigned int lane = threadIdx.x;
    for (std::size_t r = blockIdx.x; r < static_cast<std::size_t>(rows); r += gridDim.x) {
        const T* row = X + r * d;
        double scale = 1.0;
        if constexpr (Normalize) {
            double max_abs = 0.0;
            for (std::size_t f = lane; f < static_cast<std::size_t>(d); f += blockDim.x)
                max_abs = fmax(max_abs, fabs(static_cast<double>(row[f])));
            partial[lane] = max_abs;
            __syncthreads();
            for (unsigned int s = 128; s > 0; s >>= 1) {
                if (lane < s) partial[lane] = fmax(partial[lane], partial[lane + s]);
                __syncthreads();
            }
            scale = partial[0];
            __syncthreads();
        }

        Acc sum = 0;
        if constexpr (Normalize) {
            if (scale > 0.0) {
                for (std::size_t f = lane; f < static_cast<std::size_t>(d); f += blockDim.x) {
                    const double v = static_cast<double>(row[f]) / scale;
                    sum += v * v;
                }
            }
        } else {
            for (std::size_t f = lane; f < static_cast<std::size_t>(d); f += blockDim.x)
                sum = rbf_fma(row[f], row[f], sum);
        }
        partial[lane] = sum;
        __syncthreads();
        for (unsigned int s = 128; s > 0; s >>= 1) {
            if (lane < s) partial[lane] += partial[lane + s];
            __syncthreads();
        }

        if constexpr (Normalize) {
            const double norm = sqrt(partial[0]);
            T* out = normalized + r * d;
            for (std::size_t f = lane; f < static_cast<std::size_t>(d); f += blockDim.x)
                out[f] = norm > 0.0
                    ? static_cast<T>((static_cast<double>(row[f]) / scale) / norm) : T(0);
        } else {
            if (lane == 0) norms_sq[r] = partial[0];
        }
        __syncthreads();
    }
}

__device__ __forceinline__ double rbf_scaled_delta_wide(double x, double y, double root) {
    const double delta = x - y;
    // An overflowing subtraction has opposite-sign operands. Scale them first.
    return isfinite(delta) ? root * delta : root * x - root * y;
}

template <typename T, int BStride = 1>
__device__ __forceinline__ double rbf_from_rows_wide(const T* a, const T* b, int d,
                                                     double root_gamma) {
    double scaled_sq = 0.0;
    for (int f = 0; f < d; ++f) {
        const double z = rbf_scaled_delta_wide(a[f], b[std::size_t(f) * BStride], root_gamma);
        scaled_sq = fma(z, z, scaled_sq);
    }
    return rbf_exp(scaled_sq);
}

// Both forward callers handle gamma == 0 without evaluating pair distances.
template <typename T, int BStride = 1>
__device__ __forceinline__ T rbf_from_rows(const T* a, const T* b, int d,
                                           double root_gamma, T native_root) {
    if constexpr (std::is_same_v<T, float>) {
        if (native_root != 0.0f) {
            float scaled_sq = 0.0f;
            bool overflow = false;
            for (int f = 0; f < d; ++f) {
                const float delta = a[f] - b[std::size_t(f) * BStride];
                overflow |= isinf(delta);
                const float z = native_root * delta;
                scaled_sq = fmaf(z, z, scaled_sq);
            }
            if (!overflow) return rbf_exp(scaled_sq);
        }
    }
    return static_cast<T>(rbf_from_rows_wide<T, BStride>(a, b, d, root_gamma));
}

template <typename T>
__global__ void kernel_rbf_tile(T* __restrict__ G, int bm, int bn,
                                const T* XA, const T* XB, int d,
                                const T* na_sq, const T* nb_sq,
                                double root_gamma, T native_root, T roundoff) {
    const std::size_t count = static_cast<std::size_t>(bm) * bn;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += stride) {
        const std::size_t r = i % bm;
        const std::size_t c = i / bm;
        const T norm_sum = na_sq[r] + nb_sq[c];
        const T dist_sq = rbf_fma(T(-2), G[i], norm_sum);
        if (native_root == T(0) || !isfinite(dist_sq) || dist_sq <= roundoff * norm_sum) {
            G[i] = rbf_from_rows(XA + r * d, XB + c * d, d, root_gamma, native_root);
        } else {
            T scaled;
            if constexpr (std::is_same_v<T, float>) scaled = native_root * sqrtf(dist_sq);
            else scaled = native_root * sqrt(dist_sq);
            G[i] = rbf_exp(scaled * scaled);
        }
    }
}

template <typename T>
__device__ __forceinline__ T rbf_warp_sum(T x) {
    for (int offset = 16; offset > 0; offset >>= 1)
        x += __shfl_down_sync(0xffffffffu, x, offset);
    return x;  // Only lane zero holds the complete sum.
}

template <typename T>
__global__ void kernel_rbf_constant(int m, int n, const T* Omega, int l, T* Y) {
    __shared__ T warp_sums[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    for (std::size_t t = blockIdx.x; t < static_cast<std::size_t>(l); t += gridDim.x) {
        T sum = 0;
        for (std::size_t j = threadIdx.x; j < static_cast<std::size_t>(n); j += blockDim.x)
            sum += Omega[t * n + j];
        sum = rbf_warp_sum(sum);
        if (lane == 0) warp_sums[warp] = sum;
        __syncthreads();
        sum = 0;
        for (int w = 0; w < 8; ++w) sum += warp_sums[w];
        for (std::size_t r = threadIdx.x; r < static_cast<std::size_t>(m); r += blockDim.x)
            Y[t * m + r] = sum;
        __syncthreads();
    }
}

// One warp owns an XA row; each lane evaluates a different XB row and
// reuses that K value across eight output columns. All staging is block-local.
constexpr int kRbfFusedRows = 8;
constexpr int kRbfFusedCols = 8;

template <typename T, int MaxD>
__global__ void kernel_rbf_fused(const T* XA, int m, const T* XB, int n, int d,
                                 const T* Omega, int l, double root_gamma,
                                 T native_root, T* Y) {
    constexpr int kKeys = 32;
    __shared__ T a_tile[kRbfFusedRows][MaxD];
    __shared__ T b_tile[MaxD][kKeys + 1];  // Padded transpose for cooperative stores.
    __shared__ T omega_tile[kRbfFusedCols][kKeys];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const std::size_t row_tiles = (static_cast<std::size_t>(m) + kRbfFusedRows - 1) / kRbfFusedRows;
    const std::size_t col_tiles = (static_cast<std::size_t>(l) + kRbfFusedCols - 1) / kRbfFusedCols;
    for (std::size_t tile = blockIdx.x; tile < row_tiles * col_tiles; tile += gridDim.x) {
        const std::size_t r = (tile % row_tiles) * kRbfFusedRows + warp;
        const std::size_t t0 = (tile / row_tiles) * kRbfFusedCols;
        if (r < static_cast<std::size_t>(m)) {
            for (int f = lane; f < d; f += 32) a_tile[warp][f] = XA[r * d + f];
        }
        T sums[kRbfFusedCols] = {};
        for (std::size_t j0 = 0; j0 < static_cast<std::size_t>(n); j0 += kKeys) {
            const std::size_t j = j0 + lane;
            for (int e = threadIdx.x; e < kKeys * d; e += blockDim.x) {
                const int key = e / d;
                const int f = e % d;
                if (j0 + key < static_cast<std::size_t>(n))
                    b_tile[f][key] = XB[(j0 + key) * d + f];
            }
            if (t0 + warp < static_cast<std::size_t>(l) && j < static_cast<std::size_t>(n))
                omega_tile[warp][lane] = Omega[(t0 + warp) * n + j];
            __syncthreads();

            if (r < static_cast<std::size_t>(m) && j < static_cast<std::size_t>(n)) {
                const T k = rbf_from_rows<T, kKeys + 1>(
                    &a_tile[warp][0], &b_tile[0][lane], d, root_gamma, native_root);
                #pragma unroll
                for (int t = 0; t < kRbfFusedCols; ++t) {
                    if (t0 + t < static_cast<std::size_t>(l))
                        sums[t] = rbf_fma(k, omega_tile[t][lane], sums[t]);
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (int t = 0; t < kRbfFusedCols; ++t) {
            const T value = rbf_warp_sum(sums[t]);
            if (lane == 0 && r < static_cast<std::size_t>(m) && t0 + t < static_cast<std::size_t>(l))
                Y[(t0 + t) * m + r] = value;
        }
    }
}

// One warp per ordered pair. Feature accesses are coalesced; only the gamma
// contribution is accumulated in FP64 on the normal FP32 path.
template <typename T>
__global__ void kernel_rbf_vjp_tile(const T* XA, const T* XB, int d,
                                     int i0, int j0, int bm, int bn, const T* G,
                                     double gamma, double root, T native_root, bool self,
                                     T* grad_a, T* grad_b, double* grad_gamma) {
    constexpr unsigned int mask = 0xffffffffu;
    constexpr int kWarps = 4;
    __shared__ double gamma_sums[kWarps];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * kWarps;
    const std::size_t count = static_cast<std::size_t>(bm) * bn;
    double gamma_sum = 0.0;
    for (std::size_t p = static_cast<std::size_t>(blockIdx.x) * kWarps + warp;
         p < count; p += stride) {
        const std::size_t i = i0 + p % bm;
        const std::size_t j = j0 + p / bm;
        if (self && i == j) continue;
        const T g = G[p];
        if (g == T(0)) continue;
        const T* a = XA + i * d;
        const T* b = XB + j * d;
        T k = T(1);
        double wide_k = 1.0;
        double raw_sq = 0.0;
        bool wide = false;

        if constexpr (std::is_same_v<T, float>) {
            wide = gamma != 0.0 && native_root == T(0);
            if (!wide) {
                float scaled = 0.0f, raw = 0.0f;
                bool overflow = false, nonzero = false;
                for (std::size_t f = lane; f < static_cast<std::size_t>(d); f += 32) {
                    const float delta = a[f] - b[f];
                    overflow |= isinf(delta);
                    nonzero |= delta != 0.0f;
                    raw = fmaf(delta, delta, raw);
                    if (gamma != 0.0) {
                        const float z = native_root * delta;
                        scaled = fmaf(z, z, scaled);
                    }
                }
                wide = __any_sync(mask, overflow);
                if (!wide) {
                    const float norm2 = __shfl_sync(mask, rbf_warp_sum(raw), 0);
                    k = rbf_exp(__shfl_sync(mask, rbf_warp_sum(scaled), 0));
                    wide_k = k;
                    constexpr float kMinNormalF32 = 1.17549435e-38f;
                    if (isfinite(norm2) &&
                        (norm2 >= kMinNormalF32 || !__any_sync(mask, nonzero))) {
                        raw_sq = norm2;
                    } else {
                        // Only the gamma norm needs repair; keep the FP32 K and dX path.
                        double exact = 0.0;
                        for (std::size_t f = lane; f < static_cast<std::size_t>(d); f += 32) {
                            const double delta = static_cast<double>(a[f]) - b[f];
                            exact = fma(delta, delta, exact);
                        }
                        raw_sq = rbf_warp_sum(exact);
                    }
                }
            }
        } else {
            wide = true;
        }

        double wide_scaled_sq = 0.0;
        if (wide) {
            double raw = 0.0, scaled = 0.0;
            for (std::size_t f = lane; f < static_cast<std::size_t>(d); f += 32) {
                const double x = a[f], y = b[f];
                const double delta = x - y;
                raw = fma(delta, delta, raw);
                if (gamma != 0.0) {
                    const double z = rbf_scaled_delta_wide(x, y, root);
                    scaled = fma(z, z, scaled);
                }
            }
            raw_sq = rbf_warp_sum(raw);
            wide_scaled_sq = __shfl_sync(mask, rbf_warp_sum(scaled), 0);
            wide_k = rbf_exp(wide_scaled_sq);
        }
        if (wide_k == 0.0) continue;

        if (lane == 0) {
            const double weight = -static_cast<double>(g) * wide_k;
            const double contribution = !isfinite(raw_sq) && gamma != 0.0
                ? (weight * wide_scaled_sq) / gamma
                : weight * raw_sq;
            gamma_sum += contribution;
        }
        if (gamma == 0.0) continue;

        // For self kernels grad_a == grad_b. Each ordered pair updates both
        // endpoints; this retains G_ij and G_ji without doubling the diagonal.
        for (std::size_t f = lane; f < static_cast<std::size_t>(d); f += 32) {
            T value;
            if (wide) {
                const double z = rbf_scaled_delta_wide(a[f], b[f], root);
                value = static_cast<T>(((-static_cast<double>(g) * wide_k * z) * root) * 2.0);
            } else {
                const T z = native_root * (a[f] - b[f]);
                value = (((-g * k) * z) * native_root) * T(2);
            }
            atomicAdd(grad_a + i * d + f, value);
            atomicAdd(grad_b + j * d + f, -value);
        }
    }
    if (lane == 0) gamma_sums[warp] = gamma_sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        double sum = 0.0;
        for (int w = 0; w < kWarps; ++w) sum += gamma_sums[w];
        if (sum != 0.0) atomicAdd(grad_gamma, sum);
    }
}

}  // namespace detail

template <typename T>
struct ImplicitKernelBuffers {
    DeviceBuf<T> d_Ktile, d_normalized_a, d_normalized_b, d_projected;
    DeviceBuf<T> d_na, d_nb, d_vjp_tile;
};

// Reuse allocations across calls, but always recompute derived input data.
// When supplying a workspace, order its use on one stream or drain it before reuse.
struct ImplicitKernelWorkspace {
    int kTile = 1024;
    ImplicitKernelBuffers<double> f64;
    ImplicitKernelBuffers<float> f32;

    template <typename T>
    ImplicitKernelBuffers<T>& buffers() {
        static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>,
                      "ImplicitKernelWorkspace requires float or double");
        if constexpr (std::is_same_v<T, float>) return f32;
        else return f64;
    }
};

// XA and XB are row-major; Omega and Y are column-major.
template <typename T>
inline void implicit_kernel_matmul_typed(cublasHandle_t blas, KernelType kt,
                                         const T* d_XA, int m, const T* d_XB, int n, int d,
                                         double gamma, const T* d_Omega, int l, T* d_Y,
                                         cudaStream_t stream = 0,
                                         ImplicitKernelWorkspace* ext_ws = nullptr) {
    if (!d_XA || !d_XB || !d_Omega || !d_Y)
        throw std::invalid_argument("implicit_kernel_matmul: null device pointer");
    if (m < 1 || n < 1 || d < 1 || l < 1)
        throw std::invalid_argument("implicit_kernel_matmul: m, n, d and l must be >= 1");
    detail::check_kernel_config(kt, gamma);

    ImplicitKernelWorkspace local_ws;
    auto& ws = ext_ws ? *ext_ws : local_ws;
    const int kTile = ws.kTile;
    if (kTile < 1)
        throw std::invalid_argument("implicit_kernel_matmul: kTile must be >= 1");
    auto& buf = ws.buffers<T>();
    const bool is_sym = d_XA == d_XB && m == n;
    const T one = T(1), zero = T(0);
    HSK_CUBLAS_CHECK(cublasSetStream(blas, stream));

    if (kt == KernelType::Linear || kt == KernelType::Cosine) {
        const T* a = d_XA;
        const T* b = d_XB;
        buf.d_projected.alloc(mul_size_t(d, l));
        if (kt == KernelType::Cosine) {
            buf.d_normalized_a.alloc(mul_size_t(m, d));
            if (!is_sym) buf.d_normalized_b.alloc(mul_size_t(n, d));
            const auto normalize = [&](const T* input, int rows, T* output) {
                detail::kernel_prepare_rows<T, true><<<std::min(rows, 65535), 256, 0, stream>>>(
                    input, rows, d, output, nullptr);
                HSK_CUDA_CHECK(cudaGetLastError());
            };
            normalize(d_XA, m, buf.d_normalized_a.get());
            if (!is_sym) normalize(d_XB, n, buf.d_normalized_b.get());
            a = buf.d_normalized_a.get();
            b = is_sym ? a : buf.d_normalized_b.get();
        }
        // Y = A (B^T Omega), with A and B normalised first for cosine.
        detail::kernel_gemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, d, l, n,
                            one, b, d, d_Omega, n, zero, buf.d_projected.get(), d);
        detail::kernel_gemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, m, l, d,
                            one, a, d, buf.d_projected.get(), d, zero, d_Y, m);
    } else {
        constexpr int kFusedMaxD = std::is_same_v<T, float> ? 128 : 64;
        const double root_gamma = std::sqrt(gamma);
        const T native_root = detail::rbf_native_root<T>(root_gamma);
        if (gamma == 0.0) {
            detail::kernel_rbf_constant<<<std::min(l, 65535), 256, 0, stream>>>(
                m, n, d_Omega, l, d_Y);
            HSK_CUDA_CHECK(cudaGetLastError());
        // On FP64, fused recomputes K per 8-col tile; use 2-GEMM once l > kRbfFusedCols.
        } else if (d <= kFusedMaxD && (std::is_same_v<T, float> || l <= detail::kRbfFusedCols)) {
            const auto row_tiles = (static_cast<std::size_t>(m) - 1) / detail::kRbfFusedRows + 1;
            const auto col_tiles = (static_cast<std::size_t>(l) - 1) / detail::kRbfFusedCols + 1;
            const auto blocks = std::min<std::size_t>(mul_size_t(row_tiles, col_tiles), 65535);
            detail::kernel_rbf_fused<T, kFusedMaxD><<<blocks, 256, 0, stream>>>(
                d_XA, m, d_XB, n, d, d_Omega, l, root_gamma, native_root, d_Y);
            HSK_CUDA_CHECK(cudaGetLastError());
        } else {
            buf.d_Ktile.alloc(mul_size_t(std::min(kTile, m), std::min(kTile, n)));
            buf.d_na.alloc(m);
            if (!is_sym) buf.d_nb.alloc(n);
            const auto prepare_norms = [&](const T* input, int rows, T* output) {
                detail::kernel_prepare_rows<T, false><<<std::min(rows, 65535), 256, 0, stream>>>(
                    input, rows, d, nullptr, output);
                HSK_CUDA_CHECK(cudaGetLastError());
            };
            prepare_norms(d_XA, m, buf.d_na.get());
            if (!is_sym) prepare_norms(d_XB, n, buf.d_nb.get());
            const T* d_na = buf.d_na.get();
            const T* d_nb = is_sym ? d_na : buf.d_nb.get();
            const T roundoff = T(8) * std::numeric_limits<T>::epsilon() * static_cast<T>(d);

            if (is_sym)
                HSK_CUDA_CHECK(cudaMemsetAsync(d_Y, 0, mul_size_t(mul_size_t(m, l), sizeof(T)), stream));

            for (int i0 = 0; i0 < m;) {
                const int bm = std::min(kTile, m - i0);
                const T* a = d_XA + static_cast<std::size_t>(i0) * d;
                for (int j0 = is_sym ? i0 : 0; j0 < n;) {
                    const int bn = std::min(kTile, n - j0);
                    const T* b = d_XB + static_cast<std::size_t>(j0) * d;
                    T* tile = buf.d_Ktile.get();
                    detail::kernel_gemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, bm, bn, d,
                                        one, a, d, b, d, zero, tile, bm);
                    detail::kernel_rbf_tile<T><<<detail::kernel_grid(mul_size_t(bm, bn)), 256, 0, stream>>>(
                        tile, bm, bn, a, b, d, d_na + i0, d_nb + j0,
                        root_gamma, native_root, roundoff);
                    HSK_CUDA_CHECK(cudaGetLastError());

                    const T beta = !is_sym && j0 == 0 ? zero : one;
                    detail::kernel_gemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, bm, l, bn,
                                        one, tile, bm, d_Omega + j0, n, beta, d_Y + i0, m);
                    if (is_sym && j0 != i0) {
                        detail::kernel_gemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, bn, l, bm,
                                            one, tile, bm, d_Omega + i0, n, one, d_Y + j0, m);
                    }
                    j0 += bn;
                }
                i0 += bm;
            }
        }
    }
    if (!ext_ws) HSK_CUDA_CHECK(cudaStreamSynchronize(stream));
}

inline void implicit_kernel_matmul(cublasHandle_t blas, KernelType kt,
                                   const double* d_XA, int m, const double* d_XB, int n, int d,
                                   double gamma, const double* d_Omega, int l, double* d_Y,
                                   cudaStream_t stream = 0,
                                   ImplicitKernelWorkspace* ext_ws = nullptr) {
    implicit_kernel_matmul_typed(blas, kt, d_XA, m, d_XB, n, d, gamma,
                                 d_Omega, l, d_Y, stream, ext_ws);
}

inline void implicit_kernel_matmul(KernelType kt,
                                   const double* d_XA, int m, const double* d_XB, int n, int d,
                                   double gamma, const double* d_Omega, int l, double* d_Y,
                                   cudaStream_t stream = 0, CudaContext* ctx = nullptr,
                                   ImplicitKernelWorkspace* ext_ws = nullptr) {
    detail::ScopedContext H(ctx);
    implicit_kernel_matmul_typed(H.blas(), kt, d_XA, m, d_XB, n, d, gamma,
                                 d_Omega, l, d_Y, stream, ext_ws);
}

inline void implicit_kernel_matmul(KernelType kt,
                                   const float* d_XA, int m, const float* d_XB, int n, int d,
                                   double gamma, const float* d_Omega, int l, float* d_Y,
                                   cudaStream_t stream = 0, CudaContext* ctx = nullptr,
                                   ImplicitKernelWorkspace* ext_ws = nullptr) {
    detail::ScopedContext H(ctx);
    implicit_kernel_matmul_typed(H.blas(), kt, d_XA, m, d_XB, n, d, gamma,
                                 d_Omega, l, d_Y, stream, ext_ws);
}

// X gradients are row-major; H, Omega and grad_omega are column-major.
// grad_gamma points to one device double. In self mode grad_b must alias grad_a.
template <typename T>
inline void implicit_rbf_vjp_typed(cublasHandle_t blas,
                                  const T* xa, int m, const T* xb, int n, int d,
                                  double gamma, const T* omega, int l, const T* h,
                                  T* grad_a, T* grad_b, T* grad_omega, double* grad_gamma,
                                  cudaStream_t stream, ImplicitKernelWorkspace& ws) {
    if (!xa || !xb || !omega || !h || !grad_a || !grad_b || !grad_omega || !grad_gamma ||
        m < 1 || n < 1 || d < 1 || l < 1 || ws.kTile < 1)
        throw std::invalid_argument("rbf_vjp: invalid dimensions, tile size or device pointer");
    detail::check_kernel_config(KernelType::RBF, gamma);
    const bool self = (grad_a == grad_b);
    if (self && (xa != xb || m != n))
        throw std::invalid_argument("rbf_vjp: aliased feature gradients require a self kernel");

    // Bound the adjoint tile independently of the forward GEMM tile. Round
    // tiles need no padding because each GEMM and kernel uses its actual bm.
    const int tile = std::min(ws.kTile, 256);
    auto& g = ws.buffers<T>().d_vjp_tile;
    g.alloc(mul_size_t(std::min(m, tile), std::min(n, tile)));
    HSK_CUBLAS_CHECK(cublasSetStream(blas, stream));
    HSK_CUDA_CHECK(cudaMemsetAsync(grad_a, 0, mul_size_t(mul_size_t(m, d), sizeof(T)), stream));
    if (!self)
        HSK_CUDA_CHECK(cudaMemsetAsync(grad_b, 0, mul_size_t(mul_size_t(n, d), sizeof(T)), stream));
    HSK_CUDA_CHECK(cudaMemsetAsync(grad_gamma, 0, sizeof(double), stream));

    const double root = std::sqrt(gamma);
    const T native_root = detail::rbf_native_root<T>(root);
    for (int i0 = 0; i0 < m;) {
        const int bm = std::min(tile, m - i0);
        for (int j0 = 0; j0 < n;) {
            const int bn = std::min(tile, n - j0);
            detail::kernel_gemm(blas, CUBLAS_OP_N, CUBLAS_OP_T,
                                bm, bn, l, T(1), h + i0, m, omega + j0, n, T(0), g.get(), bm);
            const auto pairs = mul_size_t(bm, bn);
            const auto blocks = std::min<std::size_t>((pairs + 3) / 4, 512);
            detail::kernel_rbf_vjp_tile<<<blocks, 128, 0, stream>>>(
                xa, xb, d, i0, j0, bm, bn, g.get(), gamma, root, native_root, self,
                grad_a, grad_b, grad_gamma);
            HSK_CUDA_CHECK(cudaGetLastError());
            j0 += bn;
        }
        i0 += bm;
    }

    implicit_kernel_matmul_typed(blas, KernelType::RBF, xb, n, xa, m, d, gamma,
                                 h, l, grad_omega, stream, &ws);
}

struct NystromConfig {
    KernelType kernel      = KernelType::RBF;
    double     gamma       = 0.05;
    int        rank        = 64;
    int        oversample  = 16;
    int        power_iters = 0;
    double     shift_eps   = 1e-12;
    std::uint64_t seed     = 42ULL;
};

template <typename T>
struct NystromFactorsGpuT {
    T* d_U      = nullptr;
    T* d_Lambda = nullptr;
    int n = 0, k = 0;
    double shift_used = 0.0;

    NystromFactorsGpuT() = default;
    ~NystromFactorsGpuT() { free_all(); }

    NystromFactorsGpuT(const NystromFactorsGpuT&) = delete;
    NystromFactorsGpuT& operator=(const NystromFactorsGpuT&) = delete;

    NystromFactorsGpuT(NystromFactorsGpuT&& o) noexcept
        : d_U(o.d_U), d_Lambda(o.d_Lambda),
          n(o.n), k(o.k), shift_used(o.shift_used) {
        o.d_U = nullptr; o.d_Lambda = nullptr;
        o.n = 0; o.k = 0; o.shift_used = 0.0;
    }

    NystromFactorsGpuT& operator=(NystromFactorsGpuT&& o) noexcept {
        if (this != &o) {
            free_all();
            d_U = o.d_U; d_Lambda = o.d_Lambda;
            n = o.n; k = o.k; shift_used = o.shift_used;
            o.d_U = nullptr; o.d_Lambda = nullptr;
            o.n = 0; o.k = 0; o.shift_used = 0.0;
        }
        return *this;
    }

    void free_all() noexcept {
        if (d_U)      { cudaFree(d_U);      d_U      = nullptr; }
        if (d_Lambda) { cudaFree(d_Lambda); d_Lambda = nullptr; }
    }
};

using NystromFactorsGpu = NystromFactorsGpuT<double>;

namespace detail {

inline void check_solver_info(const int* d_info, const char* operation, cudaStream_t stream) {
    int info = 0;
    HSK_CUDA_CHECK(cudaMemcpyAsync(&info, d_info, sizeof(info), cudaMemcpyDeviceToHost, stream));
    HSK_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (info != 0)
        throw std::runtime_error(std::string("cuSOLVER ") + operation +
                                 " failed with info = " + std::to_string(info));
}

template <typename T>
inline void nystrom_qr(cusolverDnHandle_t solver, T* A, int m, int n,
                       T* R, cudaStream_t stream) {
    if constexpr (std::is_same_v<T, double>) {
        qr_inplace_f64(solver, A, m, n, true, R, stream);
    } else {
        HSK_CUSOLVER_CHECK(cusolverDnSetStream(solver, stream));
        DeviceBuf<float> tau(n);
        DeviceBuf<int> info(1);
        int lwork_qr = 0, lwork_q = 0;
        HSK_CUSOLVER_CHECK(cusolverDnSgeqrf_bufferSize(solver, m, n, A, m, &lwork_qr));
        HSK_CUSOLVER_CHECK(cusolverDnSorgqr_bufferSize(solver, m, n, n, A, m, tau.get(), &lwork_q));
        const int lwork = std::max(1, std::max(lwork_qr, lwork_q));
        DeviceBuf<float> work(lwork);
        HSK_CUSOLVER_CHECK(cusolverDnSgeqrf(solver, m, n, A, m, tau.get(),
                                            work.get(), lwork, info.get()));
        check_solver_info(info.get(), "Sgeqrf", stream);
        if (R) {
            const auto grid = static_cast<unsigned int>(std::min((n - 1) / 16 + 1, 65535));
            kernel_extract_upper_f64<<<dim3(grid, grid), dim3(16, 16), 0, stream>>>(A, m, R, n, n);
            HSK_CUDA_CHECK(cudaGetLastError());
        }
        HSK_CUSOLVER_CHECK(cusolverDnSorgqr(solver, m, n, n, A, m, tau.get(),
                                            work.get(), lwork, info.get()));
        check_solver_info(info.get(), "Sorgqr", stream);
    }
}

template <typename T>
inline void nystrom_svd(cusolverDnHandle_t solver, T* A, int n, T* U, T* S, T* Vt,
                        cudaStream_t stream) {
    if constexpr (std::is_same_v<T, double>) {
        small_svd_f64(solver, A, n, n, U, S, Vt, stream);
    } else {
        HSK_CUSOLVER_CHECK(cusolverDnSetStream(solver, stream));
        int lwork = 0;
        HSK_CUSOLVER_CHECK(cusolverDnSgesvd_bufferSize(solver, n, n, &lwork));
        DeviceBuf<float> work(std::max(1, lwork)), rwork(n);
        DeviceBuf<int> info(1);
        HSK_CUSOLVER_CHECK(cusolverDnSgesvd(solver, 'S', 'S', n, n, A, n, S, U, n, Vt, n,
                                            work.get(), lwork, rwork.get(), info.get()));
        check_solver_info(info.get(), "Sgesvd", stream);
    }
}

// cuBLAS returns each chunk norm in host pointer mode. Combine in FP64.
template <typename T>
inline double nystrom_norm(cublasHandle_t blas, const T* data, std::size_t count) {
    double norm = 0.0;
    while (count > 0) {
        const int take = static_cast<int>(
            std::min<std::size_t>(count, std::numeric_limits<int>::max()));
        T chunk_norm = T(0);
        if constexpr (std::is_same_v<T, float>) {
            HSK_CUBLAS_CHECK(cublasSnrm2(blas, take, data, 1, &chunk_norm));
        } else {
            HSK_CUBLAS_CHECK(cublasDnrm2(blas, take, data, 1, &chunk_norm));
        }
        norm = std::hypot(norm, static_cast<double>(chunk_norm));
        data += take;
        count -= take;
    }
    return norm;
}

template <typename T>
__global__ void kernel_nystrom_shift(std::size_t count, T shift,
                                     const T* __restrict__ Omega, T* __restrict__ Y) {
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += stride) {
        Y[i] += shift * Omega[i];
    }
}

}  // namespace detail

// Randomised Nystrom with a shared FP32/FP64 implementation and consistent jitter.
template <typename T>
inline NystromFactorsGpuT<T> implicit_nystrom_fit_typed(
        const T* d_X, int n, int d, const NystromConfig& cfg,
        cudaStream_t stream, CudaContext* ctx, ImplicitKernelWorkspace* ext_ws) {
    if (!d_X || n < 1 || d < 1 || cfg.rank < 1 || cfg.oversample < 0 ||
        cfg.power_iters < 0 || !std::isfinite(cfg.shift_eps) || cfg.shift_eps < 0.0) {
        throw std::invalid_argument("implicit_nystrom_fit: invalid input or NystromConfig");
    }
    detail::check_kernel_config(cfg.kernel, cfg.gamma);
    ImplicitKernelWorkspace local_ws;
    auto& kws = ext_ws ? *ext_ws : local_ws;
    if (kws.kTile < 1)
        throw std::invalid_argument("implicit_nystrom_fit: kTile must be >= 1");

    const int k = std::min(cfg.rank, n);
    const int l = k + std::min(cfg.oversample, n - k);
    const std::size_t nl = mul_size_t(n, l);
    const std::size_t ll = mul_size_t(l, l);
    const T one = T(1), zero = T(0);
    detail::ScopedContext H(ctx);
    HSK_CUBLAS_CHECK(cublasSetStream(H.blas(), stream));

    detail::require_finite<T>(d_X, nullptr, mul_size_t(n, d), "implicit_nystrom_fit: non-finite X", stream);

    const auto pack = [&](DeviceBuf<T>& U, DeviceBuf<T>& Lambda, double shift) {
        HSK_CUDA_CHECK(cudaStreamSynchronize(stream));
        NystromFactorsGpuT<T> out;
        out.n = n; out.k = k; out.shift_used = shift;
        out.d_U = U.release();
        out.d_Lambda = Lambda.release();
        return out;
    };

    DeviceBuf<T> d_Omega(nl), d_Y(nl);
    detail::kernel_fill_gaussian_f64<<<detail::kernel_grid(nl / 2 + nl % 2), 256, 0, stream>>>(
        d_Omega.get(), nl, cfg.seed);
    HSK_CUDA_CHECK(cudaGetLastError());
    detail::nystrom_qr<T>(H.solver(), d_Omega.get(), n, l, nullptr, stream);

    const auto apply_kernel = [&] {
        implicit_kernel_matmul_typed(H.blas(), cfg.kernel, d_X, n, d_X, n, d, cfg.gamma,
                                     d_Omega.get(), l, d_Y.get(), stream, &kws);
    };
    for (int p = 0; p < cfg.power_iters; ++p) {
        apply_kernel();
        detail::nystrom_qr<T>(H.solver(), d_Y.get(), n, l, nullptr, stream);
        std::swap(d_Omega, d_Y);
    }
    apply_kernel();

    const double y_frob = detail::nystrom_norm(H.blas(), d_Y.get(), nl);
    const double shift_eps = std::is_same_v<T, float>
        ? std::max(cfg.shift_eps, static_cast<double>(std::numeric_limits<float>::epsilon()))
        : cfg.shift_eps;
    const double base_shift = shift_eps * y_frob;
    if (!std::isfinite(y_frob) || !std::isfinite(base_shift) ||
        base_shift > static_cast<double>(std::numeric_limits<T>::max()))
        throw std::invalid_argument("implicit_nystrom_fit: non-finite norm or unrepresentable shift");
    if (y_frob == 0.0) {  // zero kernel: nothing to factor, and no scale to shift by
        DeviceBuf<T> zero_Lambda(k);
        zero_Lambda.zero(stream);
        return pack(d_Omega, zero_Lambda, 0.0);  // U is the first k of Omega's l columns
    }
    const T nu_base = static_cast<T>(base_shift);
    const auto shift_y = [&](T shift) {
        detail::kernel_nystrom_shift<<<detail::kernel_grid(nl), 256, 0, stream>>>(
            nl, shift, d_Omega.get(), d_Y.get());
        HSK_CUDA_CHECK(cudaGetLastError());
    };
    shift_y(nu_base);

    DeviceBuf<T> d_B(ll);
    detail::kernel_gemm(H.blas(), CUBLAS_OP_T, CUBLAS_OP_N, l, l, n,
                        one, d_Omega.get(), n, d_Y.get(), n, zero, d_B.get(), l);
    detail::kernel_symmetrize_f64<<<detail::kernel_grid(ll), 256, 0, stream>>>(d_B.get(), l);
    HSK_CUDA_CHECK(cudaGetLastError());

    // Cholesky with CONSISTENT adaptive jitter on BOTH B and Y_nu
    DeviceBuf<T> d_B_backup(ll);
    const auto b_bytes = mul_size_t(sizeof(T), ll);
    HSK_CUDA_CHECK(cudaMemcpyAsync(d_B_backup.get(), d_B.get(), b_bytes,
                                   cudaMemcpyDeviceToDevice, stream));

    int lwork_potrf = 0;
    HSK_CUSOLVER_CHECK(cusolverDnSetStream(H.solver(), stream));
    if constexpr (std::is_same_v<T, float>)
        HSK_CUSOLVER_CHECK(cusolverDnSpotrf_bufferSize(H.solver(), CUBLAS_FILL_MODE_UPPER,
                                                     l, d_B.get(), l, &lwork_potrf));
    else
        HSK_CUSOLVER_CHECK(cusolverDnDpotrf_bufferSize(H.solver(), CUBLAS_FILL_MODE_UPPER,
                                                     l, d_B.get(), l, &lwork_potrf));
    DeviceBuf<T> d_pwork(std::max(1, lwork_potrf));
    DeviceBuf<int>    d_info(1);

    int h_info = 1;
    T jitter = 0, applied_jitter = 0;
    for (int attempt = 0; attempt < 4; ++attempt) {
        if (attempt > 0) {
            jitter = attempt == 1 ? std::max(static_cast<T>(1e-12 * y_frob), nu_base) : jitter * T(100);
            if (!std::isfinite(nu_base + jitter))
                throw std::invalid_argument("implicit_nystrom_fit: Cholesky shift overflowed");
            HSK_CUDA_CHECK(cudaMemcpyAsync(d_B.get(), d_B_backup.get(), b_bytes,
                                           cudaMemcpyDeviceToDevice, stream));
            detail::kernel_add_diag_f64<<<detail::kernel_grid(l), 256, 0, stream>>>(d_B.get(), l, jitter);
            HSK_CUDA_CHECK(cudaGetLastError());
        }
        if constexpr (std::is_same_v<T, float>)
            HSK_CUSOLVER_CHECK(cusolverDnSpotrf(H.solver(), CUBLAS_FILL_MODE_UPPER, l,
                                                d_B.get(), l, d_pwork.get(), lwork_potrf, d_info.get()));
        else
            HSK_CUSOLVER_CHECK(cusolverDnDpotrf(H.solver(), CUBLAS_FILL_MODE_UPPER, l,
                                                d_B.get(), l, d_pwork.get(), lwork_potrf, d_info.get()));
        HSK_CUDA_CHECK(cudaMemcpyAsync(&h_info, d_info.get(), sizeof(int), cudaMemcpyDeviceToHost, stream));
        HSK_CUDA_CHECK(cudaStreamSynchronize(stream));
        if (h_info == 0) {
            if (jitter > 0.0) {
                shift_y(jitter);
                applied_jitter = jitter;
            }
            break;
        }
    }
    d_B_backup.free(); d_pwork.free(); d_info.free();
    d_Omega.free();  // Release before Dtrsm/QR to minimize peak VRAM

    if (h_info != 0) {
        throw std::runtime_error("Nystrom Cholesky failed even after adaptive jitter");
    }
    const T nu_total = nu_base + applied_jitter;

    if constexpr (std::is_same_v<T, float>)
        HSK_CUBLAS_CHECK(cublasStrsm(
            H.blas(), CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT,
            n, l, &one, d_B.get(), l, d_Y.get(), n));
    else
        HSK_CUBLAS_CHECK(cublasDtrsm(
            H.blas(), CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT,
            n, l, &one, d_B.get(), l, d_Y.get(), n));
    HSK_CUDA_CHECK(cudaStreamSynchronize(stream));
    d_B.free();

    DeviceBuf<T> d_Rz(ll), d_Ur(ll), d_Sr(l), d_Vtr(ll);
    detail::nystrom_qr(H.solver(), d_Y.get(), n, l, d_Rz.get(), stream);
    detail::nystrom_svd(H.solver(), d_Rz.get(), l, d_Ur.get(), d_Sr.get(), d_Vtr.get(), stream);

    DeviceBuf<T> out_U(mul_size_t(n, k)), out_Lambda(k);
    detail::kernel_gemm(H.blas(), CUBLAS_OP_N, CUBLAS_OP_N, n, k, l,
                        one, d_Y.get(), n, d_Ur.get(), l, zero, out_U.get(), n);
    detail::kernel_nystrom_eigs_f64<<<detail::kernel_grid(k), 256, 0, stream>>>(
        d_Sr.get(), out_Lambda.get(), k, nu_total);
    HSK_CUDA_CHECK(cudaGetLastError());
    return pack(out_U, out_Lambda, nu_total);
}

inline NystromFactorsGpu implicit_nystrom_fit(const double* d_X, int n, int d,
                                              const NystromConfig& cfg,
                                              cudaStream_t stream = 0,
                                              CudaContext* ctx = nullptr,
                                              ImplicitKernelWorkspace* ext_ws = nullptr) {
    return implicit_nystrom_fit_typed(d_X, n, d, cfg, stream, ctx, ext_ws);
}

inline NystromFactorsGpuT<float> implicit_nystrom_fit(const float* d_X, int n, int d,
                                                       const NystromConfig& cfg,
                                                       cudaStream_t stream, CudaContext* ctx,
                                                       ImplicitKernelWorkspace* ext_ws) {
    return implicit_nystrom_fit_typed(d_X, n, d, cfg, stream, ctx, ext_ws);
}

enum class PcgStatus : int { Converged = 0, MaxIters = 1, ZeroRhs = 2, Breakdown = 3 };

struct PcgResult {
    int iters = 0;
    double rel_residual = 0.0;             // max over columns
    std::vector<int> col_iters;
    std::vector<double> col_rel_residual;  // true ||b - (K + lambda I) alpha|| / ||b||
    PcgStatus status = PcgStatus::MaxIters;
    std::vector<PcgStatus> col_status;
};

inline PcgResult nystrom_pcg_solve_batched(
    KernelType, const double*, int, int, double, double, const double*, int, double*,
    const NystromFactorsGpu*, double, int, int, cudaStream_t, CudaContext*, ImplicitKernelWorkspace*,
    const double*, const double*, int);

// Single RHS deliberately shares the batched implementation and status rules.
inline PcgResult nystrom_pcg_solve(KernelType kt,
                                   const double* d_X, int n, int d, double gamma,
                                   double lambda,
                                   const double* d_b,
                                   double* d_alpha,
                                   const NystromFactorsGpu* factors,
                                   double tol = 1e-8, int max_iters = 200,
                                   cudaStream_t stream = 0,
                                   CudaContext* ctx = nullptr,
                                   ImplicitKernelWorkspace* ext_ws = nullptr,
                                   const double* d_x0 = nullptr,
                                   const double* d_basis = nullptr, int basis_cols = 0) {
    return nystrom_pcg_solve_batched(kt, d_X, n, d, gamma, lambda, d_b, 1, d_alpha,
                                     factors, tol, max_iters, ext_ws ? ext_ws->kTile : 1024,
                                     stream, ctx, ext_ws, d_x0, d_basis, basis_cols);
}

namespace detail {

// Scale first, then measure the norm of the scaled RHS. Using division
// rather than a reciprocal also handles subnormal, non-zero columns.
__global__ void kernel_pcg_scale_rhs(const double* B, int n, int cols,
                                     double* R, double* scale) {
    __shared__ double maxima[256];
    for (std::size_t j = blockIdx.x; j < static_cast<std::size_t>(cols); j += gridDim.x) {
        const auto off = j * n;
        double max_abs = 0;
        for (std::size_t i = threadIdx.x; i < static_cast<std::size_t>(n); i += blockDim.x)
            max_abs = fmax(max_abs, fabs(B[off + i]));
        maxima[threadIdx.x] = max_abs;
        __syncthreads();
        for (int s = 128; s; s >>= 1) {
            if (threadIdx.x < s) maxima[threadIdx.x] = fmax(maxima[threadIdx.x], maxima[threadIdx.x + s]);
            __syncthreads();
        }
        const double a = maxima[0];
        if (threadIdx.x == 0) scale[j] = a;
        for (std::size_t i = threadIdx.x; i < static_cast<std::size_t>(n); i += blockDim.x)
            R[off + i] = a > 0 ? B[off + i] / a : 0;
        __syncthreads();
    }
}

// V = A * scale per column: the answer in the caller's units. Sets bad[j] if column j is not finite.
__global__ void kernel_pcg_answer(const double* A, int n, std::size_t count, const double* scale,
                                  double* V, int* bad) {
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += stride) {
        const std::size_t j = i / n;
        V[i] = A[i] * scale[j];
        if (!isfinite(V[i])) atomicExch(bad + j, 1);
    }
}

// R = (B - KV) / scale per column: the true residual of V, in the units kernel_pcg_scale_rhs gave R.
__global__ void kernel_pcg_true_residual(const double* B, const double* KV, int n, std::size_t count,
                                         const double* scale, double* R) {
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += stride) {
        const double s = scale[i / n];
        R[i] = s > 0 ? (B[i] - KV[i]) / s : 0;
    }
}

// V = X + V * scale per column: a Galerkin step added to the current guess, in the caller's units.
__global__ void kernel_pcg_add_step(const double* X, int n, std::size_t count, const double* scale,
                                    double* V) {
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += stride)
        V[i] = X[i] + V[i] * scale[i / n];
}

// For columns with take[j] != 0: start from the guess V, whose scaled true residual is T.
__global__ void kernel_pcg_take_start(const int* take, const double* V, const double* T, int n,
                                      std::size_t count, const double* scale,
                                      double* X, double* A, double* R) {
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += stride) {
        const std::size_t j = i / n;
        if (take[j] == 0) continue;
        X[i] = V[i];
        A[i] = V[i] / scale[j];
        R[i] = T[i];
    }
}

// Solves H C = G in place on the host; H (r x r) and G (r x cols) are column-major. Returns false if H
// is not safely positive definite (same test as galerkin_step in native/nystrom_cpu.hpp).
inline bool solve_small_spd(int r, std::vector<double>& H, int cols, std::vector<double>& G) {
    const auto h = [&](int i, int j) -> double& { return H[static_cast<std::size_t>(j) * r + i]; };
    for (int j = 0; j < r; ++j)
        for (int i = j; i < r; ++i) h(i, j) = 0.5 * (h(i, j) + h(j, i));
    double lo = std::numeric_limits<double>::infinity(), hi = 0.0;
    for (int j = 0; j < r; ++j) {
        double pivot = h(j, j);
        for (int k = 0; k < j; ++k) pivot -= h(j, k) * h(j, k);
        if (!(pivot > 0.0) || !std::isfinite(pivot)) return false;
        pivot = std::sqrt(pivot);
        lo = std::min(lo, pivot);
        hi = std::max(hi, pivot);
        h(j, j) = pivot;
        for (int i = j + 1; i < r; ++i) {
            double v = h(i, j);
            for (int k = 0; k < j; ++k) v -= h(i, k) * h(j, k);
            h(i, j) = v / pivot;
        }
    }
    const double ratio = lo / hi;
    if (!(ratio * ratio > 8.0 * std::numeric_limits<double>::epsilon() * r)) return false;
    for (int c = 0; c < cols; ++c) {
        double* x = G.data() + static_cast<std::size_t>(c) * r;
        for (int i = 0; i < r; ++i) {
            for (int k = 0; k < i; ++k) x[i] -= h(i, k) * x[k];
            x[i] /= h(i, i);
        }
        for (int i = r - 1; i >= 0; --i) {
            for (int k = i + 1; k < r; ++k) x[i] -= h(k, i) * x[k];
            x[i] /= h(i, i);
        }
    }
    return true;
}

// CG updates its residual by recursion, and rounding makes that drift below the true residual.
// A column that passes on the recursion but fails the check restarts from its true residual;
// past the first restart or two only the rounding limit is left (as in native/nystrom_cpu.hpp).
constexpr int kPcgMaxRestarts = 3;

}  // namespace detail

// Multi-RHS Batched Nystrom-PCG Solver:
//   Solves (K + lambda * I) * Alpha[:, j] = B[:, j] for j in [0, num_rhs) simultaneously,
//   with per-column convergence masking (zero division-by-zero on converged/zero columns).
//   Mirrors detail::nystrom_pcg_solve_view in native/nystrom_cpu.hpp.
//   d_X0 (n x num_rhs) is an optional starting guess. d_basis (n x basis_cols, orthonormal) is an optional
//   recycled basis for a Galerkin start. A column uses them only if they lower its true residual.
inline PcgResult nystrom_pcg_solve_batched(
        KernelType kt,
        const double* d_X, int n, int d, double gamma,
        double lambda,
        const double* d_B, int num_rhs,
        double* d_Alpha,
        const NystromFactorsGpu* factors,
        double tol = 1e-8, int max_iters = 200,
        int kTile = 1024,
        cudaStream_t stream = 0,
        CudaContext* ctx = nullptr,
        ImplicitKernelWorkspace* ext_ws = nullptr,
        const double* d_X0 = nullptr,
        const double* d_basis = nullptr, int basis_cols = 0) {
    if (n < 1 || d < 1 || num_rhs < 1 || kTile < 1) {
        throw std::invalid_argument("nystrom_pcg_solve_batched: n, d, num_rhs, kTile must be >= 1");
    }
    if (!d_X || !d_B || !d_Alpha) {
        throw std::invalid_argument("nystrom_pcg_solve_batched: null device pointer");
    }
    detail::check_kernel_config(kt, gamma);
    if (!std::isfinite(lambda) || lambda < 0 || !std::isfinite(tol) || tol < 0 || max_iters < 0)
        throw std::invalid_argument("nystrom_pcg_solve_batched: invalid lambda, tol or max_iters");
    if (factors && (factors->n != n || factors->k < 0 ||
                    (factors->k > 0 && (!factors->d_U || !factors->d_Lambda))))
        throw std::invalid_argument("nystrom_pcg_solve_batched: invalid factors");

    detail::ScopedContext H(ctx);
    HSK_CUBLAS_CHECK(cublasSetStream(H.blas(), stream));

    ImplicitKernelWorkspace local_ws;
    ImplicitKernelWorkspace& kws = ext_ws ? *ext_ws : local_ws;
    struct TileGuard {
        int& ref;
        int  saved;
        ~TileGuard() { ref = saved; }
    } tile_guard{kws.kTile, kws.kTile};
    kws.kTile = kTile;

    const auto n_rhs = mul_size_t(n, num_rhs);
    const auto bytes = mul_size_t(n_rhs, sizeof(double));
    const int k = factors ? factors->k : 0;
    if (basis_cols < 0 || (basis_cols > 0 && !d_basis))
        throw std::invalid_argument("nystrom_pcg_solve_batched: invalid recycled basis");
    const char* nonfinite = "nystrom_pcg_solve_batched: non-finite X, B or U";
    detail::require_finite<double>(d_X, nullptr, mul_size_t(n, d), nonfinite, stream);
    detail::require_finite<double>(d_B, nullptr, n_rhs, nonfinite, stream);
    const char* nonfinite_start = "nystrom_pcg_solve_batched: x0 and Z must be finite";
    if (d_X0) detail::require_finite<double>(d_X0, nullptr, n_rhs, nonfinite_start, stream);
    if (basis_cols > 0)
        detail::require_finite<double>(d_basis, nullptr, mul_size_t(n, basis_cols), nonfinite_start, stream);
    std::vector<double> eigenvalues(k);
    if (k > 0) {
        detail::require_finite<double>(factors->d_U, nullptr, mul_size_t(n, k), nonfinite, stream);
        HSK_CUDA_CHECK(cudaMemcpyAsync(eigenvalues.data(), factors->d_Lambda, sizeof(double) * k,
                                       cudaMemcpyDeviceToHost, stream));
        HSK_CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    const double hi = k ? *std::max_element(eigenvalues.begin(), eigenvalues.end()) : 0;
    const double cutoff = 1e-12 * hi + 1e-12 * lambda;
    double lo = std::numeric_limits<double>::infinity();
    std::vector<double> weights(k, 0.0);
    for (int i = 0; i < k; ++i) {
        const double eig = eigenvalues[i];
        if (!std::isfinite(eig) || eig < 0)
            throw std::invalid_argument("nystrom_pcg_solve_batched: Lambda must be finite and >= 0");
        if (eig + lambda > cutoff) lo = std::min(lo, eig);
    }
    bool use_pc = std::isfinite(lo);
    if (use_pc) {
        // Compute the ratio without overflowing lambda + eig near DBL_MAX.
        const double scale = std::max(hi, lambda);
        for (int i = 0; i < k; ++i) {
            if (eigenvalues[i] + lambda <= cutoff) continue;
            const double w = (lo / scale + lambda / scale)
                           / (eigenvalues[i] / scale + lambda / scale);
            if (!std::isfinite(w) || w < 32 * std::numeric_limits<double>::epsilon())
                use_pc = false;
            weights[i] = w - 1.0;
        }
    }

    DeviceBuf<double> d_A(n_rhs), d_R(n_rhs), d_Z(n_rhs), d_P(n_rhs), d_Ap(n_rhs), d_tmp, d_weights;
    DeviceBuf<double> d_dots(num_rhs), d_coef(num_rhs), d_rhs_scale(num_rhs);
    DeviceBuf<int> d_active(num_rhs), d_bad(num_rhs);
    if (use_pc) {
        d_tmp.alloc(mul_size_t(k, num_rhs));
        d_weights.alloc(k);
        HSK_CUDA_CHECK(cudaMemcpyAsync(d_weights.get(), weights.data(), sizeof(double) * k,
                                       cudaMemcpyHostToDevice, stream));
    }

    auto apply_precond_batched = [&](const double* d_in, double* d_out) {
        HSK_CUDA_CHECK(cudaMemcpyAsync(d_out, d_in, bytes, cudaMemcpyDeviceToDevice, stream));
        if (!use_pc) return;
        const double one = 1.0, zero = 0.0;
        HSK_CUBLAS_CHECK(cublasDgemm(
            H.blas(), CUBLAS_OP_T, CUBLAS_OP_N,
            factors->k, num_rhs, n,
            &one, factors->d_U, n, d_in, n,
            &zero, d_tmp.get(), factors->k));
        {
            dim3 blk(16, 16);
            const unsigned int gx = static_cast<unsigned int>(std::min((k - 1) / 16 + 1, 65535));
            const unsigned int gy = static_cast<unsigned int>(std::min((num_rhs - 1) / 16 + 1, 65535));
            dim3 grd(std::max(1u, gx), std::max(1u, gy));
            detail::kernel_precond_scale_batched_f64<<<grd, blk, 0, stream>>>(
                d_weights.get(), d_tmp.get(), k, num_rhs);
            HSK_CUDA_CHECK(cudaGetLastError());
        }
        HSK_CUBLAS_CHECK(cublasDgemm(
            H.blas(), CUBLAS_OP_N, CUBLAS_OP_N,
            n, num_rhs, factors->k,
            &one, factors->d_U, n, d_tmp.get(), factors->k,
            &one, d_out, n));
    };

    HSK_CUDA_CHECK(cudaMemsetAsync(d_Alpha, 0, bytes, stream));  // best checked answer, in the caller's units
    d_A.zero(stream);                                            // running answer for the scaled columns
    const unsigned int col_grd = static_cast<unsigned int>(std::min(num_rhs, 65535));
    detail::kernel_pcg_scale_rhs<<<col_grd, 256, 0, stream>>>(
        d_B, n, num_rhs, d_R.get(), d_rhs_scale.get());
    HSK_CUDA_CHECK(cudaGetLastError());
    const unsigned int vec_grd_x = detail::kernel_grid(n_rhs);
    const dim3 vec_grd(detail::kernel_grid(n), col_grd);

    std::vector<double> b_norm(num_rhs), r_norm(num_rhs), rz_old(num_rhs), rz_new(num_rhs);
    std::vector<double> pAp(num_rhs), coef(num_rhs);
    std::vector<int> active(num_rhs), passed(num_rhs), broke(num_rhs), bad(num_rhs);
    const auto any_active = [&] {
        return std::any_of(active.begin(), active.end(), [](int a) { return a != 0; });
    };
    const auto read_columns = [&](const auto& d_values, auto& values) {
        HSK_CUDA_CHECK(cudaGetLastError());
        HSK_CUDA_CHECK(cudaMemcpyAsync(values.data(), d_values.get(), sizeof(values[0]) * num_rhs,
                                       cudaMemcpyDeviceToHost, stream));
        HSK_CUDA_CHECK(cudaStreamSynchronize(stream));
    };
    const auto col_norms = [&](const double* x, std::vector<double>& out) {
        detail::kernel_col_norms_f64<<<col_grd, 256, 0, stream>>>(x, n, num_rhs, d_dots.get());
        read_columns(d_dots, out);
    };
    const auto col_dots = [&](const double* x, const double* y, std::vector<double>& out) {
        detail::kernel_col_dots_f64<<<col_grd, 256, 0, stream>>>(x, y, n, num_rhs, d_dots.get());
        read_columns(d_dots, out);
    };
    const auto send_active_and_coef = [&] {
        HSK_CUDA_CHECK(cudaMemcpyAsync(d_active.get(), active.data(), sizeof(int) * num_rhs,
                                       cudaMemcpyHostToDevice, stream));
        HSK_CUDA_CHECK(cudaMemcpyAsync(d_coef.get(), coef.data(), sizeof(double) * num_rhs,
                                       cudaMemcpyHostToDevice, stream));
    };
    const auto apply_operator = [&](const double* in, double* out, int cols) {
        implicit_kernel_matmul(H.blas(), kt, d_X, n, d_X, n, d, gamma, in, cols, out, stream, &kws);
        detail::device_axpy_f64(mul_size_t(n, cols), lambda, in, out, stream);
    };

    col_norms(d_R.get(), b_norm);
    PcgResult res;
    res.col_iters.assign(num_rhs, 0);
    res.col_rel_residual.assign(num_rhs, 0.0);
    res.col_status.assign(num_rhs, PcgStatus::ZeroRhs);
    for (int j = 0; j < num_rhs; ++j) {
        active[j] = b_norm[j] > 0;
        res.col_rel_residual[j] = active[j];  // exact while Alpha is 0
    }
    if (!any_active()) {
        res.status = PcgStatus::ZeroRhs;
        return res;
    }

    // The guesses may come from another operator, so each is judged on its residual, recomputed from
    // this one. It must be below the best so far, which for a cold column is ||b_j||.
    std::vector<int> warm(num_rhs), take(num_rhs);
    const auto consider = [&](const double* d_V) {  // uses P and Ap, which are free before the first cycle
        apply_operator(d_V, d_Ap.get(), num_rhs);
        detail::kernel_pcg_true_residual<<<vec_grd_x, 256, 0, stream>>>(
            d_B, d_Ap.get(), n, n_rhs, d_rhs_scale.get(), d_P.get());
        HSK_CUDA_CHECK(cudaGetLastError());
        col_norms(d_P.get(), r_norm);
        for (int j = 0; j < num_rhs; ++j) {
            const double rel = r_norm[j] / b_norm[j];
            take[j] = b_norm[j] > 0 && rel < res.col_rel_residual[j];
            if (!take[j]) continue;
            warm[j] = 1;
            active[j] = rel > tol;
            res.col_rel_residual[j] = rel;
        }
        HSK_CUDA_CHECK(cudaMemcpyAsync(d_active.get(), take.data(), sizeof(int) * num_rhs,
                                       cudaMemcpyHostToDevice, stream));
        detail::kernel_pcg_take_start<<<vec_grd_x, 256, 0, stream>>>(
            d_active.get(), d_V, d_P.get(), n, n_rhs, d_rhs_scale.get(), d_Alpha, d_A.get(), d_R.get());
        HSK_CUDA_CHECK(cudaGetLastError());
        HSK_CUDA_CHECK(cudaStreamSynchronize(stream));  // `take` is reused
    };
    if (d_X0) consider(d_X0);
    if (basis_cols > 0) {
        const int r = basis_cols;
        const double one = 1.0, zero = 0.0;
        DeviceBuf<double> d_AQ(mul_size_t(n, r)), d_H(mul_size_t(r, r)), d_G(mul_size_t(r, num_rhs));
        std::vector<double> gram(d_H.size()), rhs(d_G.size());
        apply_operator(d_basis, d_AQ.get(), r);
        HSK_CUBLAS_CHECK(cublasDgemm(H.blas(), CUBLAS_OP_T, CUBLAS_OP_N, r, r, n, &one, d_basis, n,
                                     d_AQ.get(), n, &zero, d_H.get(), r));
        HSK_CUBLAS_CHECK(cublasDgemm(H.blas(), CUBLAS_OP_T, CUBLAS_OP_N, r, num_rhs, n, &one, d_basis, n,
                                     d_R.get(), n, &zero, d_G.get(), r));
        HSK_CUDA_CHECK(cudaMemcpyAsync(gram.data(), d_H.get(), sizeof(double) * gram.size(),
                                       cudaMemcpyDeviceToHost, stream));
        HSK_CUDA_CHECK(cudaMemcpyAsync(rhs.data(), d_G.get(), sizeof(double) * rhs.size(),
                                       cudaMemcpyDeviceToHost, stream));
        HSK_CUDA_CHECK(cudaStreamSynchronize(stream));
        if (detail::solve_small_spd(r, gram, num_rhs, rhs)) {
            HSK_CUDA_CHECK(cudaMemcpyAsync(d_G.get(), rhs.data(), sizeof(double) * rhs.size(),
                                           cudaMemcpyHostToDevice, stream));
            HSK_CUBLAS_CHECK(cublasDgemm(H.blas(), CUBLAS_OP_N, CUBLAS_OP_N, n, num_rhs, r, &one, d_basis, n,
                                         d_G.get(), r, &zero, d_Z.get(), n));
            detail::kernel_pcg_add_step<<<vec_grd_x, 256, 0, stream>>>(
                d_Alpha, n, n_rhs, d_rhs_scale.get(), d_Z.get());
            HSK_CUDA_CHECK(cudaGetLastError());
            consider(d_Z.get());
        }
    }

    for (int cycle = 0; cycle <= detail::kPcgMaxRestarts; ++cycle) {
        apply_precond_batched(d_R.get(), d_Z.get());
        col_dots(d_R.get(), d_Z.get(), rz_old);
        if (cycle == 0 && use_pc) {
            // An ill-conditioned projection can lose positivity through cancellation: use plain CG.
            for (int j = 0; j < num_rhs; ++j)
                if (active[j] && (!(rz_old[j] > 0) || !std::isfinite(rz_old[j]))) use_pc = false;
            if (!use_pc) {
                apply_precond_batched(d_R.get(), d_Z.get());
                col_dots(d_R.get(), d_Z.get(), rz_old);
            }
        }
        HSK_CUDA_CHECK(cudaMemcpyAsync(d_P.get(), d_Z.get(), bytes, cudaMemcpyDeviceToDevice, stream));
        const std::vector<double> rz_init = rz_old;
        std::fill(passed.begin(), passed.end(), 0);  // met tol on the recursion
        const int first_iter = res.iters;
        while (res.iters < max_iters) {
            for (int j = 0; j < num_rhs; ++j)
                active[j] = active[j] && std::isfinite(rz_old[j]) && rz_old[j] > 0 &&
                            rz_old[j] > 1e-30 * rz_init[j];
            if (!any_active()) break;
            apply_operator(d_P.get(), d_Ap.get(), num_rhs);
            col_dots(d_P.get(), d_Ap.get(), pAp);
            for (int j = 0; j < num_rhs; ++j) {
                coef[j] = active[j] ? rz_old[j] / pAp[j] : 0.0;
                active[j] = active[j] && pAp[j] > 0 && std::isfinite(pAp[j]) && std::isfinite(coef[j]);
            }
            if (!any_active()) break;
            send_active_and_coef();
            detail::kernel_batched_pcg_step_alpha_r_f64<<<vec_grd, 256, 0, stream>>>(
                n, num_rhs, d_active.get(), d_coef.get(), d_P.get(), d_Ap.get(), d_A.get(), d_R.get());
            HSK_CUDA_CHECK(cudaGetLastError());
            col_norms(d_R.get(), r_norm);
            ++res.iters;
            for (int j = 0; j < num_rhs; ++j) {
                if (!active[j]) continue;
                ++res.col_iters[j];
                const double rel = r_norm[j] / b_norm[j];
                passed[j] = rel <= tol;
                active[j] = std::isfinite(rel) && rel > tol;
            }
            if (res.iters >= max_iters || !any_active()) break;
            apply_precond_batched(d_R.get(), d_Z.get());
            col_dots(d_R.get(), d_Z.get(), rz_new);
            for (int j = 0; j < num_rhs; ++j) coef[j] = active[j] ? rz_new[j] / rz_old[j] : 0.0;
            rz_old = rz_new;
            send_active_and_coef();
            detail::kernel_batched_pcg_update_p_f64<<<vec_grd, 256, 0, stream>>>(
                n, num_rhs, d_active.get(), d_coef.get(), d_Z.get(), d_P.get());
            HSK_CUDA_CHECK(cudaGetLastError());
        }

        if (cycle == 0)
            for (int j = 0; j < num_rhs; ++j) broke[j] = b_norm[j] > 0 && !active[j] && !passed[j];
        if (res.iters == first_iter) break;  // nothing moved: the last verdict stands
        // Judge the vector the caller will receive, not the recursion. Z is free until the next cycle.
        double* const d_V = d_Z.get();
        const auto column = [&](double* d_mat, int j) { return d_mat + static_cast<std::size_t>(j) * n; };
        d_bad.zero(stream);
        detail::kernel_pcg_answer<<<vec_grd_x, 256, 0, stream>>>(
            d_A.get(), n, n_rhs, d_rhs_scale.get(), d_V, d_bad.get());
        read_columns(d_bad, bad);
        for (int j = 0; j < num_rhs; ++j) {
            if (!bad[j]) continue;
            broke[j] = 1;  // never hand back inf / nan; 0 has residual 1
            HSK_CUDA_CHECK(cudaMemsetAsync(column(d_V, j), 0, sizeof(double) * n, stream));
        }
        apply_operator(d_V, d_Ap.get(), num_rhs);
        detail::kernel_pcg_true_residual<<<vec_grd_x, 256, 0, stream>>>(
            d_B, d_Ap.get(), n, n_rhs, d_rhs_scale.get(), d_R.get());
        HSK_CUDA_CHECK(cudaGetLastError());
        col_norms(d_R.get(), r_norm);
        for (int j = 0; j < num_rhs; ++j) {
            if (!(b_norm[j] > 0)) continue;
            double rel = r_norm[j] / b_norm[j];
            if (!std::isfinite(rel)) {
                broke[j] = 1;
                rel = std::numeric_limits<double>::infinity();
            }
            double& best = res.col_rel_residual[j];
            active[j] = passed[j] && !broke[j] && rel > tol && (cycle == 0 || rel <= 0.5 * best);
            // CG lowers the energy norm, so its first answer is kept even if the residual grew.
            const bool first = cycle == 0 && !(warm[j] && res.col_iters[j] == 0);
            if (first || rel < best) {
                HSK_CUDA_CHECK(cudaMemcpyAsync(column(d_Alpha, j), column(d_V, j), sizeof(double) * n,
                                               cudaMemcpyDeviceToDevice, stream));
                best = rel;
            }
        }
        if (res.iters >= max_iters || !any_active()) break;
    }
    HSK_CUDA_CHECK(cudaStreamSynchronize(stream));

    for (int j = 0; j < num_rhs; ++j) {
        if (!(b_norm[j] > 0)) continue;
        res.col_status[j] = res.col_rel_residual[j] <= tol ? PcgStatus::Converged
                          : broke[j]                       ? PcgStatus::Breakdown
                                                           : PcgStatus::MaxIters;
    }
    res.rel_residual = *std::max_element(res.col_rel_residual.begin(), res.col_rel_residual.end());
    for (PcgStatus status : {PcgStatus::Converged, PcgStatus::MaxIters, PcgStatus::Breakdown})  // worst last
        if (std::find(res.col_status.begin(), res.col_status.end(), status) != res.col_status.end())
            res.status = status;
    return res;
}

inline void implicit_kernel_predict(KernelType kt,
                                    const double* d_X_test, int m_test,
                                    const double* d_X_train, int n_train, int d,
                                    double gamma,
                                    const double* d_alpha, int c,
                                    double* d_yhat,
                                    cudaStream_t stream = 0,
                                    CudaContext* ctx = nullptr,
                                    ImplicitKernelWorkspace* ext_ws = nullptr) {
    implicit_kernel_matmul(kt, d_X_test, m_test, d_X_train, n_train, d, gamma,
                           d_alpha, c, d_yhat, stream, ctx, ext_ws);
}

}  // namespace hsk_cuda
