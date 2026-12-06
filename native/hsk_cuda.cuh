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
//      pre-validation kernel (kernel_validate_coo_f64, 64-bit safe) on
//      GpuStreamingSketch::update_coo and sparsestack_update_coo.
//    - Scale-invariant rz_init guards in nystrom_pcg_solve + multi-RHS
//      nystrom_pcg_solve_batched with per-column convergence masking.
// =============================================================================
//  Build:
//    nvcc -std=c++17 -O3 -arch=sm_75 your_driver.cu -o app -lcublas -lcusolver
//    (Requires CUDA >= 11.0, sm_60+ for native FP64 atomicAdd & __shfl_sync.)
// =============================================================================
#pragma once

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cusolverDn.h>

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
#define HSK_CUDA_CHECK(call)                                                   \
    do {                                                                       \
        cudaError_t _err = (call);                                             \
        if (_err != cudaSuccess) {                                             \
            throw std::runtime_error(                                          \
                std::string("HSK CUDA error at ") + __FILE__ + ":" +           \
                std::to_string(__LINE__) + ": " + cudaGetErrorString(_err));   \
        }                                                                      \
    } while (0)

#define HSK_CUBLAS_CHECK(call)                                                 \
    do {                                                                       \
        cublasStatus_t _st = (call);                                           \
        if (_st != CUBLAS_STATUS_SUCCESS) {                                    \
            throw std::runtime_error(                                          \
                std::string("HSK cuBLAS error at ") + __FILE__ + ":" +         \
                std::to_string(__LINE__) + ": code " +                         \
                std::to_string(static_cast<int>(_st)));                        \
        }                                                                      \
    } while (0)

#define HSK_CUSOLVER_CHECK(call)                                               \
    do {                                                                       \
        cusolverStatus_t _st = (call);                                         \
        if (_st != CUSOLVER_STATUS_SUCCESS) {                                  \
            throw std::runtime_error(                                          \
                std::string("HSK cuSOLVER error at ") + __FILE__ + ":" +       \
                std::to_string(__LINE__) + ": code " +                         \
                std::to_string(static_cast<int>(_st)));                        \
        }                                                                      \
    } while (0)

namespace hsk_cuda {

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
        HSK_CUDA_CHECK(cudaMalloc(&ptr_, sizeof(T) * count));
        count_ = count;
    }

    void realloc_exact(std::size_t count) {
        free();
        if (count > 0) {
            HSK_CUDA_CHECK(cudaMalloc(&ptr_, sizeof(T) * count));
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
    CudaStream() { HSK_CUDA_CHECK(cudaStreamCreate(&s_)); }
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

    CudaContext() {
        HSK_CUBLAS_CHECK(cublasCreate(&blas));
        try {
            HSK_CUSOLVER_CHECK(cusolverDnCreate(&solver));
        } catch (...) {
            cublasDestroy(blas);
            blas = nullptr;
            throw;
        }
    }
    ~CudaContext() {
        if (solver) cusolverDnDestroy(solver);
        if (blas)   cublasDestroy(blas);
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

__global__ void kernel_fill_gaussian_f64(double* __restrict__ A,
                                         std::size_t total,
                                         std::uint64_t seed) {
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    constexpr double kInv2p53 = 1.0 / 9007199254740992.0;

    // Word-for-word mirror of hsk::detail::fill_gaussian_splitmix64 (native/hybrid_sketch.hpp):
    //   s0 = splitmix64(seed ^ (2i * golden)), s1 = splitmix64(seed ^ ((2i+1) * golden)),
    //   u1 = max(1e-300, (s0 >> 11) * 2^-53), u2 = (s1 >> 11) * 2^-53.
    constexpr std::uint64_t kGolden = 0x9E3779B97F4A7C15ULL;
    for (std::size_t pair = tid; pair * 2 < total; pair += stride) {
        const std::size_t idx = pair * 2;
        const std::uint64_t r1 = hsk1::splitmix64(seed ^ (static_cast<std::uint64_t>(idx) * kGolden));
        const std::uint64_t r2 = hsk1::splitmix64(seed ^ (static_cast<std::uint64_t>(idx + 1) * kGolden));
        const double u1 = fmax(1e-300, static_cast<double>(r1 >> 11) * kInv2p53);
        const double u2 = static_cast<double>(r2 >> 11) * kInv2p53;
        const double mag = sqrt(-2.0 * log(u1));
        const double ang = 6.28318530717958647692 * u2;
        A[idx] = mag * cos(ang);
        if (idx + 1 < total) A[idx + 1] = mag * sin(ang);
    }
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

__global__ void kernel_extract_upper_f64(const double* __restrict__ A, int lda,
                                         double* __restrict__ R, int r_out, int cols) {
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

__global__ void kernel_symmetrize_f64(double* __restrict__ B, int l) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    const int c = blockIdx.y * blockDim.y + threadIdx.y;
    if (r >= l || c >= l || r >= c) return;
    const double v = 0.5 * (B[static_cast<std::size_t>(c) * l + r] +
                            B[static_cast<std::size_t>(r) * l + c]);
    B[static_cast<std::size_t>(c) * l + r] = v;
    B[static_cast<std::size_t>(r) * l + c] = v;
}

__global__ void kernel_add_diag_f64(double* __restrict__ B, int l, double jitter) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < l) B[static_cast<std::size_t>(i) * l + i] += jitter;
}

__global__ void kernel_nystrom_eigs_f64(const double* __restrict__ S,
                                        double* __restrict__ Lambda,
                                        int k, double nu) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < k) {
        const double val = S[i] * S[i] - nu;
        Lambda[i] = (val > 0.0) ? val : 0.0;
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

__global__ void kernel_precond_scale_batched_f64(const double* __restrict__ Lambda,
                                                 double* __restrict__ T,
                                                 int k, int num_rhs,
                                                 double mu, double lam) {
    for (int j = blockIdx.y * blockDim.y + threadIdx.y; j < num_rhs; j += gridDim.y * blockDim.y) {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < k; i += gridDim.x * blockDim.x) {
            const double denom = Lambda[i] + lam;
            const double scale = (denom > 0.0) ? (mu / denom - 1.0) : 0.0;
            T[static_cast<std::size_t>(j) * k + i] *= scale;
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

// Replace masked columns (mask[col] != 0) of col-major [rows x cols] matrix M with fresh Gaussian entries.
__global__ void kernel_replace_cols_gaussian_f64(double* __restrict__ M,
                                                 int rows, int cols,
                                                 const int* __restrict__ mask,
                                                 std::uint64_t seed) {
    constexpr double kInv2p53 = 1.0 / 9007199254740992.0;
    for (int col = blockIdx.y; col < cols; col += gridDim.y) {
        if (mask[col] == 0) continue;
        double* col_ptr = M + static_cast<std::size_t>(col) * rows;
        const std::uint64_t col_seed =
            seed ^ (static_cast<std::uint64_t>(col + 1) * 0x9E3779B97F4A7C15ULL);
        for (int pair = blockIdx.x * blockDim.x + threadIdx.x; pair * 2 < rows;
             pair += gridDim.x * blockDim.x) {
            const int idx = pair * 2;
            const std::uint64_t r1 = hsk1::splitmix64(
                col_seed ^ (static_cast<std::uint64_t>(idx + 1) * 0x9E3779B97F4A7C15ULL));
            const std::uint64_t r2 = hsk1::splitmix64(
                col_seed ^ (static_cast<std::uint64_t>(idx + 2) * 0xBF58476D1CE4E5B9ULL));
            const double u1 = (static_cast<double>(r1 >> 11) + 0.5) * kInv2p53;
            const double u2 = (static_cast<double>(r2 >> 11) + 0.5) * kInv2p53;
            const double mag = sqrt(-2.0 * log(u1));
            const double ang = 6.28318530717958647692 * u2;
            col_ptr[idx] = mag * cos(ang);
            if (idx + 1 < rows) col_ptr[idx + 1] = mag * sin(ang);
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

inline void validate_coo_f64(const std::int64_t* d_rows, const std::int64_t* d_cols,
                             const double* d_vals, std::size_t nnz,
                             std::int64_t m, std::int64_t n,
                             cudaStream_t stream = 0) {
    validate_coo<std::int64_t, double>(d_rows, d_cols, d_vals, nnz, m, n, 1.0, stream);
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
                                       std::int64_t m, double global_scale,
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
        hsk1_locate(psi, i, b_psi, sg_psi);
        const double psi_base = sg_psi * psi.d_signs[b_psi] * psi.scale;
        double* y_col = d_Yt + static_cast<std::size_t>(i) * om.dim;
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
                       std::uint64_t seed = 0xC0FFEEULL)
        : m_(m), n_(n), rank_(rank), oversample_(oversample),
          core_factor_(core_factor), c_factor_(c_factor), seed_(seed),
          dims_(hsk1::make_dims(m, n, rank, oversample, core_factor, c_factor)),
          l_(static_cast<int>(dims_.l)), s_(static_cast<int>(dims_.s)),
          om_(n, l_, c_factor, seed),
          psi_(m, s_, c_factor, seed ^ hsk1::kPsiSalt),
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
                    bool validate = true) {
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
        if (validate) {
            detail::validate_coo<IT, ValT>(d_rows, d_cols, d_vals, nnz, m_, n_, scale, stream);
        }
        if (scale == 0.0) return;
        constexpr int kWarpsPerBlock = 4;
        constexpr int kThreads = kWarpsPerBlock * 32;
        const unsigned int blocks = static_cast<unsigned int>(
            std::min<std::size_t>((nnz + kWarpsPerBlock - 1) / kWarpsPerBlock, 65535u));
        kernel_hsk1_update_coo<IT, ValT><<<std::max(1u, blocks), kThreads, 0, stream>>>(
            d_rows, d_cols, d_vals, nnz, scale,
            l_, om_.transform_size(), om_.uses_cs(), om_.hash_seed(), om_.scale(),
            om_.d_signs(), om_.d_samples(), d_Yt_.get(),
            s_, psi_.transform_size(), psi_.uses_cs(), psi_.hash_seed(), psi_.scale(),
            psi_.d_signs(), psi_.d_samples(), d_W_.get());
        HSK_CUDA_CHECK(cudaGetLastError());
    }

    // Backward-compatible untemplated overload (int64 / f64).
    void update_coo(const std::int64_t* d_rows, const std::int64_t* d_cols,
                    const double* d_vals, std::size_t nnz,
                    double scale = 1.0, cudaStream_t stream = 0,
                    bool validate = true) {
        update_coo<std::int64_t, double>(d_rows, d_cols, d_vals, nnz, scale, stream, validate);
    }

    // CSR (m_ + 1 indptr): entry (i, indices[p]) += scale * data[p]. Warp-per-row.
    template <typename IT, typename ValT>
    void update_csr(const IT* d_indptr, const IT* d_indices, const ValT* d_data,
                    std::size_t nnz, double scale = 1.0, cudaStream_t stream = 0) {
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
        {
            DeviceBuf<unsigned long long> d_flags(3);
            HSK_CUDA_CHECK(cudaMemsetAsync(d_flags.get(), 0xFF, sizeof(unsigned long long) * 3, stream));
            const std::size_t work = std::max<std::size_t>(nnz, static_cast<std::size_t>(m_));
            const unsigned int blocks = static_cast<unsigned int>(
                std::max<std::size_t>(1, std::min<std::size_t>((work + 255) / 256, 65535u)));
            kernel_validate_csr<IT, ValT><<<blocks, 256, 0, stream>>>(
                d_indptr, d_indices, d_data, m_, n_, nnz, scale, d_flags.get());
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
            std::max<std::size_t>(1, std::min<std::size_t>((static_cast<std::size_t>(m_) + 3) / 4, 65535u)));
        kernel_hsk1_update_csr<IT, ValT><<<blocks, kThreads, 0, stream>>>(
            d_indptr, d_indices, d_data, m_, scale, om_side(), d_Yt_.get(), psi_side(), d_W_.get());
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
        kernel_hsk1_update_dense_block<ValT><<<blocks, kThreads, 0, stream>>>(
            d_D, bm, bn, row_stride, col_stride, row_offset, col_offset, scale,
            om_side(), d_Yt_.get(), psi_side(), d_W_.get());
        HSK_CUDA_CHECK(cudaGetLastError());
    }

    // Bounded-VRAM row/column-chunked dense update (zero O(m*n) transpose!). Unvalidated fast path.
    void update_dense_rowmajor(const double* d_A_rowmajor, cudaStream_t stream = 0) {
        om_.apply_dense_rowmajor(d_A_rowmajor, m_, d_Yt_.get(), /*accumulate=*/true, stream);
        psi_.apply_dense_transposed_rowmajor(d_A_rowmajor, n_, d_W_.get(), /*accumulate=*/true, stream);
    }

    // ---- merging (device-resident; HSK1 wire format preserved) ----
    bool same_params(const GpuStreamingSketch& o) const {
        return hsk1::first_param_mismatch(header(0), o.header(0)) == nullptr;
    }

    void merge(const GpuStreamingSketch& o, cudaStream_t stream = 0) {
        if (const char* bad = hsk1::first_param_mismatch(header(0), o.header(0))) {
            throw std::invalid_argument(std::string("incompatible sketches: parameter '") + bad + "' differs");
        }
        add_device(o.d_Yt_.get(), d_Yt_.get(), d_Yt_.size(), stream);
        add_device(o.d_W_.get(), d_W_.get(), d_W_.size(), stream);
        HSK_CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    // Adds an HSK1 host blob. Atomic: structure, params, and checksum verified before mutation.
    void merge_bytes(const std::uint8_t* buf, std::size_t size, cudaStream_t stream = 0) {
        verify(buf, size);
        DeviceBuf<double> d_tmp(std::max(d_Yt_.size(), d_W_.size()));
        upload_add(buf + hsk1::kHeaderBytes, d_Yt_, d_tmp, stream);
        upload_add(buf + hsk1::kHeaderBytes + d_Yt_.size() * 8, d_W_, d_tmp, stream);
        HSK_CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    // Replaces state with an HSK1 host blob (params must match; checksum verified first).
    void load_bytes(const std::uint8_t* buf, std::size_t size, cudaStream_t stream = 0) {
        verify(buf, size);
        HSK_CUDA_CHECK(cudaMemcpyAsync(d_Yt_.get(), buf + hsk1::kHeaderBytes, d_Yt_.size() * 8,
                                       cudaMemcpyHostToDevice, stream));
        HSK_CUDA_CHECK(cudaMemcpyAsync(d_W_.get(), buf + hsk1::kHeaderBytes + d_Yt_.size() * 8,
                                       d_W_.size() * 8, cudaMemcpyHostToDevice, stream));
        HSK_CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    // ---- serialization ----
    std::size_t blob_size() const { return hsk1::blob_bytes(header(0)); }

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
        psi_.apply_dense_rowmajor(d_Q.get(), l_, d_PQ.get(), /*accumulate=*/false, stream);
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
    bool uses_cs_omega() const { return om_.uses_cs(); }
    bool uses_cs_psi()   const { return psi_.uses_cs(); }
    const double* d_yt() const { return d_Yt_.get(); }
    const double* d_w()  const { return d_W_.get();  }
    double* d_yt_mut() { return d_Yt_.get(); }
    double* d_w_mut()  { return d_W_.get();  }

private:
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

    // Uploads possibly-unaligned host bytes (memcpy is byte-wise, so alignment is irrelevant) and adds.
    static void upload_add(const std::uint8_t* src, DeviceBuf<double>& dst, DeviceBuf<double>& tmp,
                           cudaStream_t stream) {
        const std::size_t count = dst.size();
        if (count == 0) return;
        HSK_CUDA_CHECK(cudaMemcpyAsync(tmp.get(), src, count * 8, cudaMemcpyHostToDevice, stream));
        add_device(tmp.get(), dst.get(), count, stream);
        HSK_CUDA_CHECK(cudaStreamSynchronize(stream));  // tmp is reused by the next call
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
    double core_factor_, c_factor_;
    std::uint64_t seed_;
    hsk1::Dims dims_;
    int l_, s_;
    GpuHybridSketch om_, psi_;
    DeviceBuf<double> d_Yt_, d_W_;
};

// Track 4 Preview: Pure SparseStack (HSK2) FP64 Turnstile Kernel
// Guarded for 1 <= zeta <= l (prevents OOB write into y_col[l] when zeta > l).
__global__ void kernel_sparsestack_coo_f64(
        const std::int64_t* __restrict__ rows,
        const std::int64_t* __restrict__ cols,
        const double*       __restrict__ vals,
        std::size_t nnz, double global_scale,
        int l, int zeta, std::uint64_t seed,
        double* __restrict__ d_Yt) {
    if (zeta < 1 || zeta > l) return;

    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    const int q = l / zeta;
    const int rem = l % zeta;
    const double inv_sqrt_z = 1.0 / sqrt(static_cast<double>(zeta));

    for (std::size_t e = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         e < nnz; e += stride) {
        const std::int64_t i = rows[e];
        const std::int64_t j = cols[e];
        const double v = vals[e] * global_scale * inv_sqrt_z;
        double* y_col = d_Yt + static_cast<std::size_t>(i) * l;

        int offset = 0;
        std::uint64_t word = 0;
        for (int z = 0; z < zeta; ++z) {
            if ((z & 1) == 0) {
                word = hsk1::splitmix64(
                    seed ^ (static_cast<std::uint64_t>(j) * 0x9E3779B97F4A7C15ULL) ^
                    (static_cast<std::uint64_t>(z) * 0xBF58476D1CE4E5B9ULL));
            } else {
                word >>= 32;
            }
            const int bsize = q + (z < rem ? 1 : 0);
            const std::uint32_t h32 = static_cast<std::uint32_t>(word & 0x7FFFFFFFu);
            const int bkt = static_cast<int>((static_cast<std::uint64_t>(h32) * bsize) >> 31);
            const double sg = (word & 0x80000000u) ? -1.0 : 1.0;
            atomicAdd(&y_col[offset + bkt], sg * v);
            offset += bsize;
        }
    }
}

inline void sparsestack_update_coo(const std::int64_t* d_rows,
                                   const std::int64_t* d_cols,
                                   const double* d_vals,
                                   std::size_t nnz, double global_scale,
                                   int m, int n,
                                   int l, int zeta, std::uint64_t seed,
                                   double* d_Yt, cudaStream_t stream = 0,
                                   bool validate = true) {
    if (m < 1 || n < 1) {
        throw std::invalid_argument("sparsestack_update_coo: m and n must be >= 1");
    }
    if (zeta < 1 || zeta > l) {
        throw std::invalid_argument(
            "sparsestack_update_coo: requires 1 <= zeta <= l (got zeta=" +
            std::to_string(zeta) + ", l=" + std::to_string(l) + ")");
    }
    if (!std::isfinite(global_scale)) {
        throw std::invalid_argument("sparsestack_update_coo: global_scale must be finite");
    }
    if (nnz == 0) return;
    if (!d_rows || !d_cols || !d_vals || !d_Yt) {
        throw std::invalid_argument("sparsestack_update_coo: null device pointer");
    }
    if (validate) {
        detail::validate_coo_f64(d_rows, d_cols, d_vals, nnz, m, n, stream);
    }
    const unsigned int blocks = static_cast<unsigned int>(
        std::min<std::size_t>((nnz + 255) / 256, 65535u));
    kernel_sparsestack_coo_f64<<<std::max(1u, blocks), 256, 0, stream>>>(
        d_rows, d_cols, d_vals, nnz, global_scale, l, zeta, seed, d_Yt);
    HSK_CUDA_CHECK(cudaGetLastError());
}

// Overload without explicit (m, n): validates non-negativity and finiteness.
inline void sparsestack_update_coo(const std::int64_t* d_rows,
                                   const std::int64_t* d_cols,
                                   const double* d_vals,
                                   std::size_t nnz, double global_scale,
                                   int l, int zeta, std::uint64_t seed,
                                   double* d_Yt, cudaStream_t stream = 0,
                                   bool validate = true) {
    if (zeta < 1 || zeta > l) {
        throw std::invalid_argument(
            "sparsestack_update_coo: requires 1 <= zeta <= l (got zeta=" +
            std::to_string(zeta) + ", l=" + std::to_string(l) + ")");
    }
    if (!std::isfinite(global_scale)) {
        throw std::invalid_argument("sparsestack_update_coo: global_scale must be finite");
    }
    if (nnz == 0) return;
    if (!d_rows || !d_cols || !d_vals || !d_Yt) {
        throw std::invalid_argument("sparsestack_update_coo: null device pointer");
    }
    if (validate) {
        detail::validate_coo_f64(
            d_rows, d_cols, d_vals, nnz,
            std::numeric_limits<std::int64_t>::max(),
            std::numeric_limits<std::int64_t>::max(), stream);
    }
    const unsigned int blocks = static_cast<unsigned int>(
        std::min<std::size_t>((nnz + 255) / 256, 65535u));
    kernel_sparsestack_coo_f64<<<std::max(1u, blocks), 256, 0, stream>>>(
        d_rows, d_cols, d_vals, nnz, global_scale, l, zeta, seed, d_Yt);
    HSK_CUDA_CHECK(cudaGetLastError());
}

// =============================================================================
//  SECTION 4: Track 3.1 — Out-of-Core Pipelined FP64 Fused Block Krylov SVD
//             (RAII, Reusable CudaContext, Scale-Invariant Early-Stop, TSQR)
// =============================================================================

__global__ void kernel_csr_fused_ata_f64(const int*    __restrict__ indptr,
                                         const int*    __restrict__ indices,
                                         const double* __restrict__ vals,
                                         int tile_rows, int l,
                                         const double* __restrict__ d_Qt,
                                         double*       __restrict__ d_Zt,
                                         double*       __restrict__ d_frob_sq) {
    extern __shared__ double y_r[];

    for (int r = blockIdx.x; r < tile_rows; r += gridDim.x) {
        for (int t = threadIdx.x; t < l; t += blockDim.x) y_r[t] = 0.0;
        __syncthreads();

        const int start = indptr[r];
        const int end   = indptr[r + 1];
        double local_frob_sq = 0.0;

        for (int p = start; p < end; ++p) {
            const int c = indices[p];
            const double v = vals[p];
            if (threadIdx.x == 0 && d_frob_sq) local_frob_sq += v * v;
            const double* q_row = d_Qt + static_cast<std::size_t>(c) * l;
            for (int t = threadIdx.x; t < l; t += blockDim.x) {
                y_r[t] += v * q_row[t];
            }
        }
        if (threadIdx.x == 0 && d_frob_sq && local_frob_sq != 0.0) {
            atomicAdd(d_frob_sq, local_frob_sq);
        }
        __syncthreads();

        for (int p = start; p < end; ++p) {
            const int c = indices[p];
            const double v = vals[p];
            double* z_row = d_Zt + static_cast<std::size_t>(c) * l;
            for (int t = threadIdx.x; t < l; t += blockDim.x) {
                atomicAdd(&z_row[t], v * y_r[t]);
            }
        }
        __syncthreads();
    }
}

__global__ void kernel_csr_spmm_transposed_f64(const int*    __restrict__ indptr,
                                               const int*    __restrict__ indices,
                                               const double* __restrict__ vals,
                                               int tile_rows, int Ks,
                                               const double* __restrict__ d_Kt,
                                               double*       __restrict__ d_Wi_t) {
    for (int r = blockIdx.x; r < tile_rows; r += gridDim.x) {
        const int start = indptr[r];
        const int end   = indptr[r + 1];
        double* out_row = d_Wi_t + static_cast<std::size_t>(r) * Ks;
        for (int t = threadIdx.x; t < Ks; t += blockDim.x) {
            double acc = 0.0;
            for (int p = start; p < end; ++p) {
                acc += vals[p] * d_Kt[static_cast<std::size_t>(indices[p]) * Ks + t];
            }
            out_row[t] = acc;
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
        num_tiles = (m + tile_rows - 1) / tile_rows;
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
                HSK_CUDA_CHECK(cudaMallocHost(&hp, sizeof(int) * (mr + 1)));
                h_indptr.push_back(hp);
                HSK_CUDA_CHECK(cudaMallocHost(&hi, sizeof(int) * std::max(1, nnz_t)));
                h_indices.push_back(hi);
                HSK_CUDA_CHECK(cudaMallocHost(&hv, sizeof(double) * std::max(1, nnz_t)));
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
    const int k = std::min(cfg.rank, std::min(m, n));
    const int l = std::min(k + cfg.oversample, std::min(m, n));
    const int q = std::max(1, cfg.krylov_steps);
    const bool has_seed = (cfg.d_seed_V != nullptr && cfg.seed_cols > 0);
    const int seed_k = has_seed ? std::min(cfg.seed_cols, l) : 0;

    const int max_blocks = cfg.use_krylov ? (has_seed ? (q + 1) : q) : 1;
    const int Ks = std::min(max_blocks * l, std::min(m, n));

    ScopedContext H(ctx);
    HSK_CUBLAS_CHECK(cublasSetStream(H.blas(), 0));
    const double one = 1.0, zero = 0.0, neg_one = -1.0;

    DeviceBuf<double> d_Q(static_cast<std::size_t>(n) * l);
    DeviceBuf<double> d_Z(static_cast<std::size_t>(n) * l);
    {
        const std::size_t total = static_cast<std::size_t>(n) * l;
        const int blocks = static_cast<int>(std::min<std::size_t>(((total + 1) / 2 + 255) / 256, 65535));
        kernel_fill_gaussian_f64<<<std::max(1, blocks), 256>>>(d_Q.get(), total, cfg.seed);
        HSK_CUDA_CHECK(cudaGetLastError());
    }
    if (has_seed) {
        HSK_CUDA_CHECK(cudaMemcpy(d_Q.get(), cfg.d_seed_V,
                                  sizeof(double) * static_cast<std::size_t>(n) * seed_k,
                                  cudaMemcpyDeviceToDevice));
    }
    qr_inplace_f64(H.solver(), d_Q.get(), n, l, /*form_q=*/true);

    DeviceBuf<double> d_K(static_cast<std::size_t>(n) * Ks);
    int k_filled = 0;

    if (cfg.use_krylov && has_seed) {
        const int take = std::min(l, Ks - k_filled);
        HSK_CUDA_CHECK(cudaMemcpy(d_K.get(), d_Q.get(),
                                  sizeof(double) * static_cast<std::size_t>(n) * take,
                                  cudaMemcpyDeviceToDevice));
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

    for (int step = 0; step < q; ++step) {
        double pass_frob_sq = 0.0;
        fused_ata_pass(d_Q.get(), l, d_Z.get(), (step == 0 ? &pass_frob_sq : nullptr));
        if (step == 0) {
            frob_A_sq = pass_frob_sq;
            // Exact zero-matrix guard (handled independently of scale)
            if (frob_A_sq == 0.0) {
                if (k_filled < k) {
                    const int take = std::min(l, Ks);
                    HSK_CUDA_CHECK(cudaMemcpy(d_K.get(), d_Q.get(),
                                              sizeof(double) * static_cast<std::size_t>(n) * take,
                                              cudaMemcpyDeviceToDevice));
                    k_filled = take;
                }
                break;
            }
        }

        reorth_against_K(d_Z.get());

        // Scale-invariant early-stop (no 1.0 floor!) using 64-bit-safe device Frobenius norm
        const double z_frob = device_frob_norm_f64(d_Z.get(), static_cast<std::size_t>(n) * l, 0);
        const double z_tol = 1e-13 * frob_A_sq;
        if (cfg.use_krylov && k_filled >= k && z_frob <= z_tol) {
            break;
        }

        // Mid-loop rank-drop guard (4b):
        // 1) Replace any pre-QR zero columns in d_Z before Householder QR so orgqr
        //    cannot pollute later columns with arbitrary e_j directions.
        const double r_tol = 1e-13 * frob_A_sq;
        {
            const unsigned int col_grd = static_cast<unsigned int>(std::min(l, 65535));
            kernel_col_norms_f64<<<std::max(1u, col_grd), 256>>>(d_Z.get(), n, l, d_col_norms.get());
            HSK_CUDA_CHECK(cudaGetLastError());
            HSK_CUDA_CHECK(cudaMemcpy(h_col_norms.data(), d_col_norms.get(),
                                      sizeof(double) * l, cudaMemcpyDeviceToHost));
            bool any_zero = false;
            for (int j = 0; j < l; ++j) {
                h_mask[j] = (h_col_norms[j] <= r_tol) ? 1 : 0;
                if (h_mask[j]) any_zero = true;
            }
            if (any_zero) {
                HSK_CUDA_CHECK(cudaMemcpy(d_mask.get(), h_mask.data(),
                                          sizeof(int) * l, cudaMemcpyHostToDevice));
                const unsigned int gx = static_cast<unsigned int>(
                    std::min<std::size_t>((static_cast<std::size_t>((n + 1) / 2) + 255) / 256, 65535));
                const unsigned int gy = static_cast<unsigned int>(std::min(l, 65535));
                kernel_replace_cols_gaussian_f64<<<dim3(std::max(1u, gx), std::max(1u, gy)), 256>>>(
                    d_Z.get(), n, l, d_mask.get(),
                    cfg.seed ^ (static_cast<std::uint64_t>(step + 1) * 0x9E3779B97F4A7C15ULL));
                HSK_CUDA_CHECK(cudaGetLastError());
                reorth_against_K(d_Z.get());
            }
        }

        qr_inplace_f64(H.solver(), d_Z.get(), n, l, /*form_q=*/true, d_R.get());
        std::swap(d_Q, d_Z);

        // 2) Check |R(j, j)| (NOT post-orgqr norms of d_Q, which are always 1.0) to
        //    replace linearly dependent nullspace columns with fresh directions orthogonal to d_K.
        {
            HSK_CUDA_CHECK(cudaMemcpy2D(
                h_rdiag.data(), sizeof(double),
                d_R.get(), sizeof(double) * (static_cast<std::size_t>(l) + 1),
                sizeof(double), static_cast<std::size_t>(l),
                cudaMemcpyDeviceToHost));
            bool any_drop = false;
            for (int j = 0; j < l; ++j) {
                h_mask[j] = (std::abs(h_rdiag[j]) <= r_tol) ? 1 : 0;
                if (h_mask[j]) any_drop = true;
            }
            if (any_drop) {
                HSK_CUDA_CHECK(cudaMemcpy(d_mask.get(), h_mask.data(),
                                          sizeof(int) * l, cudaMemcpyHostToDevice));
                const unsigned int gx = static_cast<unsigned int>(
                    std::min<std::size_t>((static_cast<std::size_t>((n + 1) / 2) + 255) / 256, 65535));
                const unsigned int gy = static_cast<unsigned int>(std::min(l, 65535));
                kernel_replace_cols_gaussian_f64<<<dim3(std::max(1u, gx), std::max(1u, gy)), 256>>>(
                    d_Q.get(), n, l, d_mask.get(),
                    cfg.seed ^ (static_cast<std::uint64_t>(step + 1) * 0xBF58476D1CE4E5B9ULL));
                HSK_CUDA_CHECK(cudaGetLastError());
                reorth_against_K(d_Q.get());
                qr_inplace_f64(H.solver(), d_Q.get(), n, l, /*form_q=*/true);
            }
        }

        if (cfg.use_krylov && k_filled < Ks) {
            const int take = std::min(l, Ks - k_filled);
            HSK_CUDA_CHECK(cudaMemcpy(d_K.get() + static_cast<std::size_t>(k_filled) * n, d_Q.get(),
                                      sizeof(double) * static_cast<std::size_t>(n) * take,
                                      cudaMemcpyDeviceToDevice));
            k_filled += take;
        }
    }

    if (!cfg.use_krylov) {
        k_filled = std::min(l, Ks);
        HSK_CUDA_CHECK(cudaMemcpy(d_K.get(), d_Q.get(),
                                  sizeof(double) * static_cast<std::size_t>(n) * k_filled,
                                  cudaMemcpyDeviceToDevice));
    }

    d_proj.free();
    d_R.free();
    d_col_norms.free();
    d_mask.free();
    d_Q.free();
    d_Z.free();

    const int kw = k_filled;
    if (kw > l) {
        qr_inplace_f64(H.solver(), d_K.get(), n, kw, /*form_q=*/true);
    }

    // Zero-Sync Streaming TSQR
    DeviceBuf<double> d_R_acc(static_cast<std::size_t>(kw) * kw);
    DeviceBuf<double> d_stack(static_cast<std::size_t>(kw + max_tile_rows) * kw);

    ReusableQrWorkspace tsqr_ws;
    tsqr_ws.init(H.solver(), kw + max_tile_rows, kw, /*need_q=*/false, num_tiles);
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
    tsqr_ws.check_all_info();
    d_stack.free();

    DeviceBuf<double> d_Ur(static_cast<std::size_t>(r_cur) * kw);
    DeviceBuf<double> d_Sr(kw);
    DeviceBuf<double> d_Vtr(static_cast<std::size_t>(kw) * kw);
    small_svd_f64(H.solver(), d_R_acc.get(), r_cur, kw, d_Ur.get(), d_Sr.get(), d_Vtr.get(), 0);
    d_R_acc.free();
    d_Ur.free();

    DeviceBuf<double> out_S(k);
    DeviceBuf<double> out_V(static_cast<std::size_t>(n) * k);
    HSK_CUDA_CHECK(cudaMemcpy(out_S.get(), d_Sr.get(), sizeof(double) * k, cudaMemcpyDeviceToDevice));
    HSK_CUBLAS_CHECK(cublasSetStream(H.blas(), 0));
    HSK_CUBLAS_CHECK(cublasDgemm(H.blas(), CUBLAS_OP_N, CUBLAS_OP_T,
                                 n, k, kw, &one, d_K.get(), n, d_Vtr.get(), kw, &zero, out_V.get(), n));
    d_K.free(); d_Sr.free(); d_Vtr.free();

    std::vector<double> h_S(k);
    HSK_CUDA_CHECK(cudaMemcpy(h_S.data(), out_S.get(), sizeof(double) * k, cudaMemcpyDeviceToHost));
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
        kernel_scale_cols_inv_f64<<<grd, blk>>>(out_U.get(), m, k, out_S.get(), eps);
        HSK_CUDA_CHECK(cudaGetLastError());
        HSK_CUDA_CHECK(cudaDeviceSynchronize());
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
        m, n, max_mr, tiles.num_tiles, cfg, &H.ref(), fused_ata, stream_apply);
}

inline SvdResultGpu pipelined_block_krylov_svd(const CsrPinnedTiles& tiles,
                                               const BlockKrylovConfig& cfg,
                                               CudaContext* ctx = nullptr) {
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

    auto fused_ata = [&](const double* d_Q, int l, double* d_Z, double* frob_sq_out) {
        DeviceBuf<double> d_Qt(static_cast<std::size_t>(l) * n);
        DeviceBuf<double> d_Zt(static_cast<std::size_t>(l) * n);
        DeviceBuf<double> d_frob;
        d_Zt.zero(compute_stream);
        if (frob_sq_out) {
            d_frob.alloc(1);
            d_frob.zero(compute_stream);
        }
        detail::launch_transpose_f64(d_Q, n, l, d_Qt.get(), compute_stream);

        const int tpb = std::min(256, std::max(32, ((std::min(l, 256) + 31) / 32) * 32));
        const std::size_t smem = sizeof(double) * static_cast<std::size_t>(l);
        if (smem > 48 * 1024) {
            int dev = 0;
            HSK_CUDA_CHECK(cudaGetDevice(&dev));
            int max_smem = 0;
            HSK_CUDA_CHECK(cudaDeviceGetAttribute(&max_smem,
                cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
            if (static_cast<std::size_t>(max_smem) < smem) {
                throw std::runtime_error(
                    "kernel_csr_fused_ata_f64: l=" + std::to_string(l) +
                    " requires " + std::to_string(smem) +
                    " B shared memory, device supports max opt-in " +
                    std::to_string(max_smem) + " B");
            }
            HSK_CUDA_CHECK(cudaFuncSetAttribute(
                kernel_csr_fused_ata_f64,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(smem)));
        }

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
                kernel_csr_fused_ata_f64<<<grid_mr, tpb, smem, st>>>(
                    d_indptr[slot].get(), d_indices[slot].get(), d_vals[slot].get(),
                    mr, l, d_Qt.get(), d_Zt.get(), d_frob.get());
                HSK_CUDA_CHECK(cudaGetLastError());
            });

        detail::launch_transpose_f64(d_Zt.get(), l, n, d_Z, compute_stream);
        HSK_CUDA_CHECK(cudaStreamSynchronize(compute_stream));
        if (frob_sq_out) {
            HSK_CUDA_CHECK(cudaMemcpy(frob_sq_out, d_frob.get(), sizeof(double), cudaMemcpyDeviceToHost));
        }
    };

    auto stream_apply = [&](const double* d_X, int cols,
                            std::function<void(int, int, int, const double*, cudaStream_t)> consume) {
        DeviceBuf<double> d_Xt(static_cast<std::size_t>(cols) * n);
        DeviceBuf<double> d_Wi_t(static_cast<std::size_t>(cols) * max_mr);
        DeviceBuf<double> d_Wi(static_cast<std::size_t>(max_mr) * cols);
        detail::launch_transpose_f64(d_X, n, cols, d_Xt.get(), compute_stream);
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
                    mr, cols, d_Xt.get(), d_Wi_t.get());
                HSK_CUDA_CHECK(cudaGetLastError());
                detail::launch_transpose_f64(d_Wi_t.get(), cols, mr, d_Wi.get(), st);
                consume(t, t * max_mr, mr, d_Wi.get(), st);
            });
    };

    return detail::block_krylov_tsqr_core(
        m, n, max_mr, tiles.num_tiles, cfg, &H.ref(), fused_ata, stream_apply);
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
        m, n, max_mr, num_tiles, cfg, &H.ref(), fused_ata, stream_apply);
}

// =============================================================================
//  SECTION 5: Track 3.2 — Hoisted-Workspace Symmetric Tiled Implicit Kernel
//             Randomized Nystrom (Frangella-Tropp-Udell) & Nystrom-PCG Solver
// =============================================================================
enum class KernelType : int { RBF = 0, Linear = 1, Cosine = 2 };

namespace detail {

__global__ void kernel_row_sq_norms_f64(const double* __restrict__ X,
                                        int rows, int d,
                                        double* __restrict__ out_sq) {
    __shared__ double sdata[256];
    for (int r = blockIdx.x; r < rows; r += gridDim.x) {
        const double* xrow = X + static_cast<std::size_t>(r) * d;
        double acc = 0.0;
        for (int f = threadIdx.x; f < d; f += blockDim.x) {
            const double v = xrow[f];
            acc += v * v;
        }
        sdata[threadIdx.x] = acc;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (threadIdx.x < s) sdata[threadIdx.x] += sdata[threadIdx.x + s];
            __syncthreads();
        }
        if (threadIdx.x == 0) out_sq[r] = sdata[0];
        __syncthreads();
    }
}

template <int KT>
__global__ void kernel_gram_to_kernel_tile_f64(double* __restrict__ G,
                                               int bm, int bn,
                                               const double* __restrict__ na_sq,
                                               const double* __restrict__ nb_sq,
                                               double gamma) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    const int c = blockIdx.y * blockDim.y + threadIdx.y;
    if (r >= bm || c >= bn) return;

    const std::size_t idx = static_cast<std::size_t>(c) * bm + r;
    const double g = G[idx];
    if constexpr (KT == static_cast<int>(KernelType::RBF)) {
        const double dist2 = fmax(0.0, na_sq[r] + nb_sq[c] - 2.0 * g);
        G[idx] = exp(-gamma * dist2);
    } else if constexpr (KT == static_cast<int>(KernelType::Cosine)) {
        const double denom = sqrt(na_sq[r] * nb_sq[c]);
        G[idx] = (denom > 1e-30) ? (g / denom) : 0.0;
    }
}

}  // namespace detail

// Reusable RAII workspace hoisted across PCG iterations and Nystrom power steps:
//   - Eliminates per-iteration cudaMalloc/cudaFree/cudaStreamSynchronize
//   - Always recomputes row squared norms for non-Linear kernels (Option A: no stale pointer cache)
struct ImplicitKernelWorkspace {
    int kTile = 1024;
    DeviceBuf<double> d_Ktile;
    DeviceBuf<double> d_na;
    DeviceBuf<double> d_nb;

    void ensure(KernelType kt, const double* d_XA, int m,
                const double* d_XB, int n, int d, cudaStream_t stream) {
        if (kTile < 1) {
            throw std::invalid_argument("ImplicitKernelWorkspace: kTile must be >= 1");
        }
        if (m < 1 || n < 1 || d < 1) {
            throw std::invalid_argument("ImplicitKernelWorkspace::ensure: m, n, d must be >= 1");
        }
        const int bm_max = std::min(kTile, m);
        const int bn_max = std::min(kTile, n);
        d_Ktile.alloc(static_cast<std::size_t>(bm_max) * bn_max);

        if (kt != KernelType::Linear) {
            d_na.alloc(m);
            const unsigned int grid_m = static_cast<unsigned int>(std::max(1, std::min(m, 65535)));
            detail::kernel_row_sq_norms_f64<<<grid_m, 256, 0, stream>>>(
                d_XA, m, d, d_na.get());
            HSK_CUDA_CHECK(cudaGetLastError());

            if (!(d_XB == d_XA && n == m)) {
                d_nb.alloc(n);
                const unsigned int grid_n = static_cast<unsigned int>(std::max(1, std::min(n, 65535)));
                detail::kernel_row_sq_norms_f64<<<grid_n, 256, 0, stream>>>(
                    d_XB, n, d, d_nb.get());
                HSK_CUDA_CHECK(cudaGetLastError());
            }
        }
    }
};

// Tiled cuBLAS-backed implicit kernel matmul:
//   Y [m x l] (col-major) = K(XA [m x d], XB [n x d]) * Omega [n x l] (col-major)
//   - Symmetric fast path when d_XA == d_XB && m == n: computes ONLY upper-triangular
//     tiles (j0 >= i0) and applies both K_ij * Om[j0] and K_ij^T * Om[i0], cutting
//     O(n^2 d) Gram GEMM + exp() work strictly in HALF!
//   - Zero malloc/free/sync when a reusable ImplicitKernelWorkspace* is supplied!
inline void implicit_kernel_matmul(cublasHandle_t blas,
                                   KernelType kt,
                                   const double* d_XA, int m,
                                   const double* d_XB, int n, int d,
                                   double gamma,
                                   const double* d_Omega, int l,
                                   double* d_Y,
                                   cudaStream_t stream = 0,
                                   ImplicitKernelWorkspace* ext_ws = nullptr) {
    if (!d_XA || !d_XB || !d_Omega || !d_Y) {
        throw std::invalid_argument("implicit_kernel_matmul: null device pointer");
    }
    if (l < 1) throw std::invalid_argument("implicit_kernel_matmul: l must be >= 1");
    if (!std::isfinite(gamma) || (kt == KernelType::RBF && gamma < 0.0)) {
        throw std::invalid_argument("implicit_kernel_matmul: gamma must be finite (>= 0 for RBF)");
    }
    HSK_CUBLAS_CHECK(cublasSetStream(blas, stream));

    ImplicitKernelWorkspace local_ws;
    ImplicitKernelWorkspace& ws = ext_ws ? *ext_ws : local_ws;
    ws.ensure(kt, d_XA, m, d_XB, n, d, stream);

    const bool is_sym = (d_XA == d_XB && m == n);
    const double* d_na = ws.d_na.get();
    const double* d_nb = is_sym ? d_na : ws.d_nb.get();
    const double one = 1.0, zero = 0.0;
    const int kTile = ws.kTile;

    auto transform_tile = [&](int i0, int bm, int j0, int bn) {
        if (kt == KernelType::RBF) {
            dim3 blk(16, 16);
            dim3 grd((bm + 15) / 16, (bn + 15) / 16);
            detail::kernel_gram_to_kernel_tile_f64<static_cast<int>(KernelType::RBF)>
                <<<grd, blk, 0, stream>>>(ws.d_Ktile.get(), bm, bn, d_na + i0, d_nb + j0, gamma);
            HSK_CUDA_CHECK(cudaGetLastError());
        } else if (kt == KernelType::Cosine) {
            dim3 blk(16, 16);
            dim3 grd((bm + 15) / 16, (bn + 15) / 16);
            detail::kernel_gram_to_kernel_tile_f64<static_cast<int>(KernelType::Cosine)>
                <<<grd, blk, 0, stream>>>(ws.d_Ktile.get(), bm, bn, d_na + i0, d_nb + j0, gamma);
            HSK_CUDA_CHECK(cudaGetLastError());
        }
    };

    if (is_sym) {
        HSK_CUDA_CHECK(cudaMemsetAsync(d_Y, 0, sizeof(double) * static_cast<std::size_t>(m) * l, stream));
        for (int i0 = 0; i0 < n; i0 += kTile) {
            const int bm = std::min(kTile, n - i0);
            const double* d_Xi = d_XA + static_cast<std::size_t>(i0) * d;

            for (int j0 = i0; j0 < n; j0 += kTile) {
                const int bn = std::min(kTile, n - j0);
                const double* d_Xj = d_XA + static_cast<std::size_t>(j0) * d;

                // Compute upper tile K_ij [bm x bn] ONCE
                HSK_CUBLAS_CHECK(cublasDgemm(
                    blas, CUBLAS_OP_T, CUBLAS_OP_N,
                    bm, bn, d, &one, d_Xi, d, d_Xj, d, &zero, ws.d_Ktile.get(), bm));
                transform_tile(i0, bm, j0, bn);

                // Upper block contribution: Y[i0:i0+bm] += K_ij * Omega[j0:j0+bn]
                HSK_CUBLAS_CHECK(cublasDgemm(
                    blas, CUBLAS_OP_N, CUBLAS_OP_N,
                    bm, l, bn, &one, ws.d_Ktile.get(), bm, d_Omega + j0, n, &one, d_Y + i0, n));

                // Mirror lower block contribution (j0 > i0): Y[j0:j0+bn] += K_ij^T * Omega[i0:i0+bm]
                if (j0 > i0) {
                    HSK_CUBLAS_CHECK(cublasDgemm(
                        blas, CUBLAS_OP_T, CUBLAS_OP_N,
                        bn, l, bm, &one, ws.d_Ktile.get(), bm, d_Omega + i0, n, &one, d_Y + j0, n));
                }
            }
        }
    } else {
        for (int i0 = 0; i0 < m; i0 += kTile) {
            const int bm = std::min(kTile, m - i0);
            const double* d_XA_i = d_XA + static_cast<std::size_t>(i0) * d;

            for (int j0 = 0; j0 < n; j0 += kTile) {
                const int bn = std::min(kTile, n - j0);
                const double* d_XB_j = d_XB + static_cast<std::size_t>(j0) * d;

                HSK_CUBLAS_CHECK(cublasDgemm(
                    blas, CUBLAS_OP_T, CUBLAS_OP_N,
                    bm, bn, d, &one, d_XA_i, d, d_XB_j, d, &zero, ws.d_Ktile.get(), bm));
                transform_tile(i0, bm, j0, bn);

                const double beta = (j0 == 0) ? 0.0 : 1.0;
                HSK_CUBLAS_CHECK(cublasDgemm(
                    blas, CUBLAS_OP_N, CUBLAS_OP_N,
                    bm, l, bn, &one, ws.d_Ktile.get(), bm, d_Omega + j0, n, &beta, d_Y + i0, m));
            }
        }
    }

    // Only sync if tearing down temporary local_ws (zero sync when caller hoists ext_ws!)
    if (!ext_ws) {
        HSK_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

inline void implicit_kernel_matmul(KernelType kt,
                                   const double* d_XA, int m,
                                   const double* d_XB, int n, int d,
                                   double gamma,
                                   const double* d_Omega, int l,
                                   double* d_Y,
                                   cudaStream_t stream = 0,
                                   CudaContext* ctx = nullptr,
                                   ImplicitKernelWorkspace* ext_ws = nullptr) {
    detail::ScopedContext H(ctx);
    implicit_kernel_matmul(H.blas(), kt, d_XA, m, d_XB, n, d, gamma, d_Omega, l, d_Y, stream, ext_ws);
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

struct NystromFactorsGpu {
    double* d_U      = nullptr;
    double* d_Lambda = nullptr;
    int n = 0, k = 0;
    double shift_used = 0.0;

    NystromFactorsGpu() = default;
    ~NystromFactorsGpu() { free_all(); }

    NystromFactorsGpu(const NystromFactorsGpu&) = delete;
    NystromFactorsGpu& operator=(const NystromFactorsGpu&) = delete;

    NystromFactorsGpu(NystromFactorsGpu&& o) noexcept
        : d_U(o.d_U), d_Lambda(o.d_Lambda),
          n(o.n), k(o.k), shift_used(o.shift_used) {
        o.d_U = nullptr; o.d_Lambda = nullptr;
        o.n = 0; o.k = 0; o.shift_used = 0.0;
    }

    NystromFactorsGpu& operator=(NystromFactorsGpu&& o) noexcept {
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

// True Frangella-Tropp-Udell Randomized Nystrom with RAII, Hoisted Handles/Workspace,
// 64-bit-Safe Norms/AXPY, Consistent Adaptive Cholesky Jitter, and Bounded Peak VRAM
inline NystromFactorsGpu implicit_nystrom_fit(const double* d_X, int n, int d,
                                              const NystromConfig& cfg,
                                              cudaStream_t stream = 0,
                                              CudaContext* ctx = nullptr,
                                              ImplicitKernelWorkspace* ext_ws = nullptr) {
    if (n < 1 || d < 1 || cfg.rank < 1 || cfg.oversample < 0) {
        throw std::invalid_argument("implicit_nystrom_fit: invalid dimensions or NystromConfig");
    }
    const int k = std::min(cfg.rank, n);
    const int l = std::min(k + cfg.oversample, n);
    detail::ScopedContext H(ctx);
    HSK_CUBLAS_CHECK(cublasSetStream(H.blas(), stream));

    ImplicitKernelWorkspace local_ws;
    ImplicitKernelWorkspace& kws = ext_ws ? *ext_ws : local_ws;

    const std::size_t nl = static_cast<std::size_t>(n) * l;
    DeviceBuf<double> d_Omega(nl);
    DeviceBuf<double> d_Y(nl);

    {
        const int blocks = static_cast<int>(std::min<std::size_t>(((nl + 1) / 2 + 255) / 256, 65535));
        detail::kernel_fill_gaussian_f64<<<std::max(1, blocks), 256, 0, stream>>>(d_Omega.get(), nl, cfg.seed);
        HSK_CUDA_CHECK(cudaGetLastError());
    }
    detail::qr_inplace_f64(H.solver(), d_Omega.get(), n, l, /*form_q=*/true, nullptr, stream);

    for (int p = 0; p < cfg.power_iters; ++p) {
        implicit_kernel_matmul(H.blas(), cfg.kernel, d_X, n, d_X, n, d, cfg.gamma,
                               d_Omega.get(), l, d_Y.get(), stream, &kws);
        detail::qr_inplace_f64(H.solver(), d_Y.get(), n, l, /*form_q=*/true, nullptr, stream);
        std::swap(d_Omega, d_Y);
    }

    implicit_kernel_matmul(H.blas(), cfg.kernel, d_X, n, d_X, n, d, cfg.gamma,
                           d_Omega.get(), l, d_Y.get(), stream, &kws);

    // 64-bit-safe Frobenius norm & in-place shift Y_nu = Y + nu_base * Omega
    const double y_frob = detail::device_frob_norm_f64(d_Y.get(), nl, stream);
    const double nu_base = std::max(1e-14, cfg.shift_eps * y_frob);
    detail::device_axpy_f64(nl, nu_base, d_Omega.get(), d_Y.get(), stream);

    DeviceBuf<double> d_B(static_cast<std::size_t>(l) * l);
    const double one = 1.0, zero = 0.0;
    HSK_CUBLAS_CHECK(cublasDgemm(H.blas(), CUBLAS_OP_T, CUBLAS_OP_N,
                                 l, l, n, &one, d_Omega.get(), n, d_Y.get(), n, &zero, d_B.get(), l));
    {
        dim3 blk(16, 16);
        dim3 grd((l + 15) / 16, (l + 15) / 16);
        detail::kernel_symmetrize_f64<<<grd, blk, 0, stream>>>(d_B.get(), l);
        HSK_CUDA_CHECK(cudaGetLastError());
    }

    // Cholesky with CONSISTENT adaptive jitter on BOTH B and Y_nu
    DeviceBuf<double> d_B_backup(static_cast<std::size_t>(l) * l);
    HSK_CUDA_CHECK(cudaMemcpyAsync(d_B_backup.get(), d_B.get(),
                                   sizeof(double) * static_cast<std::size_t>(l) * l,
                                   cudaMemcpyDeviceToDevice, stream));

    int lwork_potrf = 0;
    HSK_CUSOLVER_CHECK(cusolverDnSetStream(H.solver(), stream));
    HSK_CUSOLVER_CHECK(cusolverDnDpotrf_bufferSize(H.solver(), CUBLAS_FILL_MODE_UPPER, l, d_B.get(), l, &lwork_potrf));
    DeviceBuf<double> d_pwork(std::max(1, lwork_potrf));
    DeviceBuf<int>    d_info(1);

    int h_info = 1;
    double jitter = 0.0, applied_jitter = 0.0;
    for (int attempt = 0; attempt < 4; ++attempt) {
        if (attempt > 0) {
            jitter = (attempt == 1) ? std::max(1e-12, nu_base) : (jitter * 100.0);
            HSK_CUDA_CHECK(cudaMemcpyAsync(d_B.get(), d_B_backup.get(),
                                           sizeof(double) * static_cast<std::size_t>(l) * l,
                                           cudaMemcpyDeviceToDevice, stream));
            detail::kernel_add_diag_f64<<<(l + 255) / 256, 256, 0, stream>>>(d_B.get(), l, jitter);
            HSK_CUDA_CHECK(cudaGetLastError());
        }
        HSK_CUSOLVER_CHECK(cusolverDnDpotrf(H.solver(), CUBLAS_FILL_MODE_UPPER, l,
                                            d_B.get(), l, d_pwork.get(), lwork_potrf, d_info.get()));
        HSK_CUDA_CHECK(cudaMemcpyAsync(&h_info, d_info.get(), sizeof(int), cudaMemcpyDeviceToHost, stream));
        HSK_CUDA_CHECK(cudaStreamSynchronize(stream));
        if (h_info == 0) {
            if (jitter > 0.0) {
                detail::device_axpy_f64(nl, jitter, d_Omega.get(), d_Y.get(), stream);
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
    const double nu_total = nu_base + applied_jitter;

    HSK_CUBLAS_CHECK(cublasDtrsm(
        H.blas(), CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT,
        n, l, &one, d_B.get(), l, d_Y.get(), n));
    HSK_CUDA_CHECK(cudaStreamSynchronize(stream));
    d_B.free();

    DeviceBuf<double> d_Rz(static_cast<std::size_t>(l) * l);
    detail::qr_inplace_f64(H.solver(), d_Y.get(), n, l, /*form_q=*/true, d_Rz.get(), stream);

    DeviceBuf<double> d_Ur(static_cast<std::size_t>(l) * l);
    DeviceBuf<double> d_Sr(l);
    DeviceBuf<double> d_Vtr(static_cast<std::size_t>(l) * l);
    detail::small_svd_f64(H.solver(), d_Rz.get(), l, l, d_Ur.get(), d_Sr.get(), d_Vtr.get(), stream);

    DeviceBuf<double> out_U(static_cast<std::size_t>(n) * k);
    DeviceBuf<double> out_Lambda(k);

    HSK_CUBLAS_CHECK(cublasDgemm(H.blas(), CUBLAS_OP_N, CUBLAS_OP_N,
                                 n, k, l, &one, d_Y.get(), n, d_Ur.get(), l, &zero, out_U.get(), n));
    detail::kernel_nystrom_eigs_f64<<<(k + 255) / 256, 256, 0, stream>>>(
        d_Sr.get(), out_Lambda.get(), k, nu_total);
    HSK_CUDA_CHECK(cudaGetLastError());
    HSK_CUDA_CHECK(cudaStreamSynchronize(stream));

    NystromFactorsGpu out;
    out.n = n; out.k = k; out.shift_used = nu_total;
    out.d_U = out_U.release();
    out.d_Lambda = out_Lambda.release();
    return out;
}

struct PcgResult {
    int    iters = 0;
    double rel_residual = 0.0;                 // max over columns (batched)
    std::vector<int>    col_iters;             // per-column iterations (batched only)
    std::vector<double> col_rel_residual;      // per-column ||r_j|| / ||b_j|| (batched only)
};

// Nystrom-PCG Solver: hoists CudaContext & ImplicitKernelWorkspace across ALL iterations!
inline PcgResult nystrom_pcg_solve(KernelType kt,
                                   const double* d_X, int n, int d, double gamma,
                                   double lambda,
                                   const double* d_b,
                                   double* d_alpha,
                                   const NystromFactorsGpu* factors,
                                   double tol = 1e-8, int max_iters = 200,
                                   cudaStream_t stream = 0,
                                   CudaContext* ctx = nullptr,
                                   ImplicitKernelWorkspace* ext_ws = nullptr) {
    if (n < 1 || d < 1) {
        throw std::invalid_argument("nystrom_pcg_solve: n and d must be >= 1");
    }
    if (!d_X || !d_b || !d_alpha) {
        throw std::invalid_argument("nystrom_pcg_solve: null device pointer");
    }
    if (factors && factors->k > 0 && factors->n != n) {
        throw std::invalid_argument("nystrom_pcg_solve: NystromFactorsGpu::n mismatch");
    }
    detail::ScopedContext H(ctx);
    HSK_CUBLAS_CHECK(cublasSetStream(H.blas(), stream));

    ImplicitKernelWorkspace local_ws;
    ImplicitKernelWorkspace& kws = ext_ws ? *ext_ws : local_ws;

    DeviceBuf<double> d_r(n), d_z(n), d_p(n), d_Ap(n), d_tmp;
    if (factors && factors->k > 0) d_tmp.alloc(factors->k);

    double mu = lambda;
    if (factors && factors->k > 0) {
        double lam_k = 0.0;
        HSK_CUDA_CHECK(cudaMemcpyAsync(&lam_k, factors->d_Lambda + (factors->k - 1),
                                       sizeof(double), cudaMemcpyDeviceToHost, stream));
        HSK_CUDA_CHECK(cudaStreamSynchronize(stream));
        mu = std::max(0.0, lam_k) + lambda;
    }

    auto apply_precond = [&](const double* d_in, double* d_out) {
        HSK_CUDA_CHECK(cudaMemcpyAsync(d_out, d_in, sizeof(double) * n, cudaMemcpyDeviceToDevice, stream));
        if (!factors || factors->k == 0) return;
        const double one = 1.0, zero = 0.0;
        HSK_CUBLAS_CHECK(cublasDgemv(H.blas(), CUBLAS_OP_T, n, factors->k,
                                     &one, factors->d_U, n, d_in, 1, &zero, d_tmp.get(), 1));
        detail::kernel_precond_scale_f64<<<(factors->k + 255) / 256, 256, 0, stream>>>(
            factors->d_Lambda, d_tmp.get(), factors->k, mu, lambda);
        HSK_CUDA_CHECK(cudaGetLastError());
        HSK_CUBLAS_CHECK(cublasDgemv(H.blas(), CUBLAS_OP_N, n, factors->k,
                                     &one, factors->d_U, n, d_tmp.get(), 1, &one, d_out, 1));
    };

    HSK_CUDA_CHECK(cudaMemsetAsync(d_alpha, 0, sizeof(double) * n, stream));
    HSK_CUDA_CHECK(cudaMemcpyAsync(d_r.get(), d_b, sizeof(double) * n, cudaMemcpyDeviceToDevice, stream));

    double b_norm = 0.0;
    HSK_CUBLAS_CHECK(cublasDnrm2(H.blas(), n, d_b, 1, &b_norm));
    if (b_norm == 0.0) return PcgResult{0, 0.0};

    apply_precond(d_r.get(), d_z.get());
    HSK_CUDA_CHECK(cudaMemcpyAsync(d_p.get(), d_z.get(), sizeof(double) * n, cudaMemcpyDeviceToDevice, stream));

    double rz_old = 0.0;
    HSK_CUBLAS_CHECK(cublasDdot(H.blas(), n, d_r.get(), 1, d_z.get(), 1, &rz_old));
    const double rz_init = std::abs(rz_old);

    PcgResult res;
    res.rel_residual = 1.0;

    for (int it = 1; it <= max_iters; ++it) {
        if (rz_init == 0.0 || std::abs(rz_old) <= 1e-30 * rz_init) break;

        // Zero-malloc, symmetric upper-triangular implicit matvec!
        implicit_kernel_matmul(H.blas(), kt, d_X, n, d_X, n, d, gamma,
                               d_p.get(), 1, d_Ap.get(), stream, &kws);
        HSK_CUBLAS_CHECK(cublasDaxpy(H.blas(), n, &lambda, d_p.get(), 1, d_Ap.get(), 1));

        double pAp = 0.0;
        HSK_CUBLAS_CHECK(cublasDdot(H.blas(), n, d_p.get(), 1, d_Ap.get(), 1, &pAp));
        if (!(pAp > 0.0) || !std::isfinite(pAp)) break;

        const double step = rz_old / pAp;
        const double neg_step = -step;
        HSK_CUBLAS_CHECK(cublasDaxpy(H.blas(), n, &step,     d_p.get(),  1, d_alpha,   1));
        HSK_CUBLAS_CHECK(cublasDaxpy(H.blas(), n, &neg_step, d_Ap.get(), 1, d_r.get(), 1));

        double r_norm = 0.0;
        HSK_CUBLAS_CHECK(cublasDnrm2(H.blas(), n, d_r.get(), 1, &r_norm));
        res.iters = it;
        res.rel_residual = r_norm / b_norm;
        if (res.rel_residual <= tol) break;

        apply_precond(d_r.get(), d_z.get());
        double rz_new = 0.0;
        HSK_CUBLAS_CHECK(cublasDdot(H.blas(), n, d_r.get(), 1, d_z.get(), 1, &rz_new));
        const double beta = rz_new / rz_old;
        HSK_CUBLAS_CHECK(cublasDscal(H.blas(), n, &beta, d_p.get(), 1));
        const double one = 1.0;
        HSK_CUBLAS_CHECK(cublasDaxpy(H.blas(), n, &one, d_z.get(), 1, d_p.get(), 1));
        rz_old = rz_new;
    }

    HSK_CUDA_CHECK(cudaStreamSynchronize(stream));
    return res;
}

// Multi-RHS Batched Nystrom-PCG Solver:
//   Solves (K + lambda * I) * Alpha[:, j] = B[:, j] for j in [0, num_rhs) simultaneously,
//   with per-column convergence masking (zero division-by-zero on converged/zero columns).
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
        ImplicitKernelWorkspace* ext_ws = nullptr) {
    if (n < 1 || d < 1 || num_rhs < 1 || kTile < 1) {
        throw std::invalid_argument("nystrom_pcg_solve_batched: n, d, num_rhs, kTile must be >= 1");
    }
    if (!d_X || !d_B || !d_Alpha) {
        throw std::invalid_argument("nystrom_pcg_solve_batched: null device pointer");
    }
    if (factors && factors->k > 0 && factors->n != n) {
        throw std::invalid_argument("nystrom_pcg_solve_batched: NystromFactorsGpu::n mismatch");
    }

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

    const std::size_t n_rhs = static_cast<std::size_t>(n) * num_rhs;
    DeviceBuf<double> d_R(n_rhs), d_Z(n_rhs), d_P(n_rhs), d_Ap(n_rhs), d_tmp;
    if (factors && factors->k > 0) {
        d_tmp.alloc(static_cast<std::size_t>(factors->k) * num_rhs);
    }
    DeviceBuf<double> d_dots(num_rhs), d_step(num_rhs), d_beta(num_rhs);
    DeviceBuf<int>    d_active(num_rhs);

    double mu = lambda;
    if (factors && factors->k > 0) {
        double lam_k = 0.0;
        HSK_CUDA_CHECK(cudaMemcpyAsync(&lam_k, factors->d_Lambda + (factors->k - 1),
                                       sizeof(double), cudaMemcpyDeviceToHost, stream));
        HSK_CUDA_CHECK(cudaStreamSynchronize(stream));
        mu = std::max(0.0, lam_k) + lambda;
    }

    auto apply_precond_batched = [&](const double* d_in, double* d_out) {
        HSK_CUDA_CHECK(cudaMemcpyAsync(d_out, d_in, sizeof(double) * n_rhs,
                                       cudaMemcpyDeviceToDevice, stream));
        if (!factors || factors->k == 0) return;
        const double one = 1.0, zero = 0.0;
        HSK_CUBLAS_CHECK(cublasDgemm(
            H.blas(), CUBLAS_OP_T, CUBLAS_OP_N,
            factors->k, num_rhs, n,
            &one, factors->d_U, n, d_in, n,
            &zero, d_tmp.get(), factors->k));
        {
            dim3 blk(16, 16);
            const unsigned int gx = static_cast<unsigned int>(std::min((factors->k + 15) / 16, 65535));
            const unsigned int gy = static_cast<unsigned int>(std::min((num_rhs + 15) / 16, 65535));
            dim3 grd(std::max(1u, gx), std::max(1u, gy));
            detail::kernel_precond_scale_batched_f64<<<grd, blk, 0, stream>>>(
                factors->d_Lambda, d_tmp.get(), factors->k, num_rhs, mu, lambda);
            HSK_CUDA_CHECK(cudaGetLastError());
        }
        HSK_CUBLAS_CHECK(cublasDgemm(
            H.blas(), CUBLAS_OP_N, CUBLAS_OP_N,
            n, num_rhs, factors->k,
            &one, factors->d_U, n, d_tmp.get(), factors->k,
            &one, d_out, n));
    };

    HSK_CUDA_CHECK(cudaMemsetAsync(d_Alpha, 0, sizeof(double) * n_rhs, stream));
    HSK_CUDA_CHECK(cudaMemcpyAsync(d_R.get(), d_B, sizeof(double) * n_rhs,
                                   cudaMemcpyDeviceToDevice, stream));

    const unsigned int col_grd = static_cast<unsigned int>(std::max(1, std::min(num_rhs, 65535)));
    const unsigned int vec_gx = static_cast<unsigned int>(
        std::max<std::size_t>(1u, std::min<std::size_t>((static_cast<std::size_t>(n) + 255) / 256, 65535)));
    const dim3 vec_grd(vec_gx, col_grd);

    std::vector<double> h_b_norm(num_rhs), h_rz_init(num_rhs, 0.0), h_rz_old(num_rhs, 0.0);
    std::vector<double> h_rz_new(num_rhs, 0.0), h_pAp(num_rhs, 0.0), h_r_norm(num_rhs, 0.0);
    std::vector<double> h_rel_res(num_rhs, 0.0), h_step(num_rhs, 0.0), h_beta(num_rhs, 0.0);
    std::vector<int>    h_active(num_rhs, 0);

    detail::kernel_col_norms_f64<<<col_grd, 256, 0, stream>>>(d_B, n, num_rhs, d_dots.get());
    HSK_CUDA_CHECK(cudaGetLastError());
    HSK_CUDA_CHECK(cudaMemcpyAsync(h_b_norm.data(), d_dots.get(),
                                   sizeof(double) * num_rhs, cudaMemcpyDeviceToHost, stream));
    HSK_CUDA_CHECK(cudaStreamSynchronize(stream));

    bool any_active = false;
    for (int j = 0; j < num_rhs; ++j) {
        if (h_b_norm[j] > 0.0) {
            h_active[j] = 1;
            h_rel_res[j] = 1.0;
            any_active = true;
        }
    }
    PcgResult res;
    res.col_iters.assign(static_cast<std::size_t>(num_rhs), 0);
    res.col_rel_residual.assign(h_rel_res.begin(), h_rel_res.end());
    if (!any_active) return res;

    apply_precond_batched(d_R.get(), d_Z.get());
    HSK_CUDA_CHECK(cudaMemcpyAsync(d_P.get(), d_Z.get(), sizeof(double) * n_rhs,
                                   cudaMemcpyDeviceToDevice, stream));

    detail::kernel_col_dots_f64<<<col_grd, 256, 0, stream>>>(
        d_R.get(), d_Z.get(), n, num_rhs, d_dots.get());
    HSK_CUDA_CHECK(cudaGetLastError());
    HSK_CUDA_CHECK(cudaMemcpyAsync(h_rz_old.data(), d_dots.get(),
                                   sizeof(double) * num_rhs, cudaMemcpyDeviceToHost, stream));
    HSK_CUDA_CHECK(cudaStreamSynchronize(stream));
    for (int j = 0; j < num_rhs; ++j) {
        h_rz_init[j] = h_active[j] ? std::abs(h_rz_old[j]) : 0.0;
    }

    res.rel_residual = 1.0;

    for (int it = 1; it <= max_iters; ++it) {
        any_active = false;
        for (int j = 0; j < num_rhs; ++j) {
            if (h_active[j]) {
                if (h_rz_init[j] == 0.0 || std::abs(h_rz_old[j]) <= 1e-30 * h_rz_init[j]) {
                    h_active[j] = 0;
                } else {
                    any_active = true;
                }
            }
        }
        if (!any_active) break;

        implicit_kernel_matmul(H.blas(), kt, d_X, n, d_X, n, d, gamma,
                               d_P.get(), num_rhs, d_Ap.get(), stream, &kws);
        detail::device_axpy_f64(n_rhs, lambda, d_P.get(), d_Ap.get(), stream);

        detail::kernel_col_dots_f64<<<col_grd, 256, 0, stream>>>(
            d_P.get(), d_Ap.get(), n, num_rhs, d_dots.get());
        HSK_CUDA_CHECK(cudaGetLastError());
        HSK_CUDA_CHECK(cudaMemcpyAsync(h_pAp.data(), d_dots.get(),
                                       sizeof(double) * num_rhs, cudaMemcpyDeviceToHost, stream));
        HSK_CUDA_CHECK(cudaStreamSynchronize(stream));

        any_active = false;
        for (int j = 0; j < num_rhs; ++j) {
            if (h_active[j]) {
                if (!(h_pAp[j] > 0.0) || !std::isfinite(h_pAp[j])) {
                    h_active[j] = 0;
                    h_step[j] = 0.0;
                } else {
                    h_step[j] = h_rz_old[j] / h_pAp[j];
                    any_active = true;
                }
            } else {
                h_step[j] = 0.0;
            }
        }
        if (!any_active) break;

        HSK_CUDA_CHECK(cudaMemcpyAsync(d_active.get(), h_active.data(),
                                       sizeof(int) * num_rhs, cudaMemcpyHostToDevice, stream));
        HSK_CUDA_CHECK(cudaMemcpyAsync(d_step.get(), h_step.data(),
                                       sizeof(double) * num_rhs, cudaMemcpyHostToDevice, stream));
        detail::kernel_batched_pcg_step_alpha_r_f64<<<vec_grd, 256, 0, stream>>>(
            n, num_rhs, d_active.get(), d_step.get(),
            d_P.get(), d_Ap.get(), d_Alpha, d_R.get());
        HSK_CUDA_CHECK(cudaGetLastError());

        detail::kernel_col_norms_f64<<<col_grd, 256, 0, stream>>>(
            d_R.get(), n, num_rhs, d_dots.get());
        HSK_CUDA_CHECK(cudaGetLastError());
        HSK_CUDA_CHECK(cudaMemcpyAsync(h_r_norm.data(), d_dots.get(),
                                       sizeof(double) * num_rhs, cudaMemcpyDeviceToHost, stream));
        HSK_CUDA_CHECK(cudaStreamSynchronize(stream));

        res.iters = it;
        any_active = false;
        double max_rel = 0.0;
        for (int j = 0; j < num_rhs; ++j) {
            if (h_b_norm[j] > 0.0) {
                h_rel_res[j] = h_r_norm[j] / h_b_norm[j];
                if (h_active[j]) res.col_iters[static_cast<std::size_t>(j)] = it;
                if (h_active[j] && h_rel_res[j] <= tol) {
                    h_active[j] = 0;
                }
            }
            max_rel = std::max(max_rel, h_rel_res[j]);
            if (h_active[j]) any_active = true;
        }
        res.rel_residual = max_rel;
        if (!any_active) break;

        apply_precond_batched(d_R.get(), d_Z.get());
        detail::kernel_col_dots_f64<<<col_grd, 256, 0, stream>>>(
            d_R.get(), d_Z.get(), n, num_rhs, d_dots.get());
        HSK_CUDA_CHECK(cudaGetLastError());
        HSK_CUDA_CHECK(cudaMemcpyAsync(h_rz_new.data(), d_dots.get(),
                                       sizeof(double) * num_rhs, cudaMemcpyDeviceToHost, stream));
        HSK_CUDA_CHECK(cudaStreamSynchronize(stream));

        for (int j = 0; j < num_rhs; ++j) {
            if (h_active[j]) {
                h_beta[j] = h_rz_new[j] / h_rz_old[j];
                h_rz_old[j] = h_rz_new[j];
            } else {
                h_beta[j] = 0.0;
            }
        }
        HSK_CUDA_CHECK(cudaMemcpyAsync(d_active.get(), h_active.data(),
                                       sizeof(int) * num_rhs, cudaMemcpyHostToDevice, stream));
        HSK_CUDA_CHECK(cudaMemcpyAsync(d_beta.get(), h_beta.data(),
                                       sizeof(double) * num_rhs, cudaMemcpyHostToDevice, stream));
        detail::kernel_batched_pcg_update_p_f64<<<vec_grd, 256, 0, stream>>>(
            n, num_rhs, d_active.get(), d_beta.get(), d_Z.get(), d_P.get());
        HSK_CUDA_CHECK(cudaGetLastError());
    }

    HSK_CUDA_CHECK(cudaStreamSynchronize(stream));
    res.col_rel_residual.assign(h_rel_res.begin(), h_rel_res.end());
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
