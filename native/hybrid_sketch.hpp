// hybrid_sketch.hpp : single-header, Eigen-based randomized low-rank engine
// =========================================================================
// Omega = CountSketch(n -> c) composed with SRHT(c -> l),  c ~ c_factor * l
//
//   * CountSketch : O(nnz(A))            (HMT-style structured test matrices, sec. 4.6)
//   * SRHT        : O(m c log c)
//   * Streaming   : linear sketches => turnstile updates, exact shard merging,
//                   and a portable binary format (below) usable as a SQL BLOB.
//
// Build: C++17, Eigen >= 3.3.  Optional: -fopenmp-simd (vectorized hot loops),
//        -fopenmp (parallel dense apply; do NOT use inside host processes that own
//        their thread pool, e.g. DuckDB; define EIGEN_DONT_PARALLELIZE there).
//
// Binary sketch format v1 (legacy, little-endian, no padding, 88-byte header):
//    off  0  u32  magic 0x314B5348 ("HSK1")      off 40  i64  l  (derived, validated)
//    off  4  u32  format version = 1             off 48  i64  s  (derived, validated)
//    off  8  i64  m                              off 56  f64  core_factor
//    off 16  i64  n                              off 64  f64  c_factor
//    off 24  i64  rank                           off 72  u64  seed
//    off 32  i64  oversample                     off 80  u64  checksum of payload
//    payload @88: Yt (l x m, column-major f64) then W (s x n, column-major f64)
//
// Binary sketch format v2 (unified, little-endian, no padding, 96-byte header):
//    off  0  u32  magic 0x324B5348 ("HSK2")      off 48  i64  s  (derived, validated)
//    off  4  u32  format version = 2             off 56  f64  core_factor
//    off  8  i64  m                              off 64  u64  sketch_param (c_factor f64 bits or i32[2] zeta)
//    off 16  i64  n                              off 72  u64  seed
//    off 24  i64  rank                           off 80  u64  flags (bits 0..1 family, bits 2..3 dtype=0 f64)
//    off 32  i64  oversample                     off 88  u64  checksum of payload
//    off 40  i64  l  (derived, validated)
//    payload @96: Yt (l x m, column-major f64) then W (s x n, column-major f64)
// Sketches are mergeable iff family and all sketch parameters match.
// The random test matrices come from SplitMix64 only (no <random> distributions), so
// sketches are bit-for-bit reproducible across compilers/OSes; merged sums differ only
// by floating-point rounding order.
//
// Thread-safety: const methods are thread-safe; update*/merge*/set_state are not.
#pragma once

#include <Eigen/Dense>
#include <Eigen/Sparse>

#include "thread_pool.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559,
              "hsk requires IEEE-754 binary64 doubles");
#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__)
static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__,
              "hsk binary format is little-endian; big-endian hosts are unsupported");
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#define HSK_RESTRICT __restrict
#define HSK_SIMD
#if defined(_M_IX86) || defined(_M_X64)
#include <xmmintrin.h>
#define HSK_PREFETCH_W(p) _mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_T0)
#else
#define HSK_PREFETCH_W(p) ((void)0)
#endif
#else
#define HSK_RESTRICT __restrict__
#define HSK_PREFETCH_W(p) __builtin_prefetch((p), 1, 3)
#if defined(_OPENMP) || defined(HSK_OMP_SIMD)
#define HSK_PRAGMA_(x) _Pragma(#x)
#define HSK_SIMD HSK_PRAGMA_(omp simd)
#else
#define HSK_SIMD
#endif
#endif

namespace hsk {

using Eigen::Index;
using Eigen::MatrixXd;
using Eigen::VectorXd;
using SpMat = Eigen::SparseMatrix<double>;  // column-major (CSC)

struct SvdResult {
  MatrixXd U;  // m x k, orthonormal columns (or 0 x 0 when compute_u == false)
  VectorXd S;  // k singular values, descending
  MatrixXd V;  // n x k, orthonormal columns        A ~= U * diag(S) * V^T
};

struct SketchDiagnostics {
  double residual_frob = 0.0;    // ||(Psi Q) X - W||_F (explicit residual)
  double cond_psi_q = 1.0;       // sigma_max(Psi Q) / sigma_min(Psi Q), inf if rank-deficient
  double effective_rcond = 0.0;  // applied cutoff ratio (default eps * max(s, l))
  Index effective_rank = 0;      // count(sigma_i(Psi Q) > effective_rcond * sigma_max)
};

enum class TestMatrixKind { Gaussian, Rademacher, HybridSketch };
enum class SolverMethod { Krylov, Subspace };
enum class SketchFamily : std::uint8_t { CountSketchSRHT = 0, PureSparseStack = 1 };

struct BlockKrylovOptions {
  Index rank = 20;
  Index oversample = 10;
  int power_iters = 2;  // q >= 1 Krylov/subspace steps
  SolverMethod method = SolverMethod::Krylov;
  TestMatrixKind test_matrix = TestMatrixKind::Gaussian;
  double c_factor = 8.0;  // used only when test_matrix == HybridSketch
  std::uint64_t seed = 42;
  bool compute_u = true;
};

// ============================================================================
// Pure helpers (no Eigen): RNG, checksum, blob header, blob merge.
// ---- BEGIN PURE HELPERS ----
// ============================================================================
namespace detail {

constexpr std::int64_t kMaxDim = 2147483647LL;          // m, n, rank, oversample limit
constexpr std::uint32_t kMagic = 0x314B5348u;           // bytes 'H','S','K','1'
constexpr std::uint32_t kFormatVersion = 1;
constexpr std::size_t kHeaderBytes = 88;
constexpr std::size_t kChecksumOffset = 80;

constexpr std::uint32_t kMagicV2 = 0x324B5348u;         // bytes 'H','S','K','2'
constexpr std::uint32_t kFormatVersionV2 = 2;
constexpr std::size_t kHeaderBytesV2 = 96;
constexpr std::size_t kChecksumOffsetV2 = 88;
constexpr std::uint64_t kPsiSeedSalt = 0xA5A5A5A5DEADBEEFULL;

inline std::uint64_t splitmix64(std::uint64_t x) {      // stateless mixer: mix(x + golden)
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

// Salts for probes that must not repeat the caller's test matrix (same values in engine.py).
constexpr std::uint64_t kCertificateSalt = 0xC3A5C85C97CB3127ULL;
constexpr std::uint64_t kSpectralSalt = 0x9AE16A3B2F90404FULL;

// A seed whose stream is unrelated to the one `seed` gives. XOR alone is not enough: the per-column
// salts are XORs of the same constants, so they can cancel.
inline std::uint64_t mix_seed(std::uint64_t seed, std::uint64_t salt = 0) {
  return splitmix64(seed ^ salt);
}

// Stateless counter-based Box-Muller Gaussian generator (matches CUDA kernel_fill_gaussian_f64).
inline void fill_gaussian_splitmix64(double* dst, std::size_t count, std::uint64_t seed) {
  constexpr std::uint64_t kGolden = 0x9E3779B97F4A7C15ULL;
  constexpr double kInv2Pow53 = 1.0 / 9007199254740992.0;  // 0x1.0p-53
  constexpr double kTwoPi = 6.283185307179586476925286766559;
  const std::size_t pairs = (count + 1) / 2;
  for (std::size_t i = 0; i < pairs; ++i) {
    const std::uint64_t s0 = splitmix64(seed ^ (static_cast<std::uint64_t>(2 * i) * kGolden));
    const std::uint64_t s1 = splitmix64(seed ^ (static_cast<std::uint64_t>(2 * i + 1) * kGolden));
    const double u1 = std::max(1e-300, static_cast<double>(s0 >> 11) * kInv2Pow53);
    const double u2 = static_cast<double>(s1 >> 11) * kInv2Pow53;
    const double r = std::sqrt(-2.0 * std::log(u1));
    const double theta = kTwoPi * u2;
    dst[2 * i] = r * std::cos(theta);
    if (2 * i + 1 < count) {
      dst[2 * i + 1] = r * std::sin(theta);
    }
  }
}

// Stateless counter-based Rademacher (+-scale) generator.
inline void fill_rademacher_splitmix64(double* dst, std::size_t count, std::uint64_t seed,
                                       double scale = 1.0) {
  constexpr std::uint64_t kGolden = 0x9E3779B97F4A7C15ULL;
  for (std::size_t i = 0; i < count; ++i) {
    const std::uint64_t s = splitmix64(seed ^ (static_cast<std::uint64_t>(i) * kGolden));
    dst[i] = (s & 1ULL) ? -scale : scale;
  }
}

// Deterministic stream (standard SplitMix64). Platform-independent, unlike <random> distributions.
class SplitMix64 {
 public:
  explicit SplitMix64(std::uint64_t seed) : s_(seed) {}
  std::uint64_t next() {
    const std::uint64_t out = splitmix64(s_);
    s_ += 0x9E3779B97F4A7C15ULL;
    return out;
  }
  // Uniform in [0, bound), bound >= 1. Rejection sampling => exactly uniform and portable.
  std::uint64_t bounded(std::uint64_t bound) {
    const std::uint64_t threshold = (0 - bound) % bound;   // 2^64 mod bound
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

inline int parity32(std::uint32_t x) {
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_parity(x);
#else
  x ^= x >> 16; x ^= x >> 8; x ^= x >> 4; x ^= x >> 2; x ^= x >> 1;
  return static_cast<int>(x & 1u);
#endif
}

template <class T>
inline T load_pod(const std::uint8_t* p, std::size_t off) {
  T v;
  std::memcpy(&v, p + off, sizeof(T));
  return v;
}
template <class T>
inline void store_pod(std::uint8_t* p, std::size_t off, T v) {
  std::memcpy(p + off, &v, sizeof(T));
}

inline std::uint64_t rotl64(std::uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }

// Fast order-dependent 64-bit checksum over 8-byte words (~5 GB/s). Detects corruption and
// truncation; it is NOT cryptographic.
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
  std::int64_t m = 0, n = 0, rank = 0, oversample = 0, l = 0, s = 0;
  double core_factor = 0.0, c_factor = 0.0;
  std::uint64_t seed = 0, checksum = 0;
};

struct BlobHeaderV2 {
  std::uint32_t format_version = kFormatVersionV2;  // 1 if read from HSK1, 2 if HSK2
  std::int64_t m = 0, n = 0, rank = 0, oversample = 0, l = 0, s = 0;
  double core_factor = 0.0;
  double c_factor = 8.0;            // valid when family == CountSketchSRHT
  std::int32_t zeta_omega = 0;      // valid when family == PureSparseStack
  std::int32_t zeta_psi = 0;        // valid when family == PureSparseStack
  std::uint64_t sketch_param = 0;   // raw off 64 (bit-packed c_factor or (zeta_omega, zeta_psi))
  std::uint64_t seed = 0;
  std::uint64_t flags = 0;          // bits 0..1 = SketchFamily, bits 2..3 = dtype (0 = f64)
  SketchFamily family = SketchFamily::CountSketchSRHT;
  std::uint64_t checksum = 0;

  std::size_t header_bytes() const {
    return (format_version == kFormatVersion) ? kHeaderBytes : kHeaderBytesV2;
  }
};

struct Dims {
  std::int64_t l, s;
};

inline std::uint64_t pack_double_u64(double v) {
  std::uint64_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return bits;
}

inline double unpack_u64_double(std::uint64_t bits) {
  double v = 0.0;
  std::memcpy(&v, &bits, sizeof(v));
  return v;
}

inline std::uint64_t pack_sparse_stack_param(std::int32_t zeta_omega, std::int32_t zeta_psi) {
  return static_cast<std::uint64_t>(static_cast<std::uint32_t>(zeta_omega)) |
         (static_cast<std::uint64_t>(static_cast<std::uint32_t>(zeta_psi)) << 32);
}

inline void unpack_sparse_stack_param(std::uint64_t param,
                                      std::int32_t& zeta_omega, std::int32_t& zeta_psi) {
  zeta_omega = static_cast<std::int32_t>(static_cast<std::uint32_t>(param & 0xFFFFFFFFULL));
  zeta_psi = static_cast<std::int32_t>(static_cast<std::uint32_t>(param >> 32));
}

inline bool valid_sparse_stack_zeta(std::int32_t zeta) {
  return zeta == 4 || zeta == 6;
}

inline Dims make_dims_common(std::int64_t m, std::int64_t n, std::int64_t rank,
                             std::int64_t oversample, double core_factor) {
  if (m < 1 || n < 1 || m > kMaxDim || n > kMaxDim)
    throw std::invalid_argument("m and n must be in [1, 2147483647]");
  if (rank < 1 || rank > kMaxDim) throw std::invalid_argument("rank must be in [1, 2147483647]");
  if (oversample < 0 || oversample > kMaxDim)
    throw std::invalid_argument("oversample must be in [0, 2147483647]");
  if (!(core_factor >= 1.0 && core_factor <= 16.0))
    throw std::invalid_argument("core_factor must be in [1, 16]");
  const std::int64_t l = std::min<std::int64_t>(rank + oversample, std::min(m, n));
  const double want = std::ceil(core_factor * static_cast<double>(l));
  const std::int64_t s =
      std::min<std::int64_t>(m, std::max<std::int64_t>(l, static_cast<std::int64_t>(want)));
  return Dims{l, s};
}

// Validates sketch parameters and derives (l, s). Throws std::invalid_argument.
inline Dims make_dims(std::int64_t m, std::int64_t n, std::int64_t rank, std::int64_t oversample,
                      double core_factor, double c_factor) {
  const Dims d = make_dims_common(m, n, rank, oversample, core_factor);
  if (!(c_factor >= 2.0 && c_factor <= 64.0))
    throw std::invalid_argument("c_factor must be in [2, 64]");
  return d;
}

inline Dims make_dims_sparse_stack(std::int64_t m, std::int64_t n, std::int64_t rank,
                                   std::int64_t oversample, double core_factor,
                                   std::int32_t zeta_omega, std::int32_t zeta_psi) {
  const Dims d = make_dims_common(m, n, rank, oversample, core_factor);
  if (!valid_sparse_stack_zeta(zeta_omega) || !valid_sparse_stack_zeta(zeta_psi))
    throw std::invalid_argument("PureSparseStack zeta_omega and zeta_psi must be 4 or 6");
  if (d.l < zeta_omega || d.s < zeta_psi)
    throw std::invalid_argument("PureSparseStack requires l >= zeta_omega and s >= zeta_psi");
  return d;
}

inline std::size_t checked_mul(std::size_t a, std::size_t b) {
  if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a)
    throw std::overflow_error("hsk: size overflow");
  return a * b;
}
inline std::size_t checked_add(std::size_t a, std::size_t b) {
  if (b > std::numeric_limits<std::size_t>::max() - a) throw std::overflow_error("hsk: size overflow");
  return a + b;
}
inline std::size_t payload_doubles(const BlobHeader& h) {   // l*m + s*n
  return checked_add(checked_mul(static_cast<std::size_t>(h.l), static_cast<std::size_t>(h.m)),
                     checked_mul(static_cast<std::size_t>(h.s), static_cast<std::size_t>(h.n)));
}
inline std::size_t payload_doubles(const BlobHeaderV2& h) {
  return checked_add(checked_mul(static_cast<std::size_t>(h.l), static_cast<std::size_t>(h.m)),
                     checked_mul(static_cast<std::size_t>(h.s), static_cast<std::size_t>(h.n)));
}
inline std::size_t blob_bytes(const BlobHeader& h) {
  return checked_add(kHeaderBytes, checked_mul(payload_doubles(h), 8));
}
inline std::size_t blob_bytes_v2(const BlobHeaderV2& h) {
  return checked_add(kHeaderBytesV2, checked_mul(payload_doubles(h), 8));
}

inline void write_header(std::uint8_t* dst, const BlobHeader& h) {
  store_pod<std::uint32_t>(dst, 0, kMagic);
  store_pod<std::uint32_t>(dst, 4, kFormatVersion);
  store_pod<std::int64_t>(dst, 8, h.m);
  store_pod<std::int64_t>(dst, 16, h.n);
  store_pod<std::int64_t>(dst, 24, h.rank);
  store_pod<std::int64_t>(dst, 32, h.oversample);
  store_pod<std::int64_t>(dst, 40, h.l);
  store_pod<std::int64_t>(dst, 48, h.s);
  store_pod<double>(dst, 56, h.core_factor);
  store_pod<double>(dst, 64, h.c_factor);
  store_pod<std::uint64_t>(dst, 72, h.seed);
  store_pod<std::uint64_t>(dst, kChecksumOffset, h.checksum);
}

inline void write_header_v2(std::uint8_t* dst, const BlobHeaderV2& h) {
  const std::uint64_t sketch_param =
      (h.family == SketchFamily::CountSketchSRHT)
          ? pack_double_u64(h.c_factor)
          : pack_sparse_stack_param(h.zeta_omega, h.zeta_psi);
  const std::uint64_t flags = static_cast<std::uint64_t>(static_cast<std::uint8_t>(h.family)) & 0x3ULL;
  store_pod<std::uint32_t>(dst, 0, kMagicV2);
  store_pod<std::uint32_t>(dst, 4, kFormatVersionV2);
  store_pod<std::int64_t>(dst, 8, h.m);
  store_pod<std::int64_t>(dst, 16, h.n);
  store_pod<std::int64_t>(dst, 24, h.rank);
  store_pod<std::int64_t>(dst, 32, h.oversample);
  store_pod<std::int64_t>(dst, 40, h.l);
  store_pod<std::int64_t>(dst, 48, h.s);
  store_pod<double>(dst, 56, h.core_factor);
  store_pod<std::uint64_t>(dst, 64, sketch_param);
  store_pod<std::uint64_t>(dst, 72, h.seed);
  store_pod<std::uint64_t>(dst, 80, flags);
  store_pod<std::uint64_t>(dst, kChecksumOffsetV2, h.checksum);
}

// Parses + validates HSK1 structure and exact length. Does NOT verify the payload checksum.
inline BlobHeader read_header(const std::uint8_t* buf, std::size_t size) {
  if (buf == nullptr || size < kHeaderBytes) throw std::invalid_argument("hsk blob: truncated header");
  if (load_pod<std::uint32_t>(buf, 0) != kMagic)
    throw std::invalid_argument("hsk blob: bad magic (not an hsk sketch)");
  if (load_pod<std::uint32_t>(buf, 4) != kFormatVersion)
    throw std::invalid_argument("hsk blob: unsupported format version");
  BlobHeader h;
  h.m = load_pod<std::int64_t>(buf, 8);
  h.n = load_pod<std::int64_t>(buf, 16);
  h.rank = load_pod<std::int64_t>(buf, 24);
  h.oversample = load_pod<std::int64_t>(buf, 32);
  h.l = load_pod<std::int64_t>(buf, 40);
  h.s = load_pod<std::int64_t>(buf, 48);
  h.core_factor = load_pod<double>(buf, 56);
  h.c_factor = load_pod<double>(buf, 64);
  h.seed = load_pod<std::uint64_t>(buf, 72);
  h.checksum = load_pod<std::uint64_t>(buf, kChecksumOffset);
  const Dims d = make_dims(h.m, h.n, h.rank, h.oversample, h.core_factor, h.c_factor);
  if (d.l != h.l || d.s != h.s) throw std::invalid_argument("hsk blob: inconsistent dimensions");
  if (blob_bytes(h) != size) throw std::invalid_argument("hsk blob: size does not match header");
  return h;
}

// Parses + validates 96-byte HSK2 structure and exact length. Does NOT verify the payload checksum.
inline BlobHeaderV2 read_header_v2(const std::uint8_t* buf, std::size_t size) {
  if (buf == nullptr || size < kHeaderBytesV2) throw std::invalid_argument("hsk blob: truncated header");
  if (load_pod<std::uint32_t>(buf, 0) != kMagicV2)
    throw std::invalid_argument("hsk blob: bad magic (not an HSK2 sketch)");
  if (load_pod<std::uint32_t>(buf, 4) != kFormatVersionV2)
    throw std::invalid_argument("hsk blob: unsupported HSK2 format version");
  BlobHeaderV2 h;
  h.format_version = kFormatVersionV2;
  h.m = load_pod<std::int64_t>(buf, 8);
  h.n = load_pod<std::int64_t>(buf, 16);
  h.rank = load_pod<std::int64_t>(buf, 24);
  h.oversample = load_pod<std::int64_t>(buf, 32);
  h.l = load_pod<std::int64_t>(buf, 40);
  h.s = load_pod<std::int64_t>(buf, 48);
  h.core_factor = load_pod<double>(buf, 56);
  h.sketch_param = load_pod<std::uint64_t>(buf, 64);
  h.seed = load_pod<std::uint64_t>(buf, 72);
  h.flags = load_pod<std::uint64_t>(buf, 80);
  h.checksum = load_pod<std::uint64_t>(buf, kChecksumOffsetV2);

  if ((h.flags >> 4) != 0ULL)
    throw std::invalid_argument("hsk blob: unsupported reserved flags in HSK2 header");
  const std::uint64_t dtype_bits = (h.flags >> 2) & 0x3ULL;
  if (dtype_bits != 0ULL)
    throw std::invalid_argument("hsk blob: unsupported payload dtype in HSK2 header (only f64 supported)");
  const std::uint64_t fam_bits = h.flags & 0x3ULL;
  Dims d{};
  if (fam_bits == static_cast<std::uint64_t>(SketchFamily::CountSketchSRHT)) {
    h.family = SketchFamily::CountSketchSRHT;
    h.c_factor = unpack_u64_double(h.sketch_param);
    h.zeta_omega = 0;
    h.zeta_psi = 0;
    d = make_dims(h.m, h.n, h.rank, h.oversample, h.core_factor, h.c_factor);
  } else if (fam_bits == static_cast<std::uint64_t>(SketchFamily::PureSparseStack)) {
    h.family = SketchFamily::PureSparseStack;
    h.c_factor = 0.0;
    unpack_sparse_stack_param(h.sketch_param, h.zeta_omega, h.zeta_psi);
    d = make_dims_sparse_stack(h.m, h.n, h.rank, h.oversample, h.core_factor,
                               h.zeta_omega, h.zeta_psi);
  } else {
    throw std::invalid_argument("hsk blob: unknown sketch family in HSK2 header");
  }
  if (d.l != h.l || d.s != h.s) throw std::invalid_argument("hsk blob: inconsistent dimensions");
  if (blob_bytes_v2(h) != size) throw std::invalid_argument("hsk blob: size does not match header");
  return h;
}

inline BlobHeaderV2 upgrade_header_v1(const BlobHeader& h1) {
  BlobHeaderV2 h;
  h.format_version = kFormatVersion;
  h.m = h1.m; h.n = h1.n; h.rank = h1.rank; h.oversample = h1.oversample;
  h.l = h1.l; h.s = h1.s;
  h.core_factor = h1.core_factor;
  h.c_factor = h1.c_factor;
  h.zeta_omega = 0;
  h.zeta_psi = 0;
  h.sketch_param = pack_double_u64(h1.c_factor);
  h.seed = h1.seed;
  h.flags = 0ULL;
  h.family = SketchFamily::CountSketchSRHT;
  h.checksum = h1.checksum;
  return h;
}

// Auto-detects both 88-byte HSK1 (read-only backward compatibility) and 96-byte HSK2.
inline BlobHeaderV2 read_header_any(const std::uint8_t* buf, std::size_t size) {
  if (buf == nullptr || size < 4) throw std::invalid_argument("hsk blob: truncated header");
  const std::uint32_t magic = load_pod<std::uint32_t>(buf, 0);
  if (magic == kMagic) return upgrade_header_v1(read_header(buf, size));
  if (magic == kMagicV2) return read_header_v2(buf, size);
  throw std::invalid_argument("hsk blob: bad magic (not an hsk sketch)");
}

// Name of the first differing parameter, or nullptr if the sketches are mergeable.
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

inline const char* first_param_mismatch(const BlobHeaderV2& a, const BlobHeaderV2& b) {
  if (a.family != b.family) return "family";
  if (a.m != b.m) return "m";
  if (a.n != b.n) return "n";
  if (a.rank != b.rank) return "rank";
  if (a.oversample != b.oversample) return "oversample";
  if (a.core_factor != b.core_factor) return "core_factor";
  if (a.family == SketchFamily::CountSketchSRHT) {
    if (a.c_factor != b.c_factor) return "c_factor";
  } else {
    if (a.zeta_omega != b.zeta_omega) return "zeta_omega";
    if (a.zeta_psi != b.zeta_psi) return "zeta_psi";
  }
  if (a.seed != b.seed) return "seed";
  return nullptr;
}

inline std::uint64_t checksum_bytes(const std::uint8_t* payload, std::size_t ndoubles) {
  Checksum cs;
  cs.bytes(payload, ndoubles);
  return cs.digest();
}

// O12: Single-pass fused payload copy + rolling checksum (byte-identical to Checksum::doubles).
inline void copy_and_checksum_doubles(std::uint8_t* HSK_RESTRICT dst,
                                      const double* HSK_RESTRICT src,
                                      std::size_t count, Checksum& cs) {
  for (std::size_t i = 0; i < count; ++i) {
    std::uint64_t w;
    std::memcpy(&w, src + i, sizeof(w));
    std::memcpy(dst + i * 8, &w, sizeof(w));
    cs.word(w);
  }
}

// Single-pass fused byte-buffer copy into doubles + rolling checksum.
inline void copy_from_bytes_and_checksum(double* HSK_RESTRICT dst,
                                         const std::uint8_t* HSK_RESTRICT src,
                                         std::size_t count, Checksum& cs) {
  for (std::size_t i = 0; i < count; ++i) {
    std::uint64_t w;
    std::memcpy(&w, src + i * 8, sizeof(w));
    std::memcpy(dst + i, &w, sizeof(w));
    cs.word(w);
  }
}

// dst[i] += src[i] for `count` doubles stored (possibly unaligned) in a byte buffer.
inline void add_from_bytes(double* HSK_RESTRICT dst, const std::uint8_t* src, std::size_t count) {
  constexpr std::size_t kBlock = 256;
  double tmp[kBlock];
  for (std::size_t i = 0; i < count; i += kBlock) {
    const std::size_t c = std::min(kBlock, count - i);
    std::memcpy(tmp, src + i * 8, c * 8);
    for (std::size_t k = 0; k < c; ++k) dst[i + k] += tmp[k];
  }
}

// Whether `count` doubles in a (possibly unaligned) byte buffer are finite, alone or added to `dst`.
inline bool finite_from_bytes(const std::uint8_t* src, std::size_t count, const double* dst = nullptr) {
  for (std::size_t i = 0; i < count; ++i) {
    const double v = load_pod<double>(src, i * 8);
    if (!std::isfinite(dst != nullptr ? dst[i] + v : v)) return false;
  }
  return true;
}

// po = pa + pb in one pass. Verifies both input checksums and that the sum is finite; returns its checksum.
inline std::uint64_t merge_payloads(const std::uint8_t* pa, std::uint64_t sum_a,
                                    const std::uint8_t* pb, std::uint64_t sum_b,
                                    std::uint8_t* po, std::size_t total) {
  Checksum ca, cb, co;
  constexpr std::size_t kBlock = 256;
  double ta[kBlock], tb[kBlock];
  bool finite = true;
  for (std::size_t i = 0; i < total; i += kBlock) {
    const std::size_t c = std::min(kBlock, total - i);
    std::memcpy(ta, pa + i * 8, c * 8);
    std::memcpy(tb, pb + i * 8, c * 8);
    ca.doubles(ta, c);
    cb.doubles(tb, c);
    for (std::size_t k = 0; k < c; ++k) {
      ta[k] += tb[k];
      finite = finite && std::isfinite(ta[k]);
    }
    co.doubles(ta, c);
    std::memcpy(po + i * 8, ta, c * 8);
  }
  if (ca.digest() != sum_a) throw std::runtime_error("hsk blob: first sketch is corrupt (checksum)");
  if (cb.digest() != sum_b) throw std::runtime_error("hsk blob: second sketch is corrupt (checksum)");
  if (!finite) throw std::invalid_argument("hsk merge: the merged sketch would not be finite");
  return co.digest();
}

// out = a + b (HSK1), single fused pass: verifies both input checksums and computes the output's.
// `out` must have exactly nout == na bytes and must not alias a or b.
inline void merge_blobs(const std::uint8_t* a, std::size_t na, const std::uint8_t* b, std::size_t nb,
                        std::uint8_t* out, std::size_t nout) {
  const BlobHeader ha = read_header(a, na);
  const BlobHeader hb = read_header(b, nb);
  if (const char* bad = first_param_mismatch(ha, hb))
    throw std::invalid_argument(std::string("incompatible sketches: parameter '") + bad + "' differs");
  if (out == nullptr || nout != na) throw std::invalid_argument("hsk merge: bad output buffer size");

  BlobHeader hout = ha;
  hout.checksum = merge_payloads(a + kHeaderBytes, ha.checksum, b + kHeaderBytes, hb.checksum,
                                 out + kHeaderBytes, payload_doubles(ha));
  write_header(out, hout);
}

// out = a + b for HSK1+HSK1 or HSK2+HSK2. Rejects cross-family or cross-version merges.
inline void merge_blobs_any(const std::uint8_t* a, std::size_t na,
                            const std::uint8_t* b, std::size_t nb,
                            std::uint8_t* out, std::size_t nout) {
  const BlobHeaderV2 ha = read_header_any(a, na);
  const BlobHeaderV2 hb = read_header_any(b, nb);
  if (const char* bad = first_param_mismatch(ha, hb))
    throw std::invalid_argument(std::string("incompatible sketches: parameter '") + bad + "' differs");
  if (ha.format_version != hb.format_version)
    throw std::invalid_argument("incompatible sketches: blob format versions differ (HSK1 vs HSK2)");
  if (ha.format_version == kFormatVersion) {
    merge_blobs(a, na, b, nb, out, nout);
    return;
  }
  if (out == nullptr || nout != na) throw std::invalid_argument("hsk merge: bad output buffer size");

  BlobHeaderV2 hout = ha;
  hout.checksum = merge_payloads(a + kHeaderBytesV2, ha.checksum, b + kHeaderBytesV2, hb.checksum,
                                 out + kHeaderBytesV2, payload_doubles(ha));
  write_header_v2(out, hout);
}

}  // namespace detail
// ---- END PURE HELPERS ----

namespace detail {

// Entries in [1 / kSafeScale, kSafeScale] can be squared twice and summed without overflow or underflow.
constexpr double kSafeScale = 1606938044258990275541962092341162602522202993782792835301376.0;  // 2^200

// A power of two near `peak` when squares of such values are unsafe, else 1. Dividing by it is exact.
inline double safe_pow2_scale(double peak) {
  if (peak == 0.0 || !std::isfinite(peak) || (peak >= 1.0 / kSafeScale && peak <= kSafeScale)) return 1.0;
  return std::ldexp(1.0, std::ilogb(peak));
}

template <class Derived>
double peak_abs(const Eigen::MatrixBase<Derived>& M) {
  return M.size() > 0 ? static_cast<double>(M.cwiseAbs().maxCoeff()) : 0.0;
}

// Dispatch small SVDs (min(rows, cols) <= 48) to JacobiSVD; larger to BDCSVD.
inline void compute_thin_svd(const MatrixXd& M, VectorXd& S_out, MatrixXd& U_out, MatrixXd& V_out) {
  if (std::min(M.rows(), M.cols()) <= 48) {
    Eigen::JacobiSVD<MatrixXd> svd(M, Eigen::ComputeThinU | Eigen::ComputeThinV);
    S_out = svd.singularValues();
    U_out = svd.matrixU();
    V_out = svd.matrixV();
  } else {
    Eigen::BDCSVD<MatrixXd> svd(M, Eigen::ComputeThinU | Eigen::ComputeThinV);
    S_out = svd.singularValues();
    U_out = svd.matrixU();
    V_out = svd.matrixV();
  }
}

// Condition-guarded CholQR2 in-place on tall-skinny Q (m >= 2*l, l >= 2).
// Returns false on ill-conditioned, overflowed, or tiny inputs; caller MUST retry HouseholderQR
// on an unmutated copy of the input matrix.
inline bool cholqr2_inplace(MatrixXd& Q, MatrixXd* R_out = nullptr) {
  const Index m = Q.rows(), l = Q.cols();
  if (m < 2 * l || l < 2) return false;
  if (!Q.allFinite()) return false;

  auto run_chol_step = [&](MatrixXd& R_step) -> bool {
    MatrixXd G(l, l);
    G.noalias() = Q.transpose() * Q;
    Eigen::LLT<MatrixXd> llt(G);
    if (llt.info() != Eigen::Success) return false;
    R_step = llt.matrixU();
    double min_d = R_step(0, 0), max_d = R_step(0, 0);
    if (!std::isfinite(min_d)) return false;
    for (Index j = 1; j < l; ++j) {
      const double d = R_step(j, j);
      if (!std::isfinite(d)) return false;
      if (d < min_d) min_d = d;
      if (d > max_d) max_d = d;
    }
    if (!std::isfinite(min_d) || !std::isfinite(max_d) ||
        !(max_d > 0.0) || !(min_d > 1e-6 * max_d)) {
      return false;
    }
    R_step.triangularView<Eigen::Upper>().solveInPlace<Eigen::OnTheRight>(Q);
    return Q.allFinite();
  };

  MatrixXd R1, R2;
  if (!run_chol_step(R1)) return false;
  if (!run_chol_step(R2)) return false;

  if (R_out != nullptr) {
    R_out->resize(l, l);
    R_out->noalias() = R2.triangularView<Eigen::Upper>() * R1;
    if (!R_out->allFinite()) return false;
  }
  return true;
}

inline MatrixXd orth_householder(const MatrixXd& M) {
  Eigen::HouseholderQR<MatrixXd> qr(M);
  return qr.householderQ() * MatrixXd::Identity(M.rows(), M.cols());
}

// Thin orthonormal basis of range(M): CholQR2 when well-conditioned, else HouseholderQR on unmutated copy.
inline MatrixXd orth(const MatrixXd& M) {
  const double scale = safe_pow2_scale(peak_abs(M));  // the basis does not depend on it, the norms below do
  if (scale != 1.0) return orth(M / scale);
  if (M.rows() >= 2 * M.cols() && M.cols() >= 2) {
    MatrixXd Q = M;
    if (cholqr2_inplace(Q)) return Q;
  }
  return orth_householder(M);
}

// Given Q (m x l, orthonormal) and Bt = B^T = A^T Q (n x l):  A ~= Q B.
// Tall-skinny SVD of Bt via CholQR2 (or HouseholderQR fallback), then cheap l x l SVD + Uext(n, k).
template <class Derived>
inline SvdResult svd_from_Bt(const MatrixXd& Q, const Eigen::MatrixBase<Derived>& Bt, Index k) {
  const Index n = Bt.rows(), l = Bt.cols();
  k = std::min<Index>(k, l);
  const double scale = safe_pow2_scale(peak_abs(Bt));
  if (scale != 1.0) {
    SvdResult r = svd_from_Bt(Q, MatrixXd(Bt / scale), k);
    r.S *= scale;
    return r;
  }
  if (n >= 2 * l && l >= 2) {
    MatrixXd Qb = Bt;
    MatrixXd Rb(l, l);
    if (cholqr2_inplace(Qb, &Rb)) {
      VectorXd sv;
      MatrixXd u_r, v_r;
      compute_thin_svd(Rb, sv, u_r, v_r);
      SvdResult r;
      r.S = sv.head(k);
      r.V.noalias() = Qb * u_r.leftCols(k);
      r.U.noalias() = Q * v_r.leftCols(k);
      return r;
    }
  }
  Eigen::HouseholderQR<MatrixXd> qr(Bt);
  MatrixXd Rb = qr.matrixQR().topRows(l).triangularView<Eigen::Upper>();
  VectorXd sv;
  MatrixXd u_r, v_r;
  compute_thin_svd(Rb, sv, u_r, v_r);
  MatrixXd Uext = MatrixXd::Zero(n, k);
  Uext.topRows(l) = u_r.leftCols(k);
  SvdResult r;
  r.S = sv.head(k);
  r.V = qr.householderQ() * Uext;
  r.U.noalias() = Q * v_r.leftCols(k);
  return r;
}

}  // namespace detail

// ---------------------------------------------------------------------------
// HybridSketch : implicit n x l test matrix
//   Omega(j,t) = sigma(j) * d(b(j)) * (-1)^{popcount(b(j) & r_t)} / sqrt(l)
// b(j): hashed bucket (CountSketch), sigma(j): hashed sign, d: random signs,
// r_t: the l sampled Hadamard rows. If c >= n, CountSketch is skipped (b(j)=j, sigma=1).
//
// Hot path (streaming): add_scaled_row() is dst[0..l) += w * T[b][0..l) where T is a
// precomputed sign table (N x l, row-contiguous) => one unit-stride FMA stream. For very
// large l the table would not fit in cache and a branch-free integer parity kernel is used.
// ---------------------------------------------------------------------------
class HybridSketch {
 public:
  struct Loc {
    std::uint32_t bucket;
    double sigma;
  };

  HybridSketch(Index n, Index l, double c_factor = 8.0, std::uint64_t seed = 1) : n_(n), l_(l) {
    if (n < 1 || l < 1) throw std::invalid_argument("HybridSketch: bad dims");
    detail::SplitMix64 rng(seed);
    hash_seed_ = rng.next();
    const std::size_t c = detail::next_pow2(
        static_cast<std::size_t>(std::ceil(c_factor * static_cast<double>(l))));
    use_cs_ = static_cast<Index>(c) < n;
    N_ = use_cs_ ? c : detail::next_pow2(static_cast<std::size_t>(n));
    if (static_cast<std::size_t>(l) > N_) throw std::invalid_argument("HybridSketch: l > N");
    if (N_ > (static_cast<std::size_t>(1) << 32)) throw std::invalid_argument("HybridSketch: transform size too large");
    scale_ = 1.0 / std::sqrt(static_cast<double>(l));

    d_.resize(N_);
    for (std::size_t i = 0; i < N_; ++i) d_[i] = (rng.next() & 1u) ? -1.0 : 1.0;

    std::vector<std::uint32_t> perm(N_);               // partial Fisher-Yates (portable RNG)
    std::iota(perm.begin(), perm.end(), 0u);
    for (Index t = 0; t < l; ++t) {
      const std::size_t j = static_cast<std::size_t>(t) +
                            static_cast<std::size_t>(rng.bounded(N_ - static_cast<std::size_t>(t)));
      std::swap(perm[static_cast<std::size_t>(t)], perm[j]);
    }
    samples_.assign(perm.begin(), perm.begin() + l);
    std::sort(samples_.begin(), samples_.end());       // better gather locality
    samples64_.assign(samples_.begin(), samples_.end());

    if (N_ * static_cast<std::size_t>(l_) * sizeof(double) <= kSignTableMaxBytes) {
      tab_.resize(N_ * static_cast<std::size_t>(l_));
      for (std::size_t b = 0; b < N_; ++b) {
        double* row = tab_.data() + b * static_cast<std::size_t>(l_);
        const double base = d_[b] * scale_;
        for (Index t = 0; t < l_; ++t)
          row[t] = detail::parity32(static_cast<std::uint32_t>(b) & samples_[static_cast<std::size_t>(t)])
                       ? -base : base;
      }
    }
  }

  Index in_dim() const { return n_; }
  Index out_dim() const { return l_; }
  bool uses_countsketch() const { return use_cs_; }
  std::size_t transform_size() const { return N_; }
  bool uses_sign_table() const { return !tab_.empty(); }

  // Y = A * Omega   (A: m x n dense; pass an evaluated matrix or a cheap view)
  template <class Derived>
  MatrixXd apply(const Eigen::MatrixBase<Derived>& A) const {
    if (A.cols() != n_) throw std::invalid_argument("HybridSketch::apply: A.cols() != n");
    const Index m = A.rows();
    MatrixXd Y(m, l_);

    std::vector<std::uint32_t> bkt;
    std::vector<double> sg;
    if (use_cs_) {
      bkt.resize(static_cast<std::size_t>(n_));
      sg.resize(static_cast<std::size_t>(n_));
      for (Index j = 0; j < n_; ++j) {
        const std::uint64_t h = hash(j);
        bkt[static_cast<std::size_t>(j)] = bucket_from(h);
        sg[static_cast<std::size_t>(j)] = sign_from(h);
      }
    }

    const Index nchunks = (m + kChunk - 1) / kChunk;
    const int n_workers = static_cast<int>(std::min<Index>(get_num_threads(), std::max<Index>(1, nchunks)));
    detail::parallel_for(n_workers, [&](int tid) {
      MatrixXd Zc(kChunk, static_cast<Index>(N_));       // per-worker, L2-resident
      std::vector<double> buf(static_cast<std::size_t>(kSub) * N_);
      for (Index ch = static_cast<Index>(tid); ch < nchunks; ch += static_cast<Index>(n_workers)) {
        const Index r0 = ch * kChunk;
        const Index len = std::min<Index>(kChunk, m - r0);
        auto Zv = Zc.topRows(len);
        Zv.setZero();
        if (use_cs_) {                                    // CountSketch: unit-stride axpys
          for (Index j = 0; j < n_; ++j)
            Zv.col(bkt[static_cast<std::size_t>(j)]) +=
                sg[static_cast<std::size_t>(j)] * A.col(j).segment(r0, len);
        } else {
          Zv.leftCols(n_) = A.middleRows(r0, len);
        }
        srht_rows(Zc.data(), Zc.outerStride(), len, Y.data() + r0, Y.outerStride(), buf);
      }
    });
    return Y;
  }

  // Y = A * Omega for sparse A (CSC). Picks the cheaper of two exact algorithms:
  //   explicit : O(nnz * l)                      (no FWHT, tiny memory)
  //   fwht     : O(nnz + m * N * log2 N)         (CountSketch then SRHT)
  MatrixXd apply(const SpMat& A) const {
    if (A.cols() != n_) throw std::invalid_argument("HybridSketch::apply: A.cols() != n");
    const double nnz = static_cast<double>(A.nonZeros());
    const double cost_explicit = nnz * static_cast<double>(l_);
    const double cost_fwht =
        nnz + static_cast<double>(A.rows()) * static_cast<double>(N_) *
                  std::log2(static_cast<double>(N_));
    return (cost_explicit <= cost_fwht) ? apply_sparse_explicit(A) : apply_sparse_fwht(A);
  }

  // Bucket and sign of input coordinate j.
  Loc locate(Index j) const {
    if (!use_cs_) return Loc{static_cast<std::uint32_t>(j), 1.0};
    const std::uint64_t h = hash(j);
    return Loc{bucket_from(h), sign_from(h)};
  }

  // dst[0..l) += v * Omega(j, :)      O(l). The streaming hot path.
  void add_scaled_row(Index j, double v, double* HSK_RESTRICT dst) const {
    add_scaled_bucket(locate(j), v, dst);
  }

  void add_scaled_bucket(const Loc& loc, double v, double* HSK_RESTRICT dst) const {
    const double w = v * loc.sigma;
    const Index L = l_;
    if (!tab_.empty()) {
      // Row of precomputed (+-d*scale) values: a single unit-stride multiply-add stream.
      const double* HSK_RESTRICT row = tab_.data() + static_cast<std::size_t>(loc.bucket) * static_cast<std::size_t>(L);
      HSK_SIMD
      for (Index t = 0; t < L; ++t) dst[t] += w * row[t];
    } else {
      // Large-l fallback: branch-free parity in integer lanes, sign applied by flipping the
      // IEEE sign bit of w (x < 2^32 since bucket, sample < N <= 2^32).
      const double ws = w * d_[loc.bucket] * scale_;
      std::uint64_t wbits;
      std::memcpy(&wbits, &ws, sizeof(wbits));
      const std::uint64_t b64 = loc.bucket;
      const std::uint64_t* HSK_RESTRICT smp = samples64_.data();
      HSK_SIMD
      for (Index t = 0; t < L; ++t) {
        std::uint64_t x = b64 & smp[t];
        x ^= x >> 16; x ^= x >> 8; x ^= x >> 4; x ^= x >> 2; x ^= x >> 1;
        const std::uint64_t bits = wbits ^ ((x & 1ULL) << 63);
        double val;
        std::memcpy(&val, &bits, sizeof(val));
        dst[t] += val;
      }
    }
  }

  void row(Index j, double* out) const {
    std::fill(out, out + l_, 0.0);
    add_scaled_row(j, 1.0, out);
  }

  // Explicit n x l matrix (testing / small problems only).
  MatrixXd dense() const {
    MatrixXd O(n_, l_);
    VectorXd tmp(l_);
    for (Index j = 0; j < n_; ++j) {
      row(j, tmp.data());
      O.row(j) = tmp.transpose();
    }
    return O;
  }

  // Accumulates Yt_dst[:, 0..bm) += scale * (D_sub * Omega_cols[col_offset..col_offset+bn))^T
  // Yt_dst has shape (l_ x bm) with column stride yt_ld (>= l_).
  template <typename Scalar>
  void apply_subblock_right(const Scalar* data, Index bm, Index bn,
                            Index row_stride, Index col_stride,
                            Index col_offset, double scale,
                            double* Yt_dst, Index yt_ld) const {
    static_assert(std::is_same<Scalar, float>::value || std::is_same<Scalar, double>::value,
                  "apply_subblock_right requires float or double");
    if (bm <= 0 || bn <= 0 || scale == 0.0) return;
    if (col_offset < 0 || col_offset > n_ - bn)
      throw std::out_of_range("HybridSketch::apply_subblock_right: col_offset out of range");

    std::vector<Loc> locs(static_cast<std::size_t>(bn));
    for (Index c = 0; c < bn; ++c) {
      locs[static_cast<std::size_t>(c)] = locate(col_offset + c);
    }

    const double elems = static_cast<double>(bm) * static_cast<double>(bn);
    const double cost_explicit = elems * static_cast<double>(l_);
    const double cost_fwht =
        elems + static_cast<double>(bm) * static_cast<double>(N_) *
                    std::log2(static_cast<double>(N_));

    if (cost_explicit <= cost_fwht) {
      const int n_workers = (bm * bn >= 4096)
                                ? static_cast<int>(std::min<Index>(get_num_threads(), bm))
                                : 1;
      detail::parallel_for(n_workers, [&](int tid) {
        for (Index r = static_cast<Index>(tid); r < bm; r += static_cast<Index>(n_workers)) {
          double* HSK_RESTRICT ycol = Yt_dst + r * yt_ld;
          const Scalar* drow = data + r * row_stride;
          if (col_stride == 1) {
            for (Index c = 0; c < bn; ++c) {
              const double v = static_cast<double>(drow[c]) * scale;
              if (v != 0.0) add_scaled_bucket(locs[static_cast<std::size_t>(c)], v, ycol);
            }
          } else {
            for (Index c = 0; c < bn; ++c) {
              const double v = static_cast<double>(drow[c * col_stride]) * scale;
              if (v != 0.0) add_scaled_bucket(locs[static_cast<std::size_t>(c)], v, ycol);
            }
          }
        }
      });
      return;
    }

    const Index nchunks = (bm + kChunk - 1) / kChunk;
    const int n_workers = (bm * bn >= 4096)
                              ? static_cast<int>(std::min<Index>(get_num_threads(), nchunks))
                              : 1;
    detail::parallel_for(n_workers, [&](int tid) {
      MatrixXd Zc(kChunk, static_cast<Index>(N_));
      MatrixXd Ytmp(kChunk, l_);
      std::vector<double> buf(static_cast<std::size_t>(kSub) * N_);
      for (Index ch = static_cast<Index>(tid); ch < nchunks; ch += static_cast<Index>(n_workers)) {
        const Index r0 = ch * kChunk;
        const Index len = std::min<Index>(kChunk, bm - r0);
        Zc.topRows(len).setZero();
        if (row_stride == 1) {
          for (Index c = 0; c < bn; ++c) {
            const Loc loc = locs[static_cast<std::size_t>(c)];
            const double ws = scale * loc.sigma;
            double* HSK_RESTRICT zcol =
                Zc.data() + static_cast<Index>(loc.bucket) * Zc.outerStride();
            const Scalar* HSK_RESTRICT dcol = data + c * col_stride + r0;
            HSK_SIMD
            for (Index r = 0; r < len; ++r) {
              zcol[r] += ws * static_cast<double>(dcol[r]);
            }
          }
        } else if (col_stride == 1) {
          for (Index r = 0; r < len; ++r) {
            const Scalar* HSK_RESTRICT drow = data + (r0 + r) * row_stride;
            for (Index c = 0; c < bn; ++c) {
              const Loc loc = locs[static_cast<std::size_t>(c)];
              Zc(r, static_cast<Index>(loc.bucket)) +=
                  (scale * loc.sigma) * static_cast<double>(drow[c]);
            }
          }
        } else {
          for (Index r = 0; r < len; ++r) {
            const Scalar* drow = data + (r0 + r) * row_stride;
            for (Index c = 0; c < bn; ++c) {
              const Loc loc = locs[static_cast<std::size_t>(c)];
              Zc(r, static_cast<Index>(loc.bucket)) +=
                  (scale * loc.sigma) * static_cast<double>(drow[c * col_stride]);
            }
          }
        }
        srht_rows(Zc.data(), Zc.outerStride(), len, Ytmp.data(), Ytmp.outerStride(), buf);
        for (Index r = 0; r < len; ++r) {
          double* HSK_RESTRICT ycol = Yt_dst + (r0 + r) * yt_ld;
          for (Index t = 0; t < l_; ++t) {
            ycol[t] += Ytmp(r, t);
          }
        }
      }
    });
  }

  // Accumulates W_dst[:, 0..bn) += scale * (Psi_rows[row_offset..row_offset+bm) * D_sub)
  // Uses kColChunk = 256 column slabs with zero Dt transpose allocation.
  template <typename Scalar>
  void apply_subblock_left(const Scalar* data, Index bm, Index bn,
                           Index row_stride, Index col_stride,
                           Index row_offset, double scale,
                           double* W_dst, Index w_ld) const {
    static_assert(std::is_same<Scalar, float>::value || std::is_same<Scalar, double>::value,
                  "apply_subblock_left requires float or double");
    if (bm <= 0 || bn <= 0 || scale == 0.0) return;
    if (row_offset < 0 || row_offset > n_ - bm)
      throw std::out_of_range("HybridSketch::apply_subblock_left: row_offset out of range");

    std::vector<Loc> locs(static_cast<std::size_t>(bm));
    for (Index r = 0; r < bm; ++r) {
      locs[static_cast<std::size_t>(r)] = locate(row_offset + r);
    }

    const double elems = static_cast<double>(bm) * static_cast<double>(bn);
    const double cost_explicit = elems * static_cast<double>(l_);
    const double cost_fwht =
        elems + static_cast<double>(bn) * static_cast<double>(N_) *
                    std::log2(static_cast<double>(N_));

    const Index nslabs = (bn + kColChunk - 1) / kColChunk;
    if (cost_explicit <= cost_fwht) {
      const int n_workers = (bm * bn >= 4096)
                                ? static_cast<int>(std::min<Index>(get_num_threads(), nslabs))
                                : 1;
      detail::parallel_for(n_workers, [&](int tid) {
        for (Index sl = static_cast<Index>(tid); sl < nslabs; sl += static_cast<Index>(n_workers)) {
          const Index c0 = sl * kColChunk;
          const Index clen = std::min<Index>(kColChunk, bn - c0);
          if (row_stride == 1) {
            for (Index c = 0; c < clen; ++c) {
              double* HSK_RESTRICT wcol = W_dst + (c0 + c) * w_ld;
              const Scalar* HSK_RESTRICT dcol = data + (c0 + c) * col_stride;
              for (Index r = 0; r < bm; ++r) {
                const double v = static_cast<double>(dcol[r]) * scale;
                if (v != 0.0) add_scaled_bucket(locs[static_cast<std::size_t>(r)], v, wcol);
              }
            }
          } else {
            for (Index r = 0; r < bm; ++r) {
              const Loc loc = locs[static_cast<std::size_t>(r)];
              const Scalar* drow = data + r * row_stride + c0 * col_stride;
              if (col_stride == 1) {
                for (Index c = 0; c < clen; ++c) {
                  const double v = static_cast<double>(drow[c]) * scale;
                  if (v != 0.0) add_scaled_bucket(loc, v, W_dst + (c0 + c) * w_ld);
                }
              } else {
                for (Index c = 0; c < clen; ++c) {
                  const double v = static_cast<double>(drow[c * col_stride]) * scale;
                  if (v != 0.0) add_scaled_bucket(loc, v, W_dst + (c0 + c) * w_ld);
                }
              }
            }
          }
        }
      });
      return;
    }

    const int n_workers = (bm * bn >= 4096)
                              ? static_cast<int>(std::min<Index>(get_num_threads(), nslabs))
                              : 1;
    detail::parallel_for(n_workers, [&](int tid) {
      MatrixXd Zc(kColChunk, static_cast<Index>(N_));
      MatrixXd Wtmp(kColChunk, l_);
      std::vector<double> buf(static_cast<std::size_t>(kSub) * N_);
      for (Index sl = static_cast<Index>(tid); sl < nslabs; sl += static_cast<Index>(n_workers)) {
        const Index c0 = sl * kColChunk;
        const Index clen = std::min<Index>(kColChunk, bn - c0);
        Zc.topRows(clen).setZero();
        for (Index r = 0; r < bm; ++r) {
          const Loc loc = locs[static_cast<std::size_t>(r)];
          const double ws = scale * loc.sigma;
          double* HSK_RESTRICT zcol =
              Zc.data() + static_cast<Index>(loc.bucket) * Zc.outerStride();
          const Scalar* drow = data + r * row_stride + c0 * col_stride;
          if (col_stride == 1) {
            HSK_SIMD
            for (Index c = 0; c < clen; ++c) {
              zcol[c] += ws * static_cast<double>(drow[c]);
            }
          } else {
            for (Index c = 0; c < clen; ++c) {
              zcol[c] += ws * static_cast<double>(drow[c * col_stride]);
            }
          }
        }
        srht_rows(Zc.data(), Zc.outerStride(), clen, Wtmp.data(), Wtmp.outerStride(), buf);
        for (Index c = 0; c < clen; ++c) {
          double* HSK_RESTRICT wcol = W_dst + (c0 + c) * w_ld;
          for (Index t = 0; t < l_; ++t) {
            wcol[t] += Wtmp(c, t);
          }
        }
      }
    });
  }

  template <typename IT, typename ValT>
  MatrixXd apply_csr(Index m, const IT* indptr, const IT* indices, const ValT* data,
                     std::size_t nnz) const {
    const double dnnz = static_cast<double>(nnz);
    const double cost_explicit = dnnz * static_cast<double>(l_);
    const double cost_fwht =
        dnnz + static_cast<double>(m) * static_cast<double>(N_) *
                   std::log2(static_cast<double>(N_));
    if (cost_explicit <= cost_fwht) {
      MatrixXd Yt = MatrixXd::Zero(l_, m);
      const int n_workers = (nnz >= 4096 && m > 0)
                                ? static_cast<int>(std::min<Index>(get_num_threads(), m))
                                : 1;
      detail::parallel_for(n_workers, [&](int tid) {
        for (Index i = static_cast<Index>(tid); i < m; i += static_cast<Index>(n_workers)) {
          double* HSK_RESTRICT ycol = Yt.data() + i * l_;
          const std::int64_t b = static_cast<std::int64_t>(indptr[i]);
          const std::int64_t e = static_cast<std::int64_t>(indptr[i + 1]);
          for (std::int64_t p = b; p < e; ++p) {
            add_scaled_row(static_cast<Index>(indices[p]), static_cast<double>(data[p]), ycol);
          }
        }
      });
      return Yt.transpose();
    }

    MatrixXd Y(m, l_);
    const Index nchunks = (m + kChunk - 1) / kChunk;
    const int n_workers = (m * static_cast<Index>(N_) >= 4096 && nchunks > 0)
                              ? static_cast<int>(std::min<Index>(get_num_threads(), nchunks))
                              : 1;
    detail::parallel_for(n_workers, [&](int tid) {
      MatrixXd Zc(kChunk, static_cast<Index>(N_));
      std::vector<double> buf(static_cast<std::size_t>(kSub) * N_);
      for (Index ch = static_cast<Index>(tid); ch < nchunks; ch += static_cast<Index>(n_workers)) {
        const Index r0 = ch * kChunk;
        const Index len = std::min<Index>(kChunk, m - r0);
        Zc.topRows(len).setZero();
        for (Index r = 0; r < len; ++r) {
          const Index i = r0 + r;
          const std::int64_t b = static_cast<std::int64_t>(indptr[i]);
          const std::int64_t e = static_cast<std::int64_t>(indptr[i + 1]);
          for (std::int64_t p = b; p < e; ++p) {
            const Loc loc = locate(static_cast<Index>(indices[p]));
            Zc(r, static_cast<Index>(loc.bucket)) += loc.sigma * static_cast<double>(data[p]);
          }
        }
        srht_rows(Zc.data(), Zc.outerStride(), len, Y.data() + r0, Y.outerStride(), buf);
      }
    });
    return Y;
  }

  static constexpr Index kChunk = 256;     // rows/cols per chunk (per-worker working set)
  static constexpr Index kColChunk = 256;  // columns per slab in apply_subblock_left
  static constexpr Index kSub = 8;         // rows transformed together (SIMD width = 8)

  // Batched 8-row SoA FWHT on buf[c * 8 + r]. Every pass uses unit-stride 8-wide SIMD.
  // Bit-exact vs scalar radix-4/2 fwht_scalar.
  static void fwht_soa8(double* HSK_RESTRICT b, std::size_t N) {
    std::size_t h = 1;
    for (; h * 4 <= N; h *= 4) {
      const std::size_t s1 = h * 8, s2 = 2 * s1, s3 = 3 * s1;
      for (std::size_t i = 0; i < N; i += 4 * h) {
        for (std::size_t j = 0; j < h; ++j) {
          double* HSK_RESTRICT p0 = b + (i + j) * 8;
          double* HSK_RESTRICT p1 = p0 + s1;
          double* HSK_RESTRICT p2 = p0 + s2;
          double* HSK_RESTRICT p3 = p0 + s3;
          HSK_SIMD
          for (int r = 0; r < 8; ++r) {
            const double x0 = p0[r], x1 = p1[r], x2 = p2[r], x3 = p3[r];
            const double ab = x0 + x1, amb = x0 - x1, cd = x2 + x3, cmd = x2 - x3;
            p0[r] = ab + cd;
            p1[r] = amb + cmd;
            p2[r] = ab - cd;
            p3[r] = amb - cmd;
          }
        }
      }
    }
    if (h < N) {
      const std::size_t s1 = h * 8;
      for (std::size_t i = 0; i < N; i += 2 * h) {
        for (std::size_t j = 0; j < h; ++j) {
          double* HSK_RESTRICT p0 = b + (i + j) * 8;
          double* HSK_RESTRICT p1 = p0 + s1;
          HSK_SIMD
          for (int r = 0; r < 8; ++r) {
            const double x0 = p0[r], x1 = p1[r];
            p0[r] = x0 + x1;
            p1[r] = x0 - x1;
          }
        }
      }
    }
  }

  // Reference in-place unnormalized radix-4/2 scalar FWHT, N a power of two.
  static void fwht_scalar(double* HSK_RESTRICT x, std::size_t N) {
    std::size_t h = 1;
    for (; h * 4 <= N; h *= 4) {
      for (std::size_t i = 0; i < N; i += 4 * h) {
        double* p0 = x + i;
        double* p1 = p0 + h;
        double* p2 = p1 + h;
        double* p3 = p2 + h;
        for (std::size_t j = 0; j < h; ++j) {
          const double a = p0[j], b = p1[j], c = p2[j], d = p3[j];
          const double ab = a + b, amb = a - b, cd = c + d, cmd = c - d;
          p0[j] = ab + cd;
          p1[j] = amb + cmd;
          p2[j] = ab - cd;
          p3[j] = amb - cmd;
        }
      }
    }
    if (h < N) {
      for (std::size_t i = 0; i < N; i += 2 * h) {
        double* p0 = x + i;
        double* p1 = p0 + h;
        for (std::size_t j = 0; j < h; ++j) {
          const double a = p0[j], b = p1[j];
          p0[j] = a + b;
          p1[j] = a - b;
        }
      }
    }
  }

  // Single-threaded (caller-parallelized) SoA FWHT from `active` CountSketch columns in `Z_cols`
  // (`N_ * ...`, f64) accumulated into `dst_base + (dst_col_offset + dst_col) * l_`.
  // When `src_col_idx` is null, reads sequential column `Z_cols + r * N_`.
  // When `dst_col_idx` is null, writes sequential column `dst_col_offset + r`.
  void srht_cols_f64_kernel(const double* Z_cols, const Index* src_col_idx, const Index* dst_col_idx,
                            Index active, Index dst_col_offset, double* dst_base,
                            std::vector<double>& buf) const {
    if (active <= 0) return;
    const std::size_t N = N_;
    const std::size_t need_buf = static_cast<std::size_t>(kSub) * N;
    if (buf.size() < need_buf) buf.resize(need_buf);
    double* HSK_RESTRICT b = buf.data();
    for (Index s0 = 0; s0 < active; s0 += kSub) {
      const Index sl = std::min<Index>(kSub, active - s0);
      if (sl == 8) {
        const double* zptrs[8];
        for (int r = 0; r < 8; ++r) {
          const Index sc = (src_col_idx != nullptr) ? src_col_idx[s0 + r] : (s0 + r);
          zptrs[r] = Z_cols + static_cast<std::size_t>(sc) * N;
        }
        for (std::size_t c = 0; c < N; ++c) {
          const double dc = d_[c];
          double* HSK_RESTRICT bc = b + c * 8;
          bc[0] = dc * zptrs[0][c];
          bc[1] = dc * zptrs[1][c];
          bc[2] = dc * zptrs[2][c];
          bc[3] = dc * zptrs[3][c];
          bc[4] = dc * zptrs[4][c];
          bc[5] = dc * zptrs[5][c];
          bc[6] = dc * zptrs[6][c];
          bc[7] = dc * zptrs[7][c];
        }
      } else {
        std::fill(b, b + need_buf, 0.0);
        for (Index r = 0; r < sl; ++r) {
          const Index sc = (src_col_idx != nullptr) ? src_col_idx[s0 + r] : (s0 + r);
          const double* HSK_RESTRICT zcol = Z_cols + static_cast<std::size_t>(sc) * N;
          for (std::size_t c = 0; c < N; ++c) {
            b[c * kSub + static_cast<std::size_t>(r)] = d_[c] * zcol[c];
          }
        }
      }
      fwht_soa8(b, N);
      for (Index r = 0; r < sl; ++r) {
        const Index dc_idx = (dst_col_idx != nullptr) ? dst_col_idx[s0 + r] : (s0 + r);
        double* HSK_RESTRICT yt = dst_base +
                                  static_cast<std::size_t>(dst_col_offset + dc_idx) *
                                      static_cast<std::size_t>(l_);
        for (Index t = 0; t < l_; ++t) {
          const std::size_t smp = static_cast<std::size_t>(samples_[static_cast<std::size_t>(t)]);
          yt[t] += scale_ * b[smp * kSub + static_cast<std::size_t>(r)];
        }
      }
    }
  }

 private:
  static constexpr std::size_t kSignTableMaxBytes = 8u << 20;

  std::uint64_t hash(Index j) const {
    return detail::splitmix64(hash_seed_ ^ (static_cast<std::uint64_t>(j) * 0x9E3779B97F4A7C15ULL));
  }
  std::uint32_t bucket_from(std::uint64_t h) const {  // Lemire fastrange on the high bits
    return static_cast<std::uint32_t>(((h >> 32) * static_cast<std::uint64_t>(N_)) >> 32);
  }
  static double sign_from(std::uint64_t h) { return (h & 1u) ? -1.0 : 1.0; }

  // Z: (len x N) column-major, leading dim ldz.  Y: (len x l), leading dim ldy.
  // Y(r,t) = scale * (H D Z(r,:)^T)[samples_[t]]
  void srht_rows(const double* Z, Index ldz, Index len, double* Y, Index ldy,
                 std::vector<double>& buf) const {
    const std::size_t N = N_;
    double* HSK_RESTRICT b = buf.data();
    for (Index s0 = 0; s0 < len; s0 += kSub) {
      const Index sl = std::min<Index>(kSub, len - s0);
      if (sl == 8) {
        for (std::size_t c = 0; c < N; ++c) {
          const double dc = d_[c];
          const double* HSK_RESTRICT zc = Z + static_cast<Index>(c) * ldz + s0;
          double* HSK_RESTRICT bc = b + c * 8;
          HSK_SIMD
          for (int r = 0; r < 8; ++r) bc[r] = dc * zc[r];
        }
        fwht_soa8(b, N);
        for (Index t = 0; t < l_; ++t) {
          const double* HSK_RESTRICT bs =
              b + static_cast<std::size_t>(samples_[static_cast<std::size_t>(t)]) * 8;
          double* HSK_RESTRICT yt = Y + t * ldy + s0;
          HSK_SIMD
          for (int r = 0; r < 8; ++r) yt[r] = scale_ * bs[r];
        }
      } else {
        for (std::size_t c = 0; c < N; ++c) {
          const double dc = d_[c];
          const double* HSK_RESTRICT zc = Z + static_cast<Index>(c) * ldz + s0;
          double* HSK_RESTRICT bc = b + c * 8;
          for (Index r = 0; r < sl; ++r) bc[r] = dc * zc[r];
          for (Index r = sl; r < 8; ++r) bc[r] = 0.0;
        }
        fwht_soa8(b, N);
        for (Index t = 0; t < l_; ++t) {
          const double* HSK_RESTRICT bs =
              b + static_cast<std::size_t>(samples_[static_cast<std::size_t>(t)]) * 8;
          double* HSK_RESTRICT yt = Y + t * ldy + s0;
          for (Index r = 0; r < sl; ++r) yt[r] = scale_ * bs[r];
        }
      }
    }
  }

  MatrixXd apply_sparse_explicit(const SpMat& A) const {
    MatrixXd Yt = MatrixXd::Zero(l_, A.rows());           // transposed => contiguous column adds
    VectorXd w(l_);
    for (Index j = 0; j < n_; ++j) {
      SpMat::InnerIterator it(A, j);
      if (!it) continue;
      row(j, w.data());
      for (; it; ++it) Yt.col(it.row()) += it.value() * w;
    }
    return Yt.transpose();
  }

  MatrixXd apply_sparse_fwht(const SpMat& A) const {
    const Index m = A.rows();
    MatrixXd Z = MatrixXd::Zero(m, static_cast<Index>(N_));
    for (Index j = 0; j < n_; ++j) {
      const Loc loc = locate(j);
      for (SpMat::InnerIterator it(A, j); it; ++it) Z(it.row(), loc.bucket) += loc.sigma * it.value();
    }
    MatrixXd Y(m, l_);
    const Index nchunks = (m + kChunk - 1) / kChunk;
    const int n_workers = static_cast<int>(std::min<Index>(get_num_threads(), std::max<Index>(1, nchunks)));
    detail::parallel_for(n_workers, [&](int tid) {
      std::vector<double> buf(static_cast<std::size_t>(kSub) * N_);
      for (Index ch = static_cast<Index>(tid); ch < nchunks; ch += static_cast<Index>(n_workers)) {
        const Index r0 = ch * kChunk;
        const Index len = std::min<Index>(kChunk, m - r0);
        srht_rows(Z.data() + r0, Z.outerStride(), len, Y.data() + r0, Y.outerStride(), buf);
      }
    });
    return Y;
  }

  Index n_, l_;
  bool use_cs_ = false;
  std::size_t N_ = 0;
  double scale_ = 1.0;
  std::uint64_t hash_seed_ = 0;
  std::vector<double> d_;
  std::vector<std::uint32_t> samples_;
  std::vector<std::uint64_t> samples64_;
  std::vector<double> tab_;   // N x l, row b = d[b]*scale*(-1)^{parity(b & r_t)}; empty if too large
};

// ---------------------------------------------------------------------------
// SparseStackSketch : balanced Pure SparseStack (zeta in {4, 6}) implicit n x dim test matrix.
//   Partition [0, dim) into zeta balanced blocks of size b_t = (dim / zeta) + (t < dim % zeta ? 1 : 0).
//   Each input coordinate j hashes to one signed entry (+- 1 / sqrt(zeta)) per block via
//   bit-identical SplitMix64 word-slicing:
//     w = splitmix64(hash_seed ^ (uint64_t(j) * kGolden + p))
//     even block 2*p  : lo32 Lemire fastrange + bit 0 sign
//     odd  block 2*p+1: hi32 Lemire fastrange + bit 32 sign
//   O(zeta) per streaming update with zero sign-table memory.
// ---------------------------------------------------------------------------
class SparseStackSketch {
 public:
  struct Loc {
    std::uint32_t idx[6];
    double sgn[6];  // +- 1 / sqrt(zeta)
  };

  SparseStackSketch(Index n, Index dim, int zeta, std::uint64_t hash_seed)
      : n_(n), dim_(dim), zeta_(zeta), hash_seed_(hash_seed) {
    if (n < 1 || dim < 1) throw std::invalid_argument("SparseStackSketch: bad dims");
    if (!detail::valid_sparse_stack_zeta(zeta))
      throw std::invalid_argument("SparseStackSketch: zeta must be 4 or 6");
    if (dim < zeta)
      throw std::invalid_argument("SparseStackSketch: out_dim must be >= zeta");
    scale_ = 1.0 / std::sqrt(static_cast<double>(zeta_));
    const std::uint64_t q = static_cast<std::uint64_t>(dim_) / static_cast<std::uint64_t>(zeta_);
    const std::uint64_t rem = static_cast<std::uint64_t>(dim_) % static_cast<std::uint64_t>(zeta_);
    std::uint32_t running = 0;
    for (int t = 0; t < zeta_; ++t) {
      const std::uint64_t bt = q + (static_cast<std::uint64_t>(t) < rem ? 1ULL : 0ULL);
      b_[t] = bt;
      off_[t] = running;
      running += static_cast<std::uint32_t>(bt);
    }
  }

  Index in_dim() const { return n_; }
  Index out_dim() const { return dim_; }
  int zeta() const { return zeta_; }
  std::uint64_t hash_seed() const { return hash_seed_; }
  double scale() const { return scale_; }
  std::uint32_t block_size(int t) const { return static_cast<std::uint32_t>(b_[t]); }
  std::uint32_t block_offset(int t) const { return off_[t]; }

  Loc locate(Index j) const {
    constexpr std::uint64_t kGolden = 0x9E3779B97F4A7C15ULL;
    Loc loc{};
    const int pairs = zeta_ / 2;
    const std::uint64_t jg = static_cast<std::uint64_t>(j) * kGolden;
    for (int p = 0; p < pairs; ++p) {
      const std::uint64_t w = detail::splitmix64(hash_seed_ ^ (jg + static_cast<std::uint64_t>(p)));
      const std::uint64_t lo = w & 0xFFFFFFFFULL;
      const std::uint64_t hi = w >> 32;
      const int t0 = 2 * p;
      const int t1 = t0 + 1;
      loc.idx[t0] = off_[t0] + static_cast<std::uint32_t>((lo * b_[t0]) >> 32);
      loc.sgn[t0] = (lo & 1ULL) ? -scale_ : scale_;
      loc.idx[t1] = off_[t1] + static_cast<std::uint32_t>((hi * b_[t1]) >> 32);
      loc.sgn[t1] = (hi & 1ULL) ? -scale_ : scale_;
    }
    return loc;
  }

  void add_scaled_loc(const Loc& loc, double v, double* HSK_RESTRICT dst) const {
    for (int t = 0; t < zeta_; ++t) {
      dst[loc.idx[t]] += v * loc.sgn[t];
    }
  }

  void add_scaled_row(Index j, double v, double* HSK_RESTRICT dst) const {
    add_scaled_loc(locate(j), v, dst);
  }

  void row(Index j, double* out) const {
    std::fill(out, out + dim_, 0.0);
    add_scaled_row(j, 1.0, out);
  }

  MatrixXd dense() const {
    MatrixXd O = MatrixXd::Zero(n_, dim_);
    for (Index j = 0; j < n_; ++j) {
      const Loc loc = locate(j);
      for (int t = 0; t < zeta_; ++t) O(j, static_cast<Index>(loc.idx[t])) = loc.sgn[t];
    }
    return O;
  }

  // Y = A * S  (A: m x n dense -> Y: m x dim)
  template <class Derived>
  MatrixXd apply(const Eigen::MatrixBase<Derived>& A) const {
    if (A.cols() != n_) throw std::invalid_argument("SparseStackSketch::apply: A.cols() != n");
    const Index m = A.rows();
    MatrixXd Y = MatrixXd::Zero(m, dim_);
    for (Index j = 0; j < n_; ++j) {
      const Loc loc = locate(j);
      for (int t = 0; t < zeta_; ++t) {
        Y.col(static_cast<Index>(loc.idx[t])).noalias() += loc.sgn[t] * A.col(j);
      }
    }
    return Y;
  }

  // Accumulates Yt_dst[:, 0..bm) += scale * (D_sub * Omega_cols[col_offset..col_offset+bn))^T
  template <typename Scalar>
  void apply_subblock_right(const Scalar* data, Index bm, Index bn,
                            Index row_stride, Index col_stride,
                            Index col_offset, double scale,
                            double* Yt_dst, Index yt_ld) const {
    static_assert(std::is_same<Scalar, float>::value || std::is_same<Scalar, double>::value,
                  "SparseStackSketch::apply_subblock_right requires float or double");
    if (bm <= 0 || bn <= 0 || scale == 0.0) return;
    if (col_offset < 0 || col_offset > n_ - bn)
      throw std::out_of_range("SparseStackSketch::apply_subblock_right: col_offset out of range");

    std::vector<Loc> locs(static_cast<std::size_t>(bn));
    for (Index c = 0; c < bn; ++c) locs[static_cast<std::size_t>(c)] = locate(col_offset + c);

    const int n_workers = (bm * bn >= 4096)
                              ? static_cast<int>(std::min<Index>(get_num_threads(), bm))
                              : 1;
    detail::parallel_for(n_workers, [&](int tid) {
      for (Index r = static_cast<Index>(tid); r < bm; r += static_cast<Index>(n_workers)) {
        double* HSK_RESTRICT ycol = Yt_dst + r * yt_ld;
        const Scalar* drow = data + r * row_stride;
        if (col_stride == 1) {
          for (Index c = 0; c < bn; ++c) {
            const double v = static_cast<double>(drow[c]) * scale;
            if (v != 0.0) add_scaled_loc(locs[static_cast<std::size_t>(c)], v, ycol);
          }
        } else {
          for (Index c = 0; c < bn; ++c) {
            const double v = static_cast<double>(drow[c * col_stride]) * scale;
            if (v != 0.0) add_scaled_loc(locs[static_cast<std::size_t>(c)], v, ycol);
          }
        }
      }
    });
  }

  // Accumulates W_dst[:, 0..bn) += scale * (Psi_rows[row_offset..row_offset+bm) * D_sub)
  template <typename Scalar>
  void apply_subblock_left(const Scalar* data, Index bm, Index bn,
                           Index row_stride, Index col_stride,
                           Index row_offset, double scale,
                           double* W_dst, Index w_ld) const {
    static_assert(std::is_same<Scalar, float>::value || std::is_same<Scalar, double>::value,
                  "SparseStackSketch::apply_subblock_left requires float or double");
    if (bm <= 0 || bn <= 0 || scale == 0.0) return;
    if (row_offset < 0 || row_offset > n_ - bm)
      throw std::out_of_range("SparseStackSketch::apply_subblock_left: row_offset out of range");

    std::vector<Loc> locs(static_cast<std::size_t>(bm));
    for (Index r = 0; r < bm; ++r) locs[static_cast<std::size_t>(r)] = locate(row_offset + r);

    const int n_workers = (bm * bn >= 4096)
                              ? static_cast<int>(std::min<Index>(get_num_threads(), bn))
                              : 1;
    detail::parallel_for(n_workers, [&](int tid) {
      for (Index c = static_cast<Index>(tid); c < bn; c += static_cast<Index>(n_workers)) {
        double* HSK_RESTRICT wcol = W_dst + c * w_ld;
        if (row_stride == 1) {
          const Scalar* dcol = data + c * col_stride;
          for (Index r = 0; r < bm; ++r) {
            const double v = static_cast<double>(dcol[r]) * scale;
            if (v != 0.0) add_scaled_loc(locs[static_cast<std::size_t>(r)], v, wcol);
          }
        } else {
          for (Index r = 0; r < bm; ++r) {
            const double v = static_cast<double>(data[r * row_stride + c * col_stride]) * scale;
            if (v != 0.0) add_scaled_loc(locs[static_cast<std::size_t>(r)], v, wcol);
          }
        }
      }
    });
  }

 private:
  Index n_ = 0, dim_ = 0;
  int zeta_ = 4;
  std::uint64_t hash_seed_ = 0;
  double scale_ = 0.5;
  std::array<std::uint64_t, 6> b_{};
  std::array<std::uint32_t, 6> off_{};
};

// ---------------------------------------------------------------------------
// Zero-copy matrix views for CSR and strided dense buffers (f32/f64, i32/i64).
// ---------------------------------------------------------------------------
template <typename IT, typename ValT>
struct CsrMatView {
  Index m, n;
  const IT* indptr;
  const IT* indices;
  const ValT* data;
  std::size_t nnz;

  Index rows() const { return m; }
  Index cols() const { return n; }

  void validate() const {
    if (m < 0 || n < 0) throw std::invalid_argument("CsrMatView: negative dimensions");
    if (indptr == nullptr || (nnz > 0 && (indices == nullptr || data == nullptr)))
      throw std::invalid_argument("CsrMatView: null input");
    if (indptr[0] != 0) throw std::invalid_argument("CsrMatView: indptr[0] must be 0");
    for (Index i = 0; i < m; ++i) {
      if (indptr[i + 1] < indptr[i])
        throw std::invalid_argument("CsrMatView: indptr must be non-decreasing");
    }
    if (static_cast<std::int64_t>(indptr[m]) != static_cast<std::int64_t>(nnz))
      throw std::invalid_argument("CsrMatView: indptr[m] must equal nnz");
    for (std::size_t p = 0; p < nnz; ++p) {
      const std::int64_t col = static_cast<std::int64_t>(indices[p]);
      if (col < 0 || col >= n)
        throw std::out_of_range("CsrMatView: column index outside [0,n)");
      if (!std::isfinite(static_cast<double>(data[p])))
        throw std::invalid_argument("CsrMatView: value must be finite");
    }
  }

  MatrixXd matmul(const Eigen::Ref<const MatrixXd>& B) const {
    if (B.rows() != n) throw std::invalid_argument("CsrMatView::matmul: dimension mismatch");
    const Index k = B.cols();
    if (m == 0 || n == 0 || k == 0 || nnz == 0) return MatrixXd::Zero(m, k);
    if (k == 1) {
      MatrixXd Y = MatrixXd::Zero(m, 1);
      const double* HSK_RESTRICT bx = B.data();
      double* HSK_RESTRICT yx = Y.data();
      const int n_workers = (nnz >= 4096)
                                ? static_cast<int>(std::min<Index>(get_num_threads(), m))
                                : 1;
      detail::parallel_for(n_workers, [&](int tid) {
        for (Index i = static_cast<Index>(tid); i < m; i += static_cast<Index>(n_workers)) {
          double acc = 0.0;
          const std::int64_t b = static_cast<std::int64_t>(indptr[i]);
          const std::int64_t e = static_cast<std::int64_t>(indptr[i + 1]);
          for (std::int64_t p = b; p < e; ++p) {
            acc += static_cast<double>(data[p]) * bx[static_cast<Index>(indices[p])];
          }
          yx[i] = acc;
        }
      });
      return Y;
    }
    using RowMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    const RowMat Br = B;
    RowMat Yr = RowMat::Zero(m, k);
    const int n_workers = (nnz * static_cast<std::size_t>(k) >= 4096)
                              ? static_cast<int>(std::min<Index>(get_num_threads(), m))
                              : 1;
    detail::parallel_for(n_workers, [&](int tid) {
      for (Index i = static_cast<Index>(tid); i < m; i += static_cast<Index>(n_workers)) {
        double* HSK_RESTRICT yrow = Yr.data() + i * k;
        const std::int64_t b = static_cast<std::int64_t>(indptr[i]);
        const std::int64_t e = static_cast<std::int64_t>(indptr[i + 1]);
        for (std::int64_t p = b; p < e; ++p) {
          const double v = static_cast<double>(data[p]);
          const double* HSK_RESTRICT brow = Br.data() + static_cast<Index>(indices[p]) * k;
          HSK_SIMD
          for (Index r = 0; r < k; ++r) yrow[r] += v * brow[r];
        }
      }
    });
    return MatrixXd(Yr);
  }

  MatrixXd rmatmul(const Eigen::Ref<const MatrixXd>& B) const {
    if (B.rows() != m) throw std::invalid_argument("CsrMatView::rmatmul: dimension mismatch");
    const Index k = B.cols();
    if (m == 0 || n == 0 || k == 0 || nnz == 0) return MatrixXd::Zero(n, k);
    if (k == 1) {
      MatrixXd Z = MatrixXd::Zero(n, 1);
      const double* HSK_RESTRICT bx = B.data();
      double* HSK_RESTRICT zx = Z.data();
      for (Index i = 0; i < m; ++i) {
        const double bi = bx[i];
        if (bi == 0.0) continue;
        const std::int64_t b = static_cast<std::int64_t>(indptr[i]);
        const std::int64_t e = static_cast<std::int64_t>(indptr[i + 1]);
        for (std::int64_t p = b; p < e; ++p) {
          zx[static_cast<Index>(indices[p])] += static_cast<double>(data[p]) * bi;
        }
      }
      return Z;
    }
    using RowMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    const RowMat Br = B;
    RowMat Zr = RowMat::Zero(n, k);
    for (Index i = 0; i < m; ++i) {
      const double* HSK_RESTRICT brow = Br.data() + i * k;
      const std::int64_t b = static_cast<std::int64_t>(indptr[i]);
      const std::int64_t e = static_cast<std::int64_t>(indptr[i + 1]);
      for (std::int64_t p = b; p < e; ++p) {
        const double v = static_cast<double>(data[p]);
        double* HSK_RESTRICT zrow = Zr.data() + static_cast<Index>(indices[p]) * k;
        HSK_SIMD
        for (Index r = 0; r < k; ++r) zrow[r] += v * brow[r];
      }
    }
    return MatrixXd(Zr);
  }
};

template <typename Scalar>
struct StridedDenseView {
  static_assert(std::is_same<Scalar, float>::value || std::is_same<Scalar, double>::value,
                "StridedDenseView requires float or double");
  const Scalar* data;
  Index m, n, row_stride, col_stride;

  Index rows() const { return m; }
  Index cols() const { return n; }

  void validate_finite() const {
    if (m < 0 || n < 0) throw std::invalid_argument("StridedDenseView: negative dimensions");
    if (m == 0 || n == 0) return;
    if (data == nullptr) throw std::invalid_argument("StridedDenseView: null data");
    if (row_stride == 1) {
      for (Index c = 0; c < n; ++c) {
        const Scalar* col = data + c * col_stride;
        for (Index r = 0; r < m; ++r) {
          if (!std::isfinite(static_cast<double>(col[r])))
            throw std::invalid_argument("StridedDenseView: non-finite values");
        }
      }
    } else {
      for (Index r = 0; r < m; ++r) {
        const Scalar* row = data + r * row_stride;
        for (Index c = 0; c < n; ++c) {
          if (!std::isfinite(static_cast<double>(row[c * col_stride])))
            throw std::invalid_argument("StridedDenseView: non-finite values");
        }
      }
    }
  }

  MatrixXd matmul(const Eigen::Ref<const MatrixXd>& B) const {
    if (B.rows() != n) throw std::invalid_argument("StridedDenseView::matmul: dimension mismatch");
    const Index k = B.cols();
    if (m == 0 || n == 0 || k == 0) return MatrixXd::Zero(m, k);
    if constexpr (std::is_same<Scalar, double>::value) {
      if (row_stride == 1 && col_stride >= m) {
        Eigen::Map<const MatrixXd, 0, Eigen::OuterStride<>> map(
            data, m, n, Eigen::OuterStride<>(col_stride));
        return map * B;
      }
      if (col_stride == 1 && row_stride >= n) {
        using RowMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
        Eigen::Map<const RowMat, 0, Eigen::OuterStride<>> map(
            data, m, n, Eigen::OuterStride<>(row_stride));
        return map * B;
      }
    }
    constexpr Index kTile = 256;
    MatrixXd Y(m, k);
    MatrixXd Atile(std::min<Index>(kTile, m), n);
    for (Index r0 = 0; r0 < m; r0 += kTile) {
      const Index mr = std::min<Index>(kTile, m - r0);
      auto T = Atile.topRows(mr);
      if (col_stride == 1) {
        for (Index r = 0; r < mr; ++r) {
          const Scalar* srow = data + (r0 + r) * row_stride;
          for (Index c = 0; c < n; ++c) T(r, c) = static_cast<double>(srow[c]);
        }
      } else {
        for (Index c = 0; c < n; ++c) {
          for (Index r = 0; r < mr; ++r)
            T(r, c) = static_cast<double>(data[(r0 + r) * row_stride + c * col_stride]);
        }
      }
      Y.middleRows(r0, mr).noalias() = T * B;
    }
    return Y;
  }

  MatrixXd rmatmul(const Eigen::Ref<const MatrixXd>& B) const {
    if (B.rows() != m) throw std::invalid_argument("StridedDenseView::rmatmul: dimension mismatch");
    const Index k = B.cols();
    if (m == 0 || n == 0 || k == 0) return MatrixXd::Zero(n, k);
    if constexpr (std::is_same<Scalar, double>::value) {
      if (row_stride == 1 && col_stride >= m) {
        Eigen::Map<const MatrixXd, 0, Eigen::OuterStride<>> map(
            data, m, n, Eigen::OuterStride<>(col_stride));
        return map.transpose() * B;
      }
      if (col_stride == 1 && row_stride >= n) {
        using RowMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
        Eigen::Map<const RowMat, 0, Eigen::OuterStride<>> map(
            data, m, n, Eigen::OuterStride<>(row_stride));
        return map.transpose() * B;
      }
    }
    constexpr Index kTile = 256;
    MatrixXd Z = MatrixXd::Zero(n, k);
    MatrixXd Atile(std::min<Index>(kTile, m), n);
    for (Index r0 = 0; r0 < m; r0 += kTile) {
      const Index mr = std::min<Index>(kTile, m - r0);
      auto T = Atile.topRows(mr);
      if (col_stride == 1) {
        for (Index r = 0; r < mr; ++r) {
          const Scalar* srow = data + (r0 + r) * row_stride;
          for (Index c = 0; c < n; ++c) T(r, c) = static_cast<double>(srow[c]);
        }
      } else {
        for (Index c = 0; c < n; ++c) {
          for (Index r = 0; r < mr; ++r)
            T(r, c) = static_cast<double>(data[(r0 + r) * row_stride + c * col_stride]);
        }
      }
      Z.noalias() += T.transpose() * B.middleRows(r0, mr);
    }
    return Z;
  }
};

// Single-pass fused Z += (A_tile - 1*mu^T)^T * ((A_tile - 1*mu^T) * Q) + optional ||A_tile - 1*mu^T||_F^2.
// Q and Z_accum are column-major (n_cols x l) buffers. col_mean (if non-null) has length n_cols.
template <typename IT, typename ValT>
void csr_fused_ata(Index m_rows, Index n_cols, const IT* indptr, const IT* indices,
                   const ValT* data, std::size_t nnz, const double* Q, Index l,
                   double* Z_accum, double* frob_sq_accum = nullptr,
                   const VectorXd* col_mean = nullptr) {
  static_assert(std::is_integral<IT>::value, "csr_fused_ata: IT must be an integral type");
  static_assert(std::is_same<ValT, float>::value || std::is_same<ValT, double>::value,
                "csr_fused_ata: ValT must be float or double");
  if (m_rows < 0 || n_cols < 0 || l < 0)
    throw std::invalid_argument("csr_fused_ata: negative dimensions");
  if (indptr == nullptr || (nnz > 0 && (indices == nullptr || data == nullptr)))
    throw std::invalid_argument("csr_fused_ata: null CSR buffers");
  if (n_cols > 0 && l > 0 && (Q == nullptr || Z_accum == nullptr))
    throw std::invalid_argument("csr_fused_ata: null Q or Z_accum");
  if (col_mean != nullptr) {
    if (col_mean->size() != n_cols)
      throw std::invalid_argument("csr_fused_ata: col_mean length must equal n_cols");
    if (!col_mean->allFinite())
      throw std::invalid_argument("csr_fused_ata: col_mean must be finite");
  }
  if (indptr[0] != 0) throw std::invalid_argument("csr_fused_ata: indptr[0] must be 0");
  for (Index i = 0; i < m_rows; ++i) {
    if (indptr[i + 1] < indptr[i])
      throw std::invalid_argument("csr_fused_ata: indptr must be non-decreasing");
  }
  if (static_cast<std::int64_t>(indptr[m_rows]) != static_cast<std::int64_t>(nnz))
    throw std::invalid_argument("csr_fused_ata: indptr[m_rows] must equal nnz");
  double frob_sq = 0.0;
  for (std::size_t p = 0; p < nnz; ++p) {
    const std::int64_t col = static_cast<std::int64_t>(indices[p]);
    if (col < 0 || col >= n_cols)
      throw std::out_of_range("csr_fused_ata: column index outside [0, n_cols)");
    const double v = static_cast<double>(data[p]);
    if (!std::isfinite(v))
      throw std::invalid_argument("csr_fused_ata: value must be finite");
    if (col_mean == nullptr) frob_sq += v * v;
  }
  if (frob_sq_accum != nullptr) {
    if (col_mean == nullptr) {
      *frob_sq_accum += frob_sq;
    } else {
      // Non-cancelling centered CSR Frobenius norm:
      // sum_i [ ||mu||^2 + sum_{p in row i} ((v_p - mu[c_p])^2 - mu[c_p]^2) ]
      const double* mu = col_mean->data();
      double mu_sq = 0.0;
      for (Index c = 0; c < n_cols; ++c) mu_sq += mu[c] * mu[c];
      double cfrob_sq = 0.0;
      for (Index i = 0; i < m_rows; ++i) {
        const std::int64_t b = static_cast<std::int64_t>(indptr[i]);
        const std::int64_t e = static_cast<std::int64_t>(indptr[i + 1]);
        double row_diff_sq = 0.0;
        double row_mu_sq = 0.0;
        for (std::int64_t p = b; p < e; ++p) {
          const Index col = static_cast<Index>(indices[p]);
          const double v = static_cast<double>(data[p]);
          const double mc = mu[col];
          const double d = v - mc;
          row_diff_sq += d * d;
          row_mu_sq += mc * mc;
        }
        cfrob_sq += row_diff_sq + std::max(0.0, mu_sq - row_mu_sq);
      }
      *frob_sq_accum += cfrob_sq;
    }
  }
  if (m_rows == 0 || n_cols == 0 || l == 0) return;
  if (col_mean == nullptr && nnz == 0) return;

  using RowMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  Eigen::Map<const MatrixXd> Q_map(Q, n_cols, l);
  Eigen::Map<MatrixXd> Z_map(Z_accum, n_cols, l);
  const RowMat Qr = Q_map;
  RowMat Zr = RowMat::Zero(n_cols, l);

  if (col_mean == nullptr) {
    std::vector<double> yrow(static_cast<std::size_t>(l), 0.0);
    for (Index i = 0; i < m_rows; ++i) {
      const std::int64_t b = static_cast<std::int64_t>(indptr[i]);
      const std::int64_t e = static_cast<std::int64_t>(indptr[i + 1]);
      if (b == e) continue;
      std::fill(yrow.begin(), yrow.end(), 0.0);
      double* HSK_RESTRICT yp = yrow.data();
      for (std::int64_t p = b; p < e; ++p) {
        const double v = static_cast<double>(data[p]);
        const double* HSK_RESTRICT qrow = Qr.data() + static_cast<Index>(indices[p]) * l;
        HSK_SIMD
        for (Index r = 0; r < l; ++r) yp[r] += v * qrow[r];
      }
      for (std::int64_t p = b; p < e; ++p) {
        const double v = static_cast<double>(data[p]);
        double* HSK_RESTRICT zrow = Zr.data() + static_cast<Index>(indices[p]) * l;
        HSK_SIMD
        for (Index r = 0; r < l; ++r) zrow[r] += v * yp[r];
      }
    }
    Z_map.noalias() += Zr;
    return;
  }

  // Centered CSR fused A^T A Q without cancellation on dense-ish high-mean inputs.
  const double* mu = col_mean->data();
  std::vector<double> muQ(static_cast<std::size_t>(l), 0.0);
  for (Index c = 0; c < n_cols; ++c) {
    const double mc = mu[c];
    const double* HSK_RESTRICT qrow = Qr.data() + c * l;
    double* HSK_RESTRICT mq = muQ.data();
    HSK_SIMD
    for (Index r = 0; r < l; ++r) mq[r] += mc * qrow[r];
  }
  RowMat Ysum_hit = RowMat::Zero(n_cols, l);
  std::vector<double> y_total(static_cast<std::size_t>(l), 0.0);
  std::vector<double> y_diff(static_cast<std::size_t>(l), 0.0);
  std::vector<double> y_mu_hit(static_cast<std::size_t>(l), 0.0);
  std::vector<double> yrow(static_cast<std::size_t>(l), 0.0);
  Index empty_rows = 0;

  for (Index i = 0; i < m_rows; ++i) {
    const std::int64_t b = static_cast<std::int64_t>(indptr[i]);
    const std::int64_t e = static_cast<std::int64_t>(indptr[i + 1]);
    if (b == e) {
      ++empty_rows;
      continue;
    }
    std::fill(y_diff.begin(), y_diff.end(), 0.0);
    std::fill(y_mu_hit.begin(), y_mu_hit.end(), 0.0);
    double* HSK_RESTRICT ydp = y_diff.data();
    double* HSK_RESTRICT ymp = y_mu_hit.data();
    for (std::int64_t p = b; p < e; ++p) {
      const Index c = static_cast<Index>(indices[p]);
      const double mc = mu[c];
      const double d = static_cast<double>(data[p]) - mc;
      const double* HSK_RESTRICT qrow = Qr.data() + c * l;
      HSK_SIMD
      for (Index r = 0; r < l; ++r) {
        ydp[r] += d * qrow[r];
        ymp[r] += mc * qrow[r];
      }
    }
    double* HSK_RESTRICT yp = yrow.data();
    const double* HSK_RESTRICT mq = muQ.data();
    double* HSK_RESTRICT yt = y_total.data();
    HSK_SIMD
    for (Index r = 0; r < l; ++r) {
      const double val = ydp[r] - (mq[r] - ymp[r]);
      yp[r] = val;
      yt[r] += val;
    }
    for (std::int64_t p = b; p < e; ++p) {
      const Index c = static_cast<Index>(indices[p]);
      const double d = static_cast<double>(data[p]) - mu[c];
      double* HSK_RESTRICT zrow = Zr.data() + c * l;
      double* HSK_RESTRICT yhit = Ysum_hit.data() + c * l;
      HSK_SIMD
      for (Index r = 0; r < l; ++r) {
        zrow[r] += d * yp[r];
        yhit[r] += yp[r];
      }
    }
  }
  if (empty_rows > 0) {
    const double ne = static_cast<double>(empty_rows);
    for (Index r = 0; r < l; ++r) {
      y_total[static_cast<std::size_t>(r)] -= ne * muQ[static_cast<std::size_t>(r)];
    }
  }
  const double* HSK_RESTRICT yt = y_total.data();
  for (Index c = 0; c < n_cols; ++c) {
    const double mc = mu[c];
    double* HSK_RESTRICT zrow = Zr.data() + c * l;
    const double* HSK_RESTRICT yhit = Ysum_hit.data() + c * l;
    HSK_SIMD
    for (Index r = 0; r < l; ++r) {
      zrow[r] -= mc * (yt[r] - yhit[r]);
    }
  }
  Z_map.noalias() += Zr;
}

template <typename Scalar>
void dense_fused_ata(const Scalar* A_tile, Index mr, Index n_cols,
                     Index row_stride, Index col_stride, const double* Q, Index l,
                     double* Z_accum, double* frob_sq_accum = nullptr,
                     const VectorXd* col_mean = nullptr) {
  static_assert(std::is_same<Scalar, float>::value || std::is_same<Scalar, double>::value,
                "dense_fused_ata: Scalar must be float or double");
  if (mr < 0 || n_cols < 0 || l < 0)
    throw std::invalid_argument("dense_fused_ata: negative dimensions");
  if (col_mean != nullptr) {
    if (col_mean->size() != n_cols)
      throw std::invalid_argument("dense_fused_ata: col_mean length must equal n_cols");
    if (!col_mean->allFinite())
      throw std::invalid_argument("dense_fused_ata: col_mean must be finite");
  }
  if (mr == 0 || n_cols == 0) return;
  if (A_tile == nullptr) throw std::invalid_argument("dense_fused_ata: null A_tile");
  if (l > 0 && (Q == nullptr || Z_accum == nullptr))
    throw std::invalid_argument("dense_fused_ata: null Q or Z_accum");

  const double* mu = (col_mean != nullptr) ? col_mean->data() : nullptr;
  double frob_sq = 0.0;
  if (row_stride == 1) {
    for (Index c = 0; c < n_cols; ++c) {
      const Scalar* col = A_tile + c * col_stride;
      const double mc = (mu != nullptr) ? mu[c] : 0.0;
      for (Index r = 0; r < mr; ++r) {
        const double v = static_cast<double>(col[r]);
        if (!std::isfinite(v))
          throw std::invalid_argument("dense_fused_ata: non-finite values");
        const double d = v - mc;
        frob_sq += d * d;
      }
    }
  } else {
    for (Index r = 0; r < mr; ++r) {
      const Scalar* row = A_tile + r * row_stride;
      for (Index c = 0; c < n_cols; ++c) {
        const double v = static_cast<double>(row[c * col_stride]);
        if (!std::isfinite(v))
          throw std::invalid_argument("dense_fused_ata: non-finite values");
        const double d = (mu != nullptr) ? (v - mu[c]) : v;
        frob_sq += d * d;
      }
    }
  }
  if (frob_sq_accum != nullptr) *frob_sq_accum += frob_sq;
  if (l == 0) return;

  Eigen::Map<const MatrixXd> Q_map(Q, n_cols, l);
  Eigen::Map<MatrixXd> Z_map(Z_accum, n_cols, l);

  constexpr Index kTile = 256;
  if constexpr (std::is_same<Scalar, double>::value) {
    if (mu == nullptr) {
      if (row_stride == 1 && col_stride >= mr) {
        Eigen::Map<const MatrixXd, 0, Eigen::OuterStride<>> A_map(
            A_tile, mr, n_cols, Eigen::OuterStride<>(col_stride));
        MatrixXd W(std::min<Index>(kTile, mr), l);
        for (Index r0 = 0; r0 < mr; r0 += kTile) {
          const Index sub = std::min<Index>(kTile, mr - r0);
          W.topRows(sub).noalias() = A_map.middleRows(r0, sub) * Q_map;
          Z_map.noalias() += A_map.middleRows(r0, sub).transpose() * W.topRows(sub);
        }
        return;
      }
      if (col_stride == 1 && row_stride >= n_cols) {
        using RowMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
        Eigen::Map<const RowMat, 0, Eigen::OuterStride<>> A_map(
            A_tile, mr, n_cols, Eigen::OuterStride<>(row_stride));
        MatrixXd W(std::min<Index>(kTile, mr), l);
        for (Index r0 = 0; r0 < mr; r0 += kTile) {
          const Index sub = std::min<Index>(kTile, mr - r0);
          W.topRows(sub).noalias() = A_map.middleRows(r0, sub) * Q_map;
          Z_map.noalias() += A_map.middleRows(r0, sub).transpose() * W.topRows(sub);
        }
        return;
      }
    }
  }

  constexpr Index kColTile = 1024;
  MatrixXd Tbuf(std::min<Index>(kTile, mr), std::min<Index>(kColTile, n_cols));
  MatrixXd W(std::min<Index>(kTile, mr), l);
  auto fill_tile = [&](Index r0, Index sub, Index c0, Index clen) {
    auto T = Tbuf.block(0, 0, sub, clen);
    if (col_stride == 1) {
      for (Index r = 0; r < sub; ++r) {
        const Scalar* srow = A_tile + (r0 + r) * row_stride + c0;
        if (mu != nullptr) {
          const double* muc = mu + c0;
          for (Index c = 0; c < clen; ++c) T(r, c) = static_cast<double>(srow[c]) - muc[c];
        } else {
          for (Index c = 0; c < clen; ++c) T(r, c) = static_cast<double>(srow[c]);
        }
      }
    } else {
      for (Index c = 0; c < clen; ++c) {
        const double mc = (mu != nullptr) ? mu[c0 + c] : 0.0;
        for (Index r = 0; r < sub; ++r)
          T(r, c) = static_cast<double>(A_tile[(r0 + r) * row_stride + (c0 + c) * col_stride]) - mc;
      }
    }
  };
  for (Index r0 = 0; r0 < mr; r0 += kTile) {
    const Index sub = std::min<Index>(kTile, mr - r0);
    W.topRows(sub).setZero();
    for (Index c0 = 0; c0 < n_cols; c0 += kColTile) {
      const Index clen = std::min<Index>(kColTile, n_cols - c0);
      fill_tile(r0, sub, c0, clen);
      W.topRows(sub).noalias() += Tbuf.block(0, 0, sub, clen) * Q_map.middleRows(c0, clen);
    }
    for (Index c0 = 0; c0 < n_cols; c0 += kColTile) {
      const Index clen = std::min<Index>(kColTile, n_cols - c0);
      if (n_cols > kColTile) fill_tile(r0, sub, c0, clen);
      Z_map.middleRows(c0, clen).noalias() +=
          Tbuf.block(0, 0, sub, clen).transpose() * W.topRows(sub);
    }
  }
}

namespace detail {

template <typename IT, typename ValT>
void op_fused_ata(const CsrMatView<IT, ValT>& A, const Eigen::Ref<const MatrixXd>& Q,
                  MatrixXd& Z, double* frob_sq, const VectorXd* col_mean = nullptr) {
  Z.setZero(A.n, Q.cols());
  if (frob_sq) *frob_sq = 0.0;
  csr_fused_ata<IT, ValT>(A.m, A.n, A.indptr, A.indices, A.data, A.nnz,
                          Q.data(), Q.cols(), Z.data(), frob_sq, col_mean);
}

template <typename Scalar>
void op_fused_ata(const StridedDenseView<Scalar>& A, const Eigen::Ref<const MatrixXd>& Q,
                  MatrixXd& Z, double* frob_sq, const VectorXd* col_mean = nullptr) {
  Z.setZero(A.n, Q.cols());
  if (frob_sq) *frob_sq = 0.0;
  dense_fused_ata<Scalar>(A.data, A.m, A.n, A.row_stride, A.col_stride,
                          Q.data(), Q.cols(), Z.data(), frob_sq, col_mean);
}

inline void op_fused_ata(const MatrixXd& A, const Eigen::Ref<const MatrixXd>& Q,
                         MatrixXd& Z, double* frob_sq, const VectorXd* col_mean = nullptr) {
  Z.setZero(A.cols(), Q.cols());
  if (frob_sq) *frob_sq = 0.0;
  dense_fused_ata<double>(A.data(), A.rows(), A.cols(), 1, A.outerStride(),
                          Q.data(), Q.cols(), Z.data(), frob_sq, col_mean);
}

inline void op_fused_ata(const SpMat& A, const Eigen::Ref<const MatrixXd>& Q,
                         MatrixXd& Z, double* frob_sq, const VectorXd* col_mean = nullptr) {
  if (col_mean == nullptr) {
    if (frob_sq) *frob_sq = A.squaredNorm();
    MatrixXd Y = A * Q;
    Z.noalias() = A.transpose() * Y;
    return;
  }
  const Index m = A.rows(), n = A.cols(), l = Q.cols();
  if (col_mean->size() != n)
    throw std::invalid_argument("op_fused_ata(SpMat): col_mean length must equal cols");
  if (!col_mean->allFinite())
    throw std::invalid_argument("op_fused_ata(SpMat): col_mean must be finite");
  const double* mu = col_mean->data();
  if (frob_sq != nullptr) {
    double sum = 0.0;
    for (Index j = 0; j < n; ++j) {
      const double mj = mu[j];
      Index hits = 0;
      for (SpMat::InnerIterator it(A, j); it; ++it) {
        const double d = it.value() - mj;
        sum += d * d;
        ++hits;
      }
      sum += static_cast<double>(m - hits) * (mj * mj);
    }
    *frob_sq = sum;
  }
  MatrixXd muQ = col_mean->transpose() * Q;  // 1 x l
  MatrixXd Y_diff = MatrixXd::Zero(m, l);
  MatrixXd Y_mu_hit = MatrixXd::Zero(m, l);
  for (Index j = 0; j < n; ++j) {
    const double mj = mu[j];
    for (SpMat::InnerIterator it(A, j); it; ++it) {
      const Index i = it.row();
      Y_diff.row(i).noalias() += (it.value() - mj) * Q.row(j);
      Y_mu_hit.row(i).noalias() += mj * Q.row(j);
    }
  }
  MatrixXd Y(m, l);
  for (Index i = 0; i < m; ++i) {
    Y.row(i) = Y_diff.row(i) - (muQ.row(0) - Y_mu_hit.row(i));
  }
  Eigen::RowVectorXd y_total = Y.colwise().sum();
  Z.setZero(n, l);
  for (Index j = 0; j < n; ++j) {
    const double mj = mu[j];
    Eigen::RowVectorXd y_hit = Eigen::RowVectorXd::Zero(l);
    for (SpMat::InnerIterator it(A, j); it; ++it) {
      const Index i = it.row();
      Z.row(j).noalias() += (it.value() - mj) * Y.row(i);
      y_hit += Y.row(i);
    }
    Z.row(j).noalias() -= mj * (y_total - y_hit);
  }
}

template <typename IT, typename ValT>
MatrixXd op_row_block_matmul(const CsrMatView<IT, ValT>& A, Index r0, Index mr,
                             const Eigen::Ref<const MatrixXd>& B,
                             const VectorXd* col_mean = nullptr) {
  const std::size_t off = static_cast<std::size_t>(A.indptr[r0]);
  const std::size_t sub_nnz = static_cast<std::size_t>(A.indptr[r0 + mr]) - off;
  std::vector<IT> sub_ip(static_cast<std::size_t>(mr) + 1);
  const IT base = A.indptr[r0];
  for (Index i = 0; i <= mr; ++i) sub_ip[static_cast<std::size_t>(i)] = A.indptr[r0 + i] - base;
  CsrMatView<IT, ValT> sub{mr, A.n, sub_ip.data(), A.indices + off, A.data + off, sub_nnz};
  if (col_mean == nullptr) return sub.matmul(B);

  const Index k = B.cols();
  if (mr == 0 || A.n == 0 || k == 0) return MatrixXd::Zero(mr, k);
  using RowMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  const RowMat Br = B;
  const double* mu = col_mean->data();
  std::vector<double> muB(static_cast<std::size_t>(k), 0.0);
  for (Index c = 0; c < A.n; ++c) {
    const double mc = mu[c];
    const double* HSK_RESTRICT brow = Br.data() + c * k;
    double* HSK_RESTRICT mb = muB.data();
    HSK_SIMD
    for (Index r = 0; r < k; ++r) mb[r] += mc * brow[r];
  }
  RowMat Yr(mr, k);
  std::vector<double> y_diff(static_cast<std::size_t>(k), 0.0);
  std::vector<double> y_mu_hit(static_cast<std::size_t>(k), 0.0);
  for (Index i = 0; i < mr; ++i) {
    double* HSK_RESTRICT yrow = Yr.data() + i * k;
    const std::int64_t b = static_cast<std::int64_t>(sub_ip[static_cast<std::size_t>(i)]);
    const std::int64_t e = static_cast<std::int64_t>(sub_ip[static_cast<std::size_t>(i + 1)]);
    if (b == e) {
      for (Index r = 0; r < k; ++r) yrow[r] = -muB[static_cast<std::size_t>(r)];
      continue;
    }
    std::fill(y_diff.begin(), y_diff.end(), 0.0);
    std::fill(y_mu_hit.begin(), y_mu_hit.end(), 0.0);
    double* HSK_RESTRICT ydp = y_diff.data();
    double* HSK_RESTRICT ymp = y_mu_hit.data();
    for (std::int64_t p = b; p < e; ++p) {
      const Index c = static_cast<Index>(sub.indices[p]);
      const double mc = mu[c];
      const double d = static_cast<double>(sub.data[p]) - mc;
      const double* HSK_RESTRICT brow = Br.data() + c * k;
      HSK_SIMD
      for (Index r = 0; r < k; ++r) {
        ydp[r] += d * brow[r];
        ymp[r] += mc * brow[r];
      }
    }
    const double* HSK_RESTRICT mb = muB.data();
    HSK_SIMD
    for (Index r = 0; r < k; ++r) yrow[r] = ydp[r] - (mb[r] - ymp[r]);
  }
  return MatrixXd(Yr);
}

template <typename Scalar>
MatrixXd op_row_block_matmul(const StridedDenseView<Scalar>& A, Index r0, Index mr,
                             const Eigen::Ref<const MatrixXd>& B,
                             const VectorXd* col_mean = nullptr) {
  StridedDenseView<Scalar> sub{A.data + r0 * A.row_stride, mr, A.n, A.row_stride, A.col_stride};
  if (col_mean == nullptr) return sub.matmul(B);

  const Index k = B.cols();
  if (mr == 0 || A.n == 0 || k == 0) return MatrixXd::Zero(mr, k);
  const double* mu = col_mean->data();
  constexpr Index kColTile = 1024;
  MatrixXd Y = MatrixXd::Zero(mr, k);
  MatrixXd Tbuf(mr, std::min<Index>(kColTile, A.n));
  for (Index c0 = 0; c0 < A.n; c0 += kColTile) {
    const Index clen = std::min<Index>(kColTile, A.n - c0);
    auto T = Tbuf.leftCols(clen);
    if (sub.col_stride == 1) {
      for (Index r = 0; r < mr; ++r) {
        const Scalar* srow = sub.data + r * sub.row_stride + c0;
        const double* muc = mu + c0;
        for (Index c = 0; c < clen; ++c) T(r, c) = static_cast<double>(srow[c]) - muc[c];
      }
    } else {
      for (Index c = 0; c < clen; ++c) {
        const double mc = mu[c0 + c];
        for (Index r = 0; r < mr; ++r)
          T(r, c) = static_cast<double>(sub.data[r * sub.row_stride + (c0 + c) * sub.col_stride]) - mc;
      }
    }
    Y.noalias() += T * B.middleRows(c0, clen);
  }
  return Y;
}

inline MatrixXd op_row_block_matmul(const MatrixXd& A, Index r0, Index mr,
                                    const Eigen::Ref<const MatrixXd>& B,
                                    const VectorXd* col_mean = nullptr) {
  if (col_mean == nullptr) return A.middleRows(r0, mr) * B;
  MatrixXd T = A.middleRows(r0, mr);
  T.rowwise() -= col_mean->transpose();
  return T * B;
}

inline MatrixXd op_row_block_matmul(const SpMat& A, Index r0, Index mr,
                                    const Eigen::Ref<const MatrixXd>& B,
                                    const VectorXd* col_mean = nullptr) {
  if (col_mean == nullptr) return A.middleRows(r0, mr) * B;
  const Index n = A.cols(), k = B.cols();
  if (mr == 0 || n == 0 || k == 0) return MatrixXd::Zero(mr, k);
  SpMat sub = A.middleRows(r0, mr);
  const double* mu = col_mean->data();
  MatrixXd muB = col_mean->transpose() * B;
  MatrixXd Y_diff = MatrixXd::Zero(mr, k);
  MatrixXd Y_mu_hit = MatrixXd::Zero(mr, k);
  for (Index j = 0; j < n; ++j) {
    const double mj = mu[j];
    for (SpMat::InnerIterator it(sub, j); it; ++it) {
      const Index i = it.row();
      Y_diff.row(i).noalias() += (it.value() - mj) * B.row(j);
      Y_mu_hit.row(i).noalias() += mj * B.row(j);
    }
  }
  MatrixXd Y(mr, k);
  for (Index i = 0; i < mr; ++i) {
    Y.row(i) = Y_diff.row(i) - (muB.row(0) - Y_mu_hit.row(i));
  }
  return Y;
}

inline void fill_test_columns(MatrixXd& dst, Index col_start, Index num_cols,
                              TestMatrixKind kind, double c_factor, std::uint64_t seed) {
  if (num_cols <= 0) return;
  const Index n = dst.rows();
  if (kind == TestMatrixKind::Gaussian) {
    fill_gaussian_splitmix64(dst.data() + col_start * n,
                             static_cast<std::size_t>(n) * static_cast<std::size_t>(num_cols), seed);
  } else if (kind == TestMatrixKind::Rademacher) {
    fill_rademacher_splitmix64(dst.data() + col_start * n,
                               static_cast<std::size_t>(n) * static_cast<std::size_t>(num_cols),
                               seed, 1.0 / std::sqrt(static_cast<double>(num_cols)));
  } else {
    HybridSketch om(n, num_cols, c_factor, seed);
    dst.middleCols(col_start, num_cols) = om.dense();
  }
}

// Thin QR returning Q (n x cols) and upper-triangular R (cols x cols); CholQR2 when well-conditioned.
inline void thin_qr(const Eigen::Ref<const MatrixXd>& M, MatrixXd& Q_out, MatrixXd& R_out) {
  const Index rows = M.rows(), cols = M.cols();
  if (rows >= 2 * cols && cols >= 2) {
    MatrixXd Qc = M;
    MatrixXd Rc(cols, cols);
    if (cholqr2_inplace(Qc, &Rc)) {
      Q_out = std::move(Qc);
      R_out = std::move(Rc);
      return;
    }
  }
  Eigen::HouseholderQR<MatrixXd> qr(M);
  Q_out = qr.householderQ() * MatrixXd::Identity(rows, cols);
  R_out = MatrixXd::Zero(cols, cols);
  const Index top = std::min(rows, cols);
  R_out.topRows(top) = qr.matrixQR().topRows(top).triangularView<Eigen::Upper>();
}

constexpr std::uint64_t kWarmSketchSalt = 0xA24BAED4963EE407ULL;  // random columns of a warm start
constexpr std::uint64_t kWarmProbeSalt = 0x9FB21C651E98DF25ULL;   // its certificate probes

// Hash of the values and their positions (-0.0 counts as 0.0). engine.py computes the same one.
inline std::uint64_t matrix_hash(const Eigen::Ref<const MatrixXd>& M) {
  std::uint64_t hash = 0, i = 0;
  for (Index c = 0; c < M.cols(); ++c)
    for (Index r = 0; r < M.rows(); ++r) {
      const double v = M(r, c) == 0.0 ? 0.0 : M(r, c);
      std::uint64_t bits;
      std::memcpy(&bits, &v, sizeof bits);
      hash ^= splitmix64(bits ^ splitmix64(i++));
    }
  return hash;
}

// Orthonormal basis of span(Z), leaving out zero columns and columns that depend on the others.
// Each column is scaled first, so their sizes do not matter.
inline MatrixXd span_basis(const Eigen::Ref<const MatrixXd>& Z) {
  MatrixXd M(Z.rows(), Z.cols());
  Index keep = 0;
  for (Index j = 0; j < Z.cols(); ++j) {
    const double peak = Z.rows() > 0 ? Z.col(j).cwiseAbs().maxCoeff() : 0.0;
    if (!(peak > 0.0)) continue;
    M.col(keep) = Z.col(j) / peak;
    M.col(keep) /= M.col(keep).norm();
    ++keep;
  }
  if (keep == 0) return MatrixXd(Z.rows(), 0);
  Eigen::ColPivHouseholderQR<MatrixXd> qr(M.leftCols(keep));
  qr.setThreshold(1e-10);
  return qr.householderQ() * MatrixXd::Identity(Z.rows(), qr.rank());
}

// Orthonormalizes cols of Z (n x cols) against K[:, :k_filled] with 2-stage SplitMix64 rank-drop guards.
inline void guarded_orth_against(MatrixXd& Z, const MatrixXd& K, Index k_filled, double tol,
                                 std::uint64_t base_salt, MatrixXd& Q_out) {
  const Index n = Z.rows(), cols = Z.cols();
  const Index max_orth = std::min(cols, n - k_filled);
  // Mixed first: base_salt ^ (counter * constant) can cancel to the user's seed.
  const std::uint64_t base = mix_seed(base_salt);
  std::uint64_t salt_ctr = 1;

  auto project_out_K = [&](Eigen::Ref<MatrixXd> B) {
    if (k_filled > 0) {
      for (int p = 0; p < 2; ++p) {
        MatrixXd proj = K.leftCols(k_filled).transpose() * B;
        B.noalias() -= K.leftCols(k_filled) * proj;
      }
    }
  };

  // Pre-QR guard: replace columns with ||Z[:, j]||_2 <= tol
  for (Index j = 0; j < max_orth; ++j) {
    if (Z.col(j).norm() <= tol) {
      fill_gaussian_splitmix64(Z.col(j).data(), static_cast<std::size_t>(n),
                               mix_seed(base, salt_ctr++ * 0x9E3779B97F4A7C15ULL));
      project_out_K(Z.col(j));
    }
  }

  MatrixXd R;
  thin_qr(Z, Q_out, R);

  // Post-QR guard: check |R[j, j]| <= tol for j < max_orth
  bool need_reqr = false;
  for (Index j = 0; j < max_orth; ++j) {
    if (std::abs(R(j, j)) <= tol) {
      fill_gaussian_splitmix64(Q_out.col(j).data(), static_cast<std::size_t>(n),
                               mix_seed(base, salt_ctr++ * 0xBF58476D1CE4E5B9ULL));
      project_out_K(Q_out.col(j));
      need_reqr = true;
    }
  }
  if (need_reqr) {
    thin_qr(Q_out, Q_out, R);
  }

  // Re-orthonormalize Q_out against K[:, :k_filled] so ||K^T Q_out|| < 1e-15 even after small R(j,j) scaling
  if (k_filled > 0 && max_orth > 0) {
    project_out_K(Q_out.leftCols(max_orth));
    MatrixXd Q_pol, R_pol;
    thin_qr(Q_out.leftCols(max_orth), Q_pol, R_pol);
    bool deg = false;
    for (Index j = 0; j < max_orth; ++j) {
      if (std::abs(R_pol(j, j)) <= 1e-12) {
        fill_gaussian_splitmix64(Q_pol.col(j).data(), static_cast<std::size_t>(n),
                                 mix_seed(base, salt_ctr++ * 0x94D049BB133111EBULL));
        project_out_K(Q_pol.col(j));
        deg = true;
      }
    }
    if (deg) {
      project_out_K(Q_pol);
      thin_qr(Q_pol, Q_pol, R_pol);
    }
    Q_out.leftCols(max_orth) = Q_pol;
  }
}

// Condition-safe left singular vector construction from W_u = A * V (m x k) and S (k).
inline MatrixXd build_condition_safe_u(MatrixXd& W_u, const VectorXd& S, Index m, Index n,
                                       std::uint64_t seed) {
  const Index k = S.size();
  MatrixXd U(m, k);
  const double s0 = (k > 0) ? S(0) : 0.0;
  const double abs_floor = 1e-15 * s0;
  std::uint64_t salt_ctr = 1;

  for (Index j = 0; j < k; ++j) {
    const double pre_nrm = W_u.col(j).norm();
    if (j > 0) {
      for (int p = 0; p < 2; ++p) {
        VectorXd proj = U.leftCols(j).transpose() * W_u.col(j);
        W_u.col(j).noalias() -= U.leftCols(j) * proj;
      }
    }
    const double nrm = W_u.col(j).norm();
    if (s0 <= 0.0 || S(j) <= abs_floor || nrm <= abs_floor || nrm <= 1e-13 * pre_nrm) {
      for (int attempt = 0; attempt < 4; ++attempt) {
        fill_gaussian_splitmix64(U.col(j).data(), static_cast<std::size_t>(m),
                                 seed ^ 0xD1B54A32D192ED03ULL ^ (salt_ctr++ * 0x9E3779B97F4A7C15ULL));
        if (j > 0) {
          for (int p = 0; p < 2; ++p) {
            VectorXd proj = U.leftCols(j).transpose() * U.col(j);
            U.col(j).noalias() -= U.leftCols(j) * proj;
          }
        }
        const double gn = U.col(j).norm();
        if (gn > 1e-12) {
          U.col(j) /= gn;
          break;
        }
      }
    } else {
      U.col(j) = W_u.col(j) / nrm;
      if (j > 0 && nrm < 1e-4 * pre_nrm) {
        VectorXd proj = U.leftCols(j).transpose() * U.col(j);
        U.col(j).noalias() -= U.leftCols(j) * proj;
        const double gn = U.col(j).norm();
        if (gn > 0.0) U.col(j) /= gn;
      }
    }
  }
  (void)n;
  return U;
}

// Largest |entry| of a view, and f(A / s) on an owning copy. Only matrices whose squares are unsafe pay for it.
template <typename IT, typename ValT>
double op_peak(const CsrMatView<IT, ValT>& A) {
  double peak = 0.0;
  for (std::size_t p = 0; p < A.nnz; ++p) peak = std::max(peak, std::abs(static_cast<double>(A.data[p])));
  return peak;
}
template <typename Scalar>
double op_peak(const StridedDenseView<Scalar>& A) {
  double peak = 0.0;
  for (Index i = 0; i < A.m; ++i)
    for (Index j = 0; j < A.n; ++j)
      peak = std::max(peak, std::abs(static_cast<double>(A.data[i * A.row_stride + j * A.col_stride])));
  return peak;
}
inline double op_peak(const MatrixXd& A) { return peak_abs(A); }
inline double op_peak(const SpMat& A) {
  double peak = 0.0;
  for (Index j = 0; j < A.outerSize(); ++j)
    for (SpMat::InnerIterator it(A, j); it; ++it) peak = std::max(peak, std::abs(it.value()));
  return peak;
}

template <typename IT, typename ValT, class Fn>
auto op_divided(const CsrMatView<IT, ValT>& A, double s, Fn&& f) {
  std::vector<double> data(A.nnz);
  for (std::size_t p = 0; p < A.nnz; ++p) data[p] = static_cast<double>(A.data[p]) / s;
  return f(CsrMatView<IT, double>{A.m, A.n, A.indptr, A.indices, data.data(), A.nnz});
}
template <typename Scalar, class Fn>
auto op_divided(const StridedDenseView<Scalar>& A, double s, Fn&& f) {
  MatrixXd M(A.m, A.n);
  for (Index j = 0; j < A.n; ++j)
    for (Index i = 0; i < A.m; ++i)
      M(i, j) = static_cast<double>(A.data[i * A.row_stride + j * A.col_stride]) / s;
  return f(StridedDenseView<double>{M.data(), A.m, A.n, 1, A.m});
}
template <class Fn>
auto op_divided(const MatrixXd& A, double s, Fn&& f) {
  const MatrixXd M = A / s;
  return f(M);
}
template <class Fn>
auto op_divided(const SpMat& A, double s, Fn&& f) {
  const SpMat M = A / s;
  return f(M);
}

// block_krylov_svd below, for entries whose squares are safe. S = inf reports an overflow.
template <class MatView>
SvdResult block_krylov_svd_unscaled(const MatView& A, const BlockKrylovOptions& opts,
                                    const Eigen::Ref<const MatrixXd>* seed_V,
                                    const VectorXd* col_mean) {
  const Index m = A.rows(), n = A.cols();
  if (m < 1 || n < 1) throw std::invalid_argument("block_krylov_svd: m and n must be >= 1");
  if (opts.rank < 1) throw std::invalid_argument("block_krylov_svd: rank must be >= 1");
  if (opts.oversample < 0) throw std::invalid_argument("block_krylov_svd: oversample must be >= 0");
  if (opts.power_iters < 0) throw std::invalid_argument("block_krylov_svd: power_iters must be >= 0");
  if (col_mean != nullptr) {
    if (col_mean->size() != n)
      throw std::invalid_argument("block_krylov_svd: col_mean length must equal n");
    if (!col_mean->allFinite())
      throw std::invalid_argument("block_krylov_svd: col_mean must be finite");
  }

  const Index min_mn = std::min(m, n);
  const Index k_out = std::min<Index>(opts.rank, min_mn);
  const Index l = std::min<Index>(opts.rank + opts.oversample, min_mn);
  const int q = opts.power_iters;
  const bool has_seed = (seed_V != nullptr && seed_V->cols() > 0);
  if (seed_V != nullptr && seed_V->rows() != n)
    throw std::invalid_argument("block_krylov_svd: seed_V rows must equal n");

  // Build initial orthonormal Q (n x l)
  MatrixXd Q_init(n, l);
  Index k0 = 0;
  if (has_seed) {
    k0 = std::min<Index>(seed_V->cols(), l);
    Q_init.leftCols(k0) = seed_V->leftCols(k0);
  }
  if (k0 < l) {
    detail::fill_test_columns(Q_init, k0, l - k0, opts.test_matrix, opts.c_factor,
                              has_seed ? (opts.seed ^ 0x5EED5EED5EED5EEDULL) : opts.seed);
  }
  // Orthonormalize Q_init directly with rank-drop guard (no dead pre-QR).
  MatrixXd Q;
  MatrixXd K_empty(n, 0);
  detail::guarded_orth_against(Q_init, K_empty, 0, 1e-13, opts.seed ^ 0xA1B2C3D4E5F60718ULL, Q);

  const Index blocks = (opts.method == SolverMethod::Krylov)
                           ? std::max<Index>(1, static_cast<Index>(q) + (has_seed ? 1 : 0))
                           : static_cast<Index>(has_seed ? 2 : 1);
  const Index K_cap = std::min<Index>(blocks * l, min_mn);
  MatrixXd K(n, K_cap);
  Index k_filled = 0;

  if (has_seed || q == 0) {
    const Index take0 = std::min<Index>(l, K_cap);
    K.leftCols(take0) = Q.leftCols(take0);
    k_filled = take0;
  }

  double frob_A_sq = -1.0;
  MatrixXd Z(n, l);
  MatrixXd Q_next(n, l);

  for (int t = 0; t < q; ++t) {
    if (opts.method == SolverMethod::Krylov && k_filled >= K_cap) break;
    double step_frob_sq = 0.0;
    detail::op_fused_ata(A, Q, Z, (t == 0) ? &step_frob_sq : nullptr, col_mean);
    if (t == 0) {
      frob_A_sq = step_frob_sq;
      if (frob_A_sq == 0.0) {
        SvdResult zero_res;
        if (opts.compute_u) zero_res.U = MatrixXd::Identity(m, k_out);
        zero_res.S = VectorXd::Zero(k_out);
        zero_res.V = MatrixXd::Identity(n, k_out);
        return zero_res;
      }
    }
    const double tol = 1e-13 * frob_A_sq;
    const std::uint64_t step_salt =
        opts.seed ^ (static_cast<std::uint64_t>(t + 1) * 0x9E3779B97F4A7C15ULL);

    if (opts.method == SolverMethod::Krylov) {
      if (k_filled >= K_cap) break;
      if (k_filled > 0) {
        for (int p = 0; p < 2; ++p) {
          MatrixXd proj = K.leftCols(k_filled).transpose() * Z;
          Z.noalias() -= K.leftCols(k_filled) * proj;
        }
        if (Z.norm() <= tol) break;
      }
      detail::guarded_orth_against(Z, K, k_filled, tol, step_salt, Q_next);
      const Index take = std::min<Index>(l, K_cap - k_filled);
      K.middleCols(k_filled, take) = Q_next.leftCols(take);
      k_filled += take;
      Q = Q_next;
    } else {
      detail::guarded_orth_against(Z, K_empty, 0, tol, step_salt, Q_next);
      Q = Q_next;
    }
  }

  if (opts.method == SolverMethod::Subspace && q > 0) {
    if (has_seed && k_filled < K_cap) {
      MatrixXd Z_sub = Q;
      for (int p = 0; p < 2; ++p) {
        MatrixXd proj = K.leftCols(k_filled).transpose() * Z_sub;
        Z_sub.noalias() -= K.leftCols(k_filled) * proj;
      }
      const double sub_tol = 1e-13;
      if (Z_sub.norm() > sub_tol) {
        detail::guarded_orth_against(Z_sub, K, k_filled, sub_tol, opts.seed ^ 0x7777ULL, Q_next);
        const Index take = std::min<Index>(l, K_cap - k_filled);
        K.middleCols(k_filled, take) = Q_next.leftCols(take);
        k_filled += take;
      }
    } else if (!has_seed) {
      const Index take = std::min<Index>(l, K_cap);
      K.leftCols(take) = Q.leftCols(take);
      k_filled = take;
    }
  }

  if (frob_A_sq < 0.0) {
    // q == 0 path: check if A is identically zero during TSQR
    frob_A_sq = 0.0;
  }

  const auto K_used = K.leftCols(k_filled);
  const Index Ks = k_filled;

  // Bounded O(P * Ks^2) deterministic Super-Block Tree TSQR via thread_pool.hpp.
  const Index row_tile = std::max<Index>(256, 2 * Ks);
  const Index num_blocks = (m + row_tile - 1) / row_tile;
  const int nthreads = std::max(1, get_num_threads());
  const Index P = std::min<Index>(static_cast<Index>(nthreads), num_blocks);
  std::vector<MatrixXd> R_local(static_cast<std::size_t>(P));
  detail::parallel_for(static_cast<int>(P), [&](int pi) {
    const Index p = static_cast<Index>(pi);
    const Index b_begin = (p * num_blocks) / P;
    const Index b_end = ((p + 1) * num_blocks) / P;
    MatrixXd R_loc(0, Ks);
    MatrixXd stacked;
    for (Index b = b_begin; b < b_end; ++b) {
      const Index r0 = b * row_tile;
      const Index mr = std::min<Index>(row_tile, m - r0);
      MatrixXd Wi = detail::op_row_block_matmul(A, r0, mr, K_used, col_mean);
      MatrixXd Ri;
      if (mr > Ks) {
        Eigen::HouseholderQR<MatrixXd> qr_w(Wi);
        Ri = qr_w.matrixQR().topRows(Ks).triangularView<Eigen::Upper>();
      } else {
        Ri = std::move(Wi);
      }
      if (R_loc.rows() == 0) {
        if (mr > Ks) {
          R_loc = std::move(Ri);
        } else {
          Eigen::HouseholderQR<MatrixXd> qr_r(Ri);
          const Index keep = std::min<Index>(Ri.rows(), Ks);
          R_loc = qr_r.matrixQR().topRows(keep).triangularView<Eigen::Upper>();
        }
      } else {
        stacked.resize(R_loc.rows() + Ri.rows(), Ks);
        stacked.topRows(R_loc.rows()) = R_loc;
        stacked.bottomRows(Ri.rows()) = Ri;
        Eigen::HouseholderQR<MatrixXd> qr_s(stacked);
        const Index keep = std::min<Index>(stacked.rows(), Ks);
        R_loc = qr_s.matrixQR().topRows(keep).triangularView<Eigen::Upper>();
      }
    }
    R_local[static_cast<std::size_t>(p)] = std::move(R_loc);
  });
  for (Index stride = 1; stride < P; stride *= 2) {
    const Index pair_step = stride * 2;
    const Index n_pairs = (P + pair_step - 1) / pair_step;
    detail::parallel_for(static_cast<int>(n_pairs), [&](int pair_idx) {
      const Index p = static_cast<Index>(pair_idx) * pair_step;
      if (p + stride >= P) return;
      MatrixXd& Ra = R_local[static_cast<std::size_t>(p)];
      const MatrixXd& Rb = R_local[static_cast<std::size_t>(p + stride)];
      MatrixXd stacked(Ra.rows() + Rb.rows(), Ks);
      stacked.topRows(Ra.rows()) = Ra;
      stacked.bottomRows(Rb.rows()) = Rb;
      Eigen::HouseholderQR<MatrixXd> qr_s(stacked);
      const Index keep = std::min<Index>(stacked.rows(), Ks);
      Ra = qr_s.matrixQR().topRows(keep).triangularView<Eigen::Upper>();
    });
  }
  MatrixXd R_acc = std::move(R_local[0]);
  if (!R_acc.allFinite()) {
    SvdResult overflowed;
    overflowed.S = VectorXd::Constant(k_out, std::numeric_limits<double>::infinity());
    return overflowed;
  }

  VectorXd sv_r;
  MatrixXd u_r, v_r;
  detail::compute_thin_svd(R_acc, sv_r, u_r, v_r);
  const Index k_eff = std::min<Index>(k_out, sv_r.size());
  SvdResult res;
  res.S = VectorXd::Zero(k_out);
  res.S.head(k_eff) = sv_r.head(k_eff);

  if (res.S.size() > 0 && res.S(0) == 0.0) {
    if (opts.compute_u) res.U = MatrixXd::Identity(m, k_out);
    res.V = MatrixXd::Identity(n, k_out);
    return res;
  }

  res.V = MatrixXd::Zero(n, k_out);
  res.V.leftCols(k_eff).noalias() = K_used * v_r.leftCols(k_eff);
  if (k_eff < k_out) {
    // Complete remaining columns of V orthonormally if Ks < k_out
    MatrixXd Z_rem(n, k_out - k_eff);
    detail::fill_gaussian_splitmix64(Z_rem.data(), static_cast<std::size_t>(Z_rem.size()),
                                     opts.seed ^ 0x33333333ULL);
    for (int p = 0; p < 2; ++p) {
      MatrixXd proj = res.V.leftCols(k_eff).transpose() * Z_rem;
      Z_rem.noalias() -= res.V.leftCols(k_eff) * proj;
    }
    MatrixXd Q_rem;
    detail::guarded_orth_against(Z_rem, res.V, k_eff, 1e-13, opts.seed ^ 0x44444444ULL, Q_rem);
    res.V.rightCols(k_out - k_eff) = Q_rem;
  }

  if (opts.compute_u) {
    MatrixXd W_u(m, k_out);
    for (Index r0 = 0; r0 < m; r0 += row_tile) {
      const Index mr = std::min<Index>(row_tile, m - r0);
      W_u.middleRows(r0, mr) = detail::op_row_block_matmul(A, r0, mr, res.V, col_mean);
    }
    res.U = detail::build_condition_safe_u(W_u, res.S, m, n, opts.seed);
  }
  return res;
}

}  // namespace detail

// Top singular triplets of A, or of A - 1 * col_mean^T, by Block Krylov / subspace iteration and TSQR.
template <class MatView>
SvdResult block_krylov_svd(const MatView& A, const BlockKrylovOptions& opts,
                           const Eigen::Ref<const MatrixXd>* seed_V = nullptr,
                           const VectorXd* col_mean = nullptr) {
  SvdResult res = detail::block_krylov_svd_unscaled(A, opts, seed_V, col_mean);
  // The solver squares entries of A. sigma_1 bounds the largest one, so it shows at no cost when
  // squares may have overflowed or vanished; only then scan A and solve for A / s.
  if (res.S(0) >= 1.0 / detail::kSafeScale && res.S(0) <= detail::kSafeScale) return res;
  const double s = detail::safe_pow2_scale(
      std::max(detail::op_peak(A), col_mean != nullptr ? detail::peak_abs(*col_mean) : 0.0));
  if (s == 1.0) return res;
  VectorXd mean;
  if (col_mean != nullptr) mean = *col_mean / s;
  res = detail::op_divided(A, s, [&](const auto& As) {
    return detail::block_krylov_svd_unscaled(As, opts, seed_V, col_mean != nullptr ? &mean : nullptr);
  });
  res.S *= s;
  return res;
}

// ---------------------------------------------------------------------------
// Warm start of block_krylov_svd from a right basis V_init, such as the V of an earlier solve.
// V_init is never trusted: at least kWarmSafetyCols fresh random columns always join the block, so a
// stale or rank-deficient V_init cannot confine the search. The hash of V_init goes into both seeds,
// so neither those columns nor the certificate probes can be aligned with it in advance.
// ---------------------------------------------------------------------------
constexpr Index kWarmSafetyCols = 4;

struct WarmStart {
  MatrixXd V;                          // pass as seed_V. No columns: nothing usable, so start cold
  BlockKrylovOptions opts;             // pass as opts
  std::uint64_t certificate_seed = 0;  // pass as the seed of residual_norm_estimate[_right]
};

inline WarmStart warm_start(const Eigen::Ref<const MatrixXd>& V_init, const BlockKrylovOptions& opts,
                            Index m, Index n) {
  if (V_init.rows() != n) throw std::invalid_argument("warm_start: V_init must have n rows");
  if (!V_init.allFinite()) throw std::invalid_argument("warm_start: V_init has non-finite values");
  if (opts.rank < 1 || opts.oversample < 0)
    throw std::invalid_argument("warm_start: rank must be >= 1 and oversample >= 0");
  WarmStart w;
  w.opts = opts;
  w.opts.oversample = std::max(opts.oversample, kWarmSafetyCols);
  const Index width = std::min<Index>(opts.rank + w.opts.oversample, std::min(m, n));
  const Index used = std::min<Index>(std::min<Index>(V_init.cols(), opts.rank),
                                     std::max<Index>(0, width - kWarmSafetyCols));
  w.V = detail::span_basis(V_init.leftCols(used));
  const std::uint64_t hash = detail::matrix_hash(V_init);
  w.opts.seed = detail::mix_seed(detail::mix_seed(opts.seed, detail::kWarmSketchSalt), hash);
  w.certificate_seed = detail::mix_seed(detail::mix_seed(opts.seed, detail::kWarmProbeSalt), hash);
  return w;
}

namespace detail {

template <class MatT>
auto op_matmul(const MatT& A, const Eigen::Ref<const MatrixXd>& B)
    -> decltype(A.matmul(B)) {
  return A.matmul(B);
}
template <class MatT>
auto op_matmul(const MatT& A, const Eigen::Ref<const MatrixXd>& B)
    -> decltype(MatrixXd(A * B)) {
  return MatrixXd(A * B);
}

template <class MatT>
auto op_rmatmul(const MatT& A, const Eigen::Ref<const MatrixXd>& B)
    -> decltype(A.rmatmul(B)) {
  return A.rmatmul(B);
}
template <class MatT>
auto op_rmatmul(const MatT& A, const Eigen::Ref<const MatrixXd>& B)
    -> decltype(MatrixXd(A.transpose() * B)) {
  return MatrixXd(A.transpose() * B);
}

template <class MatT>
auto op_sketch_apply(const HybridSketch& om, const MatT& A)
    -> decltype(om.apply(A)) {
  return om.apply(A);
}
template <typename IT, typename ValT>
MatrixXd op_sketch_apply(const HybridSketch& om, const CsrMatView<IT, ValT>& A) {
  if (A.cols() != om.in_dim())
    throw std::invalid_argument("HybridSketch::apply: A.cols() != n");
  return om.apply_csr(A.m, A.indptr, A.indices, A.data, A.nnz);
}
template <typename Scalar>
MatrixXd op_sketch_apply(const HybridSketch& om, const StridedDenseView<Scalar>& A) {
  if (A.cols() != om.in_dim())
    throw std::invalid_argument("HybridSketch::apply: A.cols() != n");
  MatrixXd Yt = MatrixXd::Zero(om.out_dim(), A.m);
  om.apply_subblock_right<Scalar>(
      A.data, A.m, A.n, A.row_stride, A.col_stride, 0, 1.0, Yt.data(), om.out_dim());
  return Yt.transpose();
}

inline MatrixXd gaussian_vector(Index n, std::uint64_t seed) {
  MatrixXd x(n, 1);
  fill_gaussian_splitmix64(x.data(), static_cast<std::size_t>(n), seed);
  return x;
}

// Largest singular value of an operator by power iteration from x. ||M^T M x|| is at the square of
// M's scale, which overflows or reads as 0 near 1e+-154, so each half step is normalized.
template <class Mul, class MulT>
double power_sigma(Mul&& mul, MulT&& mul_t, MatrixXd x, int iters) {
  double sigma = 0.0;
  double nx = x.col(0).stableNorm();
  for (int i = 0; i < iters && nx > 0.0; ++i) {
    x /= nx;
    MatrixXd y = mul(x);
    const double ny = y.col(0).stableNorm();
    if (ny == 0.0) break;
    y /= ny;
    x = mul_t(y);
    nx = x.col(0).stableNorm();
    if (nx == 0.0) break;
    sigma = std::sqrt(ny) * std::sqrt(nx);
  }
  return sigma;
}

}  // namespace detail

// ---------------------------------------------------------------------------
// Two-pass randomized SVD (HMT sec 4.5 + 5.1) with the hybrid test matrix.
// MatT: Eigen::MatrixXd, hsk::SpMat, CsrMatView<IT, ValT>, or StridedDenseView<Scalar>.
// ---------------------------------------------------------------------------
struct RsvdOptions {
  Index rank = 20;
  Index oversample = 10;
  int power_iters = 1;       // 0 for fast-decaying spectra; 1-2 for slow decay / noisy data
  double c_factor = 8.0;     // CountSketch width = nextpow2(c_factor * l)
  std::uint64_t seed = 42;
};

template <class MatT>
SvdResult rsvd(const MatT& A, const RsvdOptions& o = RsvdOptions()) {
  const Index m = A.rows(), n = A.cols();
  const Index l = std::min<Index>(o.rank + o.oversample, std::min(m, n));
  HybridSketch om(n, l, o.c_factor, o.seed);
  MatrixXd Q = detail::orth(detail::op_sketch_apply(om, A));
  for (int i = 0; i < o.power_iters; ++i) {              // re-orthonormalized for stability
    MatrixXd Z = detail::orth(detail::op_rmatmul(A, Q));
    Q = detail::orth(detail::op_matmul(A, Z));
  }
  MatrixXd Bt = detail::op_rmatmul(A, Q);                // n x l  (= (Q^T A)^T)
  return detail::svd_from_Bt(Q, Bt, o.rank);
}

// Certified error: with probability >= 1 - 10^-r,
//   ||A - Q Q^T A||_2 <= 10 sqrt(2/pi) * max_i ||(I - Q Q^T) A g_i||      (HMT eq. 4.3)
// (rigorous but conservative on noisy data; see residual_spectral_estimate for a tight estimate)
// `seed` is mixed first, so it may equal the seed that produced Q: probes inside range(Q) would
// certify any error as ~0.
template <class MatT>
double residual_norm_estimate(const MatT& A, const MatrixXd& Q, int r = 10,
                              std::uint64_t seed = 7) {
  if (r < 1) throw std::invalid_argument("residual_norm_estimate: r must be >= 1");
  if (A.rows() == 0 || A.cols() == 0) return 0.0;
  MatrixXd G(A.cols(), r);
  detail::fill_gaussian_splitmix64(G.data(), static_cast<std::size_t>(G.size()),
                                   detail::mix_seed(seed, detail::kCertificateSalt));
  MatrixXd AG = detail::op_matmul(A, G);
  if (Q.cols() > 0) {
    MatrixXd T = Q.transpose() * AG;
    AG.noalias() -= Q * T;
  }
  constexpr double kSqrt2OverPi = 0.7978845608028654;
  return 10.0 * kSqrt2OverPi * AG.colwise().stableNorm().maxCoeff();
}

// Right-space certified error ||A (I - V V^T)||_2 when compute_u == false.
template <class MatT>
double residual_norm_estimate_right(const MatT& A, const MatrixXd& V, int r = 10,
                                    std::uint64_t seed = 7) {
  if (r < 1) throw std::invalid_argument("residual_norm_estimate: r must be >= 1");
  if (A.rows() == 0 || A.cols() == 0) return 0.0;
  MatrixXd G(A.cols(), r);
  detail::fill_gaussian_splitmix64(G.data(), static_cast<std::size_t>(G.size()),
                                   detail::mix_seed(seed, detail::kCertificateSalt));
  if (V.cols() > 0) {
    MatrixXd T = V.transpose() * G;
    G.noalias() -= V * T;
  }
  MatrixXd AG = detail::op_matmul(A, G);
  constexpr double kSqrt2OverPi = 0.7978845608028654;
  return 10.0 * kSqrt2OverPi * AG.colwise().stableNorm().maxCoeff();
}

// Power-iteration estimate of ||(I - QQ^T) A||_2. Tight in practice, converges from below,
// carries no guarantee. As above, `seed` may equal the seed that produced Q.
template <class MatT>
double residual_spectral_estimate(const MatT& A, const MatrixXd& Q, int iters = 20,
                                  std::uint64_t seed = 11) {
  if (iters < 1) throw std::invalid_argument("residual_spectral_estimate: iters must be >= 1");
  if (A.rows() == 0 || A.cols() == 0) return 0.0;
  return detail::power_sigma(
      [&](const MatrixXd& v) {
        MatrixXd y = detail::op_matmul(A, v);
        if (Q.cols() > 0) y.noalias() -= Q * (Q.transpose() * y);
        return y;
      },
      [&](const MatrixXd& v) { return detail::op_rmatmul(A, v); },
      detail::gaussian_vector(A.cols(), detail::mix_seed(seed, detail::kSpectralSalt)), iters);
}

// Power-iteration estimate of ||A (I - V V^T)||_2 when compute_u == false.
// Supports dense (MatrixXd, StridedDenseView), sparse (SpMat, CsrMatView), and optional col_mean.
template <class MatT>
double residual_spectral_estimate_right(const MatT& A, const MatrixXd& V, int iters = 20,
                                        std::uint64_t seed = 11,
                                        const VectorXd* col_mean = nullptr) {
  if (iters < 1) throw std::invalid_argument("residual_spectral_estimate: iters must be >= 1");
  if (A.rows() == 0 || A.cols() == 0) return 0.0;
  if (V.cols() > 0 && V.rows() != A.cols())
    throw std::invalid_argument("residual_spectral_estimate_right: V rows must equal A.cols()");
  if (col_mean != nullptr) {
    if (col_mean->size() != A.cols())
      throw std::invalid_argument("residual_spectral_estimate_right: col_mean length must equal A.cols()");
    if (!col_mean->allFinite())
      throw std::invalid_argument("residual_spectral_estimate_right: col_mean must be finite");
  }
  auto project_out_V = [&](MatrixXd v) {
    if (V.cols() > 0)
      for (int p = 0; p < 2; ++p) v.noalias() -= V * (V.transpose() * v);
    return v;
  };
  MatrixXd x = project_out_V(
      detail::gaussian_vector(A.cols(), detail::mix_seed(seed, detail::kSpectralSalt)));
  if (col_mean == nullptr) {
    return detail::power_sigma(
        [&](const MatrixXd& v) { return detail::op_matmul(A, v); },
        [&](const MatrixXd& v) { return project_out_V(detail::op_rmatmul(A, v)); }, std::move(x), iters);
  }
  // Centered products only exist fused, (A - 1*mu^T)^T (A - 1*mu^T) x, to avoid cancellation. That is
  // at the square of A's scale, so work on A / s when squares are unsafe.
  const double s = detail::safe_pow2_scale(std::max(detail::op_peak(A), detail::peak_abs(*col_mean)));
  if (s != 1.0) {
    const VectorXd mean = *col_mean / s;
    return s * detail::op_divided(A, s, [&](const auto& As) {
      return residual_spectral_estimate_right(As, V, iters, seed, &mean);
    });
  }
  double sigma = 0.0;
  double nx = x.norm();
  MatrixXd z(A.cols(), 1);
  for (int i = 0; i < iters && nx > 0.0; ++i) {
    x /= nx;
    detail::op_fused_ata(A, x, z, nullptr, col_mean);
    x = project_out_V(z);
    nx = x.norm();
    if (nx > 0.0) sigma = std::sqrt(nx);
  }
  return sigma;
}

template <class MatT>
double spectral_norm_estimate(const MatT& A, int iters = 12, std::uint64_t seed = 3) {
  if (iters < 1) throw std::invalid_argument("spectral_norm_estimate: iters must be >= 1");
  if (A.rows() == 0 || A.cols() == 0) return 0.0;
  return detail::power_sigma([&](const MatrixXd& v) { return detail::op_matmul(A, v); },
                             [&](const MatrixXd& v) { return detail::op_rmatmul(A, v); },
                             detail::gaussian_vector(A.cols(), seed), iters);
}

// Doubles the rank until the residual estimate <= rel_tol * ||A||_2 (or rigorous bound if requested).
template <class MatT>
SvdResult adaptive_rsvd(const MatT& A, double rel_tol, Index max_rank,
                        RsvdOptions o = RsvdOptions(), double* residual_est = nullptr,
                        bool rigorous = false) {
  const double target = rel_tol * spectral_norm_estimate(A);
  const Index kmax = std::min<Index>(max_rank, std::min(A.rows(), A.cols()));
  Index k = std::max<Index>(8, o.rank);
  for (;;) {
    o.rank = std::min(k, kmax);
    SvdResult r = rsvd(A, o);
    const double e = rigorous ? residual_norm_estimate(A, r.U, 10, o.seed)
                              : residual_spectral_estimate(A, r.U, 20, o.seed);
    if (e <= target || o.rank >= kmax) {
      if (residual_est) *residual_est = e;
      return r;
    }
    k *= 2;
  }
}

// ============================================================================
// Shared zero-copy Eigen::Map streaming helpers (used by StreamingLowRank and
// Wave C nanobind bindings) + bounded <= 16 MiB chunked CountSketch + fwht_soa8
// sparse ingestion.
// ============================================================================
namespace detail {

constexpr std::size_t kMaxOpTile = 196608;             // 3.0 MiB for 16-byte SparseBucketOp tile
constexpr std::size_t kMaxSlabTotalBytes = 12ULL << 20;  // keep total temp <= 16 MiB

struct SparseBucketOp {
  std::uint32_t col;
  std::uint32_t bucket;
  double val;
};

struct SlabSpan {
  Index c0;
  std::size_t begin;
  std::size_t end;
};

struct SlabExecPlan {
  Index slab_w;
  int t_use;
  std::size_t num_slabs;
  bool use_counts;
};

inline bool should_use_fwht_sparse(std::size_t nnz, Index out_dim, std::size_t N,
                                   std::size_t active_vecs) {
  if (nnz == 0 || active_vecs == 0 || N < 8) return false;
  if (static_cast<std::size_t>(HybridSketch::kSub) * N * sizeof(double) > (4ULL << 20))
    return false;
  if (N * sizeof(double) > (1ULL << 20)) return false;
  const double cost_explicit = static_cast<double>(nnz) * static_cast<double>(out_dim);
  const double cost_fwht =
      static_cast<double>(nnz) +
      0.25 * static_cast<double>(active_vecs) * static_cast<double>(N) *
          std::log2(static_cast<double>(N));
  return cost_explicit > cost_fwht;
}

inline SlabExecPlan make_slab_plan(Index target_dim, std::size_t N) {
  const std::size_t max_slab_cols = std::max<std::size_t>(
      8, std::min<std::size_t>(static_cast<std::size_t>(HybridSketch::kChunk),
                               (4ULL << 20) / (N * sizeof(double))));
  const Index slab_w = static_cast<Index>(
      std::min<std::size_t>(static_cast<std::size_t>(target_dim), max_slab_cols));
  const int max_t = std::max(1, get_num_threads());
  const std::size_t per_thread_b =
      static_cast<std::size_t>(slab_w) * N * sizeof(double) +
      static_cast<std::size_t>(HybridSketch::kSub) * N * sizeof(double) +
      static_cast<std::size_t>(slab_w) * (sizeof(Index) + 1);
  const int t_use =
      std::min<int>(max_t, std::max<int>(1, static_cast<int>(kMaxSlabTotalBytes / per_thread_b)));
  const std::size_t num_slabs =
      (static_cast<std::size_t>(target_dim) + static_cast<std::size_t>(slab_w) - 1) /
      static_cast<std::size_t>(slab_w);
  return SlabExecPlan{slab_w, t_use, num_slabs, num_slabs <= 65536};
}

inline void execute_slab_spans(const std::vector<SparseBucketOp>& ops,
                               const std::vector<SlabSpan>& spans,
                               const SlabExecPlan& plan, const HybridSketch& sk,
                               double* dst_base) {
  if (spans.empty()) return;
  const std::size_t N = sk.transform_size();
  const std::size_t slab_w_u = static_cast<std::size_t>(plan.slab_w);
  const Index n_spans = static_cast<Index>(spans.size());
  const int n_workers = static_cast<int>(std::min<Index>(static_cast<Index>(plan.t_use), n_spans));
  parallel_for(n_workers, [&](int tid) {
    std::vector<double> z_slab;
    std::vector<double> fwht_buf;
    std::vector<std::uint8_t> seen;
    std::vector<Index> active_lcols;
    for (Index si = static_cast<Index>(tid); si < n_spans; si += static_cast<Index>(n_workers)) {
      const SlabSpan sp = spans[static_cast<std::size_t>(si)];
      if (z_slab.empty()) {
        z_slab.assign(slab_w_u * N, 0.0);
        seen.assign(slab_w_u, 0);
        active_lcols.resize(slab_w_u);
      }
      Index n_act = 0;
      double* HSK_RESTRICT zs = z_slab.data();
      for (std::size_t k = sp.begin; k < sp.end; ++k) {
        const SparseBucketOp& op = ops[k];
        const Index lc = static_cast<Index>(op.col) - sp.c0;
        if (!seen[static_cast<std::size_t>(lc)]) {
          seen[static_cast<std::size_t>(lc)] = 1;
          active_lcols[static_cast<std::size_t>(n_act++)] = lc;
        }
        zs[static_cast<std::size_t>(lc) * N + op.bucket] += op.val;
      }
      sk.srht_cols_f64_kernel(zs, active_lcols.data(), active_lcols.data(), n_act, sp.c0,
                              dst_base, fwht_buf);
      for (Index a = 0; a < n_act; ++a) {
        const Index lc = active_lcols[static_cast<std::size_t>(a)];
        seen[static_cast<std::size_t>(lc)] = 0;
        std::fill_n(zs + static_cast<std::size_t>(lc) * N, N, 0.0);
      }
    }
  });
}

inline void sort_and_run_op_tile(std::vector<SparseBucketOp>& ops, const SlabExecPlan& plan,
                                 const HybridSketch& sk, double* dst_base) {
  if (ops.empty()) return;
  const Index slab_w = plan.slab_w;
  std::stable_sort(ops.begin(), ops.end(),
                   [slab_w](const SparseBucketOp& a, const SparseBucketOp& b) {
                     return (static_cast<Index>(a.col) / slab_w) <
                            (static_cast<Index>(b.col) / slab_w);
                   });
  std::vector<SlabSpan> spans;
  std::size_t cur = 0;
  while (cur < ops.size()) {
    const Index sid = static_cast<Index>(ops[cur].col) / slab_w;
    std::size_t nxt = cur + 1;
    while (nxt < ops.size() && (static_cast<Index>(ops[nxt].col) / slab_w) == sid) ++nxt;
    spans.push_back(SlabSpan{sid * slab_w, cur, nxt});
    cur = nxt;
  }
  execute_slab_spans(ops, spans, plan, sk, dst_base);
}

inline void prepare_count_spans(const SlabExecPlan& plan, std::vector<std::uint32_t>& offsets,
                                std::vector<SlabSpan>& spans) {
  std::uint32_t running = 0;
  for (std::size_t s = 0; s < plan.num_slabs; ++s) {
    const std::uint32_t cnt = offsets[s + 1];
    offsets[s] = running;
    running += cnt;
  }
  offsets[plan.num_slabs] = running;
  spans.clear();
  for (std::size_t s = 0; s < plan.num_slabs; ++s) {
    if (offsets[s] < offsets[s + 1]) {
      spans.push_back(SlabSpan{static_cast<Index>(s) * plan.slab_w, offsets[s], offsets[s + 1]});
    }
  }
}

template <typename IT, typename ValT>
void update_coo_slab_fwht(const IT* rows, const IT* cols, const ValT* vals, std::size_t count,
                          double scale, bool is_right, Index target_dim,
                          const HybridSketch& sk, double* dst_base) {
  const SlabExecPlan plan = make_slab_plan(target_dim, sk.transform_size());
  std::vector<SparseBucketOp> ops;
  std::vector<std::uint32_t> offsets;
  std::vector<SlabSpan> spans;
  const Index slab_w = plan.slab_w;
  for (std::size_t t0 = 0; t0 < count; t0 += kMaxOpTile) {
    const std::size_t t1 = std::min(count, t0 + kMaxOpTile);
    const std::size_t tile_n = t1 - t0;
    ops.resize(tile_n);
    if (plan.use_counts) {
      offsets.assign(plan.num_slabs + 1, 0);
      for (std::size_t k = t0; k < t1; ++k) {
        const Index tc = static_cast<Index>(is_right ? rows[k] : cols[k]);
        ++offsets[static_cast<std::size_t>(tc / slab_w) + 1];
      }
      prepare_count_spans(plan, offsets, spans);
      for (std::size_t k = t0; k < t1; ++k) {
        const Index tc = static_cast<Index>(is_right ? rows[k] : cols[k]);
        const Index oc = static_cast<Index>(is_right ? cols[k] : rows[k]);
        const auto loc = sk.locate(oc);
        const std::size_t dst_idx = offsets[static_cast<std::size_t>(tc / slab_w)]++;
        ops[dst_idx] = SparseBucketOp{
            static_cast<std::uint32_t>(tc), loc.bucket,
            loc.sigma * (static_cast<double>(vals[k]) * scale)};
      }
      execute_slab_spans(ops, spans, plan, sk, dst_base);
    } else {
      for (std::size_t k = t0; k < t1; ++k) {
        const Index tc = static_cast<Index>(is_right ? rows[k] : cols[k]);
        const Index oc = static_cast<Index>(is_right ? cols[k] : rows[k]);
        const auto loc = sk.locate(oc);
        ops[k - t0] = SparseBucketOp{
            static_cast<std::uint32_t>(tc), loc.bucket,
            loc.sigma * (static_cast<double>(vals[k]) * scale)};
      }
      sort_and_run_op_tile(ops, plan, sk, dst_base);
    }
  }
}

template <typename OuterIT, typename InnerIT, typename ValT>
void update_compressed_outer_slab_fwht(const OuterIT* outer, const InnerIT* inner,
                                       const ValT* data, Index outer_dim, Index inner_dim,
                                       std::size_t nnz, double scale, const HybridSketch& sk,
                                       double* dst_base) {
  const SlabExecPlan plan = make_slab_plan(inner_dim, sk.transform_size());
  std::vector<SparseBucketOp> ops;
  std::vector<std::uint32_t> offsets;
  std::vector<SlabSpan> spans;
  const Index slab_w = plan.slab_w;
  Index cur_outer = 0;
  std::size_t cur_p = 0;
  while (cur_p < nnz) {
    const std::size_t p_end = std::min(nnz, cur_p + kMaxOpTile);
    ops.resize(p_end - cur_p);
    if (plan.use_counts) {
      offsets.assign(plan.num_slabs + 1, 0);
      for (std::size_t p = cur_p; p < p_end; ++p) {
        ++offsets[static_cast<std::size_t>(static_cast<Index>(inner[p]) / slab_w) + 1];
      }
      prepare_count_spans(plan, offsets, spans);
    }
    std::size_t p = cur_p;
    while (p < p_end) {
      while (cur_outer < outer_dim &&
             static_cast<std::size_t>(outer[cur_outer + 1]) <= p) {
        ++cur_outer;
      }
      const std::size_t seg_end =
          std::min(p_end, static_cast<std::size_t>(outer[cur_outer + 1]));
      const auto loc = sk.locate(cur_outer);
      const double w_scale = loc.sigma * scale;
      for (; p < seg_end; ++p) {
        const Index tc = static_cast<Index>(inner[p]);
        const std::size_t dst_idx = plan.use_counts
                                      ? offsets[static_cast<std::size_t>(tc / slab_w)]++
                                      : (p - cur_p);
        ops[dst_idx] = SparseBucketOp{
            static_cast<std::uint32_t>(tc), loc.bucket,
            w_scale * static_cast<double>(data[p])};
      }
    }
    if (plan.use_counts) {
      execute_slab_spans(ops, spans, plan, sk, dst_base);
    } else {
      sort_and_run_op_tile(ops, plan, sk, dst_base);
    }
    cur_p = p_end;
  }
}

inline void prefetch_streaming_cols(const double* yt_ptr, const double* w_ptr,
                                    Index l, Index s, std::int64_t i, std::int64_t j) {
  const double* y = yt_ptr + static_cast<Index>(i) * l;
  const double* w = w_ptr + static_cast<Index>(j) * s;
  const Index ny = std::min<Index>(l, 32), nw = std::min<Index>(s, 32);
  for (Index t = 0; t < ny; t += 8) HSK_PREFETCH_W(y + t);
  for (Index t = 0; t < nw; t += 8) HSK_PREFETCH_W(w + t);
}

template <typename IT, typename ValT>
void validate_coo_inputs(Index m, Index n, const IT* rows, const IT* cols, const ValT* vals,
                         std::size_t count, double scale) {
  static_assert(std::is_integral<IT>::value, "update_coo: IT must be an integral type");
  static_assert(std::is_same<ValT, float>::value || std::is_same<ValT, double>::value,
                "update_coo: ValT must be float or double");
  if (!std::isfinite(scale))
    throw std::invalid_argument("update_coo: scale must be finite");
  if (count != 0 && (rows == nullptr || cols == nullptr || vals == nullptr))
    throw std::invalid_argument("update_coo: null input");
  for (std::size_t k = 0; k < count; ++k) {
    const std::int64_t r = static_cast<std::int64_t>(rows[k]);
    const std::int64_t c = static_cast<std::int64_t>(cols[k]);
    if (r < 0 || r >= m || c < 0 || c >= n)
      throw std::out_of_range("update_coo: index outside [0,m) x [0,n)");
    const double v = static_cast<double>(vals[k]);
    if (!std::isfinite(v) || !std::isfinite(v * scale))
      throw std::invalid_argument("update_coo: value must be finite");
  }
}

template <typename IT, typename ValT>
std::size_t validate_csr_inputs(Index m, Index n, const IT* indptr, const IT* indices,
                                const ValT* data, std::size_t nnz, double scale) {
  static_assert(std::is_integral<IT>::value, "update_csr: IT must be an integral type");
  static_assert(std::is_same<ValT, float>::value || std::is_same<ValT, double>::value,
                "update_csr: ValT must be float or double");
  if (!std::isfinite(scale))
    throw std::invalid_argument("update_csr: scale must be finite");
  if (indptr == nullptr || (nnz > 0 && (indices == nullptr || data == nullptr)))
    throw std::invalid_argument("update_csr: null input");
  if (indptr[0] != 0)
    throw std::invalid_argument("update_csr: indptr[0] must be 0");
  std::size_t active_rows = 0;
  for (Index i = 0; i < m; ++i) {
    if (indptr[i + 1] < indptr[i])
      throw std::invalid_argument("update_csr: indptr must be non-decreasing");
    if (indptr[i + 1] > indptr[i]) ++active_rows;
  }
  if (static_cast<std::int64_t>(indptr[m]) != static_cast<std::int64_t>(nnz))
    throw std::invalid_argument("update_csr: indptr[m] must equal nnz");
  for (std::size_t p = 0; p < nnz; ++p) {
    const std::int64_t col = static_cast<std::int64_t>(indices[p]);
    if (col < 0 || col >= n)
      throw std::out_of_range("update_csr: column index outside [0,n)");
    const double v = static_cast<double>(data[p]);
    if (!std::isfinite(v) || !std::isfinite(v * scale))
      throw std::invalid_argument("update_csr: value must be finite");
  }
  return active_rows;
}

template <typename Scalar>
bool validate_dense_strided_inputs(Index m, Index n, const Scalar* data, Index bm, Index bn,
                                   Index row_stride, Index col_stride,
                                   Index row_offset, Index col_offset, double scale) {
  static_assert(std::is_same<Scalar, float>::value || std::is_same<Scalar, double>::value,
                "update_dense_strided: Scalar must be float or double");
  if (!std::isfinite(scale))
    throw std::invalid_argument("update_dense_strided: scale must be finite");
  if (bm < 0 || bn < 0)
    throw std::invalid_argument("update_dense_strided: block dimensions must be >= 0");
  if (bm > m || bn > n)
    throw std::out_of_range("update_dense_strided: block dimensions exceed sketch shape");
  if (row_offset < 0 || col_offset < 0 || row_offset > m - bm || col_offset > n - bn)
    throw std::out_of_range("update_dense_strided: block offset outside sketch bounds");
  if (bm == 0 || bn == 0) return false;
  if (data == nullptr)
    throw std::invalid_argument("update_dense_strided: null data");
  if (row_stride == 1) {
    for (Index c = 0; c < bn; ++c) {
      const Scalar* col = data + c * col_stride;
      for (Index r = 0; r < bm; ++r) {
        const double v = static_cast<double>(col[r]);
        if (!std::isfinite(v) || !std::isfinite(v * scale))
          throw std::invalid_argument("update_dense_strided: non-finite values");
      }
    }
  } else {
    for (Index r = 0; r < bm; ++r) {
      const Scalar* row = data + r * row_stride;
      for (Index c = 0; c < bn; ++c) {
        const double v = static_cast<double>(row[c * col_stride]);
        if (!std::isfinite(v) || !std::isfinite(v * scale))
          throw std::invalid_argument("update_dense_strided: non-finite values");
      }
    }
  }
  return scale != 0.0;
}

// ---- CountSketch+SRHT Eigen::Map streaming kernels -------------------------
template <typename IT, typename ValT = double>
void streaming_update_coo(const HybridSketch& om, const HybridSketch& psi,
                          Eigen::Map<MatrixXd> Yt, Eigen::Map<MatrixXd> W,
                          const IT* rows, const IT* cols, const ValT* vals,
                          std::size_t count, double scale = 1.0) {
  const Index l = Yt.rows(), m = Yt.cols();
  const Index s = W.rows(), n = W.cols();
  validate_coo_inputs(m, n, rows, cols, vals, count, scale);
  if (count == 0 || scale == 0.0) return;

  const std::size_t active_rows_ub = std::min<std::size_t>(count, static_cast<std::size_t>(m));
  const std::size_t active_cols_ub = std::min<std::size_t>(count, static_cast<std::size_t>(n));
  const bool fwht_y = should_use_fwht_sparse(count, l, om.transform_size(), active_rows_ub);
  const bool fwht_w = should_use_fwht_sparse(count, s, psi.transform_size(), active_cols_ub);

  if (!fwht_y && !fwht_w) {
    constexpr std::size_t kAhead = 8;
    for (std::size_t k = 0; k < count; ++k) {
      if (k + kAhead < count) {
        prefetch_streaming_cols(Yt.data(), W.data(), l, s,
                                static_cast<std::int64_t>(rows[k + kAhead]),
                                static_cast<std::int64_t>(cols[k + kAhead]));
      }
      const Index i = static_cast<Index>(rows[k]);
      const Index j = static_cast<Index>(cols[k]);
      const double v = static_cast<double>(vals[k]) * scale;
      om.add_scaled_bucket(om.locate(j), v, Yt.data() + i * l);
      psi.add_scaled_bucket(psi.locate(i), v, W.data() + j * s);
    }
    return;
  }

  if (fwht_y) {
    update_coo_slab_fwht(rows, cols, vals, count, scale, true, m, om, Yt.data());
  } else {
    for (std::size_t k = 0; k < count; ++k) {
      const Index i = static_cast<Index>(rows[k]);
      const Index j = static_cast<Index>(cols[k]);
      om.add_scaled_bucket(om.locate(j), static_cast<double>(vals[k]) * scale,
                           Yt.data() + i * l);
    }
  }

  if (fwht_w) {
    update_coo_slab_fwht(rows, cols, vals, count, scale, false, n, psi, W.data());
  } else {
    for (std::size_t k = 0; k < count; ++k) {
      const Index i = static_cast<Index>(rows[k]);
      const Index j = static_cast<Index>(cols[k]);
      psi.add_scaled_bucket(psi.locate(i), static_cast<double>(vals[k]) * scale,
                            W.data() + j * s);
    }
  }
}

template <typename IT, typename ValT = double>
void streaming_update_csr(const HybridSketch& om, const HybridSketch& psi,
                          Eigen::Map<MatrixXd> Yt, Eigen::Map<MatrixXd> W,
                          const IT* indptr, const IT* indices, const ValT* data,
                          std::size_t nnz, double scale = 1.0) {
  const Index l = Yt.rows(), m = Yt.cols();
  const Index s = W.rows(), n = W.cols();
  const std::size_t active_rows = validate_csr_inputs(m, n, indptr, indices, data, nnz, scale);
  if (nnz == 0 || scale == 0.0) return;

  const std::size_t active_cols_ub = std::min<std::size_t>(nnz, static_cast<std::size_t>(n));
  const bool fwht_y = should_use_fwht_sparse(nnz, l, om.transform_size(), active_rows);
  const bool fwht_w = should_use_fwht_sparse(nnz, s, psi.transform_size(), active_cols_ub);

  if (!fwht_y && !fwht_w) {
    constexpr std::int64_t kAhead = 8;
    const std::int64_t total = static_cast<std::int64_t>(nnz);
    const Index nw = std::min<Index>(s, 32);
    for (Index i = 0; i < m; ++i) {
      const std::int64_t b = static_cast<std::int64_t>(indptr[i]);
      const std::int64_t e = static_cast<std::int64_t>(indptr[i + 1]);
      if (b == e) continue;
      const auto pl = psi.locate(i);
      double* yrow = Yt.data() + i * l;
      for (std::int64_t p = b; p < e; ++p) {
        if (p + kAhead < total) {
          const double* wn = W.data() + static_cast<Index>(indices[p + kAhead]) * s;
          for (Index t = 0; t < nw; t += 8) HSK_PREFETCH_W(wn + t);
        }
        const Index j = static_cast<Index>(indices[p]);
        const double v = static_cast<double>(data[p]) * scale;
        om.add_scaled_bucket(om.locate(j), v, yrow);
        psi.add_scaled_bucket(pl, v, W.data() + j * s);
      }
    }
    return;
  }

  if (fwht_y) {
    const std::size_t N = om.transform_size();
    const SlabExecPlan plan = make_slab_plan(m, N);
    const std::size_t chunk_cap = static_cast<std::size_t>(plan.slab_w);
    const Index chunk_w = plan.slab_w;
    const Index nchunks = (m + chunk_w - 1) / chunk_w;
    const int n_workers = static_cast<int>(std::min<Index>(static_cast<Index>(plan.t_use), nchunks));
    parallel_for(n_workers, [&](int tid) {
      std::vector<double> z_chunk;
      std::vector<double> fwht_buf;
      std::vector<Index> active_idx;
      for (Index ch = static_cast<Index>(tid); ch < nchunks; ch += static_cast<Index>(n_workers)) {
        const Index r0 = ch * chunk_w;
        const Index r1 = std::min<Index>(m, r0 + chunk_w);
        if (indptr[r1] == indptr[r0]) continue;
        if (z_chunk.empty()) {
          z_chunk.resize(chunk_cap * N);
          active_idx.resize(chunk_cap);
        }
        Index n_act = 0;
        for (Index i = r0; i < r1; ++i) {
          const std::int64_t b = static_cast<std::int64_t>(indptr[i]);
          const std::int64_t e = static_cast<std::int64_t>(indptr[i + 1]);
          if (b == e) continue;
          double* HSK_RESTRICT zrow = z_chunk.data() + static_cast<std::size_t>(n_act) * N;
          std::fill_n(zrow, N, 0.0);
          for (std::int64_t p = b; p < e; ++p) {
            const auto lo = om.locate(static_cast<Index>(indices[p]));
            zrow[lo.bucket] += lo.sigma * (static_cast<double>(data[p]) * scale);
          }
          active_idx[static_cast<std::size_t>(n_act++)] = i;
        }
        if (n_act > 0) {
          om.srht_cols_f64_kernel(z_chunk.data(), nullptr, active_idx.data(), n_act, 0,
                                  Yt.data(), fwht_buf);
        }
      }
    });
  } else {
    for (Index i = 0; i < m; ++i) {
      const std::int64_t b = static_cast<std::int64_t>(indptr[i]);
      const std::int64_t e = static_cast<std::int64_t>(indptr[i + 1]);
      if (b == e) continue;
      double* yrow = Yt.data() + i * l;
      for (std::int64_t p = b; p < e; ++p) {
        om.add_scaled_bucket(om.locate(static_cast<Index>(indices[p])),
                             static_cast<double>(data[p]) * scale, yrow);
      }
    }
  }

  if (fwht_w) {
    update_compressed_outer_slab_fwht(indptr, indices, data, m, n, nnz, scale, psi, W.data());
  } else {
    for (Index i = 0; i < m; ++i) {
      const std::int64_t b = static_cast<std::int64_t>(indptr[i]);
      const std::int64_t e = static_cast<std::int64_t>(indptr[i + 1]);
      if (b == e) continue;
      const auto pl = psi.locate(i);
      for (std::int64_t p = b; p < e; ++p) {
        const Index j = static_cast<Index>(indices[p]);
        psi.add_scaled_bucket(pl, static_cast<double>(data[p]) * scale, W.data() + j * s);
      }
    }
  }
}

inline void streaming_update_csc(const HybridSketch& om, const HybridSketch& psi,
                                 Eigen::Map<MatrixXd> Yt, Eigen::Map<MatrixXd> W,
                                 const SpMat& D) {
  const Index l = Yt.rows(), m = Yt.cols();
  const Index s = W.rows(), n = W.cols();
  if (D.rows() != m || D.cols() != n) throw std::invalid_argument("update: shape mismatch");
  std::size_t active_cols = 0;
  for (Index j = 0; j < D.outerSize(); ++j) {
    bool any = false;
    for (SpMat::InnerIterator it(D, j); it; ++it) {
      if (!std::isfinite(it.value())) throw std::invalid_argument("update: value must be finite");
      any = true;
    }
    if (any) ++active_cols;
  }
  const std::size_t nnz = static_cast<std::size_t>(D.nonZeros());
  if (nnz == 0) return;

  const std::size_t active_rows_ub = std::min<std::size_t>(nnz, static_cast<std::size_t>(m));
  const bool fwht_w = should_use_fwht_sparse(nnz, s, psi.transform_size(), active_cols);
  const bool fwht_y = should_use_fwht_sparse(nnz, l, om.transform_size(), active_rows_ub);

  if (!fwht_y && !fwht_w) {
    for (Index j = 0; j < D.outerSize(); ++j) {
      const auto lo = om.locate(j);
      double* wcol = W.data() + j * s;
      for (SpMat::InnerIterator it(D, j); it; ++it) {
        om.add_scaled_bucket(lo, it.value(), Yt.data() + it.row() * l);
        psi.add_scaled_bucket(psi.locate(it.row()), it.value(), wcol);
      }
    }
    return;
  }

  if (fwht_w) {
    const std::size_t N = psi.transform_size();
    const SlabExecPlan plan = make_slab_plan(n, N);
    const std::size_t chunk_cap = static_cast<std::size_t>(plan.slab_w);
    const Index chunk_w = plan.slab_w;
    const Index nchunks = (n + chunk_w - 1) / chunk_w;
    const int n_workers = static_cast<int>(std::min<Index>(static_cast<Index>(plan.t_use), nchunks));
    parallel_for(n_workers, [&](int tid) {
      std::vector<double> z_chunk;
      std::vector<double> fwht_buf;
      std::vector<Index> active_idx;
      for (Index ch = static_cast<Index>(tid); ch < nchunks; ch += static_cast<Index>(n_workers)) {
        const Index c0 = ch * chunk_w;
        const Index c1 = std::min<Index>(n, c0 + chunk_w);
        Index n_act = 0;
        for (Index j = c0; j < c1; ++j) {
          SpMat::InnerIterator it(D, j);
          if (!it) continue;
          if (z_chunk.empty()) {
            z_chunk.resize(chunk_cap * N);
            active_idx.resize(chunk_cap);
          }
          double* HSK_RESTRICT zcol = z_chunk.data() + static_cast<std::size_t>(n_act) * N;
          std::fill_n(zcol, N, 0.0);
          for (; it; ++it) {
            const auto lp = psi.locate(it.row());
            zcol[lp.bucket] += lp.sigma * it.value();
          }
          active_idx[static_cast<std::size_t>(n_act++)] = j;
        }
        if (n_act > 0) {
          psi.srht_cols_f64_kernel(z_chunk.data(), nullptr, active_idx.data(), n_act, 0,
                                   W.data(), fwht_buf);
        }
      }
    });
  } else {
    for (Index j = 0; j < D.outerSize(); ++j) {
      double* wcol = W.data() + j * s;
      for (SpMat::InnerIterator it(D, j); it; ++it) {
        psi.add_scaled_bucket(psi.locate(it.row()), it.value(), wcol);
      }
    }
  }

  if (fwht_y) {
    if (D.isCompressed()) {
      update_compressed_outer_slab_fwht(
          D.outerIndexPtr(), D.innerIndexPtr(), D.valuePtr(), n, m, nnz, 1.0, om, Yt.data());
    } else {
      const SlabExecPlan plan = make_slab_plan(m, om.transform_size());
      std::vector<SparseBucketOp> ops;
      ops.reserve(std::min(nnz, kMaxOpTile));
      for (Index j = 0; j < D.outerSize(); ++j) {
        const auto lo = om.locate(j);
        for (SpMat::InnerIterator it(D, j); it; ++it) {
          ops.push_back(SparseBucketOp{
              static_cast<std::uint32_t>(it.row()), lo.bucket, lo.sigma * it.value()});
          if (ops.size() >= kMaxOpTile) {
            sort_and_run_op_tile(ops, plan, om, Yt.data());
            ops.clear();
          }
        }
      }
      if (!ops.empty()) sort_and_run_op_tile(ops, plan, om, Yt.data());
    }
  } else {
    for (Index j = 0; j < D.outerSize(); ++j) {
      const auto lo = om.locate(j);
      for (SpMat::InnerIterator it(D, j); it; ++it) {
        om.add_scaled_bucket(lo, it.value(), Yt.data() + it.row() * l);
      }
    }
  }
}

template <typename Scalar = double>
void streaming_update_dense_strided(const HybridSketch& om, const HybridSketch& psi,
                                    Eigen::Map<MatrixXd> Yt, Eigen::Map<MatrixXd> W,
                                    const Scalar* data, Index bm, Index bn,
                                    Index row_stride, Index col_stride,
                                    Index row_offset = 0, Index col_offset = 0,
                                    double scale = 1.0) {
  const Index l = Yt.rows(), m = Yt.cols();
  const Index s = W.rows(), n = W.cols();
  if (!validate_dense_strided_inputs(m, n, data, bm, bn, row_stride, col_stride,
                                     row_offset, col_offset, scale)) {
    return;
  }
  om.apply_subblock_right<Scalar>(
      data, bm, bn, row_stride, col_stride, col_offset, scale, Yt.data() + row_offset * l, l);
  psi.apply_subblock_left<Scalar>(
      data, bm, bn, row_stride, col_stride, row_offset, scale, W.data() + col_offset * s, s);
}

// ---- Pure SparseStack Eigen::Map streaming kernels -------------------------
template <typename IT, typename ValT = double>
void streaming_update_coo(const SparseStackSketch& om, const SparseStackSketch& psi,
                          Eigen::Map<MatrixXd> Yt, Eigen::Map<MatrixXd> W,
                          const IT* rows, const IT* cols, const ValT* vals,
                          std::size_t count, double scale = 1.0) {
  const Index l = Yt.rows(), m = Yt.cols();
  const Index s = W.rows(), n = W.cols();
  validate_coo_inputs(m, n, rows, cols, vals, count, scale);
  if (count == 0 || scale == 0.0) return;

  constexpr std::size_t kAhead = 8;
  for (std::size_t k = 0; k < count; ++k) {
    if (k + kAhead < count) {
      prefetch_streaming_cols(Yt.data(), W.data(), l, s,
                              static_cast<std::int64_t>(rows[k + kAhead]),
                              static_cast<std::int64_t>(cols[k + kAhead]));
    }
    const Index i = static_cast<Index>(rows[k]);
    const Index j = static_cast<Index>(cols[k]);
    const double v = static_cast<double>(vals[k]) * scale;
    om.add_scaled_row(j, v, Yt.data() + i * l);
    psi.add_scaled_row(i, v, W.data() + j * s);
  }
}

template <typename IT, typename ValT = double>
void streaming_update_csr(const SparseStackSketch& om, const SparseStackSketch& psi,
                          Eigen::Map<MatrixXd> Yt, Eigen::Map<MatrixXd> W,
                          const IT* indptr, const IT* indices, const ValT* data,
                          std::size_t nnz, double scale = 1.0) {
  const Index l = Yt.rows(), m = Yt.cols();
  const Index s = W.rows(), n = W.cols();
  (void)validate_csr_inputs(m, n, indptr, indices, data, nnz, scale);
  if (nnz == 0 || scale == 0.0) return;

  for (Index i = 0; i < m; ++i) {
    const std::int64_t b = static_cast<std::int64_t>(indptr[i]);
    const std::int64_t e = static_cast<std::int64_t>(indptr[i + 1]);
    if (b == e) continue;
    const auto pl = psi.locate(i);
    double* yrow = Yt.data() + i * l;
    for (std::int64_t p = b; p < e; ++p) {
      const Index j = static_cast<Index>(indices[p]);
      const double v = static_cast<double>(data[p]) * scale;
      om.add_scaled_row(j, v, yrow);
      psi.add_scaled_loc(pl, v, W.data() + j * s);
    }
  }
}

inline void streaming_update_csc(const SparseStackSketch& om, const SparseStackSketch& psi,
                                 Eigen::Map<MatrixXd> Yt, Eigen::Map<MatrixXd> W,
                                 const SpMat& D) {
  const Index l = Yt.rows(), m = Yt.cols();
  const Index s = W.rows(), n = W.cols();
  if (D.rows() != m || D.cols() != n) throw std::invalid_argument("update: shape mismatch");
  for (Index j = 0; j < D.outerSize(); ++j)
    for (SpMat::InnerIterator it(D, j); it; ++it)
      if (!std::isfinite(it.value())) throw std::invalid_argument("update: value must be finite");
  for (Index j = 0; j < D.outerSize(); ++j) {
    const auto ol = om.locate(j);
    double* wcol = W.data() + j * s;
    for (SpMat::InnerIterator it(D, j); it; ++it) {
      om.add_scaled_loc(ol, it.value(), Yt.data() + it.row() * l);
      psi.add_scaled_row(it.row(), it.value(), wcol);
    }
  }
}

template <typename Scalar = double>
void streaming_update_dense_strided(const SparseStackSketch& om, const SparseStackSketch& psi,
                                    Eigen::Map<MatrixXd> Yt, Eigen::Map<MatrixXd> W,
                                    const Scalar* data, Index bm, Index bn,
                                    Index row_stride, Index col_stride,
                                    Index row_offset = 0, Index col_offset = 0,
                                    double scale = 1.0) {
  const Index l = Yt.rows(), m = Yt.cols();
  const Index s = W.rows(), n = W.cols();
  if (!validate_dense_strided_inputs(m, n, data, bm, bn, row_stride, col_stride,
                                     row_offset, col_offset, scale)) {
    return;
  }
  om.apply_subblock_right<Scalar>(
      data, bm, bn, row_stride, col_stride, col_offset, scale, Yt.data() + row_offset * l, l);
  psi.apply_subblock_left<Scalar>(
      data, bm, bn, row_stride, col_stride, row_offset, scale, W.data() + col_offset * s, s);
}

template <class Op, typename Derived>
void streaming_update_dense_block(const Op& om, const Op& psi,
                                  Eigen::Map<MatrixXd> Yt, Eigen::Map<MatrixXd> W,
                                  const Eigen::MatrixBase<Derived>& D,
                                  Index row_offset = 0, Index col_offset = 0,
                                  double scale = 1.0) {
  using RawScalar = typename Derived::Scalar;
  if constexpr (std::is_same<RawScalar, float>::value || std::is_same<RawScalar, double>::value) {
    constexpr int Opts = Derived::IsRowMajor ? Eigen::RowMajor : Eigen::ColMajor;
    using MatType = Eigen::Matrix<RawScalar, Eigen::Dynamic, Eigen::Dynamic, Opts>;
    Eigen::Ref<const MatType, 0, Eigen::OuterStride<>> ref(D.derived());
    streaming_update_dense_strided<RawScalar>(
        om, psi, Yt, W, ref.data(), ref.rows(), ref.cols(),
        ref.rowStride(), ref.colStride(), row_offset, col_offset, scale);
  } else {
    MatrixXd eval = D.template cast<double>();
    streaming_update_dense_strided<double>(
        om, psi, Yt, W, eval.data(), eval.rows(), eval.cols(),
        eval.rowStride(), eval.colStride(), row_offset, col_offset, scale);
  }
}

// ---- Shared Eigen::Map merge / serialize / finalize helpers ----------------
inline void streaming_merge(Eigen::Map<MatrixXd> Yt_dst, Eigen::Map<MatrixXd> W_dst,
                            Eigen::Map<const MatrixXd> Yt_src, Eigen::Map<const MatrixXd> W_src) {
  if (!(Yt_dst + Yt_src).allFinite() || !(W_dst + W_src).allFinite())
    throw std::invalid_argument("merge: the merged sketch would not be finite");
  Yt_dst += Yt_src;
  W_dst += W_src;
}

inline BlobHeaderV2 streaming_merge_from_buffer(const BlobHeaderV2& expected,
                                                Eigen::Map<MatrixXd> Yt_dst,
                                                Eigen::Map<MatrixXd> W_dst,
                                                const std::uint8_t* buf, std::size_t size) {
  const BlobHeaderV2 h = read_header_any(buf, size);
  const std::size_t hdr_bytes = h.header_bytes();
  if (checksum_bytes(buf + hdr_bytes, payload_doubles(h)) != h.checksum)
    throw std::runtime_error("hsk blob: corrupt (checksum mismatch)");
  if (const char* bad = first_param_mismatch(expected, h))
    throw std::invalid_argument(std::string("incompatible sketches: parameter '") + bad + "' differs");
  const std::size_t ny = static_cast<std::size_t>(Yt_dst.size());
  const std::size_t nw = static_cast<std::size_t>(W_dst.size());
  if (!finite_from_bytes(buf + hdr_bytes, ny, Yt_dst.data()) ||
      !finite_from_bytes(buf + hdr_bytes + ny * 8, nw, W_dst.data()))
    throw std::invalid_argument("merge: the merged sketch would not be finite");
  add_from_bytes(Yt_dst.data(), buf + hdr_bytes, ny);
  add_from_bytes(W_dst.data(), buf + hdr_bytes + ny * 8, nw);
  return h;
}

// O12: Fused payload copy + rolling checksum into HSK1 buffer (88-byte header).
inline std::size_t streaming_serialize_v1(const BlobHeader& h_template,
                                          Eigen::Map<const MatrixXd> Yt,
                                          Eigen::Map<const MatrixXd> W,
                                          std::uint8_t* dst, std::size_t capacity) {
  const std::size_t need = blob_bytes(h_template);
  if (dst == nullptr || capacity < need)
    throw std::length_error("serialize_to_buffer: buffer too small");
  const std::size_t ny = static_cast<std::size_t>(Yt.size());
  const std::size_t nw = static_cast<std::size_t>(W.size());
  std::uint8_t* p = dst + kHeaderBytes;
  Checksum cs;
  copy_and_checksum_doubles(p, Yt.data(), ny, cs);
  copy_and_checksum_doubles(p + ny * 8, W.data(), nw, cs);
  BlobHeader h = h_template;
  h.checksum = cs.digest();
  write_header(dst, h);
  return need;
}

// O12: Fused payload copy + rolling checksum into unified 96-byte HSK2 buffer.
inline std::size_t streaming_serialize_v2(const BlobHeaderV2& h_template,
                                          Eigen::Map<const MatrixXd> Yt,
                                          Eigen::Map<const MatrixXd> W,
                                          std::uint8_t* dst, std::size_t capacity) {
  const std::size_t need = blob_bytes_v2(h_template);
  if (dst == nullptr || capacity < need)
    throw std::length_error("serialize_to_buffer_v2: buffer too small");
  const std::size_t ny = static_cast<std::size_t>(Yt.size());
  const std::size_t nw = static_cast<std::size_t>(W.size());
  std::uint8_t* p = dst + kHeaderBytesV2;
  Checksum cs;
  copy_and_checksum_doubles(p, Yt.data(), ny, cs);
  copy_and_checksum_doubles(p + ny * 8, W.data(), nw, cs);
  BlobHeaderV2 h = h_template;
  h.checksum = cs.digest();
  write_header_v2(dst, h);
  return need;
}

template <class PsiOp>
SvdResult streaming_finalize(const PsiOp& psi, Eigen::Map<const MatrixXd> Yt,
                             Eigen::Map<const MatrixXd> W, Index rank, Index k,
                             double rcond = -1.0, SketchDiagnostics* diag = nullptr) {
  if (k < 1) throw std::invalid_argument("finalize: k must be >= 1");
  if (!std::isfinite(rcond)) throw std::invalid_argument("finalize: rcond must be finite");
  if (!Yt.allFinite() || !W.allFinite())
    throw std::invalid_argument("finalize: sketch state is not finite");
  const Index l = Yt.rows(), s = W.rows(), n = W.cols();
  k = std::min<Index>(k, std::min(rank, l));
  MatrixXd Q = orth(MatrixXd(Yt.transpose()));              // m x l (CholQR2 w/ HouseholderQR fallback)
  MatrixXd PQ = psi.apply(Q.transpose()).transpose();       // s x l (= Psi Q)
  VectorXd sv;
  MatrixXd pq_u, pq_v;
  compute_thin_svd(PQ, sv, pq_u, pq_v);
  const double eff_rcond =
      (rcond < 0.0)
          ? (std::numeric_limits<double>::epsilon() * static_cast<double>(std::max(s, l)))
          : rcond;
  const double smax = (sv.size() > 0) ? sv(0) : 0.0;
  const double cutoff = eff_rcond * smax;
  Index eff_rank = 0;
  for (Index i = 0; i < sv.size(); ++i) {
    if (sv(i) > cutoff) ++eff_rank;
  }
  MatrixXd X;
  if (eff_rank == 0) {
    X = MatrixXd::Zero(l, n);
  } else {
    MatrixXd UtW = pq_u.leftCols(eff_rank).transpose() * W;
    UtW.array().colwise() /= sv.head(eff_rank).array();
    X.noalias() = pq_v.leftCols(eff_rank) * UtW;
  }
  if (diag != nullptr) {
    MatrixXd res_mat = PQ * X - W;
    diag->residual_frob = res_mat.colwise().stableNorm().stableNorm();
    diag->cond_psi_q = (eff_rank < l || smax <= 0.0 || sv(l - 1) <= cutoff)
                           ? std::numeric_limits<double>::infinity()
                           : (smax / sv(l - 1));
    diag->effective_rcond = eff_rcond;
    diag->effective_rank = eff_rank;
  }
  return svd_from_Bt(Q, X.transpose(), k);
}

}  // namespace detail

// ---------------------------------------------------------------------------
// StreamingLowRank : single-pass, turnstile, mergeable low-rank sketch (HMT sec. 5.5).
//   Supports both CountSketch+SRHT (HSK1/HSK2) and Pure SparseStack (HSK2, zeta in {4, 6}).
//   Read-only operators are held via std::shared_ptr<const ...> so hosts (e.g. DuckDB) can
//   share one operator instance across many GROUP BY sketch states.
//   Keeps Yt = (A Omega)^T (l x m) and W = Psi A (s x n) in f64.
// ---------------------------------------------------------------------------
class StreamingLowRank {
 public:
  using BlobInfo = detail::BlobHeaderV2;

  static constexpr Index kDefaultOversample = 10;
  static constexpr double kDefaultCoreFactor = 4.0;
  static constexpr double kDefaultCFactor = 8.0;

  // Backward-compatible CountSketch+SRHT constructor.
  StreamingLowRank(Index m, Index n, Index rank, Index oversample = kDefaultOversample,
                   double core_factor = kDefaultCoreFactor, double c_factor = kDefaultCFactor,
                   std::uint64_t seed = 0xC0FFEEULL)
      : StreamingLowRank(m, n, rank, oversample, core_factor, c_factor, seed,
                         detail::make_dims(m, n, rank, oversample, core_factor, c_factor),
                         nullptr, nullptr) {}

  // Shared-operator CountSketch+SRHT constructor (for host operator caches, e.g. DuckDB GROUP BY).
  StreamingLowRank(Index m, Index n, Index rank, Index oversample,
                   double core_factor, double c_factor, std::uint64_t seed,
                   std::shared_ptr<const HybridSketch> om,
                   std::shared_ptr<const HybridSketch> psi)
      : StreamingLowRank(m, n, rank, oversample, core_factor, c_factor, seed,
                         detail::make_dims(m, n, rank, oversample, core_factor, c_factor),
                         std::move(om), std::move(psi)) {}

  // Explicit SketchFamily constructor (supports both CountSketchSRHT and PureSparseStack).
  StreamingLowRank(SketchFamily family, Index m, Index n, Index rank,
                   Index oversample = kDefaultOversample,
                   double core_factor = kDefaultCoreFactor,
                   double c_factor = kDefaultCFactor,
                   int zeta_omega = 4, int zeta_psi = 4,
                   std::uint64_t seed = 0xC0FFEEULL)
      : family_(family), m_(m), n_(n), rank_(rank), oversample_(oversample),
        core_factor_(core_factor),
        c_factor_(family == SketchFamily::CountSketchSRHT ? c_factor : 0.0),
        zeta_omega_(family == SketchFamily::PureSparseStack ? zeta_omega : 0),
        zeta_psi_(family == SketchFamily::PureSparseStack ? zeta_psi : 0),
        seed_(seed) {
    detail::Dims d{};
    if (family_ == SketchFamily::CountSketchSRHT) {
      d = detail::make_dims(m, n, rank, oversample, core_factor, c_factor);
      l_ = static_cast<Index>(d.l);
      s_ = static_cast<Index>(d.s);
      om_ = std::make_shared<const HybridSketch>(n_, l_, c_factor_, seed_);
      psi_ = std::make_shared<const HybridSketch>(m_, s_, c_factor_, seed_ ^ detail::kPsiSeedSalt);
    } else if (family_ == SketchFamily::PureSparseStack) {
      d = detail::make_dims_sparse_stack(m, n, rank, oversample, core_factor,
                                         zeta_omega_, zeta_psi_);
      l_ = static_cast<Index>(d.l);
      s_ = static_cast<Index>(d.s);
      ss_om_ = std::make_shared<const SparseStackSketch>(n_, l_, zeta_omega_, seed_);
      ss_psi_ = std::make_shared<const SparseStackSketch>(
          m_, s_, zeta_psi_, seed_ ^ detail::kPsiSeedSalt);
    } else {
      throw std::invalid_argument("StreamingLowRank: unknown SketchFamily");
    }
    Yt_ = MatrixXd::Zero(l_, m_);
    W_ = MatrixXd::Zero(s_, n_);
  }

  // Factory for Pure SparseStack sketches (with optional shared operators).
  static StreamingLowRank make_sparse_stack(
      Index m, Index n, Index rank, Index oversample = kDefaultOversample,
      double core_factor = kDefaultCoreFactor, int zeta_omega = 4, int zeta_psi = 4,
      std::uint64_t seed = 0xC0FFEEULL,
      std::shared_ptr<const SparseStackSketch> om = nullptr,
      std::shared_ptr<const SparseStackSketch> psi = nullptr) {
    const detail::Dims d = detail::make_dims_sparse_stack(
        m, n, rank, oversample, core_factor, zeta_omega, zeta_psi);
    return StreamingLowRank(m, n, rank, oversample, core_factor, zeta_omega, zeta_psi, seed,
                            d, std::move(om), std::move(psi));
  }

  // Serialized size for legacy HSK1 (SIZE_MAX if it does not fit in size_t). Throws on bad params.
  static std::size_t state_bytes(Index m, Index n, Index rank, Index oversample = kDefaultOversample,
                                 double core_factor = kDefaultCoreFactor,
                                 double c_factor = kDefaultCFactor) {
    const detail::Dims d = detail::make_dims(m, n, rank, oversample, core_factor, c_factor);
    const double bytes = 8.0 * (static_cast<double>(d.l) * static_cast<double>(m) +
                                static_cast<double>(d.s) * static_cast<double>(n)) +
                         static_cast<double>(detail::kHeaderBytes);
    if (bytes >= 1.8e19) return std::numeric_limits<std::size_t>::max();
    return static_cast<std::size_t>(bytes);
  }

  // Serialized size for unified 96-byte HSK2.
  static std::size_t state_bytes_v2(Index m, Index n, Index rank,
                                    Index oversample = kDefaultOversample,
                                    double core_factor = kDefaultCoreFactor) {
    const detail::Dims d = detail::make_dims_common(m, n, rank, oversample, core_factor);
    detail::BlobHeaderV2 h;
    h.m = m; h.n = n; h.l = d.l; h.s = d.s;
    try {
      return detail::blob_bytes_v2(h);
    } catch (const std::overflow_error&) {
      return std::numeric_limits<std::size_t>::max();
    }
  }

  // ---- parameters ---------------------------------------------------------
  SketchFamily family() const { return family_; }
  Index m() const { return m_; }
  Index n() const { return n_; }
  Index rank() const { return rank_; }
  Index oversample() const { return oversample_; }
  double core_factor() const { return core_factor_; }
  double c_factor() const { return c_factor_; }
  int zeta_omega() const { return zeta_omega_; }
  int zeta_psi() const { return zeta_psi_; }
  std::uint64_t seed() const { return seed_; }
  Index sketch_rank() const { return l_; }   // l
  Index core_size() const { return s_; }     // s

  std::shared_ptr<const HybridSketch> om_ptr() const { return om_; }
  std::shared_ptr<const HybridSketch> psi_ptr() const { return psi_; }
  std::shared_ptr<const SparseStackSketch> ss_om_ptr() const { return ss_om_; }
  std::shared_ptr<const SparseStackSketch> ss_psi_ptr() const { return ss_psi_; }

  bool same_params(const StreamingLowRank& o) const {
    return detail::first_param_mismatch(header_v2(0), o.header_v2(0)) == nullptr;
  }

  // ---- state accessors ----------------------------------------------------
  const MatrixXd& yt() const { return Yt_; }   // l x m
  const MatrixXd& w() const { return W_; }     // s x n

  // Replaces the state. Strict: exact dimensions and finite values are required.
  void set_state(const MatrixXd& yt, const MatrixXd& w) {
    if (yt.rows() != l_ || yt.cols() != m_)
      throw std::invalid_argument("set_state: yt must be " + std::to_string(l_) + " x " +
                                  std::to_string(m_) + " (l x m)");
    if (w.rows() != s_ || w.cols() != n_)
      throw std::invalid_argument("set_state: w must be " + std::to_string(s_) + " x " +
                                  std::to_string(n_) + " (s x n)");
    if (!yt.allFinite() || !w.allFinite()) throw std::invalid_argument("set_state: non-finite values");
    Yt_ = yt;
    W_ = w;
  }

  void clear() {
    Yt_.setZero();
    W_.setZero();
  }

  // ---- updates ------------------------------------------------------------
  // A(i,j) += v   (v may be negative: deletions / unlearning are exact)
  void update(Index i, Index j, double v) {
    if (i < 0 || i >= m_ || j < 0 || j >= n_) throw std::out_of_range("update: index outside [0,m) x [0,n)");
    if (!std::isfinite(v)) throw std::invalid_argument("update: value must be finite");
    update_unchecked(i, j, v);
  }

  // Batch of COO entries. Atomic with respect to bad input: all entries are validated first.
  template <typename IT, typename ValT = double>
  void update_coo(const IT* rows, const IT* cols, const ValT* vals,
                  std::size_t count, double scale = 1.0) {
    if (family_ == SketchFamily::CountSketchSRHT) {
      detail::streaming_update_coo(*om_, *psi_, yt_map(), w_map(), rows, cols, vals, count, scale);
    } else {
      detail::streaming_update_coo(*ss_om_, *ss_psi_, yt_map(), w_map(), rows, cols, vals, count, scale);
    }
  }

  // Non-templated overload retained for source/ABI compatibility.
  void update_coo(const std::int64_t* rows, const std::int64_t* cols, const double* vals,
                  std::size_t count) {
    update_coo<std::int64_t, double>(rows, cols, vals, count, 1.0);
  }

  // CSR ingestion: entry (i, indices[p]) += scale * data[p]. Validated atomically before mutating.
  template <typename IT, typename ValT = double>
  void update_csr(const IT* indptr, const IT* indices, const ValT* data,
                  std::size_t nnz, double scale = 1.0) {
    if (family_ == SketchFamily::CountSketchSRHT) {
      detail::streaming_update_csr(*om_, *psi_, yt_map(), w_map(), indptr, indices, data, nnz, scale);
    } else {
      detail::streaming_update_csr(*ss_om_, *ss_psi_, yt_map(), w_map(), indptr, indices, data, nnz, scale);
    }
  }

  // Sparse delta: cost-gated bounded chunked CountSketch + fwht_soa8 (or Pure SparseStack).
  void update(const SpMat& D) {
    if (family_ == SketchFamily::CountSketchSRHT) {
      detail::streaming_update_csc(*om_, *psi_, yt_map(), w_map(), D);
    } else {
      detail::streaming_update_csc(*ss_om_, *ss_psi_, yt_map(), w_map(), D);
    }
  }

  // Strided dense sub-block update: A[row_offset:row_offset+bm, col_offset:col_offset+bn] += scale * D.
  template <typename Scalar = double>
  void update_dense_strided(const Scalar* data, Index bm, Index bn,
                            Index row_stride, Index col_stride,
                            Index row_offset = 0, Index col_offset = 0,
                            double scale = 1.0) {
    if (family_ == SketchFamily::CountSketchSRHT) {
      detail::streaming_update_dense_strided<Scalar>(
          *om_, *psi_, yt_map(), w_map(), data, bm, bn,
          row_stride, col_stride, row_offset, col_offset, scale);
    } else {
      detail::streaming_update_dense_strided<Scalar>(
          *ss_om_, *ss_psi_, yt_map(), w_map(), data, bm, bn,
          row_stride, col_stride, row_offset, col_offset, scale);
    }
  }

  // Dense delta block (full m x n): transpose-free strided path.
  void update_dense(const Eigen::Ref<const MatrixXd>& D, double scale = 1.0) {
    if (!std::isfinite(scale))
      throw std::invalid_argument("update_dense: scale must be finite");
    if (D.rows() != m_ || D.cols() != n_)
      throw std::invalid_argument("update_dense: shape mismatch");
    update_dense_strided<double>(
        D.data(), D.rows(), D.cols(), D.rowStride(), D.colStride(), 0, 0, scale);
  }

  template <typename Derived>
  void update_dense_block(const Eigen::MatrixBase<Derived>& D,
                          Index row_offset = 0, Index col_offset = 0,
                          double scale = 1.0) {
    if (family_ == SketchFamily::CountSketchSRHT) {
      detail::streaming_update_dense_block(*om_, *psi_, yt_map(), w_map(), D,
                                           row_offset, col_offset, scale);
    } else {
      detail::streaming_update_dense_block(*ss_om_, *ss_psi_, yt_map(), w_map(), D,
                                           row_offset, col_offset, scale);
    }
  }

  // ---- merging ------------------------------------------------------------
  void merge(const StreamingLowRank& o) {
    if (const char* bad = detail::first_param_mismatch(header_v2(0), o.header_v2(0)))
      throw std::invalid_argument(std::string("incompatible sketches: parameter '") + bad + "' differs");
    detail::streaming_merge(yt_map(), w_map(), o.yt_cmap(), o.w_cmap());
  }

  // Adds a serialized HSK1 or HSK2 sketch straight from bytes. Atomic: verified before mutating.
  void merge_from_buffer(const std::uint8_t* buf, std::size_t size) {
    (void)detail::streaming_merge_from_buffer(header_v2(0), yt_map(), w_map(), buf, size);
  }

  // out = a + b on raw HSK1+HSK1 or HSK2+HSK2 blobs. Rejects cross-family / cross-version merges.
  static void merge_buffers(const std::uint8_t* a, std::size_t na, const std::uint8_t* b, std::size_t nb,
                            std::uint8_t* out, std::size_t nout) {
    detail::merge_blobs_any(a, na, b, nb, out, nout);
  }

  // ---- binary serialization ----------------------------------------------
  // Legacy HSK1 size for CountSketchSRHT (88-byte header), or HSK2 size for PureSparseStack.
  std::size_t serialized_size() const {
    if (family_ == SketchFamily::PureSparseStack) return serialized_size_v2();
    return detail::blob_bytes(header(0));
  }

  // Unified 96-byte HSK2 size for both CountSketchSRHT and PureSparseStack.
  std::size_t serialized_size_v2() const {
    return detail::blob_bytes_v2(header_v2(0));
  }

  // Writes legacy HSK1 for CountSketchSRHT (source/wire compatible with v0.2.x DuckDB/Python),
  // or unified 96-byte HSK2 for PureSparseStack. Uses O12 fused copy + checksum.
  std::size_t serialize_to_buffer(std::uint8_t* dst, std::size_t capacity) const {
    if (family_ == SketchFamily::PureSparseStack) {
      return serialize_to_buffer_v2(dst, capacity);
    }
    return detail::streaming_serialize_v1(header(0), yt_cmap(), w_cmap(), dst, capacity);
  }

  // Always writes unified 96-byte HSK2 (for both CountSketchSRHT and PureSparseStack).
  std::size_t serialize_to_buffer_v2(std::uint8_t* dst, std::size_t capacity) const {
    return detail::streaming_serialize_v2(header_v2(0), yt_cmap(), w_cmap(), dst, capacity);
  }

  std::vector<std::uint8_t> serialize() const {
    std::vector<std::uint8_t> out(serialized_size());
    serialize_to_buffer(out.data(), out.size());
    return out;
  }

  std::vector<std::uint8_t> serialize_v2() const {
    std::vector<std::uint8_t> out(serialized_size_v2());
    serialize_to_buffer_v2(out.data(), out.size());
    return out;
  }

  // Validates structure, exact length, and payload checksum for BOTH HSK1 and HSK2.
  static BlobInfo verify_buffer(const std::uint8_t* buf, std::size_t size) {
    const BlobInfo h = detail::read_header_any(buf, size);
    const std::size_t hdr_bytes = h.header_bytes();
    if (detail::checksum_bytes(buf + hdr_bytes, detail::payload_doubles(h)) != h.checksum)
      throw std::runtime_error("hsk blob: corrupt (checksum mismatch)");
    return h;
  }

  // Structure-only inspection for BOTH HSK1 and HSK2 (cheap; no checksum pass).
  static BlobInfo inspect_buffer(const std::uint8_t* buf, std::size_t size) {
    return detail::read_header_any(buf, size);
  }

  // Auto-detects BOTH 88-byte HSK1 (read-only backward compatibility) and 96-byte HSK2.
  static StreamingLowRank deserialize_from_buffer(const std::uint8_t* buf, std::size_t size) {
    return deserialize_from_buffer(buf, size, [](const BlobInfo& h) {
      return (h.family == SketchFamily::CountSketchSRHT)
                 ? StreamingLowRank(static_cast<Index>(h.m), static_cast<Index>(h.n),
                                    static_cast<Index>(h.rank), static_cast<Index>(h.oversample),
                                    h.core_factor, h.c_factor, h.seed)
                 : StreamingLowRank::make_sparse_stack(
                       static_cast<Index>(h.m), static_cast<Index>(h.n),
                       static_cast<Index>(h.rank), static_cast<Index>(h.oversample),
                       h.core_factor, h.zeta_omega, h.zeta_psi, h.seed);
    });
  }

  // As above, but make(info) builds the empty sketch, so a host can share cached operators.
  template <class Make>
  static StreamingLowRank deserialize_from_buffer(const std::uint8_t* buf, std::size_t size, Make&& make) {
    const BlobInfo h = detail::read_header_any(buf, size);
    StreamingLowRank sk = make(h);
    const std::size_t hdr_bytes = h.header_bytes();
    const std::size_t ny = static_cast<std::size_t>(sk.Yt_.size());
    const std::size_t nw = static_cast<std::size_t>(sk.W_.size());
    detail::Checksum cs;
    detail::copy_from_bytes_and_checksum(sk.Yt_.data(), buf + hdr_bytes, ny, cs);
    detail::copy_from_bytes_and_checksum(sk.W_.data(), buf + hdr_bytes + ny * 8, nw, cs);
    if (cs.digest() != h.checksum)
      throw std::runtime_error("hsk blob: corrupt (checksum mismatch)");
    if (!sk.Yt_.allFinite() || !sk.W_.allFinite())
      throw std::invalid_argument("hsk blob: sketch state is not finite");
    return sk;
  }

  static StreamingLowRank deserialize(const std::vector<std::uint8_t>& v) {
    return deserialize_from_buffer(v.data(), v.size());
  }

  // ---- factorization ------------------------------------------------------
  SvdResult finalize(Index k, double rcond = -1.0, SketchDiagnostics* diag = nullptr) const {
    if (family_ == SketchFamily::CountSketchSRHT) {
      return detail::streaming_finalize(*psi_, yt_cmap(), w_cmap(), rank_, k, rcond, diag);
    }
    return detail::streaming_finalize(*ss_psi_, yt_cmap(), w_cmap(), rank_, k, rcond, diag);
  }

 private:
  StreamingLowRank(Index m, Index n, Index rank, Index oversample, double core_factor,
                   double c_factor, std::uint64_t seed, const detail::Dims& d,
                   std::shared_ptr<const HybridSketch> om,
                   std::shared_ptr<const HybridSketch> psi)
      : family_(SketchFamily::CountSketchSRHT), m_(m), n_(n), rank_(rank),
        oversample_(oversample), core_factor_(core_factor), c_factor_(c_factor),
        zeta_omega_(0), zeta_psi_(0), seed_(seed),
        l_(static_cast<Index>(d.l)), s_(static_cast<Index>(d.s)),
        om_(om ? std::move(om) : std::make_shared<const HybridSketch>(n, l_, c_factor, seed)),
        psi_(psi ? std::move(psi)
                 : std::make_shared<const HybridSketch>(
                       m, s_, c_factor, seed ^ detail::kPsiSeedSalt)),
        Yt_(MatrixXd::Zero(l_, m)),
        W_(MatrixXd::Zero(s_, n)) {
    if (om_->in_dim() != n_ || om_->out_dim() != l_)
      throw std::invalid_argument("StreamingLowRank: shared om operator dimension mismatch");
    if (psi_->in_dim() != m_ || psi_->out_dim() != s_)
      throw std::invalid_argument("StreamingLowRank: shared psi operator dimension mismatch");
  }

  StreamingLowRank(Index m, Index n, Index rank, Index oversample, double core_factor,
                   int zeta_omega, int zeta_psi, std::uint64_t seed, const detail::Dims& d,
                   std::shared_ptr<const SparseStackSketch> om,
                   std::shared_ptr<const SparseStackSketch> psi)
      : family_(SketchFamily::PureSparseStack), m_(m), n_(n), rank_(rank),
        oversample_(oversample), core_factor_(core_factor), c_factor_(0.0),
        zeta_omega_(zeta_omega), zeta_psi_(zeta_psi), seed_(seed),
        l_(static_cast<Index>(d.l)), s_(static_cast<Index>(d.s)),
        ss_om_(om ? std::move(om)
                  : std::make_shared<const SparseStackSketch>(n, l_, zeta_omega, seed)),
        ss_psi_(psi ? std::move(psi)
                    : std::make_shared<const SparseStackSketch>(
                          m, s_, zeta_psi, seed ^ detail::kPsiSeedSalt)),
        Yt_(MatrixXd::Zero(l_, m)),
        W_(MatrixXd::Zero(s_, n)) {
    if (ss_om_->in_dim() != n_ || ss_om_->out_dim() != l_ || ss_om_->zeta() != zeta_omega_)
      throw std::invalid_argument("StreamingLowRank: shared SparseStack om mismatch");
    if (ss_psi_->in_dim() != m_ || ss_psi_->out_dim() != s_ || ss_psi_->zeta() != zeta_psi_)
      throw std::invalid_argument("StreamingLowRank: shared SparseStack psi mismatch");
  }

  Eigen::Map<MatrixXd> yt_map() { return Eigen::Map<MatrixXd>(Yt_.data(), l_, m_); }
  Eigen::Map<MatrixXd> w_map() { return Eigen::Map<MatrixXd>(W_.data(), s_, n_); }
  Eigen::Map<const MatrixXd> yt_cmap() const {
    return Eigen::Map<const MatrixXd>(Yt_.data(), l_, m_);
  }
  Eigen::Map<const MatrixXd> w_cmap() const {
    return Eigen::Map<const MatrixXd>(W_.data(), s_, n_);
  }

  detail::BlobHeader header(std::uint64_t checksum) const {
    detail::BlobHeader h;
    h.m = m_; h.n = n_; h.rank = rank_; h.oversample = oversample_;
    h.l = l_; h.s = s_;
    h.core_factor = core_factor_; h.c_factor = c_factor_;
    h.seed = seed_; h.checksum = checksum;
    return h;
  }

  detail::BlobHeaderV2 header_v2(std::uint64_t checksum) const {
    detail::BlobHeaderV2 h;
    h.format_version = detail::kFormatVersionV2;
    h.m = m_; h.n = n_; h.rank = rank_; h.oversample = oversample_;
    h.l = l_; h.s = s_;
    h.core_factor = core_factor_;
    h.c_factor = c_factor_;
    h.zeta_omega = zeta_omega_;
    h.zeta_psi = zeta_psi_;
    h.sketch_param = (family_ == SketchFamily::CountSketchSRHT)
                         ? detail::pack_double_u64(c_factor_)
                         : detail::pack_sparse_stack_param(zeta_omega_, zeta_psi_);
    h.seed = seed_;
    h.flags = static_cast<std::uint64_t>(static_cast<std::uint8_t>(family_)) & 0x3ULL;
    h.family = family_;
    h.checksum = checksum;
    return h;
  }

  void update_unchecked(Index i, Index j, double v) {
    if (family_ == SketchFamily::CountSketchSRHT) {
      om_->add_scaled_bucket(om_->locate(j), v, Yt_.data() + i * l_);
      psi_->add_scaled_bucket(psi_->locate(i), v, W_.data() + j * s_);
    } else {
      ss_om_->add_scaled_row(j, v, Yt_.data() + i * l_);
      ss_psi_->add_scaled_row(i, v, W_.data() + j * s_);
    }
  }

  SketchFamily family_ = SketchFamily::CountSketchSRHT;
  Index m_, n_, rank_, oversample_;
  double core_factor_, c_factor_;
  int zeta_omega_ = 0, zeta_psi_ = 0;
  std::uint64_t seed_;
  Index l_, s_;
  std::shared_ptr<const HybridSketch> om_, psi_;
  std::shared_ptr<const SparseStackSketch> ss_om_, ss_psi_;
  MatrixXd Yt_, W_;
};

}  // namespace hsk
