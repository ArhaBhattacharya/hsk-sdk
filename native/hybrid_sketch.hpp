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
// Binary sketch format v1 (little-endian, no padding, 88-byte header):
//    off  0  u32  magic 0x314B5348 ("HSK1")      off 40  i64  l  (derived, validated)
//    off  4  u32  format version = 1             off 48  i64  s  (derived, validated)
//    off  8  i64  m                              off 56  f64  core_factor
//    off 16  i64  n                              off 64  f64  c_factor
//    off 24  i64  rank                           off 72  u64  seed
//    off 32  i64  oversample                     off 80  u64  checksum of payload
//    payload @88: Yt (l x m, column-major f64) then W (s x n, column-major f64)
// Sketches are mergeable iff (m, n, rank, oversample, core_factor, c_factor, seed) match.
// The random test matrices come from SplitMix64 only (no <random> distributions), so
// sketches are bit-for-bit reproducible across compilers/OSes; merged sums differ only
// by floating-point rounding order.
//
// Thread-safety: const methods are thread-safe; update*/merge*/set_state are not.
#pragma once

#include <Eigen/Dense>
#include <Eigen/Sparse>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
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

#if defined(_MSC_VER)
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

inline std::uint64_t splitmix64(std::uint64_t x) {      // stateless mixer: mix(x + golden)
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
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

struct Dims {
  std::int64_t l, s;
};

// Validates sketch parameters and derives (l, s). Throws std::invalid_argument.
inline Dims make_dims(std::int64_t m, std::int64_t n, std::int64_t rank, std::int64_t oversample,
                      double core_factor, double c_factor) {
  if (m < 1 || n < 1 || m > kMaxDim || n > kMaxDim)
    throw std::invalid_argument("m and n must be in [1, 2147483647]");
  if (rank < 1 || rank > kMaxDim) throw std::invalid_argument("rank must be in [1, 2147483647]");
  if (oversample < 0 || oversample > kMaxDim)
    throw std::invalid_argument("oversample must be in [0, 2147483647]");
  if (!(core_factor >= 1.0 && core_factor <= 16.0))
    throw std::invalid_argument("core_factor must be in [1, 16]");
  if (!(c_factor >= 2.0 && c_factor <= 64.0))
    throw std::invalid_argument("c_factor must be in [2, 64]");
  const std::int64_t l = std::min<std::int64_t>(rank + oversample, std::min(m, n));
  const double want = std::ceil(core_factor * static_cast<double>(l));
  const std::int64_t s = std::min<std::int64_t>(m, std::max<std::int64_t>(l, static_cast<std::int64_t>(want)));
  return Dims{l, s};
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
inline std::size_t blob_bytes(const BlobHeader& h) {
  return checked_add(kHeaderBytes, checked_mul(payload_doubles(h), 8));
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

// Parses + validates structure and exact length. Does NOT verify the payload checksum.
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

inline std::uint64_t checksum_bytes(const std::uint8_t* payload, std::size_t ndoubles) {
  Checksum cs;
  cs.bytes(payload, ndoubles);
  return cs.digest();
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

// out = a + b, single fused pass: verifies both input checksums and computes the output's.
// `out` must have exactly nout == na bytes and must not alias a or b.
inline void merge_blobs(const std::uint8_t* a, std::size_t na, const std::uint8_t* b, std::size_t nb,
                        std::uint8_t* out, std::size_t nout) {
  const BlobHeader ha = read_header(a, na);
  const BlobHeader hb = read_header(b, nb);
  if (const char* bad = first_param_mismatch(ha, hb))
    throw std::invalid_argument(std::string("incompatible sketches: parameter '") + bad + "' differs");
  if (out == nullptr || nout != na) throw std::invalid_argument("hsk merge: bad output buffer size");

  const std::size_t total = payload_doubles(ha);
  const std::uint8_t* pa = a + kHeaderBytes;
  const std::uint8_t* pb = b + kHeaderBytes;
  std::uint8_t* po = out + kHeaderBytes;
  Checksum ca, cb, co;
  constexpr std::size_t kBlock = 256;
  double ta[kBlock], tb[kBlock];
  for (std::size_t i = 0; i < total; i += kBlock) {
    const std::size_t c = std::min(kBlock, total - i);
    std::memcpy(ta, pa + i * 8, c * 8);
    std::memcpy(tb, pb + i * 8, c * 8);
    ca.doubles(ta, c);
    cb.doubles(tb, c);
    for (std::size_t k = 0; k < c; ++k) ta[k] += tb[k];
    co.doubles(ta, c);
    std::memcpy(po + i * 8, ta, c * 8);
  }
  if (ca.digest() != ha.checksum) throw std::runtime_error("hsk blob: first sketch is corrupt (checksum)");
  if (cb.digest() != hb.checksum) throw std::runtime_error("hsk blob: second sketch is corrupt (checksum)");
  BlobHeader hout = ha;
  hout.checksum = co.digest();
  write_header(out, hout);
}

}  // namespace detail
// ---- END PURE HELPERS ----

namespace detail {

// Thin orthonormal basis of range(M).
inline MatrixXd orth(const MatrixXd& M) {
  Eigen::HouseholderQR<MatrixXd> qr(M);
  return qr.householderQ() * MatrixXd::Identity(M.rows(), M.cols());
}

// Given Q (m x l, orthonormal) and Bt = B^T = A^T Q (n x l):  A ~= Q B.
// Tall-skinny SVD of Bt via QR first (cheap l x l SVD), then lift.
inline SvdResult svd_from_Bt(const MatrixXd& Q, const MatrixXd& Bt, Index k) {
  const Index n = Bt.rows(), l = Bt.cols();
  Eigen::HouseholderQR<MatrixXd> qr(Bt);
  MatrixXd Rb = qr.matrixQR().topRows(l).triangularView<Eigen::Upper>();
  Eigen::BDCSVD<MatrixXd> svd(Rb, Eigen::ComputeThinU | Eigen::ComputeThinV);
  k = std::min<Index>(k, l);
  MatrixXd Uext = MatrixXd::Zero(n, l);
  Uext.topRows(l) = svd.matrixU();
  SvdResult r;
  r.S = svd.singularValues().head(k);
  MatrixXd P = qr.householderQ() * Uext;          // Bt = P S R^T,  P = Qb * Ur
  r.V = P.leftCols(k);
  r.U = Q * svd.matrixV().leftCols(k);            // A ~= (Q R) S P^T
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
#pragma omp parallel
    {
      MatrixXd Zc(kChunk, static_cast<Index>(N_));       // per-thread, L2-resident
      std::vector<double> buf(static_cast<std::size_t>(kSub) * N_);
#pragma omp for schedule(static)
      for (Index ch = 0; ch < nchunks; ++ch) {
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
    }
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
#pragma omp parallel for schedule(static) if (bm * bn >= 4096)
      for (Index r = 0; r < bm; ++r) {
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
      return;
    }

    const Index nchunks = (bm + kChunk - 1) / kChunk;
#pragma omp parallel if (bm * bn >= 4096)
    {
      MatrixXd Zc(kChunk, static_cast<Index>(N_));
      MatrixXd Ytmp(kChunk, l_);
      std::vector<double> buf(static_cast<std::size_t>(kSub) * N_);
#pragma omp for schedule(static)
      for (Index ch = 0; ch < nchunks; ++ch) {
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
    }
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
#pragma omp parallel for schedule(static) if (bm * bn >= 4096)
      for (Index sl = 0; sl < nslabs; ++sl) {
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
      return;
    }

#pragma omp parallel if (bm * bn >= 4096)
    {
      MatrixXd Zc(kColChunk, static_cast<Index>(N_));
      MatrixXd Wtmp(kColChunk, l_);
      std::vector<double> buf(static_cast<std::size_t>(kSub) * N_);
#pragma omp for schedule(static)
      for (Index sl = 0; sl < nslabs; ++sl) {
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
    }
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
#pragma omp parallel for schedule(static) if (nnz >= 4096)
      for (Index i = 0; i < m; ++i) {
        double* HSK_RESTRICT ycol = Yt.data() + i * l_;
        const std::int64_t b = static_cast<std::int64_t>(indptr[i]);
        const std::int64_t e = static_cast<std::int64_t>(indptr[i + 1]);
        for (std::int64_t p = b; p < e; ++p) {
          add_scaled_row(static_cast<Index>(indices[p]), static_cast<double>(data[p]), ycol);
        }
      }
      return Yt.transpose();
    }

    MatrixXd Y(m, l_);
    const Index nchunks = (m + kChunk - 1) / kChunk;
#pragma omp parallel if (m * static_cast<Index>(N_) >= 4096)
    {
      MatrixXd Zc(kChunk, static_cast<Index>(N_));
      std::vector<double> buf(static_cast<std::size_t>(kSub) * N_);
#pragma omp for schedule(static)
      for (Index ch = 0; ch < nchunks; ++ch) {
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
    }
    return Y;
  }

 private:
  static constexpr Index kChunk = 256;     // rows per chunk (per-thread working set)
  static constexpr Index kColChunk = 256;  // columns per slab in apply_subblock_left
  static constexpr Index kSub = 8;      // rows transformed together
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
    for (Index s0 = 0; s0 < len; s0 += kSub) {
      const Index sl = std::min<Index>(kSub, len - s0);
      for (std::size_t c = 0; c < N; ++c) {
        const double dc = d_[c];
        const double* zc = Z + static_cast<Index>(c) * ldz + s0;   // contiguous in r
        for (Index r = 0; r < sl; ++r) buf[static_cast<std::size_t>(r) * N + c] = dc * zc[r];
      }
      for (Index r = 0; r < sl; ++r) fwht(&buf[static_cast<std::size_t>(r) * N], N);
      for (Index t = 0; t < l_; ++t) {
        const std::uint32_t s = samples_[static_cast<std::size_t>(t)];
        double* yt = Y + t * ldy + s0;
        for (Index r = 0; r < sl; ++r) yt[r] = scale_ * buf[static_cast<std::size_t>(r) * N + s];
      }
    }
  }

  // In-place unnormalized fast Walsh-Hadamard transform, N a power of two. Radix-4 passes
  // halve the sweeps over memory; unit-stride inner loops auto-vectorize.
  static void fwht(double* HSK_RESTRICT x, std::size_t N) {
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
    if (h < N) {  // one leftover radix-2 pass when log2(N) is odd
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
#pragma omp parallel
    {
      std::vector<double> buf(static_cast<std::size_t>(kSub) * N_);
#pragma omp for schedule(static)
      for (Index ch = 0; ch < nchunks; ++ch) {
        const Index r0 = ch * kChunk;
        const Index len = std::min<Index>(kChunk, m - r0);
        srht_rows(Z.data() + r0, Z.outerStride(), len, Y.data() + r0, Y.outerStride(), buf);
      }
    }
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
#pragma omp parallel for schedule(static) if (nnz >= 4096)
      for (Index i = 0; i < m; ++i) {
        double acc = 0.0;
        const std::int64_t b = static_cast<std::int64_t>(indptr[i]);
        const std::int64_t e = static_cast<std::int64_t>(indptr[i + 1]);
        for (std::int64_t p = b; p < e; ++p) {
          acc += static_cast<double>(data[p]) * bx[static_cast<Index>(indices[p])];
        }
        yx[i] = acc;
      }
      return Y;
    }
    using RowMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    const RowMat Br = B;
    RowMat Yr = RowMat::Zero(m, k);
#pragma omp parallel for schedule(static) if (nnz * static_cast<std::size_t>(k) >= 4096)
    for (Index i = 0; i < m; ++i) {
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

// Single-pass fused Z += A_tile^T * (A_tile * Q) + optional ||A_tile||_F^2 accumulation.
// Q and Z_accum are column-major (n_cols x l) buffers.
template <typename IT, typename ValT>
void csr_fused_ata(Index m_rows, Index n_cols, const IT* indptr, const IT* indices,
                   const ValT* data, std::size_t nnz, const double* Q, Index l,
                   double* Z_accum, double* frob_sq_accum = nullptr) {
  static_assert(std::is_integral<IT>::value, "csr_fused_ata: IT must be an integral type");
  static_assert(std::is_same<ValT, float>::value || std::is_same<ValT, double>::value,
                "csr_fused_ata: ValT must be float or double");
  if (m_rows < 0 || n_cols < 0 || l < 0)
    throw std::invalid_argument("csr_fused_ata: negative dimensions");
  if (indptr == nullptr || (nnz > 0 && (indices == nullptr || data == nullptr)))
    throw std::invalid_argument("csr_fused_ata: null CSR buffers");
  if (n_cols > 0 && l > 0 && (Q == nullptr || Z_accum == nullptr))
    throw std::invalid_argument("csr_fused_ata: null Q or Z_accum");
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
    frob_sq += v * v;
  }
  if (frob_sq_accum != nullptr) *frob_sq_accum += frob_sq;
  if (m_rows == 0 || n_cols == 0 || l == 0 || nnz == 0) return;

  using RowMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  Eigen::Map<const MatrixXd> Q_map(Q, n_cols, l);
  Eigen::Map<MatrixXd> Z_map(Z_accum, n_cols, l);
  const RowMat Qr = Q_map;
  RowMat Zr = RowMat::Zero(n_cols, l);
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
}

template <typename Scalar>
void dense_fused_ata(const Scalar* A_tile, Index mr, Index n_cols,
                     Index row_stride, Index col_stride, const double* Q, Index l,
                     double* Z_accum, double* frob_sq_accum = nullptr) {
  static_assert(std::is_same<Scalar, float>::value || std::is_same<Scalar, double>::value,
                "dense_fused_ata: Scalar must be float or double");
  if (mr < 0 || n_cols < 0 || l < 0)
    throw std::invalid_argument("dense_fused_ata: negative dimensions");
  if (mr == 0 || n_cols == 0) return;
  if (A_tile == nullptr) throw std::invalid_argument("dense_fused_ata: null A_tile");
  if (l > 0 && (Q == nullptr || Z_accum == nullptr))
    throw std::invalid_argument("dense_fused_ata: null Q or Z_accum");

  double frob_sq = 0.0;
  if (row_stride == 1) {
    for (Index c = 0; c < n_cols; ++c) {
      const Scalar* col = A_tile + c * col_stride;
      for (Index r = 0; r < mr; ++r) {
        const double v = static_cast<double>(col[r]);
        if (!std::isfinite(v))
          throw std::invalid_argument("dense_fused_ata: non-finite values");
        frob_sq += v * v;
      }
    }
  } else {
    for (Index r = 0; r < mr; ++r) {
      const Scalar* row = A_tile + r * row_stride;
      for (Index c = 0; c < n_cols; ++c) {
        const double v = static_cast<double>(row[c * col_stride]);
        if (!std::isfinite(v))
          throw std::invalid_argument("dense_fused_ata: non-finite values");
        frob_sq += v * v;
      }
    }
  }
  if (frob_sq_accum != nullptr) *frob_sq_accum += frob_sq;
  if (l == 0) return;

  Eigen::Map<const MatrixXd> Q_map(Q, n_cols, l);
  Eigen::Map<MatrixXd> Z_map(Z_accum, n_cols, l);

  constexpr Index kTile = 256;
  if constexpr (std::is_same<Scalar, double>::value) {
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

  constexpr Index kColTile = 1024;
  MatrixXd Tbuf(std::min<Index>(kTile, mr), std::min<Index>(kColTile, n_cols));
  MatrixXd W(std::min<Index>(kTile, mr), l);
  for (Index r0 = 0; r0 < mr; r0 += kTile) {
    const Index sub = std::min<Index>(kTile, mr - r0);
    W.topRows(sub).setZero();
    for (Index c0 = 0; c0 < n_cols; c0 += kColTile) {
      const Index clen = std::min<Index>(kColTile, n_cols - c0);
      auto T = Tbuf.block(0, 0, sub, clen);
      if (col_stride == 1) {
        for (Index r = 0; r < sub; ++r) {
          const Scalar* srow = A_tile + (r0 + r) * row_stride + c0;
          for (Index c = 0; c < clen; ++c) T(r, c) = static_cast<double>(srow[c]);
        }
      } else {
        for (Index c = 0; c < clen; ++c) {
          for (Index r = 0; r < sub; ++r)
            T(r, c) = static_cast<double>(A_tile[(r0 + r) * row_stride + (c0 + c) * col_stride]);
        }
      }
      W.topRows(sub).noalias() += T * Q_map.middleRows(c0, clen);
    }
    for (Index c0 = 0; c0 < n_cols; c0 += kColTile) {
      const Index clen = std::min<Index>(kColTile, n_cols - c0);
      auto T = Tbuf.block(0, 0, sub, clen);
      if (col_stride == 1) {
        for (Index r = 0; r < sub; ++r) {
          const Scalar* srow = A_tile + (r0 + r) * row_stride + c0;
          for (Index c = 0; c < clen; ++c) T(r, c) = static_cast<double>(srow[c]);
        }
      } else {
        for (Index c = 0; c < clen; ++c) {
          for (Index r = 0; r < sub; ++r)
            T(r, c) = static_cast<double>(A_tile[(r0 + r) * row_stride + (c0 + c) * col_stride]);
        }
      }
      Z_map.middleRows(c0, clen).noalias() += T.transpose() * W.topRows(sub);
    }
  }
}

namespace detail {

template <typename IT, typename ValT>
void op_fused_ata(const CsrMatView<IT, ValT>& A, const Eigen::Ref<const MatrixXd>& Q,
                  MatrixXd& Z, double* frob_sq) {
  Z.setZero(A.n, Q.cols());
  if (frob_sq) *frob_sq = 0.0;
  csr_fused_ata<IT, ValT>(A.m, A.n, A.indptr, A.indices, A.data, A.nnz,
                          Q.data(), Q.cols(), Z.data(), frob_sq);
}

template <typename Scalar>
void op_fused_ata(const StridedDenseView<Scalar>& A, const Eigen::Ref<const MatrixXd>& Q,
                  MatrixXd& Z, double* frob_sq) {
  Z.setZero(A.n, Q.cols());
  if (frob_sq) *frob_sq = 0.0;
  dense_fused_ata<Scalar>(A.data, A.m, A.n, A.row_stride, A.col_stride,
                          Q.data(), Q.cols(), Z.data(), frob_sq);
}

inline void op_fused_ata(const MatrixXd& A, const Eigen::Ref<const MatrixXd>& Q,
                         MatrixXd& Z, double* frob_sq) {
  Z.setZero(A.cols(), Q.cols());
  if (frob_sq) *frob_sq = 0.0;
  dense_fused_ata<double>(A.data(), A.rows(), A.cols(), 1, A.outerStride(),
                          Q.data(), Q.cols(), Z.data(), frob_sq);
}

inline void op_fused_ata(const SpMat& A, const Eigen::Ref<const MatrixXd>& Q,
                         MatrixXd& Z, double* frob_sq) {
  if (frob_sq) *frob_sq = A.squaredNorm();
  MatrixXd Y = A * Q;
  Z.noalias() = A.transpose() * Y;
}

template <typename IT, typename ValT>
MatrixXd op_row_block_matmul(const CsrMatView<IT, ValT>& A, Index r0, Index mr,
                             const Eigen::Ref<const MatrixXd>& B) {
  const std::size_t off = static_cast<std::size_t>(A.indptr[r0]);
  const std::size_t sub_nnz = static_cast<std::size_t>(A.indptr[r0 + mr]) - off;
  std::vector<IT> sub_ip(static_cast<std::size_t>(mr) + 1);
  const IT base = A.indptr[r0];
  for (Index i = 0; i <= mr; ++i) sub_ip[static_cast<std::size_t>(i)] = A.indptr[r0 + i] - base;
  CsrMatView<IT, ValT> sub{mr, A.n, sub_ip.data(), A.indices + off, A.data + off, sub_nnz};
  return sub.matmul(B);
}

template <typename Scalar>
MatrixXd op_row_block_matmul(const StridedDenseView<Scalar>& A, Index r0, Index mr,
                             const Eigen::Ref<const MatrixXd>& B) {
  StridedDenseView<Scalar> sub{A.data + r0 * A.row_stride, mr, A.n, A.row_stride, A.col_stride};
  return sub.matmul(B);
}

inline MatrixXd op_row_block_matmul(const MatrixXd& A, Index r0, Index mr,
                                    const Eigen::Ref<const MatrixXd>& B) {
  return A.middleRows(r0, mr) * B;
}

inline MatrixXd op_row_block_matmul(const SpMat& A, Index r0, Index mr,
                                    const Eigen::Ref<const MatrixXd>& B) {
  return A.middleRows(r0, mr) * B;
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

// Thin QR returning Q (n x cols) and upper-triangular R (cols x cols) with non-negative or exact diag.
inline void thin_qr(const Eigen::Ref<const MatrixXd>& M, MatrixXd& Q_out, MatrixXd& R_out) {
  const Index rows = M.rows(), cols = M.cols();
  Eigen::HouseholderQR<MatrixXd> qr(M);
  Q_out = qr.householderQ() * MatrixXd::Identity(rows, cols);
  R_out = MatrixXd::Zero(cols, cols);
  const Index top = std::min(rows, cols);
  R_out.topRows(top) = qr.matrixQR().topRows(top).triangularView<Eigen::Upper>();
}

// Orthonormalizes cols of Z (n x cols) against K[:, :k_filled] with 2-stage SplitMix64 rank-drop guards.
inline void guarded_orth_against(MatrixXd& Z, const MatrixXd& K, Index k_filled, double tol,
                                 std::uint64_t base_salt, MatrixXd& Q_out) {
  const Index n = Z.rows(), cols = Z.cols();
  const Index max_orth = std::min(cols, n - k_filled);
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
                               base_salt ^ (salt_ctr++ * 0x9E3779B97F4A7C15ULL));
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
                               base_salt ^ (salt_ctr++ * 0xBF58476D1CE4E5B9ULL));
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
                                 base_salt ^ (salt_ctr++ * 0x94D049BB133111EBULL));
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

}  // namespace detail

template <class MatView>
SvdResult block_krylov_svd(const MatView& A, const BlockKrylovOptions& opts,
                           const Eigen::Ref<const MatrixXd>* seed_V = nullptr) {
  const Index m = A.rows(), n = A.cols();
  if (m < 1 || n < 1) throw std::invalid_argument("block_krylov_svd: m and n must be >= 1");
  if (opts.rank < 1) throw std::invalid_argument("block_krylov_svd: rank must be >= 1");
  if (opts.oversample < 0) throw std::invalid_argument("block_krylov_svd: oversample must be >= 0");
  if (opts.power_iters < 0) throw std::invalid_argument("block_krylov_svd: power_iters must be >= 0");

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
  MatrixXd Q, R_init;
  detail::thin_qr(Q_init, Q, R_init);
  // Guard Q_init in case seed_V had linearly dependent columns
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
    double step_frob_sq = 0.0;
    detail::op_fused_ata(A, Q, Z, (t == 0) ? &step_frob_sq : nullptr);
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

  // Condition-safe Streaming TSQR finalization over row blocks W_i = A_i * K_used
  const Index row_tile = std::max<Index>(256, 2 * Ks);
  MatrixXd R_acc(0, Ks);
  for (Index r0 = 0; r0 < m; r0 += row_tile) {
    const Index mr = std::min<Index>(row_tile, m - r0);
    MatrixXd Wi = detail::op_row_block_matmul(A, r0, mr, K_used);
    MatrixXd Ri;
    if (mr > Ks) {
      Eigen::HouseholderQR<MatrixXd> qr_w(Wi);
      Ri = qr_w.matrixQR().topRows(Ks).triangularView<Eigen::Upper>();
    } else {
      Ri = Wi;
    }
    if (R_acc.rows() == 0) {
      if (Ri.rows() > Ks) {
        Eigen::HouseholderQR<MatrixXd> qr_r(Ri);
        R_acc = qr_r.matrixQR().topRows(Ks).triangularView<Eigen::Upper>();
      } else {
        Eigen::HouseholderQR<MatrixXd> qr_r(Ri);
        const Index keep = std::min<Index>(Ri.rows(), Ks);
        R_acc = MatrixXd::Zero(keep, Ks);
        R_acc = qr_r.matrixQR().topRows(keep).triangularView<Eigen::Upper>();
      }
    } else {
      MatrixXd stacked(R_acc.rows() + Ri.rows(), Ks);
      stacked.topRows(R_acc.rows()) = R_acc;
      stacked.bottomRows(Ri.rows()) = Ri;
      Eigen::HouseholderQR<MatrixXd> qr_s(stacked);
      const Index keep = std::min<Index>(stacked.rows(), Ks);
      R_acc = qr_s.matrixQR().topRows(keep).triangularView<Eigen::Upper>();
    }
  }

  Eigen::BDCSVD<MatrixXd> svd_r(R_acc, Eigen::ComputeThinU | Eigen::ComputeThinV);
  const Index k_eff = std::min<Index>(k_out, svd_r.singularValues().size());
  SvdResult res;
  res.S = VectorXd::Zero(k_out);
  res.S.head(k_eff) = svd_r.singularValues().head(k_eff);

  if (res.S.size() > 0 && res.S(0) == 0.0) {
    if (opts.compute_u) res.U = MatrixXd::Identity(m, k_out);
    res.V = MatrixXd::Identity(n, k_out);
    return res;
  }

  res.V = MatrixXd::Zero(n, k_out);
  res.V.leftCols(k_eff).noalias() = K_used * svd_r.matrixV().leftCols(k_eff);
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
      W_u.middleRows(r0, mr) = detail::op_row_block_matmul(A, r0, mr, res.V);
    }
    res.U = detail::build_condition_safe_u(W_u, res.S, m, n, opts.seed);
  }
  return res;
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
template <class MatT>
double residual_norm_estimate(const MatT& A, const MatrixXd& Q, int r = 10,
                              std::uint64_t seed = 7) {
  if (A.rows() == 0 || A.cols() == 0 || r <= 0) return 0.0;
  MatrixXd G(A.cols(), r);
  detail::fill_gaussian_splitmix64(G.data(), static_cast<std::size_t>(G.size()), seed);
  MatrixXd AG = detail::op_matmul(A, G);
  if (Q.cols() > 0) {
    MatrixXd T = Q.transpose() * AG;
    AG.noalias() -= Q * T;
  }
  constexpr double kSqrt2OverPi = 0.7978845608028654;
  return 10.0 * kSqrt2OverPi * AG.colwise().norm().maxCoeff();
}

// Right-space certified error ||A (I - V V^T)||_2 when compute_u == false.
template <class MatT>
double residual_norm_estimate_right(const MatT& A, const MatrixXd& V, int r = 10,
                                    std::uint64_t seed = 7) {
  if (A.rows() == 0 || A.cols() == 0 || r <= 0) return 0.0;
  MatrixXd G(A.cols(), r);
  detail::fill_gaussian_splitmix64(G.data(), static_cast<std::size_t>(G.size()), seed);
  if (V.cols() > 0) {
    MatrixXd T = V.transpose() * G;
    G.noalias() -= V * T;
  }
  MatrixXd AG = detail::op_matmul(A, G);
  constexpr double kSqrt2OverPi = 0.7978845608028654;
  return 10.0 * kSqrt2OverPi * AG.colwise().norm().maxCoeff();
}

// Power-iteration estimate of ||(I - QQ^T) A||_2. Tight in practice, converges from below,
// carries no guarantee.
template <class MatT>
double residual_spectral_estimate(const MatT& A, const MatrixXd& Q, int iters = 20,
                                  std::uint64_t seed = 11) {
  if (A.rows() == 0 || A.cols() == 0 || iters <= 0) return 0.0;
  MatrixXd x(A.cols(), 1);
  detail::fill_gaussian_splitmix64(x.data(), static_cast<std::size_t>(x.size()), seed);
  const double xn = x.norm();
  if (xn == 0.0) return 0.0;
  x /= xn;
  double sigma = 0.0;
  for (int i = 0; i < iters; ++i) {
    MatrixXd y = detail::op_matmul(A, x);
    if (Q.cols() > 0) {
      y.noalias() -= Q * (Q.transpose() * y);
    }
    MatrixXd z = detail::op_rmatmul(A, y);
    const double nz = z.norm();
    if (nz == 0.0) return 0.0;
    sigma = std::sqrt(nz);
    x = z / nz;
  }
  return sigma;
}

template <class MatT>
double spectral_norm_estimate(const MatT& A, int iters = 12, std::uint64_t seed = 3) {
  if (A.rows() == 0 || A.cols() == 0 || iters <= 0) return 0.0;
  MatrixXd x(A.cols(), 1);
  detail::fill_gaussian_splitmix64(x.data(), static_cast<std::size_t>(x.size()), seed);
  const double xn = x.norm();
  if (xn == 0.0) return 0.0;
  x /= xn;
  double sigma = 0.0;
  for (int i = 0; i < iters; ++i) {
    MatrixXd y = detail::op_matmul(A, x);
    MatrixXd z = detail::op_rmatmul(A, y);
    const double nz = z.norm();
    if (nz == 0.0) return 0.0;
    sigma = std::sqrt(nz);
    x = z / nz;
  }
  return sigma;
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
    const double e = rigorous ? residual_norm_estimate(A, r.U) : residual_spectral_estimate(A, r.U);
    if (e <= target || o.rank >= kmax) {
      if (residual_est) *residual_est = e;
      return r;
    }
    k *= 2;
  }
}

// ---------------------------------------------------------------------------
// StreamingLowRank : single-pass, turnstile, mergeable low-rank sketch (HMT sec. 5.5).
//   Keeps  Yt = (A Omega)^T (l x m)  and  W = Psi A (s x n); both Omega and Psi are hybrid sketches.
//   finalize:  Q = orth(Y),  X = argmin ||(Psi Q) X - W||,  A ~= Q X.
// Memory: (l*m + s*n) doubles. Cost per entry: O(l + s).
// ---------------------------------------------------------------------------
class StreamingLowRank {
 public:
  using BlobInfo = detail::BlobHeader;

  static constexpr Index kDefaultOversample = 10;
  static constexpr double kDefaultCoreFactor = 4.0;
  static constexpr double kDefaultCFactor = 8.0;

  StreamingLowRank(Index m, Index n, Index rank, Index oversample = kDefaultOversample,
                   double core_factor = kDefaultCoreFactor, double c_factor = kDefaultCFactor,
                   std::uint64_t seed = 0xC0FFEEULL)
      : StreamingLowRank(m, n, rank, oversample, core_factor, c_factor, seed,
                         detail::make_dims(m, n, rank, oversample, core_factor, c_factor)) {}

  // Serialized size for given parameters (SIZE_MAX if it does not fit in size_t). Throws on bad params.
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

  // ---- parameters ---------------------------------------------------------
  Index m() const { return m_; }
  Index n() const { return n_; }
  Index rank() const { return rank_; }
  Index oversample() const { return oversample_; }
  double core_factor() const { return core_factor_; }
  double c_factor() const { return c_factor_; }
  std::uint64_t seed() const { return seed_; }
  Index sketch_rank() const { return l_; }   // l
  Index core_size() const { return s_; }     // s

  bool same_params(const StreamingLowRank& o) const {
    return detail::first_param_mismatch(header(0), o.header(0)) == nullptr;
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
  // The apply loop is a pure unit-stride FMA stream per entry, with software prefetch of the
  // destination columns a few entries ahead (they are random-access into Yt_ and W_).
  template <typename IT, typename ValT = double>
  void update_coo(const IT* rows, const IT* cols, const ValT* vals,
                  std::size_t count, double scale = 1.0) {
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
      if (r < 0 || r >= m_ || c < 0 || c >= n_)
        throw std::out_of_range("update_coo: index outside [0,m) x [0,n)");
      const double v = static_cast<double>(vals[k]);
      if (!std::isfinite(v) || !std::isfinite(v * scale))
        throw std::invalid_argument("update_coo: value must be finite");
    }
    if (count == 0 || scale == 0.0) return;
    constexpr std::size_t kAhead = 8;
    for (std::size_t k = 0; k < count; ++k) {
      if (k + kAhead < count) {
        prefetch_columns(static_cast<std::int64_t>(rows[k + kAhead]),
                         static_cast<std::int64_t>(cols[k + kAhead]));
      }
      update_unchecked(static_cast<Index>(rows[k]), static_cast<Index>(cols[k]),
                       static_cast<double>(vals[k]) * scale);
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
    static_assert(std::is_integral<IT>::value, "update_csr: IT must be an integral type");
    static_assert(std::is_same<ValT, float>::value || std::is_same<ValT, double>::value,
                  "update_csr: ValT must be float or double");
    if (!std::isfinite(scale))
      throw std::invalid_argument("update_csr: scale must be finite");
    if (indptr == nullptr || (nnz > 0 && (indices == nullptr || data == nullptr)))
      throw std::invalid_argument("update_csr: null input");
    if (indptr[0] != 0)
      throw std::invalid_argument("update_csr: indptr[0] must be 0");
    for (Index i = 0; i < m_; ++i) {
      if (indptr[i + 1] < indptr[i])
        throw std::invalid_argument("update_csr: indptr must be non-decreasing");
    }
    if (static_cast<std::int64_t>(indptr[m_]) != static_cast<std::int64_t>(nnz))
      throw std::invalid_argument("update_csr: indptr[m] must equal nnz");
    for (std::size_t p = 0; p < nnz; ++p) {
      const std::int64_t col = static_cast<std::int64_t>(indices[p]);
      if (col < 0 || col >= n_)
        throw std::out_of_range("update_csr: column index outside [0,n)");
      const double v = static_cast<double>(data[p]);
      if (!std::isfinite(v) || !std::isfinite(v * scale))
        throw std::invalid_argument("update_csr: value must be finite");
    }
    if (nnz == 0 || scale == 0.0) return;

    constexpr std::int64_t kAhead = 8;
    const std::int64_t total = static_cast<std::int64_t>(nnz);
    const Index nw = std::min<Index>(s_, 32);
    for (Index i = 0; i < m_; ++i) {
      const std::int64_t b = static_cast<std::int64_t>(indptr[i]);
      const std::int64_t e = static_cast<std::int64_t>(indptr[i + 1]);
      if (b == e) continue;
      const auto pl = psi_.locate(i);
      double* yrow = Yt_.data() + i * l_;
      for (std::int64_t p = b; p < e; ++p) {
        if (p + kAhead < total) {
          const double* wn = W_.data() + static_cast<Index>(indices[p + kAhead]) * s_;
          for (Index t = 0; t < nw; t += 8) HSK_PREFETCH_W(wn + t);
        }
        const Index j = static_cast<Index>(indices[p]);
        const double v = static_cast<double>(data[p]) * scale;
        om_.add_scaled_bucket(om_.locate(j), v, yrow);
        psi_.add_scaled_bucket(pl, v, W_.data() + j * s_);
      }
    }
  }

  // Sparse delta: best when nnz(D) is small relative to m*n.
  void update(const SpMat& D) {
    if (D.rows() != m_ || D.cols() != n_) throw std::invalid_argument("update: shape mismatch");
    for (Index j = 0; j < D.outerSize(); ++j)
      for (SpMat::InnerIterator it(D, j); it; ++it)
        if (!std::isfinite(it.value())) throw std::invalid_argument("update: value must be finite");
    for (Index j = 0; j < D.outerSize(); ++j)
      for (SpMat::InnerIterator it(D, j); it; ++it) update_unchecked(it.row(), j, it.value());
  }

  // Strided dense sub-block update: A[row_offset:row_offset+bm, col_offset:col_offset+bn] += scale * D.
  // Atomic pre-mutation validation prevents integer underflow and handles empty blocks cleanly.
  template <typename Scalar = double>
  void update_dense_strided(const Scalar* data, Index bm, Index bn,
                            Index row_stride, Index col_stride,
                            Index row_offset = 0, Index col_offset = 0,
                            double scale = 1.0) {
    static_assert(std::is_same<Scalar, float>::value || std::is_same<Scalar, double>::value,
                  "update_dense_strided: Scalar must be float or double");
    if (!std::isfinite(scale))
      throw std::invalid_argument("update_dense_strided: scale must be finite");
    if (bm < 0 || bn < 0)
      throw std::invalid_argument("update_dense_strided: block dimensions must be >= 0");
    if (bm > m_ || bn > n_)
      throw std::out_of_range("update_dense_strided: block dimensions exceed sketch shape");
    if (row_offset < 0 || col_offset < 0 || row_offset > m_ - bm || col_offset > n_ - bn)
      throw std::out_of_range("update_dense_strided: block offset outside sketch bounds");
    if (bm == 0 || bn == 0) return;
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
    if (scale == 0.0) return;

    om_.apply_subblock_right<Scalar>(
        data, bm, bn, row_stride, col_stride, col_offset, scale, Yt_.data() + row_offset * l_, l_);
    psi_.apply_subblock_left<Scalar>(
        data, bm, bn, row_stride, col_stride, row_offset, scale, W_.data() + col_offset * s_, s_);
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
    using RawScalar = typename Derived::Scalar;
    if constexpr (std::is_same<RawScalar, float>::value || std::is_same<RawScalar, double>::value) {
      constexpr int Opts = Derived::IsRowMajor ? Eigen::RowMajor : Eigen::ColMajor;
      using MatType = Eigen::Matrix<RawScalar, Eigen::Dynamic, Eigen::Dynamic, Opts>;
      Eigen::Ref<const MatType, 0, Eigen::OuterStride<>> ref(D.derived());
      update_dense_strided<RawScalar>(
          ref.data(), ref.rows(), ref.cols(), ref.rowStride(), ref.colStride(),
          row_offset, col_offset, scale);
    } else {
      MatrixXd eval = D.template cast<double>();
      update_dense_strided<double>(
          eval.data(), eval.rows(), eval.cols(), eval.rowStride(), eval.colStride(),
          row_offset, col_offset, scale);
    }
  }

  // ---- merging ------------------------------------------------------------
  void merge(const StreamingLowRank& o) {
    if (const char* bad = detail::first_param_mismatch(header(0), o.header(0)))
      throw std::invalid_argument(std::string("incompatible sketches: parameter '") + bad + "' differs");
    Yt_ += o.Yt_;
    W_ += o.W_;
  }

  // Adds a serialized sketch straight from bytes (no intermediate object or copy).
  // Atomic: the checksum is verified before this sketch is modified.
  void merge_from_buffer(const std::uint8_t* buf, std::size_t size) {
    const BlobInfo h = verify_buffer(buf, size);
    if (const char* bad = detail::first_param_mismatch(header(0), h))
      throw std::invalid_argument(std::string("incompatible sketches: parameter '") + bad + "' differs");
    const std::size_t ny = static_cast<std::size_t>(Yt_.size());
    detail::add_from_bytes(Yt_.data(), buf + detail::kHeaderBytes, ny);
    detail::add_from_bytes(W_.data(), buf + detail::kHeaderBytes + ny * 8, static_cast<std::size_t>(W_.size()));
  }

  // out = a + b on raw blobs (what a SQL scalar function needs). nout must equal na; no aliasing.
  static void merge_buffers(const std::uint8_t* a, std::size_t na, const std::uint8_t* b, std::size_t nb,
                            std::uint8_t* out, std::size_t nout) {
    detail::merge_blobs(a, na, b, nb, out, nout);
  }

  // ---- binary serialization ----------------------------------------------
  std::size_t serialized_size() const {
    return detail::blob_bytes(header(0));
  }

  // Writes the blob directly into caller memory (e.g. a DuckDB string buffer). Returns bytes written.
  std::size_t serialize_to_buffer(std::uint8_t* dst, std::size_t capacity) const {
    const std::size_t need = serialized_size();
    if (dst == nullptr || capacity < need) throw std::length_error("serialize_to_buffer: buffer too small");
    const std::size_t ny = static_cast<std::size_t>(Yt_.size());
    const std::size_t nw = static_cast<std::size_t>(W_.size());
    std::uint8_t* p = dst + detail::kHeaderBytes;
    std::memcpy(p, Yt_.data(), ny * 8);
    std::memcpy(p + ny * 8, W_.data(), nw * 8);
    detail::Checksum cs;
    cs.doubles(Yt_.data(), ny);
    cs.doubles(W_.data(), nw);
    detail::write_header(dst, header(cs.digest()));
    return need;
  }

  std::vector<std::uint8_t> serialize() const {
    std::vector<std::uint8_t> out(serialized_size());
    serialize_to_buffer(out.data(), out.size());
    return out;
  }

  // Validates structure, exact length and the payload checksum. Throws std::invalid_argument /
  // std::runtime_error on bad input.
  static BlobInfo verify_buffer(const std::uint8_t* buf, std::size_t size) {
    const BlobInfo h = detail::read_header(buf, size);
    if (detail::checksum_bytes(buf + detail::kHeaderBytes, detail::payload_doubles(h)) != h.checksum)
      throw std::runtime_error("hsk blob: corrupt (checksum mismatch)");
    return h;
  }

  // Structure-only inspection (cheap; no checksum pass).
  static BlobInfo inspect_buffer(const std::uint8_t* buf, std::size_t size) {
    return detail::read_header(buf, size);
  }

  // Rebuilds a sketch from a blob: one memcpy of the payload straight into Eigen storage.
  static StreamingLowRank deserialize_from_buffer(const std::uint8_t* buf, std::size_t size) {
    const BlobInfo h = detail::read_header(buf, size);   // size == expected, so allocation <= blob size
    StreamingLowRank sk(h.m, h.n, h.rank, h.oversample, h.core_factor, h.c_factor, h.seed);
    const std::size_t ny = static_cast<std::size_t>(sk.Yt_.size());
    const std::size_t nw = static_cast<std::size_t>(sk.W_.size());
    std::memcpy(sk.Yt_.data(), buf + detail::kHeaderBytes, ny * 8);
    std::memcpy(sk.W_.data(), buf + detail::kHeaderBytes + ny * 8, nw * 8);
    detail::Checksum cs;
    cs.doubles(sk.Yt_.data(), ny);
    cs.doubles(sk.W_.data(), nw);
    if (cs.digest() != h.checksum) throw std::runtime_error("hsk blob: corrupt (checksum mismatch)");
    return sk;
  }

  static StreamingLowRank deserialize(const std::vector<std::uint8_t>& v) {
    return deserialize_from_buffer(v.data(), v.size());
  }

  // ---- factorization ------------------------------------------------------
  SvdResult finalize(Index k, double rcond = -1.0, SketchDiagnostics* diag = nullptr) const {
    if (k < 1) throw std::invalid_argument("finalize: k must be >= 1");
    if (!std::isfinite(rcond)) throw std::invalid_argument("finalize: rcond must be finite");
    k = std::min<Index>(k, std::min(rank_, l_));  // components past `rank` are mostly noise
    MatrixXd Q = detail::orth(MatrixXd(Yt_.transpose()));             // m x l
    MatrixXd PQ = psi_.apply(Q.transpose()).transpose();              // s x l  (= Psi Q)
    Eigen::BDCSVD<MatrixXd> svd_pq(PQ, Eigen::ComputeThinU | Eigen::ComputeThinV);
    const VectorXd& sv = svd_pq.singularValues();
    const double eff_rcond =
        (rcond < 0.0)
            ? (std::numeric_limits<double>::epsilon() * static_cast<double>(std::max(s_, l_)))
            : rcond;
    const double smax = (sv.size() > 0) ? sv(0) : 0.0;
    const double cutoff = eff_rcond * smax;
    Index eff_rank = 0;
    for (Index i = 0; i < sv.size(); ++i) {
      if (sv(i) > cutoff) ++eff_rank;
    }
    MatrixXd X;
    if (eff_rank == 0) {
      X = MatrixXd::Zero(l_, n_);
    } else {
      MatrixXd UtW = svd_pq.matrixU().leftCols(eff_rank).transpose() * W_;
      UtW.array().colwise() /= sv.head(eff_rank).array();
      X.noalias() = svd_pq.matrixV().leftCols(eff_rank) * UtW;
    }
    if (diag != nullptr) {
      MatrixXd res_mat = PQ * X - W_;
      diag->residual_frob = res_mat.norm();
      diag->cond_psi_q = (eff_rank < l_ || smax <= 0.0 || sv(l_ - 1) <= cutoff)
                             ? std::numeric_limits<double>::infinity()
                             : (smax / sv(l_ - 1));
      diag->effective_rcond = eff_rcond;
      diag->effective_rank = eff_rank;
    }
    return detail::svd_from_Bt(Q, MatrixXd(X.transpose()), k);
  }

 private:
  StreamingLowRank(Index m, Index n, Index rank, Index oversample, double core_factor, double c_factor,
                   std::uint64_t seed, const detail::Dims& d)
      : m_(m), n_(n), rank_(rank), oversample_(oversample), core_factor_(core_factor),
        c_factor_(c_factor), seed_(seed), l_(static_cast<Index>(d.l)), s_(static_cast<Index>(d.s)),
        om_(n, l_, c_factor, seed),
        psi_(m, s_, c_factor, seed ^ 0xA5A5A5A5DEADBEEFULL),
        Yt_(MatrixXd::Zero(l_, m)),
        W_(MatrixXd::Zero(s_, n)) {}

  detail::BlobHeader header(std::uint64_t checksum) const {
    detail::BlobHeader h;
    h.m = m_; h.n = n_; h.rank = rank_; h.oversample = oversample_;
    h.l = l_; h.s = s_;
    h.core_factor = core_factor_; h.c_factor = c_factor_;
    h.seed = seed_; h.checksum = checksum;
    return h;
  }

  void update_unchecked(Index i, Index j, double v) {
    om_.add_scaled_bucket(om_.locate(j), v, Yt_.data() + i * l_);
    psi_.add_scaled_bucket(psi_.locate(i), v, W_.data() + j * s_);
  }

  void prefetch_columns(std::int64_t i, std::int64_t j) const {
    const double* y = Yt_.data() + static_cast<Index>(i) * l_;
    const double* w = W_.data() + static_cast<Index>(j) * s_;
    const Index ny = std::min<Index>(l_, 32), nw = std::min<Index>(s_, 32);   // up to 4 cache lines each
    for (Index t = 0; t < ny; t += 8) HSK_PREFETCH_W(y + t);
    for (Index t = 0; t < nw; t += 8) HSK_PREFETCH_W(w + t);
  }

  Index m_, n_, rank_, oversample_;
  double core_factor_, c_factor_;
  std::uint64_t seed_;
  Index l_, s_;
  HybridSketch om_, psi_;
  MatrixXd Yt_, W_;
};

}  // namespace hsk
