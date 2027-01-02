// native/bindings.cpp : nanobind >= 3.1 module `hsk_native`.
//
// Zero-copy Eigen/C++17 bindings for:
//   * StreamingLowRank (CountSketch+SRHT and PureSparseStack, 96-byte HSK2 default writer,
//     read-only 88-byte HSK1 auto-detect, zero-copy np.memmap attachment)
//   * Certified Block Krylov / Subspace SVD with optional col_mean centering
//   * Native spectral / residual norm estimators and HSK test-matrix parity generator
//   * Implicit-kernel randomized Nystrom + Nystrom-PCG with F5 PcgStatus
//
// Module is explicitly GIL-requiring (no nb::mod_gil_not_used()); long C++ kernels release
// the GIL via nb::gil_scoped_release.
#include <nanobind/nanobind.h>
#include <nanobind/eigen/dense.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "hybrid_sketch.hpp"
#include "nystrom_cpu.hpp"

namespace nb = nanobind;
namespace hd = hsk::detail;

using hsk::Index;
using hsk::MatrixXd;
using hsk::SpMat;
using hsk::SvdResult;
using hsk::VectorXd;

namespace {

using CpuArray = nb::ndarray<nb::ro, nb::device::cpu>;

// ---------------------------------------------------------------------------
// Array dtype / contiguity / coercion helpers (zero-copy fast path)
// ---------------------------------------------------------------------------
template <typename T>
bool is_aligned_ptr(const void* p) noexcept {
  return (reinterpret_cast<std::uintptr_t>(p) % alignof(T)) == 0;
}

template <typename T>
bool is_contiguous_1d_of(const CpuArray& a) noexcept {
  if (a.ndim() != 1 || a.dtype() != nb::dtype<T>()) return false;
  if (a.shape(0) == 0) return true;
  if (!is_aligned_ptr<T>(a.data())) return false;
  return a.shape(0) == 1 || a.stride(0) == 1;
}

template <typename T>
bool is_aligned_2d_of(const CpuArray& a) noexcept {
  if (a.ndim() != 2 || a.dtype() != nb::dtype<T>()) return false;
  if (a.shape(0) == 0 || a.shape(1) == 0) return true;
  return is_aligned_ptr<T>(a.data());
}

void require_integer_dtype(const CpuArray& a, const char* name) {
  const std::uint8_t code = a.dtype().code;
  if (code != static_cast<std::uint8_t>(nb::dlpack::dtype_code::Int) &&
      code != static_cast<std::uint8_t>(nb::dlpack::dtype_code::UInt)) {
    throw nb::type_error((std::string(name) + " must be an integer array").c_str());
  }
}

nb::object as_contig_np(nb::handle obj, const char* dtype_name) {
  nb::module_ np = nb::module_::import_("numpy");
  return np.attr("ascontiguousarray")(obj, nb::arg("dtype") = dtype_name);
}

CpuArray require_cpu_array(nb::handle obj, nb::object& holder, const char* caller) {
  CpuArray arr;
  if (nb::try_cast(obj, arr)) return arr;
  nb::module_ np = nb::module_::import_("numpy");
  holder = np.attr("asarray")(obj);
  if (!nb::try_cast(holder, arr)) {
    throw std::invalid_argument(std::string(caller) + ": expected a CPU array");
  }
  return arr;
}

template <typename Fn>
decltype(auto) with_colmajor_ref(const nb::DRef<const MatrixXd>& B, Fn&& fn) {
  if (B.innerStride() == 1 && (B.cols() <= 1 || B.outerStride() >= B.rows())) {
    Eigen::Map<const MatrixXd, 0, Eigen::OuterStride<>> map(
        B.data(), B.rows(), B.cols(),
        Eigen::OuterStride<>(B.cols() <= 1 ? std::max<Index>(1, B.rows()) : B.outerStride()));
    Eigen::Ref<const MatrixXd> ref(map);
    return fn(ref);
  }
  MatrixXd B_col = B;
  Eigen::Ref<const MatrixXd> ref(B_col);
  return fn(ref);
}

VectorXd parse_1d_f64_vec(nb::handle obj, const char* name) {
  nb::object holder;
  CpuArray arr = require_cpu_array(obj, holder, name);
  if (arr.ndim() != 1) {
    throw std::invalid_argument(std::string(name) + " must be a 1-D array");
  }
  const Index len = static_cast<Index>(arr.shape(0));
  VectorXd out(len);
  if (len == 0) return out;
  if (arr.dtype() == nb::dtype<double>() && is_aligned_ptr<double>(arr.data())) {
    const double* p = static_cast<const double*>(arr.data());
    const std::int64_t st = arr.stride(0);
    for (Index i = 0; i < len; ++i) out(i) = p[i * st];
    return out;
  }
  if (arr.dtype() == nb::dtype<float>() && is_aligned_ptr<float>(arr.data())) {
    const float* p = static_cast<const float*>(arr.data());
    const std::int64_t st = arr.stride(0);
    for (Index i = 0; i < len; ++i) out(i) = static_cast<double>(p[i * st]);
    return out;
  }
  nb::object c_obj = as_contig_np(obj, "float64");
  auto c_arr = nb::cast<nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>>(c_obj);
  std::memcpy(out.data(), c_arr.data(), static_cast<std::size_t>(len) * sizeof(double));
  return out;
}

std::optional<VectorXd> parse_optional_col_mean(nb::handle obj, Index expected_n, const char* caller) {
  if (obj.is_none()) return std::nullopt;
  VectorXd v = parse_1d_f64_vec(obj, "col_mean");
  if (v.size() != expected_n) {
    throw std::invalid_argument(std::string(caller) + ": col_mean length must equal n");
  }
  if (!v.allFinite()) {
    throw std::invalid_argument(std::string(caller) + ": col_mean must be finite");
  }
  return v;
}

MatrixXd parse_optional_matrix_2d(nb::handle obj, const char* name) {
  if (obj.is_none()) return MatrixXd(0, 0);
  nb::ndarray<const double, nb::ndim<2>, nb::device::cpu> arr;
  nb::object c_obj;
  if (!nb::try_cast(obj, arr) || !is_aligned_ptr<double>(arr.data())) {
    c_obj = as_contig_np(obj, "float64");
    if (!nb::try_cast(c_obj, arr)) {
      throw std::invalid_argument(std::string(name) + " must be a 2-D float64 array");
    }
  }
  const Index rows = static_cast<Index>(arr.shape(0));
  const Index cols = static_cast<Index>(arr.shape(1));
  if (rows == 0 || cols == 0) return MatrixXd(rows, cols);
  using Stride = Eigen::Stride<Eigen::Dynamic, Eigen::Dynamic>;
  const Stride stride(static_cast<Index>(arr.stride(1)), static_cast<Index>(arr.stride(0)));
  Eigen::Map<const MatrixXd, 0, Stride> map(arr.data(), rows, cols, stride);
  return MatrixXd(map);
}

// ---------------------------------------------------------------------------
// O27: RAII CPython buffer view (strictly rejects non-contiguous memoryviews)
// ---------------------------------------------------------------------------
struct BufView {
  Py_buffer view_{};
  bool acquired_ = false;
  const std::uint8_t* data = nullptr;
  std::uint8_t* mutable_data = nullptr;
  std::size_t size = 0;

  explicit BufView(nb::handle obj, bool writable = false) {
    const int flags = writable ? (PyBUF_WRITABLE | PyBUF_CONTIG)
                               : (PyBUF_SIMPLE | PyBUF_CONTIG_RO);
    if (PyObject_GetBuffer(obj.ptr(), &view_, flags) != 0) {
      PyErr_Clear();
      throw std::invalid_argument(
          writable ? "expected a writable contiguous 1-D byte buffer (bytearray, mmap, uint8 array)"
                   : "expected a contiguous 1-D byte buffer (bytes, memoryview, mmap, uint8 array)");
    }
    acquired_ = true;
    if (view_.ndim != 1) {
      PyBuffer_Release(&view_);
      acquired_ = false;
      throw std::invalid_argument(
          writable ? "expected a writable contiguous 1-D byte buffer (bytearray, mmap, uint8 array)"
                   : "expected a contiguous 1-D byte buffer (bytes, memoryview, mmap, uint8 array)");
    }
    data = static_cast<const std::uint8_t*>(view_.buf);
    mutable_data = writable ? static_cast<std::uint8_t*>(view_.buf) : nullptr;
    size = static_cast<std::size_t>(view_.len);
  }

  ~BufView() {
    if (acquired_) {
      PyBuffer_Release(&view_);
    }
  }
  BufView(const BufView&) = delete;
  BufView& operator=(const BufView&) = delete;
};

// ---------------------------------------------------------------------------
// O14: Process-wide caches of immutable test matrices constructed OUTSIDE mutex
// with GIL released, then inserted under mutex.
// ---------------------------------------------------------------------------
using HybridPtr = std::shared_ptr<const hsk::HybridSketch>;
using SparseStackPtr = std::shared_ptr<const hsk::SparseStackSketch>;

HybridPtr cached_hybrid_sketch(Index n, Index l, double c_factor, std::uint64_t seed) {
  static std::mutex mu;
  static std::map<std::tuple<Index, Index, std::uint64_t, std::uint64_t>, HybridPtr> cache;
  const auto key = std::make_tuple(n, l, hd::pack_double_u64(c_factor), seed);
  {
    std::lock_guard<std::mutex> guard(mu);
    auto it = cache.find(key);
    if (it != cache.end()) return it->second;
  }
  // Construct outside mutex (caller releases GIL when appropriate).
  HybridPtr sp = std::make_shared<const hsk::HybridSketch>(n, l, c_factor, seed);
  {
    std::lock_guard<std::mutex> guard(mu);
    auto it = cache.find(key);
    if (it != cache.end()) return it->second;
    if (cache.size() >= 16) cache.clear();  // live sketches retain their own shared_ptr
    cache.emplace(key, sp);
  }
  return sp;
}

SparseStackPtr cached_sparse_stack_sketch(Index n, Index l, int zeta, std::uint64_t seed) {
  static std::mutex mu;
  static std::map<std::tuple<Index, Index, int, std::uint64_t>, SparseStackPtr> cache;
  const auto key = std::make_tuple(n, l, zeta, seed);
  {
    std::lock_guard<std::mutex> guard(mu);
    auto it = cache.find(key);
    if (it != cache.end()) return it->second;
  }
  SparseStackPtr sp = std::make_shared<const hsk::SparseStackSketch>(n, l, zeta, seed);
  {
    std::lock_guard<std::mutex> guard(mu);
    auto it = cache.find(key);
    if (it != cache.end()) return it->second;
    if (cache.size() >= 16) cache.clear();
    cache.emplace(key, sp);
  }
  return sp;
}

hsk::SketchFamily parse_sketch_family(const std::string& fam) {
  if (fam == "hybrid") return hsk::SketchFamily::CountSketchSRHT;
  if (fam == "sparsestack") return hsk::SketchFamily::PureSparseStack;
  throw std::invalid_argument("sketch_family must be 'hybrid' or 'sparsestack'");
}

const char* sketch_family_name(hsk::SketchFamily fam) noexcept {
  return (fam == hsk::SketchFamily::PureSparseStack) ? "sparsestack" : "hybrid";
}

// ---------------------------------------------------------------------------
// Sketch : single-pass, turnstile, mergeable low-rank sketch with optional external storage.
// Delegates all heavy math to Wave A's hsk::detail::streaming_* Eigen::Map helpers.
// Emits unified 96-byte HSK2 blobs by default; reads both HSK2 and legacy 88-byte HSK1.
// ---------------------------------------------------------------------------
class Sketch {
 public:
  Sketch(Index m, Index n, Index rank, Index oversample, double core_factor, double c_factor,
         std::uint64_t seed, nb::object yt, nb::object w,
         const std::string& sketch_family = "hybrid", int zeta_omega = 4, int zeta_psi = 4)
      : family_(parse_sketch_family(sketch_family)),
        m_(m),
        n_(n),
        rank_(rank),
        oversample_(oversample),
        core_(core_factor),
        cf_(family_ == hsk::SketchFamily::CountSketchSRHT ? c_factor : 0.0),
        zeta_omega_(family_ == hsk::SketchFamily::PureSparseStack ? zeta_omega : 0),
        zeta_psi_(family_ == hsk::SketchFamily::PureSparseStack ? zeta_psi : 0),
        seed_(seed) {
    hd::Dims d{};
    if (family_ == hsk::SketchFamily::CountSketchSRHT) {
      d = hd::make_dims(m, n, rank, oversample, core_factor, c_factor);
    } else {
      d = hd::make_dims_sparse_stack(m, n, rank, oversample, core_factor, zeta_omega_, zeta_psi_);
    }
    l_ = static_cast<Index>(d.l);
    s_ = static_cast<Index>(d.s);
    (void)hd::blob_bytes_v2(header_v2(0));  // throws std::overflow_error on absurd sizes

    const bool has_yt = !yt.is_none(), has_w = !w.is_none();
    if (has_yt != has_w) throw std::invalid_argument("pass both yt and w, or neither");

    const std::size_t ny = static_cast<std::size_t>(l_) * static_cast<std::size_t>(m_);
    const std::size_t nw = static_cast<std::size_t>(s_) * static_cast<std::size_t>(n_);

    if (has_yt) {
      yt_ = attach(yt, l_, m_, "yt");
      w_ = attach(w, s_, n_, "w");
      const auto a0 = reinterpret_cast<std::uintptr_t>(yt_), a1 = a0 + ny * 8;
      const auto b0 = reinterpret_cast<std::uintptr_t>(w_), b1 = b0 + nw * 8;
      if (a0 < b1 && b0 < a1) throw std::invalid_argument("yt and w must not overlap in memory");
      yt_ref_ = std::move(yt);
      w_ref_ = std::move(w);
      attached_ = true;
    }

    {
      nb::gil_scoped_release release;
      if (family_ == hsk::SketchFamily::CountSketchSRHT) {
        om_ = cached_hybrid_sketch(n_, l_, cf_, seed_);
        psi_ = cached_hybrid_sketch(m_, s_, cf_, seed_ ^ hd::kPsiSeedSalt);
      } else {
        ss_om_ = cached_sparse_stack_sketch(n_, l_, zeta_omega_, seed_);
        ss_psi_ = cached_sparse_stack_sketch(m_, s_, zeta_psi_, seed_ ^ hd::kPsiSeedSalt);
      }
      if (!attached_) {
        own_.assign(ny + nw, 0.0);
        yt_ = own_.data();
        w_ = own_.data() + ny;
      }
    }
  }

  Sketch(const Sketch&) = delete;
  Sketch& operator=(const Sketch&) = delete;

  // ---- parameters ----
  Index m() const { return m_; }
  Index n() const { return n_; }
  Index rank() const { return rank_; }
  Index oversample() const { return oversample_; }
  double core_factor() const { return core_; }
  double c_factor() const { return cf_; }
  std::uint64_t seed() const { return seed_; }
  Index sketch_rank() const { return l_; }
  Index core_size() const { return s_; }
  bool attached() const { return attached_; }
  std::string sketch_family() const { return sketch_family_name(family_); }
  int zeta_omega() const { return zeta_omega_; }
  int zeta_psi() const { return zeta_psi_; }
  std::size_t blob_size() const { return hd::blob_bytes_v2(header_v2(0)); }

  double* yt_ptr() { return yt_; }
  double* w_ptr() { return w_; }

  // ---- updates ----
  void update(Index i, Index j, double v) {
    if (i < 0 || i >= m_ || j < 0 || j >= n_)
      throw std::out_of_range("update: index outside [0,m) x [0,n)");
    if (!std::isfinite(v))
      throw std::invalid_argument("update: value must be finite");
    if (family_ == hsk::SketchFamily::CountSketchSRHT) {
      om_->add_scaled_bucket(om_->locate(j), v, yt_ + i * l_);
      psi_->add_scaled_bucket(psi_->locate(i), v, w_ + j * s_);
    } else {
      ss_om_->add_scaled_row(j, v, yt_ + i * l_);
      ss_psi_->add_scaled_row(i, v, w_ + j * s_);
    }
  }

  template <typename IT, typename ValT>
  void update_coo_impl(const IT* R, const IT* C, const ValT* V, std::size_t cnt, double scale) {
    std::unique_ptr<nb::gil_scoped_release> release;
    if (cnt >= 256) release = std::make_unique<nb::gil_scoped_release>();
    if (family_ == hsk::SketchFamily::CountSketchSRHT) {
      hd::streaming_update_coo<IT, ValT>(*om_, *psi_, yt_map(), w_map(), R, C, V, cnt, scale);
    } else {
      hd::streaming_update_coo<IT, ValT>(*ss_om_, *ss_psi_, yt_map(), w_map(), R, C, V, cnt, scale);
    }
  }

  void update_coo(nb::object rows_obj, nb::object cols_obj, nb::object vals_obj, double scale = 1.0) {
    if (!std::isfinite(scale))
      throw std::invalid_argument("update_coo: scale must be finite");
    nb::object r_h, c_h, v_h;
    CpuArray rows = require_cpu_array(rows_obj, r_h, "update_coo");
    CpuArray cols = require_cpu_array(cols_obj, c_h, "update_coo");
    CpuArray vals = require_cpu_array(vals_obj, v_h, "update_coo");
    if (rows.ndim() != 1 || cols.ndim() != 1 || vals.ndim() != 1 ||
        rows.shape(0) != cols.shape(0) || rows.shape(0) != vals.shape(0))
      throw std::invalid_argument("rows/cols/vals must be 1-D arrays of equal length");
    const std::size_t cnt = vals.shape(0);
    if (cnt > 0) {
      require_integer_dtype(rows, "rows");
      require_integer_dtype(cols, "cols");
    }
    if (cnt == 0) return;

    auto dispatch_vals = [&](const auto* R, const auto* C) {
      using IT = std::remove_cv_t<std::remove_pointer_t<decltype(R)>>;
      if (is_contiguous_1d_of<float>(vals)) {
        update_coo_impl<IT, float>(R, C, static_cast<const float*>(vals.data()), cnt, scale);
      } else if (is_contiguous_1d_of<double>(vals)) {
        update_coo_impl<IT, double>(R, C, static_cast<const double*>(vals.data()), cnt, scale);
      } else {
        nb::object v_cast = as_contig_np(vals_obj, "float64");
        auto va = nb::cast<nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>>(v_cast);
        update_coo_impl<IT, double>(R, C, va.data(), cnt, scale);
      }
    };

    if (is_contiguous_1d_of<std::int32_t>(rows) && is_contiguous_1d_of<std::int32_t>(cols)) {
      dispatch_vals(static_cast<const std::int32_t*>(rows.data()),
                    static_cast<const std::int32_t*>(cols.data()));
    } else if (is_contiguous_1d_of<std::int64_t>(rows) && is_contiguous_1d_of<std::int64_t>(cols)) {
      dispatch_vals(static_cast<const std::int64_t*>(rows.data()),
                    static_cast<const std::int64_t*>(cols.data()));
    } else {
      nb::object rc = as_contig_np(rows_obj, "int64");
      nb::object cc = as_contig_np(cols_obj, "int64");
      auto ra = nb::cast<nb::ndarray<const std::int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>>(rc);
      auto ca = nb::cast<nb::ndarray<const std::int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>>(cc);
      dispatch_vals(ra.data(), ca.data());
    }
  }

  template <typename IT, typename ValT>
  void update_csr_impl(const IT* indptr, const IT* indices, const ValT* data,
                       std::size_t nnz, double scale) {
    std::unique_ptr<nb::gil_scoped_release> release;
    if (nnz >= 256) release = std::make_unique<nb::gil_scoped_release>();
    if (family_ == hsk::SketchFamily::CountSketchSRHT) {
      hd::streaming_update_csr<IT, ValT>(*om_, *psi_, yt_map(), w_map(), indptr, indices, data, nnz, scale);
    } else {
      hd::streaming_update_csr<IT, ValT>(*ss_om_, *ss_psi_, yt_map(), w_map(), indptr, indices, data, nnz, scale);
    }
  }

  void update_csr(nb::object indptr_obj, nb::object indices_obj, nb::object data_obj, double scale = 1.0) {
    if (!std::isfinite(scale))
      throw std::invalid_argument("update_csr: scale must be finite");
    nb::object ip_h, ix_h, d_h;
    CpuArray indptr = require_cpu_array(indptr_obj, ip_h, "update_csr");
    CpuArray indices = require_cpu_array(indices_obj, ix_h, "update_csr");
    CpuArray data = require_cpu_array(data_obj, d_h, "update_csr");
    if (indptr.ndim() != 1 || indices.ndim() != 1 || data.ndim() != 1)
      throw std::invalid_argument("CSR arrays (indptr, indices, data) must be 1-D");
    if (static_cast<Index>(indptr.shape(0)) != m_ + 1)
      throw std::invalid_argument("CSR indptr length must equal m + 1");
    if (indices.shape(0) != data.shape(0))
      throw std::invalid_argument("CSR indices and data must have equal length");
    require_integer_dtype(indptr, "indptr");
    const std::size_t nnz = data.shape(0);
    if (nnz > 0) require_integer_dtype(indices, "indices");

    auto dispatch_data = [&](const auto* ip_ptr, const auto* ix_ptr) {
      using IT = std::remove_cv_t<std::remove_pointer_t<decltype(ip_ptr)>>;
      if (is_contiguous_1d_of<float>(data)) {
        update_csr_impl<IT, float>(ip_ptr, ix_ptr, static_cast<const float*>(data.data()), nnz, scale);
      } else if (is_contiguous_1d_of<double>(data)) {
        update_csr_impl<IT, double>(ip_ptr, ix_ptr, static_cast<const double*>(data.data()), nnz, scale);
      } else {
        nb::object d_cast = as_contig_np(data_obj, "float64");
        auto da = nb::cast<nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>>(d_cast);
        update_csr_impl<IT, double>(ip_ptr, ix_ptr, da.data(), nnz, scale);
      }
    };

    if (is_contiguous_1d_of<std::int32_t>(indptr) && is_contiguous_1d_of<std::int32_t>(indices)) {
      dispatch_data(static_cast<const std::int32_t*>(indptr.data()),
                    static_cast<const std::int32_t*>(indices.data()));
    } else if (is_contiguous_1d_of<std::int64_t>(indptr) && is_contiguous_1d_of<std::int64_t>(indices)) {
      dispatch_data(static_cast<const std::int64_t*>(indptr.data()),
                    static_cast<const std::int64_t*>(indices.data()));
    } else {
      nb::object ipc = as_contig_np(indptr_obj, "int64");
      nb::object ixc = as_contig_np(indices_obj, "int64");
      auto ipa = nb::cast<nb::ndarray<const std::int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>>(ipc);
      auto ixa = nb::cast<nb::ndarray<const std::int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>>(ixc);
      dispatch_data(ipa.data(), ixa.data());
    }
  }

  template <typename Scalar>
  void update_dense_strided_impl(const Scalar* data, Index bm, Index bn,
                                 Index row_stride, Index col_stride,
                                 Index row_offset, Index col_offset, double scale) {
    std::unique_ptr<nb::gil_scoped_release> release;
    if (static_cast<std::size_t>(bm) * static_cast<std::size_t>(bn) >= 4096) {
      release = std::make_unique<nb::gil_scoped_release>();
    }
    if (family_ == hsk::SketchFamily::CountSketchSRHT) {
      hd::streaming_update_dense_strided<Scalar>(
          *om_, *psi_, yt_map(), w_map(), data, bm, bn,
          row_stride, col_stride, row_offset, col_offset, scale);
    } else {
      hd::streaming_update_dense_strided<Scalar>(
          *ss_om_, *ss_psi_, yt_map(), w_map(), data, bm, bn,
          row_stride, col_stride, row_offset, col_offset, scale);
    }
  }

  void update_dense_block(nb::object D_obj, Index row_offset = 0, Index col_offset = 0, double scale = 1.0) {
    nb::object d_h;
    CpuArray D = require_cpu_array(D_obj, d_h, "update_dense_block");
    if (D.ndim() != 2)
      throw std::invalid_argument("update_dense_block: expected a 2-D array");
    if (!std::isfinite(scale))
      throw std::invalid_argument("update_dense_block: scale must be finite");
    const Index bm = static_cast<Index>(D.shape(0));
    const Index bn = static_cast<Index>(D.shape(1));
    if (bm < 0 || bn < 0)
      throw std::invalid_argument("update_dense_block: block dimensions must be >= 0");
    if (bm > m_ || bn > n_)
      throw std::out_of_range("update_dense_block: block dimensions exceed sketch shape");
    if (row_offset < 0 || col_offset < 0 || row_offset > m_ - bm || col_offset > n_ - bn)
      throw std::out_of_range("update_dense_block: block offset outside sketch bounds");
    if (bm == 0 || bn == 0) return;

    if (is_aligned_2d_of<float>(D)) {
      update_dense_strided_impl<float>(
          static_cast<const float*>(D.data()), bm, bn,
          static_cast<Index>(D.stride(0)), static_cast<Index>(D.stride(1)),
          row_offset, col_offset, scale);
    } else if (is_aligned_2d_of<double>(D)) {
      update_dense_strided_impl<double>(
          static_cast<const double*>(D.data()), bm, bn,
          static_cast<Index>(D.stride(0)), static_cast<Index>(D.stride(1)),
          row_offset, col_offset, scale);
    } else {
      nb::object cast_obj = as_contig_np(D_obj, "float64");
      auto ca = nb::cast<nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu>>(cast_obj);
      update_dense_strided_impl<double>(ca.data(), bm, bn, bn, 1, row_offset, col_offset, scale);
    }
  }

  void update_dense(nb::object D_obj, double scale = 1.0) {
    if (!std::isfinite(scale))
      throw std::invalid_argument("update_dense: scale must be finite");
    nb::object d_h;
    CpuArray D = require_cpu_array(D_obj, d_h, "update_dense");
    if (D.ndim() != 2 || static_cast<Index>(D.shape(0)) != m_ || static_cast<Index>(D.shape(1)) != n_)
      throw std::invalid_argument("update_dense: shape mismatch");
    update_dense_block(D_obj, 0, 0, scale);
  }

  void clear() {
    nb::gil_scoped_release release;
    yt_map().setZero();
    w_map().setZero();
  }

  void set_state(nb::DRef<const MatrixXd> yt, nb::DRef<const MatrixXd> w) {
    if (yt.rows() != l_ || yt.cols() != m_)
      throw std::invalid_argument("set_state: yt must be " + std::to_string(l_) + " x " + std::to_string(m_));
    if (w.rows() != s_ || w.cols() != n_)
      throw std::invalid_argument("set_state: w must be " + std::to_string(s_) + " x " + std::to_string(n_));
    nb::gil_scoped_release release;
    if (!yt.allFinite() || !w.allFinite())
      throw std::invalid_argument("set_state: non-finite values");
    yt_map() = yt;
    w_map() = w;
  }

  // ---- merging ----
  void merge(const Sketch& o) {
    if (const char* bad = hd::first_param_mismatch(header_v2(0), o.header_v2(0)))
      throw std::invalid_argument(std::string("incompatible sketches: parameter '") + bad + "' differs");
    nb::gil_scoped_release release;
    hd::streaming_merge(yt_map(), w_map(), o.yt_c(), o.w_c());
  }

  // Adds a serialized HSK1 or HSK2 sketch straight from bytes. Atomic: checksum & params verified first.
  void merge_from_buffer(nb::object b) {
    BufView v(b);
    nb::gil_scoped_release release;
    (void)hd::streaming_merge_from_buffer(header_v2(0), yt_map(), w_map(), v.data, v.size);
  }

  // ---- serialization (unified 96-byte HSK2 default writer) ----
  nb::bytes serialize() const {
    const std::size_t need = blob_size();
    PyObject* o = PyBytes_FromStringAndSize(nullptr, static_cast<Py_ssize_t>(need));
    if (o == nullptr) throw nb::python_error();
    nb::bytes out = nb::steal<nb::bytes>(o);
    std::uint8_t* dst = reinterpret_cast<std::uint8_t*>(PyBytes_AS_STRING(o));
    {
      nb::gil_scoped_release release;
      hd::streaming_serialize_v2(header_v2(0), yt_c(), w_c(), dst, need);
    }
    return out;
  }

  std::size_t serialize_into(nb::object b) const {
    BufView v(b, /*writable=*/true);
    const std::size_t need = blob_size();
    if (v.size < need) {
      throw std::length_error("serialize_into: buffer too small (need " + std::to_string(need) + " bytes)");
    }
    nb::gil_scoped_release release;
    return hd::streaming_serialize_v2(header_v2(0), yt_c(), w_c(), v.mutable_data, v.size);
  }

  // Replaces this sketch's state with the blob's (HSK1 or HSK2). Atomic: checksum verified first.
  void load_from_buffer(nb::object b) {
    BufView v(b);
    nb::gil_scoped_release release;
    const hd::BlobHeaderV2 h = hd::read_header_any(v.data, v.size);
    if (const char* bad = hd::first_param_mismatch(header_v2(0), h))
      throw std::invalid_argument(std::string("incompatible sketches: parameter '") + bad + "' differs");
    const std::size_t hdr_bytes = h.header_bytes();
    if (hd::checksum_bytes(v.data + hdr_bytes, hd::payload_doubles(h)) != h.checksum)
      throw std::runtime_error("hsk blob: corrupt (checksum mismatch)");
    if (!hd::finite_from_bytes(v.data + hdr_bytes, hd::payload_doubles(h)))
      throw std::invalid_argument("hsk blob: sketch state is not finite");
    const std::size_t ny = static_cast<std::size_t>(l_) * static_cast<std::size_t>(m_);
    const std::size_t nw = static_cast<std::size_t>(s_) * static_cast<std::size_t>(n_);
    std::memcpy(yt_, v.data + hdr_bytes, ny * 8);
    std::memcpy(w_, v.data + hdr_bytes + ny * 8, nw * 8);
  }

  static std::unique_ptr<Sketch> from_buffer(nb::object b) {
    BufView v(b);
    hd::BlobHeaderV2 h;
    {
      nb::gil_scoped_release release;
      h = hd::read_header_any(v.data, v.size);
    }
    const std::string fam = sketch_family_name(h.family);
    const double cf = (h.family == hsk::SketchFamily::CountSketchSRHT) ? h.c_factor : 8.0;
    const int zo = (h.family == hsk::SketchFamily::PureSparseStack) ? h.zeta_omega : 4;
    const int zp = (h.family == hsk::SketchFamily::PureSparseStack) ? h.zeta_psi : 4;
    auto sk = std::make_unique<Sketch>(
        static_cast<Index>(h.m), static_cast<Index>(h.n),
        static_cast<Index>(h.rank), static_cast<Index>(h.oversample),
        h.core_factor, cf, h.seed, nb::none(), nb::none(), fam, zo, zp);
    {
      nb::gil_scoped_release release;
      const std::size_t hdr_bytes = h.header_bytes();
      const std::size_t ny = static_cast<std::size_t>(sk->l_) * static_cast<std::size_t>(sk->m_);
      const std::size_t nw = static_cast<std::size_t>(sk->s_) * static_cast<std::size_t>(sk->n_);
      hd::Checksum cs;
      hd::copy_from_bytes_and_checksum(sk->yt_, v.data + hdr_bytes, ny, cs);
      hd::copy_from_bytes_and_checksum(sk->w_, v.data + hdr_bytes + ny * 8, nw, cs);
      if (cs.digest() != h.checksum)
        throw std::runtime_error("hsk blob: corrupt (checksum mismatch)");
      if (!sk->yt_c().allFinite() || !sk->w_c().allFinite())
        throw std::invalid_argument("hsk blob: sketch state is not finite");
    }
    return sk;
  }

  static nb::dict inspect(nb::object b) {
    BufView v(b);
    const hd::BlobHeaderV2 h = hd::read_header_any(v.data, v.size);
    nb::dict d;
    d["version"] = h.format_version;
    d["sketch_family"] = sketch_family_name(h.family);
    d["m"] = h.m;
    d["n"] = h.n;
    d["rank"] = h.rank;
    d["oversample"] = h.oversample;
    d["l"] = h.l;
    d["s"] = h.s;
    d["core_factor"] = h.core_factor;
    d["c_factor"] = h.c_factor;
    d["zeta_omega"] = h.zeta_omega;
    d["zeta_psi"] = h.zeta_psi;
    d["seed"] = h.seed;
    d["checksum"] = h.checksum;
    return d;
  }

  // ---- factorization ----
  SvdResult finalize(Index k, double rcond = -1.0, hsk::SketchDiagnostics* diag = nullptr) const {
    if (family_ == hsk::SketchFamily::CountSketchSRHT) {
      return hd::streaming_finalize(*psi_, yt_c(), w_c(), rank_, k, rcond, diag);
    }
    return hd::streaming_finalize(*ss_psi_, yt_c(), w_c(), rank_, k, rcond, diag);
  }

 private:
  Eigen::Map<MatrixXd> yt_map() { return Eigen::Map<MatrixXd>(yt_, l_, m_); }
  Eigen::Map<MatrixXd> w_map() { return Eigen::Map<MatrixXd>(w_, s_, n_); }
  Eigen::Map<const MatrixXd> yt_c() const { return Eigen::Map<const MatrixXd>(yt_, l_, m_); }
  Eigen::Map<const MatrixXd> w_c() const { return Eigen::Map<const MatrixXd>(w_, s_, n_); }

  hd::BlobHeaderV2 header_v2(std::uint64_t checksum) const {
    hd::BlobHeaderV2 h;
    h.format_version = hd::kFormatVersionV2;
    h.m = m_;
    h.n = n_;
    h.rank = rank_;
    h.oversample = oversample_;
    h.l = l_;
    h.s = s_;
    h.core_factor = core_;
    h.c_factor = cf_;
    h.zeta_omega = zeta_omega_;
    h.zeta_psi = zeta_psi_;
    h.sketch_param = (family_ == hsk::SketchFamily::CountSketchSRHT)
                         ? hd::pack_double_u64(cf_)
                         : hd::pack_sparse_stack_param(zeta_omega_, zeta_psi_);
    h.seed = seed_;
    h.flags = static_cast<std::uint64_t>(static_cast<std::uint8_t>(family_)) & 0x3ULL;
    h.family = family_;
    h.checksum = checksum;
    return h;
  }

  static double* attach(const nb::object& obj, Index rows, Index cols, const char* name) {
    const std::string nm(name);
    const std::string want = "(" + std::to_string(rows) + ", " + std::to_string(cols) + ")";
    nb::ndarray<nb::ro, nb::numpy> arr;
    if (!nb::try_cast(obj, arr) || arr.dtype() != nb::dtype<double>()) {
      throw std::invalid_argument(nm + " must be a float64 numpy array");
    }
    if (arr.ndim() != 2 || static_cast<Index>(arr.shape(0)) != rows ||
        static_cast<Index>(arr.shape(1)) != cols) {
      throw std::invalid_argument(nm + " must have shape " + want);
    }
    nb::object flags = obj.attr("flags");
    if (!nb::cast<bool>(flags.attr("f_contiguous"))) {
      throw std::invalid_argument(
          nm + " must be Fortran-ordered, e.g. np.memmap(..., shape=" + want + ", order='F')");
    }
    if (!nb::cast<bool>(flags.attr("writeable"))) {
      throw std::invalid_argument(nm + " must be writeable (use mode 'r+' or 'w+')");
    }
    nb::ndarray<nb::numpy, double, nb::ndim<2>> warr;
    if (!nb::try_cast(obj, warr)) {
      throw std::invalid_argument(nm + " must be a writeable float64 numpy array");
    }
    double* p = warr.data();
    if (!is_aligned_ptr<double>(p)) {
      throw std::invalid_argument(nm + " must be 8-byte aligned");
    }
    return p;
  }

  hsk::SketchFamily family_ = hsk::SketchFamily::CountSketchSRHT;
  Index m_, n_, rank_, oversample_;
  double core_, cf_;
  int zeta_omega_ = 0, zeta_psi_ = 0;
  std::uint64_t seed_;
  Index l_ = 0, s_ = 0;
  HybridPtr om_, psi_;
  SparseStackPtr ss_om_, ss_psi_;
  std::vector<double> own_;
  nb::object yt_ref_, w_ref_;
  double* yt_ = nullptr;
  double* w_ = nullptr;
  bool attached_ = false;
};

// ---------------------------------------------------------------------------
// Generic CSR & Dense zero-copy dispatch helpers
// ---------------------------------------------------------------------------
template <typename Fn>
decltype(auto) dispatch_csr(Index m, Index n, nb::handle indptr_obj, nb::handle indices_obj,
                            nb::handle data_obj, const char* caller, Fn&& fn) {
  nb::object ip_h, ix_h, d_h;
  CpuArray indptr = require_cpu_array(indptr_obj, ip_h, caller);
  CpuArray indices = require_cpu_array(indices_obj, ix_h, caller);
  CpuArray data = require_cpu_array(data_obj, d_h, caller);
  if (indptr.ndim() != 1 || indices.ndim() != 1 || data.ndim() != 1)
    throw std::invalid_argument(std::string(caller) + ": CSR arrays (indptr, indices, data) must be 1-D");
  if (static_cast<Index>(indptr.shape(0)) != m + 1)
    throw std::invalid_argument(std::string(caller) + ": indptr length must equal m + 1");
  if (indices.shape(0) != data.shape(0))
    throw std::invalid_argument(std::string(caller) + ": indices and data must have equal length");
  require_integer_dtype(indptr, "indptr");
  const std::size_t nnz = data.shape(0);
  if (nnz > 0) require_integer_dtype(indices, "indices");

  auto dispatch_data = [&](const auto* ip_ptr, const auto* ix_ptr) {
    using IT = std::remove_cv_t<std::remove_pointer_t<decltype(ip_ptr)>>;
    if (is_contiguous_1d_of<float>(data)) {
      return fn(ip_ptr, ix_ptr, static_cast<const float*>(data.data()), nnz);
    } else if (is_contiguous_1d_of<double>(data)) {
      return fn(ip_ptr, ix_ptr, static_cast<const double*>(data.data()), nnz);
    } else {
      nb::object d_cast = as_contig_np(data_obj, "float64");
      auto da = nb::cast<nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>>(d_cast);
      return fn(ip_ptr, ix_ptr, da.data(), nnz);
    }
  };

  if (is_contiguous_1d_of<std::int32_t>(indptr) && is_contiguous_1d_of<std::int32_t>(indices)) {
    return dispatch_data(static_cast<const std::int32_t*>(indptr.data()),
                         static_cast<const std::int32_t*>(indices.data()));
  } else if (is_contiguous_1d_of<std::int64_t>(indptr) && is_contiguous_1d_of<std::int64_t>(indices)) {
    return dispatch_data(static_cast<const std::int64_t*>(indptr.data()),
                         static_cast<const std::int64_t*>(indices.data()));
  } else {
    nb::object ipc = as_contig_np(indptr_obj, "int64");
    nb::object ixc = as_contig_np(indices_obj, "int64");
    auto ipa = nb::cast<nb::ndarray<const std::int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>>(ipc);
    auto ixa = nb::cast<nb::ndarray<const std::int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>>(ixc);
    return dispatch_data(ipa.data(), ixa.data());
  }
}

template <typename Fn>
decltype(auto) dispatch_dense_2d(nb::handle A_obj, const char* caller, Fn&& fn) {
  nb::object a_h;
  CpuArray A = require_cpu_array(A_obj, a_h, caller);
  if (A.ndim() != 2) throw std::invalid_argument(std::string(caller) + ": expected a 2-D array");
  const Index m = static_cast<Index>(A.shape(0));
  const Index n = static_cast<Index>(A.shape(1));
  if (is_aligned_2d_of<float>(A)) {
    return fn(static_cast<const float*>(A.data()), m, n,
              static_cast<Index>(A.stride(0)), static_cast<Index>(A.stride(1)));
  } else if (is_aligned_2d_of<double>(A)) {
    return fn(static_cast<const double*>(A.data()), m, n,
              static_cast<Index>(A.stride(0)), static_cast<Index>(A.stride(1)));
  } else {
    nb::object cast_obj = as_contig_np(A_obj, "float64");
    auto ca = nb::cast<nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu>>(cast_obj);
    return fn(ca.data(), m, n, n, 1);
  }
}

// Centered HMT residual norm estimate (for block_krylov_* when col_mean != nullptr).
template <class MatView>
double centered_residual_norm_estimate(const MatView& view, const MatrixXd& basis, bool compute_u,
                                       const VectorXd* col_mean, std::uint64_t seed) {
  constexpr int r = 10;
  if (col_mean == nullptr) {
    return compute_u ? hsk::residual_norm_estimate(view, basis, r, seed)
                     : hsk::residual_norm_estimate_right(view, basis, r, seed);
  }
  const Index m = view.rows(), n = view.cols();
  if (m == 0 || n == 0) return 0.0;
  MatrixXd G(n, r);
  hd::fill_gaussian_splitmix64(G.data(), static_cast<std::size_t>(G.size()),
                               hd::mix_seed(seed, hd::kCertificateSalt));
  if (!compute_u && basis.cols() > 0) {
    G.noalias() -= basis * (basis.transpose() * G);
  }
  MatrixXd AG(m, r);
  constexpr Index kTile = 256;
  for (Index r0 = 0; r0 < m; r0 += kTile) {
    const Index mr = std::min<Index>(kTile, m - r0);
    AG.middleRows(r0, mr) = hd::op_row_block_matmul(view, r0, mr, G, col_mean);
  }
  if (compute_u && basis.cols() > 0) {
    AG.noalias() -= basis * (basis.transpose() * AG);
  }
  constexpr double kSqrt2OverPi = 0.7978845608028654;
  return 10.0 * kSqrt2OverPi * AG.colwise().stableNorm().maxCoeff();
}

// ---------------------------------------------------------------------------
// Two-pass randomized SVD & Block Krylov / Subspace SVD bindings
// ---------------------------------------------------------------------------
hsk::RsvdOptions make_opts(Index rank, Index oversample, int q, double cf, std::uint64_t seed) {
  hsk::RsvdOptions o;
  o.rank = rank;
  o.oversample = oversample;
  o.power_iters = q;
  o.c_factor = cf;
  o.seed = seed;
  return o;
}

hsk::SolverMethod parse_solver_method(const std::string& m) {
  if (m == "krylov") return hsk::SolverMethod::Krylov;
  if (m == "subspace") return hsk::SolverMethod::Subspace;
  throw std::invalid_argument("method must be 'krylov' or 'subspace'");
}

hsk::TestMatrixKind parse_test_matrix(const std::string& tm) {
  if (tm == "gaussian") return hsk::TestMatrixKind::Gaussian;
  if (tm == "rademacher") return hsk::TestMatrixKind::Rademacher;
  if (tm == "hsk") return hsk::TestMatrixKind::HybridSketch;
  throw std::invalid_argument("test_matrix must be 'gaussian', 'rademacher', or 'hsk'");
}

hsk::BlockKrylovOptions make_krylov_opts(Index rank, Index oversample, int power_iters,
                                         const std::string& method, const std::string& test_matrix,
                                         double c_factor, std::uint64_t seed, bool compute_u) {
  hsk::BlockKrylovOptions o;
  o.rank = rank;
  o.oversample = oversample;
  o.power_iters = power_iters;
  o.method = parse_solver_method(method);
  o.test_matrix = parse_test_matrix(test_matrix);
  o.c_factor = c_factor;
  o.seed = seed;
  o.compute_u = compute_u;
  return o;
}

// How block_krylov_* starts: from scratch, from a sketch's V (seed_v), or from a caller's V_init.
struct KrylovStart {
  hsk::BlockKrylovOptions opts;
  MatrixXd seed_V;
  bool has_seed = false;
  std::uint64_t certificate_seed = 0;
};

KrylovStart make_krylov_start(const hsk::BlockKrylovOptions& opts, nb::handle seed_v_obj,
                              nb::handle v_init_obj, Index m, Index n) {
  KrylovStart start{opts, MatrixXd(), !seed_v_obj.is_none(), opts.seed};
  if (start.has_seed && !v_init_obj.is_none())
    throw std::invalid_argument("rsvd_certified: pass either init_sketch or V_init, not both");
  if (start.has_seed) {
    start.seed_V = parse_optional_matrix_2d(seed_v_obj, "init_sketch");
    if (!start.seed_V.allFinite())
      throw std::invalid_argument("rsvd_certified: non-finite values in init_sketch");
  } else if (!v_init_obj.is_none()) {
    hsk::WarmStart warm = hsk::warm_start(parse_optional_matrix_2d(v_init_obj, "V_init"), opts, m, n);
    start.opts = warm.opts;
    start.seed_V = std::move(warm.V);
    start.has_seed = start.seed_V.cols() > 0;
    start.certificate_seed = warm.certificate_seed;
  }
  return start;
}

nb::tuple rsvd_coo_dispatch(Index m, Index n, nb::object r_obj, nb::object c_obj, nb::object v_obj,
                            Index rank, Index oversample, int power_iters, double c_factor,
                            std::uint64_t seed) {
  nb::object rc = as_contig_np(r_obj, "int64");
  nb::object cc = as_contig_np(c_obj, "int64");
  nb::object vc = as_contig_np(v_obj, "float64");
  auto ra = nb::cast<nb::ndarray<const std::int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>>(rc);
  auto ca = nb::cast<nb::ndarray<const std::int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>>(cc);
  auto va = nb::cast<nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>>(vc);
  if (ra.shape(0) != ca.shape(0) || ra.shape(0) != va.shape(0))
    throw std::invalid_argument("rows/cols/vals must be 1-D arrays of equal length");
  const std::size_t nnz = va.shape(0);
  SvdResult res;
  double cert = 0.0;
  {
    nb::gil_scoped_release release;
    std::vector<Eigen::Triplet<double>> trips;
    trips.reserve(nnz);
    const std::int64_t* rp = ra.data();
    const std::int64_t* cp = ca.data();
    const double* vp = va.data();
    for (std::size_t k = 0; k < nnz; ++k) {
      if (rp[k] < 0 || rp[k] >= m || cp[k] < 0 || cp[k] >= n)
        throw std::out_of_range("COO index outside matrix shape");
      if (!std::isfinite(vp[k])) throw std::invalid_argument("rsvd_coo: non-finite values");
      trips.emplace_back(static_cast<int>(rp[k]), static_cast<int>(cp[k]), vp[k]);
    }
    SpMat A(m, n);
    A.setFromTriplets(trips.begin(), trips.end());
    res = hsk::rsvd(A, make_opts(rank, oversample, power_iters, c_factor, seed));
    cert = hsk::residual_norm_estimate(A, res.U, 10, seed);
  }
  return nb::make_tuple(std::move(res.U), std::move(res.S), std::move(res.V), cert);
}

nb::tuple rsvd_csr_dispatch(Index m, Index n, nb::object indptr, nb::object indices, nb::object data,
                            Index rank, Index oversample, int power_iters, double c_factor,
                            std::uint64_t seed) {
  if (m < 1 || n < 1) throw std::invalid_argument("rsvd_csr: m and n must be >= 1");
  return dispatch_csr(m, n, indptr, indices, data, "rsvd_csr",
                      [&](const auto* ip_ptr, const auto* ix_ptr, const auto* data_ptr, std::size_t nnz) {
                        using IT = std::remove_cv_t<std::remove_pointer_t<decltype(ip_ptr)>>;
                        using ValT = std::remove_cv_t<std::remove_pointer_t<decltype(data_ptr)>>;
                        hsk::CsrMatView<IT, ValT> view{m, n, ip_ptr, ix_ptr, data_ptr, nnz};
                        SvdResult res;
                        double cert = 0.0;
                        {
                          nb::gil_scoped_release release;
                          view.validate();
                          res = hsk::rsvd(view, make_opts(rank, oversample, power_iters, c_factor, seed));
                          cert = hsk::residual_norm_estimate(view, res.U, 10, seed);
                        }
                        return nb::make_tuple(std::move(res.U), std::move(res.S), std::move(res.V), cert);
                      });
}

nb::tuple rsvd_dense_dispatch(nb::object A, Index rank, Index oversample, int power_iters,
                              double c_factor, std::uint64_t seed) {
  return dispatch_dense_2d(A, "rsvd_dense",
                           [&](const auto* ptr, Index m, Index n, Index rs, Index cs) {
                             if (m < 1 || n < 1) throw std::invalid_argument("rsvd_dense: m and n must be >= 1");
                             using Scalar = std::remove_cv_t<std::remove_pointer_t<decltype(ptr)>>;
                             hsk::StridedDenseView<Scalar> view{ptr, m, n, rs, cs};
                             SvdResult res;
                             double cert = 0.0;
                             {
                               nb::gil_scoped_release release;
                               view.validate_finite();
                               res = hsk::rsvd(view, make_opts(rank, oversample, power_iters, c_factor, seed));
                               cert = hsk::residual_norm_estimate(view, res.U, 10, seed);
                             }
                             return nb::make_tuple(std::move(res.U), std::move(res.S), std::move(res.V), cert);
                           });
}

nb::tuple block_krylov_csr_dispatch(Index m, Index n, nb::object indptr, nb::object indices,
                                    nb::object data, Index rank, Index oversample, int power_iters,
                                    const std::string& method, const std::string& test_matrix,
                                    double c_factor, std::uint64_t seed, bool compute_u,
                                    nb::object seed_v_obj, nb::object col_mean_obj,
                                    nb::object v_init_obj) {
  if (m < 1 || n < 1) throw std::invalid_argument("rsvd_certified: m and n must be >= 1");
  const KrylovStart start = make_krylov_start(
      make_krylov_opts(rank, oversample, power_iters, method, test_matrix, c_factor, seed, compute_u),
      seed_v_obj, v_init_obj, m, n);
  const std::optional<VectorXd> col_mean = parse_optional_col_mean(col_mean_obj, n, "rsvd_certified");

  return dispatch_csr(m, n, indptr, indices, data, "rsvd_certified",
                      [&](const auto* ip_ptr, const auto* ix_ptr, const auto* data_ptr, std::size_t nnz) {
                        using IT = std::remove_cv_t<std::remove_pointer_t<decltype(ip_ptr)>>;
                        using ValT = std::remove_cv_t<std::remove_pointer_t<decltype(data_ptr)>>;
                        hsk::CsrMatView<IT, ValT> view{m, n, ip_ptr, ix_ptr, data_ptr, nnz};
                        SvdResult res;
                        double cert = 0.0;
                        {
                          nb::gil_scoped_release release;
                          view.validate();
                          Eigen::Ref<const MatrixXd> seed_ref(start.seed_V);
                          const VectorXd* cm_ptr = col_mean ? &*col_mean : nullptr;
                          res = hsk::block_krylov_svd(view, start.opts, start.has_seed ? &seed_ref : nullptr, cm_ptr);
                          cert = centered_residual_norm_estimate(
                              view, compute_u ? res.U : res.V, compute_u, cm_ptr, start.certificate_seed);
                        }
                        nb::object u_out = compute_u ? nb::cast(std::move(res.U)) : nb::object(nb::none());
                        return nb::make_tuple(std::move(u_out), std::move(res.S), std::move(res.V), cert);
                      });
}

nb::tuple block_krylov_dense_dispatch(nb::object A, Index rank, Index oversample, int power_iters,
                                      const std::string& method, const std::string& test_matrix,
                                      double c_factor, std::uint64_t seed, bool compute_u,
                                      nb::object seed_v_obj, nb::object col_mean_obj,
                                      nb::object v_init_obj) {
  const hsk::BlockKrylovOptions opts = make_krylov_opts(
      rank, oversample, power_iters, method, test_matrix, c_factor, seed, compute_u);

  return dispatch_dense_2d(A, "rsvd_certified",
                           [&](const auto* ptr, Index m, Index n, Index rs, Index cs) {
                             if (m < 1 || n < 1)
                               throw std::invalid_argument("rsvd_certified: m and n must be >= 1");
                             const std::optional<VectorXd> col_mean =
                                 parse_optional_col_mean(col_mean_obj, n, "rsvd_certified");
                             const KrylovStart start = make_krylov_start(opts, seed_v_obj, v_init_obj, m, n);
                             using Scalar = std::remove_cv_t<std::remove_pointer_t<decltype(ptr)>>;
                             hsk::StridedDenseView<Scalar> view{ptr, m, n, rs, cs};
                             SvdResult res;
                             double cert = 0.0;
                             {
                               nb::gil_scoped_release release;
                               view.validate_finite();
                               const Index min_mn = std::min(m, n);
                               if (rank < 1) throw std::invalid_argument("rsvd_certified: rank must be >= 1");
                               if (oversample < 0)
                                 throw std::invalid_argument("rsvd_certified: oversample must be >= 0");
                               const VectorXd* cm_ptr = col_mean ? &*col_mean : nullptr;
                               if (rank + oversample >= min_mn) {
                                 MatrixXd A_f64(m, n);
                                 const double* mu = (cm_ptr != nullptr) ? cm_ptr->data() : nullptr;
                                 if (cs == 1) {
                                   for (Index r = 0; r < m; ++r) {
                                     const Scalar* srow = ptr + r * rs;
                                     if (mu != nullptr) {
                                       for (Index c = 0; c < n; ++c)
                                         A_f64(r, c) = static_cast<double>(srow[c]) - mu[c];
                                     } else {
                                       for (Index c = 0; c < n; ++c)
                                         A_f64(r, c) = static_cast<double>(srow[c]);
                                     }
                                   }
                                 } else {
                                   for (Index c = 0; c < n; ++c) {
                                     const double mc = (mu != nullptr) ? mu[c] : 0.0;
                                     for (Index r = 0; r < m; ++r)
                                       A_f64(r, c) = static_cast<double>(ptr[r * rs + c * cs]) - mc;
                                   }
                                 }
                                 const unsigned int flags =
                                     compute_u ? (Eigen::ComputeThinU | Eigen::ComputeThinV)
                                               : Eigen::ComputeThinV;
                                 Eigen::BDCSVD<MatrixXd> svd_full(A_f64, flags);
                                 const auto& s_full = svd_full.singularValues();
                                 const Index k = std::min<Index>(rank, min_mn);
                                 res.S = s_full.head(k);
                                 res.V = svd_full.matrixV().leftCols(k);
                                 if (compute_u) res.U = svd_full.matrixU().leftCols(k);
                                 cert = (k < s_full.size()) ? static_cast<double>(s_full(k)) : 0.0;
                               } else {
                                 Eigen::Ref<const MatrixXd> seed_ref(start.seed_V);
                                 res = hsk::block_krylov_svd(view, start.opts, start.has_seed ? &seed_ref : nullptr, cm_ptr);
                                 cert = centered_residual_norm_estimate(
                                     view, compute_u ? res.U : res.V, compute_u, cm_ptr, start.certificate_seed);
                               }
                             }
                             nb::object u_out = compute_u ? nb::cast(std::move(res.U)) : nb::object(nb::none());
                             return nb::make_tuple(std::move(u_out), std::move(res.S), std::move(res.V), cert);
                           });
}

double csr_fused_ata_dispatch(Index m_rows, Index n_cols, nb::object indptr, nb::object indices,
                              nb::object data, nb::DRef<const MatrixXd> Q,
                              nb::DRef<MatrixXd> Z_accum, bool compute_frob,
                              nb::object col_mean_obj) {
  if (m_rows < 0 || n_cols < 0) throw std::invalid_argument("csr_fused_ata: negative dimensions");
  if (Q.rows() != n_cols || Z_accum.rows() != n_cols || Q.cols() != Z_accum.cols())
    throw std::invalid_argument("csr_fused_ata: Q / Z_accum shape mismatch");
  const std::optional<VectorXd> col_mean = parse_optional_col_mean(col_mean_obj, n_cols, "csr_fused_ata");
  const Index l = Q.cols();

  return dispatch_csr(m_rows, n_cols, indptr, indices, data, "csr_fused_ata",
                      [&](const auto* ip_ptr, const auto* ix_ptr, const auto* data_ptr, std::size_t nnz) -> double {
                        using IT = std::remove_cv_t<std::remove_pointer_t<decltype(ip_ptr)>>;
                        using ValT = std::remove_cv_t<std::remove_pointer_t<decltype(data_ptr)>>;
                        double frob = 0.0;
                        const VectorXd* cm_ptr = col_mean ? &*col_mean : nullptr;
                        nb::gil_scoped_release release;
                        if (Z_accum.innerStride() == 1 && (l <= 1 || Z_accum.outerStride() == n_cols) &&
                            Q.innerStride() == 1 && (l <= 1 || Q.outerStride() == n_cols)) {
                          hsk::csr_fused_ata<IT, ValT>(m_rows, n_cols, ip_ptr, ix_ptr, data_ptr, nnz,
                                                       Q.data(), l, Z_accum.data(),
                                                       compute_frob ? &frob : nullptr, cm_ptr);
                        } else {
                          MatrixXd Q_col = Q;
                          MatrixXd Z_col = MatrixXd::Zero(n_cols, l);
                          hsk::csr_fused_ata<IT, ValT>(m_rows, n_cols, ip_ptr, ix_ptr, data_ptr, nnz,
                                                       Q_col.data(), l, Z_col.data(),
                                                       compute_frob ? &frob : nullptr, cm_ptr);
                          Z_accum += Z_col;
                        }
                        return frob;
                      });
}

double dense_fused_ata_dispatch(nb::object A_tile, nb::DRef<const MatrixXd> Q,
                                nb::DRef<MatrixXd> Z_accum, bool compute_frob,
                                nb::object col_mean_obj) {
  return dispatch_dense_2d(A_tile, "dense_fused_ata",
                           [&](const auto* ptr, Index mr, Index n_cols, Index rs, Index cs) -> double {
                             if (Q.rows() != n_cols || Z_accum.rows() != n_cols || Q.cols() != Z_accum.cols())
                               throw std::invalid_argument("dense_fused_ata: Q / Z_accum shape mismatch");
                             const std::optional<VectorXd> col_mean =
                                 parse_optional_col_mean(col_mean_obj, n_cols, "dense_fused_ata");
                             const Index l = Q.cols();
                             using Scalar = std::remove_cv_t<std::remove_pointer_t<decltype(ptr)>>;
                             double frob = 0.0;
                             const VectorXd* cm_ptr = col_mean ? &*col_mean : nullptr;
                             nb::gil_scoped_release release;
                             if (Z_accum.innerStride() == 1 && (l <= 1 || Z_accum.outerStride() == n_cols) &&
                                 Q.innerStride() == 1 && (l <= 1 || Q.outerStride() == n_cols)) {
                               hsk::dense_fused_ata<Scalar>(ptr, mr, n_cols, rs, cs, Q.data(), l,
                                                            Z_accum.data(),
                                                            compute_frob ? &frob : nullptr, cm_ptr);
                             } else {
                               MatrixXd Q_col = Q;
                               MatrixXd Z_col = MatrixXd::Zero(n_cols, l);
                               hsk::dense_fused_ata<Scalar>(ptr, mr, n_cols, rs, cs, Q_col.data(), l,
                                                            Z_col.data(),
                                                            compute_frob ? &frob : nullptr, cm_ptr);
                               Z_accum += Z_col;
                             }
                             return frob;
                           });
}

MatrixXd csr_matmul_dispatch(Index m_rows, Index n_cols, nb::object indptr, nb::object indices,
                             nb::object data, nb::DRef<const MatrixXd> B, bool transpose) {
  if (m_rows < 0 || n_cols < 0) throw std::invalid_argument("csr_matmul: negative dimensions");
  return dispatch_csr(m_rows, n_cols, indptr, indices, data, "csr_matmul",
                      [&](const auto* ip_ptr, const auto* ix_ptr, const auto* data_ptr, std::size_t nnz) -> MatrixXd {
                        using IT = std::remove_cv_t<std::remove_pointer_t<decltype(ip_ptr)>>;
                        using ValT = std::remove_cv_t<std::remove_pointer_t<decltype(data_ptr)>>;
                        hsk::CsrMatView<IT, ValT> view{m_rows, n_cols, ip_ptr, ix_ptr, data_ptr, nnz};
                        nb::gil_scoped_release release;
                        view.validate();
                        return with_colmajor_ref(B, [&](const Eigen::Ref<const MatrixXd>& B_ref) {
                          return transpose ? view.rmatmul(B_ref) : view.matmul(B_ref);
                        });
                      });
}

MatrixXd dense_matmul_dispatch(nb::object A_tile, nb::DRef<const MatrixXd> B, bool transpose) {
  return dispatch_dense_2d(A_tile, "dense_matmul",
                           [&](const auto* ptr, Index mr, Index n_cols, Index rs, Index cs) -> MatrixXd {
                             using Scalar = std::remove_cv_t<std::remove_pointer_t<decltype(ptr)>>;
                             hsk::StridedDenseView<Scalar> view{ptr, mr, n_cols, rs, cs};
                             nb::gil_scoped_release release;
                             view.validate_finite();
                             return with_colmajor_ref(B, [&](const Eigen::Ref<const MatrixXd>& B_ref) {
                               return transpose ? view.rmatmul(B_ref) : view.matmul(B_ref);
                             });
                           });
}

// ---------------------------------------------------------------------------
// Haiku parity & Native Estimator Bindings
// ---------------------------------------------------------------------------
MatrixXd fill_hsk_test_matrix_py(Index n, Index cols, double c_factor, std::uint64_t seed) {
  if (n < 1 || cols < 0) throw std::invalid_argument("fill_hsk_test_matrix: n >= 1 and cols >= 0 required");
  if (cols == 0) return MatrixXd(n, 0);
  if (!(c_factor >= 2.0 && c_factor <= 64.0))
    throw std::invalid_argument("fill_hsk_test_matrix: c_factor must be in [2, 64]");
  nb::gil_scoped_release release;
  hsk::HybridSketch om(n, cols, c_factor, seed);
  return om.dense();
}

double spectral_norm_estimate_dense_py(nb::object A, int iters, std::uint64_t seed) {
  return dispatch_dense_2d(A, "spectral_norm_estimate",
                           [&](const auto* ptr, Index m, Index n, Index rs, Index cs) -> double {
                             using Scalar = std::remove_cv_t<std::remove_pointer_t<decltype(ptr)>>;
                             hsk::StridedDenseView<Scalar> view{ptr, m, n, rs, cs};
                             nb::gil_scoped_release release;
                             view.validate_finite();
                             return hsk::spectral_norm_estimate(view, iters, seed);
                           });
}

double spectral_norm_estimate_csr_py(Index m, Index n, nb::object indptr, nb::object indices,
                                     nb::object data, int iters, std::uint64_t seed) {
  if (m < 0 || n < 0) throw std::invalid_argument("spectral_norm_estimate: negative dimensions");
  return dispatch_csr(m, n, indptr, indices, data, "spectral_norm_estimate",
                      [&](const auto* ip_ptr, const auto* ix_ptr, const auto* data_ptr, std::size_t nnz) -> double {
                        using IT = std::remove_cv_t<std::remove_pointer_t<decltype(ip_ptr)>>;
                        using ValT = std::remove_cv_t<std::remove_pointer_t<decltype(data_ptr)>>;
                        hsk::CsrMatView<IT, ValT> view{m, n, ip_ptr, ix_ptr, data_ptr, nnz};
                        nb::gil_scoped_release release;
                        view.validate();
                        return hsk::spectral_norm_estimate(view, iters, seed);
                      });
}

double residual_norm_estimate_dense_py(nb::object A, nb::object Q_obj, int r, std::uint64_t seed, bool right) {
  MatrixXd Q = parse_optional_matrix_2d(Q_obj, "Q");
  return dispatch_dense_2d(A, "residual_norm_estimate",
                           [&](const auto* ptr, Index m, Index n, Index rs, Index cs) -> double {
                             if (Q.cols() > 0 && Q.rows() != (right ? n : m))
                               throw std::invalid_argument("residual_norm_estimate: Q row count mismatch");
                             using Scalar = std::remove_cv_t<std::remove_pointer_t<decltype(ptr)>>;
                             hsk::StridedDenseView<Scalar> view{ptr, m, n, rs, cs};
                             nb::gil_scoped_release release;
                             view.validate_finite();
                             return right ? hsk::residual_norm_estimate_right(view, Q, r, seed)
                                          : hsk::residual_norm_estimate(view, Q, r, seed);
                           });
}

double residual_norm_estimate_csr_py(Index m, Index n, nb::object indptr, nb::object indices,
                                     nb::object data, nb::object Q_obj, int r, std::uint64_t seed,
                                     bool right) {
  if (m < 0 || n < 0) throw std::invalid_argument("residual_norm_estimate: negative dimensions");
  MatrixXd Q = parse_optional_matrix_2d(Q_obj, "Q");
  if (Q.cols() > 0 && Q.rows() != (right ? n : m))
    throw std::invalid_argument("residual_norm_estimate: Q row count mismatch");
  return dispatch_csr(m, n, indptr, indices, data, "residual_norm_estimate",
                      [&](const auto* ip_ptr, const auto* ix_ptr, const auto* data_ptr, std::size_t nnz) -> double {
                        using IT = std::remove_cv_t<std::remove_pointer_t<decltype(ip_ptr)>>;
                        using ValT = std::remove_cv_t<std::remove_pointer_t<decltype(data_ptr)>>;
                        hsk::CsrMatView<IT, ValT> view{m, n, ip_ptr, ix_ptr, data_ptr, nnz};
                        nb::gil_scoped_release release;
                        view.validate();
                        return right ? hsk::residual_norm_estimate_right(view, Q, r, seed)
                                     : hsk::residual_norm_estimate(view, Q, r, seed);
                      });
}

double residual_spectral_estimate_dense_py(nb::object A, nb::object Q_obj, int iters,
                                           std::uint64_t seed, bool right, nb::object col_mean_obj) {
  MatrixXd Q = parse_optional_matrix_2d(Q_obj, "Q");
  return dispatch_dense_2d(A, "residual_spectral_estimate",
                           [&](const auto* ptr, Index m, Index n, Index rs, Index cs) -> double {
                             if (Q.cols() > 0 && Q.rows() != (right ? n : m))
                               throw std::invalid_argument("residual_spectral_estimate: Q row count mismatch");
                             const std::optional<VectorXd> col_mean =
                                 parse_optional_col_mean(col_mean_obj, n, "residual_spectral_estimate");
                             if (!right && col_mean.has_value())
                               throw std::invalid_argument("residual_spectral_estimate: col_mean is only supported with right=True");
                             using Scalar = std::remove_cv_t<std::remove_pointer_t<decltype(ptr)>>;
                             hsk::StridedDenseView<Scalar> view{ptr, m, n, rs, cs};
                             nb::gil_scoped_release release;
                             view.validate_finite();
                             return right ? hsk::residual_spectral_estimate_right(
                                                view, Q, iters, seed, col_mean ? &*col_mean : nullptr)
                                          : hsk::residual_spectral_estimate(view, Q, iters, seed);
                           });
}

double residual_spectral_estimate_csr_py(Index m, Index n, nb::object indptr, nb::object indices,
                                         nb::object data, nb::object Q_obj, int iters,
                                         std::uint64_t seed, bool right, nb::object col_mean_obj) {
  if (m < 0 || n < 0) throw std::invalid_argument("residual_spectral_estimate: negative dimensions");
  MatrixXd Q = parse_optional_matrix_2d(Q_obj, "Q");
  if (Q.cols() > 0 && Q.rows() != (right ? n : m))
    throw std::invalid_argument("residual_spectral_estimate: Q row count mismatch");
  const std::optional<VectorXd> col_mean =
      parse_optional_col_mean(col_mean_obj, n, "residual_spectral_estimate");
  if (!right && col_mean.has_value())
    throw std::invalid_argument("residual_spectral_estimate: col_mean is only supported with right=True");
  return dispatch_csr(m, n, indptr, indices, data, "residual_spectral_estimate",
                      [&](const auto* ip_ptr, const auto* ix_ptr, const auto* data_ptr, std::size_t nnz) -> double {
                        using IT = std::remove_cv_t<std::remove_pointer_t<decltype(ip_ptr)>>;
                        using ValT = std::remove_cv_t<std::remove_pointer_t<decltype(data_ptr)>>;
                        hsk::CsrMatView<IT, ValT> view{m, n, ip_ptr, ix_ptr, data_ptr, nnz};
                        nb::gil_scoped_release release;
                        view.validate();
                        return right ? hsk::residual_spectral_estimate_right(
                                           view, Q, iters, seed, col_mean ? &*col_mean : nullptr)
                                     : hsk::residual_spectral_estimate(view, Q, iters, seed);
                      });
}

// ---------------------------------------------------------------------------
// Track 1.6: CPU implicit-kernel Nystrom + Nystrom-PCG (native/nystrom_cpu.hpp)
// ---------------------------------------------------------------------------
hsk::KernelType parse_kernel(const std::string& k) {
  if (k == "rbf") return hsk::KernelType::RBF;
  if (k == "linear") return hsk::KernelType::Linear;
  if (k == "cosine") return hsk::KernelType::Cosine;
  throw std::invalid_argument("kernel must be 'rbf', 'linear', or 'cosine'");
}

struct Feat {
  const double* ptr = nullptr;
  Index rows = 0, d = 0;
  nb::object holder;
};

Feat feat_view(nb::handle X_obj, const char* name) {
  nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu> fast;
  if (nb::try_cast(X_obj, fast)) {
    return Feat{fast.data(), static_cast<Index>(fast.shape(0)), static_cast<Index>(fast.shape(1)), nb::none()};
  }
  nb::object c_obj = as_contig_np(X_obj, "float64");
  nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu> arr;
  if (!nb::try_cast(c_obj, arr)) {
    throw std::invalid_argument(std::string(name) + " must be a 2-D array");
  }
  return Feat{arr.data(), static_cast<Index>(arr.shape(0)), static_cast<Index>(arr.shape(1)), std::move(c_obj)};
}

nb::tuple nystrom_fit_py(nb::object X, const std::string& kernel, double gamma, Index rank,
                         Index oversample, int power_iters, double shift_eps, std::uint64_t seed,
                         Index k_tile) {
  const Feat f = feat_view(X, "X");
  hsk::NystromConfig cfg;
  cfg.kernel = parse_kernel(kernel);
  cfg.gamma = gamma;
  cfg.rank = rank;
  cfg.oversample = oversample;
  cfg.power_iters = power_iters;
  cfg.shift_eps = shift_eps;
  cfg.seed = seed;
  hsk::NystromFactors fac;
  {
    nb::gil_scoped_release release;
    fac = hsk::implicit_nystrom_fit(f.ptr, f.rows, f.d, cfg, k_tile);
  }
  return nb::make_tuple(std::move(fac.U), std::move(fac.Lambda), fac.shift_used);
}

nb::tuple nystrom_pcg_py(nb::object X, const std::string& kernel, double gamma, double lam,
                         nb::DRef<const MatrixXd> B, nb::object U_obj, nb::object L_obj,
                         double tol, int max_iters, Index k_tile, nb::object X0_obj, nb::object Z_obj) {
  const Feat f = feat_view(X, "X");
  const hsk::KernelType kt = parse_kernel(kernel);
  nb::object U_holder;
  VectorXd Lambda;
  std::optional<hd::NystromFactorView> fac;
  const bool has_u = !U_obj.is_none(), has_l = !L_obj.is_none();
  if (has_u != has_l) throw std::invalid_argument("nystrom_pcg: pass both U and Lambda, or neither");
  if (has_u) {
    nb::ndarray<const double, nb::ndim<2>, nb::device::cpu> U_arr;
    if (!nb::try_cast(U_obj, U_arr) || !is_aligned_ptr<double>(U_arr.data())) {
      U_holder = as_contig_np(U_obj, "float64");
      if (!nb::try_cast(U_holder, U_arr)) {
        throw std::invalid_argument("nystrom_pcg: U must be a 2-D float64 array with element strides");
      }
    }
    Lambda = parse_1d_f64_vec(L_obj, "Lambda");
    using Stride = Eigen::Stride<Eigen::Dynamic, Eigen::Dynamic>;
    const Index u_rows = static_cast<Index>(U_arr.shape(0));
    const Index u_cols = static_cast<Index>(U_arr.shape(1));
    const Stride stride =
        (u_cols == 0 || u_rows == 0)
            ? Stride(std::max<Index>(1, u_rows), 1)
            : Stride(static_cast<Index>(U_arr.stride(1)), static_cast<Index>(U_arr.stride(0)));
    Eigen::Map<const MatrixXd, 0, Stride> U_map(U_arr.data(), u_rows, u_cols, stride);
    fac.emplace(U_map, Lambda, u_cols);
  }
  const bool has_x0 = !X0_obj.is_none(), has_z = !Z_obj.is_none();
  MatrixXd X0, Z;
  if (has_x0) X0 = parse_optional_matrix_2d(X0_obj, "x0");
  if (has_z) Z = parse_optional_matrix_2d(Z_obj, "Z");
  MatrixXd Alpha(B.rows(), B.cols());
  hsk::PcgResult r;
  {
    nb::gil_scoped_release release;
    const Eigen::Ref<const MatrixXd> x0_ref(X0), z_ref(Z);
    r = with_colmajor_ref(B, [&](const Eigen::Ref<const MatrixXd>& B_ref) {
      return hd::nystrom_pcg_solve_view(kt, f.ptr, f.rows, f.d, gamma, lam, B_ref, Alpha,
                                        fac ? &*fac : nullptr, tol, max_iters, k_tile,
                                        has_x0 ? &x0_ref : nullptr, has_z ? &z_ref : nullptr);
    });
  }
  std::vector<int> col_status_ints;
  col_status_ints.reserve(r.col_status.size());
  for (hsk::PcgStatus st : r.col_status) {
    col_status_ints.push_back(static_cast<int>(st));
  }
  return nb::make_tuple(std::move(Alpha), r.iters, r.rel_residual,
                        std::move(r.col_iters), std::move(r.col_rel_residual),
                        static_cast<int>(r.status), std::move(col_status_ints));
}

MatrixXd kernel_matmul_py(nb::object XA, nb::DRef<const MatrixXd> Omega, nb::object XB_obj,
                          const std::string& kernel, double gamma, Index k_tile) {
  const Feat a = feat_view(XA, "X_A");
  const hsk::KernelType kt = parse_kernel(kernel);
  Feat b_owned;
  const Feat* b = &a;  // same pointer => symmetric half-work path
  if (!XB_obj.is_none()) {
    b_owned = feat_view(XB_obj, "X_B");
    b = &b_owned;
    if (b->d != a.d) throw std::invalid_argument("kernel_matmul: X_A and X_B feature dims differ");
  }
  MatrixXd Y(a.rows, Omega.cols());
  {
    nb::gil_scoped_release release;
    with_colmajor_ref(Omega, [&](const Eigen::Ref<const MatrixXd>& Om_ref) {
      hsk::implicit_kernel_matmul(kt, a.ptr, a.rows, b->ptr, b->rows, a.d, gamma, Om_ref, Y, k_tile, true);
    });
  }
  return Y;
}

MatrixXd kernel_predict_py(nb::object X_test, nb::object X_train, const std::string& kernel,
                           double gamma, nb::DRef<const MatrixXd> alpha, Index k_tile) {
  const Feat t = feat_view(X_test, "X_test");
  const Feat tr = feat_view(X_train, "X_train");
  if (t.d != tr.d) throw std::invalid_argument("implicit_kernel_predict: feature dims differ");
  const hsk::KernelType kt = parse_kernel(kernel);
  MatrixXd Y;
  {
    nb::gil_scoped_release release;
    Y = with_colmajor_ref(alpha, [&](const Eigen::Ref<const MatrixXd>& a_ref) {
      return hsk::implicit_kernel_predict(kt, t.ptr, t.rows, tr.ptr, tr.rows, t.d, gamma, a_ref, k_tile);
    });
  }
  return Y;
}

}  // namespace

NB_MODULE(hsk_native, mod) {
  mod.doc() = "Eigen CountSketch+SRHT & PureSparseStack low-rank engine (HSK2 blobs, nanobind >= 3.1)";

  // Guarantee exact C++ -> Python exception type mapping across platforms/nanobind versions.
  nb::register_exception_translator([](const std::exception_ptr& p, void*) {
    try {
      std::rethrow_exception(p);
    } catch (const nb::builtin_exception&) {
      throw;  // preserve nb::type_error, nb::value_error, nb::index_error, etc.
    } catch (const std::invalid_argument& e) {
      PyErr_SetString(PyExc_ValueError, e.what());
    } catch (const std::length_error& e) {
      PyErr_SetString(PyExc_ValueError, e.what());
    } catch (const std::out_of_range& e) {
      PyErr_SetString(PyExc_IndexError, e.what());
    } catch (const std::overflow_error& e) {
      PyErr_SetString(PyExc_OverflowError, e.what());
    } catch (const std::runtime_error& e) {
      PyErr_SetString(PyExc_RuntimeError, e.what());
    }
  });

  mod.attr("BLOB_HEADER_BYTES") = static_cast<std::size_t>(hd::kHeaderBytesV2);
  mod.attr("BLOB_HEADER_BYTES_V1") = static_cast<std::size_t>(hd::kHeaderBytes);

  mod.def(
      "sketch_dims",
      [](Index m, Index n, Index rank, Index oversample, double core_factor, double c_factor,
         const std::string& sketch_family, int zeta_omega, int zeta_psi) {
        const hsk::SketchFamily fam = parse_sketch_family(sketch_family);
        const hd::Dims d =
            (fam == hsk::SketchFamily::CountSketchSRHT)
                ? hd::make_dims(m, n, rank, oversample, core_factor, c_factor)
                : hd::make_dims_sparse_stack(m, n, rank, oversample, core_factor, zeta_omega, zeta_psi);
        return nb::make_tuple(d.l, d.s);
      },
      nb::arg("m"), nb::arg("n"), nb::arg("rank"), nb::arg("oversample") = 10,
      nb::arg("core_factor") = 4.0, nb::arg("c_factor") = 8.0,
      nb::arg("sketch_family") = "hybrid", nb::arg("zeta_omega") = 4, nb::arg("zeta_psi") = 4);

  nb::class_<Sketch>(mod, "StreamingLowRank")
      .def(
          "__init__",
          [](Sketch* self, Index m, Index n, Index rank, Index oversample, double core_factor,
             double c_factor, std::uint64_t seed, nb::object yt, nb::object w,
             const std::string& sketch_family, int zeta_omega, int zeta_psi) {
            new (self) Sketch(m, n, rank, oversample, core_factor, c_factor, seed,
                              std::move(yt), std::move(w), sketch_family, zeta_omega, zeta_psi);
          },
          nb::arg("m"), nb::arg("n"), nb::arg("rank"), nb::arg("oversample") = 10,
          nb::arg("core_factor") = 4.0, nb::arg("c_factor") = 8.0,
          nb::arg("seed") = static_cast<std::uint64_t>(0xC0FFEEULL),
          nb::arg("yt") = nb::none(), nb::arg("w") = nb::none(),
          nb::arg("sketch_family") = "hybrid", nb::arg("zeta_omega") = 4, nb::arg("zeta_psi") = 4)
      .def_prop_ro("m", &Sketch::m)
      .def_prop_ro("n", &Sketch::n)
      .def_prop_ro("rank", &Sketch::rank)
      .def_prop_ro("oversample", &Sketch::oversample)
      .def_prop_ro("core_factor", &Sketch::core_factor)
      .def_prop_ro("c_factor", &Sketch::c_factor)
      .def_prop_ro("seed", &Sketch::seed)
      .def_prop_ro("sketch_rank", &Sketch::sketch_rank)
      .def_prop_ro("core_size", &Sketch::core_size)
      .def_prop_ro("attached", &Sketch::attached)
      .def_prop_ro("sketch_family", &Sketch::sketch_family)
      .def_prop_ro("zeta_omega", &Sketch::zeta_omega)
      .def_prop_ro("zeta_psi", &Sketch::zeta_psi)
      .def_prop_ro("blob_size", &Sketch::blob_size)
      // Read-only zero-copy views of live state: yt is (l x m), w is (s x n), Fortran-ordered.
      .def_prop_ro(
          "yt",
          [](Sketch& s) {
            return nb::ndarray<nb::numpy, const double, nb::ndim<2>, nb::f_contig>(
                s.yt_ptr(), {static_cast<std::size_t>(s.sketch_rank()),
                             static_cast<std::size_t>(s.m())});
          },
          nb::rv_policy::reference_internal)
      .def_prop_ro(
          "w",
          [](Sketch& s) {
            return nb::ndarray<nb::numpy, const double, nb::ndim<2>, nb::f_contig>(
                s.w_ptr(), {static_cast<std::size_t>(s.core_size()),
                            static_cast<std::size_t>(s.n())});
          },
          nb::rv_policy::reference_internal)
      .def("update", &Sketch::update, nb::arg("i"), nb::arg("j"), nb::arg("v"))
      .def("update_coo", &Sketch::update_coo, nb::arg("rows"), nb::arg("cols"), nb::arg("vals"),
           nb::arg("scale") = 1.0)
      .def("update_csr", &Sketch::update_csr, nb::arg("indptr"), nb::arg("indices"),
           nb::arg("data"), nb::arg("scale") = 1.0)
      .def("update_dense", &Sketch::update_dense, nb::arg("D"), nb::arg("scale") = 1.0)
      .def("update_dense_block", &Sketch::update_dense_block, nb::arg("D"),
           nb::arg("row_offset") = 0, nb::arg("col_offset") = 0, nb::arg("scale") = 1.0)
      .def("merge", &Sketch::merge, nb::arg("other"))
      .def("merge_from_buffer", &Sketch::merge_from_buffer, nb::arg("buf"))
      .def("clear", &Sketch::clear)
      .def("set_state", &Sketch::set_state, nb::arg("yt"), nb::arg("w"))
      .def(
          "finalize",
          [](const Sketch& s, Index k, nb::object rcond_obj) {
            double rcond = -1.0;
            if (!rcond_obj.is_none()) {
              rcond = nb::cast<double>(rcond_obj);
              if (!std::isfinite(rcond) || rcond < 0.0)
                throw std::invalid_argument("finalize: rcond must be finite and >= 0");
            }
            SvdResult r;
            {
              nb::gil_scoped_release release;
              r = s.finalize(k, rcond, nullptr);
            }
            return nb::make_tuple(std::move(r.U), std::move(r.S), std::move(r.V));
          },
          nb::arg("k"), nb::arg("rcond") = nb::none())
      .def(
          "finalize_with_diagnostics",
          [](const Sketch& s, Index k, nb::object rcond_obj) {
            double rcond = -1.0;
            if (!rcond_obj.is_none()) {
              rcond = nb::cast<double>(rcond_obj);
              if (!std::isfinite(rcond) || rcond < 0.0)
                throw std::invalid_argument("finalize: rcond must be finite and >= 0");
            }
            SvdResult r;
            hsk::SketchDiagnostics diag;
            {
              nb::gil_scoped_release release;
              r = s.finalize(k, rcond, &diag);
            }
            return nb::make_tuple(std::move(r.U), std::move(r.S), std::move(r.V),
                                  diag.residual_frob, diag.cond_psi_q,
                                  diag.effective_rcond, diag.effective_rank);
          },
          nb::arg("k"), nb::arg("rcond") = nb::none())
      .def("serialize", &Sketch::serialize)
      .def("serialize_into", &Sketch::serialize_into, nb::arg("buf"))
      .def("load_from_buffer", &Sketch::load_from_buffer, nb::arg("buf"))
      .def_static("deserialize_from_buffer", &Sketch::from_buffer, nb::arg("buf"))
      .def_static("inspect_buffer", &Sketch::inspect, nb::arg("buf"));

  mod.def("rsvd_coo", &rsvd_coo_dispatch, nb::arg("m"), nb::arg("n"), nb::arg("rows"),
          nb::arg("cols"), nb::arg("vals"), nb::arg("rank"), nb::arg("oversample") = 10,
          nb::arg("power_iters") = 1, nb::arg("c_factor") = 8.0,
          nb::arg("seed") = static_cast<std::uint64_t>(42));

  mod.def("rsvd_csr", &rsvd_csr_dispatch, nb::arg("m"), nb::arg("n"), nb::arg("indptr"),
          nb::arg("indices"), nb::arg("data"), nb::arg("rank"), nb::arg("oversample") = 10,
          nb::arg("power_iters") = 1, nb::arg("c_factor") = 8.0,
          nb::arg("seed") = static_cast<std::uint64_t>(42));

  mod.def("rsvd_dense", &rsvd_dense_dispatch, nb::arg("A"), nb::arg("rank"),
          nb::arg("oversample") = 10, nb::arg("power_iters") = 1, nb::arg("c_factor") = 8.0,
          nb::arg("seed") = static_cast<std::uint64_t>(42));

  mod.def("block_krylov_csr", &block_krylov_csr_dispatch, nb::arg("m"), nb::arg("n"),
          nb::arg("indptr"), nb::arg("indices"), nb::arg("data"), nb::arg("rank"),
          nb::arg("oversample") = 10, nb::arg("power_iters") = 2,
          nb::arg("method") = "krylov", nb::arg("test_matrix") = "gaussian",
          nb::arg("c_factor") = 8.0, nb::arg("seed") = static_cast<std::uint64_t>(42),
          nb::arg("compute_u") = true, nb::arg("seed_v") = nb::none(),
          nb::arg("col_mean") = nb::none(), nb::arg("v_init") = nb::none());

  mod.def("block_krylov_dense", &block_krylov_dense_dispatch, nb::arg("A"), nb::arg("rank"),
          nb::arg("oversample") = 10, nb::arg("power_iters") = 2,
          nb::arg("method") = "krylov", nb::arg("test_matrix") = "gaussian",
          nb::arg("c_factor") = 8.0, nb::arg("seed") = static_cast<std::uint64_t>(42),
          nb::arg("compute_u") = true, nb::arg("seed_v") = nb::none(),
          nb::arg("col_mean") = nb::none(), nb::arg("v_init") = nb::none());

  mod.def("csr_fused_ata", &csr_fused_ata_dispatch, nb::arg("m_rows"), nb::arg("n_cols"),
          nb::arg("indptr"), nb::arg("indices"), nb::arg("data"), nb::arg("Q"),
          nb::arg("Z_accum"), nb::arg("compute_frob") = false,
          nb::arg("col_mean") = nb::none());

  mod.def("dense_fused_ata", &dense_fused_ata_dispatch, nb::arg("A_tile"), nb::arg("Q"),
          nb::arg("Z_accum"), nb::arg("compute_frob") = false,
          nb::arg("col_mean") = nb::none());

  mod.def("csr_matmul", &csr_matmul_dispatch, nb::arg("m_rows"), nb::arg("n_cols"),
          nb::arg("indptr"), nb::arg("indices"), nb::arg("data"), nb::arg("B"),
          nb::arg("transpose") = false);

  mod.def("dense_matmul", &dense_matmul_dispatch, nb::arg("A_tile"), nb::arg("B"),
          nb::arg("transpose") = false);

  mod.def("fill_hsk_test_matrix", &fill_hsk_test_matrix_py, nb::arg("n"), nb::arg("cols"),
          nb::arg("c_factor") = 8.0, nb::arg("seed") = static_cast<std::uint64_t>(42));

  mod.def("spectral_norm_estimate_dense", &spectral_norm_estimate_dense_py, nb::arg("A"),
          nb::arg("iters") = 12, nb::arg("seed") = static_cast<std::uint64_t>(3));

  mod.def("spectral_norm_estimate_csr", &spectral_norm_estimate_csr_py, nb::arg("m"), nb::arg("n"),
          nb::arg("indptr"), nb::arg("indices"), nb::arg("data"),
          nb::arg("iters") = 12, nb::arg("seed") = static_cast<std::uint64_t>(3));

  mod.def("residual_norm_estimate_dense", &residual_norm_estimate_dense_py, nb::arg("A"),
          nb::arg("Q") = nb::none(), nb::arg("r") = 10,
          nb::arg("seed") = static_cast<std::uint64_t>(7), nb::arg("right") = false);

  mod.def("residual_norm_estimate_csr", &residual_norm_estimate_csr_py, nb::arg("m"), nb::arg("n"),
          nb::arg("indptr"), nb::arg("indices"), nb::arg("data"), nb::arg("Q") = nb::none(),
          nb::arg("r") = 10, nb::arg("seed") = static_cast<std::uint64_t>(7),
          nb::arg("right") = false);

  mod.def("residual_spectral_estimate_dense", &residual_spectral_estimate_dense_py, nb::arg("A"),
          nb::arg("Q") = nb::none(), nb::arg("iters") = 20,
          nb::arg("seed") = static_cast<std::uint64_t>(11), nb::arg("right") = false,
          nb::arg("col_mean") = nb::none());

  mod.def("residual_spectral_estimate_csr", &residual_spectral_estimate_csr_py, nb::arg("m"),
          nb::arg("n"), nb::arg("indptr"), nb::arg("indices"), nb::arg("data"),
          nb::arg("Q") = nb::none(), nb::arg("iters") = 20,
          nb::arg("seed") = static_cast<std::uint64_t>(11), nb::arg("right") = false,
          nb::arg("col_mean") = nb::none());

  mod.def("set_num_threads", &hsk::set_num_threads, nb::arg("n"));
  mod.def("get_num_threads", &hsk::get_num_threads);

  mod.def("nystrom_fit", &nystrom_fit_py, nb::arg("X"), nb::arg("kernel") = "rbf",
          nb::arg("gamma") = 0.05, nb::arg("rank") = 64, nb::arg("oversample") = 16,
          nb::arg("power_iters") = 0, nb::arg("shift_eps") = 1e-12,
          nb::arg("seed") = static_cast<std::uint64_t>(42), nb::arg("k_tile") = 1024);

  mod.def("nystrom_pcg", &nystrom_pcg_py, nb::arg("X"), nb::arg("kernel"), nb::arg("gamma"),
          nb::arg("lam"), nb::arg("B"), nb::arg("U") = nb::none(), nb::arg("Lambda") = nb::none(),
          nb::arg("tol") = 1e-8, nb::arg("max_iters") = 200, nb::arg("k_tile") = 1024,
          nb::arg("x0") = nb::none(), nb::arg("Z") = nb::none());

  mod.def("kernel_matmul", &kernel_matmul_py, nb::arg("X_A"), nb::arg("Omega"),
          nb::arg("X_B") = nb::none(), nb::arg("kernel") = "rbf", nb::arg("gamma") = 0.05,
          nb::arg("k_tile") = 1024);

  mod.def("kernel_predict", &kernel_predict_py, nb::arg("X_test"), nb::arg("X_train"),
          nb::arg("kernel"), nb::arg("gamma"), nb::arg("alpha"), nb::arg("k_tile") = 1024);
}
