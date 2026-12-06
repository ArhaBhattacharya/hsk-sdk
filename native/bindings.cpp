// native/bindings.cpp : pybind11 module `hsk_native`.
//
// NOT COMPILED. The sandbox could not reach Eigen or pybind11.
//
// hybrid_sketch.hpp's StreamingLowRank owns its Yt_/W_ MatrixXd, so it cannot attach to external
// memory. This file therefore defines `Sketch` (exported to Python as `StreamingLowRank`). It reuses
// the public HybridSketch / detail:: helpers from the header and replicates the StreamingLowRank
// math, with storage as raw double* that is either owned (std::vector) or borrowed from a NumPy array.
// It must stay in sync with the header on these points:
//   * Omega = HybridSketch(n, l, c_factor, seed); Psi = HybridSketch(m, s, c_factor, seed ^ 0xA5A5A5A5DEADBEEF)
//   * Yt is l x m and W is s x n, both column-major, serialized as Yt then W after the 88-byte HSK1 header.
// Blobs are byte-compatible with the C++ StreamingLowRank and the DuckDB extension (same header,
// same checksum stream order).
//
// Zero-copy mode: pass `yt` and `w` as float64 arrays of shape (l, m) and (s, n), Fortran-ordered and
// writeable (e.g. np.memmap(..., order="F")). Updates then write directly into that memory.
// The arrays are validated, never copied, and kept alive by the sketch.
//
// Thread-safety: not thread-safe. Do not call mutating methods concurrently on one sketch. Long
// operations release the GIL.
#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

#include "hybrid_sketch.hpp"
#include "nystrom_cpu.hpp"

namespace py = pybind11;
namespace hd = hsk::detail;
using hsk::Index;
using hsk::MatrixXd;
using hsk::SpMat;
using hsk::SvdResult;

using IdxArr = py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>;
using ValArr = py::array_t<double, py::array::c_style | py::array::forcecast>;

namespace {

constexpr std::uint64_t kPsiSalt = 0xA5A5A5A5DEADBEEFULL;

template <typename T>
bool is_contiguous_1d_of(const py::array& a) {
  if (a.ndim() != 1 || !a.dtype().is(py::dtype::of<T>())) return false;
  if (a.shape(0) == 0) return true;
  if (reinterpret_cast<std::uintptr_t>(a.data()) % alignof(T) != 0) return false;
  return a.shape(0) == 1 || a.strides(0) == static_cast<py::ssize_t>(sizeof(T));
}

template <typename T>
bool is_aligned_2d_of(const py::array& a) {
  if (a.ndim() != 2 || !a.dtype().is(py::dtype::of<T>())) return false;
  if (a.shape(0) == 0 || a.shape(1) == 0) return true;
  if (reinterpret_cast<std::uintptr_t>(a.data()) % alignof(T) != 0) return false;
  constexpr py::ssize_t elem = static_cast<py::ssize_t>(sizeof(T));
  return (a.strides(0) % elem == 0) && (a.strides(1) % elem == 0);
}

void require_integer_dtype(const py::array& a, const char* name) {
  const char k = a.dtype().kind();
  if (k != 'i' && k != 'u') {
    throw py::type_error(std::string(name) + " must be an integer array");
  }
}

// ---------------------------------------------------------------------------
// Process-wide cache of immutable test matrices, keyed by (n, l, c_factor, seed).
// Sketches with equal parameters share one HybridSketch (and its sign table).
// ---------------------------------------------------------------------------
using SketchPtr = std::shared_ptr<const hsk::HybridSketch>;

SketchPtr cached_sketch(Index n, Index l, double c_factor, std::uint64_t seed) {
  static std::mutex mu;
  static std::map<std::tuple<Index, Index, double, std::uint64_t>, SketchPtr> cache;
  std::lock_guard<std::mutex> guard(mu);
  const auto key = std::make_tuple(n, l, c_factor, seed);
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  if (cache.size() >= 8) cache.clear();  // live sketches keep their own shared_ptr
  SketchPtr sp = std::make_shared<const hsk::HybridSketch>(n, l, c_factor, seed);
  cache.emplace(key, sp);
  return sp;
}

// Read-only/writable view of a 1-D contiguous byte buffer (bytes, memoryview, mmap, uint8 array).
struct BufView {
  py::buffer_info info;
  const std::uint8_t* data = nullptr;
  std::size_t size = 0;
  explicit BufView(const py::buffer& b, bool writable = false) : info(b.request(writable)) {
    if (info.ndim != 1 || info.strides[0] != info.itemsize)
      throw std::invalid_argument("expected a contiguous 1-D byte buffer (bytes, memoryview, uint8 array)");
    data = static_cast<const std::uint8_t*>(info.ptr);
    size = static_cast<std::size_t>(info.size) * static_cast<std::size_t>(info.itemsize);
  }
};

py::array view2d(py::object base, double* p, Index rows, Index cols) {
  py::array a(py::dtype::of<double>(),
              std::vector<py::ssize_t>{static_cast<py::ssize_t>(rows), static_cast<py::ssize_t>(cols)},
              std::vector<py::ssize_t>{static_cast<py::ssize_t>(sizeof(double)),
                                       static_cast<py::ssize_t>(rows * sizeof(double))},
              p, base);
  a.attr("setflags")(py::arg("write") = false);  // state is mutated only through the sketch API
  return a;
}

// ---------------------------------------------------------------------------
// Sketch : single-pass, turnstile, mergeable low-rank sketch with optional external storage.
// ---------------------------------------------------------------------------
class Sketch {
 public:
  Sketch(Index m, Index n, Index rank, Index oversample, double core_factor, double c_factor,
         std::uint64_t seed, py::object yt, py::object w)
      : m_(m), n_(n), rank_(rank), oversample_(oversample), core_(core_factor), cf_(c_factor), seed_(seed) {
    const hd::Dims d = hd::make_dims(m, n, rank, oversample, core_factor, c_factor);
    l_ = static_cast<Index>(d.l);
    s_ = static_cast<Index>(d.s);
    (void)hd::blob_bytes(header(0));  // throws std::overflow_error on absurd sizes
    om_ = cached_sketch(n_, l_, cf_, seed_);
    psi_ = cached_sketch(m_, s_, cf_, seed_ ^ kPsiSalt);

    const std::size_t ny = static_cast<std::size_t>(l_) * static_cast<std::size_t>(m_);
    const std::size_t nw = static_cast<std::size_t>(s_) * static_cast<std::size_t>(n_);
    const bool has_yt = !yt.is_none(), has_w = !w.is_none();
    if (has_yt != has_w) throw std::invalid_argument("pass both yt and w, or neither");
    if (has_yt) {
      yt_ = attach(yt, l_, m_, "yt");
      w_ = attach(w, s_, n_, "w");
      const auto a0 = reinterpret_cast<std::uintptr_t>(yt_), a1 = a0 + ny * 8;
      const auto b0 = reinterpret_cast<std::uintptr_t>(w_), b1 = b0 + nw * 8;
      if (a0 < b1 && b0 < a1) throw std::invalid_argument("yt and w must not overlap in memory");
      yt_ref_ = yt;
      w_ref_ = w;
      attached_ = true;
    } else {
      own_.assign(ny + nw, 0.0);
      yt_ = own_.data();
      w_ = own_.data() + ny;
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
  std::size_t blob_size() const { return hd::blob_bytes(header(0)); }

  double* yt_ptr() { return yt_; }
  double* w_ptr() { return w_; }

  // ---- updates ----
  void update(Index i, Index j, double v) {
    if (i < 0 || i >= m_ || j < 0 || j >= n_) throw std::out_of_range("update: index outside [0,m) x [0,n)");
    if (!std::isfinite(v)) throw std::invalid_argument("update: value must be finite");
    apply_unchecked(i, j, v);
  }

  // Atomic with respect to bad input: every entry is validated before any is applied.
  template <typename IT, typename ValT>
  void update_coo_typed(const IT* R, const IT* C, const ValT* V, std::size_t cnt, double scale) {
    if (!std::isfinite(scale))
      throw std::invalid_argument("update_coo: scale must be finite");
    for (std::size_t k = 0; k < cnt; ++k) {
      const std::int64_t r = static_cast<std::int64_t>(R[k]);
      const std::int64_t c = static_cast<std::int64_t>(C[k]);
      if (r < 0 || r >= m_ || c < 0 || c >= n_)
        throw std::out_of_range("update_coo: index outside [0,m) x [0,n)");
      const double v = static_cast<double>(V[k]);
      if (!std::isfinite(v) || !std::isfinite(v * scale))
        throw std::invalid_argument("update_coo: value must be finite");
    }
    if (cnt == 0 || scale == 0.0) return;
    std::unique_ptr<py::gil_scoped_release> release;
    if (cnt >= 256) release.reset(new py::gil_scoped_release());
    constexpr std::size_t kAhead = 8;
    for (std::size_t k = 0; k < cnt; ++k) {
      if (k + kAhead < cnt) {
        prefetch_columns(static_cast<std::int64_t>(R[k + kAhead]),
                         static_cast<std::int64_t>(C[k + kAhead]));
      }
      apply_unchecked(static_cast<Index>(R[k]), static_cast<Index>(C[k]),
                      static_cast<double>(V[k]) * scale);
    }
  }

  void update_coo(py::array rows, py::array cols, py::array vals, double scale = 1.0) {
    if (!std::isfinite(scale))
      throw std::invalid_argument("update_coo: scale must be finite");
    if (rows.ndim() != 1 || cols.ndim() != 1 || vals.ndim() != 1 ||
        rows.shape(0) != cols.shape(0) || rows.shape(0) != vals.shape(0))
      throw std::invalid_argument("rows/cols/vals must be 1-D arrays of equal length");
    const std::size_t cnt = static_cast<std::size_t>(vals.shape(0));
    if (cnt > 0) {
      require_integer_dtype(rows, "rows");
      require_integer_dtype(cols, "cols");
    }
    if (cnt == 0) return;

    auto dispatch_vals = [&](const auto* R, const auto* C) {
      using IT = std::remove_cv_t<std::remove_pointer_t<decltype(R)>>;
      if (is_contiguous_1d_of<float>(vals)) {
        update_coo_typed<IT, float>(R, C, static_cast<const float*>(vals.data()), cnt, scale);
      } else if (is_contiguous_1d_of<double>(vals)) {
        update_coo_typed<IT, double>(R, C, static_cast<const double*>(vals.data()), cnt, scale);
      } else {
        ValArr v_cast(vals);
        update_coo_typed<IT, double>(R, C, v_cast.data(), cnt, scale);
      }
    };

    if (is_contiguous_1d_of<std::int32_t>(rows) && is_contiguous_1d_of<std::int32_t>(cols)) {
      dispatch_vals(static_cast<const std::int32_t*>(rows.data()),
                    static_cast<const std::int32_t*>(cols.data()));
    } else if (is_contiguous_1d_of<std::int64_t>(rows) && is_contiguous_1d_of<std::int64_t>(cols)) {
      dispatch_vals(static_cast<const std::int64_t*>(rows.data()),
                    static_cast<const std::int64_t*>(cols.data()));
    } else {
      IdxArr r_cast(rows);
      IdxArr c_cast(cols);
      dispatch_vals(r_cast.data(), c_cast.data());
    }
  }

  // CSR ingestion: entry (i, indices[p]) += scale * data[p]. Everything is validated before anything is applied.
  template <class IT, class ValT>
  void update_csr(const IT* indptr, const IT* indices, const ValT* data, std::size_t nnz, double scale) {
    if (!std::isfinite(scale))
      throw std::invalid_argument("update_csr: scale must be finite");
    if (indptr == nullptr || (nnz > 0 && (indices == nullptr || data == nullptr)))
      throw std::invalid_argument("update_csr: null input");
    if (indptr[0] != 0)
      throw std::invalid_argument("update_csr: indptr[0] must be 0");
    for (Index i = 0; i < m_; ++i)
      if (indptr[i + 1] < indptr[i])
        throw std::invalid_argument("update_csr: indptr must be non-decreasing");
    if (static_cast<std::int64_t>(indptr[m_]) != static_cast<std::int64_t>(nnz))
      throw std::invalid_argument("update_csr: indptr[m] must equal nnz");
    for (std::size_t p = 0; p < nnz; ++p) {
      if (indices[p] < 0 || static_cast<std::int64_t>(indices[p]) >= n_)
        throw std::out_of_range("update_csr: column index outside [0,n)");
      const double v = static_cast<double>(data[p]);
      if (!std::isfinite(v) || !std::isfinite(v * scale))
        throw std::invalid_argument("update_csr: value must be finite");
    }
    if (nnz == 0 || scale == 0.0) return;

    constexpr std::int64_t kAhead = 8;
    const std::int64_t total = static_cast<std::int64_t>(nnz);
    const Index nw = std::min<Index>(s_, 32);  // up to 4 cache lines of the W column
    for (Index i = 0; i < m_; ++i) {
      const std::int64_t b = static_cast<std::int64_t>(indptr[i]);
      const std::int64_t e = static_cast<std::int64_t>(indptr[i + 1]);
      if (b == e) continue;
      const auto pl = psi_->locate(i);  // one hash per row, not per entry
      double* yrow = yt_ + i * l_;     // fixed for the whole row, stays in L1
      for (std::int64_t p = b; p < e; ++p) {
        if (p + kAhead < total) {  // indices already validated
          const double* wn = w_ + static_cast<Index>(indices[p + kAhead]) * s_;
          for (Index t = 0; t < nw; t += 8) HSK_PREFETCH_W(wn + t);
        }
        const Index j = static_cast<Index>(indices[p]);
        const double v = static_cast<double>(data[p]) * scale;
        om_->add_scaled_bucket(om_->locate(j), v, yrow);
        psi_->add_scaled_bucket(pl, v, w_ + j * s_);
      }
    }
  }

  template <typename Scalar>
  void update_dense_strided_checked(const Scalar* data, Index bm, Index bn,
                                    Index row_stride, Index col_stride,
                                    Index row_offset, Index col_offset, double scale) {
    std::unique_ptr<py::gil_scoped_release> release;
    if (static_cast<std::size_t>(bm) * static_cast<std::size_t>(bn) >= 4096) {
      release.reset(new py::gil_scoped_release());
    }
    if (row_stride == 1) {
      for (Index c = 0; c < bn; ++c) {
        const Scalar* col = data + c * col_stride;
        for (Index r = 0; r < bm; ++r) {
          const double v = static_cast<double>(col[r]);
          if (!std::isfinite(v) || !std::isfinite(v * scale))
            throw std::invalid_argument("update_dense: non-finite values");
        }
      }
    } else {
      for (Index r = 0; r < bm; ++r) {
        const Scalar* row = data + r * row_stride;
        for (Index c = 0; c < bn; ++c) {
          const double v = static_cast<double>(row[c * col_stride]);
          if (!std::isfinite(v) || !std::isfinite(v * scale))
            throw std::invalid_argument("update_dense: non-finite values");
        }
      }
    }
    if (scale == 0.0) return;

    om_->apply_subblock_right<Scalar>(
        data, bm, bn, row_stride, col_stride, col_offset, scale, yt_ + row_offset * l_, l_);
    psi_->apply_subblock_left<Scalar>(
        data, bm, bn, row_stride, col_stride, row_offset, scale, w_ + col_offset * s_, s_);
  }

  void update_dense_block(py::array D, Index row_offset = 0, Index col_offset = 0, double scale = 1.0) {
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
      constexpr Index elem = static_cast<Index>(sizeof(float));
      update_dense_strided_checked<float>(
          static_cast<const float*>(D.data()), bm, bn,
          static_cast<Index>(D.strides(0)) / elem, static_cast<Index>(D.strides(1)) / elem,
          row_offset, col_offset, scale);
    } else if (is_aligned_2d_of<double>(D)) {
      constexpr Index elem = static_cast<Index>(sizeof(double));
      update_dense_strided_checked<double>(
          static_cast<const double*>(D.data()), bm, bn,
          static_cast<Index>(D.strides(0)) / elem, static_cast<Index>(D.strides(1)) / elem,
          row_offset, col_offset, scale);
    } else {
      py::array_t<double, py::array::c_style | py::array::forcecast> cast_arr(D);
      update_dense_strided_checked<double>(
          cast_arr.data(), bm, bn, bn, 1, row_offset, col_offset, scale);
    }
  }

  void update_dense(py::array D, double scale = 1.0) {
    if (!std::isfinite(scale))
      throw std::invalid_argument("update_dense: scale must be finite");
    if (D.ndim() != 2 || static_cast<Index>(D.shape(0)) != m_ || static_cast<Index>(D.shape(1)) != n_)
      throw std::invalid_argument("update_dense: shape mismatch");
    update_dense_block(D, 0, 0, scale);
  }

  void clear() {
    yt_map().setZero();
    w_map().setZero();
  }

  void set_state(const Eigen::Ref<const MatrixXd>& yt, const Eigen::Ref<const MatrixXd>& w) {
    if (yt.rows() != l_ || yt.cols() != m_)
      throw std::invalid_argument("set_state: yt must be " + std::to_string(l_) + " x " + std::to_string(m_));
    if (w.rows() != s_ || w.cols() != n_)
      throw std::invalid_argument("set_state: w must be " + std::to_string(s_) + " x " + std::to_string(n_));
    if (!yt.allFinite() || !w.allFinite()) throw std::invalid_argument("set_state: non-finite values");
    yt_map() = yt;
    w_map() = w;
  }

  // ---- merging ----
  void merge(const Sketch& o) {
    if (const char* bad = hd::first_param_mismatch(header(0), o.header(0)))
      throw std::invalid_argument(std::string("incompatible sketches: parameter '") + bad + "' differs");
    yt_map() += o.yt_c();
    w_map() += o.w_c();
  }

  // Adds a serialized sketch straight from bytes. Atomic: checksum and params are checked first.
  void merge_from_buffer(const py::buffer& b) {
    BufView v(b);
    const hd::BlobHeader h = verify(v.data, v.size);
    const std::size_t ny = static_cast<std::size_t>(l_) * static_cast<std::size_t>(m_);
    hd::add_from_bytes(yt_, v.data + hd::kHeaderBytes, ny);
    hd::add_from_bytes(w_, v.data + hd::kHeaderBytes + ny * 8, static_cast<std::size_t>(s_) * static_cast<std::size_t>(n_));
    (void)h;
  }

  // ---- serialization (HSK1 blob) ----
  py::bytes serialize() const {
    const std::size_t need = blob_size();
    PyObject* o = PyBytes_FromStringAndSize(nullptr, static_cast<Py_ssize_t>(need));
    if (o == nullptr) throw py::error_already_set();
    py::bytes out = py::reinterpret_steal<py::bytes>(o);
    write_blob(reinterpret_cast<std::uint8_t*>(PyBytes_AS_STRING(o)));
    return out;
  }

  std::size_t serialize_into(const py::buffer& b) const {
    BufView v(b, /*writable=*/true);
    const std::size_t need = blob_size();
    if (v.size < need) throw std::length_error("serialize_into: buffer too small (need " + std::to_string(need) + " bytes)");
    write_blob(const_cast<std::uint8_t*>(v.data));
    return need;
  }

  // Replaces this sketch's state with the blob's. Params must match; the checksum is verified first.
  void load_from_buffer(const py::buffer& b) {
    BufView v(b);
    verify(v.data, v.size);
    const std::size_t ny = static_cast<std::size_t>(l_) * static_cast<std::size_t>(m_);
    std::memcpy(yt_, v.data + hd::kHeaderBytes, ny * 8);
    std::memcpy(w_, v.data + hd::kHeaderBytes + ny * 8, static_cast<std::size_t>(s_) * static_cast<std::size_t>(n_) * 8);
  }

  static std::unique_ptr<Sketch> from_buffer(const py::buffer& b) {
    BufView v(b);
    const hd::BlobHeader h = hd::read_header(v.data, v.size);  // checks exact length => bounded allocation
    auto s = std::make_unique<Sketch>(h.m, h.n, h.rank, h.oversample, h.core_factor, h.c_factor, h.seed,
                                      py::none(), py::none());
    s->load_from_buffer(b);
    return s;
  }

  static py::dict inspect(const py::buffer& b) {
    BufView v(b);
    const hd::BlobHeader h = hd::read_header(v.data, v.size);
    py::dict d;
    d["m"] = h.m; d["n"] = h.n; d["rank"] = h.rank; d["oversample"] = h.oversample;
    d["l"] = h.l; d["s"] = h.s; d["core_factor"] = h.core_factor; d["c_factor"] = h.c_factor;
    d["seed"] = h.seed; d["checksum"] = h.checksum;
    return d;
  }

  // ---- factorization ----
  SvdResult finalize(Index k, double rcond = -1.0, hsk::SketchDiagnostics* diag = nullptr) const {
    if (k < 1) throw std::invalid_argument("finalize: k must be >= 1");
    if (!std::isfinite(rcond)) throw std::invalid_argument("finalize: rcond must be finite");
    k = std::min<Index>(k, std::min(rank_, l_));  // components past `rank` are mostly noise
    MatrixXd Q = hd::orth(MatrixXd(yt_c().transpose()));          // m x l
    MatrixXd PQ = psi_->apply(Q.transpose()).transpose();         // s x l  (= Psi Q)
    Eigen::BDCSVD<MatrixXd> svd_pq(PQ, Eigen::ComputeThinU | Eigen::ComputeThinV);
    const hsk::VectorXd& sv = svd_pq.singularValues();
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
    MatrixXd W_mat(w_c());
    MatrixXd X;
    if (eff_rank == 0) {
      X = MatrixXd::Zero(l_, n_);
    } else {
      MatrixXd UtW = svd_pq.matrixU().leftCols(eff_rank).transpose() * W_mat;
      UtW.array().colwise() /= sv.head(eff_rank).array();
      X.noalias() = svd_pq.matrixV().leftCols(eff_rank) * UtW;
    }
    if (diag != nullptr) {
      MatrixXd res_mat = PQ * X - W_mat;
      diag->residual_frob = res_mat.norm();
      diag->cond_psi_q = (eff_rank < l_ || smax <= 0.0 || sv(l_ - 1) <= cutoff)
                             ? std::numeric_limits<double>::infinity()
                             : (smax / sv(l_ - 1));
      diag->effective_rcond = eff_rcond;
      diag->effective_rank = eff_rank;
    }
    return hd::svd_from_Bt(Q, MatrixXd(X.transpose()), k);
  }

 private:
  Eigen::Map<MatrixXd> yt_map() { return Eigen::Map<MatrixXd>(yt_, l_, m_); }
  Eigen::Map<MatrixXd> w_map() { return Eigen::Map<MatrixXd>(w_, s_, n_); }
  Eigen::Map<const MatrixXd> yt_c() const { return Eigen::Map<const MatrixXd>(yt_, l_, m_); }
  Eigen::Map<const MatrixXd> w_c() const { return Eigen::Map<const MatrixXd>(w_, s_, n_); }

  void apply_unchecked(Index i, Index j, double v) {
    om_->add_scaled_bucket(om_->locate(j), v, yt_ + i * l_);
    psi_->add_scaled_bucket(psi_->locate(i), v, w_ + j * s_);
  }

  void prefetch_columns(std::int64_t i, std::int64_t j) const {
    const double* y = yt_ + static_cast<Index>(i) * l_;
    const double* w = w_ + static_cast<Index>(j) * s_;
    const Index ny = std::min<Index>(l_, 32), nw = std::min<Index>(s_, 32);  // up to 4 cache lines each
    for (Index t = 0; t < ny; t += 8) HSK_PREFETCH_W(y + t);
    for (Index t = 0; t < nw; t += 8) HSK_PREFETCH_W(w + t);
  }

  hd::BlobHeader header(std::uint64_t checksum) const {
    hd::BlobHeader h;
    h.m = m_; h.n = n_; h.rank = rank_; h.oversample = oversample_;
    h.l = l_; h.s = s_;
    h.core_factor = core_; h.c_factor = cf_;
    h.seed = seed_; h.checksum = checksum;
    return h;
  }

  void write_blob(std::uint8_t* dst) const {
    const std::size_t ny = static_cast<std::size_t>(l_) * static_cast<std::size_t>(m_);
    const std::size_t nw = static_cast<std::size_t>(s_) * static_cast<std::size_t>(n_);
    std::memcpy(dst + hd::kHeaderBytes, yt_, ny * 8);
    std::memcpy(dst + hd::kHeaderBytes + ny * 8, w_, nw * 8);
    hd::Checksum cs;
    cs.doubles(yt_, ny);
    cs.doubles(w_, nw);
    hd::write_header(dst, header(cs.digest()));
  }

  // Structure + params + checksum.
  hd::BlobHeader verify(const std::uint8_t* buf, std::size_t size) const {
    const hd::BlobHeader h = hd::read_header(buf, size);
    if (const char* bad = hd::first_param_mismatch(header(0), h))
      throw std::invalid_argument(std::string("incompatible sketches: parameter '") + bad + "' differs");
    if (hd::checksum_bytes(buf + hd::kHeaderBytes, hd::payload_doubles(h)) != h.checksum)
      throw std::runtime_error("hsk blob: corrupt (checksum mismatch)");
    return h;
  }

  static double* attach(const py::object& obj, Index rows, Index cols, const char* name) {
    const std::string nm(name);
    const std::string want = "(" + std::to_string(rows) + ", " + std::to_string(cols) + ")";
    if (!py::isinstance<py::array_t<double>>(obj)) throw std::invalid_argument(nm + " must be a float64 numpy array");
    py::array a = py::reinterpret_borrow<py::array>(obj);
    if (a.ndim() != 2 || a.shape(0) != rows || a.shape(1) != cols)
      throw std::invalid_argument(nm + " must have shape " + want);
    if (!(a.flags() & py::array::f_style))
      throw std::invalid_argument(nm + " must be Fortran-ordered, e.g. np.memmap(..., shape=" + want + ", order='F')");
    if (!a.writeable()) throw std::invalid_argument(nm + " must be writeable (use mode 'r+' or 'w+')");
    double* p = static_cast<double*>(a.mutable_data());
    if (reinterpret_cast<std::uintptr_t>(p) % alignof(double) != 0)
      throw std::invalid_argument(nm + " must be 8-byte aligned");
    return p;
  }

  Index m_, n_, rank_, oversample_;
  double core_, cf_;
  std::uint64_t seed_;
  Index l_ = 0, s_ = 0;
  SketchPtr om_, psi_;
  std::vector<double> own_;
  py::object yt_ref_, w_ref_;
  double* yt_ = nullptr;
  double* w_ = nullptr;
  bool attached_ = false;
};

// ---------------------------------------------------------------------------
// Two-pass randomized SVD helpers (unchanged behaviour from the original bindings).
// ---------------------------------------------------------------------------
void check_coo(Index m, Index n, const IdxArr& r, const IdxArr& c, const ValArr& v) {
  if (r.ndim() != 1 || c.ndim() != 1 || v.ndim() != 1 || r.shape(0) != c.shape(0) || r.shape(0) != v.shape(0))
    throw std::invalid_argument("rows/cols/vals must be 1-D arrays of equal length");
  auto R = r.unchecked<1>();
  auto C = c.unchecked<1>();
  for (py::ssize_t k = 0; k < r.shape(0); ++k)
    if (R(k) < 0 || R(k) >= m || C(k) < 0 || C(k) >= n) throw std::out_of_range("COO index outside matrix shape");
}

SpMat coo_to_sparse(Index m, Index n, const IdxArr& r, const IdxArr& c, const ValArr& v) {
  check_coo(m, n, r, c, v);
  auto R = r.unchecked<1>();
  auto C = c.unchecked<1>();
  auto V = v.unchecked<1>();
  std::vector<Eigen::Triplet<double>> t;
  t.reserve(static_cast<std::size_t>(v.shape(0)));
  for (py::ssize_t k = 0; k < v.shape(0); ++k) t.emplace_back(static_cast<int>(R(k)), static_cast<int>(C(k)), V(k));
  SpMat A(m, n);
  A.setFromTriplets(t.begin(), t.end());  // duplicates are summed
  return A;
}

hsk::RsvdOptions make_opts(Index rank, Index oversample, int q, double cf, std::uint64_t seed) {
  hsk::RsvdOptions o;
  o.rank = rank; o.oversample = oversample; o.power_iters = q; o.c_factor = cf; o.seed = seed;
  return o;
}

void csr_update(Sketch& s, py::array indptr, py::array indices, py::array data, double scale = 1.0) {
  if (!std::isfinite(scale))
    throw std::invalid_argument("update_csr: scale must be finite");
  if (indptr.ndim() != 1 || indices.ndim() != 1 || data.ndim() != 1)
    throw std::invalid_argument("CSR arrays (indptr, indices, data) must be 1-D");
  if (indptr.shape(0) != s.m() + 1)
    throw std::invalid_argument("CSR indptr length must equal m + 1");
  if (indices.shape(0) != data.shape(0))
    throw std::invalid_argument("CSR indices and data must have equal length");
  require_integer_dtype(indptr, "indptr");
  const std::size_t nnz = static_cast<std::size_t>(data.shape(0));
  if (nnz > 0) require_integer_dtype(indices, "indices");

  auto run = [&](const auto* ip_ptr, const auto* ix_ptr, const auto* data_ptr) {
    using IT = std::remove_cv_t<std::remove_pointer_t<decltype(ip_ptr)>>;
    using ValT = std::remove_cv_t<std::remove_pointer_t<decltype(data_ptr)>>;
    std::unique_ptr<py::gil_scoped_release> release;
    if (nnz >= 256) release.reset(new py::gil_scoped_release());
    s.update_csr<IT, ValT>(ip_ptr, ix_ptr, data_ptr, nnz, scale);
  };

  auto dispatch_data = [&](const auto* ip_ptr, const auto* ix_ptr) {
    if (is_contiguous_1d_of<float>(data)) {
      run(ip_ptr, ix_ptr, static_cast<const float*>(data.data()));
    } else if (is_contiguous_1d_of<double>(data)) {
      run(ip_ptr, ix_ptr, static_cast<const double*>(data.data()));
    } else {
      ValArr d_cast(data);
      run(ip_ptr, ix_ptr, d_cast.data());
    }
  };

  if (is_contiguous_1d_of<std::int32_t>(indptr) && is_contiguous_1d_of<std::int32_t>(indices)) {
    dispatch_data(static_cast<const std::int32_t*>(indptr.data()),
                  static_cast<const std::int32_t*>(indices.data()));
  } else if (is_contiguous_1d_of<std::int64_t>(indptr) && is_contiguous_1d_of<std::int64_t>(indices)) {
    dispatch_data(static_cast<const std::int64_t*>(indptr.data()),
                  static_cast<const std::int64_t*>(indices.data()));
  } else {
    IdxArr ip_cast(indptr);
    IdxArr ix_cast(indices);
    dispatch_data(ip_cast.data(), ix_cast.data());
  }
}

py::tuple rsvd_csr_dispatch(Index m, Index n, py::array indptr, py::array indices, py::array data,
                            Index rank, Index oversample, int power_iters, double c_factor,
                            std::uint64_t seed) {
  if (m < 1 || n < 1) throw std::invalid_argument("rsvd_csr: m and n must be >= 1");
  if (indptr.ndim() != 1 || indices.ndim() != 1 || data.ndim() != 1)
    throw std::invalid_argument("rsvd_csr: CSR arrays (indptr, indices, data) must be 1-D");
  if (indptr.shape(0) != m + 1)
    throw std::invalid_argument("rsvd_csr: indptr length must equal m + 1");
  if (indices.shape(0) != data.shape(0))
    throw std::invalid_argument("rsvd_csr: indices and data must have equal length");
  require_integer_dtype(indptr, "indptr");
  const std::size_t nnz = static_cast<std::size_t>(data.shape(0));
  if (nnz > 0) require_integer_dtype(indices, "indices");

  auto run = [&](const auto* ip_ptr, const auto* ix_ptr, const auto* data_ptr) -> py::tuple {
    using IT = std::remove_cv_t<std::remove_pointer_t<decltype(ip_ptr)>>;
    using ValT = std::remove_cv_t<std::remove_pointer_t<decltype(data_ptr)>>;
    hsk::CsrMatView<IT, ValT> view{m, n, ip_ptr, ix_ptr, data_ptr, nnz};
    SvdResult res;
    double cert;
    {
      py::gil_scoped_release release;
      view.validate();
      res = hsk::rsvd(view, make_opts(rank, oversample, power_iters, c_factor, seed));
      cert = hsk::residual_norm_estimate(view, res.U);
    }
    return py::make_tuple(res.U, res.S, res.V, cert);
  };

  auto dispatch_data = [&](const auto* ip_ptr, const auto* ix_ptr) -> py::tuple {
    if (is_contiguous_1d_of<float>(data)) {
      return run(ip_ptr, ix_ptr, static_cast<const float*>(data.data()));
    } else if (is_contiguous_1d_of<double>(data)) {
      return run(ip_ptr, ix_ptr, static_cast<const double*>(data.data()));
    } else {
      ValArr d_cast(data);
      return run(ip_ptr, ix_ptr, d_cast.data());
    }
  };

  if (is_contiguous_1d_of<std::int32_t>(indptr) && is_contiguous_1d_of<std::int32_t>(indices)) {
    return dispatch_data(static_cast<const std::int32_t*>(indptr.data()),
                         static_cast<const std::int32_t*>(indices.data()));
  } else if (is_contiguous_1d_of<std::int64_t>(indptr) && is_contiguous_1d_of<std::int64_t>(indices)) {
    return dispatch_data(static_cast<const std::int64_t*>(indptr.data()),
                         static_cast<const std::int64_t*>(indices.data()));
  } else {
    IdxArr ip_cast(indptr);
    IdxArr ix_cast(indices);
    return dispatch_data(ip_cast.data(), ix_cast.data());
  }
}

py::tuple rsvd_dense_dispatch(py::array A, Index rank, Index oversample, int power_iters,
                              double c_factor, std::uint64_t seed) {
  if (A.ndim() != 2) throw std::invalid_argument("rsvd_dense: expected a 2-D array");
  const Index m = static_cast<Index>(A.shape(0));
  const Index n = static_cast<Index>(A.shape(1));
  if (m < 1 || n < 1) throw std::invalid_argument("rsvd_dense: m and n must be >= 1");

  auto run = [&](const auto* ptr, Index rs, Index cs) -> py::tuple {
    using Scalar = std::remove_cv_t<std::remove_pointer_t<decltype(ptr)>>;
    hsk::StridedDenseView<Scalar> view{ptr, m, n, rs, cs};
    SvdResult res;
    double cert;
    {
      py::gil_scoped_release release;
      view.validate_finite();
      res = hsk::rsvd(view, make_opts(rank, oversample, power_iters, c_factor, seed));
      cert = hsk::residual_norm_estimate(view, res.U);
    }
    return py::make_tuple(res.U, res.S, res.V, cert);
  };

  if (is_aligned_2d_of<float>(A)) {
    constexpr Index elem = static_cast<Index>(sizeof(float));
    return run(static_cast<const float*>(A.data()),
               static_cast<Index>(A.strides(0)) / elem,
               static_cast<Index>(A.strides(1)) / elem);
  } else if (is_aligned_2d_of<double>(A)) {
    constexpr Index elem = static_cast<Index>(sizeof(double));
    return run(static_cast<const double*>(A.data()),
               static_cast<Index>(A.strides(0)) / elem,
               static_cast<Index>(A.strides(1)) / elem);
  } else {
    py::array_t<double, py::array::c_style | py::array::forcecast> cast_arr(A);
    return run(cast_arr.data(), n, 1);
  }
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

py::tuple block_krylov_csr_dispatch(Index m, Index n, py::array indptr, py::array indices,
                                    py::array data, Index rank, Index oversample, int power_iters,
                                    const std::string& method, const std::string& test_matrix,
                                    double c_factor, std::uint64_t seed, bool compute_u,
                                    py::object seed_v_obj) {
  if (m < 1 || n < 1) throw std::invalid_argument("rsvd_certified: m and n must be >= 1");
  if (indptr.ndim() != 1 || indices.ndim() != 1 || data.ndim() != 1)
    throw std::invalid_argument("rsvd_certified: CSR arrays (indptr, indices, data) must be 1-D");
  if (indptr.shape(0) != m + 1)
    throw std::invalid_argument("rsvd_certified: indptr length must equal m + 1");
  if (indices.shape(0) != data.shape(0))
    throw std::invalid_argument("rsvd_certified: indices and data must have equal length");
  require_integer_dtype(indptr, "indptr");
  const std::size_t nnz = static_cast<std::size_t>(data.shape(0));
  if (nnz > 0) require_integer_dtype(indices, "indices");

  const hsk::BlockKrylovOptions opts = make_krylov_opts(
      rank, oversample, power_iters, method, test_matrix, c_factor, seed, compute_u);
  MatrixXd seed_mat;
  const bool has_seed = !seed_v_obj.is_none();
  if (has_seed) {
    seed_mat = seed_v_obj.cast<MatrixXd>();
    if (!seed_mat.allFinite())
      throw std::invalid_argument("rsvd_certified: non-finite values in init_sketch");
  }

  auto run = [&](const auto* ip_ptr, const auto* ix_ptr, const auto* data_ptr) -> py::tuple {
    using IT = std::remove_cv_t<std::remove_pointer_t<decltype(ip_ptr)>>;
    using ValT = std::remove_cv_t<std::remove_pointer_t<decltype(data_ptr)>>;
    hsk::CsrMatView<IT, ValT> view{m, n, ip_ptr, ix_ptr, data_ptr, nnz};
    SvdResult res;
    double cert;
    {
      py::gil_scoped_release release;
      view.validate();
      Eigen::Ref<const MatrixXd> seed_ref(seed_mat);
      res = hsk::block_krylov_svd(view, opts, has_seed ? &seed_ref : nullptr);
      cert = compute_u ? hsk::residual_norm_estimate(view, res.U)
                       : hsk::residual_norm_estimate_right(view, res.V);
    }
    py::object u_out = compute_u ? py::cast(res.U) : py::none();
    return py::make_tuple(u_out, res.S, res.V, cert);
  };

  auto dispatch_data = [&](const auto* ip_ptr, const auto* ix_ptr) -> py::tuple {
    if (is_contiguous_1d_of<float>(data)) {
      return run(ip_ptr, ix_ptr, static_cast<const float*>(data.data()));
    } else if (is_contiguous_1d_of<double>(data)) {
      return run(ip_ptr, ix_ptr, static_cast<const double*>(data.data()));
    } else {
      ValArr d_cast(data);
      return run(ip_ptr, ix_ptr, d_cast.data());
    }
  };

  if (is_contiguous_1d_of<std::int32_t>(indptr) && is_contiguous_1d_of<std::int32_t>(indices)) {
    return dispatch_data(static_cast<const std::int32_t*>(indptr.data()),
                         static_cast<const std::int32_t*>(indices.data()));
  } else if (is_contiguous_1d_of<std::int64_t>(indptr) && is_contiguous_1d_of<std::int64_t>(indices)) {
    return dispatch_data(static_cast<const std::int64_t*>(indptr.data()),
                         static_cast<const std::int64_t*>(indices.data()));
  } else {
    IdxArr ip_cast(indptr);
    IdxArr ix_cast(indices);
    return dispatch_data(ip_cast.data(), ix_cast.data());
  }
}

py::tuple block_krylov_dense_dispatch(py::array A, Index rank, Index oversample, int power_iters,
                                      const std::string& method, const std::string& test_matrix,
                                      double c_factor, std::uint64_t seed, bool compute_u,
                                      py::object seed_v_obj) {
  if (A.ndim() != 2) throw std::invalid_argument("rsvd_certified: expected a 2-D array");
  const Index m = static_cast<Index>(A.shape(0));
  const Index n = static_cast<Index>(A.shape(1));
  if (m < 1 || n < 1) throw std::invalid_argument("rsvd_certified: m and n must be >= 1");

  const hsk::BlockKrylovOptions opts = make_krylov_opts(
      rank, oversample, power_iters, method, test_matrix, c_factor, seed, compute_u);
  MatrixXd seed_mat;
  const bool has_seed = !seed_v_obj.is_none();
  if (has_seed) {
    seed_mat = seed_v_obj.cast<MatrixXd>();
    if (!seed_mat.allFinite())
      throw std::invalid_argument("rsvd_certified: non-finite values in init_sketch");
  }

  auto run = [&](const auto* ptr, Index rs, Index cs) -> py::tuple {
    using Scalar = std::remove_cv_t<std::remove_pointer_t<decltype(ptr)>>;
    hsk::StridedDenseView<Scalar> view{ptr, m, n, rs, cs};
    SvdResult res;
    double cert = 0.0;
    {
      py::gil_scoped_release release;
      view.validate_finite();
      const Index min_mn = std::min(m, n);
      if (rank < 1) throw std::invalid_argument("rsvd_certified: rank must be >= 1");
      if (oversample < 0) throw std::invalid_argument("rsvd_certified: oversample must be >= 0");
      if (rank + oversample >= min_mn) {
        // Exact thin-SVD crossover for in-memory dense matrices
        MatrixXd A_f64(m, n);
        if (cs == 1) {
          for (Index r = 0; r < m; ++r) {
            const Scalar* srow = ptr + r * rs;
            for (Index c = 0; c < n; ++c) A_f64(r, c) = static_cast<double>(srow[c]);
          }
        } else {
          for (Index c = 0; c < n; ++c) {
            for (Index r = 0; r < m; ++r) A_f64(r, c) = static_cast<double>(ptr[r * rs + c * cs]);
          }
        }
        const unsigned int flags =
            compute_u ? (Eigen::ComputeThinU | Eigen::ComputeThinV) : Eigen::ComputeThinV;
        Eigen::BDCSVD<MatrixXd> svd_full(A_f64, flags);
        const auto& s_full = svd_full.singularValues();
        const Index k = std::min<Index>(rank, min_mn);
        res.S = s_full.head(k);
        res.V = svd_full.matrixV().leftCols(k);
        if (compute_u) res.U = svd_full.matrixU().leftCols(k);
        cert = (k < s_full.size()) ? static_cast<double>(s_full(k)) : 0.0;
      } else {
        Eigen::Ref<const MatrixXd> seed_ref(seed_mat);
        res = hsk::block_krylov_svd(view, opts, has_seed ? &seed_ref : nullptr);
        cert = compute_u ? hsk::residual_norm_estimate(view, res.U)
                         : hsk::residual_norm_estimate_right(view, res.V);
      }
    }
    py::object u_out = compute_u ? py::cast(res.U) : py::none();
    return py::make_tuple(u_out, res.S, res.V, cert);
  };

  if (is_aligned_2d_of<float>(A)) {
    constexpr Index elem = static_cast<Index>(sizeof(float));
    return run(static_cast<const float*>(A.data()),
               static_cast<Index>(A.strides(0)) / elem,
               static_cast<Index>(A.strides(1)) / elem);
  } else if (is_aligned_2d_of<double>(A)) {
    constexpr Index elem = static_cast<Index>(sizeof(double));
    return run(static_cast<const double*>(A.data()),
               static_cast<Index>(A.strides(0)) / elem,
               static_cast<Index>(A.strides(1)) / elem);
  } else {
    py::array_t<double, py::array::c_style | py::array::forcecast> cast_arr(A);
    return run(cast_arr.data(), n, 1);
  }
}

double csr_fused_ata_dispatch(Index m_rows, Index n_cols, py::array indptr, py::array indices,
                              py::array data, const Eigen::Ref<const MatrixXd>& Q,
                              Eigen::Ref<MatrixXd> Z_accum, bool compute_frob) {
  if (m_rows < 0 || n_cols < 0) throw std::invalid_argument("csr_fused_ata: negative dimensions");
  if (Q.rows() != n_cols || Z_accum.rows() != n_cols || Q.cols() != Z_accum.cols())
    throw std::invalid_argument("csr_fused_ata: Q / Z_accum shape mismatch");
  if (indptr.ndim() != 1 || indices.ndim() != 1 || data.ndim() != 1)
    throw std::invalid_argument("csr_fused_ata: CSR arrays must be 1-D");
  if (indptr.shape(0) != m_rows + 1)
    throw std::invalid_argument("csr_fused_ata: indptr length must equal m_rows + 1");
  if (indices.shape(0) != data.shape(0))
    throw std::invalid_argument("csr_fused_ata: indices and data must have equal length");
  require_integer_dtype(indptr, "indptr");
  const std::size_t nnz = static_cast<std::size_t>(data.shape(0));
  if (nnz > 0) require_integer_dtype(indices, "indices");
  const Index l = Q.cols();

  auto run = [&](const auto* ip_ptr, const auto* ix_ptr, const auto* data_ptr) -> double {
    using IT = std::remove_cv_t<std::remove_pointer_t<decltype(ip_ptr)>>;
    using ValT = std::remove_cv_t<std::remove_pointer_t<decltype(data_ptr)>>;
    double frob = 0.0;
    py::gil_scoped_release release;
    if (Z_accum.innerStride() == 1 && Z_accum.outerStride() == n_cols &&
        Q.innerStride() == 1 && Q.outerStride() == n_cols) {
      hsk::csr_fused_ata<IT, ValT>(m_rows, n_cols, ip_ptr, ix_ptr, data_ptr, nnz,
                                   Q.data(), l, Z_accum.data(), compute_frob ? &frob : nullptr);
    } else {
      MatrixXd Q_col = Q;
      MatrixXd Z_col = MatrixXd::Zero(n_cols, l);
      hsk::csr_fused_ata<IT, ValT>(m_rows, n_cols, ip_ptr, ix_ptr, data_ptr, nnz,
                                   Q_col.data(), l, Z_col.data(), compute_frob ? &frob : nullptr);
      Z_accum += Z_col;
    }
    return frob;
  };

  auto dispatch_data = [&](const auto* ip_ptr, const auto* ix_ptr) -> double {
    if (is_contiguous_1d_of<float>(data)) {
      return run(ip_ptr, ix_ptr, static_cast<const float*>(data.data()));
    } else if (is_contiguous_1d_of<double>(data)) {
      return run(ip_ptr, ix_ptr, static_cast<const double*>(data.data()));
    } else {
      ValArr d_cast(data);
      return run(ip_ptr, ix_ptr, d_cast.data());
    }
  };

  if (is_contiguous_1d_of<std::int32_t>(indptr) && is_contiguous_1d_of<std::int32_t>(indices)) {
    return dispatch_data(static_cast<const std::int32_t*>(indptr.data()),
                         static_cast<const std::int32_t*>(indices.data()));
  } else if (is_contiguous_1d_of<std::int64_t>(indptr) && is_contiguous_1d_of<std::int64_t>(indices)) {
    return dispatch_data(static_cast<const std::int64_t*>(indptr.data()),
                         static_cast<const std::int64_t*>(indices.data()));
  } else {
    IdxArr ip_cast(indptr);
    IdxArr ix_cast(indices);
    return dispatch_data(ip_cast.data(), ix_cast.data());
  }
}

double dense_fused_ata_dispatch(py::array A_tile, const Eigen::Ref<const MatrixXd>& Q,
                                Eigen::Ref<MatrixXd> Z_accum, bool compute_frob) {
  if (A_tile.ndim() != 2) throw std::invalid_argument("dense_fused_ata: expected a 2-D array");
  const Index mr = static_cast<Index>(A_tile.shape(0));
  const Index n_cols = static_cast<Index>(A_tile.shape(1));
  if (Q.rows() != n_cols || Z_accum.rows() != n_cols || Q.cols() != Z_accum.cols())
    throw std::invalid_argument("dense_fused_ata: Q / Z_accum shape mismatch");
  const Index l = Q.cols();

  auto run = [&](const auto* ptr, Index rs, Index cs) -> double {
    using Scalar = std::remove_cv_t<std::remove_pointer_t<decltype(ptr)>>;
    double frob = 0.0;
    py::gil_scoped_release release;
    if (Z_accum.innerStride() == 1 && Z_accum.outerStride() == n_cols &&
        Q.innerStride() == 1 && Q.outerStride() == n_cols) {
      hsk::dense_fused_ata<Scalar>(ptr, mr, n_cols, rs, cs, Q.data(), l,
                                   Z_accum.data(), compute_frob ? &frob : nullptr);
    } else {
      MatrixXd Q_col = Q;
      MatrixXd Z_col = MatrixXd::Zero(n_cols, l);
      hsk::dense_fused_ata<Scalar>(ptr, mr, n_cols, rs, cs, Q_col.data(), l,
                                   Z_col.data(), compute_frob ? &frob : nullptr);
      Z_accum += Z_col;
    }
    return frob;
  };

  if (is_aligned_2d_of<float>(A_tile)) {
    constexpr Index elem = static_cast<Index>(sizeof(float));
    return run(static_cast<const float*>(A_tile.data()),
               static_cast<Index>(A_tile.strides(0)) / elem,
               static_cast<Index>(A_tile.strides(1)) / elem);
  } else if (is_aligned_2d_of<double>(A_tile)) {
    constexpr Index elem = static_cast<Index>(sizeof(double));
    return run(static_cast<const double*>(A_tile.data()),
               static_cast<Index>(A_tile.strides(0)) / elem,
               static_cast<Index>(A_tile.strides(1)) / elem);
  } else {
    py::array_t<double, py::array::c_style | py::array::forcecast> cast_arr(A_tile);
    return run(cast_arr.data(), n_cols, 1);
  }
}

MatrixXd csr_matmul_dispatch(Index m_rows, Index n_cols, py::array indptr, py::array indices,
                             py::array data, const Eigen::Ref<const MatrixXd>& B, bool transpose) {
  if (m_rows < 0 || n_cols < 0) throw std::invalid_argument("csr_matmul: negative dimensions");
  if (indptr.ndim() != 1 || indices.ndim() != 1 || data.ndim() != 1)
    throw std::invalid_argument("csr_matmul: CSR arrays must be 1-D");
  if (indptr.shape(0) != m_rows + 1)
    throw std::invalid_argument("csr_matmul: indptr length must equal m_rows + 1");
  if (indices.shape(0) != data.shape(0))
    throw std::invalid_argument("csr_matmul: indices and data must have equal length");
  require_integer_dtype(indptr, "indptr");
  const std::size_t nnz = static_cast<std::size_t>(data.shape(0));
  if (nnz > 0) require_integer_dtype(indices, "indices");

  auto run = [&](const auto* ip_ptr, const auto* ix_ptr, const auto* data_ptr) -> MatrixXd {
    using IT = std::remove_cv_t<std::remove_pointer_t<decltype(ip_ptr)>>;
    using ValT = std::remove_cv_t<std::remove_pointer_t<decltype(data_ptr)>>;
    hsk::CsrMatView<IT, ValT> view{m_rows, n_cols, ip_ptr, ix_ptr, data_ptr, nnz};
    py::gil_scoped_release release;
    view.validate();
    return transpose ? view.rmatmul(B) : view.matmul(B);
  };

  auto dispatch_data = [&](const auto* ip_ptr, const auto* ix_ptr) -> MatrixXd {
    if (is_contiguous_1d_of<float>(data)) {
      return run(ip_ptr, ix_ptr, static_cast<const float*>(data.data()));
    } else if (is_contiguous_1d_of<double>(data)) {
      return run(ip_ptr, ix_ptr, static_cast<const double*>(data.data()));
    } else {
      ValArr d_cast(data);
      return run(ip_ptr, ix_ptr, d_cast.data());
    }
  };

  if (is_contiguous_1d_of<std::int32_t>(indptr) && is_contiguous_1d_of<std::int32_t>(indices)) {
    return dispatch_data(static_cast<const std::int32_t*>(indptr.data()),
                         static_cast<const std::int32_t*>(indices.data()));
  } else if (is_contiguous_1d_of<std::int64_t>(indptr) && is_contiguous_1d_of<std::int64_t>(indices)) {
    return dispatch_data(static_cast<const std::int64_t*>(indptr.data()),
                         static_cast<const std::int64_t*>(indices.data()));
  } else {
    IdxArr ip_cast(indptr);
    IdxArr ix_cast(indices);
    return dispatch_data(ip_cast.data(), ix_cast.data());
  }
}

MatrixXd dense_matmul_dispatch(py::array A_tile, const Eigen::Ref<const MatrixXd>& B, bool transpose) {
  if (A_tile.ndim() != 2) throw std::invalid_argument("dense_matmul: expected a 2-D array");
  const Index mr = static_cast<Index>(A_tile.shape(0));
  const Index n_cols = static_cast<Index>(A_tile.shape(1));

  auto run = [&](const auto* ptr, Index rs, Index cs) -> MatrixXd {
    using Scalar = std::remove_cv_t<std::remove_pointer_t<decltype(ptr)>>;
    hsk::StridedDenseView<Scalar> view{ptr, mr, n_cols, rs, cs};
    py::gil_scoped_release release;
    view.validate_finite();
    return transpose ? view.rmatmul(B) : view.matmul(B);
  };

  if (is_aligned_2d_of<float>(A_tile)) {
    constexpr Index elem = static_cast<Index>(sizeof(float));
    return run(static_cast<const float*>(A_tile.data()),
               static_cast<Index>(A_tile.strides(0)) / elem,
               static_cast<Index>(A_tile.strides(1)) / elem);
  } else if (is_aligned_2d_of<double>(A_tile)) {
    constexpr Index elem = static_cast<Index>(sizeof(double));
    return run(static_cast<const double*>(A_tile.data()),
               static_cast<Index>(A_tile.strides(0)) / elem,
               static_cast<Index>(A_tile.strides(1)) / elem);
  } else {
    py::array_t<double, py::array::c_style | py::array::forcecast> cast_arr(A_tile);
    return run(cast_arr.data(), n_cols, 1);
  }
}

// ---------------------------------------------------------------------------
// Track 1.6: CPU implicit-kernel Nystrom + Nystrom-PCG (native/nystrom_cpu.hpp)
// Feature matrices are taken as C-contiguous float64 (row-major rows x d); other dtypes/layouts
// are cast once. Heavy work runs with the GIL released (module remains GIL-requiring).
// ---------------------------------------------------------------------------
using FeatArr = py::array_t<double, py::array::c_style | py::array::forcecast>;

hsk::KernelType parse_kernel(const std::string& k) {
  if (k == "rbf") return hsk::KernelType::RBF;
  if (k == "linear") return hsk::KernelType::Linear;
  if (k == "cosine") return hsk::KernelType::Cosine;
  throw std::invalid_argument("kernel must be 'rbf', 'linear', or 'cosine'");
}

struct Feat {
  const double* ptr;
  Index rows, d;
};

Feat feat_view(const FeatArr& X, const char* name) {
  if (X.ndim() != 2) throw std::invalid_argument(std::string(name) + " must be a 2-D array");
  return Feat{X.data(), static_cast<Index>(X.shape(0)), static_cast<Index>(X.shape(1))};
}

py::tuple nystrom_fit_py(const FeatArr& X, const std::string& kernel, double gamma, Index rank,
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
    py::gil_scoped_release release;
    fac = hsk::implicit_nystrom_fit(f.ptr, f.rows, f.d, cfg, k_tile);
  }
  return py::make_tuple(fac.U, fac.Lambda, fac.shift_used);
}

py::tuple nystrom_pcg_py(const FeatArr& X, const std::string& kernel, double gamma, double lam,
                         const Eigen::Ref<const MatrixXd>& B, py::object U_obj, py::object L_obj,
                         double tol, int max_iters, Index k_tile) {
  const Feat f = feat_view(X, "X");
  const hsk::KernelType kt = parse_kernel(kernel);
  hsk::NystromFactors fac;
  const bool has_u = !U_obj.is_none(), has_l = !L_obj.is_none();
  if (has_u != has_l) throw std::invalid_argument("nystrom_pcg: pass both U and Lambda, or neither");
  if (has_u) {
    fac.U = U_obj.cast<MatrixXd>();
    fac.Lambda = L_obj.cast<hsk::VectorXd>();
    fac.n = fac.U.rows();
    fac.k = fac.U.cols();
    if (fac.Lambda.size() != fac.k)
      throw std::invalid_argument("nystrom_pcg: Lambda length must equal U.shape[1]");
  }
  MatrixXd Alpha(B.rows(), B.cols());
  hsk::PcgResult r;
  {
    py::gil_scoped_release release;
    r = hsk::nystrom_pcg_solve_batched(kt, f.ptr, f.rows, f.d, gamma, lam, B, Alpha,
                                       has_u ? &fac : nullptr, tol, max_iters, k_tile);
  }
  py::list col_iters, col_rel;
  for (int v : r.col_iters) col_iters.append(v);
  for (double v : r.col_rel_residual) col_rel.append(v);
  return py::make_tuple(Alpha, r.iters, r.rel_residual, col_iters, col_rel);
}

MatrixXd kernel_matmul_py(const FeatArr& XA, const Eigen::Ref<const MatrixXd>& Omega, py::object XB_obj,
                          const std::string& kernel, double gamma, Index k_tile) {
  const Feat a = feat_view(XA, "X_A");
  const hsk::KernelType kt = parse_kernel(kernel);
  FeatArr XB_hold;
  Feat b = a;  // same pointer => symmetric half-work path
  if (!XB_obj.is_none()) {
    XB_hold = XB_obj.cast<FeatArr>();
    b = feat_view(XB_hold, "X_B");
    if (b.d != a.d) throw std::invalid_argument("kernel_matmul: X_A and X_B feature dims differ");
  }
  MatrixXd Y(a.rows, Omega.cols());
  {
    py::gil_scoped_release release;
    hsk::implicit_kernel_matmul(kt, a.ptr, a.rows, b.ptr, b.rows, a.d, gamma, Omega, Y, k_tile, true);
  }
  return Y;
}

MatrixXd kernel_predict_py(const FeatArr& X_test, const FeatArr& X_train, const std::string& kernel,
                           double gamma, const Eigen::Ref<const MatrixXd>& alpha, Index k_tile) {
  const Feat t = feat_view(X_test, "X_test");
  const Feat tr = feat_view(X_train, "X_train");
  if (t.d != tr.d) throw std::invalid_argument("implicit_kernel_predict: feature dims differ");
  const hsk::KernelType kt = parse_kernel(kernel);
  MatrixXd Y;
  {
    py::gil_scoped_release release;
    Y = hsk::implicit_kernel_predict(kt, t.ptr, t.rows, tr.ptr, tr.rows, t.d, gamma, alpha, k_tile);
  }
  return Y;
}

}  // namespace

PYBIND11_MODULE(hsk_native, mod) {
  mod.doc() = "Eigen CountSketch+SRHT low-rank engine (HSK1 blobs, zero-copy memmap state)";
  mod.attr("BLOB_HEADER_BYTES") = static_cast<std::size_t>(hd::kHeaderBytes);

  mod.def("sketch_dims",
          [](Index m, Index n, Index rank, Index oversample, double core_factor, double c_factor) {
            const hd::Dims d = hd::make_dims(m, n, rank, oversample, core_factor, c_factor);
            return py::make_tuple(d.l, d.s);
          },
          py::arg("m"), py::arg("n"), py::arg("rank"), py::arg("oversample") = 10, py::arg("core_factor") = 4.0,
          py::arg("c_factor") = 8.0);

  py::class_<Sketch>(mod, "StreamingLowRank")
      .def(py::init([](Index m, Index n, Index rank, Index oversample, double core_factor, double c_factor,
                       std::uint64_t seed, py::object yt, py::object w) {
             return std::make_unique<Sketch>(m, n, rank, oversample, core_factor, c_factor, seed, yt, w);
           }),
           py::arg("m"), py::arg("n"), py::arg("rank"), py::arg("oversample") = 10, py::arg("core_factor") = 4.0,
           py::arg("c_factor") = 8.0, py::arg("seed") = static_cast<std::uint64_t>(0xC0FFEEULL),
           py::arg("yt") = py::none(), py::arg("w") = py::none())
      .def_property_readonly("m", &Sketch::m)
      .def_property_readonly("n", &Sketch::n)
      .def_property_readonly("rank", &Sketch::rank)
      .def_property_readonly("oversample", &Sketch::oversample)
      .def_property_readonly("core_factor", &Sketch::core_factor)
      .def_property_readonly("c_factor", &Sketch::c_factor)
      .def_property_readonly("seed", &Sketch::seed)
      .def_property_readonly("sketch_rank", &Sketch::sketch_rank)
      .def_property_readonly("core_size", &Sketch::core_size)
      .def_property_readonly("attached", &Sketch::attached)
      .def_property_readonly("blob_size", &Sketch::blob_size)
      // Read-only zero-copy views of the live state: yt is (l x m), w is (s x n), Fortran-ordered.
      .def_property_readonly("yt", [](py::object self) {
        Sketch& s = self.cast<Sketch&>();
        return view2d(self, s.yt_ptr(), s.sketch_rank(), s.m());
      })
      .def_property_readonly("w", [](py::object self) {
        Sketch& s = self.cast<Sketch&>();
        return view2d(self, s.w_ptr(), s.core_size(), s.n());
      })
      .def("update", &Sketch::update, py::arg("i"), py::arg("j"), py::arg("v"))
      .def("update_coo", &Sketch::update_coo, py::arg("rows"), py::arg("cols"), py::arg("vals"),
           py::arg("scale") = 1.0)
      .def("update_csr", &csr_update, py::arg("indptr"), py::arg("indices"), py::arg("data"),
           py::arg("scale") = 1.0)
      .def("update_dense", &Sketch::update_dense, py::arg("D"), py::arg("scale") = 1.0)
      .def("update_dense_block", &Sketch::update_dense_block, py::arg("D"),
           py::arg("row_offset") = 0, py::arg("col_offset") = 0, py::arg("scale") = 1.0)
      .def("merge", &Sketch::merge, py::arg("other"))
      .def("merge_from_buffer", &Sketch::merge_from_buffer, py::arg("buf"))
      .def("clear", &Sketch::clear)
      .def("set_state", &Sketch::set_state, py::arg("yt"), py::arg("w"))
      .def("finalize",
           [](const Sketch& s, Index k, py::object rcond_obj) {
             double rcond = -1.0;
             if (!rcond_obj.is_none()) {
               rcond = rcond_obj.cast<double>();
               if (!std::isfinite(rcond) || rcond < 0.0)
                 throw std::invalid_argument("finalize: rcond must be finite and >= 0");
             }
             SvdResult r;
             {
               py::gil_scoped_release release;
               r = s.finalize(k, rcond, nullptr);
             }
             return py::make_tuple(r.U, r.S, r.V);
           },
           py::arg("k"), py::arg("rcond") = py::none())
      .def("finalize_with_diagnostics",
           [](const Sketch& s, Index k, py::object rcond_obj) {
             double rcond = -1.0;
             if (!rcond_obj.is_none()) {
               rcond = rcond_obj.cast<double>();
               if (!std::isfinite(rcond) || rcond < 0.0)
                 throw std::invalid_argument("finalize: rcond must be finite and >= 0");
             }
             SvdResult r;
             hsk::SketchDiagnostics diag;
             {
               py::gil_scoped_release release;
               r = s.finalize(k, rcond, &diag);
             }
             return py::make_tuple(r.U, r.S, r.V, diag.residual_frob, diag.cond_psi_q,
                                   diag.effective_rcond, diag.effective_rank);
           },
           py::arg("k"), py::arg("rcond") = py::none())
      .def("serialize", &Sketch::serialize)
      .def("serialize_into", &Sketch::serialize_into, py::arg("buf"))
      .def("load_from_buffer", &Sketch::load_from_buffer, py::arg("buf"))
      .def_static("deserialize_from_buffer", &Sketch::from_buffer, py::arg("buf"))
      .def_static("inspect_buffer", &Sketch::inspect, py::arg("buf"));

  mod.def("rsvd_coo",
          [](Index m, Index n, const IdxArr& r, const IdxArr& c, const ValArr& v, Index rank, Index oversample,
             int power_iters, double c_factor, std::uint64_t seed) {
            SpMat A = coo_to_sparse(m, n, r, c, v);
            SvdResult res;
            double cert;
            {
              py::gil_scoped_release release;
              res = hsk::rsvd(A, make_opts(rank, oversample, power_iters, c_factor, seed));
              cert = hsk::residual_norm_estimate(A, res.U);
            }
            return py::make_tuple(res.U, res.S, res.V, cert);
          });

  mod.def("rsvd_csr", &rsvd_csr_dispatch, py::arg("m"), py::arg("n"), py::arg("indptr"),
          py::arg("indices"), py::arg("data"), py::arg("rank"), py::arg("oversample") = 10,
          py::arg("power_iters") = 1, py::arg("c_factor") = 8.0, py::arg("seed") = 42);

  mod.def("rsvd_dense", &rsvd_dense_dispatch, py::arg("A"), py::arg("rank"),
          py::arg("oversample") = 10, py::arg("power_iters") = 1, py::arg("c_factor") = 8.0,
          py::arg("seed") = 42);

  mod.def("block_krylov_csr", &block_krylov_csr_dispatch, py::arg("m"), py::arg("n"),
          py::arg("indptr"), py::arg("indices"), py::arg("data"), py::arg("rank"),
          py::arg("oversample") = 10, py::arg("power_iters") = 2,
          py::arg("method") = "krylov", py::arg("test_matrix") = "gaussian",
          py::arg("c_factor") = 8.0, py::arg("seed") = 42, py::arg("compute_u") = true,
          py::arg("seed_v") = py::none());

  mod.def("block_krylov_dense", &block_krylov_dense_dispatch, py::arg("A"), py::arg("rank"),
          py::arg("oversample") = 10, py::arg("power_iters") = 2,
          py::arg("method") = "krylov", py::arg("test_matrix") = "gaussian",
          py::arg("c_factor") = 8.0, py::arg("seed") = 42, py::arg("compute_u") = true,
          py::arg("seed_v") = py::none());

  mod.def("csr_fused_ata", &csr_fused_ata_dispatch, py::arg("m_rows"), py::arg("n_cols"),
          py::arg("indptr"), py::arg("indices"), py::arg("data"), py::arg("Q"),
          py::arg("Z_accum"), py::arg("compute_frob") = false);

  mod.def("dense_fused_ata", &dense_fused_ata_dispatch, py::arg("A_tile"), py::arg("Q"),
          py::arg("Z_accum"), py::arg("compute_frob") = false);

  mod.def("csr_matmul", &csr_matmul_dispatch, py::arg("m_rows"), py::arg("n_cols"),
          py::arg("indptr"), py::arg("indices"), py::arg("data"), py::arg("B"),
          py::arg("transpose") = false);

  mod.def("dense_matmul", &dense_matmul_dispatch, py::arg("A_tile"), py::arg("B"),
          py::arg("transpose") = false);

  mod.def("nystrom_fit", &nystrom_fit_py, py::arg("X"), py::arg("kernel") = "rbf",
          py::arg("gamma") = 0.05, py::arg("rank") = 64, py::arg("oversample") = 16,
          py::arg("power_iters") = 0, py::arg("shift_eps") = 1e-12,
          py::arg("seed") = static_cast<std::uint64_t>(42), py::arg("k_tile") = 1024);

  mod.def("nystrom_pcg", &nystrom_pcg_py, py::arg("X"), py::arg("kernel"), py::arg("gamma"),
          py::arg("lam"), py::arg("B"), py::arg("U") = py::none(), py::arg("Lambda") = py::none(),
          py::arg("tol") = 1e-8, py::arg("max_iters") = 200, py::arg("k_tile") = 1024);

  mod.def("kernel_matmul", &kernel_matmul_py, py::arg("X_A"), py::arg("Omega"),
          py::arg("X_B") = py::none(), py::arg("kernel") = "rbf", py::arg("gamma") = 0.05,
          py::arg("k_tile") = 1024);

  mod.def("kernel_predict", &kernel_predict_py, py::arg("X_test"), py::arg("X_train"),
          py::arg("kernel"), py::arg("gamma"), py::arg("alpha"), py::arg("k_tile") = 1024);
}