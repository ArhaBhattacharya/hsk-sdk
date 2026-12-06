// native/cuda_bindings.cu : optional pybind11 module `hsk_cuda` (built only with -DHSK_BUILD_CUDA=ON).
//
// Inputs may be host NumPy arrays (uploaded once) or device arrays exposing
// `__cuda_array_interface__` (CuPy, Numba, PyTorch CUDA tensors) — those are consumed zero-copy.
// DLPack capsules are accepted via objects that implement `__cuda_array_interface__` or by
// converting with `cupy.from_dlpack(...)` first (no extra copy). Results are returned as host
// NumPy arrays (mirroring hsk_native), except `*_device` getters that expose
// `__cuda_array_interface__` views of live sketch state.
//
// Exceptions: std::out_of_range -> IndexError, std::invalid_argument / std::length_error ->
// ValueError, std::runtime_error -> RuntimeError (pybind11 default translators). The module is
// GIL-requiring (never declares py::mod_gil_not_used()).
#include <pybind11/eigen.h>
#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "hsk_cuda.cuh"

namespace py = pybind11;
using namespace hsk_cuda;

namespace {

using MatrixD = Eigen::MatrixXd;

// ---------------------------------------------------------------------------
// Device argument: either borrowed (__cuda_array_interface__) or owned (uploaded from host).
// ---------------------------------------------------------------------------
struct DevArg {
  void* ptr = nullptr;
  std::vector<std::int64_t> shape;
  std::vector<std::int64_t> strides_elems;  // element strides (C-order computed if absent)
  std::string typestr;                      // e.g. "<f8", "<f4", "<i4", "<i8"
  std::shared_ptr<void> owned;              // cudaFree deleter when uploaded
  py::object keepalive;

  std::int64_t numel() const {
    std::int64_t c = 1;
    for (auto s : shape) c *= s;
    return c;
  }
};

std::size_t itemsize_of(const std::string& ts) {
  if (ts.size() < 3) throw std::invalid_argument("unsupported array typestr: " + ts);
  return static_cast<std::size_t>(std::stoi(ts.substr(2)));
}

DevArg from_cuda_iface(const py::object& obj) {
  py::dict ai = obj.attr("__cuda_array_interface__").cast<py::dict>();
  DevArg a;
  a.typestr = ai["typestr"].cast<std::string>();
  for (auto s : ai["shape"].cast<py::tuple>()) a.shape.push_back(s.cast<std::int64_t>());
  py::tuple data = ai["data"].cast<py::tuple>();
  a.ptr = reinterpret_cast<void*>(data[0].cast<std::uintptr_t>());
  const std::size_t isz = itemsize_of(a.typestr);
  if (ai.contains("strides") && !ai["strides"].is_none()) {
    for (auto s : ai["strides"].cast<py::tuple>()) {
      const std::int64_t b = s.cast<std::int64_t>();
      if (b % static_cast<std::int64_t>(isz) != 0)
        throw std::invalid_argument("device array strides must be multiples of the itemsize");
      a.strides_elems.push_back(b / static_cast<std::int64_t>(isz));
    }
  } else {
    a.strides_elems.assign(a.shape.size(), 1);
    for (int i = static_cast<int>(a.shape.size()) - 2; i >= 0; --i)
      a.strides_elems[i] = a.strides_elems[i + 1] * a.shape[i + 1];
  }
  a.keepalive = obj;
  return a;
}

template <typename T>
DevArg upload(const py::array_t<T, py::array::c_style | py::array::forcecast>& h) {
  DevArg a;
  for (py::ssize_t i = 0; i < h.ndim(); ++i) a.shape.push_back(h.shape(i));
  a.strides_elems.assign(a.shape.size(), 1);
  for (int i = static_cast<int>(a.shape.size()) - 2; i >= 0; --i)
    a.strides_elems[i] = a.strides_elems[i + 1] * a.shape[i + 1];
  a.typestr = py::str(py::dtype::of<T>().attr("str")).cast<std::string>();
  const std::size_t bytes = sizeof(T) * static_cast<std::size_t>(std::max<std::int64_t>(1, a.numel()));
  void* p = nullptr;
  HSK_CUDA_CHECK(cudaMalloc(&p, bytes));
  a.owned = std::shared_ptr<void>(p, [](void* q) { cudaFree(q); });
  a.ptr = p;
  if (a.numel() > 0)
    HSK_CUDA_CHECK(cudaMemcpy(p, h.data(), sizeof(T) * static_cast<std::size_t>(a.numel()),
                              cudaMemcpyHostToDevice));
  return a;
}

bool has_cai(const py::object& o) { return py::hasattr(o, "__cuda_array_interface__"); }

// Host arrays keep their dtype when it is one of the supported kinds; otherwise cast.
DevArg to_device_index(const py::object& o) {
  if (has_cai(o)) return from_cuda_iface(o);
  py::array a = py::array::ensure(o);
  if (!a) throw std::invalid_argument("expected an array");
  const char k = a.dtype().kind();
  if (k != 'i' && k != 'u') throw py::type_error("index arrays must be integer");
  if (a.dtype().is(py::dtype::of<std::int32_t>()))
    return upload<std::int32_t>(a.cast<py::array_t<std::int32_t, py::array::c_style | py::array::forcecast>>());
  return upload<std::int64_t>(a.cast<py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>>());
}

DevArg to_device_value(const py::object& o) {
  if (has_cai(o)) return from_cuda_iface(o);
  py::array a = py::array::ensure(o);
  if (!a) throw std::invalid_argument("expected an array");
  if (a.dtype().is(py::dtype::of<float>()))
    return upload<float>(a.cast<py::array_t<float, py::array::c_style | py::array::forcecast>>());
  return upload<double>(a.cast<py::array_t<double, py::array::c_style | py::array::forcecast>>());
}

DevArg to_device_f64(const py::object& o) {
  if (has_cai(o)) {
    DevArg a = from_cuda_iface(o);
    if (a.typestr.substr(1) != "f8") throw std::invalid_argument("device array must be float64");
    return a;
  }
  return upload<double>(o.cast<py::array_t<double, py::array::c_style | py::array::forcecast>>());
}

bool is_i32(const DevArg& a) { return a.typestr.substr(1) == "i4"; }
bool is_i64(const DevArg& a) { return a.typestr.substr(1) == "i8"; }
bool is_f32(const DevArg& a) { return a.typestr.substr(1) == "f4"; }
bool is_f64(const DevArg& a) { return a.typestr.substr(1) == "f8"; }

void require_contig_1d(const DevArg& a, const char* name) {
  if (a.shape.size() != 1) throw std::invalid_argument(std::string(name) + " must be 1-D");
  if (a.shape[0] > 1 && a.strides_elems[0] != 1)
    throw std::invalid_argument(std::string(name) + " must be contiguous");
}

MatrixD download(const double* d, std::int64_t rows, std::int64_t cols) {
  MatrixD M(rows, cols);
  if (rows * cols > 0)
    HSK_CUDA_CHECK(cudaMemcpy(M.data(), d, sizeof(double) * static_cast<std::size_t>(rows * cols),
                              cudaMemcpyDeviceToHost));
  return M;
}

Eigen::VectorXd download_vec(const double* d, std::int64_t n) {
  Eigen::VectorXd v(n);
  if (n > 0) HSK_CUDA_CHECK(cudaMemcpy(v.data(), d, sizeof(double) * n, cudaMemcpyDeviceToHost));
  return v;
}

py::tuple svd_to_host(const SvdResultGpu& r, bool with_u) {
  py::object U = with_u && r.d_U ? py::cast(download(r.d_U, r.m, r.k)) : py::none();
  return py::make_tuple(U, download_vec(r.d_S, r.k), download(r.d_V, r.n, r.k));
}

py::dict cai_view(const double* p, std::int64_t rows, std::int64_t cols) {
  // Fortran-ordered read-only device view.
  py::dict d;
  d["shape"] = py::make_tuple(rows, cols);
  d["typestr"] = "<f8";
  d["data"] = py::make_tuple(reinterpret_cast<std::uintptr_t>(p), true);
  d["strides"] = py::make_tuple(8, 8 * rows);
  d["version"] = 3;
  return d;
}

// ---------------------------------------------------------------------------
// GpuStreamingSketch wrappers
// ---------------------------------------------------------------------------
void gpu_update_coo(GpuStreamingSketch& s, py::object rows, py::object cols, py::object vals, double scale) {
  DevArg R = to_device_index(rows), C = to_device_index(cols), V = to_device_value(vals);
  require_contig_1d(R, "rows"); require_contig_1d(C, "cols"); require_contig_1d(V, "vals");
  if (R.shape[0] != C.shape[0] || R.shape[0] != V.shape[0])
    throw std::invalid_argument("rows/cols/vals must be 1-D arrays of equal length");
  const std::size_t nnz = static_cast<std::size_t>(V.shape[0]);
  if (R.typestr != C.typestr) {  // normalize mixed index dtypes to int64 (host path only)
    throw std::invalid_argument("rows and cols must share an index dtype");
  }
  auto run_vals = [&](auto* rp, auto* cp) {
    if (is_f32(V)) s.update_coo(rp, cp, static_cast<const float*>(V.ptr), nnz, scale);
    else if (is_f64(V)) s.update_coo(rp, cp, static_cast<const double*>(V.ptr), nnz, scale);
    else throw std::invalid_argument("vals must be float32 or float64");
  };
  if (is_i32(R)) run_vals(static_cast<const std::int32_t*>(R.ptr), static_cast<const std::int32_t*>(C.ptr));
  else if (is_i64(R)) run_vals(static_cast<const std::int64_t*>(R.ptr), static_cast<const std::int64_t*>(C.ptr));
  else throw std::invalid_argument("rows/cols must be int32 or int64");
  HSK_CUDA_CHECK(cudaDeviceSynchronize());
}

void gpu_update_csr(GpuStreamingSketch& s, py::object indptr, py::object indices, py::object data, double scale) {
  DevArg P = to_device_index(indptr), I = to_device_index(indices), D = to_device_value(data);
  require_contig_1d(P, "indptr"); require_contig_1d(I, "indices"); require_contig_1d(D, "data");
  if (P.shape[0] != static_cast<std::int64_t>(s.m()) + 1)
    throw std::invalid_argument("CSR indptr length must equal m + 1");
  if (I.shape[0] != D.shape[0]) throw std::invalid_argument("CSR indices and data must have equal length");
  if (P.typestr != I.typestr) throw std::invalid_argument("indptr and indices must share an index dtype");
  const std::size_t nnz = static_cast<std::size_t>(D.shape[0]);
  auto run_vals = [&](auto* pp, auto* ip) {
    if (is_f32(D)) s.update_csr(pp, ip, static_cast<const float*>(D.ptr), nnz, scale);
    else if (is_f64(D)) s.update_csr(pp, ip, static_cast<const double*>(D.ptr), nnz, scale);
    else throw std::invalid_argument("data must be float32 or float64");
  };
  if (is_i32(P)) run_vals(static_cast<const std::int32_t*>(P.ptr), static_cast<const std::int32_t*>(I.ptr));
  else if (is_i64(P)) run_vals(static_cast<const std::int64_t*>(P.ptr), static_cast<const std::int64_t*>(I.ptr));
  else throw std::invalid_argument("indptr/indices must be int32 or int64");
  HSK_CUDA_CHECK(cudaDeviceSynchronize());
}

void gpu_update_dense_block(GpuStreamingSketch& s, py::object D_obj, std::int64_t r0, std::int64_t c0, double scale) {
  DevArg D = to_device_value(D_obj);
  if (D.shape.size() != 2) throw std::invalid_argument("update_dense_block: expected a 2-D array");
  if (is_f32(D))
    s.update_dense_block(static_cast<const float*>(D.ptr), D.shape[0], D.shape[1],
                         D.strides_elems[0], D.strides_elems[1], r0, c0, scale);
  else if (is_f64(D))
    s.update_dense_block(static_cast<const double*>(D.ptr), D.shape[0], D.shape[1],
                         D.strides_elems[0], D.strides_elems[1], r0, c0, scale);
  else
    throw std::invalid_argument("update_dense_block: dtype must be float32 or float64");
  HSK_CUDA_CHECK(cudaDeviceSynchronize());
}

struct HostBuf {
  py::buffer_info info;
  const std::uint8_t* data;
  std::size_t size;
  explicit HostBuf(const py::buffer& b) : info(b.request()) {
    if (info.ndim != 1 || info.strides[0] != info.itemsize)
      throw std::invalid_argument("expected a contiguous 1-D byte buffer");
    data = static_cast<const std::uint8_t*>(info.ptr);
    size = static_cast<std::size_t>(info.size) * static_cast<std::size_t>(info.itemsize);
  }
};

// ---------------------------------------------------------------------------
// Nystrom / PCG wrappers (feature matrices row-major float64)
// ---------------------------------------------------------------------------
KernelType parse_kernel(const std::string& k) {
  if (k == "rbf") return KernelType::RBF;
  if (k == "linear") return KernelType::Linear;
  if (k == "cosine") return KernelType::Cosine;
  throw std::invalid_argument("kernel must be 'rbf', 'linear', or 'cosine'");
}

DevArg feat(const py::object& X, const char* name) {
  DevArg a = to_device_f64(X);
  if (a.shape.size() != 2 || a.shape[0] < 1 || a.shape[1] < 1)
    throw std::invalid_argument(std::string(name) + " must be a non-empty 2-D array");
  if (a.strides_elems[1] != 1 || a.strides_elems[0] != a.shape[1])
    throw std::invalid_argument(std::string(name) + " must be C-contiguous (row-major)");
  return a;
}

DevArg colmajor_upload(const Eigen::Ref<const MatrixD>& M) {
  DevArg a;
  a.shape = {M.rows(), M.cols()};
  a.strides_elems = {1, M.rows()};
  a.typestr = "<f8";
  const std::size_t bytes = sizeof(double) * static_cast<std::size_t>(std::max<Eigen::Index>(1, M.size()));
  void* p = nullptr;
  HSK_CUDA_CHECK(cudaMalloc(&p, bytes));
  a.owned = std::shared_ptr<void>(p, [](void* q) { cudaFree(q); });
  a.ptr = p;
  MatrixD tmp = M;  // contiguous col-major
  if (tmp.size() > 0)
    HSK_CUDA_CHECK(cudaMemcpy(p, tmp.data(), sizeof(double) * tmp.size(), cudaMemcpyHostToDevice));
  return a;
}

py::tuple nystrom_fit_py(py::object X, const std::string& kernel, double gamma, int rank, int oversample,
                         int power_iters, double shift_eps, std::uint64_t seed, int k_tile) {
  DevArg Xd = feat(X, "X");
  NystromConfig cfg;
  cfg.kernel = parse_kernel(kernel);
  cfg.gamma = gamma; cfg.rank = rank; cfg.oversample = oversample;
  cfg.power_iters = power_iters; cfg.shift_eps = shift_eps; cfg.seed = seed;
  if (power_iters < 0 || !std::isfinite(shift_eps) || shift_eps < 0.0)
    throw std::invalid_argument("implicit_nystrom_fit: power_iters >= 0 and finite shift_eps >= 0 required");
  ImplicitKernelWorkspace ws;
  ws.kTile = k_tile;
  NystromFactorsGpu f = implicit_nystrom_fit(static_cast<const double*>(Xd.ptr),
                                             static_cast<int>(Xd.shape[0]), static_cast<int>(Xd.shape[1]),
                                             cfg, 0, nullptr, &ws);
  HSK_CUDA_CHECK(cudaDeviceSynchronize());
  return py::make_tuple(download(f.d_U, f.n, f.k), download_vec(f.d_Lambda, f.k), f.shift_used);
}

py::tuple nystrom_pcg_py(py::object X, const std::string& kernel, double gamma, double lam,
                         const Eigen::Ref<const MatrixD>& B, py::object U_obj, py::object L_obj,
                         double tol, int max_iters, int k_tile) {
  DevArg Xd = feat(X, "X");
  const int n = static_cast<int>(Xd.shape[0]);
  if (B.rows() != n || B.cols() < 1) throw std::invalid_argument("nystrom_pcg: B must be n x num_rhs");
  DevArg Bd = colmajor_upload(B);
  NystromFactorsGpu fac;
  DevArg Ud, Ld;
  const bool has_u = !U_obj.is_none();
  if (has_u) {
    MatrixD U = U_obj.cast<MatrixD>();
    Eigen::VectorXd L = L_obj.cast<Eigen::VectorXd>();
    if (U.rows() != n || L.size() != U.cols())
      throw std::invalid_argument("nystrom_pcg: factors do not match X");
    Ud = colmajor_upload(U);
    Ld = colmajor_upload(L);
    fac.d_U = static_cast<double*>(Ud.ptr);       // borrowed; released below before destruction
    fac.d_Lambda = static_cast<double*>(Ld.ptr);
    fac.n = n; fac.k = static_cast<int>(U.cols());
  }
  struct Unborrow { NystromFactorsGpu& f; ~Unborrow() { f.d_U = nullptr; f.d_Lambda = nullptr; } } ub{fac};
  DeviceBuf<double> d_alpha(static_cast<std::size_t>(n) * static_cast<std::size_t>(B.cols()));
  ImplicitKernelWorkspace ws;
  PcgResult r = nystrom_pcg_solve_batched(parse_kernel(kernel), static_cast<const double*>(Xd.ptr), n,
                                          static_cast<int>(Xd.shape[1]), gamma, lam,
                                          static_cast<const double*>(Bd.ptr), static_cast<int>(B.cols()),
                                          d_alpha.get(), has_u ? &fac : nullptr, tol, max_iters, k_tile,
                                          0, nullptr, &ws);
  HSK_CUDA_CHECK(cudaDeviceSynchronize());
  return py::make_tuple(download(d_alpha.get(), n, B.cols()), r.iters, r.rel_residual,
                        r.col_iters, r.col_rel_residual);
}

MatrixD kernel_matmul_py(py::object XA, const Eigen::Ref<const MatrixD>& Om, py::object XB,
                         const std::string& kernel, double gamma, int k_tile) {
  DevArg A = feat(XA, "X_A");
  DevArg Bf = XB.is_none() ? A : feat(XB, "X_B");
  if (Bf.shape[1] != A.shape[1]) throw std::invalid_argument("kernel_matmul: feature dims differ");
  if (Om.rows() != Bf.shape[0]) throw std::invalid_argument("kernel_matmul: Omega rows must equal X_B rows");
  DevArg Od = colmajor_upload(Om);
  DeviceBuf<double> d_Y(static_cast<std::size_t>(A.shape[0]) * static_cast<std::size_t>(Om.cols()));
  ImplicitKernelWorkspace ws;
  ws.kTile = k_tile;
  CudaContext ctx;
  implicit_kernel_matmul(ctx.blas, parse_kernel(kernel), static_cast<const double*>(A.ptr),
                         static_cast<int>(A.shape[0]), static_cast<const double*>(Bf.ptr),
                         static_cast<int>(Bf.shape[0]), static_cast<int>(A.shape[1]), gamma,
                         static_cast<const double*>(Od.ptr), static_cast<int>(Om.cols()), d_Y.get(), 0, &ws);
  HSK_CUDA_CHECK(cudaDeviceSynchronize());
  return download(d_Y.get(), A.shape[0], Om.cols());
}

MatrixD kernel_predict_py(py::object Xt, py::object Xr, const std::string& kernel, double gamma,
                          const Eigen::Ref<const MatrixD>& alpha, int k_tile) {
  DevArg T = feat(Xt, "X_test");
  DevArg R = feat(Xr, "X_train");
  if (alpha.rows() != R.shape[0]) throw std::invalid_argument("alpha rows must equal n_train");
  return kernel_matmul_py(Xt, alpha, Xr, kernel, gamma, k_tile);
}

// ---------------------------------------------------------------------------
// pipelined_block_krylov_svd: host matrix (pinned tiles) or ring-buffer callback
// ---------------------------------------------------------------------------
BlockKrylovConfig make_cfg(int rank, int oversample, int power_iters, const std::string& method,
                           std::uint64_t seed, bool compute_u) {
  if (method != "krylov" && method != "subspace")
    throw std::invalid_argument("method must be 'krylov' or 'subspace'");
  BlockKrylovConfig c;
  c.rank = rank; c.oversample = oversample; c.krylov_steps = power_iters;
  c.use_krylov = (method == "krylov"); c.compute_U = compute_u; c.seed = seed;
  return c;
}

py::tuple pbk_dense_py(py::array_t<double, py::array::c_style | py::array::forcecast> A, int rank,
                       int oversample, int power_iters, const std::string& method, std::uint64_t seed,
                       bool compute_u, int tile_rows) {
  if (A.ndim() != 2) throw std::invalid_argument("A must be 2-D");
  const int m = static_cast<int>(A.shape(0)), n = static_cast<int>(A.shape(1));
  for (py::ssize_t i = 0; i < A.size(); ++i)
    if (!std::isfinite(A.data()[i])) throw std::invalid_argument("A: non-finite values");
  const double* src = A.data();
  BlockKrylovConfig cfg = make_cfg(rank, oversample, power_iters, method, seed, compute_u);
  SvdResultGpu r;
  {
    py::gil_scoped_release release;
    r = pipelined_block_krylov_svd(m, n, tile_rows,
        [&](int, int row_off, int rows, double* dst) {
          std::memcpy(dst, src + static_cast<std::size_t>(row_off) * n, sizeof(double) * rows * static_cast<std::size_t>(n));
        }, cfg);
  }
  return svd_to_host(r, compute_u);
}

// Python callback: fill(tile_idx, row_offset, rows) -> array (rows x n) float64.
py::tuple pbk_stream_py(int m, int n, int tile_rows, py::function fill, int rank, int oversample,
                        int power_iters, const std::string& method, std::uint64_t seed, bool compute_u) {
  BlockKrylovConfig cfg = make_cfg(rank, oversample, power_iters, method, seed, compute_u);
  SvdResultGpu r = pipelined_block_krylov_svd(m, n, tile_rows,
      [&](int t, int row_off, int rows, double* dst) {
        py::array_t<double, py::array::c_style | py::array::forcecast> blk = fill(t, row_off, rows);
        if (blk.ndim() != 2 || blk.shape(0) != rows || blk.shape(1) != n)
          throw std::invalid_argument("fill callback returned a tile of the wrong shape");
        for (py::ssize_t i = 0; i < blk.size(); ++i)
          if (!std::isfinite(blk.data()[i])) throw std::invalid_argument("fill callback: non-finite values");
        std::memcpy(dst, blk.data(), sizeof(double) * static_cast<std::size_t>(blk.size()));
      }, cfg);
  return svd_to_host(r, compute_u);
}

}  // namespace

PYBIND11_MODULE(hsk_cuda, mod) {
  mod.doc() = "FP64 CUDA engine for hsk-sdk (HSK1-compatible GPU sketches, Block Krylov, Nystrom/PCG)";

  mod.def("device_count", []() {
    int c = 0;
    HSK_CUDA_CHECK(cudaGetDeviceCount(&c));
    return c;
  });

  py::class_<GpuStreamingSketch>(mod, "GpuStreamingSketch")
      .def(py::init<int, int, int, int, double, double, std::uint64_t>(), py::arg("m"), py::arg("n"),
           py::arg("rank"), py::arg("oversample") = 10, py::arg("core_factor") = 4.0,
           py::arg("c_factor") = 8.0, py::arg("seed") = static_cast<std::uint64_t>(0xC0FFEEULL))
      .def_property_readonly("m", &GpuStreamingSketch::m)
      .def_property_readonly("n", &GpuStreamingSketch::n)
      .def_property_readonly("rank", &GpuStreamingSketch::rank)
      .def_property_readonly("oversample", &GpuStreamingSketch::oversample)
      .def_property_readonly("core_factor", &GpuStreamingSketch::core_factor)
      .def_property_readonly("c_factor", &GpuStreamingSketch::c_factor)
      .def_property_readonly("seed", &GpuStreamingSketch::seed)
      .def_property_readonly("sketch_rank", &GpuStreamingSketch::l)
      .def_property_readonly("core_size", &GpuStreamingSketch::s)
      .def_property_readonly("blob_size", &GpuStreamingSketch::blob_size)
      .def_property_readonly("yt", [](const GpuStreamingSketch& s) { return download(s.d_yt(), s.l(), s.m()); })
      .def_property_readonly("w", [](const GpuStreamingSketch& s) { return download(s.d_w(), s.s(), s.n()); })
      .def_property_readonly("yt_cuda_array_interface",
                             [](const GpuStreamingSketch& s) { return cai_view(s.d_yt(), s.l(), s.m()); })
      .def_property_readonly("w_cuda_array_interface",
                             [](const GpuStreamingSketch& s) { return cai_view(s.d_w(), s.s(), s.n()); })
      .def("clear", [](GpuStreamingSketch& s) { s.clear(); HSK_CUDA_CHECK(cudaDeviceSynchronize()); })
      .def("update_coo", &gpu_update_coo, py::arg("rows"), py::arg("cols"), py::arg("vals"), py::arg("scale") = 1.0)
      .def("update_csr", &gpu_update_csr, py::arg("indptr"), py::arg("indices"), py::arg("data"), py::arg("scale") = 1.0)
      .def("update_dense_block", &gpu_update_dense_block, py::arg("D"), py::arg("row_offset") = 0,
           py::arg("col_offset") = 0, py::arg("scale") = 1.0)
      .def("update_dense", [](GpuStreamingSketch& s, py::object D, double scale) {
             gpu_update_dense_block(s, D, 0, 0, scale);
           }, py::arg("D"), py::arg("scale") = 1.0)
      .def("merge", [](GpuStreamingSketch& s, const GpuStreamingSketch& o) { s.merge(o); }, py::arg("other"))
      .def("merge_bytes", [](GpuStreamingSketch& s, const py::buffer& b) {
             HostBuf v(b); s.merge_bytes(v.data, v.size);
           }, py::arg("buf"))
      .def("load_bytes", [](GpuStreamingSketch& s, const py::buffer& b) {
             HostBuf v(b); s.load_bytes(v.data, v.size);
           }, py::arg("buf"))
      .def("serialize", [](const GpuStreamingSketch& s) {
             std::vector<std::uint8_t> blob = s.serialize_hsk1();
             return py::bytes(reinterpret_cast<const char*>(blob.data()), blob.size());
           })
      .def_static("deserialize", [](const py::buffer& b) {
             HostBuf v(b);
             return std::make_unique<GpuStreamingSketch>(GpuStreamingSketch::deserialize_hsk1(v.data, v.size));
           }, py::arg("buf"))
      .def("finalize_with_diagnostics", [](const GpuStreamingSketch& s, int k, py::object rcond_obj) {
             double rcond = -1.0;
             if (!rcond_obj.is_none()) {
               rcond = rcond_obj.cast<double>();
               if (!std::isfinite(rcond) || rcond < 0.0)
                 throw std::invalid_argument("finalize: rcond must be finite and >= 0");
             }
             SketchDiagnostics d;
             SvdResultGpu r = s.finalize(k, 0, nullptr, rcond, &d);
             py::tuple usv = svd_to_host(r, true);
             return py::make_tuple(usv[0], usv[1], usv[2], d.residual_frob, d.cond_psi_q,
                                   d.effective_rcond, d.effective_rank);
           }, py::arg("k"), py::arg("rcond") = py::none());

  mod.def("pipelined_block_krylov_dense", &pbk_dense_py, py::arg("A"), py::arg("rank"),
          py::arg("oversample") = 10, py::arg("power_iters") = 2, py::arg("method") = "krylov",
          py::arg("seed") = 42, py::arg("compute_u") = true, py::arg("tile_rows") = 4096);
  mod.def("pipelined_block_krylov_stream", &pbk_stream_py, py::arg("m"), py::arg("n"),
          py::arg("tile_rows"), py::arg("fill"), py::arg("rank"), py::arg("oversample") = 10,
          py::arg("power_iters") = 2, py::arg("method") = "krylov", py::arg("seed") = 42,
          py::arg("compute_u") = true);

  mod.def("nystrom_fit", &nystrom_fit_py, py::arg("X"), py::arg("kernel") = "rbf", py::arg("gamma") = 0.05,
          py::arg("rank") = 64, py::arg("oversample") = 16, py::arg("power_iters") = 0,
          py::arg("shift_eps") = 1e-12, py::arg("seed") = 42, py::arg("k_tile") = 1024);
  mod.def("nystrom_pcg", &nystrom_pcg_py, py::arg("X"), py::arg("kernel"), py::arg("gamma"), py::arg("lam"),
          py::arg("B"), py::arg("U") = py::none(), py::arg("Lambda") = py::none(), py::arg("tol") = 1e-8,
          py::arg("max_iters") = 200, py::arg("k_tile") = 1024);
  mod.def("kernel_matmul", &kernel_matmul_py, py::arg("X_A"), py::arg("Omega"), py::arg("X_B") = py::none(),
          py::arg("kernel") = "rbf", py::arg("gamma") = 0.05, py::arg("k_tile") = 1024);
  mod.def("kernel_predict", &kernel_predict_py, py::arg("X_test"), py::arg("X_train"), py::arg("kernel"),
          py::arg("gamma"), py::arg("alpha"), py::arg("k_tile") = 1024);
}
