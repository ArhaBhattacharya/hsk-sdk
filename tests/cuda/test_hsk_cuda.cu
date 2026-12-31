// tests/cuda/test_hsk_cuda.cu : self-contained GPU test for native/hsk_cuda.cuh (run on Modal T4).
//   nvcc -std=c++17 -O3 -arch=sm_75 -DEIGEN_NO_CUDA -I native -isystem EIGEN_DIR
//        tests/cuda/test_hsk_cuda.cu -o test_hsk_cuda -lcublas -lcusolver -lcusparse
// Checks CPU (hybrid_sketch.hpp / nystrom_cpu.hpp) <-> GPU (hsk_cuda.cuh) parity with explicit
// cudaDeviceSynchronize() timing brackets.
#include "hybrid_sketch.hpp"
#include "nystrom_cpu.hpp"
#include "hsk_cuda.cuh"

#include <chrono>
#include <cstdio>
#include <iostream>

#define CHECK(cond)                                                                    \
  do {                                                                                 \
    if (!(cond)) {                                                                     \
      std::cerr << "CHECK FAILED " << __FILE__ << ":" << __LINE__ << ": " #cond "\n";  \
      return 1;                                                                        \
    }                                                                                  \
  } while (0)

template <class Exc, class Fn>
bool throws_type(Fn&& fn) {
  try { fn(); } catch (const Exc&) { return true; } catch (...) { return false; }
  return false;
}

using hsk::Index;
using hsk::MatrixXd;
using RowMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

template <class T>
T* to_dev(const T* h, std::size_t n) {
  T* d = nullptr;
  HSK_CUDA_CHECK(cudaMalloc(&d, sizeof(T) * std::max<std::size_t>(1, n)));
  if (n) HSK_CUDA_CHECK(cudaMemcpy(d, h, sizeof(T) * n, cudaMemcpyHostToDevice));
  return d;
}
MatrixXd from_dev(const double* d, Index r, Index c) {
  MatrixXd M(r, c);
  HSK_CUDA_CHECK(cudaMemcpy(M.data(), d, sizeof(double) * r * c, cudaMemcpyDeviceToHost));
  return M;
}

struct Timer {
  const char* name;
  std::chrono::high_resolution_clock::time_point t0;
  explicit Timer(const char* n) : name(n) {
    cudaDeviceSynchronize();
    t0 = std::chrono::high_resolution_clock::now();
  }
  ~Timer() {
    cudaDeviceSynchronize();
    const double ms = std::chrono::duration<double, std::milli>(
        std::chrono::high_resolution_clock::now() - t0).count();
    std::printf("  [time] %-34s %9.3f ms\n", name, ms);
  }
};

double max_abs(const MatrixXd& A) { return A.size() ? A.cwiseAbs().maxCoeff() : 0.0; }

namespace {

template <typename Derived>
auto upload(const Eigen::PlainObjectBase<Derived>& host) {
  using T = typename Derived::Scalar;
  const auto count = static_cast<std::size_t>(host.size());
  hsk_cuda::DeviceBuf<T> device(count);
  HSK_CUDA_CHECK(cudaMemcpy(device.get(), host.data(), count * sizeof(T), cudaMemcpyHostToDevice));
  return device;
}

template <typename Host, typename T>
Host download(const T* device, int rows, int cols, cudaStream_t stream = 0) {
  Host host(rows, cols);
  HSK_CUDA_CHECK(cudaMemcpyAsync(host.data(), device, sizeof(T) * static_cast<std::size_t>(host.size()),
                                 cudaMemcpyDeviceToHost, stream));
  HSK_CUDA_CHECK(cudaStreamSynchronize(stream));
  return host;
}

template <typename T>
using TestRowMat = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

template <typename T>
using TestColMat = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>;

template <typename T>
MatrixXd gpu_matmul(hsk_cuda::CudaContext& ctx, hsk_cuda::KernelType kernel,
                    const RowMat& a, const RowMat& b, double gamma, const MatrixXd& omega) {
  const TestRowMat<T> a_t = a.cast<T>(), b_t = b.cast<T>();
  const TestColMat<T> omega_t = omega.cast<T>();
  auto da = upload(a_t), db = upload(b_t), dw = upload(omega_t);
  const int m = static_cast<int>(a.rows()), n = static_cast<int>(b.rows());
  const int d = static_cast<int>(a.cols()), l = static_cast<int>(omega.cols());
  hsk_cuda::DeviceBuf<T> dy(static_cast<std::size_t>(m) * l);
  hsk_cuda::ImplicitKernelWorkspace ws;
  ws.kTile = 4;  // Exercise partial tiles and repeated accumulation in the tiled path.
  hsk_cuda::implicit_kernel_matmul(kernel, da.get(), m, &a == &b ? da.get() : db.get(),
                                   n, d, gamma, dw.get(), l, dy.get(), 0, &ctx, &ws);
  return download<TestColMat<T>>(dy.get(), m, l).template cast<double>();
}

template <typename Matrix>
Matrix gaussian(int rows, int cols, std::uint64_t seed) {
  Matrix x(rows, cols);
  hsk::detail::fill_gaussian_splitmix64(x.data(), static_cast<std::size_t>(x.size()), seed);
  return x;
}

MatrixXd dense_rbf(const RowMat& a, const RowMat& b, double gamma) {
  MatrixXd k(a.rows(), b.rows());
  for (Index j = 0; j < b.rows(); ++j)
    for (Index i = 0; i < a.rows(); ++i)
      k(i, j) = gamma == 0.0 ? 1.0 : std::exp(-gamma * (a.row(i) - b.row(j)).squaredNorm());
  return k;
}

bool close_matrix(const MatrixXd& actual, const MatrixXd& expected, double tol) {
  return actual.allFinite() && expected.allFinite() &&
         max_abs(actual - expected) <= tol * std::max(1.0, max_abs(expected));
}

struct VjpGrads {
  MatrixXd a, b, omega;
  double gamma = 0.0;
};

template <typename T>
VjpGrads gpu_rbf_vjp(hsk_cuda::CudaContext& ctx, const RowMat& a, const RowMat& b,
                     const MatrixXd& omega, const MatrixXd& h, double gamma) {
  const bool self = &a == &b;
  const int m = static_cast<int>(a.rows()), n = static_cast<int>(b.rows());
  const int d = static_cast<int>(a.cols()), l = static_cast<int>(omega.cols());
  const TestRowMat<T> a_t = a.cast<T>(), b_t = b.cast<T>();
  const TestColMat<T> w_t = omega.cast<T>(), h_t = h.cast<T>();
  auto da = upload(a_t), db = upload(b_t), dw = upload(w_t), dh = upload(h_t);
  hsk_cuda::DeviceBuf<T> ga(static_cast<std::size_t>(m) * d);
  hsk_cuda::DeviceBuf<T> gb(self ? 0 : static_cast<std::size_t>(n) * d);
  hsk_cuda::DeviceBuf<T> gw(static_cast<std::size_t>(n) * l);
  hsk_cuda::DeviceBuf<double> gg(1);
  hsk_cuda::CudaStream stream;
  hsk_cuda::ImplicitKernelWorkspace ws;
  ws.kTile = 3;
  hsk_cuda::implicit_rbf_vjp_typed(ctx.blas, da.get(), m, self ? da.get() : db.get(), n, d,
                                  gamma, dw.get(), l, dh.get(), ga.get(), self ? ga.get() : gb.get(),
                                  gw.get(), gg.get(), stream, ws);
  VjpGrads result;
  result.a = download<TestRowMat<T>>(ga.get(), m, d, stream).template cast<double>();
  if (!self)
    result.b = download<TestRowMat<T>>(gb.get(), n, d, stream).template cast<double>();
  result.omega = download<TestColMat<T>>(gw.get(), n, l, stream).template cast<double>();
  result.gamma = download<MatrixXd>(gg.get(), 1, 1, stream)(0, 0);
  return result;
}

template <typename Matrix, typename Loss>
MatrixXd central_difference(Matrix& x, const Loss& loss, double step) {
  MatrixXd gradient(x.rows(), x.cols());
  for (Index j = 0; j < x.cols(); ++j) {
    for (Index i = 0; i < x.rows(); ++i) {
      const double old = x(i, j);
      x(i, j) = old + step;
      const double plus = loss();
      x(i, j) = old - step;
      const double minus = loss();
      x(i, j) = old;
      gradient(i, j) = (plus - minus) / (2.0 * step);
    }
  }
  return gradient;
}

hsk_cuda::CsrPinnedTiles pin_csr(const RowMat& a, int tile_rows) {
  std::vector<int> indptr{0}, indices;
  std::vector<double> values;
  for (Index i = 0; i < a.rows(); ++i) {
    for (Index j = 0; j < a.cols(); ++j) {
      if (a(i, j) == 0.0) continue;
      indices.push_back(static_cast<int>(j));
      values.push_back(a(i, j));
    }
    indptr.push_back(static_cast<int>(values.size()));
  }
  hsk_cuda::CsrPinnedTiles tiles;
  tiles.build_from_csr(static_cast<int>(a.rows()), static_cast<int>(a.cols()), tile_rows,
                       indptr.data(), indices.data(), values.data());
  return tiles;
}

int test_csr_block_krylov(hsk_cuda::CudaContext& ctx) {
  constexpr int rows = 35, cols = 17, rank = 2;
  RowMat a = gaussian<MatrixXd>(rows, rank, 501) * gaussian<MatrixXd>(rank, cols, 502);
  a.row(0).setZero();
  a.middleRows(6, 2).setZero();  // Empty rows on both sides of a tile boundary.
  a.row(rows - 1).setZero();
  const auto tiles = pin_csr(a, 7);
  const Eigen::RowVectorXd mean = a.colwise().mean();

  for (const bool centre : {false, true}) {
    MatrixXd ref = a;
    if (centre) ref.rowwise() -= mean;
    for (const int q : {0, 2}) {
      hsk_cuda::BlockKrylovConfig cfg;
      cfg.rank = rank;
      cfg.oversample = 3;
      cfg.krylov_steps = q;
      cfg.seed = 503;
      hsk::BlockKrylovOptions cpu_cfg;
      cpu_cfg.rank = cfg.rank;
      cpu_cfg.oversample = cfg.oversample;
      cpu_cfg.power_iters = q;
      cpu_cfg.seed = cfg.seed;
      const auto cpu = hsk::block_krylov_svd(ref, cpu_cfg);

      for (const bool compute_u : {true, false}) {
        cfg.compute_U = compute_u;
        const auto gpu = hsk_cuda::pipelined_block_krylov_svd(
            tiles, cfg, &ctx, centre ? mean.data() : nullptr);
        CHECK(gpu.m == rows && gpu.n == cols && gpu.k == rank);
        CHECK((gpu.d_U != nullptr) == compute_u);
        const Eigen::VectorXd s = from_dev(gpu.d_S, rank, 1).col(0);
        const MatrixXd v = from_dev(gpu.d_V, cols, rank);
        CHECK(close_matrix(s, cpu.S, 1e-10));
        CHECK(close_matrix(v.transpose() * v, MatrixXd::Identity(rank, rank), 1e-10));
        if (compute_u) {
          const MatrixXd u = from_dev(gpu.d_U, rows, rank);
          CHECK(close_matrix(u * s.asDiagonal() * v.transpose(),
                             cpu.U * cpu.S.asDiagonal() * cpu.V.transpose(), 1e-9));
          if (q > 0)
            CHECK(close_matrix(u * s.asDiagonal() * v.transpose(), ref, 1e-9));
        } else {
          CHECK(close_matrix(v * v.transpose(), cpu.V * cpu.V.transpose(), 1e-9));
          if (q > 0)
            CHECK(close_matrix(ref * v * v.transpose(), ref, 1e-9));
        }
      }
    }
  }

  // Both factors must describe the small centred signal, not the large offset.
  MatrixXd left(rows, rank);
  left.topRows(rows / 2) = gaussian<MatrixXd>(rows / 2, rank, 504);
  left.middleRows(rows / 2, rows / 2) = -left.topRows(rows / 2);
  left.bottomRows(1).setZero();
  const MatrixXd planted = left * gaussian<MatrixXd>(rank, cols, 505);
  const Eigen::RowVectorXd shift = Eigen::RowVectorXd::Constant(cols, 1e6);
  const RowMat shifted = planted.rowwise() + shift;
  const auto shifted_tiles = pin_csr(shifted, 6);
  const Eigen::JacobiSVD<MatrixXd> exact(planted);
  hsk_cuda::BlockKrylovConfig cfg;
  cfg.rank = rank;
  cfg.oversample = 3;
  cfg.krylov_steps = 2;
  cfg.seed = 506;
  const auto gpu = hsk_cuda::pipelined_block_krylov_svd(shifted_tiles, cfg, &ctx, shift.data());
  CHECK(gpu.k == rank && gpu.d_U != nullptr);
  const Eigen::VectorXd s = from_dev(gpu.d_S, rank, 1).col(0);
  const MatrixXd u = from_dev(gpu.d_U, rows, rank);
  const MatrixXd v = from_dev(gpu.d_V, cols, rank);
  CHECK(close_matrix(s, exact.singularValues().head(rank), 1e-8));
  CHECK(close_matrix(u * s.asDiagonal() * v.transpose(), planted, 1e-8));
  return 0;
}

int test_csr_fused_ata_large_l() {
  constexpr int rows = 3, cols = 4, l = 6500;
  static_assert(l * sizeof(double) > 48 * 1024);
  const int indptr[] = {0, 2, 2, 3};
  const int indices[] = {0, 3, 1};
  const double values[] = {2.0, -1.0, 0.5};
  auto d_ptr = upload(Eigen::Map<const Eigen::Vector4i>(indptr).eval());
  auto d_idx = upload(Eigen::Map<const Eigen::Vector3i>(indices).eval());
  auto d_vals = upload(Eigen::Map<const Eigen::Vector3d>(values).eval());
  const RowMat qt = gaussian<RowMat>(cols, l, 507);
  auto d_qt = upload(qt);
  hsk_cuda::DeviceBuf<double> d_zt(cols * l), d_yt(rows * l), d_frob(1);
  hsk_cuda::CudaStream stream;
  d_zt.zero(stream);
  d_frob.zero(stream);

  // No dynamic shared memory: l doubles alone would exceed 48 KiB.
  hsk_cuda::kernel_csr_fused_ata_f64<<<rows, 256, 0, stream>>>(
      d_ptr.get(), d_idx.get(), d_vals.get(), rows, cols, l, d_qt.get(), d_zt.get(),
      d_yt.get(), nullptr, nullptr, nullptr, nullptr, d_frob.get());
  HSK_CUDA_CHECK(cudaGetLastError());
  HSK_CUDA_CHECK(cudaStreamSynchronize(stream));

  MatrixXd a = MatrixXd::Zero(rows, cols);
  a(0, 0) = values[0];
  a(0, 3) = values[1];
  a(2, 1) = values[2];
  const MatrixXd y = a * qt;
  CHECK(close_matrix(download<RowMat>(d_yt.get(), rows, l, stream), y, 1e-13));
  CHECK(close_matrix(download<RowMat>(d_zt.get(), cols, l, stream), a.transpose() * y, 1e-13));
  CHECK(download<MatrixXd>(d_frob.get(), 1, 1, stream)(0, 0) == a.squaredNorm());
  return 0;
}

}  // namespace

int main() {
  // ----- 0. SplitMix64 Gaussian generator: GPU kernel bit-identical to CPU -----
  {
    const std::size_t cnt = 1001;
    std::vector<double> h(cnt);
    hsk::detail::fill_gaussian_splitmix64(h.data(), cnt, 0x1234ULL);
    hsk_cuda::DeviceBuf<double> d(cnt);
    hsk_cuda::detail::kernel_fill_gaussian_f64<<<4, 256>>>(d.get(), cnt, 0x1234ULL);
    HSK_CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<double> g(cnt);
    HSK_CUDA_CHECK(cudaMemcpy(g.data(), d.get(), cnt * 8, cudaMemcpyDeviceToHost));
    double md = 0.0;
    for (std::size_t i = 0; i < cnt; ++i) md = std::max(md, std::abs(g[i] - h[i]));
    std::printf("gaussian CPU/GPU max diff %.3e\n", md);
    CHECK(md < 1e-13);  // device log/cos/sin may differ by ~1 ulp from libm

    // Refilled columns take the CPU's streams (guarded_orth_against); columns with counter 0 stay.
    constexpr int rows = 37, cols = 3;
    const int ctr[cols] = {2, 0, 5};
    const std::uint64_t salt = 0xBF58476D1CE4E5B9ULL, base = hsk::detail::mix_seed(77ULL);
    MatrixXd want = MatrixXd::Ones(rows, cols);
    auto d_cols = upload(want);
    for (int j : {0, 2})
      hsk::detail::fill_gaussian_splitmix64(want.col(j).data(), rows,
                                            hsk::detail::mix_seed(base, static_cast<std::uint64_t>(ctr[j]) * salt));
    int* d_ctr = to_dev(ctr, cols);
    hsk_cuda::detail::kernel_replace_cols_gaussian_f64<<<dim3(1, cols), 256>>>(
        d_cols.get(), rows, cols, d_ctr, base, salt);
    HSK_CUDA_CHECK(cudaDeviceSynchronize());
    CHECK(max_abs(from_dev(d_cols.get(), rows, cols) - want) < 1e-13);
    cudaFree(d_ctr);
  }

  const Index m = 300, n = 220;
  const int rank = 6, os = 8;
  const std::uint64_t seed = 99ULL;
  MatrixXd A = MatrixXd::Zero(m, n);
  {
    hsk::detail::SplitMix64 rng(5ULL);
    MatrixXd L(m, 4), R(4, n);
    for (Index i = 0; i < L.size(); ++i) L.data()[i] = static_cast<double>(rng.next() >> 11) * 0x1.0p-53 - 0.5;
    for (Index i = 0; i < R.size(); ++i) R.data()[i] = static_cast<double>(rng.next() >> 11) * 0x1.0p-53 - 0.5;
    A = L * R;
  }
  const RowMat A_row = A;
  const Eigen::MatrixXf A_f = A.cast<float>();
  const RowMat A_fr_d = A_f.cast<double>();

  // ----- 1. COO int32/float32 & int64/f64, CSR, dense block: CPU <-> GPU HSK1 parity -----
  std::vector<std::int32_t> r32, c32, ip32(m + 1, 0);
  std::vector<std::int64_t> r64, c64, ip64(m + 1, 0);
  std::vector<float> v32;
  std::vector<double> v64;
  for (Index i = 0; i < m; ++i) {
    for (Index j = 0; j < n; ++j) {
      r32.push_back(i); c32.push_back(j); r64.push_back(i); c64.push_back(j);
      v32.push_back(A_f(i, j)); v64.push_back(A(i, j));
    }
    ip32[i + 1] = static_cast<std::int32_t>(c32.size());
    ip64[i + 1] = static_cast<std::int64_t>(c64.size());
  }
  const std::size_t nnz = v64.size();

  hsk::StreamingLowRank cpu(m, n, rank, os, 4.0, 8.0, seed);
  cpu.update_dense(A);
  const std::vector<std::uint8_t> cpu_blob = cpu.serialize();

  auto* d_r32 = to_dev(r32.data(), nnz); auto* d_c32 = to_dev(c32.data(), nnz);
  auto* d_r64 = to_dev(r64.data(), nnz); auto* d_c64 = to_dev(c64.data(), nnz);
  auto* d_v32 = to_dev(v32.data(), nnz); auto* d_v64 = to_dev(v64.data(), nnz);
  auto* d_ip32 = to_dev(ip32.data(), ip32.size()); auto* d_ip64 = to_dev(ip64.data(), ip64.size());
  auto* d_Arow = to_dev(A_row.data(), static_cast<std::size_t>(A_row.size()));
  auto* d_Acol = to_dev(A.data(), static_cast<std::size_t>(A.size()));
  auto* d_Af = to_dev(A_f.data(), static_cast<std::size_t>(A_f.size()));

  {
    hsk_cuda::GpuStreamingSketch g_coo(m, n, rank, os, 4.0, 8.0, seed);
    hsk_cuda::GpuStreamingSketch g_csr(m, n, rank, os, 4.0, 8.0, seed);
    hsk_cuda::GpuStreamingSketch g_blk(m, n, rank, os, 4.0, 8.0, seed);
    hsk_cuda::GpuStreamingSketch g_col(m, n, rank, os, 4.0, 8.0, seed);
    { Timer t("update_coo<int64,double>"); g_coo.update_coo(d_r64, d_c64, d_v64, nnz); }
    { Timer t("update_csr<int32,double>"); g_csr.update_csr(d_ip32, d_c32, d_v64, nnz); }
    { Timer t("update_dense_block<double> C-order"); g_blk.update_dense_block(d_Arow, m, n, n, 1); }
    { Timer t("update_dense_block<double> F-order"); g_col.update_dense_block(d_Acol, m, n, 1, m); }
    const double yt_scale = max_abs(cpu.yt()), w_scale = max_abs(cpu.w());
    for (auto* g : {&g_coo, &g_csr, &g_blk, &g_col}) {
      const double dy = max_abs(from_dev(g->d_yt(), g->l(), m) - cpu.yt());
      const double dw = max_abs(from_dev(g->d_w(), g->s(), n) - cpu.w());
      std::printf("CPU<->GPU parity: dYt %.3e dW %.3e\n", dy, dw);
      CHECK(dy <= 1e-12 * std::max(1.0, yt_scale) && dw <= 1e-12 * std::max(1.0, w_scale));
    }
    // Serialized blob from GPU must be readable & verifiable by the CPU SDK.
    const std::vector<std::uint8_t> gblob = g_blk.serialize_hsk1();
    CHECK(gblob.size() == cpu_blob.size());
    CHECK(std::memcmp(gblob.data(), cpu_blob.data(), 80) == 0);  // header (excluding checksum) identical
    hsk::StreamingLowRank::verify_buffer(gblob.data(), gblob.size());

    // float32 / int32 paths vs CPU float32 ingestion
    hsk::StreamingLowRank cpu_f(m, n, rank, os, 4.0, 8.0, seed);
    cpu_f.update_coo<std::int32_t, float>(r32.data(), c32.data(), v32.data(), nnz, 0.5);
    hsk_cuda::GpuStreamingSketch g_f(m, n, rank, os, 4.0, 8.0, seed);
    hsk_cuda::GpuStreamingSketch g_ff(m, n, rank, os, 4.0, 8.0, seed);
    hsk_cuda::GpuStreamingSketch g_fc(m, n, rank, os, 4.0, 8.0, seed);
    g_f.update_coo(d_r32, d_c32, d_v32, nnz, 0.5);
    g_ff.update_dense_block(d_Af, m, n, 1, m, 0, 0, 0.5);   // float32 F-order
    g_fc.update_csr(d_ip64, d_c64, d_v32, nnz, 0.5);
    for (auto* g : {&g_f, &g_ff, &g_fc}) {
      const double dy = max_abs(from_dev(g->d_yt(), g->l(), m) - cpu_f.yt());
      CHECK(dy <= 1e-12 * std::max(1.0, max_abs(cpu_f.yt())));
    }

    // Turnstile exact deletion (scale = -1) and sub-block partition sums
    g_blk.update_dense_block(d_Arow, 120, 90, n, 1, 0, 0, -1.0);
    g_blk.update_dense_block(d_Arow + 90, 120, n - 90, n, 1, 0, 90, -1.0);
    g_blk.update_dense_block(d_Arow + 120 * n, m - 120, n, n, 1, 120, 0, -1.0);
    CHECK(max_abs(from_dev(g_blk.d_yt(), g_blk.l(), m)) < 1e-12 * std::max(1.0, yt_scale));
    CHECK(max_abs(from_dev(g_blk.d_w(), g_blk.s(), n)) < 1e-12 * std::max(1.0, w_scale));

    // Atomic validation: state untouched on bad input
    const MatrixXd yt_snap = from_dev(g_coo.d_yt(), g_coo.l(), m);
    std::vector<std::int64_t> bad_r = {0, m};  // second row out of range
    std::vector<std::int64_t> ok_c = {0, 1};
    std::vector<double> ok_v = {1.0, 2.0}, nan_v = {1.0, std::numeric_limits<double>::quiet_NaN()};
    auto* d_bad_r = to_dev(bad_r.data(), 2); auto* d_ok_c = to_dev(ok_c.data(), 2);
    auto* d_ok_v = to_dev(ok_v.data(), 2); auto* d_nan_v = to_dev(nan_v.data(), 2);
    auto* d_ok_r = to_dev(ok_c.data(), 2);
    CHECK(throws_type<std::out_of_range>([&] { g_coo.update_coo(d_bad_r, d_ok_c, d_ok_v, 2); }));
    CHECK(throws_type<std::invalid_argument>([&] { g_coo.update_coo(d_ok_r, d_ok_c, d_nan_v, 2, 0.0); }));
    CHECK(throws_type<std::invalid_argument>([&] { g_coo.update_coo(d_ok_r, d_ok_c, d_ok_v, 2, NAN); }));
    CHECK(throws_type<std::out_of_range>([&] { g_coo.update_dense_block(d_Arow, m + 1, 2, n, 1); }));
    CHECK(throws_type<std::out_of_range>([&] { g_coo.update_dense_block(d_Arow, 2, 2, n, 1, m - 1, 0); }));
    CHECK(throws_type<std::invalid_argument>([&] { g_coo.update_dense_block(d_Arow, -1, 2, n, 1); }));
    g_coo.update_dense_block<double>(nullptr, 0, 5, 5, 1, m, 0);  // valid empty block: no-op
    std::vector<std::int64_t> bad_ip = ip64; bad_ip[5] = bad_ip[4] - 1;
    auto* d_bad_ip = to_dev(bad_ip.data(), bad_ip.size());
    CHECK(throws_type<std::invalid_argument>([&] { g_coo.update_csr(d_bad_ip, d_c64, d_v64, nnz); }));
    std::vector<double> nan_blk(4, 1.0); nan_blk[3] = NAN;
    auto* d_nan_blk = to_dev(nan_blk.data(), 4);
    CHECK(throws_type<std::invalid_argument>([&] { g_coo.update_dense_block(d_nan_blk, 2, 2, 2, 1, 0, 0, 0.0); }));
    CHECK(max_abs(from_dev(g_coo.d_yt(), g_coo.l(), m) - yt_snap) == 0.0);
    for (void* p : {(void*)d_bad_r, (void*)d_ok_c, (void*)d_ok_v, (void*)d_nan_v, (void*)d_ok_r,
                    (void*)d_bad_ip, (void*)d_nan_blk}) cudaFree(p);

    // ----- 2. merge / merge_bytes / load_bytes (device-resident, HSK1 wire format) -----
    hsk_cuda::GpuStreamingSketch g_m(m, n, rank, os, 4.0, 8.0, seed);
    g_m.merge(g_csr);
    g_m.merge_bytes(cpu_blob.data(), cpu_blob.size());
    CHECK(max_abs(from_dev(g_m.d_yt(), g_m.l(), m) - 2.0 * cpu.yt()) <= 1e-12 * std::max(1.0, yt_scale));
    hsk_cuda::GpuStreamingSketch g_other(m, n, rank + 1, os, 4.0, 8.0, seed);
    CHECK(throws_type<std::invalid_argument>([&] { g_m.merge(g_other); }));
    std::vector<std::uint8_t> corrupt = cpu_blob;
    corrupt[hsk_cuda::hsk1::kHeaderBytes + 16] ^= 0xFFu;
    const MatrixXd yt_m = from_dev(g_m.d_yt(), g_m.l(), m);
    CHECK(throws_type<std::runtime_error>([&] { g_m.merge_bytes(corrupt.data(), corrupt.size()); }));
    CHECK(throws_type<std::invalid_argument>([&] { g_m.merge_bytes(corrupt.data(), corrupt.size() - 8); }));
    CHECK(max_abs(from_dev(g_m.d_yt(), g_m.l(), m) - yt_m) == 0.0);
    g_m.load_bytes(cpu_blob.data(), cpu_blob.size());
    CHECK(max_abs(from_dev(g_m.d_yt(), g_m.l(), m) - cpu.yt()) == 0.0);
    hsk_cuda::GpuStreamingSketch g_rt =
        hsk_cuda::GpuStreamingSketch::deserialize_hsk1(cpu_blob.data(), cpu_blob.size());
    CHECK(g_rt.serialize_hsk1() == cpu_blob);  // byte-identical HSK1 round trip

    // A valid checksum over a non-finite payload is rejected everywhere, and changes nothing.
    std::vector<std::uint8_t> nonfinite = cpu_blob;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    std::uint8_t* payload = nonfinite.data() + hsk_cuda::hsk1::kHeaderBytes;
    std::memcpy(payload + 16, &nan, sizeof(nan));
    hsk::detail::BlobHeader nf = hsk::detail::read_header(nonfinite.data(), nonfinite.size());
    nf.checksum = hsk::detail::checksum_bytes(payload, hsk::detail::payload_doubles(nf));
    hsk::detail::write_header(nonfinite.data(), nf);
    const auto rejected = [&](auto&& use) {
      return throws_type<std::invalid_argument>([&] { use(nonfinite.data(), nonfinite.size()); });
    };
    using GpuSketch = hsk_cuda::GpuStreamingSketch;
    CHECK(rejected([&](const std::uint8_t* p, std::size_t size) { g_m.merge_bytes(p, size); }));
    CHECK(rejected([&](const std::uint8_t* p, std::size_t size) { g_m.load_bytes(p, size); }));
    CHECK(rejected([&](const std::uint8_t* p, std::size_t size) { GpuSketch::from_bytes(p, size); }));
    CHECK(rejected([&](const std::uint8_t* p, std::size_t size) { GpuSketch::deserialize_hsk1(p, size); }));
    CHECK(max_abs(from_dev(g_m.d_yt(), g_m.l(), m) - cpu.yt()) == 0.0);

    // ----- 3. finalize: rank clamp + SketchDiagnostics, CPU <-> GPU numerical parity -----
    hsk_cuda::SketchDiagnostics gd;
    hsk::SketchDiagnostics cd;
    hsk_cuda::SvdResultGpu gr;
    { Timer t("GpuStreamingSketch::finalize"); gr = g_rt.finalize(50, 0, nullptr, -1.0, &gd); }
    const hsk::SvdResult cr = cpu.finalize(50, -1.0, &cd);
    CHECK(gr.k == rank);  // clamp min(k, min(rank, l))
    CHECK(cr.S.size() == rank);
    const Eigen::VectorXd gS = from_dev(gr.d_S, gr.k, 1).col(0);
    std::printf("finalize S CPU[0]=%.12e GPU[0]=%.12e  diag res %.3e/%.3e cond %.3e/%.3e rank %lld/%lld\n",
                cr.S(0), gS(0), cd.residual_frob, gd.residual_frob, cd.cond_psi_q, gd.cond_psi_q,
                static_cast<long long>(cd.effective_rank), static_cast<long long>(gd.effective_rank));
    CHECK((gS - cr.S).cwiseAbs().maxCoeff() <= 1e-9 * cr.S(0));
    CHECK(gd.effective_rank == cd.effective_rank);
    CHECK(gd.effective_rcond == cd.effective_rcond);
    CHECK(std::abs(gd.residual_frob - cd.residual_frob) <= 1e-8 * std::max(1.0, cpu.w().norm()));
    const MatrixXd gU = from_dev(gr.d_U, m, gr.k), gV = from_dev(gr.d_V, n, gr.k);
    const double rel = (A - gU * gS.asDiagonal() * gV.transpose()).norm() / A.norm();
    std::printf("GPU finalize reconstruction rel err %.3e\n", rel);
    CHECK(rel < 1e-9);
    CHECK(throws_type<std::invalid_argument>([&] { g_rt.finalize(0); }));
  }

  // ----- 4. row-offset CSR chunks and Krylov step-count edge cases -----
  {
    hsk_cuda::GpuStreamingSketch full(m, n, rank, os, 4.0, 8.0, seed);
    hsk_cuda::GpuStreamingSketch chunks(m, n, rank, os, 4.0, 8.0, seed);
    full.update_csr(d_ip64, d_c64, d_v64, nnz);
    for (Index row0 : {Index(0), Index(73), Index(181)}) {
      const Index row1 = row0 == 0 ? 73 : row0 == 73 ? 181 : m;
      const std::size_t p0 = static_cast<std::size_t>(ip64[row0]);
      const std::size_t p1 = static_cast<std::size_t>(ip64[row1]);
      std::vector<std::int64_t> local_ptr(static_cast<std::size_t>(row1 - row0 + 1));
      for (Index q = row0; q <= row1; ++q)
        local_ptr[static_cast<std::size_t>(q - row0)] = ip64[q] - static_cast<std::int64_t>(p0);
      auto* d_local_ptr = to_dev(local_ptr.data(), local_ptr.size());
      auto* d_local_idx = to_dev(c64.data() + p0, p1 - p0);
      auto* d_local_vals = to_dev(v64.data() + p0, p1 - p0);
      chunks.update_csr(d_local_ptr, d_local_idx, d_local_vals, p1 - p0, 1.0, 0,
                        row0, false, row1 - row0);  // false means validation is enabled
      cudaFree(d_local_ptr); cudaFree(d_local_idx); cudaFree(d_local_vals);
    }
    CHECK(max_abs(from_dev(chunks.d_yt(), chunks.l(), m) -
                  from_dev(full.d_yt(), full.l(), m)) < 1e-12);
    CHECK(max_abs(from_dev(chunks.d_w(), chunks.s(), n) -
                  from_dev(full.d_w(), full.s(), n)) < 1e-12);

    hsk_cuda::BlockKrylovConfig cfg0, cfg1;
    cfg0.rank = cfg1.rank = 4; cfg0.oversample = cfg1.oversample = 6;
    cfg0.krylov_steps = 0; cfg1.krylov_steps = 1; cfg0.seed = cfg1.seed = 3ULL;
    auto r0 = hsk_cuda::pipelined_block_krylov_svd(static_cast<int>(m), static_cast<int>(n), 64,
        [&](int, int r0, int rows, double* dst) {
          std::memcpy(dst, A_row.data() + static_cast<std::size_t>(r0) * n,
                      sizeof(double) * static_cast<std::size_t>(rows) * n);
        }, cfg0);
    auto r1 = hsk_cuda::pipelined_block_krylov_svd(static_cast<int>(m), static_cast<int>(n), 64,
        [&](int, int r0, int rows, double* dst) {
          std::memcpy(dst, A_row.data() + static_cast<std::size_t>(r0) * n,
                      sizeof(double) * static_cast<std::size_t>(rows) * n);
        }, cfg1);
    CHECK(r0.k == r1.k && r0.k == cfg0.rank);
    const Eigen::VectorXd S0 = from_dev(r0.d_S, r0.k, 1).col(0);
    const Eigen::VectorXd S1 = from_dev(r1.d_S, r1.k, 1).col(0);

    hsk::BlockKrylovOptions cpu_cfg;
    cpu_cfg.rank = cfg0.rank;
    cpu_cfg.oversample = cfg0.oversample;
    cpu_cfg.power_iters = 0;
    cpu_cfg.seed = cfg0.seed;
    const auto cpu_q0 = hsk::block_krylov_svd(A, cpu_cfg);
    CHECK((S0 - cpu_q0.S).norm() < 1e-10);

    auto cfg_seed = cfg0;
    cfg_seed.d_seed_V = r1.d_V;
    cfg_seed.seed_cols = r1.k;
    auto r_seed = hsk_cuda::pipelined_block_krylov_svd(static_cast<int>(m), static_cast<int>(n), 64,
        [&](int, int r0, int rows, double* dst) {
          std::memcpy(dst, A_row.data() + static_cast<std::size_t>(r0) * n,
                      sizeof(double) * static_cast<std::size_t>(rows) * n);
        }, cfg_seed);
    CHECK(r_seed.k == r1.k);
    const Eigen::VectorXd S_seed = from_dev(r_seed.d_S, r_seed.k, 1).col(0);
    CHECK((S_seed - S1).norm() < 1e-10);
    CHECK((S0 - S1).norm() > 1e-4);
  }

  // ----- 5. pipelined_block_krylov_svd: pinned tiles vs 2-slot ring-buffer callback -----
  {
    hsk_cuda::BlockKrylovConfig cfg;
    cfg.rank = 4; cfg.oversample = 6; cfg.krylov_steps = 2; cfg.seed = 3ULL;
    int fills = 0;
    hsk_cuda::SvdResultGpu rr;
    {
      Timer t("pipelined_block_krylov_svd(ring)");
      rr = hsk_cuda::pipelined_block_krylov_svd(
          static_cast<int>(m), static_cast<int>(n), 64,
          [&](int, int r0, int rows, double* dst) {
            ++fills;
            std::memcpy(dst, A_row.data() + static_cast<std::size_t>(r0) * n,
                        sizeof(double) * static_cast<std::size_t>(rows) * n);
          },
          cfg);
    }
    hsk_cuda::DensePinnedTiles tiles;
    tiles.allocate(static_cast<int>(m), static_cast<int>(n), 64);
    std::memcpy(tiles.h_pinned_data, A_row.data(), sizeof(double) * A_row.size());
    hsk_cuda::SvdResultGpu rp = hsk_cuda::pipelined_block_krylov_svd(tiles, cfg);
    const Eigen::VectorXd S_ring = from_dev(rr.d_S, rr.k, 1).col(0);
    const Eigen::VectorXd S_pin = from_dev(rp.d_S, rp.k, 1).col(0);
    Eigen::BDCSVD<MatrixXd> exact(A);
    std::printf("ring fills=%d  S_ring[0]=%.12e exact=%.12e\n", fills, S_ring(0), exact.singularValues()(0));
    CHECK(fills == 4 * ((static_cast<int>(m) + 63) / 64));  // q=2 fused AtA + TSQR + U passes, every tile re-read
    CHECK((S_ring - S_pin).cwiseAbs().maxCoeff() <= 1e-12 * S_pin(0));
    CHECK((S_ring - exact.singularValues().head(4)).cwiseAbs().maxCoeff() <= 1e-10 * S_ring(0));
    const MatrixXd U = from_dev(rr.d_U, m, rr.k), V = from_dev(rr.d_V, n, rr.k);
    CHECK((A - U * S_ring.asDiagonal() * V.transpose()).norm() / A.norm() < 1e-9);
    // Exceptions from the fill callback propagate cleanly (no abort / hang)
    CHECK(throws_type<std::runtime_error>([&] {
      hsk_cuda::pipelined_block_krylov_svd(static_cast<int>(m), static_cast<int>(n), 64,
          [&](int t, int, int, double*) { if (t == 2) throw std::runtime_error("io failure"); }, cfg);
    }));
    CHECK(throws_type<std::invalid_argument>([&] {
      hsk_cuda::pipelined_block_krylov_svd(0, static_cast<int>(n), 64, hsk_cuda::DenseTileFillFn(), cfg);
    }));
  }

  // ----- Turn 1: factored matmul, fused/tiled RBF and opt-in FP32 Nystrom -----
  hsk_cuda::CudaContext kernel_ctx;
  {
    using hsk_cuda::KernelType;
    RowMat a = gaussian<RowMat>(11, 5, 101), b = gaussian<RowMat>(13, 5, 102);
    const MatrixXd omega = gaussian<MatrixXd>(13, 9, 103);
    a.row(0).setZero();
    b.row(1).setZero();
    MatrixXd cosine_ref;
    for (const auto kt : {KernelType::Linear, KernelType::Cosine}) {
      MatrixXd ref(a.rows(), omega.cols());
      hsk::implicit_kernel_matmul(static_cast<hsk::KernelType>(kt), a.data(), a.rows(),
                                  b.data(), b.rows(), a.cols(), 0.0, omega, ref, 4);
      CHECK(close_matrix(gpu_matmul<double>(kernel_ctx, kt, a, b, 0.0, omega), ref, 1e-12));
      CHECK(close_matrix(gpu_matmul<float>(kernel_ctx, kt, a, b, 0.0, omega), ref, 3e-6));
      if (kt == KernelType::Cosine) cosine_ref = ref;
    }
    for (const double scale : {1e-22, 1e200}) {
      // Mix large and tiny non-zero rows on opposite sides in the same call.
      RowMat a_scaled = a, b_scaled = b;
      for (Index i = 0; i < a.rows(); ++i) a_scaled.row(i) *= i % 2 ? scale : 1e-22;
      for (Index j = 0; j < b.rows(); ++j) b_scaled.row(j) *= j % 2 ? 1e-22 : scale;
      const MatrixXd got = gpu_matmul<double>(kernel_ctx, KernelType::Cosine,
                                              a_scaled, b_scaled, 0.0, omega);
      CHECK(close_matrix(got, cosine_ref, 1e-12));
      CHECK(got.row(0).isZero(0.0));
    }
    const RowMat zeros = RowMat::Zero(b.rows(), b.cols());
    CHECK(gpu_matmul<double>(kernel_ctx, KernelType::Cosine, a, zeros, 0.0, omega).isZero(0.0));
  }
  {
    using hsk_cuda::KernelType;
    for (const int d : {5, 32, 64, 128, 192}) {
      const RowMat a = gaussian<RowMat>(11, d, 201), b = gaussian<RowMat>(13, d, 202);
      const MatrixXd omega = gaussian<MatrixXd>(13, 9, 203);
      const MatrixXd self_omega = gaussian<MatrixXd>(11, 9, 204);
      for (const double gamma : {0.0, 0.3}) {
        const MatrixXd ref = dense_rbf(a, b, gamma) * omega;
        const MatrixXd self_ref = dense_rbf(a, a, gamma) * self_omega;
        CHECK(close_matrix(gpu_matmul<double>(kernel_ctx, KernelType::RBF, a, b, gamma, omega),
                           ref, 2e-12));
        CHECK(close_matrix(gpu_matmul<float>(kernel_ctx, KernelType::RBF, a, b, gamma, omega),
                           ref, 2e-5));
        CHECK(close_matrix(gpu_matmul<double>(kernel_ctx, KernelType::RBF, a, a, gamma, self_omega),
                           self_ref, 2e-12));
        CHECK(close_matrix(gpu_matmul<float>(kernel_ctx, KernelType::RBF, a, a, gamma, self_omega),
                           self_ref, 2e-5));
      }

      // Representable FP32 offsets around 1e6. Identity Omega exposes each
      // kernel entry, so cancellation errors cannot hide in the product.
      RowMat near_a = RowMat::Constant(3, d, 1e6), near_b = RowMat::Constant(5, d, 1e6);
      for (int f = 0; f < d; ++f) {
        near_a(1, f) += (f % 2 == 0 ? 0.125 : -0.125);
        near_b(1, f) += 0.0625;
        near_b(2, f) -= 0.125;
      }
      near_b(3, 0) += 0.25;
      near_b(4, d - 1) -= 0.25;
      const MatrixXd identity = MatrixXd::Identity(near_b.rows(), near_b.rows());
      const MatrixXd near_ref = dense_rbf(near_a, near_b, 0.7);
      CHECK(near_ref(0, 0) == 1.0 && near_ref(0, 2) < 0.95);
      CHECK(close_matrix(gpu_matmul<double>(kernel_ctx, KernelType::RBF, near_a, near_b,
                                            0.7, identity), near_ref, 2e-12));
      CHECK(close_matrix(gpu_matmul<float>(kernel_ctx, KernelType::RBF, near_a, near_b,
                                           0.7, identity), near_ref, 2e-5));
    }
  }
  {
    constexpr int rows = 48, features = 5;
    const TestRowMat<float> x32 = gaussian<RowMat>(rows, features, 301).cast<float>();
    const RowMat x64 = x32.cast<double>();
    auto dx32 = upload(x32);
    auto dx64 = upload(x64);
    hsk_cuda::NystromConfig cfg;
    cfg.gamma = 0.3; cfg.rank = 8; cfg.oversample = 5; cfg.seed = 302;
    hsk_cuda::ImplicitKernelWorkspace ws;
    const auto f32 = hsk_cuda::implicit_nystrom_fit(dx32.get(), rows, features, cfg, 0, &kernel_ctx, &ws);
    const auto f64 = hsk_cuda::implicit_nystrom_fit(dx64.get(), rows, features, cfg, 0, &kernel_ctx, &ws);
    CHECK(f32.n == rows && f64.n == rows && f32.k == cfg.rank && f64.k == cfg.rank);
    const MatrixXd u32 = download<TestColMat<float>>(f32.d_U, rows, f32.k).cast<double>();
    const MatrixXd u64 = from_dev(f64.d_U, rows, f64.k);
    const Eigen::VectorXd l32 = download<TestColMat<float>>(f32.d_Lambda, f32.k, 1).cast<double>();
    const Eigen::VectorXd l64 = from_dev(f64.d_Lambda, f64.k, 1);
    CHECK(close_matrix(l32, l64, 5e-4));
    // Compare the represented operators rather than sign-ambiguous columns of U.
    CHECK(close_matrix(u32 * l32.asDiagonal() * u32.transpose(),
                       u64 * l64.asDiagonal() * u64.transpose(), 1e-3));
  }

  // ----- 5. Nystrom / PCG: GPU vs CPU (nystrom_cpu.hpp) parity -----
  {
    const Index nn = 400, dd = 5;
    RowMat X(nn, dd);
    hsk::detail::SplitMix64 rng(31ULL);
    for (Index i = 0; i < X.size(); ++i) X.data()[i] = static_cast<double>(rng.next() >> 11) * 0x1.0p-53 * 2.0 - 1.0;
    auto* d_X = to_dev(X.data(), static_cast<std::size_t>(X.size()));
    for (int kt_i = 0; kt_i < 3; ++kt_i) {
      const auto ckt = static_cast<hsk::KernelType>(kt_i);
      const auto gkt = static_cast<hsk_cuda::KernelType>(kt_i);
      hsk::NystromConfig ccfg;
      ccfg.kernel = ckt; ccfg.gamma = 0.3; ccfg.rank = 30; ccfg.oversample = 10; ccfg.seed = 17ULL;
      hsk_cuda::NystromConfig gcfg;
      gcfg.kernel = gkt; gcfg.gamma = 0.3; gcfg.rank = 30; gcfg.oversample = 10; gcfg.seed = 17ULL;
      const hsk::NystromFactors cf = hsk::implicit_nystrom_fit(X.data(), nn, dd, ccfg);
      hsk_cuda::NystromFactorsGpu gf;
      { Timer t("implicit_nystrom_fit (GPU)"); gf = hsk_cuda::implicit_nystrom_fit(d_X, nn, dd, gcfg); }
      const Eigen::VectorXd gL = from_dev(gf.d_Lambda, gf.k, 1).col(0);
      const double dl = (gL - cf.Lambda).cwiseAbs().maxCoeff() / std::max(1e-300, cf.Lambda(0));
      std::printf("kernel %d: Lambda rel diff %.3e  shift cpu %.3e gpu %.3e\n", kt_i, dl, cf.shift_used, gf.shift_used);
      CHECK(dl < 1e-8);

      MatrixXd B(nn, 3);
      hsk::detail::fill_gaussian_splitmix64(B.data(), static_cast<std::size_t>(B.size()), 4ULL);
      B.col(1).setZero();
      MatrixXd Ac(nn, 3);
      const hsk::PcgResult cp = hsk::nystrom_pcg_solve_batched(ckt, X.data(), nn, dd, 0.3, 1e-2, B, Ac, &cf, 1e-10, 400);
      auto* d_B = to_dev(B.data(), static_cast<std::size_t>(B.size()));
      hsk_cuda::DeviceBuf<double> d_Al(static_cast<std::size_t>(B.size()));
      hsk_cuda::PcgResult gp;
      { Timer t("nystrom_pcg_solve_batched (GPU)");
        gp = hsk_cuda::nystrom_pcg_solve_batched(gkt, d_X, nn, dd, 0.3, 1e-2, d_B, 3, d_Al.get(), &gf, 1e-10, 400); }
      const MatrixXd Ag = from_dev(d_Al.get(), nn, 3);
      std::printf("  pcg iters cpu %d gpu %d  rel cpu %.3e gpu %.3e  |dAlpha| %.3e\n",
                  cp.iters, gp.iters, cp.rel_residual, gp.rel_residual, max_abs(Ag - Ac));
      CHECK(gp.rel_residual <= 1e-10 && cp.rel_residual <= 1e-10);
      CHECK(max_abs(Ag.col(1)) == 0.0 && gp.col_iters[1] == 0);
      CHECK(max_abs(Ag - Ac) <= 1e-6 * std::max(1.0, max_abs(Ac)));

      hsk_cuda::DeviceBuf<double> d_yh(static_cast<std::size_t>(nn) * 3);
      hsk_cuda::implicit_kernel_predict(gkt, d_X, nn, d_X, nn, dd, 0.3, d_Al.get(), 3, d_yh.get());
      const MatrixXd yc = hsk::implicit_kernel_predict(ckt, X.data(), nn, X.data(), nn, dd, 0.3, Ag);
      CHECK(max_abs(from_dev(d_yh.get(), nn, 3) - yc) <= 1e-10 * std::max(1.0, max_abs(yc)));
      cudaFree(d_B);
    }
    cudaFree(d_X);
  }

  // ----- F5: mixed PCG statuses and scale-invariant, unregularised solves -----
  {
    using hsk_cuda::KernelType;
    using hsk_cuda::PcgStatus;
    constexpr int rows = 4;
    RowMat x = RowMat::Identity(rows, rows);
    x(0, 0) = 2.0;
    x(2, 2) = 0.0;
    MatrixXd rhs = MatrixXd::Zero(rows, rows);
    rhs(0, 0) = 1.0;                          // Exact after one iteration.
    rhs(0, 1) = 1.0; rhs(1, 1) = 1.0;        // Needs more than one iteration.
    rhs(2, 3) = 1.0;                          // Nullspace: p^T A p == 0.
    auto dx = upload(x), db = upload(rhs);
    hsk_cuda::DeviceBuf<double> alpha(rows * rows);
    const auto mixed = hsk_cuda::nystrom_pcg_solve_batched(
        KernelType::Linear, dx.get(), rows, rows, 0.0, 0.0, db.get(), rows, alpha.get(),
        nullptr, 1e-12, 1, 4, 0, &kernel_ctx);
    const std::vector<PcgStatus> expected = {
        PcgStatus::Converged, PcgStatus::MaxIters, PcgStatus::ZeroRhs, PcgStatus::Breakdown};
    CHECK(mixed.col_status == expected);
    CHECK(mixed.status == PcgStatus::Breakdown);
    CHECK(mixed.col_iters == std::vector<int>({1, 1, 0, 0}));
    const MatrixXd mixed_alpha = from_dev(alpha.get(), rows, rows);
    MatrixXd mixed_ref = MatrixXd::Zero(rows, rows);
    mixed_ref(0, 0) = 0.25;
    mixed_ref(0, 1) = mixed_ref(1, 1) = 0.4;
    CHECK(close_matrix(mixed_alpha, mixed_ref, 1e-14));
    CHECK(mixed.col_rel_residual[0] <= 1e-12 && mixed.col_rel_residual[1] > 1e-12);
    CHECK(mixed.col_rel_residual[2] == 0.0 && mixed.col_rel_residual[3] == 1.0);

    const auto limited = hsk_cuda::nystrom_pcg_solve(
        KernelType::Linear, dx.get(), rows, rows, 0.0, 0.0, db.get() + rows, alpha.get(),
        nullptr, 1e-12, 1, 0, &kernel_ctx);
    CHECK(limited.status == PcgStatus::MaxIters);
    const auto zero = hsk_cuda::nystrom_pcg_solve(
        KernelType::Linear, dx.get(), rows, rows, 0.0, 0.0, db.get() + 2 * rows, alpha.get(),
        nullptr, 1e-12, 4, 0, &kernel_ctx);
    CHECK(zero.status == PcgStatus::ZeroRhs && zero.iters == 0 && zero.rel_residual == 0.0);
    CHECK(from_dev(alpha.get(), rows, 1).isZero(0.0));

    x(2, 2) = 1.0;
    dx = upload(x);
    Eigen::Vector4d base;
    base << 1.0, -0.5, 0.75, -0.25;
    const double scales[] = {1e-150, 1.0, 1e150};
    MatrixXd scaled_rhs(rows, 3);
    for (int j = 0; j < 3; ++j) scaled_rhs.col(j) = scales[j] * base;
    db = upload(scaled_rhs);

    // In this fixture, dropping the roundoff-level tail leaves a preconditioner
    // equal to the inverse of diag(4, 1, 1, 1). One iteration must suffice.
    const MatrixXd u = MatrixXd::Identity(rows, rows);
    Eigen::Vector4d spectrum;
    spectrum << 4.0, 1.0, std::numeric_limits<double>::epsilon(), 0.0;
    auto du = upload(u), dl = upload(spectrum);
    hsk_cuda::NystromFactorsGpu factors;
    factors.n = rows; factors.k = rows;
    factors.d_U = du.release(); factors.d_Lambda = dl.release();
    const auto scaled = hsk_cuda::nystrom_pcg_solve_batched(
        KernelType::Linear, dx.get(), rows, rows, 0.0, 0.0, db.get(), 3, alpha.get(),
        &factors, 1e-12, 1, 4, 0, &kernel_ctx);
    CHECK(scaled.status == PcgStatus::Converged && scaled.iters == 1);
    const MatrixXd solved = from_dev(alpha.get(), rows, 3);
    const MatrixXd gram = x * x.transpose();
    Eigen::Vector4d solution = base;
    solution[0] /= 4.0;
    for (int j = 0; j < 3; ++j) {
      CHECK(scaled.col_status[j] == PcgStatus::Converged && scaled.col_iters[j] == 1);
      const Eigen::Vector4d normalised = solved.col(j) / scales[j];
      CHECK(close_matrix(normalised, solution, 1e-12));
      const double rel = (gram * normalised - base).norm() / base.norm();
      CHECK(rel <= 1e-12 && std::abs(rel - scaled.col_rel_residual[j]) <= 1e-12);
    }
  }

  for (void* p : {(void*)d_r32, (void*)d_c32, (void*)d_r64, (void*)d_c64, (void*)d_v32, (void*)d_v64,
                  (void*)d_ip32, (void*)d_ip64, (void*)d_Arow, (void*)d_Acol, (void*)d_Af}) cudaFree(p);
  // ----- B3: every RBF VJP output vs central finite differences -----
  for (const bool self : {false, true}) {
    constexpr double step = 1e-6, fd_tol = 2e-7, fp32_tol = 3e-5;
    constexpr int ma = 5, features = 4, cols = 3;
    const int nb = self ? ma : 7;
    RowMat xa = gaussian<RowMat>(ma, features, 401), other = gaussian<RowMat>(nb, features, 402);
    RowMat& xb = self ? xa : other;
    MatrixXd omega = gaussian<MatrixXd>(nb, cols, 403);
    const MatrixXd h = gaussian<MatrixXd>(ma, cols, 404);
    double gamma = 0.37;
    const auto loss = [&] {
      const MatrixXd y = dense_rbf(xa, xb, gamma) * omega;
      return (h.array() * y.array()).sum();
    };
    const auto g64 = gpu_rbf_vjp<double>(kernel_ctx, xa, xb, omega, h, gamma);
    const auto g32 = gpu_rbf_vjp<float>(kernel_ctx, xa, xb, omega, h, gamma);

    // In self mode this perturbation changes both operands. Independent H
    // and Omega make the ordered-pair weights generally non-symmetric.
    CHECK(close_matrix(g64.a, central_difference(xa, loss, step), fd_tol));
    CHECK(close_matrix(g32.a, g64.a, fp32_tol));
    if (self) {
      CHECK(g64.b.size() == 0 && g32.b.size() == 0);
    } else {
      CHECK(close_matrix(g64.b, central_difference(xb, loss, step), fd_tol));
      CHECK(close_matrix(g32.b, g64.b, fp32_tol));
    }
    // This also checks the self-kernel's unit diagonal in d_Omega.
    CHECK(close_matrix(g64.omega, central_difference(omega, loss, step), fd_tol));
    CHECK(close_matrix(g32.omega, g64.omega, fp32_tol));
    const double initial_gamma = gamma;
    gamma = initial_gamma + step;
    const double plus = loss();
    gamma = initial_gamma - step;
    const double minus = loss();
    const double fd_gamma = (plus - minus) / (2.0 * step);
    CHECK(std::isfinite(g64.gamma) &&
          std::abs(g64.gamma - fd_gamma) <= fd_tol * std::max(1.0, std::abs(fd_gamma)));
    CHECK(std::isfinite(g32.gamma) &&
          std::abs(g32.gamma - g64.gamma) <= fp32_tol * std::max(1.0, std::abs(g64.gamma)));
  }

  // ----- Wave D2b: CSR Block Krylov, implicit centring and wide fused AtA -----
  CHECK(test_csr_block_krylov(kernel_ctx) == 0);
  CHECK(test_csr_fused_ata_large_l() == 0);

  HSK_CUDA_CHECK(cudaDeviceSynchronize());
  std::cout << "test_hsk_cuda passed\n";
  return 0;
}
