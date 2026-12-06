// tests/cuda/test_hsk_cuda.cu : self-contained GPU test for native/hsk_cuda.cuh (run on Modal T4).
//   nvcc -std=c++17 -O3 -arch=sm_75 -DEIGEN_NO_CUDA -I native -isystem EIGEN_DIR
//        tests/cuda/test_hsk_cuda.cu -o test_hsk_cuda -lcublas -lcusolver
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

  // ----- 4. pipelined_block_krylov_svd: pinned tiles vs 2-slot ring-buffer callback -----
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

  for (void* p : {(void*)d_r32, (void*)d_c32, (void*)d_r64, (void*)d_c64, (void*)d_v32, (void*)d_v64,
                  (void*)d_ip32, (void*)d_ip64, (void*)d_Arow, (void*)d_Acol, (void*)d_Af}) cudaFree(p);
  HSK_CUDA_CHECK(cudaDeviceSynchronize());
  std::cout << "test_hsk_cuda passed\n";
  return 0;
}
