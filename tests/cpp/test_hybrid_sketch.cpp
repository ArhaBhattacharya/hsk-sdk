#include "hybrid_sketch.hpp"
#include "nystrom_cpu.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

#define HSK_CHECK(cond)                                                               \
  do {                                                                                \
    if (!(cond)) {                                                                    \
      std::cerr << "CHECK FAILED at " << __FILE__ << ":" << __LINE__ << ": " #cond   \
                << "\n";                                                              \
      return 1;                                                                       \
    }                                                                                 \
  } while (0)

template <class Exc, class Fn>
bool throws_type(Fn&& fn) {
  try {
    fn();
  } catch (const Exc&) {
    return true;
  } catch (...) {
    return false;
  }
  return false;
}

int main() {
  using hsk::Index;
  using hsk::MatrixXd;
  using hsk::StreamingLowRank;
  using hsk::SvdResult;

  // 1. Deterministic rank-2 matrix via COO, dense, and turnstile deletion
  const Index m = 64;
  const Index n = 48;
  MatrixXd U_true = MatrixXd::Zero(m, 2);
  MatrixXd V_true = MatrixXd::Zero(n, 2);
  for (Index i = 0; i < m; ++i) {
    U_true(i, 0) = std::sin(0.1 * static_cast<double>(i + 1));
    U_true(i, 1) = std::cos(0.17 * static_cast<double>(i + 1));
  }
  for (Index j = 0; j < n; ++j) {
    V_true(j, 0) = std::cos(0.13 * static_cast<double>(j + 1));
    V_true(j, 1) = std::sin(0.21 * static_cast<double>(j + 1));
  }
  const MatrixXd A = 5.0 * (U_true.col(0) * V_true.col(0).transpose()) +
                     2.0 * (U_true.col(1) * V_true.col(1).transpose());

  std::vector<std::int64_t> rows, cols;
  std::vector<double> vals, neg_vals;
  rows.reserve(static_cast<std::size_t>(m * n));
  cols.reserve(static_cast<std::size_t>(m * n));
  vals.reserve(static_cast<std::size_t>(m * n));
  neg_vals.reserve(static_cast<std::size_t>(m * n));
  for (Index i = 0; i < m; ++i) {
    for (Index j = 0; j < n; ++j) {
      rows.push_back(i);
      cols.push_back(j);
      vals.push_back(A(i, j));
      neg_vals.push_back(-A(i, j));
    }
  }

  StreamingLowRank sk_coo(m, n, 4, 8, 4.0, 8.0, 42ULL);
  StreamingLowRank sk_dense(m, n, 4, 8, 4.0, 8.0, 42ULL);

  sk_coo.update_coo(rows.data(), cols.data(), vals.data(), vals.size());
  sk_dense.update_dense(A);

  HSK_CHECK((sk_coo.yt() - sk_dense.yt()).cwiseAbs().maxCoeff() < 1e-11);
  HSK_CHECK((sk_coo.w() - sk_dense.w()).cwiseAbs().maxCoeff() < 1e-11);

  // Finalize clamps k > rank to rank (4) and reconstructs rank-2 matrix accurately
  const SvdResult svd = sk_dense.finalize(10);
  HSK_CHECK(svd.U.rows() == m && svd.U.cols() == 4);
  HSK_CHECK(svd.S.size() == 4);
  HSK_CHECK(svd.V.rows() == n && svd.V.cols() == 4);
  const MatrixXd A_hat = svd.U * svd.S.asDiagonal() * svd.V.transpose();
  const double rel_err = (A - A_hat).norm() / A.norm();
  HSK_CHECK(rel_err < 1e-10);

  // Turnstile deletion
  sk_coo.update_coo(rows.data(), cols.data(), neg_vals.data(), neg_vals.size());
  HSK_CHECK(sk_coo.yt().cwiseAbs().maxCoeff() < 1e-11);
  HSK_CHECK(sk_coo.w().cwiseAbs().maxCoeff() < 1e-11);

  // 2. HSK1 serialization, inspection, verification, deserialization, and merge
  const std::vector<std::uint8_t> blob = sk_dense.serialize();
  HSK_CHECK(blob.size() == sk_dense.serialized_size());

  const auto info = StreamingLowRank::inspect_buffer(blob.data(), blob.size());
  HSK_CHECK(info.m == m && info.n == n && info.rank == 4);
  StreamingLowRank::verify_buffer(blob.data(), blob.size());

  const StreamingLowRank restored =
      StreamingLowRank::deserialize_from_buffer(blob.data(), blob.size());
  HSK_CHECK(restored.yt() == sk_dense.yt());
  HSK_CHECK(restored.w() == sk_dense.w());

  StreamingLowRank merged(m, n, 4, 8, 4.0, 8.0, 42ULL);
  merged.merge_from_buffer(blob.data(), blob.size());
  merged.merge(restored);
  HSK_CHECK((merged.yt() - 2.0 * sk_dense.yt()).cwiseAbs().maxCoeff() < 1e-12);
  HSK_CHECK((merged.w() - 2.0 * sk_dense.w()).cwiseAbs().maxCoeff() < 1e-12);

  // 3. Atomic pre-mutation validation & corruption detection
  const MatrixXd yt_before = restored.yt();
  const MatrixXd w_before = restored.w();
  StreamingLowRank guarded = restored;

  const std::int64_t bad_r = m;
  const std::int64_t ok_c = 0;
  const double ok_v = 1.0;
  HSK_CHECK(throws_type<std::out_of_range>(
      [&]() { guarded.update_coo(&bad_r, &ok_c, &ok_v, 1); }));

  const std::int64_t ok_r = 0;
  const double nan_v = std::numeric_limits<double>::quiet_NaN();
  HSK_CHECK(throws_type<std::invalid_argument>(
      [&]() { guarded.update_coo(&ok_r, &ok_c, &nan_v, 1); }));

  std::vector<std::uint8_t> bad_blob = blob;
  bad_blob[hsk::detail::kHeaderBytes + 8] ^= 0xFFu;
  HSK_CHECK(throws_type<std::runtime_error>(
      [&]() { guarded.merge_from_buffer(bad_blob.data(), bad_blob.size()); }));

  HSK_CHECK(guarded.yt() == yt_before);
  HSK_CHECK(guarded.w() == w_before);

  // 4. Batch rsvd smoke test
  hsk::RsvdOptions opts;
  opts.rank = 2;
  opts.oversample = 6;
  opts.power_iters = 1;
  opts.seed = 7ULL;
  const SvdResult batch = hsk::rsvd(A, opts);
  const MatrixXd A_batch = batch.U * batch.S.asDiagonal() * batch.V.transpose();
  HSK_CHECK((A - A_batch).norm() / A.norm() < 1e-10);

  // 5. M1 parity: templated int32/float COO & CSR, strided RowMajor/ColMajor dense & 4-block partition
  {
    const Index bm = 96;
    const Index bn = 560;  // exercises FWHT + multi-slab kColChunk=256 in apply_subblock_left
    using RowMatXd = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    using RowMatXf = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    MatrixXd D = MatrixXd::Zero(bm, bn);
    hsk::detail::SplitMix64 rng(12345ULL);
    for (Index j = 0; j < bn; ++j) {
      for (Index i = 0; i < bm; ++i) {
        const double u = static_cast<double>(rng.next() >> 11) * 0x1.0p-53 - 0.5;
        D(i, j) = u;
      }
    }
    RowMatXd D_row = D;
    Eigen::MatrixXf D_col_f = D.cast<float>();
    RowMatXf D_row_f = D_col_f;

    StreamingLowRank sk_col(bm, bn, 8, 6, 4.0, 8.0, 99ULL);
    StreamingLowRank sk_row(bm, bn, 8, 6, 4.0, 8.0, 99ULL);
    StreamingLowRank sk_blk(bm, bn, 8, 6, 4.0, 8.0, 99ULL);

    sk_col.update_dense(D, 0.75);
    sk_row.update_dense_block(D_row, 0, 0, 0.75);
    HSK_CHECK((sk_col.yt() - sk_row.yt()).cwiseAbs().maxCoeff() < 1e-12);
    HSK_CHECK((sk_col.w() - sk_row.w()).cwiseAbs().maxCoeff() < 1e-12);

    // 4 disjoint blocks summing to full update_dense
    const Index rm = 37, cm = 275;
    sk_blk.update_dense_block(D.topLeftCorner(rm, cm), 0, 0, 0.75);
    sk_blk.update_dense_block(D_row.topRightCorner(rm, bn - cm), 0, cm, 0.75);
    sk_blk.update_dense_block(D.bottomLeftCorner(bm - rm, cm), rm, 0, 0.75);
    sk_blk.update_dense_block(D_row.bottomRightCorner(bm - rm, bn - cm), rm, cm, 0.75);
    HSK_CHECK((sk_col.yt() - sk_blk.yt()).cwiseAbs().maxCoeff() < 1e-12);
    HSK_CHECK((sk_col.w() - sk_blk.w()).cwiseAbs().maxCoeff() < 1e-12);

    // Exact sub-block turnstile deletion
    sk_blk.update_dense_block(D.topLeftCorner(rm, cm), 0, 0, -0.75);
    sk_blk.update_dense_block(D_row.topRightCorner(rm, bn - cm), 0, cm, -0.75);
    sk_blk.update_dense_block(D.bottomLeftCorner(bm - rm, cm), rm, 0, -0.75);
    sk_blk.update_dense_block(D_row.bottomRightCorner(bm - rm, bn - cm), rm, cm, -0.75);
    HSK_CHECK(sk_blk.yt().cwiseAbs().maxCoeff() < 1e-12);
    HSK_CHECK(sk_blk.w().cwiseAbs().maxCoeff() < 1e-12);

    // float32 COO, CSR, and RowMajor/ColMajor dense parity
    std::vector<std::int32_t> indptr(static_cast<std::size_t>(bm + 1), 0);
    std::vector<std::int32_t> indices;
    std::vector<std::int32_t> coo_r, coo_c;
    std::vector<float> csr_v;
    indices.reserve(static_cast<std::size_t>(bm * bn));
    coo_r.reserve(static_cast<std::size_t>(bm * bn));
    coo_c.reserve(static_cast<std::size_t>(bm * bn));
    csr_v.reserve(static_cast<std::size_t>(bm * bn));
    for (Index i = 0; i < bm; ++i) {
      for (Index j = 0; j < bn; ++j) {
        const float vf = D_row_f(i, j);
        coo_r.push_back(static_cast<std::int32_t>(i));
        coo_c.push_back(static_cast<std::int32_t>(j));
        indices.push_back(static_cast<std::int32_t>(j));
        csr_v.push_back(vf);
      }
      indptr[static_cast<std::size_t>(i + 1)] = static_cast<std::int32_t>(indices.size());
    }

    StreamingLowRank sk_f32_col(bm, bn, 8, 6, 4.0, 8.0, 99ULL);
    StreamingLowRank sk_f32_row(bm, bn, 8, 6, 4.0, 8.0, 99ULL);
    StreamingLowRank sk_f32_csr(bm, bn, 8, 6, 4.0, 8.0, 99ULL);
    StreamingLowRank sk_f32_coo(bm, bn, 8, 6, 4.0, 8.0, 99ULL);

    sk_f32_col.update_dense_block(D_col_f, 0, 0, 0.5);
    sk_f32_row.update_dense_block(D_row_f, 0, 0, 0.5);
    sk_f32_csr.update_csr<std::int32_t, float>(
        indptr.data(), indices.data(), csr_v.data(), csr_v.size(), 0.5);
    sk_f32_coo.update_coo<std::int32_t, float>(
        coo_r.data(), coo_c.data(), csr_v.data(), csr_v.size(), 0.5);

    HSK_CHECK((sk_f32_col.yt() - sk_f32_row.yt()).cwiseAbs().maxCoeff() < 1e-12);
    HSK_CHECK((sk_f32_col.w() - sk_f32_row.w()).cwiseAbs().maxCoeff() < 1e-12);
    HSK_CHECK(sk_f32_col.serialize() == sk_f32_row.serialize());
    HSK_CHECK(sk_f32_csr.serialize() == sk_f32_coo.serialize());
    const auto f32_blob = sk_f32_csr.serialize();
    StreamingLowRank::verify_buffer(f32_blob.data(), f32_blob.size());
    HSK_CHECK((sk_f32_col.yt() - sk_f32_csr.yt()).cwiseAbs().maxCoeff() < 1e-11);
    HSK_CHECK((sk_f32_col.w() - sk_f32_csr.w()).cwiseAbs().maxCoeff() < 1e-11);
    HSK_CHECK((sk_f32_csr.yt() - sk_f32_coo.yt()).cwiseAbs().maxCoeff() < 1e-12);
    HSK_CHECK((sk_f32_csr.w() - sk_f32_coo.w()).cwiseAbs().maxCoeff() < 1e-12);

    // Atomic rollback & empty/oversized/underflow contracts on StreamingLowRank
    const MatrixXd yt_snap = sk_f32_csr.yt();
    const MatrixXd w_snap = sk_f32_csr.w();
    // Valid empty blocks -> clean no-op even with nullptr data
    sk_f32_csr.update_dense_strided<float>(nullptr, 0, 10, 10, 1, bm, 0, 1.0);
    sk_f32_csr.update_dense_strided<float>(nullptr, 10, 0, 1, 10, 0, bn, 1.0);
    HSK_CHECK(sk_f32_csr.yt() == yt_snap && sk_f32_csr.w() == w_snap);

    // Negative dims -> invalid_argument; oversized dims -> out_of_range (no underflow)
    HSK_CHECK(throws_type<std::invalid_argument>(
        [&]() { sk_f32_csr.update_dense_strided<float>(nullptr, -1, 4, 4, 1, 0, 0, 1.0); }));
    HSK_CHECK(throws_type<std::out_of_range>(
        [&]() { sk_f32_csr.update_dense_strided<float>(D_row_f.data(), bm + 5, 4, 4, 1, 0, 0, 1.0); }));
    HSK_CHECK(throws_type<std::out_of_range>(
        [&]() { sk_f32_csr.update_dense_strided<float>(nullptr, 0, 4, 4, 1, bm + 1, 0, 1.0); }));
    HSK_CHECK(throws_type<std::invalid_argument>([&]() {
      sk_f32_csr.update_dense_strided<float>(
          nullptr, 0, 4, 4, 1, 0, 0, std::numeric_limits<double>::quiet_NaN());
    }));

    // NaN entry with scale=0.0 MUST still throw invalid_argument
    RowMatXf bad_blk = RowMatXf::Ones(4, 4);
    bad_blk(3, 3) = std::numeric_limits<float>::quiet_NaN();
    HSK_CHECK(throws_type<std::invalid_argument>(
        [&]() { sk_f32_csr.update_dense_block(bad_blk, 0, 0, 0.0); }));
    HSK_CHECK(sk_f32_csr.yt() == yt_snap && sk_f32_csr.w() == w_snap);
  }

  // 6. Zero-copy CsrMatView<int32_t, float> and StridedDenseView<float> in hsk::rsvd
  {
    Eigen::MatrixXf A_f = A.cast<float>();
    hsk::StridedDenseView<float> dview{A_f.data(), m, n, 1, m};
    dview.validate_finite();
    const SvdResult svd_dv = hsk::rsvd(dview, opts);
    const MatrixXd A_dv = svd_dv.U * svd_dv.S.asDiagonal() * svd_dv.V.transpose();
    HSK_CHECK((A - A_dv).norm() / A.norm() < 1e-5);
    HSK_CHECK(hsk::residual_norm_estimate(dview, svd_dv.U) >= 0.0);

    std::vector<std::int32_t> ip(static_cast<std::size_t>(m + 1), 0);
    std::vector<std::int32_t> ix;
    std::vector<float> dv;
    for (Index i = 0; i < m; ++i) {
      for (Index j = 0; j < n; ++j) {
        ix.push_back(static_cast<std::int32_t>(j));
        dv.push_back(A_f(i, j));
      }
      ip[static_cast<std::size_t>(i + 1)] = static_cast<std::int32_t>(ix.size());
    }
    hsk::CsrMatView<std::int32_t, float> cview{m, n, ip.data(), ix.data(), dv.data(), dv.size()};
    cview.validate();
    const SvdResult svd_cv = hsk::rsvd(cview, opts);
    const MatrixXd A_cv = svd_cv.U * svd_cv.S.asDiagonal() * svd_cv.V.transpose();
    HSK_CHECK((A - A_cv).norm() / A.norm() < 1e-5);
    HSK_CHECK(hsk::spectral_norm_estimate(cview) > 0.0);
  }

  // 7. Track 1.6: nystrom_cpu.hpp implicit kernel matmul, Nystrom fit, (batched) PCG, predict
  {
    using RowMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    const Index nn = 150, dd = 4;
    RowMat X(nn, dd);
    hsk::detail::SplitMix64 rng(777ULL);
    for (Index i = 0; i < nn; ++i)
      for (Index f = 0; f < dd; ++f)
        X(i, f) = static_cast<double>(rng.next() >> 11) * 0x1.0p-53 * 2.0 - 1.0;
    const double gamma = 0.4;
    auto dense_k = [&](const RowMat& A, const RowMat& B, hsk::KernelType kt) {
      MatrixXd G = A * B.transpose();
      if (kt == hsk::KernelType::Linear) return G;
      const Eigen::VectorXd na = A.rowwise().squaredNorm(), nb = B.rowwise().squaredNorm();
      for (Index c = 0; c < G.cols(); ++c)
        for (Index r = 0; r < G.rows(); ++r) {
          if (kt == hsk::KernelType::RBF)
            G(r, c) = std::exp(-gamma * std::max(0.0, na(r) + nb(c) - 2.0 * G(r, c)));
          else
            G(r, c) = G(r, c) / std::sqrt(na(r) * nb(c));
        }
      return G;
    };
    MatrixXd Om(nn, 3);
    hsk::detail::fill_gaussian_splitmix64(Om.data(), static_cast<std::size_t>(Om.size()), 5ULL);
    for (auto kt : {hsk::KernelType::RBF, hsk::KernelType::Linear, hsk::KernelType::Cosine}) {
      const MatrixXd Kd = dense_k(X, X, kt);
      MatrixXd Y(nn, 3);
      hsk::implicit_kernel_matmul(kt, X.data(), nn, X.data(), nn, dd, gamma, Om, Y, 37);  // symmetric
      HSK_CHECK((Y - Kd * Om).cwiseAbs().maxCoeff() < 1e-11);
      RowMat Xc = X;  // distinct pointer -> general path
      hsk::implicit_kernel_matmul(kt, X.data(), nn, Xc.data(), nn, dd, gamma, Om, Y, 64);
      HSK_CHECK((Y - Kd * Om).cwiseAbs().maxCoeff() < 1e-11);
    }

    hsk::NystromConfig cfg;
    cfg.kernel = hsk::KernelType::RBF;
    cfg.gamma = gamma;
    cfg.rank = 30;
    cfg.oversample = 10;
    cfg.power_iters = 1;
    cfg.seed = 9ULL;
    const hsk::NystromFactors fac = hsk::implicit_nystrom_fit(X.data(), nn, dd, cfg, 64);
    HSK_CHECK(fac.U.rows() == nn && fac.U.cols() == 30 && fac.Lambda.size() == 30);
    HSK_CHECK((fac.U.transpose() * fac.U - MatrixXd::Identity(30, 30)).cwiseAbs().maxCoeff() < 1e-10);
    HSK_CHECK((fac.Lambda.array() >= 0.0).all());
    const MatrixXd K = dense_k(X, X, hsk::KernelType::RBF);
    const MatrixXd K_hat = fac.U * fac.Lambda.asDiagonal() * fac.U.transpose();
    {
      Eigen::SelfAdjointEigenSolver<MatrixXd> es(K);
      const Eigen::VectorXd ev = es.eigenvalues().reverse();
      const double opt = ev.tail(nn - 30).norm();  // best rank-30 Frobenius error
      HSK_CHECK((K - K_hat).norm() <= 5.0 * opt + 1e-8 * K.norm());
    }

    // Deterministic across tile sizes (same seed -> same factors up to rounding)
    const hsk::NystromFactors fac2 = hsk::implicit_nystrom_fit(X.data(), nn, dd, cfg, 1024);
    HSK_CHECK((fac.Lambda - fac2.Lambda).cwiseAbs().maxCoeff() < 1e-10 * fac.Lambda(0));

    const double lam = 1e-2;
    MatrixXd Bm(nn, 3);
    hsk::detail::fill_gaussian_splitmix64(Bm.data(), static_cast<std::size_t>(Bm.size()), 21ULL);
    Bm.col(1).setZero();   // masked (inactive) column
    Bm.col(2) *= 1e-200;   // extreme-scale column
    MatrixXd Alpha(nn, 3);
    const hsk::PcgResult pr = hsk::nystrom_pcg_solve_batched(
        hsk::KernelType::RBF, X.data(), nn, dd, gamma, lam, Bm, Alpha, &fac, 1e-10, 300);
    const MatrixXd Kl = K + lam * MatrixXd::Identity(nn, nn);
    const MatrixXd exact = Kl.ldlt().solve(Bm);
    HSK_CHECK(Alpha.col(1).cwiseAbs().maxCoeff() == 0.0);
    HSK_CHECK(pr.col_iters[1] == 0);
    for (Index j : {Index(0), Index(2)}) {
      HSK_CHECK(pr.col_rel_residual[static_cast<std::size_t>(j)] <= 1e-10);
      HSK_CHECK((Alpha.col(j) - exact.col(j)).cwiseAbs().maxCoeff() <=
                1e-6 * exact.col(j).cwiseAbs().maxCoeff());
    }
    Eigen::VectorXd alpha1(nn);
    const Eigen::VectorXd b0 = Bm.col(0);
    const hsk::PcgResult p1 = hsk::nystrom_pcg_solve(hsk::KernelType::RBF, X.data(), nn, dd, gamma,
                                                     lam, b0, alpha1, &fac, 1e-10, 300);
    HSK_CHECK(p1.rel_residual <= 1e-10);
    Eigen::VectorXd alpha_plain(nn);
    const hsk::PcgResult p_plain = hsk::nystrom_pcg_solve(
        hsk::KernelType::RBF, X.data(), nn, dd, gamma, lam, b0, alpha_plain, nullptr, 1e-10, 300);
    HSK_CHECK(p1.iters <= p_plain.iters);

    const RowMat Xt = X.topRows(11);
    const MatrixXd a0 = Alpha.leftCols(1);
    const MatrixXd Yhat = hsk::implicit_kernel_predict(hsk::KernelType::RBF, Xt.data(), 11, X.data(),
                                                       nn, dd, gamma, a0, 16);
    HSK_CHECK((Yhat - dense_k(Xt, X, hsk::KernelType::RBF) * a0).cwiseAbs().maxCoeff() < 1e-11);

    // Validation contracts
    const MatrixXd a_short = Alpha.topRows(nn - 1);
    HSK_CHECK(throws_type<std::invalid_argument>([&]() {
      hsk::implicit_kernel_predict(hsk::KernelType::RBF, Xt.data(), 11, X.data(), nn, dd, gamma,
                                   a_short, 16);
    }));
    RowMat Xbad = X;
    Xbad(3, 1) = std::numeric_limits<double>::quiet_NaN();
    HSK_CHECK(throws_type<std::invalid_argument>(
        [&]() { hsk::implicit_nystrom_fit(Xbad.data(), nn, dd, cfg); }));
    hsk::NystromConfig bad_cfg = cfg;
    bad_cfg.rank = 0;
    HSK_CHECK(throws_type<std::invalid_argument>(
        [&]() { hsk::implicit_nystrom_fit(X.data(), nn, dd, bad_cfg); }));
    HSK_CHECK(throws_type<std::invalid_argument>([&]() {
      hsk::nystrom_pcg_solve_batched(hsk::KernelType::RBF, X.data(), nn, dd, gamma, -1.0, Bm, Alpha);
    }));
  }

  // 8. fwht_soa8 bit-exactness vs scalar radix-4/2 FWHT (both even and odd log2(N))
  {
    for (std::size_t N : {std::size_t(16), std::size_t(32), std::size_t(64),
                          std::size_t(128), std::size_t(256), std::size_t(512)}) {
      std::vector<double> raw(8 * N);
      hsk::detail::fill_gaussian_splitmix64(raw.data(), raw.size(), 9001ULL ^ N);
      std::vector<double> soa(8 * N);
      for (std::size_t c = 0; c < N; ++c) {
        for (std::size_t r = 0; r < 8; ++r) {
          soa[c * 8 + r] = raw[r * N + c];
        }
      }
      hsk::HybridSketch::fwht_soa8(soa.data(), N);
      double max_abs_diff = 0.0;
      for (std::size_t r = 0; r < 8; ++r) {
        std::vector<double> row(raw.begin() + static_cast<std::ptrdiff_t>(r * N),
                                raw.begin() + static_cast<std::ptrdiff_t>((r + 1) * N));
        hsk::HybridSketch::fwht_scalar(row.data(), N);
        for (std::size_t c = 0; c < N; ++c) {
          max_abs_diff = std::max(max_abs_diff, std::abs(soa[c * 8 + r] - row[c]));
        }
      }
      HSK_CHECK(max_abs_diff == 0.0);
    }
  }

  // 9. CholQR2 orthogonality on well-conditioned and kappa = 1e10 inputs (unmutated fallback)
  {
    const Index mr = 200, nc = 16;
    MatrixXd M_good(mr, nc);
    hsk::detail::fill_gaussian_splitmix64(M_good.data(), static_cast<std::size_t>(M_good.size()), 31415ULL);
    MatrixXd Q_c = M_good;
    MatrixXd R_c;
    HSK_CHECK(hsk::detail::cholqr2_inplace(Q_c, &R_c));
    const double orth_good = (Q_c.transpose() * Q_c - MatrixXd::Identity(nc, nc)).cwiseAbs().maxCoeff();
    const double recon_good = (Q_c * R_c - M_good).norm() / M_good.norm();
    HSK_CHECK(orth_good <= 1e-13);
    HSK_CHECK(recon_good <= 1e-13);

    // Construct ill-conditioned matrix with kappa = 1e10
    MatrixXd G_u(mr, nc), G_v(nc, nc);
    hsk::detail::fill_gaussian_splitmix64(G_u.data(), static_cast<std::size_t>(G_u.size()), 27182ULL);
    hsk::detail::fill_gaussian_splitmix64(G_v.data(), static_cast<std::size_t>(G_v.size()), 14142ULL);
    const MatrixXd U_o = hsk::detail::orth_householder(G_u);
    const MatrixXd V_o = hsk::detail::orth_householder(G_v);
    hsk::VectorXd sig(nc);
    for (Index j = 0; j < nc; ++j) {
      sig(j) = std::pow(10.0, -10.0 * static_cast<double>(j) / static_cast<double>(nc - 1));
    }
    const MatrixXd M_ill = U_o * sig.asDiagonal() * V_o.transpose();

    MatrixXd Q_try = M_ill;
    HSK_CHECK(!hsk::detail::cholqr2_inplace(Q_try));

    const MatrixXd Q_ill = hsk::detail::orth(M_ill);
    const double orth_ill = (Q_ill.transpose() * Q_ill - MatrixXd::Identity(nc, nc)).cwiseAbs().maxCoeff();
    HSK_CHECK(orth_ill <= 1e-13);

    MatrixXd Q_t, R_t;
    hsk::detail::thin_qr(M_ill, Q_t, R_t);
    HSK_CHECK((Q_t.transpose() * Q_t - MatrixXd::Identity(nc, nc)).cwiseAbs().maxCoeff() <= 1e-13);
    HSK_CHECK((Q_t * R_t - M_ill).norm() / M_ill.norm() <= 1e-13);

    const SvdResult svd_ill = hsk::detail::svd_from_Bt(V_o, M_ill, nc);
    HSK_CHECK((svd_ill.S - sig).cwiseAbs().maxCoeff() <= 1e-11);
    HSK_CHECK((svd_ill.V.transpose() * svd_ill.V - MatrixXd::Identity(nc, nc)).cwiseAbs().maxCoeff() <= 1e-13);
  }

  // 10. 96-byte HSK2 round-trip (CountSketchSRHT & PureSparseStack zeta in {4, 6}),
  //     exact turnstile deletion (+1e5/-1e5), cross-family merge rejection,
  //     read-only 88-byte HSK1 backward-compat deserialization, and shared-operator cache.
  {
    StreamingLowRank sk_cs(m, n, 4, 8, 4.0, 8.0, 42ULL);
    sk_cs.update_dense(A);

    // Shared-operator constructor produces identical state while reusing operator pointers
    StreamingLowRank sk_cs_shared(m, n, 4, 8, 4.0, 8.0, 42ULL, sk_cs.om_ptr(), sk_cs.psi_ptr());
    HSK_CHECK(sk_cs_shared.om_ptr().get() == sk_cs.om_ptr().get());
    HSK_CHECK(sk_cs_shared.psi_ptr().get() == sk_cs.psi_ptr().get());
    sk_cs_shared.update_dense(A);
    HSK_CHECK(sk_cs_shared.yt() == sk_cs.yt() && sk_cs_shared.w() == sk_cs.w());

    // Legacy 88-byte HSK1 backward-compat round-trip
    const std::vector<std::uint8_t> blob_v1 = sk_cs.serialize();
    const std::size_t expected_payload =
        static_cast<std::size_t>(sk_cs.yt().size() + sk_cs.w().size()) * 8;
    HSK_CHECK(blob_v1.size() == hsk::detail::kHeaderBytes + expected_payload);
    HSK_CHECK(hsk::detail::load_pod<std::uint32_t>(blob_v1.data(), 0) == hsk::detail::kMagic);
    const auto info_v1 = StreamingLowRank::inspect_buffer(blob_v1.data(), blob_v1.size());
    HSK_CHECK(info_v1.format_version == 1 && info_v1.family == hsk::SketchFamily::CountSketchSRHT);
    HSK_CHECK(info_v1.m == m && info_v1.n == n && info_v1.c_factor == 8.0);
    const StreamingLowRank from_v1 =
        StreamingLowRank::deserialize_from_buffer(blob_v1.data(), blob_v1.size());
    HSK_CHECK(from_v1.family() == hsk::SketchFamily::CountSketchSRHT);
    HSK_CHECK(from_v1.yt() == sk_cs.yt() && from_v1.w() == sk_cs.w());

    // 96-byte HSK2 round-trip for CountSketchSRHT
    const std::vector<std::uint8_t> blob_cs_v2 = sk_cs.serialize_v2();
    HSK_CHECK(blob_cs_v2.size() == sk_cs.serialized_size_v2());
    HSK_CHECK(blob_cs_v2.size() == hsk::detail::kHeaderBytesV2 + expected_payload);
    HSK_CHECK(hsk::detail::load_pod<std::uint32_t>(blob_cs_v2.data(), 0) == hsk::detail::kMagicV2);
    HSK_CHECK(hsk::detail::load_pod<std::uint32_t>(blob_cs_v2.data(), 4) == hsk::detail::kFormatVersionV2);
    HSK_CHECK(hsk::detail::load_pod<std::uint64_t>(blob_cs_v2.data(), 80) == 0ULL);
    const auto info_cs_v2 = StreamingLowRank::verify_buffer(blob_cs_v2.data(), blob_cs_v2.size());
    HSK_CHECK(info_cs_v2.format_version == 2 && info_cs_v2.family == hsk::SketchFamily::CountSketchSRHT);
    HSK_CHECK(info_cs_v2.c_factor == 8.0 && info_cs_v2.seed == 42ULL);
    const StreamingLowRank from_cs_v2 =
        StreamingLowRank::deserialize_from_buffer(blob_cs_v2.data(), blob_cs_v2.size());
    HSK_CHECK(from_cs_v2.yt() == sk_cs.yt() && from_cs_v2.w() == sk_cs.w());

    // Merging HSK2 + HSK2 raw buffers
    std::vector<std::uint8_t> merged_cs_v2(blob_cs_v2.size());
    StreamingLowRank::merge_buffers(blob_cs_v2.data(), blob_cs_v2.size(),
                                    blob_cs_v2.data(), blob_cs_v2.size(),
                                    merged_cs_v2.data(), merged_cs_v2.size());
    const StreamingLowRank sk_cs_2x =
        StreamingLowRank::deserialize_from_buffer(merged_cs_v2.data(), merged_cs_v2.size());
    HSK_CHECK((sk_cs_2x.yt() - 2.0 * sk_cs.yt()).cwiseAbs().maxCoeff() < 1e-12);
    HSK_CHECK((sk_cs_2x.w() - 2.0 * sk_cs.w()).cwiseAbs().maxCoeff() < 1e-12);

    // Pure SparseStack for zeta in {4, 6}
    for (int zeta : {4, 6}) {
      StreamingLowRank sk_ss_dense =
          StreamingLowRank::make_sparse_stack(m, n, 4, 8, 4.0, zeta, zeta, 42ULL);
      StreamingLowRank sk_ss_coo =
          StreamingLowRank::make_sparse_stack(m, n, 4, 8, 4.0, zeta, zeta, 42ULL);
      sk_ss_dense.update_dense(A);
      sk_ss_coo.update_coo(rows.data(), cols.data(), vals.data(), vals.size());
      HSK_CHECK(sk_ss_dense.family() == hsk::SketchFamily::PureSparseStack);
      HSK_CHECK(sk_ss_dense.zeta_omega() == zeta && sk_ss_dense.zeta_psi() == zeta);
      HSK_CHECK((sk_ss_dense.yt() - sk_ss_coo.yt()).cwiseAbs().maxCoeff() < 1e-11);
      HSK_CHECK((sk_ss_dense.w() - sk_ss_coo.w()).cwiseAbs().maxCoeff() < 1e-11);

      // Verify bit-identical SplitMix64 word-slicing spec directly
      {
        const auto& om_ss = *sk_ss_dense.ss_om_ptr();
        constexpr std::uint64_t kGolden = 0x9E3779B97F4A7C15ULL;
        const Index dim = om_ss.out_dim();
        const double inv_sqrt_z = 1.0 / std::sqrt(static_cast<double>(zeta));
        std::vector<std::uint64_t> bt(static_cast<std::size_t>(zeta));
        std::vector<std::uint32_t> ot(static_cast<std::size_t>(zeta));
        std::uint32_t off = 0;
        for (int t = 0; t < zeta; ++t) {
          bt[static_cast<std::size_t>(t)] =
              static_cast<std::uint64_t>(dim / zeta + (t < (dim % zeta) ? 1 : 0));
          ot[static_cast<std::size_t>(t)] = off;
          off += static_cast<std::uint32_t>(bt[static_cast<std::size_t>(t)]);
        }
        const auto loc = om_ss.locate(17);
        for (int p = 0; p < zeta / 2; ++p) {
          const std::uint64_t w = hsk::detail::splitmix64(
              42ULL ^ (static_cast<std::uint64_t>(17) * kGolden + static_cast<std::uint64_t>(p)));
          const std::uint64_t lo = w & 0xFFFFFFFFULL;
          const std::uint64_t hi = w >> 32;
          const std::uint32_t i0 = ot[static_cast<std::size_t>(2 * p)] +
                                   static_cast<std::uint32_t>((lo * bt[static_cast<std::size_t>(2 * p)]) >> 32);
          const std::uint32_t i1 = ot[static_cast<std::size_t>(2 * p + 1)] +
                                   static_cast<std::uint32_t>((hi * bt[static_cast<std::size_t>(2 * p + 1)]) >> 32);
          const double s0 = (w & 1ULL) ? -inv_sqrt_z : inv_sqrt_z;
          const double s1 = (w & (1ULL << 32)) ? -inv_sqrt_z : inv_sqrt_z;
          HSK_CHECK(loc.idx[2 * p] == i0 && loc.sgn[2 * p] == s0);
          HSK_CHECK(loc.idx[2 * p + 1] == i1 && loc.sgn[2 * p + 1] == s1);
        }
      }

      // Reconstruct rank-2 A via finalize
      const SvdResult svd_ss = sk_ss_dense.finalize(4);
      const MatrixXd A_ss = svd_ss.U * svd_ss.S.asDiagonal() * svd_ss.V.transpose();
      HSK_CHECK((A - A_ss).norm() / A.norm() < 1e-10);

      // 96-byte HSK2 serialization & round-trip
      const std::vector<std::uint8_t> blob_ss = sk_ss_dense.serialize_v2();
      HSK_CHECK(blob_ss.size() == hsk::detail::kHeaderBytesV2 + expected_payload);
      HSK_CHECK(blob_ss == sk_ss_dense.serialize());
      const auto info_ss = StreamingLowRank::verify_buffer(blob_ss.data(), blob_ss.size());
      HSK_CHECK(info_ss.format_version == 2 && info_ss.family == hsk::SketchFamily::PureSparseStack);
      HSK_CHECK(info_ss.zeta_omega == zeta && info_ss.zeta_psi == zeta);
      const StreamingLowRank restored_ss =
          StreamingLowRank::deserialize_from_buffer(blob_ss.data(), blob_ss.size());
      HSK_CHECK(restored_ss.family() == hsk::SketchFamily::PureSparseStack);
      HSK_CHECK(restored_ss.yt() == sk_ss_dense.yt() && restored_ss.w() == sk_ss_dense.w());

      // Exact turnstile deletion (+1e5 / -1e5 -> error < 1e-11)
      StreamingLowRank sk_turn =
          StreamingLowRank::make_sparse_stack(m, n, 4, 8, 4.0, zeta, zeta, 42ULL);
      const std::int64_t tr[4] = {1, 13, 37, 63};
      const std::int64_t tc[4] = {2, 19, 29, 47};
      const double tv_pos[4] = {1e5, -1e5, 1e5, 1e5};
      const double tv_neg[4] = {-1e5, 1e5, -1e5, -1e5};
      sk_turn.update_coo(tr, tc, tv_pos, 4);
      sk_turn.update_coo(tr, tc, tv_neg, 4);
      HSK_CHECK(sk_turn.yt().cwiseAbs().maxCoeff() < 1e-11);
      HSK_CHECK(sk_turn.w().cwiseAbs().maxCoeff() < 1e-11);

      // Also turnstile deletion on top of existing sketch state (+1e5 / -1e5 single entry)
      const MatrixXd yt_before_t = sk_ss_dense.yt();
      const MatrixXd w_before_t = sk_ss_dense.w();
      sk_ss_dense.update(7, 11, 1e5);
      sk_ss_dense.update(7, 11, -1e5);
      HSK_CHECK((sk_ss_dense.yt() - yt_before_t).cwiseAbs().maxCoeff() < 1e-11);
      HSK_CHECK((sk_ss_dense.w() - w_before_t).cwiseAbs().maxCoeff() < 1e-11);

      // Cross-family merge rejection (object merge, merge_from_buffer, merge_buffers)
      HSK_CHECK(throws_type<std::invalid_argument>([&]() { sk_cs.merge(restored_ss); }));
      HSK_CHECK(throws_type<std::invalid_argument>([&]() { sk_ss_coo.merge(sk_cs); }));
      HSK_CHECK(throws_type<std::invalid_argument>(
          [&]() { sk_cs.merge_from_buffer(blob_ss.data(), blob_ss.size()); }));
      HSK_CHECK(throws_type<std::invalid_argument>(
          [&]() { sk_ss_coo.merge_from_buffer(blob_cs_v2.data(), blob_cs_v2.size()); }));
      HSK_CHECK(throws_type<std::invalid_argument>(
          [&]() { sk_ss_coo.merge_from_buffer(blob_v1.data(), blob_v1.size()); }));
      std::vector<std::uint8_t> bad_out(blob_ss.size());
      HSK_CHECK(throws_type<std::invalid_argument>([&]() {
        StreamingLowRank::merge_buffers(blob_cs_v2.data(), blob_cs_v2.size(),
                                        blob_ss.data(), blob_ss.size(),
                                        bad_out.data(), bad_out.size());
      }));
    }
  }

  // 11. Tree TSQR parity (< 1e-12), residual_spectral_estimate_right,
  //     and centered block_krylov_svd(..., col_mean) vs explicit (A - 1*mu^T)
  //     on dense & CSR including mean = 1e6 cancellation stress.
  {
    // 11a. Tree TSQR parity across 1 vs 4 threads on tall matrix (multiple 256-row blocks)
    const Index tm = 1536, tn = 48;
    MatrixXd U_t(tm, 5), V_t(tn, 5);
    hsk::detail::fill_gaussian_splitmix64(U_t.data(), static_cast<std::size_t>(U_t.size()), 501ULL);
    hsk::detail::fill_gaussian_splitmix64(V_t.data(), static_cast<std::size_t>(V_t.size()), 502ULL);
    U_t = hsk::detail::orth(U_t);
    V_t = hsk::detail::orth(V_t);
    hsk::VectorXd s_t(5);
    s_t << 25.0, 12.0, 5.0, 2.0, 0.8;
    MatrixXd Noise(tm, tn);
    hsk::detail::fill_gaussian_splitmix64(Noise.data(), static_cast<std::size_t>(Noise.size()), 503ULL);
    const MatrixXd A_tall = U_t * s_t.asDiagonal() * V_t.transpose() + 1e-3 * Noise;

    hsk::BlockKrylovOptions bopts;
    bopts.rank = 5;
    bopts.oversample = 6;
    bopts.power_iters = 2;
    bopts.seed = 101ULL;
    bopts.compute_u = true;

    hsk::set_num_threads(1);
    const SvdResult r1 = hsk::block_krylov_svd(A_tall, bopts);
    hsk::set_num_threads(4);
    const SvdResult r4 = hsk::block_krylov_svd(A_tall, bopts);
    hsk::set_num_threads(1);
    HSK_CHECK((r1.S - r4.S).cwiseAbs().maxCoeff() < 1e-12);
    HSK_CHECK((r1.V - r4.V * (r4.V.transpose() * r1.V)).norm() < 1e-12);
    HSK_CHECK((r1.U - r4.U * (r4.U.transpose() * r1.U)).norm() < 1e-12);

    // 11b. residual_spectral_estimate_right (compute_u = false) on dense & CSR views
    const Index rm = 120, rn = 60;
    MatrixXd G1(rm, rn), G2(rn, rn);
    hsk::detail::fill_gaussian_splitmix64(G1.data(), static_cast<std::size_t>(G1.size()), 601ULL);
    hsk::detail::fill_gaussian_splitmix64(G2.data(), static_cast<std::size_t>(G2.size()), 602ULL);
    const MatrixXd Ur = hsk::detail::orth(G1);
    const MatrixXd Vr = hsk::detail::orth(G2);
    hsk::VectorXd sr = hsk::VectorXd::Zero(rn);
    sr(0) = 12.0; sr(1) = 6.0; sr(2) = 3.0; sr(3) = 0.5; sr(4) = 0.2;
    for (Index j = 5; j < rn; ++j) sr(j) = 0.05 * std::pow(0.9, static_cast<double>(j - 5));
    const MatrixXd B_spec = Ur * sr.asDiagonal() * Vr.transpose();

    hsk::BlockKrylovOptions ropts;
    ropts.rank = 3;
    ropts.oversample = 8;
    ropts.power_iters = 3;
    ropts.seed = 202ULL;
    ropts.compute_u = false;

    hsk::StridedDenseView<double> b_dview{B_spec.data(), rm, rn, 1, rm};
    const SvdResult r_right = hsk::block_krylov_svd(b_dview, ropts);
    HSK_CHECK(r_right.U.size() == 0 && r_right.V.rows() == rn && r_right.V.cols() == 3);
    const double est_dense = hsk::residual_spectral_estimate_right(b_dview, r_right.V, 25, 11ULL);
    HSK_CHECK(est_dense > 0.45 && est_dense < 0.55);

    std::vector<std::int32_t> bip(static_cast<std::size_t>(rm + 1), 0);
    std::vector<std::int32_t> bix;
    std::vector<double> bval;
    for (Index i = 0; i < rm; ++i) {
      for (Index j = 0; j < rn; ++j) {
        bix.push_back(static_cast<std::int32_t>(j));
        bval.push_back(B_spec(i, j));
      }
      bip[static_cast<std::size_t>(i + 1)] = static_cast<std::int32_t>(bix.size());
    }
    hsk::CsrMatView<std::int32_t, double> b_cview{rm, rn, bip.data(), bix.data(), bval.data(), bval.size()};
    const double est_csr = hsk::residual_spectral_estimate_right(b_cview, r_right.V, 25, 11ULL);
    HSK_CHECK(std::abs(est_dense - est_csr) < 1e-11);

    // 11c. Centered block_krylov_svd(..., col_mean) vs explicit (A - 1*mu^T) with mean = 1e6 stress
    const Index cm = 320, cn = 32;
    MatrixXd Uc(cm, 3), Vc(cn, 3);
    hsk::detail::fill_gaussian_splitmix64(Uc.data(), static_cast<std::size_t>(Uc.size()), 701ULL);
    hsk::detail::fill_gaussian_splitmix64(Vc.data(), static_cast<std::size_t>(Vc.size()), 702ULL);
    Uc.rowwise() -= Uc.colwise().mean();
    Uc = hsk::detail::orth(Uc);
    Vc = hsk::detail::orth(Vc);
    hsk::VectorXd sc(3);
    sc << 18.0, 7.0, 2.5;
    const MatrixXd Delta = Uc * sc.asDiagonal() * Vc.transpose();
    hsk::VectorXd mu(cn);
    for (Index j = 0; j < cn; ++j) mu(j) = 1e6 + 13.25 * static_cast<double>(j + 1);
    const MatrixXd A_shifted = Delta.rowwise() + mu.transpose();
    const MatrixXd A_explicit = A_shifted.rowwise() - mu.transpose();

    hsk::BlockKrylovOptions copts;
    copts.rank = 3;
    copts.oversample = 6;
    copts.power_iters = 2;
    copts.seed = 303ULL;
    copts.compute_u = true;

    const SvdResult svd_exp = hsk::block_krylov_svd(A_explicit, copts);
    hsk::StridedDenseView<double> sh_dview{A_shifted.data(), cm, cn, 1, cm};
    const SvdResult svd_cdense = hsk::block_krylov_svd(sh_dview, copts, nullptr, &mu);
    HSK_CHECK((svd_cdense.S - sc).cwiseAbs().maxCoeff() < 1e-7);
    HSK_CHECK((svd_cdense.S - svd_exp.S).cwiseAbs().maxCoeff() < 1e-9);
    HSK_CHECK((svd_cdense.V - svd_exp.V * (svd_exp.V.transpose() * svd_cdense.V)).norm() < 1e-9);
    HSK_CHECK((svd_cdense.U - svd_exp.U * (svd_exp.U.transpose() * svd_cdense.U)).norm() < 1e-9);

    // Dense-stored CSR with mean = 1e6 cancellation stress
    std::vector<std::int32_t> sip(static_cast<std::size_t>(cm + 1), 0);
    std::vector<std::int32_t> six;
    std::vector<double> sval;
    for (Index i = 0; i < cm; ++i) {
      for (Index j = 0; j < cn; ++j) {
        six.push_back(static_cast<std::int32_t>(j));
        sval.push_back(A_shifted(i, j));
      }
      sip[static_cast<std::size_t>(i + 1)] = static_cast<std::int32_t>(six.size());
    }
    hsk::CsrMatView<std::int32_t, double> sh_cview{cm, cn, sip.data(), six.data(), sval.data(), sval.size()};
    const SvdResult svd_ccsr = hsk::block_krylov_svd(sh_cview, copts, nullptr, &mu);
    HSK_CHECK((svd_ccsr.S - sc).cwiseAbs().maxCoeff() < 1e-7);
    HSK_CHECK((svd_ccsr.S - svd_exp.S).cwiseAbs().maxCoeff() < 1e-9);
    HSK_CHECK((svd_ccsr.V - svd_exp.V * (svd_exp.V.transpose() * svd_ccsr.V)).norm() < 1e-9);
    HSK_CHECK((svd_ccsr.U - svd_exp.U * (svd_exp.U.transpose() * svd_ccsr.U)).norm() < 1e-9);

    // Non-cancelling centered Frobenius norm check at mean = 1e6
    MatrixXd Q_probe = MatrixXd::Identity(cn, 4);
    MatrixXd Z_dense = MatrixXd::Zero(cn, 4), Z_csr = MatrixXd::Zero(cn, 4);
    double frob_dense = 0.0, frob_csr = 0.0;
    hsk::dense_fused_ata<double>(A_shifted.data(), cm, cn, 1, cm, Q_probe.data(), 4,
                                 Z_dense.data(), &frob_dense, &mu);
    hsk::csr_fused_ata<std::int32_t, double>(cm, cn, sip.data(), six.data(), sval.data(), sval.size(),
                                             Q_probe.data(), 4, Z_csr.data(), &frob_csr, &mu);
    const double frob_ref = A_explicit.squaredNorm();
    HSK_CHECK(std::abs(frob_dense - frob_ref) <= 1e-9 * frob_ref);
    HSK_CHECK(std::abs(frob_csr - frob_ref) <= 1e-9 * frob_ref);
    HSK_CHECK((Z_dense - Z_csr).cwiseAbs().maxCoeff() < 1e-8);

    // Genuinely sparse CSR centered Krylov (with empty rows) vs explicit dense (A_sp - 1*mu_sp^T)
    MatrixXd A_sp = MatrixXd::Zero(cm, cn);
    std::vector<std::int32_t> sp_ip(static_cast<std::size_t>(cm + 1), 0);
    std::vector<std::int32_t> sp_ix;
    std::vector<double> sp_val;
    hsk::detail::SplitMix64 srng(888ULL);
    for (Index i = 0; i < cm; ++i) {
      if (i % 10 != 0) {  // leave every 10th row completely empty
        for (Index j = 0; j < cn; ++j) {
          if ((srng.next() & 7ULL) == 0ULL) {
            const double v = static_cast<double>(srng.next() >> 11) * 0x1.0p-53 * 4.0 - 2.0;
            A_sp(i, j) = v;
            sp_ix.push_back(static_cast<std::int32_t>(j));
            sp_val.push_back(v);
          }
        }
      }
      sp_ip[static_cast<std::size_t>(i + 1)] = static_cast<std::int32_t>(sp_ix.size());
    }
    hsk::VectorXd mu_sp = A_sp.colwise().mean().transpose();
    const MatrixXd A_sp_centered = A_sp.rowwise() - mu_sp.transpose();
    hsk::CsrMatView<std::int32_t, double> sp_cview{cm, cn, sp_ip.data(), sp_ix.data(), sp_val.data(), sp_val.size()};
    const SvdResult svd_sp_exp = hsk::block_krylov_svd(A_sp_centered, copts);
    const SvdResult svd_sp_imp = hsk::block_krylov_svd(sp_cview, copts, nullptr, &mu_sp);
    HSK_CHECK((svd_sp_imp.S - svd_sp_exp.S).cwiseAbs().maxCoeff() < 1e-10);
    HSK_CHECK((svd_sp_imp.V * svd_sp_imp.V.transpose() - svd_sp_exp.V * svd_sp_exp.V.transpose()).norm() < 1e-10);
  }

  // 12. v0.3.1 regressions, one numbered row per fix
  {
    auto gaussian = [](Index r, Index c, std::uint64_t seed) {
      MatrixXd G(r, c);
      hsk::detail::fill_gaussian_splitmix64(G.data(), static_cast<std::size_t>(G.size()), seed);
      return G;
    };
    auto op_norm = [](const MatrixXd& M) { return Eigen::JacobiSVD<MatrixXd>(M).singularValues()(0); };
    auto close = [](double got, double want) { return std::abs(got - want) <= 1e-9 * std::abs(want); };
    const MatrixXd slow = hsk::detail::orth(gaussian(90, 70, 1001)) *
                          hsk::VectorXd::LinSpaced(70, 30.0, 1.0).asDiagonal() *
                          hsk::detail::orth(gaussian(70, 70, 1002)).transpose();

    // Row 1: the bound must hold for every seed, also when solver and estimator are given the same one.
    hsk::BlockKrylovOptions bk;
    bk.rank = 12;
    bk.oversample = 0;
    bk.power_iters = 0;
    for (std::uint64_t seed = 0; seed < 64; ++seed) {
      bk.seed = seed;
      const SvdResult r = hsk::block_krylov_svd(slow, bk);
      const double left = op_norm(slow - r.U * (r.U.transpose() * slow));
      const double right = op_norm(slow - (slow * r.V) * r.V.transpose());
      HSK_CHECK(hsk::residual_norm_estimate(slow, r.U, 10, seed) >= left);
      HSK_CHECK(hsk::residual_norm_estimate_right(slow, r.V, 10, seed) >= right);
      HSK_CHECK(hsk::residual_spectral_estimate(slow, r.U, 1, seed) > 0.1 * left);
      HSK_CHECK(hsk::residual_spectral_estimate_right(slow, r.V, 1, seed) > 0.1 * right);
    }
    // Row 1: with the salt of step 0, the first dropped column was replaced by test-matrix column 0.
    for (std::uint64_t seed : {0ULL, 7ULL, 42ULL}) {
      MatrixXd Z = MatrixXd::Zero(200, 2), Q;
      hsk::detail::guarded_orth_against(Z, MatrixXd(200, 0), 0, 1e-13, seed ^ 0x9E3779B97F4A7C15ULL, Q);
      const MatrixXd g = gaussian(200, 1, seed);
      HSK_CHECK((Q.transpose() * g).norm() < 0.5 * g.norm());
      HSK_CHECK((Q.transpose() * Q - MatrixXd::Identity(2, 2)).norm() < 1e-12);
    }

    // Eigen before 3.4.1 crashes, or returns NaN or wrong factors, for about 1% of these rank-deficient matrices.
    for (std::uint64_t base = 0; base < 10; ++base) {
      const MatrixXd full = hsk::detail::orth(gaussian(90, 70, 1001 + 10 * base)) *
                            hsk::VectorXd::LinSpaced(70, 30.0, 1.0).asDiagonal() *
                            hsk::detail::orth(gaussian(70, 70, 1002 + 10 * base)).transpose();
      for (bk.seed = 0; bk.seed < 64; ++bk.seed) {
        const MatrixXd V = hsk::block_krylov_svd(full, bk).V;
        const MatrixXd M = full - (full * V) * V.transpose();
        MatrixXd Us, Vs;
        hsk::VectorXd S;
        hsk::detail::compute_thin_svd(M, S, Us, Vs);
        HSK_CHECK((Us * S.asDiagonal() * Vs.transpose() - M).norm() <= 1e-12 * M.norm());
      }
    }

    // Row 9: non-finite state is never finalized, loaded or merged, and a refused merge changes nothing.
    StreamingLowRank good(20, 12, 3);
    good.update_dense(gaussian(20, 12, 5));
    const MatrixXd yt_ok = good.yt(), w_ok = good.w();
    MatrixXd w_huge = w_ok;
    w_huge(w_huge.rows() - 1, w_huge.cols() - 1) = 1.7e308;  // finite, but doubling it is not
    StreamingLowRank a = good, b = good;
    a.set_state(yt_ok, w_huge);
    b.set_state(yt_ok, w_huge);
    const std::vector<std::uint8_t> b1 = b.serialize(), b2 = b.serialize_v2();
    HSK_CHECK(throws_type<std::invalid_argument>([&]() { a.merge(b); }));
    for (const auto& huge : {b1, b2}) {
      HSK_CHECK(throws_type<std::invalid_argument>([&]() { a.merge_from_buffer(huge.data(), huge.size()); }));
      std::vector<std::uint8_t> out(huge.size());
      HSK_CHECK(throws_type<std::invalid_argument>([&]() {
        StreamingLowRank::merge_buffers(huge.data(), huge.size(), huge.data(), huge.size(), out.data(), out.size());
      }));
    }
    HSK_CHECK(a.yt() == yt_ok && a.w() == w_huge);
    const std::size_t payload = static_cast<std::size_t>(yt_ok.size() + w_ok.size());
    for (std::size_t at : {std::size_t{0}, payload - 1}) {
      std::vector<std::uint8_t> bad = good.serialize();  // NaN payload under a valid checksum
      std::memcpy(bad.data() + hsk::detail::kHeaderBytes + 8 * at, &nan_v, 8);
      auto header = hsk::detail::read_header(bad.data(), bad.size());
      header.checksum = hsk::detail::checksum_bytes(bad.data() + hsk::detail::kHeaderBytes, payload);
      hsk::detail::write_header(bad.data(), header);
      StreamingLowRank::verify_buffer(bad.data(), bad.size());
      HSK_CHECK(throws_type<std::invalid_argument>([&]() { StreamingLowRank::deserialize(bad); }));
      HSK_CHECK(throws_type<std::invalid_argument>([&]() { good.merge_from_buffer(bad.data(), bad.size()); }));
    }
    StreamingLowRank overflowed(20, 12, 3);
    for (int i = 0; i < 64; ++i) overflowed.update(0, 0, 1.7e308);
    HSK_CHECK(!overflowed.yt().allFinite() || !overflowed.w().allFinite());
    HSK_CHECK(throws_type<std::invalid_argument>([&]() { overflowed.finalize(2); }));
    HSK_CHECK(throws_type<std::invalid_argument>([&]() { good.merge(overflowed); }));
    HSK_CHECK(good.yt() == yt_ok && good.w() == w_ok);

    // Row 13: every result scales with A, also where squares of its entries overflow or vanish.
    const MatrixXd A1 = slow.topLeftCorner(40, 30);
    const hsk::VectorXd mean1 = A1.colwise().mean().transpose();
    const MatrixXd Qb = hsk::detail::orth(A1.leftCols(5));
    const MatrixXd Vb = hsk::detail::orth(A1.topRows(5).transpose());
    hsk::RsvdOptions ro;
    ro.rank = 5;
    bk.rank = 5;
    bk.oversample = 3;
    bk.power_iters = 2;
    std::vector<std::int64_t> ip{0}, ix;
    for (Index i = 0; i < 40; ++i) {
      for (Index j = 0; j < 30; ++j) ix.push_back(j);
      ip.push_back(static_cast<std::int64_t>(ix.size()));
    }
    auto summary = [&](double s) {  // every scalar result on A1 * s, divided by s
      const MatrixXd As = A1 * s;
      const hsk::VectorXd mean = mean1 * s;
      const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> Ar = As;
      const hsk::CsrMatView<std::int64_t, double> csr{40, 30, ip.data(), ix.data(), Ar.data(), ix.size()};
      const hsk::StridedDenseView<double> view{As.data(), 40, 30, 1, 40};
      const hsk::SpMat sparse = As.sparseView();
      StreamingLowRank sk(40, 30, 5);
      sk.update_dense(As);
      std::vector<double> out{
          hsk::spectral_norm_estimate(As), hsk::spectral_norm_estimate(csr),
          hsk::residual_norm_estimate(As, Qb), hsk::residual_norm_estimate_right(csr, Vb),
          hsk::residual_spectral_estimate(view, Qb), hsk::residual_spectral_estimate_right(view, Vb),
          hsk::residual_spectral_estimate_right(csr, Vb, 20, 11, &mean),
          hsk::residual_spectral_estimate_right(As, Vb, 20, 11, &mean)};
      for (const SvdResult& r :
           {hsk::block_krylov_svd(As, bk), hsk::block_krylov_svd(view, bk), hsk::block_krylov_svd(csr, bk),
            hsk::block_krylov_svd(view, bk, nullptr, &mean), hsk::block_krylov_svd(csr, bk, nullptr, &mean),
            hsk::rsvd(As, ro), hsk::rsvd(sparse, ro), sk.finalize(5)}) {
        for (Index i = 0; i < r.S.size(); ++i) out.push_back(r.S(i));
        // Reconstruct in two exact steps: U * S * V^T would overflow or vanish on the way.
        out.push_back(op_norm(MatrixXd(As / s) - r.U * (r.S / s).asDiagonal() * r.V.transpose()) * s);
      }
      double est = 0.0;
      out.push_back(static_cast<double>(hsk::adaptive_rsvd(As, 0.55, 30, ro, &est).S.size()) * s);
      out.push_back(est);
      for (double& v : out) v /= s;
      return out;
    };
    const std::vector<double> want = summary(1.0);
    for (double s : {1e-170, 1e-90, 1e76, 1e150}) {
      const std::vector<double> got = summary(s);
      HSK_CHECK(got.size() == want.size());
      for (std::size_t i = 0; i < got.size(); ++i) HSK_CHECK(close(got[i], want[i]));
    }
    HSK_CHECK(hsk::block_krylov_svd(MatrixXd(MatrixXd::Zero(9, 7)), bk).S.isZero(0.0));

    // Row 15: no probes or no iterations is an error, not a perfect score of 0.
    HSK_CHECK(throws_type<std::invalid_argument>([&]() { hsk::residual_norm_estimate(A1, Qb, 0); }));
    HSK_CHECK(throws_type<std::invalid_argument>([&]() { hsk::residual_norm_estimate_right(A1, Vb, -1); }));
    HSK_CHECK(throws_type<std::invalid_argument>([&]() { hsk::residual_spectral_estimate(A1, Qb, 0); }));
    HSK_CHECK(throws_type<std::invalid_argument>([&]() { hsk::residual_spectral_estimate_right(A1, Vb, 0); }));
    HSK_CHECK(throws_type<std::invalid_argument>([&]() { hsk::spectral_norm_estimate(A1, 0); }));
    HSK_CHECK(hsk::residual_norm_estimate(MatrixXd(0, 5), MatrixXd(0, 0)) == 0.0);
  }

  {
    // v0.4.0 warm start: V_init never confines the search, and never touches the certificate probes.
    const auto op_norm = [](const MatrixXd& M) { return Eigen::JacobiSVD<MatrixXd>(M).singularValues()(0); };
    const Index n = 40, r = 5;
    MatrixXd V(n, 20), U(60, 20);
    hsk::detail::fill_gaussian_splitmix64(V.data(), static_cast<std::size_t>(V.size()), 501);
    hsk::detail::fill_gaussian_splitmix64(U.data(), static_cast<std::size_t>(U.size()), 502);
    V = hsk::detail::orth(V);
    U = hsk::detail::orth(U);
    hsk::VectorXd s = hsk::VectorXd::Constant(20, 1e-3);
    s.head(r) = hsk::VectorXd::LinSpaced(r, 9.0, 5.0);
    const MatrixXd A = U * s.asDiagonal() * V.transpose();   // rank 20 of 40
    hsk::BlockKrylovOptions o;
    o.rank = r;
    o.oversample = 0;
    o.power_iters = 3;
    const MatrixXd top = V.leftCols(r), tail = V.rightCols(r), repeated = V.col(19).replicate(1, r);
    const MatrixXd zero = MatrixXd::Zero(n, r);
    for (std::uint64_t seed : {0ULL, 7ULL, 11ULL, 42ULL}) {
      o.seed = seed;
      for (const MatrixXd* init : {&top, &tail, &repeated, &zero}) {
        const hsk::WarmStart w = hsk::warm_start(*init, o, 60, n);
        HSK_CHECK(w.opts.oversample >= hsk::kWarmSafetyCols);
        HSK_CHECK(w.V.cols() == (init == &zero ? 0 : init == &repeated ? 1 : r));
        HSK_CHECK(w.opts.seed != seed && w.certificate_seed != seed && w.certificate_seed != w.opts.seed);
        const Eigen::Ref<const MatrixXd> start(w.V);
        const SvdResult f = hsk::block_krylov_svd(A, w.opts, w.V.cols() ? &start : nullptr);
        HSK_CHECK((f.S - s.head(r)).cwiseAbs().maxCoeff() < 1e-3);
        const double err = op_norm(MatrixXd(A - f.U * (f.U.transpose() * A)));
        HSK_CHECK(hsk::residual_norm_estimate(A, f.U, 10, w.certificate_seed) >= err);
      }
    }
    HSK_CHECK(hsk::detail::matrix_hash(top) != hsk::detail::matrix_hash(tail));
    HSK_CHECK(hsk::detail::matrix_hash(zero) == hsk::detail::matrix_hash(-zero));
    HSK_CHECK(throws_type<std::invalid_argument>([&]() { hsk::warm_start(V.topRows(9), o, 60, n); }));
    HSK_CHECK(throws_type<std::invalid_argument>([&]() { hsk::warm_start(zero * std::nan(""), o, 60, n); }));
  }

  std::cout << "test_hybrid_sketch passed\n";
  return 0;
}
