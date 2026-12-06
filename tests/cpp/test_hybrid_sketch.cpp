#include "hybrid_sketch.hpp"
#include "nystrom_cpu.hpp"

#include <cmath>
#include <cstdint>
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

  std::cout << "test_hybrid_sketch passed\n";
  return 0;
}
