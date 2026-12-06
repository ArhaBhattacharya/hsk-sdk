// nystrom_cpu.hpp : Track 1.6 tiled CPU implicit-kernel randomized Nystrom + Nystrom-PCG.
// ======================================================================================
// CPU mirror of native/hsk_cuda.cuh SECTION 5 (same algorithm, same SplitMix64 test matrix):
//
//   * implicit_kernel_matmul : Y = K(X_A, X_B) * Omega, K never materialized (k_tile x k_tile
//                              tiles). Symmetric fast path (X_A == X_B) evaluates only the
//                              upper-triangular tiles and applies each tile and its transpose.
//   * implicit_nystrom_fit   : Frangella-Tropp-Udell randomized Nystrom:
//                              Omega = orth(G), G from fill_gaussian_splitmix64(seed)
//                              Y = K Omega,  nu = max(1e-14, shift_eps * ||Y||_F),  Y_nu = Y + nu Omega
//                              B = Omega^T Y_nu = R^T R (Cholesky, adaptive jitter applied to
//                              BOTH B and Y_nu), C = Y_nu R^{-1} = U S V^T,
//                              K ~= U diag(max(0, S^2 - nu_total)) U^T.
//   * nystrom_pcg_solve[_batched] : CG on (K + lambda I) alpha = b with the Nystrom
//                              preconditioner P^{-1} = (lambda_k + lambda) U (Lambda + lambda I)^{-1} U^T
//                              + (I - U U^T); scale-invariant rz_init guards and per-column
//                              active masking for multi-RHS.
//   * implicit_kernel_predict: Yhat = K(X_test, X_train) * alpha (strict shape checks).
//
// Data layout: feature matrices X are row-major (rows x d) contiguous float64; Omega / Y / B /
// alpha are column-major Eigen matrices. Errors: std::invalid_argument for bad shapes,
// non-finite inputs or bad configs; std::runtime_error if Cholesky fails after jitter.
#pragma once

#include "hybrid_sketch.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace hsk {

enum class KernelType : int { RBF = 0, Linear = 1, Cosine = 2 };

struct NystromConfig {
  KernelType kernel = KernelType::RBF;
  double gamma = 0.05;
  Index rank = 64;
  Index oversample = 16;
  int power_iters = 0;
  double shift_eps = 1e-12;
  std::uint64_t seed = 42;
};

struct NystromFactors {
  MatrixXd U;          // n x k, orthonormal columns
  VectorXd Lambda;     // k, descending, >= 0
  double shift_used = 0.0;
  Index n = 0, k = 0;
};

struct PcgResult {
  int iters = 0;
  double rel_residual = 0.0;               // max over active columns (batched)
  std::vector<int> col_iters;              // per-column (batched / single)
  std::vector<double> col_rel_residual;    // per-column
};

namespace detail {

using RowMatXd = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

inline void nystrom_check_features(const double* X, Index rows, Index d, const char* who) {
  if (rows < 1 || d < 1)
    throw std::invalid_argument(std::string(who) + ": feature matrix must have rows >= 1 and d >= 1");
  if (X == nullptr) throw std::invalid_argument(std::string(who) + ": null feature matrix");
  const std::size_t total = static_cast<std::size_t>(rows) * static_cast<std::size_t>(d);
  for (std::size_t i = 0; i < total; ++i) {
    if (!std::isfinite(X[i]))
      throw std::invalid_argument(std::string(who) + ": non-finite feature values");
  }
}

inline void nystrom_check_kernel(KernelType kt, double gamma, const char* who) {
  if (kt != KernelType::RBF && kt != KernelType::Linear && kt != KernelType::Cosine)
    throw std::invalid_argument(std::string(who) + ": unknown kernel type");
  if (!std::isfinite(gamma) || (kt == KernelType::RBF && gamma < 0.0))
    throw std::invalid_argument(std::string(who) + ": gamma must be finite (and >= 0 for RBF)");
}

inline VectorXd row_sq_norms(const double* X, Index rows, Index d) {
  Eigen::Map<const RowMatXd> M(X, rows, d);
  return M.rowwise().squaredNorm();
}

// In-place Gram tile -> kernel tile (identical formulas to kernel_gram_to_kernel_tile_f64).
inline void gram_to_kernel(MatrixXd& G, KernelType kt, const double* na, const double* nb,
                           double gamma) {
  if (kt == KernelType::Linear) return;
  const Index bm = G.rows(), bn = G.cols();
  for (Index c = 0; c < bn; ++c) {
    double* col = G.data() + c * bm;
    const double nbc = nb[c];
    if (kt == KernelType::RBF) {
      for (Index r = 0; r < bm; ++r) {
        const double dist2 = std::max(0.0, na[r] + nbc - 2.0 * col[r]);
        col[r] = std::exp(-gamma * dist2);
      }
    } else {
      for (Index r = 0; r < bm; ++r) {
        const double denom = std::sqrt(na[r] * nbc);
        col[r] = (denom > 1e-30) ? (col[r] / denom) : 0.0;
      }
    }
  }
}

}  // namespace detail

// Y (m x l) = K(X_A [m x d], X_B [n x d]) * Omega (n x l).
// Symmetric (half-work) path when X_A == X_B (same pointer) and m == n.
inline void implicit_kernel_matmul(KernelType kt, const double* XA, Index m, const double* XB,
                                   Index n, Index d, double gamma,
                                   const Eigen::Ref<const MatrixXd>& Omega,
                                   Eigen::Ref<MatrixXd> Y, Index k_tile = 1024,
                                   bool validate = true) {
  detail::nystrom_check_kernel(kt, gamma, "implicit_kernel_matmul");
  if (k_tile < 1) throw std::invalid_argument("implicit_kernel_matmul: k_tile must be >= 1");
  if (Omega.rows() != n || Y.rows() != m || Y.cols() != Omega.cols())
    throw std::invalid_argument("implicit_kernel_matmul: Omega must be n x l and Y must be m x l");
  if (validate) {
    detail::nystrom_check_features(XA, m, d, "implicit_kernel_matmul");
    if (XB != XA) detail::nystrom_check_features(XB, n, d, "implicit_kernel_matmul");
  }
  const Index l = Omega.cols();
  Y.setZero();
  if (l == 0) return;

  const bool is_sym = (XA == XB && m == n);
  VectorXd na, nb;
  if (kt != KernelType::Linear) {
    na = detail::row_sq_norms(XA, m, d);
    nb = is_sym ? na : detail::row_sq_norms(XB, n, d);
  }
  const double* pna = na.data();
  const double* pnb = is_sym ? na.data() : nb.data();

  MatrixXd G;
  for (Index i0 = 0; i0 < m; i0 += k_tile) {
    const Index bm = std::min(k_tile, m - i0);
    Eigen::Map<const detail::RowMatXd> Xi(XA + static_cast<std::size_t>(i0) * d, bm, d);
    const Index j_start = is_sym ? i0 : 0;
    for (Index j0 = j_start; j0 < n; j0 += k_tile) {
      const Index bn = std::min(k_tile, n - j0);
      Eigen::Map<const detail::RowMatXd> Xj(XB + static_cast<std::size_t>(j0) * d, bn, d);
      G.noalias() = Xi * Xj.transpose();
      detail::gram_to_kernel(G, kt, pna ? pna + i0 : nullptr, pnb ? pnb + j0 : nullptr, gamma);
      Y.middleRows(i0, bm).noalias() += G * Omega.middleRows(j0, bn);
      if (is_sym && j0 > i0) {
        Y.middleRows(j0, bn).noalias() += G.transpose() * Omega.middleRows(i0, bm);
      }
    }
  }
}

inline NystromFactors implicit_nystrom_fit(const double* X, Index n, Index d,
                                           const NystromConfig& cfg, Index k_tile = 1024) {
  detail::nystrom_check_kernel(cfg.kernel, cfg.gamma, "implicit_nystrom_fit");
  if (n < 1 || d < 1 || cfg.rank < 1 || cfg.oversample < 0 || cfg.power_iters < 0)
    throw std::invalid_argument("implicit_nystrom_fit: invalid dimensions or NystromConfig");
  if (!std::isfinite(cfg.shift_eps) || cfg.shift_eps < 0.0)
    throw std::invalid_argument("implicit_nystrom_fit: shift_eps must be finite and >= 0");
  detail::nystrom_check_features(X, n, d, "implicit_nystrom_fit");

  const Index k = std::min<Index>(cfg.rank, n);
  const Index l = std::min<Index>(k + cfg.oversample, n);

  MatrixXd Omega(n, l);
  detail::fill_gaussian_splitmix64(Omega.data(), static_cast<std::size_t>(n) * static_cast<std::size_t>(l),
                                   cfg.seed);
  Omega = detail::orth(Omega);

  MatrixXd Y(n, l);
  for (int p = 0; p < cfg.power_iters; ++p) {
    implicit_kernel_matmul(cfg.kernel, X, n, X, n, d, cfg.gamma, Omega, Y, k_tile, false);
    Omega = detail::orth(Y);
  }
  implicit_kernel_matmul(cfg.kernel, X, n, X, n, d, cfg.gamma, Omega, Y, k_tile, false);

  const double nu_base = std::max(1e-14, cfg.shift_eps * Y.norm());
  Y.noalias() += nu_base * Omega;

  MatrixXd B = Omega.transpose() * Y;
  B = 0.5 * (B + B.transpose()).eval();

  double jitter = 0.0, applied_jitter = 0.0;
  bool ok = false;
  MatrixXd R;
  for (int attempt = 0; attempt < 4; ++attempt) {
    MatrixXd Bj = B;
    if (attempt > 0) {
      jitter = (attempt == 1) ? std::max(1e-12, nu_base) : (jitter * 100.0);
      Bj.diagonal().array() += jitter;
    }
    Eigen::LLT<MatrixXd> llt(Bj);
    if (llt.info() == Eigen::Success) {
      R = llt.matrixU();
      if (R.allFinite() && (R.diagonal().array() > 0.0).all()) {
        ok = true;
        if (jitter > 0.0) {
          Y.noalias() += jitter * Omega;
          applied_jitter = jitter;
        }
        break;
      }
    }
  }
  if (!ok) throw std::runtime_error("Nystrom Cholesky failed even after adaptive jitter");
  const double nu_total = nu_base + applied_jitter;

  // C = Y_nu * R^{-1}  (solve C R = Y_nu)
  R.triangularView<Eigen::Upper>().solveInPlace<Eigen::OnTheRight>(Y);

  Eigen::HouseholderQR<MatrixXd> qr(Y);
  MatrixXd Rz = qr.matrixQR().topRows(l).triangularView<Eigen::Upper>();
  Eigen::BDCSVD<MatrixXd> svd(Rz, Eigen::ComputeThinU);
  MatrixXd Qz = qr.householderQ() * MatrixXd::Identity(n, l);

  NystromFactors out;
  out.n = n;
  out.k = k;
  out.shift_used = nu_total;
  out.U = Qz * svd.matrixU().leftCols(k);
  out.Lambda.resize(k);
  const VectorXd& S = svd.singularValues();
  for (Index i = 0; i < k; ++i) out.Lambda(i) = std::max(0.0, S(i) * S(i) - nu_total);
  return out;
}

namespace detail {

inline void check_factors(const NystromFactors* f, Index n, const char* who) {
  if (f == nullptr || f->k == 0) return;
  if (f->U.rows() != n || f->U.cols() != f->k || f->Lambda.size() != f->k)
    throw std::invalid_argument(std::string(who) + ": Nystrom factors do not match n");
  if (!f->U.allFinite() || !f->Lambda.allFinite())
    throw std::invalid_argument(std::string(who) + ": non-finite Nystrom factors");
}

}  // namespace detail

// Multi-RHS Nystrom-PCG: (K + lambda I) Alpha[:, j] = B[:, j] for every column j, with
// per-column convergence masking (converged / zero / breakdown columns stop updating).
inline PcgResult nystrom_pcg_solve_batched(KernelType kt, const double* X, Index n, Index d,
                                           double gamma, double lambda,
                                           const Eigen::Ref<const MatrixXd>& B,
                                           Eigen::Ref<MatrixXd> Alpha,
                                           const NystromFactors* factors = nullptr,
                                           double tol = 1e-8, int max_iters = 200,
                                           Index k_tile = 1024) {
  detail::nystrom_check_kernel(kt, gamma, "nystrom_pcg_solve");
  if (n < 1 || d < 1) throw std::invalid_argument("nystrom_pcg_solve: n and d must be >= 1");
  if (!std::isfinite(lambda) || lambda < 0.0)
    throw std::invalid_argument("nystrom_pcg_solve: lambda must be finite and >= 0");
  if (!std::isfinite(tol) || tol < 0.0)
    throw std::invalid_argument("nystrom_pcg_solve: tol must be finite and >= 0");
  if (max_iters < 0) throw std::invalid_argument("nystrom_pcg_solve: max_iters must be >= 0");
  const Index num_rhs = B.cols();
  if (B.rows() != n || num_rhs < 1 || Alpha.rows() != n || Alpha.cols() != num_rhs)
    throw std::invalid_argument("nystrom_pcg_solve: B and Alpha must be n x num_rhs (num_rhs >= 1)");
  if (!B.allFinite()) throw std::invalid_argument("nystrom_pcg_solve: non-finite right-hand side");
  detail::nystrom_check_features(X, n, d, "nystrom_pcg_solve");
  detail::check_factors(factors, n, "nystrom_pcg_solve");

  const bool use_pc = factors != nullptr && factors->k > 0;
  const double mu = use_pc ? std::max(0.0, factors->Lambda(factors->k - 1)) + lambda : lambda;
  VectorXd pc_scale;
  if (use_pc) {
    pc_scale.resize(factors->k);
    for (Index i = 0; i < factors->k; ++i) {
      const double denom = factors->Lambda(i) + lambda;
      pc_scale(i) = (denom > 0.0) ? (mu / denom - 1.0) : 0.0;
    }
  }
  auto apply_precond = [&](const MatrixXd& in, MatrixXd& out) {
    out = in;
    if (!use_pc) return;
    MatrixXd T = factors->U.transpose() * in;
    T.array().colwise() *= pc_scale.array();
    out.noalias() += factors->U * T;
  };

  Alpha.setZero();
  // Column-wise normalization R = B / ||b_j|| keeps r^T z representable for extreme scales
  // (e.g. ||b|| ~ 1e-200 would underflow r^T z to 0); Alpha is rescaled at the end (exact by linearity).
  const VectorXd b_norm = B.colwise().stableNorm().transpose();  // under/overflow-safe
  MatrixXd R(n, num_rhs), Z, P, Ap(n, num_rhs);
  for (Index j = 0; j < num_rhs; ++j) {
    if (b_norm(j) > 0.0) R.col(j) = B.col(j) / b_norm(j);
    else R.col(j).setZero();
  }
  struct Rescale {
    Eigen::Ref<MatrixXd>& A;
    const VectorXd& s;
    ~Rescale() { for (Index j = 0; j < A.cols(); ++j) if (s(j) > 0.0) A.col(j) *= s(j); }
  } rescale{Alpha, b_norm};
  std::vector<int> active(static_cast<std::size_t>(num_rhs), 0);
  PcgResult res;
  res.col_iters.assign(static_cast<std::size_t>(num_rhs), 0);
  res.col_rel_residual.assign(static_cast<std::size_t>(num_rhs), 0.0);
  bool any_active = false;
  for (Index j = 0; j < num_rhs; ++j) {
    if (b_norm(j) > 0.0) {
      active[static_cast<std::size_t>(j)] = 1;
      res.col_rel_residual[static_cast<std::size_t>(j)] = 1.0;
      any_active = true;
    }
  }
  if (!any_active) return res;

  apply_precond(R, Z);
  P = Z;
  VectorXd rz_old = (R.array() * Z.array()).colwise().sum().transpose();
  const VectorXd rz_init = rz_old.cwiseAbs();
  res.rel_residual = 1.0;

  for (int it = 1; it <= max_iters; ++it) {
    any_active = false;
    for (Index j = 0; j < num_rhs; ++j) {
      auto& a = active[static_cast<std::size_t>(j)];
      if (a && (rz_init(j) == 0.0 || std::abs(rz_old(j)) <= 1e-30 * rz_init(j))) a = 0;
      if (a) any_active = true;
    }
    if (!any_active) break;

    implicit_kernel_matmul(kt, X, n, X, n, d, gamma, P, Ap, k_tile, false);
    Ap.noalias() += lambda * P;
    const VectorXd pAp = (P.array() * Ap.array()).colwise().sum().transpose();

    any_active = false;
    for (Index j = 0; j < num_rhs; ++j) {
      auto& a = active[static_cast<std::size_t>(j)];
      if (!a) continue;
      if (!(pAp(j) > 0.0) || !std::isfinite(pAp(j))) {  // operator-scale invariant breakdown test
        a = 0;
        continue;
      }
      const double step = rz_old(j) / pAp(j);
      Alpha.col(j).noalias() += step * P.col(j);
      R.col(j).noalias() -= step * Ap.col(j);
      any_active = true;
    }
    if (!any_active) break;

    res.iters = it;
    double max_rel = 0.0;
    any_active = false;
    for (Index j = 0; j < num_rhs; ++j) {
      const std::size_t js = static_cast<std::size_t>(j);
      if (b_norm(j) > 0.0) {
        if (active[js]) {
          res.col_rel_residual[js] = R.col(j).norm();  // already relative (normalized RHS)
          res.col_iters[js] = it;
          if (res.col_rel_residual[js] <= tol) active[js] = 0;
        }
      }
      max_rel = std::max(max_rel, res.col_rel_residual[js]);
      if (active[js]) any_active = true;
    }
    res.rel_residual = max_rel;
    if (!any_active) break;

    apply_precond(R, Z);
    const VectorXd rz_new = (R.array() * Z.array()).colwise().sum().transpose();
    for (Index j = 0; j < num_rhs; ++j) {
      if (!active[static_cast<std::size_t>(j)]) continue;
      const double beta = rz_new(j) / rz_old(j);
      P.col(j) = Z.col(j) + beta * P.col(j);
      rz_old(j) = rz_new(j);
    }
  }
  return res;
}

// Single-RHS Nystrom-PCG (identical iteration to the batched solver with num_rhs == 1).
inline PcgResult nystrom_pcg_solve(KernelType kt, const double* X, Index n, Index d, double gamma,
                                   double lambda, const Eigen::Ref<const VectorXd>& b,
                                   Eigen::Ref<VectorXd> alpha,
                                   const NystromFactors* factors = nullptr, double tol = 1e-8,
                                   int max_iters = 200, Index k_tile = 1024) {
  if (b.size() != n || alpha.size() != n)
    throw std::invalid_argument("nystrom_pcg_solve: b and alpha must have length n");
  MatrixXd Bm = b;
  MatrixXd Am(n, 1);
  PcgResult r = nystrom_pcg_solve_batched(kt, X, n, d, gamma, lambda, Bm, Am, factors, tol,
                                          max_iters, k_tile);
  alpha = Am.col(0);
  return r;
}

// Yhat (m_test x c) = K(X_test, X_train) * alpha (n_train x c). Strict: alpha rows == n_train.
inline MatrixXd implicit_kernel_predict(KernelType kt, const double* X_test, Index m_test,
                                        const double* X_train, Index n_train, Index d, double gamma,
                                        const Eigen::Ref<const MatrixXd>& alpha,
                                        Index k_tile = 1024) {
  if (alpha.rows() != n_train)
    throw std::invalid_argument("implicit_kernel_predict: alpha rows must equal n_train");
  if (!alpha.allFinite()) throw std::invalid_argument("implicit_kernel_predict: non-finite alpha");
  MatrixXd Yhat(m_test, alpha.cols());
  implicit_kernel_matmul(kt, X_test, m_test, X_train, n_train, d, gamma, alpha, Yhat, k_tile, true);
  return Yhat;
}

}  // namespace hsk
