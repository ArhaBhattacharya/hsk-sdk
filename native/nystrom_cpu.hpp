// nystrom_cpu.hpp : Track 1.6 tiled CPU implicit-kernel randomized Nystrom + Nystrom-PCG.
// ======================================================================================
// CPU mirror of native/hsk_cuda.cuh SECTION 5 (same algorithm, same SplitMix64 test matrix):
//
//   * implicit_kernel_matmul : Y = K(X_A, X_B) * Omega, K never materialized (k_tile x k_tile
//                              tiles). Symmetric fast path (X_A == X_B) evaluates only the
//                              upper-triangular tiles and applies each tile and its transpose.
//   * implicit_nystrom_fit   : Frangella-Tropp-Udell randomized Nystrom:
//                              Omega = orth(G), G from fill_gaussian_splitmix64(seed)
//                              Y = K Omega,  nu = shift_eps * ||Y||_F,  Y_nu = Y + nu Omega
//                              B = Omega^T Y_nu = R^T R (Cholesky, adaptive jitter applied to
//                              BOTH B and Y_nu), C = Y_nu R^{-1} = U S V^T,
//                              K ~= U diag(max(0, S^2 - nu_total)) U^T.
//   * nystrom_pcg_solve[_batched] : CG on (K + lambda I) alpha = b with the Nystrom
//                              preconditioner P^{-1} = (lambda_k + lambda) U (Lambda + lambda I)^{-1} U^T
//                              + (I - U U^T); scale-invariant rz_init guards, per-column active
//                              masking for multi-RHS, and restarts from the true residual, which
//                              is also what the results report. Takes an optional starting guess X0
//                              and recycled basis Z, used only if they lower the true residual.
//   * implicit_kernel_predict: Yhat = K(X_test, X_train) * alpha (strict shape checks).
//
// Data layout: feature matrices X are row-major (rows x d) contiguous float64; Omega / Y / B /
// alpha are column-major Eigen matrices. Errors: std::invalid_argument for bad shapes,
// non-finite inputs or bad configs; std::runtime_error if Cholesky fails after jitter.
#pragma once

#include "hybrid_sketch.hpp"
#include "thread_pool.hpp"
#include <optional>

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

enum class PcgStatus : int { Converged = 0, MaxIters = 1, ZeroRhs = 2, Breakdown = 3 };

struct PcgResult {
  int iters = 0;
  double rel_residual = 0.0;               // max over columns
  PcgStatus status = PcgStatus::MaxIters;  // aggregate status across columns
  std::vector<int> col_iters;              // per-column (batched / single)
  std::vector<double> col_rel_residual;    // per-column true ||b - (K + lambda I) alpha|| / ||b||
  std::vector<PcgStatus> col_status;       // per-column status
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

// Scale each row before taking its norm: safe for subnormal and huge features.
inline RowMatXd unit_rows(const double* X, Index rows, Index d) {
  Eigen::Map<const RowMatXd> M(X, rows, d);
  RowMatXd U(rows, d);
  for (Index i = 0; i < rows; ++i) {
    const double scale = M.row(i).cwiseAbs().maxCoeff();
    if (scale == 0.0) U.row(i).setZero();
    else {
      U.row(i) = M.row(i) / scale;
      U.row(i) /= U.row(i).norm();
    }
  }
  return U;
}

// Owns only cached norms / normalized cosine features. Reused for a whole fit or solve.
struct KernelWorkspace {
  KernelType kernel;
  const double *a, *b;
  Index m, n, d;
  double gamma;
  bool symmetric;
  RowMatXd unit_a, unit_b;
  VectorXd na, nb;
  KernelWorkspace(KernelType kt, const double* XA, Index ma, const double* XB, Index nbrows,
                  Index dims, double g)
      : kernel(kt), a(XA), b(XB), m(ma), n(nbrows), d(dims), gamma(g),
        symmetric(XA == XB && ma == nbrows) {
    if (kernel == KernelType::Cosine) {
      unit_a = unit_rows(a, m, d);
      a = unit_a.data();
      if (symmetric) b = a;
      else { unit_b = unit_rows(b, n, d); b = unit_b.data(); }
    } else if (kernel == KernelType::RBF) {
      na = row_sq_norms(a, m, d);
      if (!na.allFinite())
        throw std::invalid_argument("implicit_kernel_matmul: squared row norms overflowed / non-finite");
      if (!symmetric) nb = row_sq_norms(b, n, d);
      if (!symmetric && !nb.allFinite())
        throw std::invalid_argument("implicit_kernel_matmul: squared row norms overflowed / non-finite");
    }
  }
  void transform(MatrixXd& G, Index i0, Index j0) const {
    if (kernel != KernelType::RBF) return;  // cosine features already have unit norm
    G *= -2.0;
    G.colwise() += na.segment(i0, G.rows());
    const VectorXd& norms_b = symmetric ? na : nb;
    G.rowwise() += norms_b.segment(j0, G.cols()).transpose();
    if (!G.allFinite())
      throw std::invalid_argument("implicit_kernel_matmul: squared distances overflowed / non-finite");
    G = (-gamma * G.array().max(0.0)).exp().matrix();
  }
  void matmul(const Eigen::Ref<const MatrixXd>& Omega, Eigen::Ref<MatrixXd> Y,
              Index k_tile) const {
    if (k_tile < 1) throw std::invalid_argument("implicit_kernel_matmul: k_tile must be >= 1");
    if (Omega.rows() != n || Y.rows() != m || Y.cols() != Omega.cols())
      throw std::invalid_argument("implicit_kernel_matmul: Omega must be n x l and Y must be m x l");
    if (!Omega.allFinite()) throw std::invalid_argument("implicit_kernel_matmul: non-finite Omega");
    Y.setZero();
    const Index l = Omega.cols();
    if (l == 0) return;
    Eigen::Map<const RowMatXd> A(a, m, d), B(b, n, d);
    const Index br = std::min<Index>(k_tile, 256), bc = std::min<Index>(k_tile, 512);
    const Index blocks = (m + br - 1) / br;
    const int T = static_cast<int>(std::min<Index>(get_num_threads(), blocks));
    if (kernel != KernelType::RBF &&
        static_cast<long double>(d) * (static_cast<long double>(m) + n) <
            static_cast<long double>(m) * n) {
      MatrixXd tmp(d, l);
      tmp.noalias() = B.transpose() * Omega;
      parallel_for(T, [&](int t) {
        for (Index i = t; i < blocks; i += T) {
          const Index i0 = i * br, bm = std::min(br, m - i0);
          Y.middleRows(i0, bm).noalias() = A.middleRows(i0, bm) * tmp;
        }
      });
      return;
    }
    const bool private_sym = symmetric &&
        static_cast<long double>(n) * l * sizeof(double) * T <= 64.0L * 1024 * 1024;
    std::vector<MatrixXd> local;
    if (private_sym && T > 1) {
      local.resize(static_cast<std::size_t>(T));
      for (auto& v : local) v.setZero(m, l);
    }
    parallel_for(T, [&](int t) {
      Eigen::Ref<MatrixXd> out = (private_sym && T > 1) ? Eigen::Ref<MatrixXd>(local[static_cast<std::size_t>(t)]) : Y;
      MatrixXd G;
      for (Index i = t; i < blocks; i += T) {
        const Index i0 = i * br, bm = std::min(br, m - i0);
        Index j0 = 0;
        if (private_sym) {
          // Square diagonal block followed by rectangular upper-triangular blocks.
          G.noalias() = A.middleRows(i0, bm) * B.middleRows(i0, bm).transpose();
          transform(G, i0, i0);
          out.middleRows(i0, bm).noalias() += G * Omega.middleRows(i0, bm);
          j0 = i0 + bm;
        }
        for (; j0 < n; j0 += bc) {
          const Index bn = std::min(bc, n - j0);
          G.noalias() = A.middleRows(i0, bm) * B.middleRows(j0, bn).transpose();
          transform(G, i0, j0);
          out.middleRows(i0, bm).noalias() += G * Omega.middleRows(j0, bn);
          if (private_sym)
            out.middleRows(j0, bn).noalias() += G.transpose() * Omega.middleRows(i0, bm);
        }
      }
    });
    if (private_sym && T > 1)
      for (int t = 0; t < T; ++t) Y += local[static_cast<std::size_t>(t)];
  }
};
}  // namespace detail

// Y (m x l) = K(X_A, X_B) Omega. Feature matrices are contiguous row-major.
inline void implicit_kernel_matmul(KernelType kt, const double* XA, Index m, const double* XB,
                                   Index n, Index d, double gamma,
                                   const Eigen::Ref<const MatrixXd>& Omega,
                                   Eigen::Ref<MatrixXd> Y, Index k_tile = 1024,
                                   bool validate = true) {
  detail::nystrom_check_kernel(kt, gamma, "implicit_kernel_matmul");
  if (m < 1 || n < 1 || d < 1 || XA == nullptr || XB == nullptr)
    throw std::invalid_argument("implicit_kernel_matmul: invalid feature dimensions / pointer");
  if (validate) {
    detail::nystrom_check_features(XA, m, d, "implicit_kernel_matmul");
    if (XB != XA || m != n) detail::nystrom_check_features(XB, n, d, "implicit_kernel_matmul");
  }
  detail::KernelWorkspace work(kt, XA, m, XB, n, d, gamma);
  work.matmul(Omega, Y, k_tile);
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

  detail::KernelWorkspace work(cfg.kernel, X, n, X, n, d, cfg.gamma);
  MatrixXd Y(n, l);
  for (int p = 0; p < cfg.power_iters; ++p) {
    work.matmul(Omega, Y, k_tile);
    if (!Y.allFinite()) throw std::invalid_argument("implicit_nystrom_fit: sketch overflowed / non-finite");
    Omega = detail::orth(Y);
  }
  work.matmul(Omega, Y, k_tile);
  if (!Y.allFinite()) throw std::invalid_argument("implicit_nystrom_fit: sketch overflowed / non-finite");

  const double y_norm = Y.stableNorm();
  const double nu_base = cfg.shift_eps * y_norm;
  if (!std::isfinite(y_norm) || !std::isfinite(nu_base))
    throw std::invalid_argument("implicit_nystrom_fit: shift overflowed / non-finite");
  if (y_norm == 0.0) {  // zero kernel: nothing to factor, and no scale to shift by
    NystromFactors zero;
    zero.n = n;
    zero.k = k;
    zero.U = Omega.leftCols(k);
    zero.Lambda = VectorXd::Zero(k);
    return zero;
  }
  Y.noalias() += nu_base * Omega;

  MatrixXd B = Omega.transpose() * Y;
  B = 0.5 * (B + B.transpose()).eval();

  double jitter = 0.0, applied_jitter = 0.0;
  bool ok = false;
  MatrixXd R;
  for (int attempt = 0; attempt < 4; ++attempt) {
    MatrixXd Bj = B;
    if (attempt > 0) {
      jitter = (attempt == 1) ? std::max(1e-12 * y_norm, nu_base) : (jitter * 100.0);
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

// Non-owning factor view for Python arrays (C/F ordered or strided), without changing
// the owning public NystromFactors structure or existing solver signatures.
using FactorMatrixRef = Eigen::Ref<const MatrixXd, 0, Eigen::Stride<Eigen::Dynamic, Eigen::Dynamic>>;
struct NystromFactorView {
  FactorMatrixRef U;
  Eigen::Ref<const VectorXd> Lambda;
  Index k;
  NystromFactorView(FactorMatrixRef u, Eigen::Ref<const VectorXd> l, Index cols)
      : U(u), Lambda(l), k(cols) {}
  explicit NystromFactorView(const NystromFactors& f) : U(f.U), Lambda(f.Lambda), k(f.k) {}
};
inline void check_factors(const NystromFactorView* f, Index n, const char* who) {
  if (f == nullptr) return;
  if (f->k < 0 || f->U.rows() != n || f->U.cols() != f->k || f->Lambda.size() != f->k)
    throw std::invalid_argument(std::string(who) + ": Nystrom factors do not match n");
  if (!f->U.allFinite() || !f->Lambda.allFinite() || (f->Lambda.array() < 0.0).any())
    throw std::invalid_argument(std::string(who) + ": Nystrom factors must be finite with Lambda >= 0");
}
inline void check_factors(const NystromFactors* f, Index n, const char* who) {
  if (!f) return;
  NystromFactorView view(*f);
  check_factors(&view, n, who);
}

// CG updates its residual by recursion, and rounding makes that drift below the true residual.
// A column that passes on the recursion but fails the check restarts from its true residual;
// past the first restart or two only the rounding limit is left, so this stays small.
constexpr int kPcgMaxRestarts = 3;

// Where each column of A X = B starts: its guess X, in the caller's units, and the true residual of
// that guess divided by ||b_j||. Cold columns (warm = false) start from 0 and keep R = b_j / ||b_j||.
struct PcgStart {
  MatrixXd X, R;
  VectorXd rel;
  Eigen::Array<bool, Eigen::Dynamic, 1> warm;
};

// D = Q (Q^T A Q)^{-1} Q^T R for an orthonormal Q. False if Q^T A Q is not safely positive definite.
template <class Op>
inline bool galerkin_step(Op&& apply_operator, const MatrixXd& Q, const MatrixXd& R, MatrixXd& D) {
  MatrixXd AQ(Q.rows(), Q.cols());
  apply_operator(Q, AQ);
  MatrixXd H = Q.transpose() * AQ;
  H = 0.5 * (H + H.transpose()).eval();
  if (!H.allFinite()) return false;
  Eigen::LLT<MatrixXd> llt(H);
  if (llt.info() != Eigen::Success) return false;
  const VectorXd diag = llt.matrixLLT().diagonal();
  const double ratio = diag.minCoeff() / diag.maxCoeff();  // its square bounds 1 / cond(H) from above
  if (!(ratio * ratio > 8.0 * std::numeric_limits<double>::epsilon() * static_cast<double>(Q.cols())))
    return false;
  D = Q * llt.solve(Q.transpose() * R);
  return true;
}

// X0 and Z may come from another operator, so a guess is used only if its residual, recomputed from
// this operator, is below the best one so far. For a cold column that is ||b_j||.
template <class Op>
inline PcgStart pcg_start(Op&& apply_operator, const Eigen::Ref<const MatrixXd>& B, const VectorXd& unit,
                          const Eigen::Array<bool, Eigen::Dynamic, 1>& nonzero,
                          const Eigen::Ref<const MatrixXd>* X0, const Eigen::Ref<const MatrixXd>* Z) {
  const Index n = B.rows(), num_rhs = B.cols();
  PcgStart s;
  s.X = MatrixXd::Zero(n, num_rhs);
  s.R = (B.array().rowwise() / unit.transpose().array()).matrix();
  s.rel = nonzero.cast<double>().matrix();
  s.warm.setConstant(num_rhs, false);
  const auto consider = [&](MatrixXd C) {
    for (Index j = 0; j < num_rhs; ++j)
      if (!C.col(j).allFinite()) C.col(j).setZero();  // one bad column must not reject the batch
    MatrixXd T(n, num_rhs);
    apply_operator(C, T);
    T = B - T;
    for (Index j = 0; j < num_rhs; ++j) {
      const double rel = T.col(j).stableNorm() / unit(j);
      if (!nonzero(j) || !(rel < s.rel(j))) continue;
      s.X.col(j) = C.col(j);
      s.R.col(j) = T.col(j) / unit(j);
      s.rel(j) = rel;
      s.warm(j) = true;
    }
  };
  if (X0 != nullptr) consider(*X0);
  if (Z != nullptr) {
    const MatrixXd Q = span_basis(*Z);
    MatrixXd D;
    if (Q.cols() > 0 && galerkin_step(apply_operator, Q, s.R, D))
      consider(s.X + (D.array().rowwise() * unit.transpose().array()).matrix());
  }
  return s;
}

// Multi-RHS Nystrom-PCG: (K + lambda I) Alpha[:, j] = B[:, j] for every column j, with
// per-column convergence masking (converged / zero / breakdown columns stop updating).
inline PcgResult nystrom_pcg_solve_view(KernelType kt, const double* X, Index n, Index d,
                                           double gamma, double lambda,
                                           const Eigen::Ref<const MatrixXd>& B,
                                           Eigen::Ref<MatrixXd> Alpha,
                                           const NystromFactorView* factors = nullptr,
                                           double tol = 1e-8, int max_iters = 200,
                                           Index k_tile = 1024,
                                           const Eigen::Ref<const MatrixXd>* X0 = nullptr,
                                           const Eigen::Ref<const MatrixXd>* Z0 = nullptr) {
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
  if (X0 != nullptr && (X0->rows() != n || X0->cols() != num_rhs || !X0->allFinite()))
    throw std::invalid_argument("nystrom_pcg_solve: x0 must be finite, with the shape of the right-hand side");
  if (Z0 != nullptr && (Z0->rows() != n || !Z0->allFinite()))
    throw std::invalid_argument("nystrom_pcg_solve: Z must be finite, with n rows");
  detail::nystrom_check_features(X, n, d, "nystrom_pcg_solve");
  detail::check_factors(factors, n, "nystrom_pcg_solve");

  KernelWorkspace work(kt, X, n, X, n, d, gamma);
  std::vector<Index> selected;
  if (factors && factors->k > 0) {
    const double max_lambda = factors->Lambda.maxCoeff();
    // S^2 - nu_total can leave positive roundoff in the numerical nullspace.
    // Exclude it at zero / tiny lambda so it cannot set the preconditioner's mu.
    const double eps_active = 1e-12 * max_lambda + 1e-12 * lambda;
    for (Index i = 0; i < factors->k; ++i)
      if (factors->Lambda(i) + lambda > eps_active) selected.push_back(i);
  }
  bool use_pc = !selected.empty();
  MatrixXd selected_U;
  std::optional<FactorMatrixRef> pc_U;
  VectorXd pc_weight;
  if (use_pc) {
    const Index k = static_cast<Index>(selected.size());
    double min_lambda = std::numeric_limits<double>::infinity();
    for (Index i : selected) min_lambda = std::min(min_lambda, factors->Lambda(i));
    const double mu = min_lambda + lambda;
    pc_weight.resize(k);
    for (Index i = 0; i < k; ++i)
      pc_weight(i) = mu / (factors->Lambda(selected[static_cast<std::size_t>(i)]) + lambda);
    if (k == factors->k) pc_U.emplace(factors->U);
    else {
      selected_U.resize(n, k);
      for (Index i = 0; i < k; ++i) selected_U.col(i) = factors->U.col(selected[static_cast<std::size_t>(i)]);
      pc_U.emplace(selected_U);
    }
  }
  auto apply_precond = [&](const MatrixXd& in, MatrixXd& out) {
    out = in;
    if (!use_pc) return;
    MatrixXd T = pc_U->transpose() * in;
    out.noalias() -= *pc_U * T;
    T.array().colwise() *= pc_weight.array();
    out.noalias() += *pc_U * T;
  };
  auto apply_operator = [&](const MatrixXd& in, MatrixXd& out) {
    work.matmul(in, out, k_tile);
    out.noalias() += lambda * in;
  };
  auto col_dots = [](const MatrixXd& x, const MatrixXd& y) -> VectorXd {
    return (x.array() * y.array()).colwise().sum().transpose();
  };

  using Mask = Eigen::Array<bool, Eigen::Dynamic, 1>;
  const VectorXd b_norm = B.colwise().stableNorm().transpose();  // under/overflow-safe
  const Mask nonzero = b_norm.array() > 0.0;
  const VectorXd unit = nonzero.select(b_norm, VectorXd::Ones(num_rhs));
  // Column-wise normalization R = B / ||b_j|| keeps r^T z representable for extreme scales
  // (e.g. ||b|| ~ 1e-200 would underflow r^T z to 0).
  MatrixXd R = (B.array().rowwise() / unit.transpose().array()).matrix();
  MatrixXd A = MatrixXd::Zero(n, num_rhs);  // running answer for the normalized columns
  MatrixXd Z, P, Ap(n, num_rhs), V, T;
  Alpha.setZero();                          // best checked answer, in the caller's units

  PcgResult res;
  res.col_iters.assign(static_cast<std::size_t>(num_rhs), 0);
  res.col_status.assign(static_cast<std::size_t>(num_rhs), PcgStatus::ZeroRhs);
  VectorXd col_rel = nonzero.cast<double>().matrix();  // exact while Alpha is 0
  Mask active = nonzero, passed(num_rhs), broke = Mask::Constant(num_rhs, false);
  Mask warm = Mask::Constant(num_rhs, false);
  if (X0 != nullptr || Z0 != nullptr) {
    const PcgStart start = pcg_start(apply_operator, B, unit, nonzero, X0, Z0);
    warm = start.warm;
    for (Index j = 0; j < num_rhs; ++j) {
      if (!warm(j)) continue;
      Alpha.col(j) = start.X.col(j);
      A.col(j) = start.X.col(j) / unit(j);
      R.col(j) = start.R.col(j);
      col_rel(j) = start.rel(j);
      active(j) = col_rel(j) > tol;
    }
  }

  for (int cycle = 0; cycle <= kPcgMaxRestarts; ++cycle) {
    apply_precond(R, Z);
    VectorXd rz_old = col_dots(R, Z);
    if (cycle == 0) {
      // Very ill-conditioned projections can lose positivity through cancellation. Restart
      // with identity before the first iteration, including non-finite / nonpositive rz.
      bool unsafe_pc = use_pc && pc_weight.minCoeff() < 32 * std::numeric_limits<double>::epsilon();
      for (Index j = 0; j < num_rhs; ++j)
        if (active(j) && (!(rz_old(j) > 0.0) || !std::isfinite(rz_old(j)))) unsafe_pc = true;
      if (unsafe_pc) {
        use_pc = false;
        Z = R;
        rz_old = col_dots(R, R);
      }
    }
    P = Z;
    const VectorXd rz_init = rz_old.cwiseAbs();
    passed.setConstant(false);  // met tol on the recursion
    const int first_iter = res.iters;
    while (res.iters < max_iters) {
      for (Index j = 0; j < num_rhs; ++j) {
        active(j) = active(j) && std::isfinite(rz_old(j)) && rz_old(j) > 0.0 &&
                    rz_old(j) > 1e-30 * rz_init(j);
        if (!active(j)) P.col(j).setZero();  // may hold inf / nan, which matmul rejects for all columns
      }
      if (!active.any()) break;
      apply_operator(P, Ap);
      const VectorXd pAp = col_dots(P, Ap);
      bool moved = false;
      for (Index j = 0; j < num_rhs; ++j) {
        if (!active(j)) continue;
        const double step = rz_old(j) / pAp(j);
        active(j) = pAp(j) > 0.0 && std::isfinite(pAp(j)) && std::isfinite(step);
        if (!active(j)) continue;
        moved = true;
        A.col(j).noalias() += step * P.col(j);
        R.col(j).noalias() -= step * Ap.col(j);
        ++res.col_iters[static_cast<std::size_t>(j)];
        const double cur = R.col(j).norm();  // already relative (normalized RHS)
        passed(j) = cur <= tol;
        active(j) = std::isfinite(cur) && cur > tol;
      }
      if (moved) ++res.iters;
      if (!active.any()) break;
      apply_precond(R, Z);
      const VectorXd rz_new = col_dots(R, Z);
      for (Index j = 0; j < num_rhs; ++j) {
        if (!active(j)) continue;
        P.col(j) = Z.col(j) + (rz_new(j) / rz_old(j)) * P.col(j);
        rz_old(j) = rz_new(j);
      }
    }

    if (cycle == 0) broke = nonzero && !active && !passed;
    if (res.iters == first_iter) break;  // nothing moved: the last verdict stands
    // Judge the vector the caller will receive, not the recursion.
    V = (A.array().rowwise() * unit.transpose().array()).matrix();
    for (Index j = 0; j < num_rhs; ++j) {
      if (V.col(j).allFinite()) continue;
      broke(j) = true;
      V.col(j).setZero();  // never hand back inf / nan; 0 has residual 1
    }
    apply_operator(V, Ap);
    T = B - Ap;
    for (Index j = 0; j < num_rhs; ++j) {
      if (!nonzero(j)) continue;
      double rel = T.col(j).stableNorm() / unit(j);
      if (!std::isfinite(rel)) {
        broke(j) = true;
        rel = std::numeric_limits<double>::infinity();
      }
      active(j) = passed(j) && !broke(j) && rel > tol && (cycle == 0 || rel <= 0.5 * col_rel(j));
      // CG lowers the energy norm, so its first answer is kept even if the residual grew.
      const bool first = cycle == 0 && !(warm(j) && res.col_iters[static_cast<std::size_t>(j)] == 0);
      if (first || rel < col_rel(j)) {
        Alpha.col(j) = V.col(j);
        col_rel(j) = rel;
      }
    }
    if (res.iters >= max_iters || !active.any()) break;
    for (Index j = 0; j < num_rhs; ++j) {
      if (active(j)) R.col(j) = T.col(j) / unit(j);
      else R.col(j).setZero();
    }
  }

  for (Index j = 0; j < num_rhs; ++j) {
    if (!nonzero(j)) continue;
    res.col_status[static_cast<std::size_t>(j)] = col_rel(j) <= tol ? PcgStatus::Converged
                                                  : broke(j)        ? PcgStatus::Breakdown
                                                                    : PcgStatus::MaxIters;
  }
  res.col_rel_residual.assign(col_rel.data(), col_rel.data() + num_rhs);
  res.rel_residual = col_rel.maxCoeff();
  res.status = PcgStatus::ZeroRhs;
  for (PcgStatus st : {PcgStatus::Converged, PcgStatus::MaxIters, PcgStatus::Breakdown})  // worst last
    if (std::find(res.col_status.begin(), res.col_status.end(), st) != res.col_status.end())
      res.status = st;
  return res;
}

}  // namespace detail

// Backward-compatible owning-factor entry point; bindings use the internal view directly.
// X0 (n x num_rhs) is a starting guess and Z0 (n x r) a recycled basis for a Galerkin start. Both are
// optional, and a column uses them only if they lower its true residual below ||b_j||.
inline PcgResult nystrom_pcg_solve_batched(KernelType kt, const double* X, Index n, Index d,
                                           double gamma, double lambda,
                                           const Eigen::Ref<const MatrixXd>& B,
                                           Eigen::Ref<MatrixXd> Alpha,
                                           const NystromFactors* factors = nullptr,
                                           double tol = 1e-8, int max_iters = 200,
                                           Index k_tile = 1024,
                                           const Eigen::Ref<const MatrixXd>* X0 = nullptr,
                                           const Eigen::Ref<const MatrixXd>* Z0 = nullptr) {
  std::optional<detail::NystromFactorView> view;
  if (factors) view.emplace(*factors);
  return detail::nystrom_pcg_solve_view(kt, X, n, d, gamma, lambda, B, Alpha,
                                      view ? &*view : nullptr, tol, max_iters, k_tile, X0, Z0);
}

// Single-RHS Nystrom-PCG (identical iteration to the batched solver with num_rhs == 1).
inline PcgResult nystrom_pcg_solve(KernelType kt, const double* X, Index n, Index d, double gamma,
                                   double lambda, const Eigen::Ref<const VectorXd>& b,
                                   Eigen::Ref<VectorXd> alpha,
                                   const NystromFactors* factors = nullptr, double tol = 1e-8,
                                   int max_iters = 200, Index k_tile = 1024,
                                   const Eigen::Ref<const MatrixXd>* x0 = nullptr,
                                   const Eigen::Ref<const MatrixXd>* Z0 = nullptr) {
  if (b.size() != n || alpha.size() != n)
    throw std::invalid_argument("nystrom_pcg_solve: b and alpha must have length n");
  MatrixXd Bm = b;
  MatrixXd Am(n, 1);
  PcgResult r = nystrom_pcg_solve_batched(kt, X, n, d, gamma, lambda, Bm, Am, factors, tol,
                                          max_iters, k_tile, x0, Z0);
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
