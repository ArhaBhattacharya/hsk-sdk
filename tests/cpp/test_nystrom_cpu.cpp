#include "nystrom_cpu.hpp"
#include <future>
#include <iostream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#if !defined(_WIN32)
#include <sys/wait.h>
#include <unistd.h>
#endif

using namespace hsk;
using Row = detail::RowMatXd;
static void require(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
template <class Fn> static void invalid(Fn&& fn) {
  bool caught = false;
  try { fn(); } catch (const std::invalid_argument&) { caught = true; }
  require(caught, "expected invalid_argument");
}
static Row data(Index n, Index d, std::uint64_t seed) {
  Row X(n, d);
  detail::fill_gaussian_splitmix64(X.data(), static_cast<std::size_t>(X.size()), seed);
  return X;
}
int main(int argc, char** argv) {
  try {
    // Raw Gaussian output supports a bitwise Python / compiler-flag comparison without
    // adding a public binding or touching the shared generator / wire implementation.
    if (argc > 1 && std::string(argv[1]) == "--gaussian") {
      VectorXd g(4097);
      detail::fill_gaussian_splitmix64(g.data(), g.size(), 42);
      std::cout.write(reinterpret_cast<const char*>(g.data()), g.size() * sizeof(double));
      return 0;
    }
    set_num_threads(4);
    {
      Row X = data(1024, 16, 81);
      for (Index i = 0; i < X.rows(); ++i) X.row(i).normalize();
      MatrixXd I = MatrixXd::Identity(1024, 1024), K(1024, 1024);
      for (double scale : {std::ldexp(1., -73), 1e200}) {
        Row S = X * scale;
        implicit_kernel_matmul(KernelType::Cosine, S.data(), 1024, S.data(), 1024, 16, 0., I, K);
        require((K.diagonal().array() - 1.).abs().maxCoeff() < 1e-13, "cosine diagonal");
        require((K - X * X.transpose()).cwiseAbs().maxCoeff() < 1e-13, "cosine scale invariance");
        NystromConfig cfg; cfg.kernel = KernelType::Cosine; cfg.rank = 24;
        auto f = implicit_nystrom_fit(S.data(), 1024, 16, cfg);
        VectorXd b = X * VectorXd::Ones(16), alpha(1024);
        auto r = nystrom_pcg_solve(KernelType::Cosine, S.data(), 1024, 16, 0., .1, b, alpha, &f, 1e-12);
        require(r.iters > 0 && r.rel_residual < 1e-10, "tiny cosine PCG");
        require((K * alpha + .1 * alpha - b).norm() / b.norm() < 1e-10, "cosine true residual");
      }
    }
    {
      Row Z = data(512, 2, 82), X(512, 4);
      Eigen::Matrix2d M; M << 1, 2, -1, 3;
      X.leftCols(2) = Z; X.rightCols(2) = Z * M;
      for (KernelType kernel : {KernelType::Linear, KernelType::Cosine}) {
        // Both kernels use the factored A * (A^T * p) path at these dimensions.
        Row A = X;
        if (kernel == KernelType::Cosine) A = detail::unit_rows(X.data(), 512, 4);
        NystromConfig cfg; cfg.kernel = kernel; cfg.rank = 64;
        auto f = implicit_nystrom_fit(X.data(), 512, 4, cfg);
        VectorXd b = A * VectorXd::Ones(4), alpha(512);
        auto r = nystrom_pcg_solve(kernel, X.data(), 512, 4, 0., 0., b, alpha, &f, 1e-12);
        require(r.iters > 0 && alpha.norm() > 0 && r.rel_residual < 1e-10, "rank-two lam=0");
        require((A * (A.transpose() * alpha) - b).norm() / b.norm() < 1e-10, "rank-two residual");

        const VectorXd fitted_lambda = f.Lambda;
        const double max_lambda = fitted_lambda.maxCoeff();
        std::vector<Index> active;
        b.setZero();
        for (Index i = 0; i < f.k; ++i) {
          if (fitted_lambda(i) > 1e-10 * max_lambda) {
            active.push_back(i);
            b += f.U.col(i);
          }
        }
        require(active.size() == 2, "rank-two active count");
        // Keep the raw spectrum, and also cover exact zeros and noise above the
        // identity-fallback threshold. Do not hide the filtering bug by zeroing tails.
        for (int tail_case : {0, 1, 2}) {
          f.Lambda = fitted_lambda;
          if (tail_case != 0) {
            for (Index i = 0; i < f.k; ++i)
              if (fitted_lambda(i) <= 1e-10 * max_lambda)
                f.Lambda(i) = tail_case == 1 ? 0. : 1e-13 * max_lambda;
          }
          for (double lam : {0., 1e-15 * max_lambda}) {
            // Fitted U has O(shift_eps) error outside range(A): asking for 1e-12
            // can make singular CG chase that irreducible residual and diverge.
            r = nystrom_pcg_solve(kernel, X.data(), 512, 4, 0., lam, b, alpha, &f, 1e-10, 8);
            const double true_rel = (A * (A.transpose() * alpha) + lam * alpha - b).norm() / b.norm();
            if (!(r.iters > 0 && alpha.norm() > 0 && r.rel_residual <= 1e-10 && true_rel <= 1e-10)) {
              std::ostringstream message;
              message << std::setprecision(17) << "active range RHS: iters=" << r.iters
                      << ", rel_residual=" << r.rel_residual << ", active_count=" << active.size()
                      << ", Lambda top-5=[" << f.Lambda.head(5).transpose() << "]"
                      << ", true_rel_residual=" << true_rel << ", kernel=" << static_cast<int>(kernel)
                      << ", lam=" << lam << ", tail_case=" << tail_case;
              throw std::runtime_error(message.str());
            }
          }
        }
        // U includes nullspace columns: this RHS is inconsistent at lambda=0.
        b = f.U * VectorXd::Ones(f.k);
        r = nystrom_pcg_solve(kernel, X.data(), 512, 4, 0., 0., b, alpha, &f, 1e-10, 8);
        require(r.iters > 0 && alpha.norm() > 0 && r.rel_residual > 1e-10, "inconsistent RHS");
        require((A * (A.transpose() * alpha) - b).norm() / b.norm() > 1e-10, "inconsistent true residual");
      }
    }
    {
      Row X = Row::Constant(256, 4, 1e160);
      NystromConfig cfg;
      invalid([&] { implicit_nystrom_fit(X.data(), 256, 4, cfg); });
      cfg.kernel = KernelType::Linear;
      invalid([&] { implicit_nystrom_fit(X.data(), 256, 4, cfg); });
      cfg.power_iters = 1;
      invalid([&] { implicit_nystrom_fit(X.data(), 256, 4, cfg); });
    }
    {
      Row X = data(64, 6, 86);
      MatrixXd K = X * X.transpose();
      Eigen::SelfAdjointEigenSolver<MatrixXd> eig(K);
      NystromFactors f; f.n = 64; f.k = 64;
      f.U = eig.eigenvectors(); f.Lambda = eig.eigenvalues().cwiseMax(0.);
      VectorXd b = VectorXd::Ones(64), a(64), a2(64);
      auto r = nystrom_pcg_solve(KernelType::Linear, X.data(), 64, 6, 0., .5, b, a, &f, 1e-11);
      f.U = f.U.rowwise().reverse().eval(); f.Lambda.reverseInPlace();
      auto s = nystrom_pcg_solve(KernelType::Linear, X.data(), 64, 6, 0., .5, b, a2, &f, 1e-11);
      require(r.iters == s.iters && (a - a2).cwiseAbs().maxCoeff() < 1e-12, "factor order");
      f.Lambda(0) = -1.;
      invalid([&] { nystrom_pcg_solve(KernelType::Linear, X.data(), 64, 6, 0., .5, b, a, &f); });
      f.k = 0; f.U.resize(63, 0); f.Lambda.resize(0);
      invalid([&] { nystrom_pcg_solve(KernelType::Linear, X.data(), 64, 6, 0., .5, b, a, &f); });
      f.U.resize(64, 0);
      r = nystrom_pcg_solve(KernelType::Linear, X.data(), 64, 6, 0., .5, b, a, &f);
      require(r.rel_residual < 1e-8, "identity for empty factors");
    }
    {
      Row X = data(1100, 9, 87);
      MatrixXd Om = data(1100, 3, 9), a(1100, 3), b(1100, 3), c(1100, 3);
      set_num_threads(1);
      implicit_kernel_matmul(KernelType::RBF, X.data(), 1100, X.data(), 1100, 9, .2, Om, a);
      set_num_threads(4);
      implicit_kernel_matmul(KernelType::RBF, X.data(), 1100, X.data(), 1100, 9, .2, Om, b);
      implicit_kernel_matmul(KernelType::RBF, X.data(), 1100, X.data(), 1100, 9, .2, Om, c, 2048);
      require((b.array() == c.array()).all(), "fixed thread determinism / large tile cap");
      require((a - b).cwiseAbs().maxCoeff() < 1e-12, "one/four thread parity");
      // Concurrent submissions, nesting, propagation, and recovery after a worker exception.
      auto job = [&] { MatrixXd out(1100, 3); implicit_kernel_matmul(KernelType::RBF,
          X.data(), 1100, X.data(), 1100, 9, .2, Om, out); return out; };
      auto one = std::async(std::launch::async, job), two = std::async(std::launch::async, job);
      require((one.get() - two.get()).norm() == 0., "concurrent pool calls");
      invalid([&] { detail::parallel_for(8, [](int i) {
        if (i == 3) throw std::invalid_argument("worker exception");
      }); });
      std::atomic<int> count{0};
      detail::parallel_for(8, [&](int) { detail::parallel_for(2, [&](int) { ++count; }); });
      require(count == 16, "nested pool / exception recovery");
      invalid([] { set_num_threads(0); });
      set_num_threads(1);
    }
    // F5 PcgStatus checks: Converged, MaxIters, ZeroRhs, Breakdown, and multi-RHS precedence.
    {
      const Index n = 64, d = 4;
      Row X = data(n, d, 901);
      NystromConfig cfg;
      cfg.kernel = KernelType::RBF;
      cfg.gamma = 0.25;
      cfg.rank = 16;
      auto fac = implicit_nystrom_fit(X.data(), n, d, cfg);

      // 1. Converged
      VectorXd b = VectorXd::Ones(n), alpha(n);
      auto r_conv = nystrom_pcg_solve(KernelType::RBF, X.data(), n, d, 0.25, 0.1, b, alpha, &fac, 1e-10, 200);
      require(r_conv.status == PcgStatus::Converged, "F5 single Converged status");
      require(r_conv.col_status.size() == 1 && r_conv.col_status[0] == PcgStatus::Converged,
              "F5 single Converged col_status");

      // 2. MaxIters (unpreconditioned, max_iters = 1, tight tol)
      auto r_max = nystrom_pcg_solve(KernelType::RBF, X.data(), n, d, 0.25, 1e-4, b, alpha, nullptr, 1e-14, 1);
      require(r_max.status == PcgStatus::MaxIters, "F5 single MaxIters status");
      require(r_max.col_status.size() == 1 && r_max.col_status[0] == PcgStatus::MaxIters,
              "F5 single MaxIters col_status");

      // 3. ZeroRhs (single and batched all-zero)
      VectorXd b_zero = VectorXd::Zero(n);
      auto r_zero = nystrom_pcg_solve(KernelType::RBF, X.data(), n, d, 0.25, 0.1, b_zero, alpha, &fac, 1e-10, 50);
      require(r_zero.status == PcgStatus::ZeroRhs && r_zero.iters == 0 && alpha.norm() == 0.0,
              "F5 single ZeroRhs status");
      require(r_zero.col_status.size() == 1 && r_zero.col_status[0] == PcgStatus::ZeroRhs,
              "F5 single ZeroRhs col_status");

      MatrixXd B_all_zero = MatrixXd::Zero(n, 3), A_all_zero(n, 3);
      auto r_all_zero = nystrom_pcg_solve_batched(
          KernelType::RBF, X.data(), n, d, 0.25, 0.1, B_all_zero, A_all_zero, &fac, 1e-10, 50);
      require(r_all_zero.status == PcgStatus::ZeroRhs && r_all_zero.col_status.size() == 3,
              "F5 batched all ZeroRhs status");
      for (std::size_t j = 0; j < 3; ++j)
        require(r_all_zero.col_status[j] == PcgStatus::ZeroRhs, "F5 batched ZeroRhs col_status");

      // 4. Breakdown (zero Linear kernel with lambda = 0 -> pAp == 0 on first iteration)
      Row X_zero = Row::Zero(n, d);
      auto r_brk = nystrom_pcg_solve(KernelType::Linear, X_zero.data(), n, d, 0.0, 0.0, b, alpha, nullptr, 1e-10, 20);
      require(r_brk.status == PcgStatus::Breakdown, "F5 single Breakdown status");
      require(r_brk.col_status.size() == 1 && r_brk.col_status[0] == PcgStatus::Breakdown,
              "F5 single Breakdown col_status");

      // 5. Batched aggregate precedence:
      //    a) Converged + ZeroRhs -> Converged
      MatrixXd B_cz(n, 2), A_cz(n, 2);
      B_cz.col(0) = b;
      B_cz.col(1).setZero();
      auto r_cz = nystrom_pcg_solve_batched(
          KernelType::RBF, X.data(), n, d, 0.25, 0.1, B_cz, A_cz, &fac, 1e-10, 200);
      require(r_cz.status == PcgStatus::Converged &&
              r_cz.col_status[0] == PcgStatus::Converged &&
              r_cz.col_status[1] == PcgStatus::ZeroRhs,
              "F5 batched Converged + ZeroRhs precedence");

      //    b) ZeroRhs + MaxIters -> MaxIters
      auto r_zm = nystrom_pcg_solve_batched(
          KernelType::RBF, X.data(), n, d, 0.25, 1e-4, B_cz, A_cz, nullptr, 1e-14, 1);
      require(r_zm.status == PcgStatus::MaxIters &&
              r_zm.col_status[0] == PcgStatus::MaxIters &&
              r_zm.col_status[1] == PcgStatus::ZeroRhs,
              "F5 batched MaxIters + ZeroRhs precedence");

      //    c) Converged + ZeroRhs + Breakdown -> Breakdown
      //       Rank-2 linear kernel with an exact zero row at lambda = 0:
      //       col 0 in range(A) -> Converged, col 1 = 0 -> ZeroRhs, col 2 = e_{n-1} in exact null(A) -> Breakdown.
      Row X_r2 = data(n, 2, 902);
      X_r2.row(n - 1).setZero();
      MatrixXd B_mix(n, 3), A_mix(n, 3);
      B_mix.col(0) = X_r2 * Eigen::Vector2d(1.5, -0.7);
      B_mix.col(1).setZero();
      B_mix.col(2).setZero();
      B_mix(n - 1, 2) = 1.0;
      auto r_mix = nystrom_pcg_solve_batched(
          KernelType::Linear, X_r2.data(), n, 2, 0.0, 0.0, B_mix, A_mix, nullptr, 1e-10, 20);
      require(r_mix.status == PcgStatus::Breakdown &&
              r_mix.col_status[0] == PcgStatus::Converged &&
              r_mix.col_status[1] == PcgStatus::ZeroRhs &&
              r_mix.col_status[2] == PcgStatus::Breakdown,
              "F5 batched Converged + ZeroRhs + Breakdown precedence");
    }
    // v0.3.1 regressions, one numbered row per fix.
    {
      // Row 5: the reported residual is that of the returned alpha, not CG's running estimate.
      const Index n = 300;
      Row X = data(n, 3, 905);
      MatrixXd B = data(n, 3, 906);
      B.col(1) *= 1e-150;
      NystromConfig cfg;
      cfg.rank = 40;
      auto f = implicit_nystrom_fit(X.data(), n, 3, cfg);
      bool any_missed = false;
      for (double lam : {1e-4, 1e-6, 1e-8}) {
        for (const NystromFactors* fac : {static_cast<const NystromFactors*>(nullptr), static_cast<const NystromFactors*>(&f)}) {
          MatrixXd alpha(n, 3), Y(n, 3);
          auto r = nystrom_pcg_solve_batched(KernelType::RBF, X.data(), n, 3, cfg.gamma, lam, B, alpha, fac, 1e-10, 3000);
          implicit_kernel_matmul(KernelType::RBF, X.data(), n, X.data(), n, 3, cfg.gamma, alpha, Y);
          for (std::size_t j = 0; j < 3; ++j) {
            const Index c = static_cast<Index>(j);
            const double got = r.col_rel_residual[j];
            const double rel = (B.col(c) - Y.col(c) - lam * alpha.col(c)).stableNorm() / B.col(c).stableNorm();
            require(std::abs(got - rel) <= 0.05 * rel, "row 5: reported residual is not the true one");
            require(r.col_status[j] == (got <= 1e-10 ? PcgStatus::Converged : PcgStatus::MaxIters), "row 5: status");
            require(r.col_iters[j] <= r.iters && r.iters <= 3000, "row 5: iteration budget");
            any_missed = any_missed || got > 1e-10;
          }
        }
      }
      require(any_missed, "row 5: expected at least one column past the rounding limit");
    }
    {
      // Row 16: the shift is relative to K, so small kernels keep their spectrum.
      Row X = data(120, 4, 907);
      NystromConfig cfg;
      cfg.kernel = KernelType::Linear;
      cfg.rank = 4;
      cfg.oversample = 6;
      const VectorXd want = implicit_nystrom_fit(X.data(), 120, 4, cfg).Lambda;
      for (int e : {-200, -27, 27}) {
        Row S = X * std::ldexp(1., e);
        const VectorXd got = implicit_nystrom_fit(S.data(), 120, 4, cfg).Lambda * std::ldexp(1., -2 * e);
        require((got - want).cwiseAbs().maxCoeff() <= 1e-9 * want(0), "row 16: relative shift");
      }
      Row zero = Row::Zero(30, 3);
      auto f = implicit_nystrom_fit(zero.data(), 30, 3, cfg);
      require(f.Lambda.isZero(0.) && (f.U.transpose() * f.U - MatrixXd::Identity(4, 4)).norm() < 1e-12,
              "row 16: zero kernel");
    }
    {
      // v0.4.0: x0 and Z are used only if they lower the true residual.
      const Index n = 200;
      Row X = data(n, 3, 911);
      MatrixXd K(n, n), B = data(n, 2, 912);
      implicit_kernel_matmul(KernelType::RBF, X.data(), n, X.data(), n, 3, 0.3, MatrixXd::Identity(n, n), K);
      K.diagonal().array() += 1e-2;
      const auto solve = [&](MatrixXd& A, const MatrixXd* x0, const MatrixXd* z) {
        std::optional<Eigen::Ref<const MatrixXd>> x, q;
        if (x0) x.emplace(*x0);
        if (z) q.emplace(*z);
        return nystrom_pcg_solve_batched(KernelType::RBF, X.data(), n, 3, 0.3, 1e-2, B, A, nullptr, 1e-9, 2000, 64,
                                         x ? &*x : nullptr, q ? &*q : nullptr);
      };
      const auto same = [](const PcgResult& a, const PcgResult& b) {
        return a.iters == b.iters && a.col_iters == b.col_iters && a.col_rel_residual == b.col_rel_residual;
      };
      MatrixXd cold(n, 2), warm(n, 2);
      const PcgResult rc = solve(cold, nullptr, nullptr);
      require(rc.status == PcgStatus::Converged && rc.iters > 10, "v0.4.0: cold solve");
      const MatrixXd bad = -cold, near = cold * (1. + 1e-6);
      require(same(solve(warm, &bad, nullptr), rc) && warm == cold, "v0.4.0: a bad x0 changed the solve");
      require(solve(warm, &near, nullptr).iters < rc.iters, "v0.4.0: a good x0 saves iterations");
      MatrixXd Z(n, 4);  // both solutions at extreme scales, a repeat and a zero column
      Z << cold.col(0) * 1e150, cold.col(1) * 1e-150, cold.col(0), VectorXd::Zero(n);
      const PcgResult rz = solve(warm, nullptr, &Z);
      require(rz.status == PcgStatus::Converged && rz.iters <= 2, "v0.4.0: Galerkin start");
      require(((B - K * warm).colwise().norm().array() <= 1.01e-9 * B.colwise().norm().array()).all(),
              "v0.4.0: true residual");
      const MatrixXd none(n, 0), zero = MatrixXd::Zero(n, 3);
      require(same(solve(warm, nullptr, &none), rc) && warm == cold, "v0.4.0: empty Z");
      require(same(solve(warm, nullptr, &zero), rc) && warm == cold, "v0.4.0: zero Z");
      MatrixXd wrong = MatrixXd::Zero(n - 1, 2), nan = MatrixXd::Constant(n, 2, std::nan(""));
      for (const MatrixXd* m : {&wrong, &nan}) {
        invalid([&] { solve(warm, m, nullptr); });
        invalid([&] { solve(warm, nullptr, m); });
      }
      const auto indefinite = [](const Eigen::Ref<const MatrixXd>& in, Eigen::Ref<MatrixXd> out) { out = -in; };
      MatrixXd D;
      require(!detail::galerkin_step(indefinite, detail::span_basis(cold), B, D), "v0.4.0: indefinite projection");
    }
#if !defined(_WIN32)
    {
      // Row 12: a forked child inherits the worker list but not the threads.
      set_num_threads(4);
      std::atomic<int> count{0};
      detail::parallel_for(8, [&](int) { ++count; });
      const pid_t child = fork();
      if (child == 0) {
        alarm(20);  // turns a deadlock into a failure
        detail::parallel_for(8, [&](int) { ++count; });
        _exit(count == 16 ? 0 : 1);
      }
      int status = 0;
      require(child > 0 && waitpid(child, &status, 0) == child, "row 12: fork");
      require(WIFEXITED(status) && WEXITSTATUS(status) == 0, "row 12: worker pool after fork");
      detail::parallel_for(8, [&](int) { ++count; });
      require(count == 16, "row 12: the parent keeps its pool");
      set_num_threads(1);
    }
#endif
    std::cout << "Nystrom adversarial, factor validation, concurrency and determinism checks passed\n";
    return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
