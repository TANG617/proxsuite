#include <catch2/catch_test_macros.hpp>
#include <limits>
#include <proxsuite/proxqp/dense/dense.hpp>

using namespace proxsuite::proxqp;
using Vec = Eigen::VectorXd;
using Mat =
  Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

TEST_CASE("Line search preserves finite negative directions at machine epsilon",
          "[dense]")
{
  const double eps = std::numeric_limits<double>::epsilon();
  for (const auto merit :
       { MeritFunctionType::GPDAL, MeritFunctionType::PDAL }) {
    for (double dx : { -eps, std::nextafter(-eps, 0.), -2 * eps, 0., eps }) {
      dense::QP<double> q(1, 0, 0, true);
      q.settings.merit_function_type = merit;
      Mat H = Mat::Identity(1, 1);
      Vec g = Vec::Constant(1, eps), lo = Vec::Constant(1, -1), hi = -lo;
      q.init(H,
             g,
             proxsuite::nullopt,
             proxsuite::nullopt,
             proxsuite::nullopt,
             proxsuite::nullopt,
             proxsuite::nullopt,
             lo,
             hi,
             false);
      q.results.x.setZero();
      q.results.y.setZero();
      q.results.z.setZero();
      q.results.si.setOnes();
      q.results.se.setZero();
      q.work.x_prev.setZero();
      q.work.y_prev.setZero();
      q.work.z_prev.setZero();
      q.work.dw_aug.setZero();
      q.work.dw_aug[0] = dx;
      q.work.dual_residual_scaled = g;
      q.work.Hdx.setConstant(dx);
      q.work.Adx.setZero();
      q.work.Cdx.setConstant(dx);
      q.work.primal_residual_in_scaled_up.setConstant(-1.);
      const auto coeff = merit == MeritFunctionType::GPDAL
                           ? dense::linesearch::gpdal_derivative_results(
                               q.model, q.results, q.work, q.settings, 1, 0.)
                           : dense::linesearch::primal_dual_derivative_results(
                               q.model, q.results, q.work, 1, 0.);
      dense::linesearch::primal_dual_ls(
        q.model, q.results, q.work, q.settings, 1);
      REQUIRE(std::isfinite(q.work.alpha));
      REQUIRE(q.work.alpha >= 0.);
      if (dx != 0.) {
        // No constraint activates before the analytic stationary point.
        REQUIRE(std::abs(q.work.alpha - std::max(0., -coeff.b / coeff.a)) <
                1e-12);
      } else {
        REQUIRE(q.work.alpha == 0.);
      }
      for (proxsuite::proxqp::isize i = 0; i < q.work.alphas.len(); ++i)
        REQUIRE(std::isfinite(q.work.alphas[i]));
    }
  }
}

TEST_CASE("A singular Schur factorization exits numerically and recovers",
          "[dense]")
{
  dense::QP<double> q(2, 1, 0, false, DenseBackend::PrimalLDLT);
  q.settings.initial_guess = InitialGuessStatus::NO_INITIAL_GUESS;
  // A power of two makes the reciprocal exact and the lost pivot deterministic.
  q.settings.default_mu_eq = std::ldexp(1., -30);
  q.settings.default_rho = 1e-8;
  q.settings.max_iter = 32;
  q.settings.max_iter_in = 32;
  Mat H = Mat::Identity(2, 2) * 1e-8, A = Mat::Ones(1, 2);
  Vec g(2);
  g << -1, 1;
  Vec b = Vec::Zero(1);
  q.init(H,
         g,
         A,
         b,
         proxsuite::nullopt,
         proxsuite::nullopt,
         proxsuite::nullopt,
         false);
  q.solve();
  REQUIRE(q.results.info.status == QPSolverOutput::PROXQP_NUMERICAL_ERROR);
  REQUIRE(q.results.info.iter <= 1);
  REQUIRE(q.results.info.iter_ext <= 1);
  REQUIRE(!std::isnan(q.results.info.pri_res));
  q.settings.initial_guess =
    InitialGuessStatus::WARM_START_WITH_PREVIOUS_RESULT;
  // Update after failure must drop old dual/proximal/factorization state.
  H.setIdentity();
  A << 1, 0;
  q.update(H,
           g,
           A,
           b,
           proxsuite::nullopt,
           proxsuite::nullopt,
           proxsuite::nullopt,
           false);
  q.solve();
  REQUIRE(q.results.info.status == QPSolverOutput::PROXQP_SOLVED);
  REQUIRE(q.results.x.allFinite());
  REQUIRE(std::abs(q.results.x[0]) < 1e-5);
  REQUIRE(std::abs(q.results.x[1] + 1.) < 1e-5);
}

TEST_CASE(
  "Dense iteration counters count Newton attempts, including exhaustion",
  "[dense]")
{
  for (const auto backend :
       { DenseBackend::PrimalLDLT, DenseBackend::PrimalDualLDLT }) {
    for (int inner : { 0, 1, 2, 32 }) {
      dense::QP<double> q(2, 0, 0, false, backend);
      q.settings.initial_guess = InitialGuessStatus::NO_INITIAL_GUESS;
      q.settings.max_iter = 1;
      q.settings.max_iter_in = inner;
      q.settings.eps_abs = 1e-16;
      q.settings.eps_rel = 0;
      q.settings.default_rho = 1.;
      Mat H = Mat::Identity(2, 2);
      Vec g = Vec::Ones(2);
      q.init(H,
             g,
             proxsuite::nullopt,
             proxsuite::nullopt,
             proxsuite::nullopt,
             proxsuite::nullopt,
             proxsuite::nullopt,
             false);
      q.solve();
      REQUIRE(q.results.info.iter <= inner);
      REQUIRE(q.results.info.iter_ext == 1);
      if (inner <= 1)
        REQUIRE(q.results.info.iter == inner);
    }
  }
}

TEST_CASE(
  "Non-finite warm iterates cannot report solved and repeated solve recovers",
  "[dense]")
{
  for (const auto backend :
       { DenseBackend::PrimalLDLT, DenseBackend::PrimalDualLDLT }) {
    dense::QP<double> q(2, 0, 0, false, backend);
    q.settings.initial_guess =
      InitialGuessStatus::WARM_START_WITH_PREVIOUS_RESULT;
    Mat H = Mat::Identity(2, 2);
    Vec g = Vec::Ones(2);
    q.init(H,
           g,
           proxsuite::nullopt,
           proxsuite::nullopt,
           proxsuite::nullopt,
           proxsuite::nullopt,
           proxsuite::nullopt,
           false);
    q.results.x[0] = std::numeric_limits<double>::quiet_NaN();
    q.solve();
    REQUIRE(q.results.info.status == QPSolverOutput::PROXQP_NUMERICAL_ERROR);
    REQUIRE(q.results.info.iter == 0);
    q.solve();
    REQUIRE(q.results.info.status == QPSolverOutput::PROXQP_SOLVED);
    REQUIRE((q.results.x + g).lpNorm<Eigen::Infinity>() < q.settings.eps_abs);
  }
}

TEST_CASE("Duality gap uses multiplier signs even when active masks are stale",
          "[dense]")
{
  for (bool box : { false, true }) {
    for (double sign : { -1., 1. }) {
      dense::QP<double> q(1, 0, box ? 0 : 1, box, DenseBackend::PrimalDualLDLT);
      q.settings.initial_guess =
        InitialGuessStatus::WARM_START_WITH_PREVIOUS_RESULT;
      q.settings.check_duality_gap = true;
      q.settings.eps_abs = 1e-9;
      q.settings.eps_duality_gap_abs = 1e-9;
      Mat H = Mat::Identity(1, 1), C = H;
      Vec g = Vec::Constant(1, -2 * sign), lo = Vec::Constant(1, -1), hi = -lo;
      if (box) {
        q.init(H,
               g,
               proxsuite::nullopt,
               proxsuite::nullopt,
               proxsuite::nullopt,
               proxsuite::nullopt,
               proxsuite::nullopt,
               lo,
               hi,
               false);
      } else {
        q.init(H, g, proxsuite::nullopt, proxsuite::nullopt, C, lo, hi, false);
      }
      // Feasible and stationary, but z*(bound-Cx)=2: not optimal.
      q.results.x.setZero();
      q.results.z.setConstant(2 * sign);
      q.work.active_set_up.setConstant(false);
      q.work.active_set_low.setConstant(false);
      double residual = 0, rhs0 = 0, rhs1 = 0, rhs3 = 0, gap_rhs = 0, gap = 0;
      dense::global_dual_residual(q.results,
                                  q.work,
                                  q.model,
                                  box,
                                  q.ruiz,
                                  residual,
                                  rhs0,
                                  rhs1,
                                  rhs3,
                                  gap_rhs,
                                  gap,
                                  HessianType::Dense);
      REQUIRE(residual == 0.);
      REQUIRE(gap == 2.);
      q.solve();
      REQUIRE(q.results.info.status == QPSolverOutput::PROXQP_SOLVED);
      REQUIRE(std::abs(q.results.x[0] - sign) < 1e-8);
      REQUIRE(std::abs(q.results.info.duality_gap) <=
              q.settings.eps_duality_gap_abs);
    }
  }
}

TEST_CASE(
  "Gap convergence reduces opposing multipliers on narrow overlapping bounds",
  "[dense]")
{
  dense::QP<double> q(1, 0, 2, false, DenseBackend::PrimalDualLDLT);
  q.settings.initial_guess =
    InitialGuessStatus::WARM_START_WITH_PREVIOUS_RESULT;
  q.settings.check_duality_gap = true;
  q.settings.eps_abs = q.settings.eps_duality_gap_abs = 1e-10;
  q.settings.max_iter = q.settings.max_iter_in = 32;
  Mat H = Mat::Identity(1, 1), C = Mat::Ones(2, 1);
  Vec g = Vec::Zero(1), lo(2), hi(2);
  lo << 0, 1 - 1e-7;
  hi << 1, 1 + 1e-7;
  q.init(H, g, proxsuite::nullopt, proxsuite::nullopt, C, lo, hi, false);
  q.results.x[0] = 1 - 5e-8;
  q.results.z << 2, -(2 + q.results.x[0]);
  q.solve();
  REQUIRE(q.results.info.status == QPSolverOutput::PROXQP_SOLVED);
  REQUIRE(std::abs(q.results.x[0] - lo[1]) < 1e-9);
  REQUIRE(std::abs(q.results.info.duality_gap) <= 1e-10);
  REQUIRE(q.results.info.iter <= 32 * 32);
}

TEST_CASE("Unbounded sides report unsupported dual signs without infinite gap",
          "[dense]")
{
  for (bool box : { false, true }) {
    for (double z : { -1., -1e-20, 1e-20, 1. }) {
      dense::QP<double> q(1, 0, box ? 0 : 1, box, DenseBackend::PrimalDualLDLT);
      Mat H = Mat::Identity(1, 1), C = H;
      Vec g = Vec::Constant(1, -z);
      Vec hi =
        Vec::Constant(1, proxsuite::helpers::infinite_bound<double>::value());
      Vec lo = -hi;
      if (box)
        q.init(H,
               g,
               proxsuite::nullopt,
               proxsuite::nullopt,
               proxsuite::nullopt,
               proxsuite::nullopt,
               proxsuite::nullopt,
               lo,
               hi,
               false);
      else
        q.init(H, g, proxsuite::nullopt, proxsuite::nullopt, C, lo, hi, false);
      q.results.x.setZero();
      q.results.z.setConstant(z);
      double residual, rhs0, rhs1, rhs3, gap_rhs, gap;
      dense::global_dual_residual(q.results,
                                  q.work,
                                  q.model,
                                  box,
                                  q.ruiz,
                                  residual,
                                  rhs0,
                                  rhs1,
                                  rhs3,
                                  gap_rhs,
                                  gap,
                                  HessianType::Dense);
      REQUIRE(residual == std::abs(z));
      REQUIRE(gap == 0.);
    }
  }
}

TEST_CASE("Tight overlapping preservation rows retain a descending Newton step",
          "[dense]")
{
  for (double cost : { 1., 100. }) {
    dense::QP<double> q(3, 0, 4, true, DenseBackend::PrimalDualLDLT);
    q.settings.initial_guess = InitialGuessStatus::NO_INITIAL_GUESS;
    q.settings.check_duality_gap = true;
    q.settings.eps_abs = q.settings.eps_duality_gap_abs = 1e-10;
    q.settings.default_rho = 1e-8;
    q.settings.max_iter = 1000;
    q.settings.max_iter_in = 32;
    Mat H = Mat::Identity(3, 3) * 1e-8;
    H(0, 0) += 1.;
    H(1, 1) += cost;
    Vec g = Vec::Zero(3);
    g[2] = -1e-8;
    Mat C(4, 3);
    C << 1, 1, -1, 1, 1, -1, 0, 0, 1, 0, 0, 1;
    Vec lo(4), hi(4), lb(3), ub(3);
    lo << -5e-8, -5e-8, 0, 1 - 5e-8;
    hi << 5e-8, 5e-8, 1, 1 + 5e-8;
    ub << (cost == 1. ? .3 : 2.), 2.,
      proxsuite::helpers::infinite_bound<double>::value();
    lb = -ub;
    q.init(
      H, g, proxsuite::nullopt, proxsuite::nullopt, C, lo, hi, lb, ub, true);
    q.solve();
    REQUIRE(q.results.info.status == QPSolverOutput::PROXQP_SOLVED);
    const double expected = cost == 1. ? .3 : 100. / 101.;
    REQUIRE(std::abs(q.results.x[0] - expected) < 1e-6);
    REQUIRE(std::abs(q.results.x[1] - (1. - expected)) < 1e-6);
    REQUIRE(std::abs(q.results.info.duality_gap) <= 1e-10);
  }
}
