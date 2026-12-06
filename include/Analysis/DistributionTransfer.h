#ifndef VISHAP_INCLUDE_ANALYSIS_DISTRIBUTIONTRANSFER_H
#define VISHAP_INCLUDE_ANALYSIS_DISTRIBUTIONTRANSFER_H

#include "Support/Distribution.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>

// Scalar transfer functions over Distribution. These are the per-tensor rules
// of the distribution analysis, factored out so they can be applied both to a
// tensor summary and to each slice of a tensor.

namespace mlir::vishap {

/// \returns Distribution assuming \p value for min/max/mean and variance 0.
inline Distribution pointMassDist(double value) {
  return {value, value, value, 0.0};
}

/// X + Y, assuming X and Y independent.
inline Distribution addDist(const Distribution &lhs, const Distribution &rhs) {
  Distribution out;
  out.min = lhs.min + rhs.min;
  out.max = lhs.max + rhs.max;
  out.mean = lhs.mean + rhs.mean;
  out.variance = lhs.variance + rhs.variance;
  return out;
}

/// X - Y, assuming X and Y independent.
inline Distribution subDist(const Distribution &lhs, const Distribution &rhs) {
  Distribution out;
  out.min = lhs.min - rhs.max;
  out.max = lhs.max - rhs.min;
  out.mean = lhs.mean - rhs.mean;
  out.variance = lhs.variance + rhs.variance;
  return out;
}

/// X * Y, assuming X and Y independent.
inline Distribution mulDist(const Distribution &lhs, const Distribution &rhs) {
  double mean = lhs.mean * rhs.mean;
  double variance = (lhs.variance * rhs.variance) +
                    (lhs.variance * (rhs.mean * rhs.mean)) +
                    (rhs.variance * (lhs.mean * lhs.mean));

  double prod1 = lhs.min * rhs.min;
  double prod2 = lhs.min * rhs.max;
  double prod3 = lhs.max * rhs.min;
  double prod4 = lhs.max * rhs.max;
  return Distribution{.min = std::min({prod1, prod2, prod3, prod4}),
                      .max = std::max({prod1, prod2, prod3, prod4}),
                      .mean = mean,
                      .variance = variance};
}

/// scale * X for a finite scalar constant \p scale.
inline Distribution scaleDist(const Distribution &in, double scale) {
  if (scale == 0.0) {
    return pointMassDist(0.0);
  }
  double p1 = in.min * scale;
  double p2 = in.max * scale;
  return Distribution{.min = (scale > 0.0) ? p1 : p2,
                      .max = (scale > 0.0) ? p2 : p1,
                      .mean = in.mean * scale,
                      .variance = in.variance * (scale * scale)};
}

/// Explanations for why the distribution of an elementwise division cannot
/// be estimated.
enum class DivError { NoError, RangeContainsZero, ZeroMean };

/// X / Y, assuming X and Y independent. Fails if the divisor range contains
/// zero (unbounded result) or its mean is zero (mean estimate undefined).
/// See Seltman, "Approximations for Mean and Variance of a Ratio"
/// (https://www.stat.cmu.edu/~hseltman/files/ratio.pdf).
inline std::optional<Distribution> divDist(const Distribution &lhs,
                                           const Distribution &rhs,
                                           DivError *error = nullptr) {
  if (rhs.min <= 0.0 && rhs.max >= 0.0) {
    if (error) {
      *error = DivError::RangeContainsZero;
    }
    return std::nullopt;
  }
  if (rhs.mean == 0.0) {
    if (error) {
      *error = DivError::ZeroMean;
    }
    return std::nullopt;
  }

  Distribution out;
  double muYSq = rhs.mean * rhs.mean;
  out.mean = lhs.mean / rhs.mean;
  out.variance = lhs.variance / muYSq +
                 (lhs.mean * lhs.mean) * rhs.variance / (muYSq * muYSq);

  double c00 = lhs.min / rhs.min;
  double c01 = lhs.min / rhs.max;
  double c10 = lhs.max / rhs.min;
  double c11 = lhs.max / rhs.max;
  out.min = std::min({c00, c01, c10, c11});
  out.max = std::max({c00, c01, c10, c11});
  return out;
}

/// clamp(X, lo, hi) for X ~ N(mu, sigma^2), i.e. the winsorized variable.
/// With alpha = (lo - mu)/sigma and beta = (hi - mu)/sigma, the moments of Y
/// have a closed form in terms of the standard normal CDF Phi and PDF phi:
///   P(X < lo) = Phi(alpha),  P(X > hi) = 1 - Phi(beta)
///   E[X * 1{lo<X<hi}]   = mu*pMid - sigma*(phi(beta) - phi(alpha))
///   E[X^2 * 1{lo<X<hi}] = (mu^2 + sigma^2)*pMid
///                         - sigma^2*(beta*phi(beta) - alpha*phi(alpha))
///                         - 2*mu*sigma*(phi(beta) - phi(alpha))
/// where pMid = Phi(beta) - Phi(alpha). Infinite bounds reduce to one-sided
/// clamping (e.g. ReLU when lo = 0 and hi = +inf). Requires lo <= hi.
inline Distribution clampDist(const Distribution &in, double lowerBound,
                              double upperBound) {
  // clamp is monotone, so the output extrema are the clamped input extrema.
  double outMin = std::min(std::max(in.min, lowerBound), upperBound);
  double outMax = std::min(std::max(in.max, lowerBound), upperBound);

  double mu = in.mean;
  double sigma = std::sqrt(in.variance);

  // A degenerate (constant) input is clamped deterministically. The Gaussian
  // formulas below would produce NaN from (bound - mu) / 0.
  if (!(sigma > 0.0)) {
    double value = std::min(std::max(mu, lowerBound), upperBound);
    return Distribution{
        .min = outMin, .max = outMax, .mean = value, .variance = 0.0};
  }

  auto stdNormalCdf = [](double z) {
    return 0.5 * (1 + std::erf(z / std::sqrt(2)));
  };
  auto stdNormalPdf = [](double z) {
    return (1 / std::sqrt(2 * M_PI)) * std::exp(-0.5 * z * z);
  };

  // Handle infinite bounds explicitly: beta*phi(beta) would evaluate to
  // inf * 0 = NaN numerically, even though its limit is 0.
  double cdfLo = 0.0, pdfLo = 0.0, alphaPdfLo = 0.0;
  if (std::isfinite(lowerBound)) {
    double alpha = (lowerBound - mu) / sigma;
    cdfLo = stdNormalCdf(alpha);
    pdfLo = stdNormalPdf(alpha);
    alphaPdfLo = alpha * pdfLo;
  }

  double cdfHi = 1.0, pdfHi = 0.0, betaPdfHi = 0.0;
  if (std::isfinite(upperBound)) {
    double beta = (upperBound - mu) / sigma;
    cdfHi = stdNormalCdf(beta);
    pdfHi = stdNormalPdf(beta);
    betaPdfHi = beta * pdfHi;
  }

  // Probability of landing below, inside, and above the clamping interval.
  double probLo = cdfLo;
  double probHi = 1.0 - cdfHi;
  double probMid = cdfHi - cdfLo;

  // Partial first and second moments of X over the interval (lo, hi).
  double midMean = mu * probMid - sigma * (pdfHi - pdfLo);
  double midSecondMoment = (mu * mu + sigma * sigma) * probMid -
                           sigma * sigma * (betaPdfHi - alphaPdfLo) -
                           2 * mu * sigma * (pdfHi - pdfLo);

  // Combine with the point masses at the bounds. Infinite bounds carry zero
  // probability, so their (otherwise non-finite) contributions are dropped.
  double clampedMean = midMean;
  double clampedSecondMoment = midSecondMoment;
  if (std::isfinite(lowerBound)) {
    clampedMean += probLo * lowerBound;
    clampedSecondMoment += probLo * lowerBound * lowerBound;
  }
  if (std::isfinite(upperBound)) {
    clampedMean += probHi * upperBound;
    clampedSecondMoment += probHi * upperBound * upperBound;
  }

  // Var[Y] = E[Y^2] - E[Y]^2. Guard against small negative values caused by
  // floating-point cancellation.
  double clampedVariance =
      std::max(0.0, clampedSecondMoment - clampedMean * clampedMean);

  return Distribution{.min = outMin,
                      .max = outMax,
                      .mean = clampedMean,
                      .variance = clampedVariance};
}

/// exp(X). If X ~ Normal(mu, sigma^2), then exp(X) is log-normal with
///   E[exp(X)] = exp(mu + sigma^2/2)
///   Var[exp(X)] = (exp(sigma^2) - 1) * exp(2mu + sigma^2)
inline Distribution expDist(const Distribution &in) {
  Distribution out;
  out.mean = std::exp(in.mean + (in.variance / 2));
  double twoMuPlusVar = 2 * in.mean + in.variance;
  double expVar = std::exp(in.variance);
  if (std::isfinite(expVar)) {
    out.variance = (expVar - 1) * std::exp(twoMuPlusVar);
  } else {
    // Avoid inf * 0 = NaN when exp(variance) overflows while 2*mean + variance
    // underflows to 0 (e.g. masked attention logits at -FLT_MAX).
    double term1 = std::exp(twoMuPlusVar + in.variance);
    double term2 = std::exp(twoMuPlusVar);
    out.variance = std::isinf(term1) ? term1 : (term1 - term2);
  }
  out.min = std::exp(in.min);
  out.max = std::exp(in.max);
  return out;
}

namespace detail {
/// Diagonal bivariate standard normal excess:
///   BvN(a, a; rho) - Phi(a)^2 = (1 / 2*pi) * int_0^{arcsin(rho)}
///                               exp(-a^2 / (1 + sin(theta))) dtheta
/// for rho in [0, 1], evaluated with 3-point Gauss-Legendre quadrature.
inline double bivariateNormalDiagExcess(double a, double rho) {
  rho = std::clamp(rho, 0.0, 1.0);
  if (!(rho > 0.0)) {
    return 0.0;
  }
  double aSq = a * a;
  if (!std::isfinite(aSq)) {
    return 0.0;
  }
  constexpr double kSqrt3Over5 = 0.77459666924148337704;
  constexpr double kNodes[3] = {-kSqrt3Over5, 0.0, kSqrt3Over5};
  constexpr double kWeights[3] = {5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0};

  double half = 0.5 * std::asin(rho);
  double acc = 0.0;
  for (int i = 0; i < 3; ++i) {
    double theta = half * (kNodes[i] + 1.0);
    acc += kWeights[i] * std::exp(-aSq / (1.0 + std::sin(theta)));
  }
  return (half * acc) / (2.0 * M_PI);
}

/// Evaluate GELU(x) = 0.5 * x * (1 + erf(x / sqrt(2))), handling +-inf without
/// producing -inf * 0 = NaN.
inline double evalGelu(double x) {
  if (std::isnan(x)) {
    return x;
  }
  if (!std::isfinite(x)) {
    return (x > 0.0) ? x : 0.0;
  }
  return 0.5 * x * (1.0 + std::erf(x / std::sqrt(2.0)));
}

/// Evaluate logistic(x) = 1 / (1 + exp(-x)) without exp overflow for large
/// negative x or 1 + tanh(x / 2) cancellation near 0.
inline double evalLogistic(double x) {
  if (std::isnan(x)) {
    return x;
  }
  if (x >= 0.0) {
    return 1.0 / (1.0 + std::exp(-x));
  }
  double ex = std::exp(x);
  return ex / (1.0 + ex);
}

/// Evaluate SiLU(x) = x * logistic(x), handling +-inf without producing
/// -inf * 0 = NaN.
inline double evalSilu(double x) {
  if (std::isnan(x)) {
    return x;
  }
  if (!std::isfinite(x)) {
    return (x > 0.0) ? x : 0.0;
  }
  return x * evalLogistic(x);
}
} // namespace detail

/// tanh(X) for X ~ N(mu, sigma^2).
///
/// tanh is strictly increasing with image [-1, 1], giving exact interval
/// bounds. For the moments, use a self-consistent probit/logistic approximation
///   m = tanh(mu / sqrt(1 + (pi / 2) * sigma^2))
///   v = (1 - m^2) * (1 - 1 / sqrt(1 + 2 * (1 - m^2) * sigma^2))
/// which recovers the exact delta-method variance sech^4(mu) * sigma^2 as
/// sigma -> 0 and the Rademacher sign limit 1 - m^2 as sigma -> +inf, while
/// staying bounded in [0, 1 - m^2] for all (mu, sigma^2).
inline Distribution tanhDist(const Distribution &in) {
  double outMin = std::tanh(in.min);
  double outMax = std::tanh(in.max);

  if (!(in.variance > 0.0)) {
    double val = std::tanh(in.mean);
    if (outMin <= outMax && std::isfinite(val)) {
      val = std::clamp(val, outMin, outMax);
    }
    return Distribution{
        .min = outMin, .max = outMax, .mean = val, .variance = 0.0};
  }

  if (!std::isfinite(in.mean) || !std::isfinite(in.variance)) {
    if (!std::isnan(in.mean) && !std::isfinite(in.mean) &&
        std::isfinite(in.variance)) {
      double val = std::tanh(in.mean);
      if (outMin <= outMax) {
        val = std::clamp(val, outMin, outMax);
      }
      return Distribution{
          .min = outMin, .max = outMax, .mean = val, .variance = 0.0};
    }
    if (std::isfinite(in.mean) && !std::isnan(in.variance) &&
        in.variance > 0.0) {
      double outMean = (outMin <= outMax) ? std::clamp(0.0, outMin, outMax) : 0.0;
      double maxVar =
          (outMin <= outMax)
              ? std::max(0.0, (outMax - outMean) * (outMean - outMin))
              : 1.0;
      return Distribution{
          .min = outMin, .max = outMax, .mean = outMean, .variance = maxVar};
    }
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    return Distribution{
        .min = outMin, .max = outMax, .mean = nan, .variance = nan};
  }

  double mu = in.mean;
  double sigmaSq = in.variance;
  double rawMean = std::tanh(mu / std::sqrt(1.0 + (M_PI / 2.0) * sigmaSq));
  double s = std::max(0.0, 1.0 - rawMean * rawMean);
  double rawVar = s * (1.0 - 1.0 / std::sqrt(1.0 + 2.0 * s * sigmaSq));

  double outMean =
      (outMin <= outMax) ? std::clamp(rawMean, outMin, outMax) : rawMean;
  double outVar = std::max(0.0, rawVar);
  if (outMin <= outMax) {
    double maxVar = std::max(0.0, (outMax - outMean) * (outMean - outMin));
    outVar = std::min(outVar, maxVar);
  }
  return Distribution{
      .min = outMin, .max = outMax, .mean = outMean, .variance = outVar};
}

/// erf(X) for X ~ N(mu, sigma^2).
///
/// Since erf(x) = 2*Phi(sqrt(2)*x) - 1, for X ~ N(mu, sigma^2) the mean has the
/// exact closed form E[erf(X)] = erf(mu / sqrt(1 + 2*sigma^2)), and the
/// variance is 4 * (BvN(a, a; rho) - Phi(a)^2) with
/// a = sqrt(2)*mu / sqrt(1 + 2*sigma^2) and rho = 2*sigma^2 / (1 + 2*sigma^2).
inline Distribution erfDist(const Distribution &in) {
  double outMin = std::erf(in.min);
  double outMax = std::erf(in.max);

  if (!(in.variance > 0.0)) {
    double val = std::erf(in.mean);
    if (outMin <= outMax && std::isfinite(val)) {
      val = std::clamp(val, outMin, outMax);
    }
    return Distribution{
        .min = outMin, .max = outMax, .mean = val, .variance = 0.0};
  }

  if (!std::isfinite(in.mean) || !std::isfinite(in.variance)) {
    if (!std::isnan(in.mean) && !std::isfinite(in.mean) &&
        std::isfinite(in.variance)) {
      double val = std::erf(in.mean);
      if (outMin <= outMax) {
        val = std::clamp(val, outMin, outMax);
      }
      return Distribution{
          .min = outMin, .max = outMax, .mean = val, .variance = 0.0};
    }
    if (std::isfinite(in.mean) && !std::isnan(in.variance) &&
        in.variance > 0.0) {
      double outMean = (outMin <= outMax) ? std::clamp(0.0, outMin, outMax) : 0.0;
      double maxVar =
          (outMin <= outMax)
              ? std::max(0.0, (outMax - outMean) * (outMean - outMin))
              : 1.0;
      return Distribution{
          .min = outMin, .max = outMax, .mean = outMean, .variance = maxVar};
    }
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    return Distribution{
        .min = outMin, .max = outMax, .mean = nan, .variance = nan};
  }

  double mu = in.mean;
  double sigmaSq = in.variance;
  double denom = std::sqrt(1.0 + 2.0 * sigmaSq);
  double rawMean = std::erf(mu / denom);
  double a = (std::sqrt(2.0) * mu) / denom;
  double rho = (2.0 * sigmaSq) / (1.0 + 2.0 * sigmaSq);
  double rawVar = 4.0 * detail::bivariateNormalDiagExcess(a, rho);

  double outMean =
      (outMin <= outMax) ? std::clamp(rawMean, outMin, outMax) : rawMean;
  double outVar = std::max(0.0, rawVar);
  if (outMin <= outMax) {
    double maxVar = std::max(0.0, (outMax - outMean) * (outMean - outMin));
    outVar = std::min(outVar, maxVar);
  }
  return Distribution{
      .min = outMin, .max = outMax, .mean = outMean, .variance = outVar};
}

/// GELU(X) = 0.5 * X * (1 + erf(X / sqrt(2))) = X * Phi(X) for X ~ N(mu, sigma^2).
///
/// GELU attains a unique global minimum at x* ~= -0.7517915247 where
/// GELU(x*) ~= -0.1700406990, decreasing on (-inf, x*) and increasing on
/// (x*, +inf). By Stein's lemma, E[X * Phi(X)] = mu * Phi(a) + sigma^2 * t * phi(a)
/// with t = 1 / sqrt(1 + sigma^2) and a = mu * t, and E[X^2 * Phi(X)^2] reduces
/// to E[Phi(X)^2] = BvN(a, a; sigma^2 / (1 + sigma^2)) plus elementary Gaussian
/// terms.
inline Distribution geluDist(const Distribution &in) {
  constexpr double kGeluMinArg = -0.7517915246935749;
  constexpr double kGeluMinVal = -0.17004069901843235;

  double outMin = std::numeric_limits<double>::infinity();
  double outMax = -std::numeric_limits<double>::infinity();
  if (in.min <= in.max) {
    double gLo = detail::evalGelu(in.min);
    double gHi = detail::evalGelu(in.max);
    outMax = std::max(gLo, gHi);
    outMin = (in.min <= kGeluMinArg && kGeluMinArg <= in.max)
                 ? std::min({kGeluMinVal, gLo, gHi})
                 : std::min(gLo, gHi);
  } else if (std::isnan(in.min) || std::isnan(in.max)) {
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    outMin = nan;
    outMax = nan;
  }

  if (!(in.variance > 0.0)) {
    double val = detail::evalGelu(in.mean);
    if (outMin <= outMax && std::isfinite(val)) {
      val = std::clamp(val, outMin, outMax);
    }
    return Distribution{
        .min = outMin, .max = outMax, .mean = val, .variance = 0.0};
  }

  if (!std::isfinite(in.mean) || !std::isfinite(in.variance)) {
    if (!std::isnan(in.mean) && !std::isfinite(in.mean) &&
        std::isfinite(in.variance)) {
      if (in.mean < 0.0) {
        double m = (outMin <= outMax) ? std::clamp(0.0, outMin, outMax) : 0.0;
        return Distribution{
            .min = outMin, .max = outMax, .mean = m, .variance = 0.0};
      }
      return Distribution{
          .min = outMin, .max = outMax, .mean = in.mean, .variance = in.variance};
    }
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    return Distribution{
        .min = outMin, .max = outMax, .mean = nan, .variance = nan};
  }

  auto stdNormalCdf = [](double z) {
    return 0.5 * (1.0 + std::erf(z / std::sqrt(2.0)));
  };
  auto stdNormalPdf = [](double z) {
    return (1.0 / std::sqrt(2.0 * M_PI)) * std::exp(-0.5 * z * z);
  };

  double mu = in.mean;
  double sigmaSq = in.variance;
  double onePlusVar = 1.0 + sigmaSq;
  double t = 1.0 / std::sqrt(onePlusVar);
  double a = mu * t;
  double phiA = stdNormalPdf(a);
  double cdfA = stdNormalCdf(a);
  double rawMean = mu * cdfA + sigmaSq * t * phiA;

  double rho = sigmaSq / onePlusVar;
  double excess = detail::bivariateNormalDiagExcess(a, rho);

  double onePlusTwoVar = 1.0 + 2.0 * sigmaSq;
  double b = mu / std::sqrt(onePlusVar * onePlusTwoVar);
  double phiB = stdNormalPdf(b);
  double cdfB = stdNormalCdf(b);
  double muW = mu / onePlusVar;
  double varW = sigmaSq / onePlusVar;
  double eCdfPhi = t * phiA * cdfB;
  double eXCdfPhi =
      t * phiA * (muW * cdfB + (varW / std::sqrt(1.0 + varW)) * phiB);

  // Cancel mu^2 * cdfA^2 analytically between E[X^2 * Phi(X)^2] and E[X * Phi(X)]^2
  // so large positive mu does not suffer catastrophic cancellation.
  double meanTail = sigmaSq * t * phiA;
  double rawVar = sigmaSq * (cdfA * cdfA) + (mu * mu + sigmaSq) * excess +
                  2.0 * sigmaSq * (mu * eCdfPhi + eXCdfPhi) -
                  2.0 * mu * cdfA * meanTail - meanTail * meanTail;

  double outMean =
      (outMin <= outMax) ? std::clamp(rawMean, outMin, outMax) : rawMean;
  double outVar = std::max(0.0, rawVar);
  if (outMin <= outMax && std::isfinite(outMin) && std::isfinite(outMax)) {
    double maxVar = std::max(0.0, (outMax - outMean) * (outMean - outMin));
    outVar = std::min(outVar, maxVar);
  }
  return Distribution{
      .min = outMin, .max = outMax, .mean = outMean, .variance = outVar};
}

/// logistic(X) = 1 / (1 + exp(-X)) = 0.5 * (1 + tanh(X / 2)) for X ~ N(mu, sigma^2).
///
/// logistic is strictly increasing with image [0, 1], giving exact interval
/// bounds. For the moments, use the affine counterpart of \ref tanhDist
/// (MacKay's probit/logistic approximation):
///   m = logistic(mu / sqrt(1 + (pi / 8) * sigma^2))
///   v = m * (1 - m) * (1 - 1 / sqrt(1 + 2 * m * (1 - m) * sigma^2))
/// which recovers the exact delta-method variance [m * (1 - m)]^2 * sigma^2 as
/// sigma -> 0 and the Bernoulli saturation limit m * (1 - m) as sigma -> +inf,
/// while staying bounded in [0, m * (1 - m)] for all (mu, sigma^2).
inline Distribution logisticDist(const Distribution &in) {
  double outMin = detail::evalLogistic(in.min);
  double outMax = detail::evalLogistic(in.max);

  if (!(in.variance > 0.0)) {
    double val = detail::evalLogistic(in.mean);
    if (outMin <= outMax && std::isfinite(val)) {
      val = std::clamp(val, outMin, outMax);
    }
    return Distribution{
        .min = outMin, .max = outMax, .mean = val, .variance = 0.0};
  }

  if (!std::isfinite(in.mean) || !std::isfinite(in.variance)) {
    if (!std::isnan(in.mean) && !std::isfinite(in.mean) &&
        std::isfinite(in.variance)) {
      double val = detail::evalLogistic(in.mean);
      if (outMin <= outMax) {
        val = std::clamp(val, outMin, outMax);
      }
      return Distribution{
          .min = outMin, .max = outMax, .mean = val, .variance = 0.0};
    }
    if (std::isfinite(in.mean) && !std::isnan(in.variance) &&
        in.variance > 0.0) {
      double outMean =
          (outMin <= outMax) ? std::clamp(0.5, outMin, outMax) : 0.5;
      double maxVar =
          (outMin <= outMax)
              ? std::max(0.0, (outMax - outMean) * (outMean - outMin))
              : 0.25;
      return Distribution{
          .min = outMin, .max = outMax, .mean = outMean, .variance = maxVar};
    }
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    return Distribution{
        .min = outMin, .max = outMax, .mean = nan, .variance = nan};
  }

  double mu = in.mean;
  double sigmaSq = in.variance;
  double rawMean =
      detail::evalLogistic(mu / std::sqrt(1.0 + (M_PI / 8.0) * sigmaSq));
  double s = std::max(0.0, rawMean * (1.0 - rawMean));
  double rawVar = s * (1.0 - 1.0 / std::sqrt(1.0 + 2.0 * s * sigmaSq));

  double outMean =
      (outMin <= outMax) ? std::clamp(rawMean, outMin, outMax) : rawMean;
  double outVar = std::max(0.0, rawVar);
  if (outMin <= outMax) {
    double maxVar = std::max(0.0, (outMax - outMean) * (outMean - outMin));
    outVar = std::min(outVar, maxVar);
  }
  return Distribution{
      .min = outMin, .max = outMax, .mean = outMean, .variance = outVar};
}

/// SiLU(X) = X * logistic(X) for X ~ N(mu, sigma^2).
///
/// SiLU attains a unique global minimum at x* = -W(1/e) - 1 ~= -1.2784645428
/// where SiLU(x*) = 1 + x* ~= -0.2784645428, decreasing on (-inf, x*) and
/// increasing on (x*, +inf). By Stein's lemma with the logistic-normal mean m,
///   E[X * logistic(X)] ~= mu * m + sigma^2 * m * (1 - m) / sqrt(1 + (pi / 8) * sigma^2),
/// and the variance is evaluated via the probit scaling
/// SiLU(X) ~= (1 / lambda) * GELU(lambda * X) with lambda = sqrt(pi / 8),
/// preserving the analytical mu^2 * Phi(a)^2 cancellation at large positive mu.
inline Distribution siluDist(const Distribution &in) {
  constexpr double kSiluMinArg = -1.2784645427610738;
  constexpr double kSiluMinVal = -0.2784645427610738;

  double outMin = std::numeric_limits<double>::infinity();
  double outMax = -std::numeric_limits<double>::infinity();
  if (in.min <= in.max) {
    double sLo = detail::evalSilu(in.min);
    double sHi = detail::evalSilu(in.max);
    outMax = std::max(sLo, sHi);
    outMin = (in.min <= kSiluMinArg && kSiluMinArg <= in.max)
                 ? std::min({kSiluMinVal, sLo, sHi})
                 : std::min(sLo, sHi);
  } else if (std::isnan(in.min) || std::isnan(in.max)) {
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    outMin = nan;
    outMax = nan;
  }

  if (!(in.variance > 0.0)) {
    double val = detail::evalSilu(in.mean);
    if (outMin <= outMax && std::isfinite(val)) {
      val = std::clamp(val, outMin, outMax);
    }
    return Distribution{
        .min = outMin, .max = outMax, .mean = val, .variance = 0.0};
  }

  if (!std::isfinite(in.mean) || !std::isfinite(in.variance)) {
    if (!std::isnan(in.mean) && !std::isfinite(in.mean) &&
        std::isfinite(in.variance)) {
      if (in.mean < 0.0) {
        double m = (outMin <= outMax) ? std::clamp(0.0, outMin, outMax) : 0.0;
        return Distribution{
            .min = outMin, .max = outMax, .mean = m, .variance = 0.0};
      }
      return Distribution{
          .min = outMin, .max = outMax, .mean = in.mean, .variance = in.variance};
    }
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    return Distribution{
        .min = outMin, .max = outMax, .mean = nan, .variance = nan};
  }

  auto stdNormalCdf = [](double z) {
    return 0.5 * (1.0 + std::erf(z / std::sqrt(2.0)));
  };
  auto stdNormalPdf = [](double z) {
    return (1.0 / std::sqrt(2.0 * M_PI)) * std::exp(-0.5 * z * z);
  };

  constexpr double kLambdaSq = M_PI / 8.0;
  const double lambda = std::sqrt(kLambdaSq);

  double mu = in.mean;
  double sigmaSq = in.variance;
  double denom = std::sqrt(1.0 + kLambdaSq * sigmaSq);
  double m = detail::evalLogistic(mu / denom);
  double rawMean = mu * m + sigmaSq * (m * (1.0 - m)) / denom;

  double muG = lambda * mu;
  double sigmaSqG = kLambdaSq * sigmaSq;
  double onePlusVar = 1.0 + sigmaSqG;
  double t = 1.0 / std::sqrt(onePlusVar);
  double a = muG * t;
  double phiA = stdNormalPdf(a);
  double cdfA = stdNormalCdf(a);
  double rho = sigmaSqG / onePlusVar;
  double excess = detail::bivariateNormalDiagExcess(a, rho);

  double onePlusTwoVar = 1.0 + 2.0 * sigmaSqG;
  double b = muG / std::sqrt(onePlusVar * onePlusTwoVar);
  double phiB = stdNormalPdf(b);
  double cdfB = stdNormalCdf(b);
  double muW = muG / onePlusVar;
  double varW = sigmaSqG / onePlusVar;
  double eCdfPhi = t * phiA * cdfB;
  double eXCdfPhi =
      t * phiA * (muW * cdfB + (varW / std::sqrt(1.0 + varW)) * phiB);

  double meanTail = sigmaSqG * t * phiA;
  double rawVarG = sigmaSqG * (cdfA * cdfA) + (muG * muG + sigmaSqG) * excess +
                   2.0 * sigmaSqG * (muG * eCdfPhi + eXCdfPhi) -
                   2.0 * muG * cdfA * meanTail - meanTail * meanTail;
  double rawVar = rawVarG / kLambdaSq;

  double outMean =
      (outMin <= outMax) ? std::clamp(rawMean, outMin, outMax) : rawMean;
  double outVar = std::max(0.0, rawVar);
  if (outMin <= outMax && std::isfinite(outMin) && std::isfinite(outMax)) {
    double maxVar = std::max(0.0, (outMax - outMean) * (outMean - outMin));
    outVar = std::min(outVar, maxVar);
  }
  return Distribution{
      .min = outMin, .max = outMax, .mean = outMean, .variance = outVar};
}

/// X^2. For X ~ N(mu, sigma^2), E[X^2] = mu^2 + sigma^2 and
/// Var[X^2] = 2 * sigma^2 * (sigma^2 + 2 * mu^2). When the input interval
/// crosses zero, the lower bound is 0.
inline Distribution squareDist(const Distribution &in) {
  double minSq = in.min * in.min;
  double maxSq = in.max * in.max;
  double outMin =
      (in.min <= 0.0 && in.max >= 0.0) ? 0.0 : std::min(minSq, maxSq);
  double outMax = std::max(minSq, maxSq);

  double muSq = in.mean * in.mean;
  double outMean = muSq + in.variance;
  if (outMin <= outMax) {
    outMean = std::clamp(outMean, outMin, outMax);
  }
  double outVariance = 2.0 * in.variance * (in.variance + 2.0 * muSq);
  return Distribution{
      .min = outMin, .max = outMax, .mean = outMean, .variance = outVariance};
}

/// sqrt(X) = X^(1/2). Fails if the input range contains values < 0.
///
/// sqrt is monotonically increasing on [0, +inf). For the moments with mu > 0,
/// use a second-order Taylor expansion (delta method) of g(X) = X^(1/2) around
/// mu, with g'(x) = x^(-1/2)/2 and g''(x) = -x^(-3/2)/4:
///   E[g(X)]   ~= sqrt(mu) * (1 - sigma^2 / (8*mu^2))
///   Var[g(X)] ~= sigma^2 / (4*mu)
inline std::optional<Distribution> sqrtDist(const Distribution &in) {
  if (in.min < 0.0) {
    return std::nullopt;
  }
  double outMin = std::sqrt(in.min);
  double outMax = std::sqrt(in.max);
  if (!(in.mean > 0.0)) {
    return Distribution{
        .min = outMin, .max = outMax, .mean = 0.0, .variance = 0.0};
  }
  double mu = in.mean;
  double sigmaSq = in.variance;
  double rawMean = std::sqrt(mu) * (1.0 - sigmaSq / (8.0 * mu * mu));
  double outMean =
      (outMin <= outMax) ? std::clamp(rawMean, outMin, outMax) : rawMean;
  double outVariance = sigmaSq / (4.0 * mu);
  return Distribution{
      .min = outMin, .max = outMax, .mean = outMean, .variance = outVariance};
}

/// Comparison predicates supported by \ref compareDist.
enum class CompareKind { EQ, NE, LT, LE, GT, GE };

/// Bernoulli(p) distribution on {0, 1}.
inline Distribution bernoulliDist(double p) {
  p = std::clamp(p, 0.0, 1.0);
  return Distribution{
      .min = 0.0, .max = 1.0, .mean = p, .variance = p * (1.0 - p)};
}

/// Elementwise comparison X op Y producing a 0/1 boolean distribution.
/// Returns an exact point mass when the input intervals decide the predicate.
inline Distribution compareDist(const Distribution &lhs,
                                const Distribution &rhs, CompareKind kind) {
  switch (kind) {
  case CompareKind::LT:
    if (lhs.max < rhs.min)
      return pointMassDist(1.0);
    if (lhs.min >= rhs.max)
      return pointMassDist(0.0);
    break;
  case CompareKind::LE:
    if (lhs.max <= rhs.min)
      return pointMassDist(1.0);
    if (lhs.min > rhs.max)
      return pointMassDist(0.0);
    break;
  case CompareKind::GT:
    if (lhs.min > rhs.max)
      return pointMassDist(1.0);
    if (lhs.max <= rhs.min)
      return pointMassDist(0.0);
    break;
  case CompareKind::GE:
    if (lhs.min >= rhs.max)
      return pointMassDist(1.0);
    if (lhs.max < rhs.min)
      return pointMassDist(0.0);
    break;
  case CompareKind::EQ:
    if (lhs.max < rhs.min || lhs.min > rhs.max)
      return pointMassDist(0.0);
    if (lhs.min == lhs.max && rhs.min == rhs.max && lhs.min == rhs.min)
      return pointMassDist(1.0);
    return bernoulliDist(0.5);
  case CompareKind::NE:
    if (lhs.max < rhs.min || lhs.min > rhs.max)
      return pointMassDist(1.0);
    if (lhs.min == lhs.max && rhs.min == rhs.max && lhs.min == rhs.min)
      return pointMassDist(0.0);
    return bernoulliDist(0.5);
  }

  double muDiff = lhs.mean - rhs.mean;
  double sigmaDiff = std::sqrt(lhs.variance + rhs.variance);
  if (!(sigmaDiff > 0.0) || !std::isfinite(muDiff) ||
      !std::isfinite(sigmaDiff)) {
    return bernoulliDist(0.5);
  }
  double z = (kind == CompareKind::LT || kind == CompareKind::LE)
                 ? (-muDiff / sigmaDiff)
                 : (muDiff / sigmaDiff);
  double p = 0.5 * (1.0 + std::erf(z / std::sqrt(2.0)));
  return bernoulliDist(p);
}

/// Bernoulli mixture: \p onTrue with probability \p p in [0, 1] and \p onFalse
/// with probability 1 - p.
inline Distribution selectProbDist(double p, const Distribution &onTrue,
                                   const Distribution &onFalse) {
  if (p <= 0.0) {
    return onFalse;
  }
  if (p >= 1.0) {
    return onTrue;
  }
  double q = 1.0 - p;
  double mean = p * onTrue.mean + q * onFalse.mean;
  double diffTrue = onTrue.mean - mean;
  double diffFalse = onFalse.mean - mean;
  double variance = p * (onTrue.variance + diffTrue * diffTrue) +
                    q * (onFalse.variance + diffFalse * diffFalse);
  return Distribution{.min = std::min(onTrue.min, onFalse.min),
                      .max = std::max(onTrue.max, onFalse.max),
                      .mean = mean,
                      .variance = variance};
}

/// select(pred, onTrue, onFalse) where \p pred describes a 0/1 boolean
/// predicate. Point-mass predicates keep the chosen branch without widening
/// [min, max].
inline Distribution selectDist(const Distribution &pred,
                               const Distribution &onTrue,
                               const Distribution &onFalse) {
  if (pred.max <= 0.0) {
    return onFalse;
  }
  if (pred.min >= 1.0) {
    return onTrue;
  }
  double p = std::isfinite(pred.mean) ? std::clamp(pred.mean, 0.0, 1.0) : 0.5;
  return selectProbDist(p, onTrue, onFalse);
}

/// rsqrt(X) = X^(-1/2). Fails if the input range contains values <= 0.
///
/// rsqrt is monotonically decreasing, so the interval endpoints swap. For the
/// moments, use a second-order Taylor expansion (delta method) of
/// g(X) = X^(-1/2) around the mean mu, with g'(x) = -x^(-3/2)/2 and
/// g''(x) = 3*x^(-5/2)/4:
///   E[g(X)]   ~= g(mu) + g''(mu)/2 * sigma^2
///             =  mu^(-1/2) * (1 + 3*sigma^2 / (8*mu^2))
///   Var[g(X)] ~= g'(mu)^2 * sigma^2 = sigma^2 / (4*mu^3)
/// Caveat: this approximation is only accurate when the coefficient of
/// variation sigma/mu is small; for widely spread inputs it can severely
/// underestimate the moments.
inline std::optional<Distribution> rsqrtDist(const Distribution &in) {
  if (in.min <= 0.0) {
    return std::nullopt;
  }
  double mu = in.mean;
  double sigmaSq = in.variance;
  Distribution out;
  out.min = 1.0 / std::sqrt(in.max);
  out.max = 1.0 / std::sqrt(in.min);
  out.mean = (1.0 / std::sqrt(mu)) * (1.0 + 3.0 * sigmaSq / (8.0 * mu * mu));
  out.variance = sigmaSq / (4.0 * mu * mu * mu);
  return out;
}

/// Sum of \p n independent copies of \p in.
inline Distribution sumOfIidDist(int64_t n, const Distribution &in) {
  return {.min = in.min * n,
          .max = in.max * n,
          .mean = in.mean * n,
          // FIXME: There probably is a more accurate way to estimate this
          .variance = in.variance * n};
}

/// Maximum over copies of \p in.
inline Distribution maxOfIidDist(const Distribution &in) {
  return {.min = in.min,
          .max = in.max,
          // FIXME: This estimation can be improved
          .mean = in.mean + in.variance,
          .variance = in.variance};
}

/// Distribution of a sum of many products given the accumulated \p mean and
/// \p variance of the sum. The range is bounded by a fixed number of standard
/// deviations from the mean instead of interval arithmetic, which would
/// grossly overestimate it.
///
/// FIXME: This heuristic may be incorrect or unsound. We need to test it
/// empirically, or try a more dynamic approach.
inline Distribution accumulationDist(double mean, double variance) {
  constexpr double delta = 6.0;
  Distribution out;
  out.mean = mean;
  out.variance = variance;
  out.min = mean - delta * std::sqrt(variance);
  out.max = mean + delta * std::sqrt(variance);
  return out;
}

/// Sum over \p contractionSize independent products X * Y, as in a matrix
/// multiplication or convolution.
inline Distribution contractionDist(int64_t contractionSize,
                                    const Distribution &lhs,
                                    const Distribution &rhs) {
  // Assume that the mean of each element product is lhs.mean * rhs.mean.
  // Moreover, for each element in the output, we sum contractionSize values.
  double mean = contractionSize * lhs.mean * rhs.mean;

  // Variance of a product of independent variables
  double varTerm = (lhs.variance * rhs.variance) +
                   (lhs.variance * rhs.mean * rhs.mean) +
                   (rhs.variance * lhs.mean * lhs.mean);
  return accumulationDist(mean, contractionSize * varTerm);
}

/// Mixture of \p in (with weight \p ratio) and the constant \p padValue (with
/// weight \p padRatio = 1 - ratio), as produced by padding a tensor.
inline Distribution padMixDist(const Distribution &in, double padValue,
                               double ratio, double padRatio) {
  // When no padding elements contribute (e.g. an unpadded slice along an axis
  // when no other axes are padded), return the input distribution unchanged so
  // its [min, max] range is not spuriously widened to include padValue.
  if (padRatio <= 0.0) {
    return in;
  }
  // Symmetrically, if no original elements contribute, the result is a point
  // mass at padValue.
  if (ratio <= 0.0) {
    return pointMassDist(padValue);
  }
  Distribution out;
  out.mean = (ratio * in.mean) + (padRatio * padValue);
  out.variance = (ratio * in.variance) +
                 ratio * (in.mean - out.mean) * (in.mean - out.mean) +
                 padRatio * (padValue - out.mean) * (padValue - out.mean);
  out.min = std::min(in.min, padValue);
  out.max = std::max(in.max, padValue);
  return out;
}

} // namespace mlir::vishap

#endif // VISHAP_INCLUDE_ANALYSIS_DISTRIBUTIONTRANSFER_H
