#include "Analysis/DistributionAnalysis.h"
#include "Analysis/DistributionTransfer.h"
#include "Analysis/TensorDistribution.h"
#include "Support/Distribution.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Diagnostics.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/SwapByteOrder.h"
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <type_traits>
#include <vector>

namespace mlir::vishap {
namespace {
#define DEBUG_TYPE "vishap-analysis"

//----------------------------------------------------------------------//
// Constant matching helpers
//----------------------------------------------------------------------//

/// Look through shape-preserving ops (broadcast, reshape) and converts to find
/// a constant defining op. Returns nullptr if none is found.
Operation *getConstantDefiningOp(Operation *op) {
  while (op && llvm::isa<stablehlo::BroadcastInDimOp, stablehlo::ReshapeOp,
                         stablehlo::ConvertOp>(op)) {
    op = op->getOperand(0).getDefiningOp();
  }

  if (!op || !llvm::isa<stablehlo::ConstantOp, arith::ConstantOp>(op)) {
    return nullptr;
  }
  return op;
}

/// Get value for \p op, assuming it is a constant. Looks through
/// shape-preserving ops (broadcast, reshape) and converts.
FailureOr<Attribute> getConstantValue(Operation *op) {
  Operation *constOp = getConstantDefiningOp(op);
  if (!constOp) {
    return failure();
  }

  if (auto stablehloConst = llvm::dyn_cast<stablehlo::ConstantOp>(constOp)) {
    return stablehloConst.getValue();
  }
  return llvm::cast<arith::ConstantOp>(constOp).getValue();
}

/// Whether \p elementType is tracked in the distribution map.
bool isSupportedTensorElementType(Type elementType) {
  if (elementType.isF32() || elementType.isF64()) {
    return true;
  }
  if (auto intTy = llvm::dyn_cast<IntegerType>(elementType)) {
    return intTy.getWidth() <= 64;
  }
  return false;
}

/// Convert an integer \p val of type \p intTy (width <= 64) to double. Boolean
/// (i1) values are treated as 0/1 rather than sign-extended to -1.
double apIntToDouble(const APInt &val, IntegerType intTy) {
  bool isUnsigned = intTy.isUnsigned() || intTy.getWidth() == 1;
  return isUnsigned ? static_cast<double>(val.getZExtValue())
                    : static_cast<double>(val.getSExtValue());
}

/// Whether \p op produces at least one floating-point ranked tensor result.
bool hasAnyFloatResult(Operation *op) {
  return llvm::any_of(op->getResultTypes(), [](Type type) {
    auto ranked = llvm::dyn_cast<RankedTensorType>(type);
    return ranked && ranked.getElementType().isFloat();
  });
}

/// Try to extract the value of a scalar or splat float/integer constant that
/// defines \p value, looking through shape-preserving ops (broadcast, reshape)
/// and converts.
FailureOr<double> getScalarConstantValue(Value value) {
  auto constantValueOrFailure = getConstantValue(value.getDefiningOp());
  if (failed(constantValueOrFailure)) {
    return failure();
  }

  Attribute valueAttr = *constantValueOrFailure;
  if (auto floatAttr = llvm::dyn_cast<FloatAttr>(valueAttr)) {
    return floatAttr.getValueAsDouble();
  }
  if (auto intAttr = llvm::dyn_cast<IntegerAttr>(valueAttr)) {
    if (auto intTy = llvm::dyn_cast<IntegerType>(intAttr.getType());
        intTy && intTy.getWidth() <= 64) {
      return apIntToDouble(intAttr.getValue(), intTy);
    }
    return failure();
  }

  auto denseAttr = llvm::dyn_cast<DenseElementsAttr>(valueAttr);
  if (!denseAttr || !denseAttr.isSplat()) {
    return failure();
  }

  if (llvm::isa<FloatType>(denseAttr.getElementType())) {
    return denseAttr.getSplatValue<APFloat>().convertToDouble();
  }

  if (auto intTy = llvm::dyn_cast<IntegerType>(denseAttr.getElementType())) {
    if (intTy.getWidth() > 64) {
      return failure();
    }
    return apIntToDouble(denseAttr.getSplatValue<APInt>(), intTy);
  }

  return failure();
}

/// Look through reshape / broadcast_in_dim defining \p value.
Operation *skipReshapeAndBroadcast(Value value) {
  Operation *op = value.getDefiningOp();
  while (op &&
         llvm::isa<stablehlo::BroadcastInDimOp, stablehlo::ReshapeOp>(op)) {
    op = op->getOperand(0).getDefiningOp();
  }
  return op;
}

/// Extract the elements of the dense float constant that defines \p value as
/// doubles, looking through shape-preserving ops (broadcast, reshape) and
/// converts. Note that broadcasts do not preserve element multiplicity: the
/// values of the pre-broadcast constant are returned.
FailureOr<llvm::SmallVector<double>> getConstantTensorValues(Value value) {
  auto valueAttrOrFailure = getConstantValue(value.getDefiningOp());
  if (failed(valueAttrOrFailure)) {
    return failure();
  }

  auto denseAttr = llvm::dyn_cast<DenseElementsAttr>(*valueAttrOrFailure);
  if (!denseAttr) {
    return failure();
  }

  Type elementType = denseAttr.getElementType();
  llvm::SmallVector<double> values;
  if (elementType.isF32()) {
    llvm::append_range(
        values, llvm::map_range(denseAttr.getValues<float>(), [](float v) {
          return static_cast<double>(v);
        }));
  } else if (elementType.isF64()) {
    llvm::append_range(values, denseAttr.getValues<double>());
  } else {
    return failure();
  }
  return values;
}

/// Result of matching a stablehlo.rsqrt over a constant expression:
/// rsqrt(values + epsilon).
struct ConstantRsqrtInfo {
  /// Per-element values of the constant operand (before the epsilon addition).
  llvm::SmallVector<double> values;
  /// Scalar added to the values before the rsqrt (0 if there is no addition).
  /// In a batch normalization this is the numerical-stability constant
  /// (typically ~1e-5) added to the running variance before taking
  /// 1/sqrt(var + eps), so that channels with near-zero variance do not
  /// produce a division by zero / huge scale factor.
  double epsilon;
};

/// Match a stablehlo.rsqrt whose operand is a constant expression: either a
/// plain constant, or add(const, splat_const) as produced by decomposed batch
/// normalizations (rsqrt(running_var + eps)). Fails if any element of
/// values + epsilon is not strictly positive and finite.
FailureOr<ConstantRsqrtInfo> matchConstantRsqrt(stablehlo::RsqrtOp rsqrtOp) {
  Value operand = rsqrtOp.getOperand();

  ConstantRsqrtInfo info;
  auto directOrFailure = getConstantTensorValues(operand);
  if (succeeded(directOrFailure)) {
    info.values = std::move(*directOrFailure);
    info.epsilon = 0.0;
  } else {
    auto addOp =
        llvm::dyn_cast_or_null<stablehlo::AddOp>(operand.getDefiningOp());
    if (!addOp) {
      return failure();
    }

    // One operand is a dense constant, the other a scalar/splat epsilon. Try
    // both orders (the choice does not matter mathematically if both succeed).
    bool matched = false;
    for (auto [vectorVal, scalarVal] :
         {std::make_pair(addOp.getLhs(), addOp.getRhs()),
          std::make_pair(addOp.getRhs(), addOp.getLhs())}) {
      auto epsOrFailure = getScalarConstantValue(scalarVal);
      auto valuesOrFailure = getConstantTensorValues(vectorVal);
      if (failed(epsOrFailure) || failed(valuesOrFailure)) {
        continue;
      }
      info.values = std::move(*valuesOrFailure);
      info.epsilon = *epsOrFailure;
      matched = true;
      break;
    }
    if (!matched) {
      return failure();
    }
  }

  if (info.values.empty() || llvm::any_of(info.values, [&](double v) {
        double sum = v + info.epsilon;
        return !std::isfinite(sum) || sum <= 0.0;
      })) {
    return failure();
  }

  return info;
}

//----------------------------------------------------------------------//
// Transfer function helpers
//----------------------------------------------------------------------//

/// Result of matching the normalization multiply of a decomposed batch
/// normalization.
///
/// The full per-channel vectors are kept (rather than their summary
/// statistics) because the per-tensor transfer function needs channel-wise
/// *pairs* (mean_c, variance_c): the output extrema and the mixture variance
/// E_c[v_c / (v_c + eps)] pair each channel's mean with that same channel's
/// variance, a correspondence that cannot be reconstructed from aggregate
/// statistics of the two tensors.
struct BatchNormNormalizeInfo {
  /// The activation being normalized.
  Value input;
  /// The centered activation, sub(x, bcast(mean_const)).
  Value normalized;
  /// The broadcast scale, bcast(rsqrt(var_const + eps)).
  Value scale;
  /// Per-channel running means stored in the graph.
  llvm::SmallVector<double> means;
  /// Per-channel running variances stored in the graph.
  llvm::SmallVector<double> variances;
  /// Numerical-stability constant (typically ~1e-5) added to the running
  /// variance before the rsqrt, so channels with near-zero variance do not
  /// produce a division by zero / huge scale factor.
  double epsilon;
};

/// Match the normalization multiply of a decomposed batch normalization:
///   mul(sub(x, bcast(mean_const)), bcast(rsqrt(var_const + eps)))
/// in either operand order.
FailureOr<BatchNormNormalizeInfo>
matchBatchNormNormalize(stablehlo::MulOp mulOp) {
  for (auto [subValue, rsqrtValue] :
       {std::make_pair(mulOp.getLhs(), mulOp.getRhs()),
        std::make_pair(mulOp.getRhs(), mulOp.getLhs())}) {
    auto rsqrtOp = llvm::dyn_cast_or_null<stablehlo::RsqrtOp>(
        skipReshapeAndBroadcast(rsqrtValue));
    if (!rsqrtOp) {
      continue;
    }

    auto subOp =
        llvm::dyn_cast_or_null<stablehlo::SubtractOp>(subValue.getDefiningOp());
    if (!subOp) {
      continue;
    }

    auto rsqrtInfoOrFailure = matchConstantRsqrt(rsqrtOp);
    if (failed(rsqrtInfoOrFailure)) {
      continue;
    }

    auto meansOrFailure = getConstantTensorValues(subOp.getRhs());
    if (failed(meansOrFailure) ||
        meansOrFailure->size() != rsqrtInfoOrFailure->values.size()) {
      continue;
    }

    return BatchNormNormalizeInfo{subOp.getLhs(),
                                  subValue,
                                  rsqrtValue,
                                  std::move(*meansOrFailure),
                                  std::move(rsqrtInfoOrFailure->values),
                                  rsqrtInfoOrFailure->epsilon};
  }
  return failure();
}

/// Check if \p divOp corresponds to a softmax/L1-normalize: x /
/// broadcast(sum(x)). Looks through reshape and broadcast on the divisor. On
/// success, returns the number of elements folded into each sum (e.g., the
/// class count for a typical softmax.).
FailureOr<int64_t> matchSoftmax(stablehlo::DivOp divOp) {
  Operation *divisorDef = skipReshapeAndBroadcast(divOp.getRhs());
  auto reduceOp = llvm::dyn_cast_or_null<stablehlo::ReduceOp>(divisorDef);
  if (!reduceOp || reduceOp.getInputs().size() != 1) {
    return failure();
  }

  // Body must be a single add followed by the return terminator.
  auto &bodyOps = reduceOp.getBody().front().getOperations();
  if (bodyOps.size() != 2 || !llvm::isa<stablehlo::AddOp>(bodyOps.front())) {
    return failure();
  }

  if (reduceOp.getInputs().front() != divOp.getLhs()) {
    return failure();
  }

  auto inputShape =
      llvm::cast<ShapedType>(reduceOp.getInputs().front().getType()).getShape();
  int64_t reduceSize = 1;
  for (int64_t dim : reduceOp.getDimensions()) {
    if (inputShape[dim] == ShapedType::kDynamic) {
      return failure();
    }
    reduceSize *= inputShape[dim];
  }
  if (reduceSize <= 0) {
    return failure();
  }
  return reduceSize;
}

/// Match a mean-reduction along a single static axis of size D > 1:
///   div(reshape/bcast(reduce_add(input, dims=[d])), D)
/// or
///   mul(reshape/bcast(reduce_add(input, dims=[d])), 1/D)
/// with optional outer reshape/broadcast ops. Returns {input, d}.
std::optional<std::pair<Value, unsigned>> matchMeanAlongAxis(Value val) {
  Operation *scaleOp = skipReshapeAndBroadcast(val);
  if (!scaleOp) {
    return std::nullopt;
  }

  Value reduceVal;
  double divisor = 0.0;
  if (auto divOp = llvm::dyn_cast<stablehlo::DivOp>(scaleOp)) {
    auto denomOrFailure = getScalarConstantValue(divOp.getRhs());
    if (failed(denomOrFailure) || !std::isfinite(*denomOrFailure) ||
        *denomOrFailure <= 0.0) {
      return std::nullopt;
    }
    reduceVal = divOp.getLhs();
    divisor = *denomOrFailure;
  } else if (auto mulOp = llvm::dyn_cast<stablehlo::MulOp>(scaleOp)) {
    for (auto [vecOperand, scaleOperand] :
         {std::make_pair(mulOp.getLhs(), mulOp.getRhs()),
          std::make_pair(mulOp.getRhs(), mulOp.getLhs())}) {
      auto invOrFailure = getScalarConstantValue(scaleOperand);
      if (succeeded(invOrFailure) && std::isfinite(*invOrFailure) &&
          *invOrFailure > 0.0) {
        reduceVal = vecOperand;
        divisor = 1.0 / *invOrFailure;
        break;
      }
    }
    if (!reduceVal) {
      return std::nullopt;
    }
  } else {
    return std::nullopt;
  }

  auto reduceOp = llvm::dyn_cast_or_null<stablehlo::ReduceOp>(
      skipReshapeAndBroadcast(reduceVal));
  if (!reduceOp || reduceOp.getInputs().size() != 1 ||
      reduceOp.getDimensions().size() != 1) {
    return std::nullopt;
  }

  auto &bodyOps = reduceOp.getBody().front().getOperations();
  if (bodyOps.size() != 2 || !llvm::isa<stablehlo::AddOp>(bodyOps.front())) {
    return std::nullopt;
  }

  auto initConst = getScalarConstantValue(reduceOp.getInitValues().front());
  if (failed(initConst) || *initConst != 0.0) {
    return std::nullopt;
  }

  Value input = reduceOp.getInputs().front();
  auto inputShape = llvm::cast<ShapedType>(input.getType()).getShape();
  int64_t dim = reduceOp.getDimensions().front();
  if (dim < 0 || dim >= static_cast<int64_t>(inputShape.size()) ||
      inputShape[dim] == ShapedType::kDynamic || inputShape[dim] <= 1) {
    return std::nullopt;
  }

  double expectedD = static_cast<double>(inputShape[dim]);
  if (std::abs(divisor - expectedD) > 1e-3 * expectedD) {
    return std::nullopt;
  }
  return std::make_pair(input, static_cast<unsigned>(dim));
}

/// Whether \p sqVal computes elementwise target^2 via mul(u, u) or pow(u, 2).
bool isSquareOfValue(Value sqVal, Value target) {
  if (auto mulOp =
          llvm::dyn_cast_or_null<stablehlo::MulOp>(sqVal.getDefiningOp())) {
    return mulOp.getLhs() == target && mulOp.getRhs() == target;
  }
  if (auto powOp =
          llvm::dyn_cast_or_null<stablehlo::PowOp>(sqVal.getDefiningOp())) {
    if (powOp.getLhs() != target) {
      return false;
    }
    auto expConst = getScalarConstantValue(powOp.getRhs());
    return succeeded(expConst) && *expConst == 2.0;
  }
  return false;
}

struct LayerNormNormalizeInfo {
  /// Centered activation u = sub(x, bcast(mean(x))).
  Value centered;
  /// Variance estimate var = mean(u^2) (prior to adding epsilon).
  Value variance;
  /// Stability constant (> 0) added to variance before sqrt / rsqrt.
  double epsilon;
  /// Normalized axis of `centered`.
  unsigned normAxis;
  /// Static extent D (> 1) along `normAxis`.
  int64_t normDimSize;
};

FailureOr<LayerNormNormalizeInfo> matchLayerNormCore(Value centeredVal,
                                                     Value varPlusEpsVal) {
  auto subOp = llvm::dyn_cast_or_null<stablehlo::SubtractOp>(
      centeredVal.getDefiningOp());
  if (!subOp) {
    return failure();
  }

  auto meanMatch = matchMeanAlongAxis(subOp.getRhs());
  if (!meanMatch || meanMatch->first != subOp.getLhs()) {
    return failure();
  }
  unsigned normAxis = meanMatch->second;

  auto addOp = llvm::dyn_cast_or_null<stablehlo::AddOp>(
      skipReshapeAndBroadcast(varPlusEpsVal));
  if (!addOp) {
    return failure();
  }

  for (auto [varTerm, epsTerm] :
       {std::make_pair(addOp.getLhs(), addOp.getRhs()),
        std::make_pair(addOp.getRhs(), addOp.getLhs())}) {
    auto epsOrFailure = getScalarConstantValue(epsTerm);
    if (failed(epsOrFailure) || !std::isfinite(*epsOrFailure) ||
        *epsOrFailure <= 0.0) {
      continue;
    }
    auto varMatch = matchMeanAlongAxis(varTerm);
    if (!varMatch || varMatch->second != normAxis ||
        !isSquareOfValue(varMatch->first, centeredVal)) {
      continue;
    }
    auto shape = llvm::cast<ShapedType>(centeredVal.getType()).getShape();
    return LayerNormNormalizeInfo{centeredVal, varTerm, *epsOrFailure, normAxis,
                                  shape[normAxis]};
  }
  return failure();
}

/// Match decomposed LayerNorm ending in divide(u, bcast(sqrt(var + eps))).
FailureOr<LayerNormNormalizeInfo>
matchLayerNormNormalize(stablehlo::DivOp divOp) {
  auto sqrtOp = llvm::dyn_cast_or_null<stablehlo::SqrtOp>(
      skipReshapeAndBroadcast(divOp.getRhs()));
  if (!sqrtOp) {
    return failure();
  }
  return matchLayerNormCore(divOp.getLhs(), sqrtOp.getOperand());
}

/// Match decomposed LayerNorm ending in mul(u, bcast(rsqrt(var + eps))).
FailureOr<LayerNormNormalizeInfo>
matchLayerNormNormalize(stablehlo::MulOp mulOp) {
  for (auto [centeredVal, scaleVal] :
       {std::make_pair(mulOp.getLhs(), mulOp.getRhs()),
        std::make_pair(mulOp.getRhs(), mulOp.getLhs())}) {
    if (auto rsqrtOp = llvm::dyn_cast_or_null<stablehlo::RsqrtOp>(
            skipReshapeAndBroadcast(scaleVal))) {
      auto matched = matchLayerNormCore(centeredVal, rsqrtOp.getOperand());
      if (succeeded(matched)) {
        return matched;
      }
    }
  }
  return failure();
}

/// Whether \p actual matches \p expected within relative tolerance \p relTol.
bool approxEqualScalar(double actual, double expected, double relTol = 1e-4) {
  if (!std::isfinite(actual)) {
    return false;
  }
  double scale = std::max(1.0e-30, std::abs(expected));
  return std::abs(actual - expected) <= relTol * scale;
}

/// Match a Horner polynomial evaluation over \p x with coefficients \p coeffs
/// (`(((c_0 * x + c_1) * x + c_2) ... * x + c_{n-1})`), allowing commutative
/// operand orders on `stablehlo.add` and `stablehlo.multiply`.
bool matchHornerPolynomial(Value val, Value x, llvm::ArrayRef<double> coeffs,
                           double relTol = 1e-4) {
  if (coeffs.empty()) {
    return false;
  }
  for (size_t i = coeffs.size() - 1; i > 0; --i) {
    auto addOp = llvm::dyn_cast_or_null<stablehlo::AddOp>(val.getDefiningOp());
    if (!addOp) {
      return false;
    }
    Value nextVal;
    for (auto [prodCand, constCand] :
         {std::make_pair(addOp.getLhs(), addOp.getRhs()),
          std::make_pair(addOp.getRhs(), addOp.getLhs())}) {
      auto c = getScalarConstantValue(constCand);
      if (failed(c) || !approxEqualScalar(*c, coeffs[i], relTol)) {
        continue;
      }
      auto mulOp =
          llvm::dyn_cast_or_null<stablehlo::MulOp>(prodCand.getDefiningOp());
      if (!mulOp) {
        continue;
      }
      if (mulOp.getRhs() == x) {
        nextVal = mulOp.getLhs();
        break;
      }
      if (mulOp.getLhs() == x) {
        nextVal = mulOp.getRhs();
        break;
      }
    }
    if (!nextVal) {
      return false;
    }
    val = nextVal;
  }

  auto c0 = getScalarConstantValue(val);
  return succeeded(c0) && approxEqualScalar(*c0, coeffs[0], relTol);
}

/// Match StableHLO's `materializeErfApproximationF32(z)` rational Pade
/// decomposition of `chlo.erf(z)`, rooted at the outer `clamp(-1, ..., 1)`.
/// Returns the un-clamped input `z` on success.
std::optional<Value> matchDecomposedErf(stablehlo::ClampOp outerClamp) {
  static constexpr double kErfAlphaF32[] = {
      -2.72614225801306e-10, 2.77068142495902e-08,  -2.10102402082508e-06,
      -5.69250639462346e-05, -7.34990630326855e-04, -2.95459980854025e-03,
      -1.60960333262415e-02,
  };
  static constexpr double kErfBetaF32[] = {
      -1.45660718464996e-05, -2.13374055278905e-04, -1.68282697438203e-03,
      -7.37332916720468e-03, -1.42647390514189e-02,
  };

  auto loOuter = getScalarConstantValue(outerClamp.getMin());
  auto hiOuter = getScalarConstantValue(outerClamp.getMax());
  if (failed(loOuter) || failed(hiOuter) ||
      !approxEqualScalar(*loOuter, -1.0, 1e-5) ||
      !approxEqualScalar(*hiOuter, 1.0, 1e-5)) {
    return std::nullopt;
  }

  auto divOp = llvm::dyn_cast_or_null<stablehlo::DivOp>(
      outerClamp.getOperand().getDefiningOp());
  if (!divOp) {
    return std::nullopt;
  }

  auto numMul =
      llvm::dyn_cast_or_null<stablehlo::MulOp>(divOp.getLhs().getDefiningOp());
  auto betaAdd =
      llvm::dyn_cast_or_null<stablehlo::AddOp>(divOp.getRhs().getDefiningOp());
  if (!numMul || !betaAdd) {
    return std::nullopt;
  }

  for (auto [clampedZVal, alphaPolyVal] :
       {std::make_pair(numMul.getLhs(), numMul.getRhs()),
        std::make_pair(numMul.getRhs(), numMul.getLhs())}) {
    auto innerClamp = llvm::dyn_cast_or_null<stablehlo::ClampOp>(
        clampedZVal.getDefiningOp());
    if (!innerClamp) {
      continue;
    }
    auto loInner = getScalarConstantValue(innerClamp.getMin());
    auto hiInner = getScalarConstantValue(innerClamp.getMax());
    if (failed(loInner) || failed(hiInner) ||
        !approxEqualScalar(*loInner, -4.0, 1e-5) ||
        !approxEqualScalar(*hiInner, 4.0, 1e-5)) {
      continue;
    }

    // Locate zSq = clampedZ * clampedZ from the outermost multiply of betaPoly.
    Value zSq;
    for (Value betaOperand : {betaAdd.getLhs(), betaAdd.getRhs()}) {
      auto betaMul =
          llvm::dyn_cast_or_null<stablehlo::MulOp>(betaOperand.getDefiningOp());
      if (!betaMul) {
        continue;
      }
      for (Value cand : {betaMul.getLhs(), betaMul.getRhs()}) {
        if (isSquareOfValue(cand, clampedZVal)) {
          zSq = cand;
          break;
        }
      }
      if (zSq) {
        break;
      }
    }
    if (!zSq) {
      continue;
    }

    if (matchHornerPolynomial(alphaPolyVal, zSq, kErfAlphaF32) &&
        matchHornerPolynomial(divOp.getRhs(), zSq, kErfBetaF32)) {
      return innerClamp.getOperand();
    }
  }
  return std::nullopt;
}

/// Decompose \p val as `(base, scale)` pairs: always `(val, 1.0)`, plus
/// `(u, c)` when `val = mul(u, c)` or `(u, 1/c)` when `val = div(u, c)` for a
/// finite nonzero scalar/splat constant `c`.
llvm::SmallVector<std::pair<Value, double>, 2> extractScaledCandidates(Value val) {
  llvm::SmallVector<std::pair<Value, double>, 2> out;
  out.emplace_back(val, 1.0);
  if (auto mulOp = llvm::dyn_cast_or_null<stablehlo::MulOp>(val.getDefiningOp())) {
    for (auto [vecVal, constVal] :
         {std::make_pair(mulOp.getLhs(), mulOp.getRhs()),
          std::make_pair(mulOp.getRhs(), mulOp.getLhs())}) {
      auto c = getScalarConstantValue(constVal);
      if (succeeded(c) && std::isfinite(*c) && *c != 0.0) {
        out.emplace_back(vecVal, *c);
      }
    }
  } else if (auto divOp =
                 llvm::dyn_cast_or_null<stablehlo::DivOp>(val.getDefiningOp())) {
    auto c = getScalarConstantValue(divOp.getRhs());
    if (succeeded(c) && std::isfinite(*c) && *c != 0.0) {
      out.emplace_back(divOp.getLhs(), 1.0 / *c);
    }
  }
  return out;
}

/// Match `beta * (1 + erf(z))` in `add(erf, 1)`, `mul(add(erf, 1), beta)`, or
/// `add(mul(erf, beta), beta)`. Returns `{z, beta}`.
std::optional<std::pair<Value, double>> matchErfGate(Value val) {
  auto matchUnitGate = [](Value v) -> std::optional<Value> {
    auto addOp = llvm::dyn_cast_or_null<stablehlo::AddOp>(v.getDefiningOp());
    if (!addOp) {
      return std::nullopt;
    }
    for (auto [erfCand, oneCand] :
         {std::make_pair(addOp.getLhs(), addOp.getRhs()),
          std::make_pair(addOp.getRhs(), addOp.getLhs())}) {
      auto c = getScalarConstantValue(oneCand);
      if (failed(c) || !approxEqualScalar(*c, 1.0, 1e-4)) {
        continue;
      }
      if (auto clampOp =
              llvm::dyn_cast_or_null<stablehlo::ClampOp>(erfCand.getDefiningOp())) {
        if (auto z = matchDecomposedErf(clampOp)) {
          return z;
        }
      }
    }
    return std::nullopt;
  };

  if (auto z = matchUnitGate(val)) {
    return std::make_pair(*z, 1.0);
  }

  if (auto mulOp = llvm::dyn_cast_or_null<stablehlo::MulOp>(val.getDefiningOp())) {
    for (auto [gateCand, scaleCand] :
         {std::make_pair(mulOp.getLhs(), mulOp.getRhs()),
          std::make_pair(mulOp.getRhs(), mulOp.getLhs())}) {
      auto beta = getScalarConstantValue(scaleCand);
      if (failed(beta) || !std::isfinite(*beta) || *beta == 0.0) {
        continue;
      }
      if (auto z = matchUnitGate(gateCand)) {
        return std::make_pair(*z, *beta);
      }
    }
  }

  if (auto addOp = llvm::dyn_cast_or_null<stablehlo::AddOp>(val.getDefiningOp())) {
    for (auto [scaledErfCand, biasCand] :
         {std::make_pair(addOp.getLhs(), addOp.getRhs()),
          std::make_pair(addOp.getRhs(), addOp.getLhs())}) {
      auto beta = getScalarConstantValue(biasCand);
      if (failed(beta) || !std::isfinite(*beta) || *beta == 0.0) {
        continue;
      }
      auto mulOp = llvm::dyn_cast_or_null<stablehlo::MulOp>(
          scaledErfCand.getDefiningOp());
      if (!mulOp) {
        continue;
      }
      for (auto [erfCand, scaleCand] :
           {std::make_pair(mulOp.getLhs(), mulOp.getRhs()),
            std::make_pair(mulOp.getRhs(), mulOp.getLhs())}) {
        auto s = getScalarConstantValue(scaleCand);
        if (failed(s) || !approxEqualScalar(*s, *beta, 1e-4)) {
          continue;
        }
        if (auto clampOp = llvm::dyn_cast_or_null<stablehlo::ClampOp>(
                erfCand.getDefiningOp())) {
          if (auto z = matchDecomposedErf(clampOp)) {
            return std::make_pair(*z, *beta);
          }
        }
      }
    }
  }

  return std::nullopt;
}

/// Match `(alpha * x) * (beta * (1 + erf(x / sqrt(2))))`, which computes
/// `(2 * alpha * beta) * GELU(x)`. Returns `{x, 2 * alpha * beta}`.
std::optional<std::pair<Value, double>>
matchScaledGeluMul(stablehlo::MulOp mulOp) {
  constexpr double kInvSqrt2 = 0.70710678118654752440;
  for (auto [linearSide, gateSide] :
       {std::make_pair(mulOp.getLhs(), mulOp.getRhs()),
        std::make_pair(mulOp.getRhs(), mulOp.getLhs())}) {
    auto gate = matchErfGate(gateSide);
    if (!gate) {
      continue;
    }
    auto [zVal, beta] = *gate;
    auto zCandidates = extractScaledCandidates(zVal);
    for (auto [xCand, alpha] : extractScaledCandidates(linearSide)) {
      for (auto [zBase, zScale] : zCandidates) {
        if (zBase == xCand && approxEqualScalar(zScale, kInvSqrt2, 1e-4)) {
          return std::make_pair(xCand, 2.0 * alpha * beta);
        }
      }
    }
  }
  return std::nullopt;
}

/// Match `(alpha * x) * (beta * logistic(gamma * x))`, which computes
/// `(alpha * beta / gamma) * SiLU(z)` with `z = gamma * x`. Returns
/// `{z, alpha * beta / gamma}`.
std::optional<std::pair<Value, double>>
matchScaledSiluMul(stablehlo::MulOp mulOp) {
  for (auto [linearSide, gateSide] :
       {std::make_pair(mulOp.getLhs(), mulOp.getRhs()),
        std::make_pair(mulOp.getRhs(), mulOp.getLhs())}) {
    for (auto [gateBase, beta] : extractScaledCandidates(gateSide)) {
      auto logisticOp = llvm::dyn_cast_or_null<stablehlo::LogisticOp>(
          gateBase.getDefiningOp());
      if (!logisticOp) {
        continue;
      }
      Value zVal = logisticOp.getOperand();
      auto zCandidates = extractScaledCandidates(zVal);
      for (auto [xCand, alpha] : extractScaledCandidates(linearSide)) {
        for (auto [zBase, gamma] : zCandidates) {
          if (zBase == xCand) {
            double scale = (alpha * beta) / gamma;
            if (std::isfinite(scale)) {
              return std::make_pair(zVal, scale);
            }
          }
        }
      }
    }
  }
  return std::nullopt;
}

//----------------------------------------------------------------------//
// Constant distributions
//----------------------------------------------------------------------//

Distribution splatScalarDistribution(double val) {
  if (std::isfinite(val)) {
    return pointMassDist(val);
  }
  constexpr double nan = std::numeric_limits<double>::quiet_NaN();
  return {.min = std::numeric_limits<double>::infinity(),
          .max = -std::numeric_limits<double>::infinity(),
          .mean = nan,
          .variance = nan};
}

/// Compute the distribution of a constant tensor of type \p type whose
/// elements are given by \p range (iterable twice), including per-axis slice
/// distributions when \p perAxis is set and the constant is not a splat.
template <typename FloatT, typename R>
TensorDistribution
computeConstantTensorDistribution(R range, RankedTensorType type, bool perAxis,
                                  bool isSplat) {
  if (!perAxis || isSplat || !type.hasStaticShape()) {
    Distribution summary = computeFloatRangeDistribution<FloatT, R>(range);
    return TensorDistribution::getUniform(summary, type);
  }

  std::vector<int64_t> shape(type.getShape().begin(), type.getShape().end());
  auto dists =
      computeFloatRangeAndPerAxisDistributions<FloatT, R>(range, shape);
  TensorDistribution result =
      TensorDistribution::getUniform(dists.summary, type);
  for (auto [axis, slices] : llvm::enumerate(dists.axes)) {
    result.axes[axis].slices.assign(slices.begin(), slices.end());
  }
  return result;
}

/// Fast-path constant distribution computation for native float/double
/// DenseElementsAttr: O(1) for splat constants and zero-APFloat raw pointer
/// reduction (with SIMD + OpenMP when perAxis is false) on little-endian hosts.
template <typename FloatT>
TensorDistribution computeDenseFloatConstantDistribution(
    DenseElementsAttr denseAttr, RankedTensorType tensorType, bool perAxis) {
  static_assert(std::is_same_v<FloatT, float> || std::is_same_v<FloatT, double>,
                "FloatT must be float or double");

  if (denseAttr.isSplat() && tensorType.hasStaticShape() &&
      tensorType.getNumElements() > 0) {
    double val = static_cast<double>(denseAttr.getSplatValue<FloatT>());
    return TensorDistribution::getUniform(splatScalarDistribution(val),
                                          tensorType);
  }

  if (llvm::sys::IsLittleEndianHost && !denseAttr.isSplat() &&
      tensorType.hasStaticShape()) {
    size_t numElements = static_cast<size_t>(tensorType.getNumElements());
    llvm::ArrayRef<char> rawData = denseAttr.getRawData();
    if (rawData.size() == numElements * sizeof(FloatT) &&
        reinterpret_cast<uintptr_t>(rawData.data()) % alignof(FloatT) == 0) {
      const auto *ptr = reinterpret_cast<const FloatT *>(rawData.data());
      if (!perAxis && numElements >= 256) {
        Distribution summary =
            computeContiguousFloatDistribution<FloatT>(ptr, numElements);
        return TensorDistribution::getUniform(summary, tensorType);
      }
      llvm::ArrayRef<FloatT> rawValues(ptr, numElements);
      return computeConstantTensorDistribution<FloatT, llvm::ArrayRef<FloatT>>(
          rawValues, tensorType, perAxis, /*isSplat=*/false);
    }
  }

  auto values = denseAttr.getValues<FloatT>();
  return computeConstantTensorDistribution<FloatT, decltype(values)>(
      values, tensorType, perAxis, denseAttr.isSplat());
}

/// Compute the empirical distribution (and per-axis slice distributions) of a
/// constant integer tensor (width <= 64).
TensorDistribution computeDenseIntConstantDistribution(
    DenseElementsAttr denseAttr, RankedTensorType tensorType, IntegerType intTy,
    bool perAxis) {
  if (denseAttr.isSplat() && tensorType.hasStaticShape() &&
      tensorType.getNumElements() > 0) {
    double val = apIntToDouble(denseAttr.getSplatValue<APInt>(), intTy);
    return TensorDistribution::getUniform(splatScalarDistribution(val),
                                          tensorType);
  }
  auto mapped = llvm::map_range(denseAttr.getValues<APInt>(),
                                [=](const APInt &val) -> double {
                                  return apIntToDouble(val, intTy);
                                });
  return computeConstantTensorDistribution<double, decltype(mapped)>(
      mapped, tensorType, perAxis, denseAttr.isSplat());
}

/// Convert a constant \p denseAttr to target float type \p targetType and
/// compute its empirical distribution. Only types with native C++ casts are
/// supported.
template <typename FloatT>
FailureOr<TensorDistribution> computeConvertedConstantDistribution(
    DenseElementsAttr denseAttr, RankedTensorType resultType, bool perAxis) {
  static_assert(std::is_same_v<FloatT, float> || std::is_same_v<FloatT, double>,
                "FloatT must be float or double");

  Type srcType = denseAttr.getElementType();
  assert(srcType != resultType.getElementType() &&
         "Source and destination types must be different for conversion.");
  bool isSplat = denseAttr.isSplat();
  bool nonEmptySplat =
      isSplat && resultType.hasStaticShape() && resultType.getNumElements() > 0;

  // f32 <-> f64
  if (srcType.isF32()) {
    if (nonEmptySplat) {
      double val = static_cast<FloatT>(denseAttr.getSplatValue<float>());
      return TensorDistribution::getUniform(splatScalarDistribution(val),
                                            resultType);
    }
    auto mapped = llvm::map_range(denseAttr.getValues<float>(), [](float v) {
      return static_cast<FloatT>(v);
    });
    return computeConstantTensorDistribution<FloatT, decltype(mapped)>(
        mapped, resultType, perAxis, isSplat);
  }
  if (srcType.isF64()) {
    if (nonEmptySplat) {
      double val = static_cast<FloatT>(denseAttr.getSplatValue<double>());
      return TensorDistribution::getUniform(splatScalarDistribution(val),
                                            resultType);
    }
    auto mapped = llvm::map_range(denseAttr.getValues<double>(), [](double v) {
      return static_cast<FloatT>(v);
    });
    return computeConstantTensorDistribution<FloatT, decltype(mapped)>(
        mapped, resultType, perAxis, isSplat);
  }

  // integer -> float (bitwidth <= 64)
  if (auto intTy = llvm::dyn_cast<IntegerType>(srcType)) {
    if (intTy.getWidth() <= 64) {
      // Signless/signed (width > 1) -> signed convert; unsigned or i1 -> 0/1..
      bool isUnsigned = intTy.isUnsigned() || intTy.getWidth() == 1;
      if (nonEmptySplat) {
        APInt val = denseAttr.getSplatValue<APInt>();
        double converted = isUnsigned ? static_cast<FloatT>(val.getZExtValue())
                                      : static_cast<FloatT>(val.getSExtValue());
        return TensorDistribution::getUniform(
            splatScalarDistribution(converted), resultType);
      }
      auto mapped = llvm::map_range(
          denseAttr.getValues<APInt>(), [=](const APInt &val) -> FloatT {
            return isUnsigned ? static_cast<FloatT>(val.getZExtValue())
                              : static_cast<FloatT>(val.getSExtValue());
          });
      return computeConstantTensorDistribution<FloatT, decltype(mapped)>(
          mapped, resultType, perAxis, isSplat);
    }

    // Treat wide integers as unsupported
    return failure();
  }

  // Treat other float types (e.g., f16) as unsupported
  return failure();
}

/// Convert \p arrayAttr to a Distribution struct. Emit an error and return
/// failure if the attribute is not well-formed.
inline FailureOr<Distribution> arrayAttrToDistribution(Location loc,
                                                       Attribute attr) {
  auto arrayAttr = llvm::dyn_cast<ArrayAttr>(attr);
  if (!arrayAttr) {
    return mlir::emitError(loc) << "Invalid attribute. Expected ArrayAttr";
  }

  if (arrayAttr.size() != 4) {
    mlir::emitError(loc)
        << "Expected array attribute of size 4 for distribution info, got "
        << arrayAttr.size();
    return failure();
  }

  if (llvm::any_of(arrayAttr,
                   [](auto attr) { return !llvm::isa<FloatAttr>(attr); })) {
    return mlir::emitError(loc) << "Expected float type for all values in "
                                   "distribution attribute";
  }

  return Distribution{
      .min = llvm::cast<FloatAttr>(arrayAttr[0]).getValueAsDouble(),
      .max = llvm::cast<FloatAttr>(arrayAttr[1]).getValueAsDouble(),
      .mean = llvm::cast<FloatAttr>(arrayAttr[2]).getValueAsDouble(),
      .variance = llvm::cast<FloatAttr>(arrayAttr[3]).getValueAsDouble(),
  };
}

//----------------------------------------------------------------------//
// Per-axis lifting helpers
//----------------------------------------------------------------------//

/// Shape of \p type if it is a ranked tensor with static shape.
std::optional<llvm::ArrayRef<int64_t>> getStaticShape(Type type) {
  auto rankedType = llvm::dyn_cast<RankedTensorType>(type);
  if (!rankedType || !rankedType.hasStaticShape()) {
    return std::nullopt;
  }
  return rankedType.getShape();
}

/// Apply the binary scalar transfer function \p f to the summaries and to
/// every pair of corresponding slices of \p lhs and \p rhs (which must have
/// the same shape, as StableHLO elementwise ops have no implicit broadcast).
/// Returns failure if \p f fails on the summaries. If it fails on a slice, the
/// corresponding axis is left uniform. The result is not finalized.
template <typename Fn>
FailureOr<TensorDistribution> zipSlices(const TensorDistribution &lhs,
                                        const TensorDistribution &rhs, Fn f) {
  std::optional<Distribution> summary = f(lhs.summary, rhs.summary);
  if (!summary) {
    return failure();
  }

  TensorDistribution out;
  out.summary = *summary;
  size_t rank = std::min(lhs.axes.size(), rhs.axes.size());
  out.axes.resize(rank);
  for (unsigned axis = 0; axis < rank; ++axis) {
    if (lhs.isUniform(axis) && rhs.isUniform(axis)) {
      continue;
    }
    if (!lhs.isUniform(axis) && !rhs.isUniform(axis) &&
        lhs.numSlices(axis) != rhs.numSlices(axis)) {
      continue;
    }
    int64_t n = std::max(lhs.numSlices(axis), rhs.numSlices(axis));
    llvm::SmallVector<Distribution> slices;
    slices.reserve(n);
    bool ok = true;
    for (int64_t i = 0; i < n && ok; ++i) {
      std::optional<Distribution> d =
          f(lhs.getSliceDist(axis, i), rhs.getSliceDist(axis, i));
      if (!d) {
        ok = false;
        break;
      }
      slices.push_back(*d);
    }
    if (ok) {
      out.axes[axis].slices = std::move(slices);
    }
  }
  return out;
}

/// Unary counterpart of \ref zipSlices.
template <typename Fn>
FailureOr<TensorDistribution> mapSlices(const TensorDistribution &in, Fn f) {
  std::optional<Distribution> summary = f(in.summary);
  if (!summary) {
    return failure();
  }

  TensorDistribution out;
  out.summary = *summary;
  out.axes.resize(in.axes.size());
  for (unsigned axis = 0; axis < in.axes.size(); ++axis) {
    if (in.isUniform(axis)) {
      continue;
    }
    llvm::SmallVector<Distribution> slices;
    slices.reserve(in.numSlices(axis));
    bool ok = true;
    for (const Distribution &slice : in.axes[axis].slices) {
      std::optional<Distribution> d = f(slice);
      if (!d) {
        ok = false;
        break;
      }
      slices.push_back(*d);
    }
    if (ok) {
      out.axes[axis].slices = std::move(slices);
    }
  }
  return out;
}

/// Sum of \p count products of \p x with the slices of \p y along one of the
/// contracting axes \p yContractAxes. Uses the most informative non-uniform
/// contracting axis of \p y; if there is none, falls back to the per-tensor
/// contraction transfer.
Distribution contractionOverAxis(const Distribution &x,
                                 const TensorDistribution &y,
                                 llvm::ArrayRef<int64_t> yContractAxes,
                                 int64_t contractionSize) {
  std::optional<unsigned> best;
  double bestScore = -1.0;
  for (int64_t axis : yContractAxes) {
    if (y.isUniform(axis)) {
      continue;
    }
    double score = y.betweenSliceVariance(axis);
    if (!best || score > bestScore) {
      best = axis;
      bestScore = score;
    }
  }
  if (!best) {
    return contractionDist(contractionSize, x, y.summary);
  }

  int64_t n = y.numSlices(*best);
  double multiplicity = static_cast<double>(contractionSize) / n;
  double mean = 0.0;
  double variance = 0.0;
  for (const Distribution &slice : y.axes[*best].slices) {
    Distribution product = mulDist(x, slice);
    mean += product.mean;
    variance += product.variance;
  }
  return accumulationDist(mean * multiplicity, variance * multiplicity);
}

/// Per-tensor result of a contraction of \p lhs and \p rhs over the paired
/// contracting axes, exploiting per-slice information along the most
/// informative pair. Returns nullopt if no contracting axis carries per-slice
/// information (the caller should use \ref contractionDist on the summaries).
std::optional<Distribution>
pairedContraction(const TensorDistribution &lhs, const TensorDistribution &rhs,
                  llvm::ArrayRef<int64_t> lhsContractAxes,
                  llvm::ArrayRef<int64_t> rhsContractAxes,
                  int64_t contractionSize) {
  assert(lhsContractAxes.size() == rhsContractAxes.size() &&
         "Number of contracted axes must be the same for both sides.");

  std::optional<size_t> best;
  double bestScore = -1.0;
  for (size_t k = 0; k < lhsContractAxes.size(); ++k) {
    int64_t la = lhsContractAxes[k];
    int64_t ra = rhsContractAxes[k];
    if (lhs.isUniform(la) && rhs.isUniform(ra)) {
      continue;
    }
    if (!lhs.isUniform(la) && !rhs.isUniform(ra) &&
        lhs.numSlices(la) != rhs.numSlices(ra)) {
      continue;
    }
    double score =
        std::max(lhs.betweenSliceVariance(la), rhs.betweenSliceVariance(ra));
    if (!best || score > bestScore) {
      best = k;
      bestScore = score;
    }
  }
  if (!best) {
    return std::nullopt;
  }

  int64_t la = lhsContractAxes[*best];
  int64_t ra = rhsContractAxes[*best];
  int64_t n = std::max(lhs.numSlices(la), rhs.numSlices(ra));
  double multiplicity = static_cast<double>(contractionSize) / n;
  double mean = 0.0;
  double variance = 0.0;
  for (int64_t j = 0; j < n; ++j) {
    Distribution product =
        mulDist(lhs.getSliceDist(la, j), rhs.getSliceDist(ra, j));
    mean += product.mean;
    variance += product.variance;
  }
  return accumulationDist(mean * multiplicity, variance * multiplicity);
}

/// Translate \p dist by \p shift.
Distribution shiftDist(Distribution dist, double shift) {
  dist.min += shift;
  dist.max += shift;
  dist.mean += shift;
  return dist;
}

/// One group of a reshape: the source axes in `srcDims` are reshaped into the
/// target axes in `dstDims` (same number of elements on both sides).
struct ReshapeGroup {
  llvm::SmallVector<unsigned> srcDims;
  llvm::SmallVector<unsigned> dstDims;
};

/// Decompose a reshape from \p src to \p dst into groups of consecutive axes
/// whose sizes multiply to the same value (greedy). Leading/trailing size-1
/// axes that do not fit a group are left out (they are always uniform).
std::optional<llvm::SmallVector<ReshapeGroup>>
computeReshapeGroups(llvm::ArrayRef<int64_t> src, llvm::ArrayRef<int64_t> dst) {
  if (llvm::any_of(src, [](int64_t d) { return d <= 0; }) ||
      llvm::any_of(dst, [](int64_t d) { return d <= 0; })) {
    return std::nullopt;
  }

  llvm::SmallVector<ReshapeGroup> groups;
  size_t i = 0, j = 0;
  while (i < src.size() && j < dst.size()) {
    ReshapeGroup group;
    int64_t srcProd = src[i];
    int64_t dstProd = dst[j];
    group.srcDims.push_back(i++);
    group.dstDims.push_back(j++);
    while (srcProd != dstProd) {
      if (srcProd < dstProd) {
        if (i >= src.size()) {
          return std::nullopt;
        }
        srcProd *= src[i];
        group.srcDims.push_back(i++);
      } else {
        if (j >= dst.size()) {
          return std::nullopt;
        }
        dstProd *= dst[j];
        group.dstDims.push_back(j++);
      }
    }
    groups.push_back(std::move(group));
  }
  for (; i < src.size(); ++i) {
    if (src[i] != 1) {
      return std::nullopt;
    }
  }
  for (; j < dst.size(); ++j) {
    if (dst[j] != 1) {
      return std::nullopt;
    }
  }
  return groups;
}

/// Type of reduction for a reduce / reduce_window op.
enum class ReductionKind { Sum, Max };

/// Heuristic to identify the reduction computed by a reduce / reduce_window \p
/// body, which must consist of a single Add or Max followed by the return
/// terminator.
FailureOr<ReductionKind> getReductionKind(Operation *op, Region &body,
                                          bool emitDiagnostics = true) {
  auto &bodyOps = body.front().getOperations();
  if (bodyOps.size() != 2) {
    if (emitDiagnostics) {
      return op->emitError() << "Unsupported reduction body in "
                             << op->getName();
    }
    return failure();
  }

  auto &reductionOp = bodyOps.front();
  if (llvm::isa<stablehlo::AddOp>(reductionOp)) {
    return ReductionKind::Sum;
  }
  if (llvm::isa<stablehlo::MaxOp>(reductionOp)) {
    return ReductionKind::Max;
  }
  if (emitDiagnostics) {
    return op->emitError() << "Unsupported reduction in " << op->getName()
                           << ": " << reductionOp.getName();
  }
  return failure();
}

/// Reduction of \p reduceSize copies of \p in.
Distribution reduceDist(ReductionKind kind, int64_t reduceSize,
                        const Distribution &in) {
  switch (kind) {
  case ReductionKind::Sum:
    return sumOfIidDist(reduceSize, in);
  case ReductionKind::Max:
    return maxOfIidDist(in);
  }
  llvm_unreachable("Unknown reduction kind");
}

/// Reduction over the slices of a non-uniform reduced axis (one element drawn
/// from each slice), repeated \p multiplicity times for the other reduced
/// axes.
Distribution reduceOverSlices(ReductionKind kind,
                              llvm::ArrayRef<Distribution> slices,
                              int64_t multiplicity) {
  switch (kind) {
  case ReductionKind::Sum: {
    Distribution total = slices.front();
    for (const Distribution &slice : slices.drop_front()) {
      total = addDist(total, slice);
    }
    return sumOfIidDist(multiplicity, total);
  }
  case ReductionKind::Max: {
    const Distribution *argmax = &slices.front();
    double min = slices.front().min;
    double max = slices.front().max;
    for (const Distribution &slice : slices) {
      min = std::max(min, slice.min);
      max = std::max(max, slice.max);
      if (slice.mean > argmax->mean) {
        argmax = &slice;
      }
    }
    Distribution result = maxOfIidDist(*argmax);
    result.min = min;
    result.max = max;
    return result;
  }
  }
  llvm_unreachable("Unknown reduction kind");
}
} // namespace

/// Convert \p distribution to an array attribute that can be attached to an
/// operation.
std::array<Attribute, 4>
distributionToArrayAttr(Builder &builder, const Distribution &distribution) {
  return {builder.getF64FloatAttr(distribution.min),
          builder.getF64FloatAttr(distribution.max),
          builder.getF64FloatAttr(distribution.mean),
          builder.getF64FloatAttr(distribution.variance)};
}

//----------------------------------------------------------------------//
// DistributionAnalysis
//----------------------------------------------------------------------//

void DistributionAnalysis::registerDistributions(
    Operation *op, llvm::ArrayRef<TensorDistribution> dists) {
  assert(op->getNumResults() == dists.size() &&
         "Number of distributions does not match number of operation results.");

  for (const auto &[result, dist] : llvm::zip(op->getResults(), dists)) {
    this->distributionMap[result] = dist;
  }
  if (hasAnyFloatResult(op)) {
    this->analyzedOperations.insert(op);
  }
}

TensorDistribution DistributionAnalysis::finish(TensorDistribution dist,
                                                const Distribution &fallback,
                                                Type type,
                                                bool recomputeSummary) const {
  dist.normalizeAxes(type);
  if (!options.perAxis) {
    dist.makeUniform(fallback);
    return dist;
  }
  if (recomputeSummary) {
    dist.finalize(fallback);
  } else {
    dist.summary = fallback;
  }
  return dist;
}

TensorDistribution
DistributionAnalysis::makeUniform(const Distribution &dist,
                                  RankedTensorType type) const {
  return TensorDistribution::getUniform(dist, type);
}

LogicalResult DistributionAnalysis::visitConstantLikeOp(Operation *op,
                                                        Attribute valueAttr) {
  assert(op->getNumResults() == 1 &&
         "Constant-like operation should have exactly one result");

  auto type = op->getResult(0).getType();
  auto tensorType = llvm::dyn_cast<RankedTensorType>(type);
  if (!tensorType) {
    LLVM_DEBUG(llvm::dbgs()
               << "[visitConstantLikeOp] Unsupported constant type: " << type
               << "\n");
    return success();
  }

  Type elementType = tensorType.getElementType();
  if (elementType.isFloat()) {
    if (auto denseAttr = llvm::dyn_cast<DenseElementsAttr>(valueAttr)) {
      TensorDistribution dist;
      switch (elementType.getIntOrFloatBitWidth()) {
      case 32:
        dist = computeDenseFloatConstantDistribution<float>(
            denseAttr, tensorType, options.perAxis);
        break;
      case 64:
        dist = computeDenseFloatConstantDistribution<double>(
            denseAttr, tensorType, options.perAxis);
        break;
      default:
        return op->emitError()
               << "Unsupported element type for distribution analysis: "
               << elementType;
      }
      this->registerDistributions(op, {dist});
    }
    return success();
  }

  if (auto intTy = llvm::dyn_cast<IntegerType>(elementType)) {
    if (intTy.getWidth() <= 64) {
      if (auto denseAttr = llvm::dyn_cast<DenseElementsAttr>(valueAttr)) {
        TensorDistribution dist = computeDenseIntConstantDistribution(
            denseAttr, tensorType, intTy, options.perAxis);
        this->registerDistributions(op, {dist});
      }
    }
    return success();
  }

  LLVM_DEBUG(llvm::dbgs() << "[visitConstantLikeOp] Unsupported constant type: "
                          << type << "\n");
  return success();
}

LogicalResult DistributionAnalysis::visitAddOp(stablehlo::AddOp addOp) {
  if (!hasAnyFloatResult(addOp) &&
      (!hasDistribution(addOp.getLhs()) || !hasDistribution(addOp.getRhs()))) {
    return success();
  }
  auto lhsDistOrFailure = getTensorDistribution(addOp.getLhs());
  auto rhsDistOrFailure = getTensorDistribution(addOp.getRhs());
  if (failed(lhsDistOrFailure) || failed(rhsDistOrFailure)) {
    // If we don't have distribution info for one of the inputs, we can't
    // compute the distribution for the output.
    return addOp.emitError()
           << "Missing distribution info for at least one of the inputs.";
  }

  // Premise: inputs are independent and are described by a normal distribution
  auto outDist = zipSlices(**lhsDistOrFailure, **rhsDistOrFailure,
                           [](const Distribution &a, const Distribution &b) {
                             return std::optional(addDist(a, b));
                           });
  this->registerDistributions(
      addOp, {finish(*outDist, outDist->summary, addOp.getType())});

  return success();
}

LogicalResult
DistributionAnalysis::visitSubtractOp(stablehlo::SubtractOp subOp) {
  if (!hasAnyFloatResult(subOp) &&
      (!hasDistribution(subOp.getLhs()) || !hasDistribution(subOp.getRhs()))) {
    return success();
  }
  auto lhsDistOrFailure = getTensorDistribution(subOp.getLhs());
  auto rhsDistOrFailure = getTensorDistribution(subOp.getRhs());
  if (failed(lhsDistOrFailure) || failed(rhsDistOrFailure)) {
    return subOp.emitError()
           << "Missing distribution info for at least one of the inputs.";
  }

  // Same premises as addition
  auto outDist = zipSlices(**lhsDistOrFailure, **rhsDistOrFailure,
                           [](const Distribution &a, const Distribution &b) {
                             return std::optional(subDist(a, b));
                           });
  this->registerDistributions(
      subOp, {finish(*outDist, outDist->summary, subOp.getType())});

  return success();
}

LogicalResult DistributionAnalysis::visitMulOp(stablehlo::MulOp mulOp) {
  // Normalization multiply of a decomposed batch normalization:
  //   (x - mean) * rsqrt(var + eps).
  // Instead of applying the abstract product transfer function, propagate the
  // running statistics stored in the graph: per channel c, x is described by
  // mean m_c and variance v_c, so the normalized activation has mean 0 and
  // variance v_c / (v_c + eps) (approximately 1). Min/max are computed per
  // channel from the analyzed range of x.
  auto bnOrFailure = matchBatchNormNormalize(mulOp);
  if (succeeded(bnOrFailure)) {
    auto inputDistOrFailure = getTensorDistribution(bnOrFailure->input);
    auto normalizedDistOrFailure =
        getTensorDistribution(bnOrFailure->normalized);
    auto scaleDistOrFailure = getTensorDistribution(bnOrFailure->scale);
    if (failed(inputDistOrFailure) || failed(normalizedDistOrFailure) ||
        failed(scaleDistOrFailure)) {
      return mulOp.emitError()
             << "Missing distribution info for batch-normalization input.";
    }
    const TensorDistribution &inputDist = **inputDistOrFailure;
    const TensorDistribution &normalizedDist = **normalizedDistOrFailure;
    const TensorDistribution &scaleDist = **scaleDistOrFailure;

    // Per-tensor result: mixture over channels of the running statistics.
    double min = std::numeric_limits<double>::infinity();
    double max = -std::numeric_limits<double>::infinity();
    double varianceSum = 0.0;
    for (auto [m, v] : llvm::zip(bnOrFailure->means, bnOrFailure->variances)) {
      double r = 1.0 / std::sqrt(v + bnOrFailure->epsilon);
      // r > 0, so the channel extrema come from the extrema of x.
      min = std::min(min, (inputDist.summary.min - m) * r);
      max = std::max(max, (inputDist.summary.max - m) * r);
      varianceSum += v * r * r;
    }
    Distribution fallback{.min = min,
                          .max = max,
                          .mean = 0.0,
                          .variance =
                              varianceSum /
                              static_cast<double>(bnOrFailure->means.size())};

    // The channel axis is the (unique) axis along which the broadcast scale
    // differs. Along it, each slice c is a point mass r_c = 1/sqrt(v_c + eps)
    // from which the running variance is recovered, and the centered
    // activation slice gives the channel range.
    std::optional<unsigned> channelAxis;
    unsigned nonUniformAxes = 0;
    for (unsigned axis = 0; axis < scaleDist.axes.size(); ++axis) {
      if (!scaleDist.isUniform(axis)) {
        channelAxis = axis;
        ++nonUniformAxes;
      }
    }

    if (nonUniformAxes <= 1) {
      TensorDistribution outDist = makeUniform(fallback, mulOp.getType());
      if (channelAxis && *channelAxis < normalizedDist.axes.size()) {
        llvm::SmallVector<Distribution> slices;
        bool ok = true;
        for (int64_t c = 0; c < scaleDist.numSlices(*channelAxis); ++c) {
          double r = scaleDist.getSliceDist(*channelAxis, c).mean;
          if (r <= 0.0 || !std::isfinite(r)) {
            ok = false;
            break;
          }
          double v = std::max(0.0, 1.0 / (r * r) - bnOrFailure->epsilon);
          const Distribution &centered =
              normalizedDist.getSliceDist(*channelAxis, c);
          slices.push_back(Distribution{.min = centered.min * r,
                                        .max = centered.max * r,
                                        .mean = 0.0,
                                        .variance = v * r * r});
        }
        if (ok) {
          outDist.axes[*channelAxis].slices = std::move(slices);
        }
      }
      this->registerDistributions(mulOp,
                                  {finish(outDist, fallback, mulOp.getType())});
      return success();
    }
    // Ambiguous channel axis: fall through to the generic product.
  }

  // Decomposed LayerNorm using rsqrt: mul(u, bcast(rsqrt(var + eps))).
  if (auto lnOrFailure = matchLayerNormNormalize(mulOp);
      succeeded(lnOrFailure)) {
    auto centeredDistOrFailure = getTensorDistribution(lnOrFailure->centered);
    auto varDistOrFailure = getTensorDistribution(lnOrFailure->variance);
    if (failed(centeredDistOrFailure) || failed(varDistOrFailure)) {
      return mulOp.emitError()
             << "Missing distribution info for layer-normalization input.";
    }
    const TensorDistribution &centeredDist = **centeredDistOrFailure;
    const TensorDistribution &varDist = **varDistOrFailure;

    double eps = lnOrFailure->epsilon;
    double v = std::isfinite(varDist.summary.mean)
                   ? std::max(0.0, varDist.summary.mean)
                   : std::max(0.0, centeredDist.summary.variance);
    double r = 1.0 / std::sqrt(v + eps);
    double maxBound = std::sqrt(static_cast<double>(lnOrFailure->normDimSize - 1));
    double minDenom = std::sqrt(std::max(0.0, varDist.summary.min) + eps);
    double lo = std::max(-maxBound, centeredDist.summary.min / minDenom);
    double hi = std::min(maxBound, centeredDist.summary.max / minDenom);
    Distribution fallback{.min = lo,
                          .max = hi,
                          .mean = std::clamp(0.0, lo, hi),
                          .variance = v / (v + eps)};

    TensorDistribution outDist = makeUniform(fallback, mulOp.getType());
    unsigned normAxis = lnOrFailure->normAxis;
    if (normAxis < centeredDist.axes.size() &&
        normAxis < outDist.axes.size() && !centeredDist.isUniform(normAxis)) {
      llvm::SmallVector<Distribution> slices;
      slices.reserve(centeredDist.numSlices(normAxis));
      for (int64_t c = 0; c < centeredDist.numSlices(normAxis); ++c) {
        const Distribution &centered = centeredDist.getSliceDist(normAxis, c);
        double sLo = std::clamp(centered.min / minDenom, -maxBound, maxBound);
        double sHi = std::clamp(centered.max / minDenom, -maxBound, maxBound);
        double sMean = std::clamp(centered.mean * r, sLo, sHi);
        slices.push_back(Distribution{.min = sLo,
                                      .max = sHi,
                                      .mean = sMean,
                                      .variance = centered.variance * r * r});
      }
      outDist.axes[normAxis].slices = std::move(slices);
    }
    TensorDistribution finished = finish(outDist, fallback, mulOp.getType());
    finished.summary.mean =
        std::clamp(0.0, finished.summary.min, finished.summary.max);
    this->registerDistributions(mulOp, {std::move(finished)});
    return success();
  }

  // Decomposed GELU: (alpha * x) * (beta * (1 + erf(x / sqrt(2))))
  //                = (2 * alpha * beta) * GELU(x).
  if (auto geluMatch = matchScaledGeluMul(mulOp)) {
    auto [xVal, scale] = *geluMatch;
    if (!hasAnyFloatResult(mulOp) && !hasDistribution(xVal)) {
      return success();
    }
    auto xDistOrFailure = getTensorDistribution(xVal);
    if (failed(xDistOrFailure)) {
      return mulOp.emitError() << "Missing distribution info for GELU input.";
    }
    double s = scale;
    auto outDist = mapSlices(**xDistOrFailure, [s](const Distribution &d) {
      return std::optional(scaleDist(geluDist(d), s));
    });
    this->registerDistributions(
        mulOp, {finish(*outDist, outDist->summary, mulOp.getType())});
    return success();
  }

  // Correlated SiLU / Swish-beta:
  //   (alpha * x) * (beta * logistic(gamma * x)) = (alpha * beta / gamma) * SiLU(z)
  // with z = gamma * x.
  if (auto siluMatch = matchScaledSiluMul(mulOp)) {
    auto [zVal, scale] = *siluMatch;
    if (!hasAnyFloatResult(mulOp) && !hasDistribution(zVal)) {
      return success();
    }
    auto zDistOrFailure = getTensorDistribution(zVal);
    if (failed(zDistOrFailure)) {
      return mulOp.emitError() << "Missing distribution info for SiLU input.";
    }
    double s = scale;
    auto outDist = mapSlices(**zDistOrFailure, [s](const Distribution &d) {
      return std::optional(scaleDist(siluDist(d), s));
    });
    this->registerDistributions(
        mulOp, {finish(*outDist, outDist->summary, mulOp.getType())});
    return success();
  }

  if (!hasAnyFloatResult(mulOp) &&
      (!hasDistribution(mulOp.getLhs()) || !hasDistribution(mulOp.getRhs()))) {
    return success();
  }
  auto lhsDistOrFailure = getTensorDistribution(mulOp.getLhs());
  auto rhsDistOrFailure = getTensorDistribution(mulOp.getRhs());
  if (failed(lhsDistOrFailure) || failed(rhsDistOrFailure)) {
    return mulOp.emitError()
           << "Missing distribution info for at least one of the inputs.";
  }

  // Self-multiplication (x * x) has nonnegative range and correlated moments.
  if (mulOp.getLhs() == mulOp.getRhs()) {
    auto outDist = mapSlices(**lhsDistOrFailure, [](const Distribution &d) {
      return std::optional(squareDist(d));
    });
    this->registerDistributions(
        mulOp, {finish(*outDist, outDist->summary, mulOp.getType())});
    return success();
  }

  // Same premises as add
  auto outDist = zipSlices(**lhsDistOrFailure, **rhsDistOrFailure,
                           [](const Distribution &a, const Distribution &b) {
                             return std::optional(mulDist(a, b));
                           });
  this->registerDistributions(
      mulOp, {finish(*outDist, outDist->summary, mulOp.getType())});

  return success();
}

LogicalResult DistributionAnalysis::visitDivOp(stablehlo::DivOp divOp) {
  if (!hasAnyFloatResult(divOp) &&
      (!hasDistribution(divOp.getLhs()) || !hasDistribution(divOp.getRhs()))) {
    return success();
  }
  auto lhsDistOrFailure = getTensorDistribution(divOp.getLhs());
  auto rhsDistOrFailure = getTensorDistribution(divOp.getRhs());
  if (failed(lhsDistOrFailure) || failed(rhsDistOrFailure)) {
    return divOp.emitError()
           << "Missing distribution info for at least one of the inputs.";
  }

  const TensorDistribution &lhsDist = **lhsDistOrFailure;
  const TensorDistribution &rhsDist = **rhsDistOrFailure;

  // Decomposed LayerNorm: divide(u, bcast(sqrt(var + eps))).
  // Modeling u and sqrt(var + eps) independently divides by sqrt(eps) when
  // var.min == 0, inflating bounds by 1/sqrt(eps) per LayerNorm. By Cauchy-
  // Schwarz, each normalized coordinate satisfies |y_c| <= sqrt(D - 1), with
  // exact zero mean across the normalized axis and second moment v / (v + eps).
  if (auto lnOrFailure = matchLayerNormNormalize(divOp);
      succeeded(lnOrFailure)) {
    auto varDistOrFailure = getTensorDistribution(lnOrFailure->variance);
    if (failed(varDistOrFailure)) {
      return divOp.emitError()
             << "Missing distribution info for layer-normalization variance.";
    }
    const TensorDistribution &varDist = **varDistOrFailure;

    double eps = lnOrFailure->epsilon;
    double v = std::isfinite(varDist.summary.mean)
                   ? std::max(0.0, varDist.summary.mean)
                   : std::max(0.0, lhsDist.summary.variance);
    double r = 1.0 / std::sqrt(v + eps);
    double maxBound =
        std::sqrt(static_cast<double>(lnOrFailure->normDimSize - 1));
    double minDenom = std::sqrt(std::max(0.0, varDist.summary.min) + eps);
    double lo = std::max(-maxBound, lhsDist.summary.min / minDenom);
    double hi = std::min(maxBound, lhsDist.summary.max / minDenom);
    Distribution fallback{.min = lo,
                          .max = hi,
                          .mean = std::clamp(0.0, lo, hi),
                          .variance = v / (v + eps)};

    TensorDistribution outDist = makeUniform(fallback, divOp.getType());
    unsigned normAxis = lnOrFailure->normAxis;
    if (normAxis < lhsDist.axes.size() && normAxis < outDist.axes.size() &&
        !lhsDist.isUniform(normAxis)) {
      llvm::SmallVector<Distribution> slices;
      slices.reserve(lhsDist.numSlices(normAxis));
      for (int64_t c = 0; c < lhsDist.numSlices(normAxis); ++c) {
        const Distribution &centered = lhsDist.getSliceDist(normAxis, c);
        double sLo = std::clamp(centered.min / minDenom, -maxBound, maxBound);
        double sHi = std::clamp(centered.max / minDenom, -maxBound, maxBound);
        double sMean = std::clamp(centered.mean * r, sLo, sHi);
        slices.push_back(Distribution{.min = sLo,
                                      .max = sHi,
                                      .mean = sMean,
                                      .variance = centered.variance * r * r});
      }
      outDist.axes[normAxis].slices = std::move(slices);
    }
    TensorDistribution finished = finish(outDist, fallback, divOp.getType());
    finished.summary.mean =
        std::clamp(0.0, finished.summary.min, finished.summary.max);
    this->registerDistributions(divOp, {std::move(finished)});
    return success();
  }

  // Softmax / L1-normalize: x / broadcast(sum(x)) with nonnegative x.
  // Dependence gives tight bounds that independent interval arithmetic cannot:
  // each output is in [0, 1], and the tensor mean is 1/N (N terms per sum).
  // Nothing more is known about the individual slices, so all axes are
  // uniform.
  auto numClassesOrFailure = matchSoftmax(divOp);
  if (succeeded(numClassesOrFailure) && lhsDist.summary.min >= 0.0) {
    double mean = 1.0 / static_cast<double>(*numClassesOrFailure);
    Distribution outputDist{
        .min = 0.0,
        .max = 1.0,
        .mean = mean,
        // Any value in [0, 1] with mean μ has variance at most μ(1 − μ).
        .variance = mean * (1.0 - mean)};
    this->registerDistributions(divOp,
                                {makeUniform(outputDist, divOp.getType())});
    return success();
  }

  // Assume both random variables are independent.
  DivError summaryError = DivError::NoError;
  auto outDist = zipSlices(lhsDist, rhsDist,
                           [&](const Distribution &a, const Distribution &b) {
                             DivError error;
                             auto result = divDist(a, b, &error);
                             if (!result) {
                               summaryError = error;
                             }
                             return result;
                           });
  if (failed(outDist)) {
    if (!hasAnyFloatResult(divOp)) {
      return success();
    }
    switch (summaryError) {
    case DivError::RangeContainsZero:
      // If the divisor range includes 0, X/Y is unbounded (or undefined), so
      // we cannot produce finite min/max.
      return divOp.emitError()
             << "Division by a value whose range contains zero is not "
                "supported in distribution analysis";
    case DivError::ZeroMean:
      // Mean estimation divides by the mean, so reject it if it is zero.
      return divOp.emitError()
             << "Cannot handle division with zero divisor mean";
    default:
      llvm_unreachable("Invalid division error.");
    }
  }

  this->registerDistributions(
      divOp, {finish(*outDist, outDist->summary, divOp.getType())});

  return success();
}

LogicalResult DistributionAnalysis::visitClamp(Operation *op, Value input,
                                               double lowerBound,
                                               double upperBound) {
  if (!hasAnyFloatResult(op) && !hasDistribution(input)) {
    return success();
  }
  auto inputDistOrFailure = getTensorDistribution(input);
  if (failed(inputDistOrFailure)) {
    return op->emitError() << "Missing distribution info for input.";
  }

  if (lowerBound > upperBound) {
    return op->emitError() << "Clamp lower bound (" << lowerBound
                           << ") is greater than upper bound (" << upperBound
                           << ")";
  }

  // Model each slice as X ~ N(mu, sigma^2) and the output as the winsorized
  // variable Y = clamp(X, lo, hi) (see clampDist). Applying the Gaussian model
  // per slice, and mixing afterwards, is far more faithful than a single
  // Gaussian for the whole tensor when slices have different means (e.g.
  // per-channel biases followed by a ReLU).
  auto outDist = mapSlices(**inputDistOrFailure, [&](const Distribution &d) {
    return std::optional(clampDist(d, lowerBound, upperBound));
  });
  this->registerDistributions(
      op, {finish(*outDist, outDist->summary, op->getResult(0).getType())});

  return success();
}

LogicalResult DistributionAnalysis::visitMaxOp(stablehlo::MaxOp maxOp) {
  // A maximum against a constant is a clamp from below (e.g. ReLU when the
  // constant is 0).
  constexpr double inf = std::numeric_limits<double>::infinity();
  auto lhsConstOrFailure = getScalarConstantValue(maxOp.getLhs());
  auto rhsConstOrFailure = getScalarConstantValue(maxOp.getRhs());

  if (succeeded(rhsConstOrFailure)) {
    return visitClamp(maxOp, maxOp.getLhs(), *rhsConstOrFailure, inf);
  }

  if (succeeded(lhsConstOrFailure)) {
    return visitClamp(maxOp, maxOp.getRhs(), *lhsConstOrFailure, inf);
  }

  if (!hasAnyFloatResult(maxOp)) {
    return success();
  }

  return maxOp.emitError()
         << "Expected one of the operands of stablehlo.maximum to be a "
            "scalar or splat float constant";
}

LogicalResult DistributionAnalysis::visitClampOp(stablehlo::ClampOp clampOp) {
  if (auto erfInput = matchDecomposedErf(clampOp)) {
    if (!hasAnyFloatResult(clampOp) && !hasDistribution(*erfInput)) {
      return success();
    }
    auto inputDistOrFailure = getTensorDistribution(*erfInput);
    if (failed(inputDistOrFailure)) {
      return clampOp.emitError() << "Missing distribution info for erf input.";
    }
    auto outDist = mapSlices(**inputDistOrFailure, [](const Distribution &d) {
      return std::optional(erfDist(d));
    });
    this->registerDistributions(
        clampOp, {finish(*outDist, outDist->summary, clampOp.getType())});
    return success();
  }

  auto lowerOrFailure = getScalarConstantValue(clampOp.getMin());
  if (failed(lowerOrFailure)) {
    if (!hasAnyFloatResult(clampOp)) {
      return success();
    }
    return clampOp.emitError()
           << "Expected the min operand of stablehlo.clamp to be a scalar or "
              "splat float constant";
  }

  auto upperOrFailure = getScalarConstantValue(clampOp.getMax());
  if (failed(upperOrFailure)) {
    if (!hasAnyFloatResult(clampOp)) {
      return success();
    }
    return clampOp.emitError()
           << "Expected the max operand of stablehlo.clamp to be a scalar or "
              "splat float constant";
  }

  return visitClamp(clampOp, clampOp.getOperand(), *lowerOrFailure,
                    *upperOrFailure);
}

LogicalResult DistributionAnalysis::visitGather(stablehlo::GatherOp gatherOp) {
  if (!hasAnyFloatResult(gatherOp) && !hasDistribution(gatherOp.getOperand())) {
    return success();
  }
  auto operandDistOrFailure = getTensorDistribution(gatherOp.getOperand());
  if (failed(operandDistOrFailure)) {
    return gatherOp.emitError() << "Missing distribution info for input.";
  }
  const TensorDistribution &operandDist = **operandDistOrFailure;

  auto resultType = llvm::dyn_cast<RankedTensorType>(gatherOp.getType());
  assert(resultType && "Expected gather result to be a ranked tensor");

  Distribution fallback = operandDist.summary;
  TensorDistribution outDist = makeUniform(fallback, resultType);

  auto opShape = getStaticShape(gatherOp.getOperand().getType());
  auto outShape = getStaticShape(resultType);
  if (!opShape || !outShape || operandDist.axes.size() != opShape->size() ||
      outDist.axes.size() != outShape->size()) {
    this->registerDistributions(
        gatherOp, {finish(outDist, fallback, resultType,
                          /*recomputeSummary=*/false)});
    return success();
  }

  auto dimNums = gatherOp.getDimensionNumbers();
  auto offsetDims = dimNums.getOffsetDims();
  auto collapsedSliceDims = dimNums.getCollapsedSliceDims();
  auto operandBatchingDims = dimNums.getOperandBatchingDims();
  auto startIndexMap = dimNums.getStartIndexMap();
  int64_t indexVectorDim = dimNums.getIndexVectorDim();
  auto sliceSizes = gatherOp.getSliceSizes();

  // Clamp an index distribution [min, max] to valid StableHLO start offsets
  // [0, maxStart]. Clamping is performed in double prior to int64_t conversion.
  auto clampStartRange = [](const Distribution &idxDist, int64_t maxStart)
      -> std::optional<std::pair<int64_t, int64_t>> {
    if (!std::isfinite(idxDist.min) || !std::isfinite(idxDist.max) ||
        maxStart < 0) {
      return std::nullopt;
    }
    double maxD = static_cast<double>(maxStart);
    double loD = std::clamp(std::floor(idxDist.min), 0.0, maxD);
    double hiD = std::clamp(std::ceil(idxDist.max), 0.0, maxD);
    if (loD > hiD) {
      return std::nullopt;
    }
    return std::make_pair(static_cast<int64_t>(loD), static_cast<int64_t>(hiD));
  };

  const TensorDistribution *indicesDist = nullptr;
  auto idxIt = this->distributionMap.find(gatherOp.getStartIndices());
  if (idxIt != this->distributionMap.end()) {
    indicesDist = &idxIt->second;
  }
  auto idxShape = getStaticShape(gatherOp.getStartIndices().getType());
  bool singleComponentIndex =
      indicesDist && idxShape && startIndexMap.size() == 1 &&
      (indexVectorDim == static_cast<int64_t>(idxShape->size()) ||
       (indexVectorDim >= 0 &&
        indexVectorDim < static_cast<int64_t>(idxShape->size()) &&
        (*idxShape)[indexVectorDim] == 1));

  // Uncollapsed operand axes map 1-to-1 onto offset_dims in ascending order.
  llvm::SmallVector<int64_t> uncollapsedOperandDims;
  for (int64_t d = 0; d < static_cast<int64_t>(opShape->size()); ++d) {
    if (!llvm::is_contained(collapsedSliceDims, d) &&
        !llvm::is_contained(operandBatchingDims, d)) {
      uncollapsedOperandDims.push_back(d);
    }
  }

  if (uncollapsedOperandDims.size() == offsetDims.size() &&
      sliceSizes.size() == opShape->size()) {
    for (auto [opAxis, outAxis] :
         llvm::zip(uncollapsedOperandDims, offsetDims)) {
      if (operandDist.isUniform(opAxis) ||
          outAxis >= static_cast<int64_t>(outShape->size())) {
        continue;
      }
      int64_t len = sliceSizes[opAxis];
      if (len <= 1 || (*outShape)[outAxis] != len) {
        continue;
      }

      std::optional<int64_t> fixedStart;
      if (!llvm::is_contained(startIndexMap, opAxis)) {
        // Unindexed operand axes always start at offset 0.
        fixedStart = 0;
      } else if (singleComponentIndex && startIndexMap[0] == opAxis) {
        int64_t maxStart = (*opShape)[opAxis] - len;
        if (auto range = clampStartRange(indicesDist->summary, maxStart);
            range && range->first == range->second) {
          fixedStart = range->first;
        }
      }

      if (fixedStart && *fixedStart >= 0 &&
          *fixedStart + len <= operandDist.numSlices(opAxis)) {
        auto srcSlices =
            llvm::ArrayRef(operandDist.axes[opAxis].slices).slice(*fixedStart, len);
        outDist.axes[outAxis].slices.assign(srcSlices.begin(), srcSlices.end());
      }
    }
  }

  // Refine batch-axis slices and the tensor summary when gathering single
  // slices along a single indexed operand axis (e.g. embedding lookups).
  std::optional<Distribution> summaryOverride;
  if (singleComponentIndex && operandBatchingDims.empty() &&
      sliceSizes.size() == opShape->size()) {
    int64_t d = startIndexMap[0];
    if (d >= 0 && d < static_cast<int64_t>(opShape->size()) &&
        sliceSizes[d] == 1 && !operandDist.isUniform(d) &&
        operandDist.numSlices(d) == (*opShape)[d]) {
      int64_t maxIdx = (*opShape)[d] - 1;
      auto opRowSlices = llvm::ArrayRef(operandDist.axes[d].slices);

      llvm::SmallVector<unsigned> outBatchDims;
      for (unsigned a = 0; a < outShape->size(); ++a) {
        if (!llvm::is_contained(offsetDims, static_cast<int64_t>(a))) {
          outBatchDims.push_back(a);
        }
      }
      llvm::SmallVector<unsigned> idxBatchDims;
      for (unsigned b = 0; b < idxShape->size(); ++b) {
        if (static_cast<int64_t>(b) != indexVectorDim) {
          idxBatchDims.push_back(b);
        }
      }

      std::optional<unsigned> bestBatchAxis;
      double bestScore = -1.0;
      if (outBatchDims.size() == idxBatchDims.size() &&
          indicesDist->axes.size() == idxShape->size()) {
        for (auto [outAxis, idxAxis] : llvm::zip(outBatchDims, idxBatchDims)) {
          int64_t n = (*outShape)[outAxis];
          if (n <= 1 || indicesDist->isUniform(idxAxis) ||
              indicesDist->numSlices(idxAxis) != n) {
            continue;
          }
          llvm::SmallVector<Distribution> batchSlices;
          batchSlices.reserve(n);
          bool ok = true;
          for (int64_t b = 0; b < n; ++b) {
            auto range =
                clampStartRange(indicesDist->getSliceDist(idxAxis, b), maxIdx);
            if (!range) {
              ok = false;
              break;
            }
            auto [lo, hi] = *range;
            batchSlices.push_back(
                mixtureDistribution(opRowSlices.slice(lo, hi - lo + 1)));
          }
          if (ok) {
            outDist.axes[outAxis].slices = std::move(batchSlices);
            double score = indicesDist->betweenSliceVariance(idxAxis);
            if (!bestBatchAxis || score > bestScore) {
              bestBatchAxis = outAxis;
              bestScore = score;
            }
          }
        }
      }

      if (bestBatchAxis) {
        summaryOverride =
            mixtureDistribution(outDist.axes[*bestBatchAxis].slices);
      } else if (auto range = clampStartRange(indicesDist->summary, maxIdx)) {
        auto [lo, hi] = *range;
        if (lo > 0 || hi < maxIdx) {
          summaryOverride =
              mixtureDistribution(opRowSlices.slice(lo, hi - lo + 1));
        }
      }
    }
  }

  outDist = finish(outDist, fallback, resultType);
  if (summaryOverride && options.perAxis) {
    Distribution refined = *summaryOverride;
    refined.min = std::max(refined.min, outDist.summary.min);
    refined.max = std::min(refined.max, outDist.summary.max);
    if (refined.min <= refined.max) {
      refined.mean = std::clamp(refined.mean, refined.min, refined.max);
      outDist.summary = refined;
    }
  }
  this->registerDistributions(gatherOp, {outDist});
  return success();
}

LogicalResult
DistributionAnalysis::visitBroadcastInDim(stablehlo::BroadcastInDimOp bcastOp) {
  if (!hasAnyFloatResult(bcastOp) && !hasDistribution(bcastOp.getOperand())) {
    return success();
  }
  auto inputDistOrFailure = getTensorDistribution(bcastOp.getOperand());
  if (failed(inputDistOrFailure)) {
    return bcastOp.emitError() << "Missing distribution info for input.";
  }
  const TensorDistribution &inputDist = **inputDistOrFailure;

  // Broadcasting replicates every element the same number of times, so the
  // per-tensor distribution is unchanged. Input axis i becomes output axis
  // broadcast_dimensions[i] (unless it is expanded from size 1); new output
  // axes are uniform.
  TensorDistribution outDist =
      makeUniform(inputDist.summary, bcastOp.getType());
  if (auto outShape = getStaticShape(bcastOp.getType())) {
    for (auto [inAxis, outAxis] :
         llvm::enumerate(bcastOp.getBroadcastDimensions())) {
      if (inAxis < inputDist.axes.size() && !inputDist.isUniform(inAxis) &&
          inputDist.numSlices(inAxis) == (*outShape)[outAxis]) {
        outDist.axes[outAxis] = inputDist.axes[inAxis];
      }
    }
  }

  this->registerDistributions(
      bcastOp, {finish(outDist, inputDist.summary, bcastOp.getType(),
                       /*recomputeSummary=*/false)});
  return success();
}

LogicalResult
DistributionAnalysis::visitTranspose(stablehlo::TransposeOp transposeOp) {
  if (!hasAnyFloatResult(transposeOp) &&
      !hasDistribution(transposeOp.getOperand())) {
    return success();
  }
  auto inputDistOrFailure = getTensorDistribution(transposeOp.getOperand());
  if (failed(inputDistOrFailure)) {
    return transposeOp.emitError() << "Missing distribution info for input.";
  }
  const TensorDistribution &inputDist = **inputDistOrFailure;

  // A transpose only relabels axes: output axis i is input axis
  // permutation[i].
  TensorDistribution outDist =
      makeUniform(inputDist.summary, transposeOp.getType());
  auto permutation = transposeOp.getPermutation();
  if (permutation.size() == inputDist.axes.size() &&
      permutation.size() == outDist.axes.size()) {
    for (auto [outAxis, inAxis] : llvm::enumerate(permutation)) {
      outDist.axes[outAxis] = inputDist.axes[inAxis];
    }
  }

  this->registerDistributions(
      transposeOp, {finish(outDist, inputDist.summary, transposeOp.getType(),
                           /*recomputeSummary=*/false)});
  return success();
}

LogicalResult
DistributionAnalysis::visitReshape(stablehlo::ReshapeOp reshapeOp) {
  if (!hasAnyFloatResult(reshapeOp) &&
      !hasDistribution(reshapeOp.getOperand())) {
    return success();
  }
  auto inputDistOrFailure = getTensorDistribution(reshapeOp.getOperand());
  if (failed(inputDistOrFailure)) {
    return reshapeOp.emitError() << "Missing distribution info for input.";
  }
  const TensorDistribution &inputDist = **inputDistOrFailure;

  // A reshape does not change the population of values, only the summary is
  // trivially preserved. Per-axis information is mapped through the groups of
  // axes that are split or merged:
  //  1) 1 -> 1: the axis is relabeled.
  //  2) 1 -> n (split): every output slice is the exact mixture of the input
  //    slices that fold into it.
  //  3) n -> 1 (merge): the marginals of the merged axes do not determine the
  //    joint slices. If a single merged axis carries information, its slices
  //    are inherited (exact when the other axes are truly uniform within each
  //    slice); otherwise the output axis is left uniform.
  TensorDistribution outDist =
      makeUniform(inputDist.summary, reshapeOp.getType());
  auto srcShape = getStaticShape(reshapeOp.getOperand().getType());
  auto dstShape = getStaticShape(reshapeOp.getType());
  std::optional<llvm::SmallVector<ReshapeGroup>> groups;
  if (srcShape && dstShape && srcShape->size() == inputDist.axes.size()) {
    groups = computeReshapeGroups(*srcShape, *dstShape);
  }

  for (const ReshapeGroup &group :
       groups.value_or(llvm::SmallVector<ReshapeGroup>{})) {
    // Case 1 (1->1)
    if (group.srcDims.size() == 1 && group.dstDims.size() == 1) {
      outDist.axes[group.dstDims[0]] = inputDist.axes[group.srcDims[0]];
      continue;
    }

    // Case 2 (1->n)
    if (group.srcDims.size() == 1) {
      // Split: source axis a of size n into dstDims (row-major).
      unsigned a = group.srcDims[0];
      if (inputDist.isUniform(a)) {
        continue;
      }
      const auto &srcSlices = inputDist.axes[a].slices;
      int64_t n = srcSlices.size();
      for (auto [pos, d] : llvm::enumerate(group.dstDims)) {
        int64_t size = (*dstShape)[d];
        if (size <= 1) {
          continue;
        }
        int64_t stride = 1;
        for (unsigned later :
             llvm::ArrayRef(group.dstDims).drop_front(pos + 1)) {
          stride *= (*dstShape)[later];
        }
        llvm::SmallVector<Distribution> dstSlices;
        dstSlices.reserve(size);
        for (int64_t t = 0; t < size; ++t) {
          llvm::SmallVector<Distribution> members;
          for (int64_t i = 0; i < n; ++i) {
            if ((i / stride) % size == t) {
              members.push_back(srcSlices[i]);
            }
          }
          dstSlices.push_back(mixtureDistribution(members));
        }
        outDist.axes[d].slices = std::move(dstSlices);
      }
      continue;
    }

    // Case 3 (n->1)
    if (group.dstDims.size() == 1) {
      // Merge: srcDims (row-major) into destination axis d.
      unsigned d = group.dstDims[0];
      std::optional<unsigned> informative;
      unsigned nonUniform = 0;
      for (unsigned s : group.srcDims) {
        if (!inputDist.isUniform(s)) {
          informative = s;
          ++nonUniform;
        }
      }
      if (nonUniform != 1) {
        // FIXME: Combine marginals when several merged axes are informative.
        continue;
      }
      int64_t stride = 1;
      bool after = false;
      for (unsigned s : group.srcDims) {
        if (after) {
          stride *= (*srcShape)[s];
        }
        if (s == *informative) {
          after = true;
        }
      }
      const auto &srcSlices = inputDist.axes[*informative].slices;
      int64_t n = srcSlices.size();
      int64_t size = (*dstShape)[d];
      llvm::SmallVector<Distribution> dstSlices;
      dstSlices.reserve(size);
      for (int64_t i = 0; i < size; ++i) {
        dstSlices.push_back(srcSlices[(i / stride) % n]);
      }
      outDist.axes[d].slices = std::move(dstSlices);
      continue;
    }
    // n -> m (with n, m > 1): no simple correspondence, leave uniform.
  }

  this->registerDistributions(
      reshapeOp, {finish(outDist, inputDist.summary, reshapeOp.getType(),
                         /*recomputeSummary=*/false)});
  return success();
}

LogicalResult DistributionAnalysis::visitSlice(stablehlo::SliceOp sliceOp) {
  if (!hasAnyFloatResult(sliceOp) && !hasDistribution(sliceOp.getOperand())) {
    return success();
  }
  auto inputDistOrFailure = getTensorDistribution(sliceOp.getOperand());
  if (failed(inputDistOrFailure)) {
    return sliceOp.emitError() << "Missing distribution info for input.";
  }
  const TensorDistribution &inputDist = **inputDistOrFailure;

  // Along every axis, the output slices are a strided selection of the input
  // slices. Each kept slice is also restricted along the other axes, so its
  // input distribution is only an approximation (sound for min/max).
  TensorDistribution outDist =
      makeUniform(inputDist.summary, sliceOp.getType());
  auto outShape = getStaticShape(sliceOp.getType());
  if (outShape && outShape->size() == inputDist.axes.size()) {
    auto starts = sliceOp.getStartIndices();
    auto strides = sliceOp.getStrides();
    for (unsigned axis = 0; axis < outShape->size(); ++axis) {
      if (inputDist.isUniform(axis)) {
        continue;
      }
      int64_t n = inputDist.numSlices(axis);
      llvm::SmallVector<Distribution> slices;
      bool ok = true;
      for (int64_t k = 0; k < (*outShape)[axis]; ++k) {
        int64_t index = starts[axis] + k * strides[axis];
        if (index < 0 || index >= n) {
          ok = false;
          break;
        }
        slices.push_back(inputDist.getSliceDist(axis, index));
      }
      if (ok) {
        outDist.axes[axis].slices = std::move(slices);
      }
    }
  }

  this->registerDistributions(
      sliceOp, {finish(outDist, inputDist.summary, sliceOp.getType())});
  return success();
}

LogicalResult
DistributionAnalysis::visitDotGeneral(stablehlo::DotGeneralOp dotOp) {
  auto lhsDistOrFailure = getTensorDistribution(dotOp.getLhs());
  auto rhsDistOrFailure = getTensorDistribution(dotOp.getRhs());
  if (failed(lhsDistOrFailure) || failed(rhsDistOrFailure)) {
    // If we don't have distribution info for one of the inputs, we can't
    // compute the distribution for the output.
    return dotOp.emitError()
           << "Missing distribution info for at least one of the inputs.";
  }

  const TensorDistribution &lhsDist = **lhsDistOrFailure;
  const TensorDistribution &rhsDist = **rhsDistOrFailure;

  // The contraction size is the number of elements that are multiplied and
  // accumulated for each element of the output.
  auto lhsShape = llvm::cast<ShapedType>(dotOp.getLhs().getType()).getShape();
  auto rhsShape = llvm::cast<ShapedType>(dotOp.getRhs().getType()).getShape();
  auto dimNumbers = dotOp.getDotDimensionNumbers();
  auto lhsBatch = dimNumbers.getLhsBatchingDimensions();
  auto rhsBatch = dimNumbers.getRhsBatchingDimensions();
  auto lhsContract = dimNumbers.getLhsContractingDimensions();
  auto rhsContract = dimNumbers.getRhsContractingDimensions();
  int64_t contractionSize = 1;
  for (auto dim : lhsContract) {
    if (lhsShape[dim] == ShapedType::kDynamic) {
      return dotOp.emitError()
             << "Dynamic contracting dimensions are not supported";
    }
    contractionSize *= lhsShape[dim];
  }

  // Per-tensor result. Pairing the slices along an informative contracting
  // axis (e.g. per-input-channel activations with per-input-channel weights)
  // gives the exact mean under independence: sum_k mu_lhs[k] * mu_rhs[k].
  Distribution naive =
      contractionDist(contractionSize, lhsDist.summary, rhsDist.summary);
  std::optional<Distribution> paired = pairedContraction(
      lhsDist, rhsDist, lhsContract, rhsContract, contractionSize);
  Distribution fallback = paired.value_or(naive);

  // The output slices below only see one operand's free-axis marginal and the
  // other operand's contracting-axis marginals, so their means miss the
  // pairing term. Under an additive model (element ~ free-axis effect +
  // contracting-axis effect) that term is the same for every slice: the
  // difference between the paired mean and the mean obtained with the
  // operand's summary. Shifting the slices by it makes their mixture agree
  // with the paired mean while keeping the between-slice structure.
  double batchShift = paired ? (paired->mean - naive.mean) : 0.0;
  auto lhsContractionDist = contractionOverAxis(lhsDist.summary, rhsDist,
                                                rhsContract, contractionSize);
  double lhsFreeShift = paired ? (paired->mean - lhsContractionDist.mean) : 0.0;
  auto rhsContractionDist = contractionOverAxis(rhsDist.summary, lhsDist,
                                                lhsContract, contractionSize);
  double rhsFreeShift = paired ? (paired->mean - rhsContractionDist.mean) : 0.0;

  TensorDistribution outDist = makeUniform(fallback, dotOp.getType());

  // Output axes are [batch..., lhs free..., rhs free...].
  auto outShape = getStaticShape(dotOp.getType());
  if (outShape && lhsDist.axes.size() == lhsShape.size() &&
      rhsDist.axes.size() == rhsShape.size()) {
    llvm::SmallVector<int64_t> lhsFree, rhsFree;
    for (int64_t axis = 0; axis < lhsShape.size(); ++axis) {
      if (!llvm::is_contained(lhsBatch, axis) &&
          !llvm::is_contained(lhsContract, axis)) {
        lhsFree.push_back(axis);
      }
    }
    for (int64_t axis = 0; axis < rhsShape.size(); ++axis) {
      if (!llvm::is_contained(rhsBatch, axis) &&
          !llvm::is_contained(rhsContract, axis)) {
        rhsFree.push_back(axis);
      }
    }

    if (lhsBatch.size() + lhsFree.size() + rhsFree.size() == outShape->size()) {
      unsigned outAxis = 0;
      // Batch axes: slice b of the output is the contraction of slice b of
      // both operands.
      for (auto [lb, rb] : llvm::zip(lhsBatch, rhsBatch)) {
        int64_t n = (*outShape)[outAxis];
        if ((!lhsDist.isUniform(lb) || !rhsDist.isUniform(rb)) &&
            (lhsDist.isUniform(lb) || lhsDist.numSlices(lb) == n) &&
            (rhsDist.isUniform(rb) || rhsDist.numSlices(rb) == n)) {
          auto &slices = outDist.axes[outAxis].slices;
          for (int64_t b = 0; b < n; ++b) {
            slices.push_back(shiftDist(
                contractionDist(contractionSize, lhsDist.getSliceDist(lb, b),
                                rhsDist.getSliceDist(rb, b)),
                batchShift));
          }
        }
        ++outAxis;
      }
      // Free axes: slice m only involves slice m of its operand, contracted
      // against the whole other operand.
      for (int64_t la : lhsFree) {
        int64_t n = (*outShape)[outAxis];
        if (!lhsDist.isUniform(la) && lhsDist.numSlices(la) == n) {
          auto &slices = outDist.axes[outAxis].slices;
          for (int64_t m = 0; m < n; ++m) {
            slices.push_back(shiftDist(
                contractionOverAxis(lhsDist.getSliceDist(la, m), rhsDist,
                                    rhsContract, contractionSize),
                lhsFreeShift));
          }
        }
        ++outAxis;
      }
      for (int64_t ra : rhsFree) {
        int64_t n = (*outShape)[outAxis];
        if (!rhsDist.isUniform(ra) && rhsDist.numSlices(ra) == n) {
          auto &slices = outDist.axes[outAxis].slices;
          for (int64_t m = 0; m < n; ++m) {
            slices.push_back(shiftDist(
                contractionOverAxis(rhsDist.getSliceDist(ra, m), lhsDist,
                                    lhsContract, contractionSize),
                rhsFreeShift));
          }
        }
        ++outAxis;
      }
    }
  }

  this->registerDistributions(dotOp,
                              {finish(outDist, fallback, dotOp.getType())});

  return success();
}

LogicalResult
DistributionAnalysis::visitConvolution(stablehlo::ConvolutionOp convOp) {
  auto inputDistOrFailure = getTensorDistribution(convOp.getLhs());
  auto kernelDistOrFailure = getTensorDistribution(convOp.getRhs());
  if (failed(inputDistOrFailure) || failed(kernelDistOrFailure)) {
    return convOp.emitError()
           << "Missing distribution info for at least one of the inputs.";
  }
  const TensorDistribution &inputDist = **inputDistOrFailure;
  const TensorDistribution &kernelDist = **kernelDistOrFailure;

  auto inputShape =
      llvm::cast<ShapedType>(convOp.getLhs().getType()).getShape();
  auto kernelShape =
      llvm::cast<ShapedType>(convOp.getRhs().getType()).getShape();

  // The dimension numbers make this layout-agnostic (i.e. not restricted to
  // NCHW/FCHW convolutions).
  auto dimNumbers = convOp.getDimensionNumbers();
  int64_t inputBatchDim = dimNumbers.getInputBatchDimension();
  int64_t inputFeatureDim = dimNumbers.getInputFeatureDimension();
  int64_t kernelInputFeatureDim = dimNumbers.getKernelInputFeatureDimension();
  int64_t kernelOutputFeatureDim = dimNumbers.getKernelOutputFeatureDimension();
  int64_t outputBatchDim = dimNumbers.getOutputBatchDimension();
  int64_t outputFeatureDim = dimNumbers.getOutputFeatureDimension();
  int64_t groups = convOp.getFeatureGroupCount();
  int64_t inputChannels = inputShape[inputFeatureDim];
  int64_t channelsPerGroup = inputChannels / groups;

  // This is the size of the number of elements in the "sliding window" of
  // convolution
  int64_t spatialSize = 1;
  for (auto dim : dimNumbers.getKernelSpatialDimensions()) {
    spatialSize *= kernelShape[dim];
  }
  int64_t contractionSize = channelsPerGroup * spatialSize;

  // Whether or not to use a per-slice distribution
  bool perSliceOk = convOp.getBatchGroupCount() == 1 &&
                    inputDist.axes.size() == inputShape.size() &&
                    kernelDist.axes.size() == kernelShape.size() &&
                    llvm::none_of(inputShape, ShapedType::isDynamic) &&
                    llvm::none_of(kernelShape, ShapedType::isDynamic) &&
                    inputChannels % groups == 0;

  // Sum of the products of input channel c with the kernel, repeated for every
  // spatial tap of the window. \p kernelDistForChannels gives the kernel
  // distribution to pair with each channel (per-channel when the kernel is
  // informative along its input-feature axis, otherwise a fixed one).
  auto contractChannels = [&](int64_t firstChannel, int64_t numChannels,
                              auto kernelDistForChannel) -> Distribution {
    double mean = 0.0;
    double variance = 0.0;
    for (int64_t c = firstChannel; c < firstChannel + numChannels; ++c) {
      Distribution product = mulDist(inputDist.getSliceDist(inputFeatureDim, c),
                                     kernelDistForChannel(c));
      mean += product.mean;
      variance += product.variance;
    }
    return accumulationDist(mean * spatialSize, variance * spatialSize);
  };

  // Per-tensor result. As in dot_general, pairing the input channels with the
  // matching kernel input-feature slices gives the exact mean under
  // independence; the output slices below are shifted so that their mixture
  // agrees with it (additive model, see visitDotGeneral).
  Distribution naive =
      contractionDist(contractionSize, inputDist.summary, kernelDist.summary);
  // Input channels paired with the kernel summary.
  std::optional<Distribution> channelPaired;
  // Input channels paired with the kernel's per-input-channel slices.
  std::optional<Distribution> fullPaired;
  if (perSliceOk && groups == 1 && !inputDist.isUniform(inputFeatureDim)) {
    channelPaired = contractChannels(
        0, inputChannels,
        [&](int64_t) -> const Distribution & { return kernelDist.summary; });
    if (!kernelDist.isUniform(kernelInputFeatureDim) &&
        kernelDist.numSlices(kernelInputFeatureDim) == inputChannels) {
      fullPaired = contractChannels(0, inputChannels, [&](int64_t c) {
        return kernelDist.getSliceDist(kernelInputFeatureDim, c);
      });
    }
  }
  std::optional<Distribution> paired = fullPaired ? fullPaired : channelPaired;
  Distribution fallback = paired.value_or(naive);
  double batchShift = paired ? paired->mean - naive.mean : 0.0;
  double featureShift =
      fullPaired ? fullPaired->mean - channelPaired->mean : 0.0;

  TensorDistribution outDist = makeUniform(fallback, convOp.getType());
  auto outShape = getStaticShape(convOp.getType());
  if (perSliceOk && outShape) {
    // Batch: every output image depends only on the same input image.
    if (!inputDist.isUniform(inputBatchDim) &&
        inputDist.numSlices(inputBatchDim) == (*outShape)[outputBatchDim]) {
      auto &slices = outDist.axes[outputBatchDim].slices;
      for (const Distribution &image : inputDist.axes[inputBatchDim].slices) {
        slices.push_back(shiftDist(
            contractionDist(contractionSize, image, kernelDist.summary),
            batchShift));
      }
    }

    // Output features: channel o uses kernel slice o and, for grouped
    // convolutions, only the input channels of its group.
    int64_t outputChannels = (*outShape)[outputFeatureDim];
    if (outputChannels == kernelShape[kernelOutputFeatureDim] &&
        outputChannels % groups == 0 &&
        (!kernelDist.isUniform(kernelOutputFeatureDim) ||
         !inputDist.isUniform(inputFeatureDim))) {
      int64_t outputChannelsPerGroup = outputChannels / groups;
      auto &slices = outDist.axes[outputFeatureDim].slices;
      for (int64_t o = 0; o < outputChannels; ++o) {
        const Distribution &weights =
            kernelDist.getSliceDist(kernelOutputFeatureDim, o);
        if (!inputDist.isUniform(inputFeatureDim)) {
          int64_t group = o / outputChannelsPerGroup;
          slices.push_back(shiftDist(
              contractChannels(group * channelsPerGroup, channelsPerGroup,
                               [&](int64_t) { return weights; }),
              groups == 1 ? featureShift : 0.0));
        } else {
          slices.push_back(
              contractionDist(contractionSize, inputDist.summary, weights));
        }
      }
    }
    // Spatial axes: windows mix neighbouring positions; left uniform.
  }

  this->registerDistributions(convOp,
                              {finish(outDist, fallback, convOp.getType())});

  return success();
}

LogicalResult DistributionAnalysis::visitReduceWindow(
    stablehlo::ReduceWindowOp reduceWindowOp) {
  bool isFloat = hasAnyFloatResult(reduceWindowOp);
  if (reduceWindowOp.getInputs().size() != 1) {
    if (!isFloat) {
      return success();
    }
    return reduceWindowOp.emitError()
           << "Expected stablehlo.reduce_window to have exactly 1 input";
  }

  auto input = reduceWindowOp.getInputs().front();
  if (!isFloat && !hasDistribution(input)) {
    return success();
  }
  auto inputDistOrFailure = getTensorDistribution(input);
  if (failed(inputDistOrFailure)) {
    return reduceWindowOp.emitError() << "Missing distribution info for input.";
  }
  const TensorDistribution &inputDist = **inputDistOrFailure;

  auto kindOrFailure = getReductionKind(
      reduceWindowOp, reduceWindowOp.getBody(), /*emitDiagnostics=*/isFloat);
  if (failed(kindOrFailure)) {
    return isFloat ? failure() : success();
  }

  auto windowDims = reduceWindowOp.getWindowDimensions();
  int64_t windowSize =
      llvm::accumulate(windowDims, int64_t{1}, std::multiplies<int64_t>());
  Distribution fallback =
      reduceDist(*kindOrFailure, windowSize, inputDist.summary);

  auto resultType = llvm::dyn_cast<RankedTensorType>(
      (*reduceWindowOp.getResults().begin()).getType());
  assert(resultType && "Unexpected reduce_window result type.");
  TensorDistribution outDist = makeUniform(fallback, resultType);

  // Axes that the window does not move along (size 1, stride 1, no padding or
  // dilation) map slice to slice: every window lies within one slice.
  auto inShape = getStaticShape(input.getType());
  auto outShape = getStaticShape(resultType);
  if (inShape && outShape && inShape->size() == outShape->size() &&
      inShape->size() == inputDist.axes.size() &&
      windowDims.size() == inShape->size()) {
    auto strides = reduceWindowOp.getWindowStrides();
    auto baseDilations = reduceWindowOp.getBaseDilations();
    auto windowDilations = reduceWindowOp.getWindowDilations();
    auto padding = reduceWindowOp.getPadding();
    llvm::SmallVector<int64_t> paddingValues;
    if (padding) {
      llvm::append_range(paddingValues, padding->getValues<int64_t>());
    }

    for (unsigned axis = 0; axis < inShape->size(); ++axis) {
      bool passthrough =
          windowDims[axis] == 1 && (!strides || (*strides)[axis] == 1) &&
          (!baseDilations || (*baseDilations)[axis] == 1) &&
          (!windowDilations || (*windowDilations)[axis] == 1) &&
          (paddingValues.empty() || (paddingValues.size() > 2 * axis + 1 &&
                                     paddingValues[2 * axis] == 0 &&
                                     paddingValues[2 * axis + 1] == 0)) &&
          (*inShape)[axis] == (*outShape)[axis];
      if (!passthrough || inputDist.isUniform(axis)) {
        continue;
      }
      auto &slices = outDist.axes[axis].slices;
      for (const Distribution &slice : inputDist.axes[axis].slices) {
        slices.push_back(reduceDist(*kindOrFailure, windowSize, slice));
      }
    }
  }

  this->registerDistributions(reduceWindowOp,
                              {finish(outDist, fallback, resultType)});
  return success();
}

LogicalResult DistributionAnalysis::visitReduce(stablehlo::ReduceOp reduceOp) {
  bool isFloat = hasAnyFloatResult(reduceOp);
  if (reduceOp.getInputs().size() != 1) {
    if (!isFloat) {
      return success();
    }
    return reduceOp.emitError()
           << "Expected stablehlo.reduce to have exactly 1 input";
  }

  auto input = reduceOp.getInputs().front();
  if (!isFloat && !hasDistribution(input)) {
    return success();
  }
  auto inputDistOrFailure = getTensorDistribution(input);
  if (failed(inputDistOrFailure)) {
    return reduceOp.emitError() << "Missing distribution info for input.";
  }
  const TensorDistribution &inputDist = **inputDistOrFailure;

  auto inputShape = llvm::cast<ShapedType>(input.getType()).getShape();
  auto dims = reduceOp.getDimensions();
  int64_t reduceSize = 1;
  for (int64_t dim : dims) {
    if (inputShape[dim] == ShapedType::kDynamic) {
      if (!isFloat) {
        return success();
      }
      return reduceOp.emitError()
             << "Dynamic reduced dimensions are not supported";
    }
    reduceSize *= inputShape[dim];
  }

  auto kindOrFailure = getReductionKind(reduceOp, reduceOp.getBody(),
                                        /*emitDiagnostics=*/isFloat);
  if (failed(kindOrFailure)) {
    return isFloat ? failure() : success();
  }
  ReductionKind kind = *kindOrFailure;

  Distribution fallback = reduceDist(kind, reduceSize, inputDist.summary);
  auto resultType = llvm::dyn_cast<RankedTensorType>(
      (*reduceOp.getResults().begin()).getType());
  assert(resultType && "Unexpected reduce result type.");
  TensorDistribution outDist = makeUniform(fallback, resultType);

  std::optional<Distribution> summaryOverride;
  if (inputDist.axes.size() == inputShape.size()) {
    // Kept axes: each output slice is the reduction of the matching input
    // slice.
    unsigned outAxis = 0;
    for (unsigned axis = 0; axis < inputShape.size(); ++axis) {
      if (llvm::is_contained(dims, static_cast<int64_t>(axis))) {
        continue;
      }
      if (outAxis < outDist.axes.size() && !inputDist.isUniform(axis)) {
        auto &slices = outDist.axes[outAxis].slices;
        for (const Distribution &slice : inputDist.axes[axis].slices) {
          slices.push_back(reduceDist(kind, reduceSize, slice));
        }
      }
      ++outAxis;
    }

    // Reduced axes: if one of them is informative, every output element
    // combines exactly one element of each of its slices, which is more
    // precise than n copies of the summary.
    std::optional<unsigned> best;
    double bestScore = -1.0;
    for (int64_t dim : dims) {
      if (inputDist.isUniform(dim)) {
        continue;
      }
      double score = inputDist.betweenSliceVariance(dim);
      if (!best || score > bestScore) {
        best = dim;
        bestScore = score;
      }
    }
    if (best) {
      int64_t multiplicity = reduceSize / inputDist.numSlices(*best);
      summaryOverride =
          reduceOverSlices(kind, inputDist.axes[*best].slices, multiplicity);
    }
  }

  outDist = finish(outDist, fallback, resultType);
  if (summaryOverride && options.perAxis) {
    outDist.summary = *summaryOverride;
  }
  this->registerDistributions(reduceOp, {outDist});

  return success();
}

LogicalResult DistributionAnalysis::visitPad(stablehlo::PadOp padOp) {
  auto source = padOp.getOperand();
  if (!hasAnyFloatResult(padOp) && !hasDistribution(source)) {
    return success();
  }
  auto sourceDistOrFailure = getTensorDistribution(source);
  if (failed(sourceDistOrFailure)) {
    return padOp.emitError() << "Missing distribution info for source.";
  }
  const TensorDistribution &sourceDist = **sourceDistOrFailure;

  auto padValueOrFailure = getScalarConstantValue(padOp.getPaddingValue());
  if (failed(padValueOrFailure)) {
    if (!hasAnyFloatResult(padOp)) {
      return success();
    }
    return padOp.emitError()
           << "Expected pad value to be a scalar or splat float constant";
  }
  double padValue = *padValueOrFailure;

  if (!std::isfinite(padValue)) {
    padOp.emitWarning() << "Pad value is NaN/Inf. Treating pad as identity "
                           "for distribution analysis.";
    this->registerDistributions(
        padOp, {finish(sourceDist, sourceDist.summary, padOp.getType(),
                       /*recomputeSummary=*/false)});
    return success();
  }

  auto getTensorSize = [](llvm::ArrayRef<int64_t> shape) -> size_t {
    size_t size = 1;
    for (auto dim : shape) {
      // FIXME: Dynamic shapes are being ignored, but this is not ideal. How
      // should we handle this?
      if (dim != ShapedType::kDynamic) {
        size *= dim;
      }
    }

    return size;
  };

  // Compute size of source tensor
  auto sourceShape = llvm::cast<ShapedType>(source.getType()).getShape();
  size_t tensorSize = getTensorSize(sourceShape);
  // Compute size of padding. This accounts for both edge and interior
  // padding, since both are reflected in the result shape.
  auto outShape =
      llvm::cast<ShapedType>(padOp.getResult().getType()).getShape();
  size_t outSize = getTensorSize(outShape);
  size_t padSize = outSize - tensorSize;

  auto newSize = tensorSize + padSize;
  double originalRatio = static_cast<double>(tensorSize) / newSize;
  double padRatio = static_cast<double>(padSize) / newSize;
  Distribution fallback =
      padMixDist(sourceDist.summary, padValue, originalRatio, padRatio);

  TensorDistribution outDist = makeUniform(fallback, padOp.getType());

  // Along an axis, padded indices are point masses at the pad value, and the
  // original indices are the source slices mixed with the padding introduced
  // along the *other* axes.
  auto low = padOp.getEdgePaddingLow();
  auto high = padOp.getEdgePaddingHigh();
  auto interior = padOp.getInteriorPadding();
  bool staticShapes = llvm::none_of(sourceShape, ShapedType::isDynamic) &&
                      llvm::none_of(outShape, ShapedType::isDynamic);
  bool nonNegative = llvm::all_of(low, [](int64_t p) { return p >= 0; }) &&
                     llvm::all_of(high, [](int64_t p) { return p >= 0; });
  if (staticShapes && nonNegative &&
      sourceDist.axes.size() == sourceShape.size()) {
    for (unsigned axis = 0; axis < sourceShape.size(); ++axis) {
      int64_t srcDim = sourceShape[axis];
      int64_t outDim = outShape[axis];
      bool axisPadded =
          low[axis] > 0 || high[axis] > 0 || (interior[axis] > 0 && srcDim > 1);
      if (outDim <= 1 || (!axisPadded && sourceDist.isUniform(axis))) {
        continue;
      }

      double srcOthers = 1.0;
      double outOthers = 1.0;
      for (unsigned other = 0; other < sourceShape.size(); ++other) {
        if (other != axis) {
          srcOthers *= static_cast<double>(sourceShape[other]);
          outOthers *= static_cast<double>(outShape[other]);
        }
      }
      double sliceOriginalRatio = srcOthers / outOthers;
      double slicePadRatio = (outOthers - srcOthers) / outOthers;

      llvm::SmallVector<Distribution> slices(outDim, pointMassDist(padValue));
      for (int64_t i = 0; i < srcDim; ++i) {
        int64_t pos = low[axis] + i * (interior[axis] + 1);
        if (pos >= 0 && pos < outDim) {
          slices[pos] = padMixDist(sourceDist.getSliceDist(axis, i), padValue,
                                   sliceOriginalRatio, slicePadRatio);
        }
      }
      outDist.axes[axis].slices = std::move(slices);
    }
  }

  // The per-tensor mixture above is exact given the source summary, so there
  // is nothing to gain from recomputing it from the slices.
  this->registerDistributions(padOp, {finish(outDist, fallback, padOp.getType(),
                                             /*recomputeSummary=*/false)});

  return success();
}

LogicalResult
DistributionAnalysis::visitConcatenate(stablehlo::ConcatenateOp concatOp) {
  auto axis = concatOp.getDimension();

  llvm::SmallVector<uint64_t> dims;
  auto inputs = concatOp.getInputs();
  if (!hasAnyFloatResult(concatOp) &&
      llvm::any_of(inputs, [&](Value in) { return !hasDistribution(in); })) {
    return success();
  }
  uint64_t newDimSize = 0;
  // Compute size of concatenated dimension
  for (auto input : inputs) {
    // FIXME: What to do with dynamic shapes?
    dims.push_back(llvm::cast<ShapedType>(input.getType()).getDimSize(axis));
    newDimSize += dims.back();
  }

  llvm::SmallVector<const TensorDistribution *> dists;
  llvm::SmallVector<Distribution> summaries;
  llvm::SmallVector<double> weights;
  for (const auto [input, dim] : llvm::zip(inputs, dims)) {
    auto inputDistOrFailure = getTensorDistribution(input);
    if (failed(inputDistOrFailure)) {
      return concatOp.emitError()
             << "Missing distribution info for at least one of the inputs.";
    }
    dists.push_back(*inputDistOrFailure);
    summaries.push_back((*inputDistOrFailure)->summary);
    weights.push_back(static_cast<double>(dim) / newDimSize);
  }

  // Per-tensor result: weighted mixture of the inputs.
  Distribution fallback = mixtureDistribution(summaries, weights);
  TensorDistribution outDist = makeUniform(fallback, concatOp.getType());

  auto outShape = getStaticShape(concatOp.getType());
  bool ranksMatch = outShape && llvm::all_of(dists, [&](const auto *d) {
                      return d->axes.size() == outShape->size();
                    });
  if (ranksMatch && !llvm::is_contained(dims, ShapedType::kDynamic)) {
    // Concatenation axis: the slices of the inputs are simply appended.
    if (newDimSize > 1) {
      auto &slices = outDist.axes[axis].slices;
      for (auto [dist, dim] : llvm::zip(dists, dims)) {
        if (dist->isUniform(axis)) {
          slices.append(dim, dist->summary);
        } else {
          slices.append(dist->axes[axis].slices);
        }
      }
    }
    // Other axes: slice i of the output is the mixture of slice i of every
    // input, weighted by their extents along the concatenation axis.
    for (unsigned other = 0; other < outShape->size(); ++other) {
      if (other == axis || llvm::all_of(dists, [&](const auto *d) {
            return d->isUniform(other);
          })) {
        continue;
      }
      int64_t n = (*outShape)[other];
      if (llvm::any_of(dists, [&](const auto *d) {
            return !d->isUniform(other) && d->numSlices(other) != n;
          })) {
        continue;
      }
      auto &slices = outDist.axes[other].slices;
      for (int64_t i = 0; i < n; ++i) {
        llvm::SmallVector<Distribution> members;
        for (const auto *dist : dists) {
          members.push_back(dist->getSliceDist(other, i));
        }
        slices.push_back(mixtureDistribution(members, weights));
      }
    }
  }

  // The weighted mixture of the input summaries is exact, so keep it rather
  // than recomputing it from the slices.
  this->registerDistributions(concatOp,
                              {finish(outDist, fallback, concatOp.getType(),
                                      /*recomputeSummary=*/false)});

  return success();
}

LogicalResult DistributionAnalysis::visitExpOp(stablehlo::ExpOp expOp) {
  auto inputDistOrFailure = getTensorDistribution(expOp.getOperand());
  if (failed(inputDistOrFailure)) {
    return expOp.emitError()
           << "Missing distribution info for exponential operand.";
  }

  auto outDist = mapSlices(**inputDistOrFailure, [](const Distribution &d) {
    return std::optional(expDist(d));
  });
  this->registerDistributions(
      expOp, {finish(*outDist, outDist->summary, expOp.getType())});

  return success();
}

LogicalResult DistributionAnalysis::visitTanhOp(stablehlo::TanhOp tanhOp) {
  auto inputDistOrFailure = getTensorDistribution(tanhOp.getOperand());
  if (failed(inputDistOrFailure)) {
    return tanhOp.emitError() << "Missing distribution info for input.";
  }

  auto outDist = mapSlices(**inputDistOrFailure, [](const Distribution &d) {
    return std::optional(tanhDist(d));
  });
  this->registerDistributions(
      tanhOp, {finish(*outDist, outDist->summary, tanhOp.getType())});

  return success();
}

LogicalResult
DistributionAnalysis::visitLogisticOp(stablehlo::LogisticOp logisticOp) {
  auto inputDistOrFailure = getTensorDistribution(logisticOp.getOperand());
  if (failed(inputDistOrFailure)) {
    return logisticOp.emitError() << "Missing distribution info for input.";
  }

  auto outDist = mapSlices(**inputDistOrFailure, [](const Distribution &d) {
    return std::optional(logisticDist(d));
  });
  this->registerDistributions(
      logisticOp, {finish(*outDist, outDist->summary, logisticOp.getType())});

  return success();
}

LogicalResult DistributionAnalysis::visitSqrtOp(stablehlo::SqrtOp sqrtOp) {
  auto inputDistOrFailure = getTensorDistribution(sqrtOp.getOperand());
  if (failed(inputDistOrFailure)) {
    return sqrtOp.emitError() << "Missing distribution info for input.";
  }

  auto outDist = mapSlices(**inputDistOrFailure,
                           [](const Distribution &d) { return sqrtDist(d); });
  if (failed(outDist)) {
    return sqrtOp.emitError()
           << "stablehlo.sqrt over a range that contains negative values is "
              "not supported in distribution analysis";
  }

  this->registerDistributions(
      sqrtOp, {finish(*outDist, outDist->summary, sqrtOp.getType())});
  return success();
}

LogicalResult DistributionAnalysis::visitRsqrtOp(stablehlo::RsqrtOp rsqrtOp) {
  auto inputDistOrFailure = getTensorDistribution(rsqrtOp.getOperand());
  if (failed(inputDistOrFailure)) {
    return rsqrtOp.emitError() << "Missing distribution info for input.";
  }

  auto outDist = mapSlices(**inputDistOrFailure,
                           [](const Distribution &d) { return rsqrtDist(d); });
  if (failed(outDist)) {
    // rsqrt is only real-valued and bounded for strictly positive inputs.
    return rsqrtOp.emitError()
           << "stablehlo.rsqrt over a range that contains values <= 0 is not "
              "supported in distribution analysis";
  }

  this->registerDistributions(
      rsqrtOp, {finish(*outDist, outDist->summary, rsqrtOp.getType())});
  return success();
}

LogicalResult DistributionAnalysis::visitPowOp(stablehlo::PowOp powOp) {
  bool isFloat = hasAnyFloatResult(powOp);
  if (!isFloat && !hasDistribution(powOp.getLhs())) {
    return success();
  }

  auto expOrFailure = getScalarConstantValue(powOp.getRhs());
  if (failed(expOrFailure)) {
    if (!isFloat) {
      return success();
    }
    return powOp.emitError()
           << "Expected the rhs operand of stablehlo.power to be a scalar or "
              "splat constant";
  }

  auto lhsDistOrFailure = getTensorDistribution(powOp.getLhs());
  if (failed(lhsDistOrFailure)) {
    return powOp.emitError() << "Missing distribution info for input.";
  }
  const TensorDistribution &lhsDist = **lhsDistOrFailure;

  double exponent = *expOrFailure;
  if (exponent == 0.0) {
    this->registerDistributions(
        powOp, {makeUniform(pointMassDist(1.0), powOp.getType())});
    return success();
  }
  if (exponent == 1.0) {
    this->registerDistributions(
        powOp, {finish(lhsDist, lhsDist.summary, powOp.getType(),
                       /*recomputeSummary=*/false)});
    return success();
  }
  if (exponent == 2.0) {
    auto outDist = mapSlices(lhsDist, [](const Distribution &d) {
      return std::optional(squareDist(d));
    });
    this->registerDistributions(
        powOp, {finish(*outDist, outDist->summary, powOp.getType())});
    return success();
  }
  if (exponent == 0.5) {
    auto outDist =
        mapSlices(lhsDist, [](const Distribution &d) { return sqrtDist(d); });
    if (failed(outDist)) {
      if (!isFloat) {
        return success();
      }
      return powOp.emitError()
             << "stablehlo.power with exponent 0.5 over a range that contains "
                "negative values is not supported in distribution analysis";
    }
    this->registerDistributions(
        powOp, {finish(*outDist, outDist->summary, powOp.getType())});
    return success();
  }
  if (exponent == -0.5) {
    auto outDist =
        mapSlices(lhsDist, [](const Distribution &d) { return rsqrtDist(d); });
    if (failed(outDist)) {
      if (!isFloat) {
        return success();
      }
      return powOp.emitError()
             << "stablehlo.power with exponent -0.5 over a range that "
                "contains values <= 0 is not supported in distribution "
                "analysis";
    }
    this->registerDistributions(
        powOp, {finish(*outDist, outDist->summary, powOp.getType())});
    return success();
  }

  if (!isFloat) {
    return success();
  }
  return powOp.emitError() << "Unsupported exponent in stablehlo.power: "
                           << exponent;
}

LogicalResult
DistributionAnalysis::visitCompareOp(stablehlo::CompareOp compareOp) {
  if (!hasDistribution(compareOp.getLhs()) ||
      !hasDistribution(compareOp.getRhs())) {
    return success();
  }

  const TensorDistribution &lhsDist = **getTensorDistribution(compareOp.getLhs());
  const TensorDistribution &rhsDist = **getTensorDistribution(compareOp.getRhs());

  CompareKind kind = CompareKind::EQ;
  switch (compareOp.getComparisonDirection()) {
  case stablehlo::ComparisonDirection::EQ:
    kind = CompareKind::EQ;
    break;
  case stablehlo::ComparisonDirection::NE:
    kind = CompareKind::NE;
    break;
  case stablehlo::ComparisonDirection::LT:
    kind = CompareKind::LT;
    break;
  case stablehlo::ComparisonDirection::LE:
    kind = CompareKind::LE;
    break;
  case stablehlo::ComparisonDirection::GT:
    kind = CompareKind::GT;
    break;
  case stablehlo::ComparisonDirection::GE:
    kind = CompareKind::GE;
    break;
  }

  // Self-comparison (e.g. `compare NE, %x, %x, FLOAT` emitted for IsNaN).
  // Tracked distributions model finite values, so when the range is non-empty
  // (`min <= max`), reflexive predicates hold identically (1) and irreflexive
  // predicates hold nowhere (0).
  if (compareOp.getLhs() == compareOp.getRhs()) {
    bool isReflexive = (kind == CompareKind::EQ || kind == CompareKind::LE ||
                        kind == CompareKind::GE);
    Type elemTy =
        llvm::cast<ShapedType>(compareOp.getLhs().getType()).getElementType();
    bool canHaveNaN =
        elemTy.isFloat() &&
        compareOp.getCompareType() != stablehlo::ComparisonType::TOTALORDER;
    bool allNonEmpty =
        !canHaveNaN ||
        (lhsDist.summary.min <= lhsDist.summary.max &&
         llvm::all_of(lhsDist.axes, [](const AxisDistribution &ax) {
           return llvm::all_of(
               ax.slices, [](const Distribution &s) { return s.min <= s.max; });
         }));
    if (allNonEmpty) {
      this->registerDistributions(
          compareOp, {makeUniform(pointMassDist(isReflexive ? 1.0 : 0.0),
                                  compareOp.getType())});
      return success();
    }
    auto outDist = mapSlices(lhsDist, [&](const Distribution &d) {
      if (d.min <= d.max) {
        return std::optional(pointMassDist(isReflexive ? 1.0 : 0.0));
      }
      return std::optional(bernoulliDist(0.5));
    });
    this->registerDistributions(
        compareOp, {finish(*outDist, outDist->summary, compareOp.getType())});
    return success();
  }

  if (compareOp.getCompareType() == stablehlo::ComparisonType::UNSIGNED &&
      (lhsDist.summary.min < 0.0 || rhsDist.summary.min < 0.0)) {
    this->registerDistributions(
        compareOp, {makeUniform(bernoulliDist(0.5), compareOp.getType())});
    return success();
  }

  auto outDist = zipSlices(
      lhsDist, rhsDist, [&](const Distribution &a, const Distribution &b) {
        return std::optional(compareDist(a, b, kind));
      });
  this->registerDistributions(
      compareOp, {finish(*outDist, outDist->summary, compareOp.getType())});
  return success();
}

LogicalResult
DistributionAnalysis::visitSelectOp(stablehlo::SelectOp selectOp) {
  if (!hasAnyFloatResult(selectOp) &&
      (!hasDistribution(selectOp.getOnTrue()) ||
       !hasDistribution(selectOp.getOnFalse()))) {
    return success();
  }

  auto trueDistOrFailure = getTensorDistribution(selectOp.getOnTrue());
  auto falseDistOrFailure = getTensorDistribution(selectOp.getOnFalse());
  if (failed(trueDistOrFailure) || failed(falseDistOrFailure)) {
    return selectOp.emitError()
           << "Missing distribution info for at least one of the branches.";
  }
  const TensorDistribution &trueDist = **trueDistOrFailure;
  const TensorDistribution &falseDist = **falseDistOrFailure;

  Value pred = selectOp.getPred();
  if (!hasDistribution(pred)) {
    auto outDist = zipSlices(
        trueDist, falseDist, [](const Distribution &t, const Distribution &f) {
          return std::optional(selectProbDist(0.5, t, f));
        });
    this->registerDistributions(
        selectOp, {finish(*outDist, outDist->summary, selectOp.getType())});
    return success();
  }

  const TensorDistribution &predDist = **getTensorDistribution(pred);
  if (predDist.summary.max <= 0.0) {
    this->registerDistributions(
        selectOp, {finish(falseDist, falseDist.summary, selectOp.getType(),
                          /*recomputeSummary=*/false)});
    return success();
  }
  if (predDist.summary.min >= 1.0) {
    this->registerDistributions(
        selectOp, {finish(trueDist, trueDist.summary, selectOp.getType(),
                          /*recomputeSummary=*/false)});
    return success();
  }

  // Scalar pred (tensor<i1>) applies the same Bernoulli weight to every slice.
  if (predDist.axes.empty()) {
    auto outDist = zipSlices(
        trueDist, falseDist, [&](const Distribution &t, const Distribution &f) {
          return std::optional(selectDist(predDist.summary, t, f));
        });
    this->registerDistributions(
        selectOp, {finish(*outDist, outDist->summary, selectOp.getType())});
    return success();
  }

  Distribution fallback =
      selectDist(predDist.summary, trueDist.summary, falseDist.summary);
  TensorDistribution outDist = makeUniform(fallback, selectOp.getType());
  size_t rank = std::min(
      {predDist.axes.size(), trueDist.axes.size(), falseDist.axes.size()});
  if (rank == outDist.axes.size()) {
    auto outShape = getStaticShape(selectOp.getType());
    for (unsigned axis = 0; axis < rank; ++axis) {
      if (predDist.isUniform(axis) && trueDist.isUniform(axis) &&
          falseDist.isUniform(axis)) {
        continue;
      }
      int64_t n = outShape ? (*outShape)[axis]
                           : std::max({predDist.numSlices(axis),
                                       trueDist.numSlices(axis),
                                       falseDist.numSlices(axis)});
      if ((!predDist.isUniform(axis) && predDist.numSlices(axis) != n) ||
          (!trueDist.isUniform(axis) && trueDist.numSlices(axis) != n) ||
          (!falseDist.isUniform(axis) && falseDist.numSlices(axis) != n)) {
        continue;
      }
      llvm::SmallVector<Distribution> slices;
      slices.reserve(n);
      for (int64_t i = 0; i < n; ++i) {
        slices.push_back(selectDist(predDist.getSliceDist(axis, i),
                                    trueDist.getSliceDist(axis, i),
                                    falseDist.getSliceDist(axis, i)));
      }
      outDist.axes[axis].slices = std::move(slices);
    }
  }

  this->registerDistributions(selectOp,
                              {finish(outDist, fallback, selectOp.getType())});
  return success();
}

LogicalResult
DistributionAnalysis::visitConvert(stablehlo::ConvertOp convertOp) {
  auto result = convertOp.getResult();
  auto resultType = llvm::dyn_cast<RankedTensorType>(result.getType());
  if (!resultType) {
    return success();
  }
  auto resultElementType = resultType.getElementType();
  Value operand = convertOp.getOperand();

  if (!resultElementType.isFloat()) {
    auto intTy = llvm::dyn_cast<IntegerType>(resultElementType);
    if (!intTy || intTy.getWidth() > 64) {
      return success();
    }
    auto operandDistIt = this->distributionMap.find(operand);
    if (operandDistIt == this->distributionMap.end()) {
      return success();
    }
    const TensorDistribution &opDist = operandDistIt->second;

    // Conversion to i1 computes x != 0.
    if (intTy.getWidth() == 1) {
      Type srcElemTy =
          llvm::cast<ShapedType>(operand.getType()).getElementType();
      bool srcIsInt = llvm::isa<IntegerType>(srcElemTy);
      auto outDist = mapSlices(opDist, [&](const Distribution &d) {
        if (d.min == 0.0 && d.max == 0.0) {
          return std::optional(pointMassDist(0.0));
        }
        if (d.min > 0.0 || d.max < 0.0) {
          return std::optional(pointMassDist(1.0));
        }
        if (srcIsInt && d.min >= 0.0 && d.max <= 1.0) {
          return std::optional(d);
        }
        return std::optional(bernoulliDist(0.5));
      });
      this->registerDistributions(
          convertOp, {finish(*outDist, outDist->summary, resultType)});
      return success();
    }

    // Check that operand values do not wrap under target integer width/sign.
    unsigned width = intTy.getWidth();
    double minRepresentable = -std::numeric_limits<double>::infinity();
    double maxRepresentable = std::numeric_limits<double>::infinity();
    if (intTy.isUnsigned()) {
      minRepresentable = 0.0;
      if (width < 64) {
        maxRepresentable = static_cast<double>((uint64_t{1} << width) - 1);
      }
    } else if (width < 64) {
      minRepresentable = -static_cast<double>(uint64_t{1} << (width - 1));
      maxRepresentable = static_cast<double>((uint64_t{1} << (width - 1)) - 1);
    }

    if (opDist.summary.min < minRepresentable ||
        opDist.summary.max > maxRepresentable) {
      return success();
    }

    Type srcElemTy = llvm::cast<ShapedType>(operand.getType()).getElementType();
    if (llvm::isa<IntegerType>(srcElemTy)) {
      this->registerDistributions(
          convertOp, {finish(opDist, opDist.summary, resultType,
                             /*recomputeSummary=*/false)});
      return success();
    }

    // Float -> integer truncates toward zero.
    auto outDist = mapSlices(opDist, [](const Distribution &d) {
      double lo = std::trunc(d.min);
      double hi = std::trunc(d.max);
      double mean = (lo <= hi) ? std::clamp(d.mean, lo, hi) : d.mean;
      return std::optional(Distribution{
          .min = lo, .max = hi, .mean = mean, .variance = d.variance});
    });
    this->registerDistributions(
        convertOp, {finish(*outDist, outDist->summary, resultType)});
    return success();
  }

  auto targetFloatType = llvm::cast<FloatType>(resultElementType);
  if (targetFloatType.getWidth() != 32 && targetFloatType.getWidth() != 64) {
    return convertOp.emitError()
           << "Unsupported element type for distribution analysis: "
           << resultElementType;
  }

  // Check constant-derived conversions first so constant values are cast at
  // full target-float precision and non-float constants are retroactively
  // marked as analyzed operations.
  if (Operation *constOp = getConstantDefiningOp(operand.getDefiningOp())) {
    auto denseAttr =
        llvm::dyn_cast<DenseElementsAttr>(*getConstantValue(constOp));
    if (!denseAttr) {
      return convertOp.emitError()
             << "Expected dense elements attribute for convert operand.";
    }

    bool canDirectConvert =
        denseAttr.getElementType() != resultElementType &&
        (denseAttr.isSplat() ||
         (resultType.hasStaticShape() &&
          denseAttr.getNumElements() == resultType.getNumElements()));
    if (canDirectConvert) {
      FailureOr<TensorDistribution> distOrFailure =
          (targetFloatType.getWidth() == 32)
              ? computeConvertedConstantDistribution<float>(
                    denseAttr, resultType, options.perAxis)
              : computeConvertedConstantDistribution<double>(
                    denseAttr, resultType, options.perAxis);
      if (failed(distOrFailure)) {
        return convertOp.emitError()
               << "Unsupported convert operand element type: "
               << denseAttr.getElementType();
      }

      this->registerDistributions(convertOp, {*distOrFailure});
      if (!this->analyzedOperations.contains(constOp)) {
        this->distributionMap[constOp->getResult(0)] =
            finish(*distOrFailure, distOrFailure->summary,
                   constOp->getResult(0).getType(),
                   /*recomputeSummary=*/false);
        this->analyzedOperations.insert(constOp);
      }
      return success();
    }

    // Constant passed through a non-element-preserving view (e.g. broadcast)
    // or identity float convert: reuse the propagated operand distribution and
    // still retroactively mark a non-float source constant as analyzed.
    auto operandDistIt = this->distributionMap.find(operand);
    if (operandDistIt != this->distributionMap.end()) {
      this->registerDistributions(convertOp,
                                  {finish(operandDistIt->second,
                                          operandDistIt->second.summary,
                                          resultType,
                                          /*recomputeSummary=*/false)});
      if (!this->analyzedOperations.contains(constOp) &&
          this->distributionMap.contains(constOp->getResult(0))) {
        this->analyzedOperations.insert(constOp);
      }
      return success();
    }
    return convertOp.emitError() << "Unsupported convert operand element type: "
                                 << denseAttr.getElementType();
  }

  if (options.constantsOnly) {
    return success();
  }

  // Dynamic operand (float or integer) already tracked in distributionMap.
  auto operandDistIt = this->distributionMap.find(operand);
  if (operandDistIt != this->distributionMap.end()) {
    this->registerDistributions(
        convertOp, {finish(operandDistIt->second, operandDistIt->second.summary,
                           resultType,
                           /*recomputeSummary=*/false)});
    return success();
  }

  convertOp.emitError() << "Cannot handle convert op operand.";
  return failure();
}

LogicalResult DistributionAnalysis::visitPreloadedOperation(Operation *op) {
  // If the operation already has distribution annotations, collect them and
  // add to the distribution map.

  auto distAttr = op->getAttrOfType<ArrayAttr>(kDistributionAttrName);
  if (!distAttr || distAttr.size() != op->getNumResults()) {
    return op->emitError() << "Invalid " << kDistributionAttrName
                           << " attribute";
  }

  for (size_t i = 0; i < distAttr.size(); i++) {
    if (llvm::isa<UnitAttr>(distAttr[i])) {
      continue;
    }

    auto distOrFailure = arrayAttrToDistribution(op->getLoc(), distAttr[i]);
    if (failed(distOrFailure)) {
      return failure();
    }

    auto resultType =
        llvm::dyn_cast<RankedTensorType>(op->getResult(i).getType());
    if (!resultType ||
        !isSupportedTensorElementType(resultType.getElementType())) {
      continue;
    }
    this->distributionMap[op->getResult(i)] =
        makeUniform(*distOrFailure, resultType);
  }

  return success();
}

LogicalResult DistributionAnalysis::visitOperation(Operation *op) {
  if (op->hasAttr(kDistributionAttrName)) {
    return visitPreloadedOperation(op);
  }

  if (options.constantsOnly) {
    return llvm::TypeSwitch<Operation *, LogicalResult>(op)
        .Case<stablehlo::ConstantOp>([&](stablehlo::ConstantOp constOp) {
          return visitConstantLikeOp(constOp, constOp.getValue());
        })
        .Case<arith::ConstantOp>([&](arith::ConstantOp constOp) {
          return visitConstantLikeOp(constOp, constOp.getValue());
        })
        .Case<stablehlo::ConvertOp>([&](stablehlo::ConvertOp convertOp) {
          return visitConvert(convertOp);
        })
        .Case<stablehlo::BroadcastInDimOp>(
            [&](stablehlo::BroadcastInDimOp bcastOp) {
              if (!this->distributionMap.contains(bcastOp.getOperand()))
                return success();
              return visitBroadcastInDim(bcastOp);
            })
        .Case<stablehlo::TransposeOp>([&](stablehlo::TransposeOp transposeOp) {
          if (!this->distributionMap.contains(transposeOp.getOperand()))
            return success();
          return visitTranspose(transposeOp);
        })
        .Case<stablehlo::ReshapeOp>([&](stablehlo::ReshapeOp reshapeOp) {
          if (!this->distributionMap.contains(reshapeOp.getOperand()))
            return success();
          return visitReshape(reshapeOp);
        })
        .Case<stablehlo::SliceOp>([&](stablehlo::SliceOp sliceOp) {
          if (!this->distributionMap.contains(sliceOp.getOperand()))
            return success();
          return visitSlice(sliceOp);
        })
        .Default([](Operation *) { return success(); });
  }

  return llvm::TypeSwitch<Operation *, LogicalResult>(op)
      .Case<stablehlo::ConstantOp>([&](stablehlo::ConstantOp constOp) {
        return visitConstantLikeOp(constOp, constOp.getValue());
      })
      .Case<arith::ConstantOp>([&](arith::ConstantOp constOp) {
        return visitConstantLikeOp(constOp, constOp.getValue());
      })
      .Case<stablehlo::AddOp>(
          [&](stablehlo::AddOp addOp) { return visitAddOp(addOp); })
      .Case<stablehlo::SubtractOp>(
          [&](stablehlo::SubtractOp subOp) { return visitSubtractOp(subOp); })
      .Case<stablehlo::MulOp>(
          [&](stablehlo::MulOp mulOp) { return visitMulOp(mulOp); })
      .Case<stablehlo::DivOp>(
          [&](stablehlo::DivOp divOp) { return visitDivOp(divOp); })
      .Case<stablehlo::MaxOp>(
          [&](stablehlo::MaxOp maxOp) { return visitMaxOp(maxOp); })
      .Case<stablehlo::ClampOp>(
          [&](stablehlo::ClampOp clampOp) { return visitClampOp(clampOp); })
      .Case<stablehlo::BroadcastInDimOp>(
          [&](stablehlo::BroadcastInDimOp bcastOp) {
            return visitBroadcastInDim(bcastOp);
          })
      .Case<stablehlo::TransposeOp>([&](stablehlo::TransposeOp transposeOp) {
        return visitTranspose(transposeOp);
      })
      .Case<stablehlo::ReshapeOp>([&](stablehlo::ReshapeOp reshapeOp) {
        return visitReshape(reshapeOp);
      })
      .Case<stablehlo::SliceOp>(
          [&](stablehlo::SliceOp sliceOp) { return visitSlice(sliceOp); })
      .Case<stablehlo::GatherOp>(
          [&](stablehlo::GatherOp gatherOp) { return visitGather(gatherOp); })
      .Case<stablehlo::CompareOp>([&](stablehlo::CompareOp compareOp) {
        return visitCompareOp(compareOp);
      })
      .Case<stablehlo::SelectOp>([&](stablehlo::SelectOp selectOp) {
        return visitSelectOp(selectOp);
      })
      .Case<stablehlo::DotGeneralOp>(
          [&](stablehlo::DotGeneralOp dotOp) { return visitDotGeneral(dotOp); })
      .Case<stablehlo::ConvolutionOp>([&](stablehlo::ConvolutionOp convOp) {
        return visitConvolution(convOp);
      })
      .Case<stablehlo::ReduceWindowOp>(
          [&](stablehlo::ReduceWindowOp reduceWindowOp) {
            return visitReduceWindow(reduceWindowOp);
          })
      .Case<stablehlo::ReduceOp>(
          [&](stablehlo::ReduceOp reduceOp) { return visitReduce(reduceOp); })
      .Case<stablehlo::PadOp>(
          [&](stablehlo::PadOp padOp) { return visitPad(padOp); })
      .Case<stablehlo::ConcatenateOp>([&](stablehlo::ConcatenateOp concatOp) {
        return visitConcatenate(concatOp);
      })
      .Case<stablehlo::ExpOp>(
          [&](stablehlo::ExpOp expOp) { return visitExpOp(expOp); })
      .Case<stablehlo::TanhOp>(
          [&](stablehlo::TanhOp tanhOp) { return visitTanhOp(tanhOp); })
      .Case<stablehlo::LogisticOp>([&](stablehlo::LogisticOp logisticOp) {
        return visitLogisticOp(logisticOp);
      })
      .Case<stablehlo::SqrtOp>(
          [&](stablehlo::SqrtOp sqrtOp) { return visitSqrtOp(sqrtOp); })
      .Case<stablehlo::RsqrtOp>(
          [&](stablehlo::RsqrtOp rsqrtOp) { return visitRsqrtOp(rsqrtOp); })
      .Case<stablehlo::PowOp>(
          [&](stablehlo::PowOp powOp) { return visitPowOp(powOp); })
      .Case<stablehlo::ConvertOp>([&](stablehlo::ConvertOp convertOp) {
        return visitConvert(convertOp);
      })
      .Default([&](Operation *op) {
        // FIXME: the default behavior should be for unsupported ops to act as
        // identities?
        LLVM_DEBUG(llvm::dbgs() << "[visitOperation] Unsupported operation: "
                                << op->getName() << "\n");
        return success();
      });
}

FailureOr<const Distribution *>
DistributionAnalysis::getDistribution(Value value) {
  auto distOrFailure = getTensorDistribution(value);
  if (failed(distOrFailure)) {
    return failure();
  }
  return &(*distOrFailure)->summary;
}

FailureOr<const TensorDistribution *>
DistributionAnalysis::getTensorDistribution(Value value) {
  auto it = distributionMap.find(value);
  if (it == distributionMap.end()) {
    return mlir::emitError(value.getLoc())
           << "Missing distribution info for value: " << value;
  }

  return &it->second;
}

LogicalResult DistributionAnalysis::getDistributionForArgs(func::FuncOp func) {
  auto distAttr = func->getAttrOfType<ArrayAttr>(kArgsDistributionAttrName);
  if (!distAttr) {
    // No distribution info for function arguments, nothing to do.
    return success();
  }

  if (func.getNumArguments() != distAttr.size()) {
    return mlir::emitError(func.getLoc())
           << "Size of args distribution attribute (" << distAttr.size()
           << ") must match the number of "
              "function arguments ("
           << func.getNumArguments() << ")";
  }

  for (size_t i = 0; i < distAttr.size(); i++) {
    if (llvm::isa<UnitAttr>(distAttr[i])) {
      continue;
    }

    auto distOrFailure = arrayAttrToDistribution(func.getLoc(), distAttr[i]);
    if (failed(distOrFailure)) {
      return failure();
    }

    auto argType =
        llvm::dyn_cast<RankedTensorType>(func.getArgument(i).getType());
    if (!argType || !isSupportedTensorElementType(argType.getElementType())) {
      continue;
    }
    this->distributionMap[func.getArgument(i)] =
        makeUniform(*distOrFailure, argType);
  }

  return success();
}

LogicalResult DistributionAnalysis::run(func::FuncOp func) {
  if (!options.constantsOnly && failed(getDistributionForArgs(func))) {
    return mlir::emitError(func.getLoc())
           << "Failed to get distribution info for function arguments";
  }

  for (auto &op : func.getBody().front().getOperations()) {
    if (failed(visitOperation(&op))) {
      return mlir::emitError(func.getLoc())
             << "Failed to analyze distribution for operation: "
             << op.getName();
    }
  }

  return success();
}
} // namespace mlir::vishap
