#include "Transforms/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Quant/IR/Quant.h"
#include "mlir/Dialect/Quant/IR/QuantTypes.h"
#include "mlir/Dialect/Quant/Utils/UniformSupport.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/DialectConversion.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/DenseSet.h"

namespace mlir::vishap {
#define GEN_PASS_DEF_INSERTQDQPASS
#include "Transforms/Passes.h.inc"

namespace {

/// Returns the signed 8-bit symmetric (zero point 0) quantized type used for a
/// float type.
/// FIXME: scale 1.0 and zero point 0 are placeholders for every tensor, until
/// the parameters come from the distribution analysis.
Type getS8SymmetricQType(FloatType f) {
  return quant::UniformQuantizedType::get(
      quant::QuantizationFlags::Signed, IntegerType::get(f.getContext(), 8), f,
      /*scale=*/1.0, /*zeroPoint=*/0, /*storageTypeMin=*/-128,
      /*storageTypeMax=*/127);
}

/// Maps f32 types (and tensors of f32) to quantized types; other types are
/// kept. Its materializations are what create the QDQ pairs: a source
/// materialization (quantized -> float) becomes `uniform_dequantize` and a
/// target materialization (float -> quantized) becomes `uniform_quantize`.
class QuantizedTypeConverter : public TypeConverter {
public:
  QuantizedTypeConverter() {
    addConversion([](Type t) -> Type { return t; });

    // Only f32 is quantized: StableHLO's quantization passes only accept f32 as
    // the expressed type. Other floats (e.g. f64) fall into the conversion
    // above and are kept as they are.
    addConversion([](Float32Type f) -> Type { return getS8SymmetricQType(f); });

    addConversion([this](RankedTensorType rt) -> Type {
      Type elem = convertType(rt.getElementType());
      if (!elem)
        return nullptr;
      return RankedTensorType::get(rt.getShape(), elem, rt.getEncoding());
    });

    // DQ: quantized -> float. `inputs` holds the pieces of a single value, so
    // it only has more than one element for 1:N type conversions, which this
    // converter never produces. Each operand gets its own materialization.
    addSourceMaterialization([](OpBuilder &builder, Type resultType,
                                ValueRange inputs, Location loc) -> Value {
      if (inputs.size() != 1)
        return nullptr;
      return stablehlo::UniformDequantizeOp::create(builder, loc, resultType,
                                                    inputs[0]);
    });

    // Q: float -> quantized
    addTargetMaterialization([](OpBuilder &builder, Type resultType,
                                ValueRange inputs, Location loc) -> Value {
      if (inputs.size() != 1)
        return nullptr;
      return stablehlo::UniformQuantizeOp::create(builder, loc, resultType,
                                                  inputs[0]);
    });
  }
};

/// Turns float constants into quantized constants: the values are quantized
/// at compile time and stored as i8, so no Q op is needed in the IR.
class ConvertConstantOp : public OpConversionPattern<stablehlo::ConstantOp> {
public:
  ConvertConstantOp(const TypeConverter &typeConverter, MLIRContext *context)
      : OpConversionPattern(typeConverter, context, /*benefit=*/2) {}

  LogicalResult
  matchAndRewrite(stablehlo::ConstantOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto newType = dyn_cast_or_null<ShapedType>(
        getTypeConverter()->convertType(op.getType()));
    if (!newType || newType == op.getType())
      return failure(); // type has nothing to quantize (e.g. integer)

    auto denseAttr = dyn_cast<DenseElementsAttr>(op.getValue());
    if (!denseAttr)
      return failure(); // value not available (e.g. elided); QDQOpPattern
                        // handles it

    // FIXME: the scale and zero point come from the placeholder type; they
    // should come from the quantization parameters of this constant.
    auto qType = cast<quant::UniformQuantizedType>(newType.getElementType());
    quant::UniformQuantizedValueConverter converter(qType);
    DenseElementsAttr storage =
        denseAttr.mapValues(qType.getStorageType(), [&](const APFloat &value) {
          // Convert to f64 first: the converter's f32 -> i8 fast path builds
          // the APInt from a sign-extended value and asserts on negative
          // numbers.
          APFloat v = value;
          bool lossy;
          v.convert(APFloat::IEEEdouble(), APFloat::rmNearestTiesToEven,
                    &lossy);
          return converter.quantizeFloatToInt(v);
        });

    // values are stored as i8, the result type is the quantized type
    rewriter.replaceOpWithNewOp<stablehlo::ConstantOp>(
        op, newType, cast<ElementsAttr>(storage));
    return success();
  }
};

/// Wraps any op with DQ on its inputs and Q on its outputs. The op itself is
/// copied unchanged and keeps computing in float.
/// `created` stores what the pattern created, so legality does not convert it
/// again.
class QDQOpPattern : public ConversionPattern {
public:
  QDQOpPattern(const TypeConverter &typeConverter, MLIRContext *context,
               DenseSet<Operation *> &created)
      : ConversionPattern(typeConverter, MatchAnyOpTypeTag(), /*benefit=*/1,
                          context),
        created(created) {}

  LogicalResult
  matchAndRewrite(Operation *op, ArrayRef<Value> operands,
                  ConversionPatternRewriter &rewriter) const override {
    const TypeConverter *converter = getTypeConverter();
    Location loc = op->getLoc();

    // 1. Inputs: DQ. Function arguments are still float, so they get a Q first.
    SmallVector<Value> floatOperands;
    for (auto [original, converted] : llvm::zip(op->getOperands(), operands)) {
      Type originalType = original.getType();
      Type quantType = converter->convertType(originalType);
      if (!quantType || quantType == originalType) {
        // nothing to quantize (e.g. integer operand): keep it as is
        floatOperands.push_back(converted);
        continue;
      }

      Value quantValue = converted;
      if (converted.getType() == originalType) {
        quantValue = converter->materializeTargetConversion(
            rewriter, loc, quantType, converted);
        if (!quantValue)
          return failure();
        created.insert(quantValue.getDefiningOp());
      }

      Value dq = converter->materializeSourceConversion(
          rewriter, loc, originalType, quantValue);
      if (!dq)
        return failure();
      created.insert(dq.getDefiningOp());
      floatOperands.push_back(dq);
    }

    // 2. Copy of the op with the same float types; regions are moved unchanged.
    OperationState state(loc, op->getName(), floatOperands,
                         op->getResultTypes(), op->getAttrs(),
                         op->getSuccessors());
    for (unsigned i = 0; i < op->getNumRegions(); ++i)
      state.addRegion();

    Operation *newOp = rewriter.create(state);
    created.insert(newOp);
    for (auto [srcRegion, dstRegion] :
         llvm::zip(op->getRegions(), newOp->getRegions()))
      rewriter.inlineRegionBefore(srcRegion, dstRegion, dstRegion.end());

    // 3. Outputs: Q.
    SmallVector<Value> results;
    for (Value result : newOp->getResults()) {
      Type quantType = converter->convertType(result.getType());
      if (!quantType || quantType == result.getType()) {
        results.push_back(result);
        continue;
      }
      Value q = converter->materializeTargetConversion(rewriter, loc, quantType,
                                                       result);
      if (!q)
        return failure();
      created.insert(q.getDefiningOp());
      results.push_back(q);
    }

    rewriter.replaceOp(op, results);
    return success();
  }

private:
  DenseSet<Operation *> &created;
};

class InsertQDQPass : public impl::InsertQDQPassBase<InsertQDQPass> {
public:
  using Base::Base;

  void runOnOperation() override {
    func::FuncOp funcOp = getOperation();
    MLIRContext *ctx = &getContext();

    QuantizedTypeConverter typeConverter;
    DenseSet<Operation *> created;

    RewritePatternSet patterns(ctx);
    patterns.add<ConvertConstantOp>(typeConverter, ctx);
    patterns.add<QDQOpPattern>(typeConverter, ctx, created);

    ConversionTarget target(*ctx);

    // The function signature does not change (stays float)
    target.addLegalOp<func::FuncOp>();

    target.markUnknownOpDynamicallyLegal([&](Operation *op) {
      // Ops inside regions belong to their parent op and must keep its types
      if (!isa_and_nonnull<func::FuncOp>(op->getParentOp()))
        return true;

      // The pattern's copy is identical to the original op; without this
      // check it would be rewritten again, forever
      if (created.contains(op))
        return true;

      // Ops without float do not need QDQ
      return typeConverter.isLegal(op);
    });

    if (failed(applyPartialConversion(funcOp, target, std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace
} // namespace mlir::vishap
