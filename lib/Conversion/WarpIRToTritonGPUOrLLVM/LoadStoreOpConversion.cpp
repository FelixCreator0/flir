#include "mlir-ext/Conversion/WarpIRToTritonGPUOrLLVM/WarpIRToLLVM.h"
#include "mlir-ext/Dialect/WarpIR/IR/WarpIRLayout.h"

namespace mlir::triton::warp {
namespace {

template <typename Op>
class MemoryOpConversion : public ConvertOpToLLVMPattern<Op> {
  using Adaptor = typename Op::Adaptor;
  using Lower = std::function<LogicalResult(
      Op, Adaptor, ConversionPatternRewriter &)>;

public:
  MemoryOpConversion(LLVMTypeConverter &converter, PatternBenefit benefit,
                     Lower lower)
      : ConvertOpToLLVMPattern<Op>(converter, benefit),
        lower(std::move(lower)) {}

  LogicalResult
  matchAndRewrite(Op op, Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto pointer = dyn_cast<RankedTensorType>(op.getPtr().getType());
    auto layout = pointer ? dyn_cast_or_null<gpu::BlockedEncodingAttr>(
                                pointer.getEncoding())
                          : gpu::BlockedEncodingAttr{};
    if (!layout || llvm::any_of(layout.getWarpsPerCTA(),
                               [](unsigned count) { return count != 1; }))
      return rewriter.notifyMatchFailure(
          op, "expected the single-warp GPU layout on the pointer tensor");
    return lower(op, adaptor, rewriter);
  }

private:
  Lower lower;
};

} // namespace

void addWarpTensorToLLVMTypeConversion(LLVMTypeConverter &converter) {
  converter.addConversion(
      [&converter](RankedTensorType type) -> std::optional<Type> {
        auto layout = dyn_cast_or_null<DistributionAttr>(type.getEncoding());
        if (!layout)
          return std::nullopt;
        auto blocked = type.cloneWithEncoding(asBlockedEncoding(layout));
        Type element = converter.convertType(type.getElementType());
        if (!element)
          return Type{};
        SmallVector<Type> fields(gpu::getTotalElemsPerThread(blocked), element);
        return LLVM::LLVMStructType::getLiteral(type.getContext(), fields);
      });
}

void populateWarpIRToLLVMMemoryPatterns(LLVMTypeConverter &converter,
                                        RewritePatternSet &patterns,
                                        PatternBenefit benefit,
                                        LowerWarpLoad lowerLoad,
                                        LowerWarpStore lowerStore) {
  patterns.add<MemoryOpConversion<LoadOp>>(converter, benefit,
                                           std::move(lowerLoad));
  patterns.add<MemoryOpConversion<StoreOp>>(converter, benefit,
                                            std::move(lowerStore));
}

} // namespace mlir::triton::warp
