#include "mlir-ext/Conversion/WarpIRToTritonGPUOrLLVM/WarpIRToTritonGPU.h"
#include "mlir-ext/Dialect/WarpIR/IR/WarpIRDialect.h"
#include "mlir/Transforms/DialectConversion.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"

#include <functional>
#include <numeric>

namespace mlir::triton::warp {
namespace {

class LoadOpConversion : public OpConversionPattern<warp::LoadOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(warp::LoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto resultType = dyn_cast_or_null<RankedTensorType>(
        getTypeConverter()->convertType(op.getResult()));
    auto encoding = resultType
                        ? dyn_cast_or_null<gpu::BlockedEncodingAttr>(
                              resultType.getEncoding())
                        : gpu::BlockedEncodingAttr{};
    auto distribution = op.getDistributionAttr();
    if (!encoding || !distribution)
      return rewriter.notifyMatchFailure(op, "expected a distributed load");

    auto threads = encoding.getThreadsPerWarp();
    auto warpSize =
        std::accumulate(threads.begin(), threads.end(), 1, std::multiplies<>());
    if (distribution.getWarpSize() != warpSize ||
        distribution.getThreadsPerWarp() != threads ||
        distribution.getElementsPerThread() != encoding.getSizePerThread() ||
        distribution.getOrder() != encoding.getOrder())
      return rewriter.notifyMatchFailure(
          op, "warp distribution disagrees with TTGIR layout");

    auto load = triton::LoadOp::create(
        rewriter, op.getLoc(), resultType, adaptor.getPtr(), adaptor.getMask(),
        adaptor.getOther(), op.getBoundaryCheckAttr(), op.getPaddingAttr(),
        op.getCacheAttr(), op.getEvictAttr(), op.getIsVolatileAttr(),
        op.getFlagtreeHintsAttr());
    load->setDiscardableAttrs(op->getDiscardableAttrDictionary());
    rewriter.replaceOp(op, load.getResult());
    return success();
  }
};

} // namespace

void populateWarpIRToTritonGPUPatterns(TypeConverter &typeConverter,
                                      RewritePatternSet &patterns,
                                      ConversionTarget &target) {
  target.addIllegalOp<warp::LoadOp>();
  patterns.add<LoadOpConversion>(typeConverter, patterns.getContext());
}

} // namespace mlir::triton::warp
