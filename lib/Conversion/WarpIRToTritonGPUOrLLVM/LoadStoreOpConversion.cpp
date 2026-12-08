#include "mlir-ext/Conversion/WarpIRToTritonGPUOrLLVM/WarpIRToTritonGPU.h"
#include "mlir-ext/Dialect/WarpIR/IR/WarpIRDialect.h"
#include "mlir/Transforms/DialectConversion.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"

#include <functional>
#include <numeric>

namespace mlir::triton::warp {
namespace {

static LogicalResult
checkDistribution(Operation *op, RankedTensorType type,
                  DistributionAttr distribution,
                  ConversionPatternRewriter &rewriter) {
  auto layout = type ? dyn_cast_or_null<gpu::BlockedEncodingAttr>(
                           type.getEncoding())
                     : gpu::BlockedEncodingAttr{};
  if (!layout || !distribution)
    return rewriter.notifyMatchFailure(op,
                                       "expected a blocked layout and warp distribution");
  auto threads = layout.getThreadsPerWarp();
  auto warpSize =
      std::accumulate(threads.begin(), threads.end(), 1, std::multiplies<>());
  if (distribution.getWarpSize() != warpSize ||
      distribution.getThreadsPerWarp() != threads ||
      distribution.getElementsPerThread() != layout.getSizePerThread() ||
      distribution.getOrder() != layout.getOrder())
    return rewriter.notifyMatchFailure(
        op, "warp distribution disagrees with TTGIR layout");
  return success();
}

class LoadOpConversion : public OpConversionPattern<warp::LoadOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(warp::LoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto resultType = dyn_cast_or_null<RankedTensorType>(
        getTypeConverter()->convertType(op.getResult()));
    if (failed(checkDistribution(op, resultType, op.getDistributionAttr(),
                                 rewriter)))
      return failure();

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

class StoreOpConversion : public OpConversionPattern<warp::StoreOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(warp::StoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto type = dyn_cast<RankedTensorType>(adaptor.getValue().getType());
    if (failed(checkDistribution(op, type, op.getDistributionAttr(), rewriter)))
      return failure();

    auto store = triton::StoreOp::create(
        rewriter, op.getLoc(), adaptor.getPtr(), adaptor.getValue(),
        adaptor.getMask(), op.getBoundaryCheckAttr(), op.getCacheAttr(),
        op.getEvictAttr());
    store->setDiscardableAttrs(op->getDiscardableAttrDictionary());
    if (auto attr = op.getIsVolatileAttr())
      store->setAttr("tt.is_volatile", attr);
    if (auto attr = op.getFlagtreeHintsAttr())
      store->setAttr("tt.flagtree_hints", attr);
    rewriter.eraseOp(op);
    return success();
  }
};

} // namespace

void populateWarpIRToTritonGPUPatterns(TypeConverter &typeConverter,
                                      RewritePatternSet &patterns,
                                      ConversionTarget &target) {
  target.addIllegalOp<warp::LoadOp, warp::StoreOp>();
  patterns.add<LoadOpConversion, StoreOpConversion>(typeConverter, patterns.getContext());
}

} // namespace mlir::triton::warp
