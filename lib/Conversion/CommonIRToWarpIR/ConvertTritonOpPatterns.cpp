#include "mlir-ext/Conversion/CommonIRToWarpIR/Passes.h"
#include "mlir-ext/Dialect/WarpIR/IR/WarpIRDialect.h"
#include "mlir/IR/Attributes.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "mlir-ext/Dialect/CommonIR/IR/CommonIRDialect.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/LogicalResult.h"


namespace mlir {
namespace triton {
namespace warp {

using namespace mlir::triton;

class ExpandDimsOpConversionPattern
    : public OpConversionPattern<triton::ExpandDimsOp> {

public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(
      triton::ExpandDimsOp op,
      OpAdaptor adaptor,
      ConversionPatternRewriter &rewriter) const override {

    auto src = adaptor.getSrc();
  
    auto resultType =
        getTypeConverter()->convertType(op.getType());

    if (!resultType)
      return failure();

    auto newOp = rewriter.create<warp::ExpandDimsOp>(
        op.getLoc(), resultType, src, op.getAxisAttr()
    );
    rewriter.replaceOp(op, newOp->getResults());
    return success();
  }
};



class BroadcastOpConversionPattern
    : public OpConversionPattern<triton::BroadcastOp> {

public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(
      triton::BroadcastOp op,
      OpAdaptor adaptor,
      ConversionPatternRewriter &rewriter) const override {

    auto src = adaptor.getSrc();
  
    auto resultType =
        getTypeConverter()->convertType(op.getType());

    if (!resultType)
      return failure();

    auto newOp = rewriter.create<warp::BroadcastOp>(
        op.getLoc(), resultType, src
    );
    rewriter.replaceOp(op, newOp->getResults());
    return success();
  }
};


class MakeRangeOpConversionPattern : public OpConversionPattern<triton::MakeRangeOp> {
    using OpConversionPattern::OpConversionPattern;
    public:
    MakeRangeOpConversionPattern(TypeConverter &typeConverter, MLIRContext *context)
      : OpConversionPattern<triton::MakeRangeOp>(typeConverter, context){}
    
    LogicalResult
    matchAndRewrite(triton::MakeRangeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
        SmallVector<Type> retTypes;
        if (failed(this->getTypeConverter()->convertTypes(op->getResultTypes(),
                                                      retTypes)))
                return failure();
        auto resultTensorType = dyn_cast<RankedTensorType>(retTypes[0]);
        auto _prod = 1;
        for (auto dim : resultTensorType.getShape()) {
            _prod *= dim;
        }
        rewriter.modifyOpInPlace(op, [&]() {
            op.setEndAttr(rewriter.getI32IntegerAttr(_prod));
        });
        rewriter.replaceOpWithNewOp<triton::MakeRangeOp>(op, retTypes, adaptor.getOperands(),
                                    op->getAttrs());
        return success();
    }
};

static void replaceWithWarpLoad(RewriterBase &rewriter, triton::LoadOp op,
                                Type resultType, Value ptr, Value mask,
                                Value other, DistributionAttr distribution) {
  auto load = warp::LoadOp::create(
      rewriter, op.getLoc(), resultType, ptr, mask, other,
      op.getBoundaryCheckAttr(), op.getPaddingAttr(), op.getCacheAttr(),
      op.getEvictAttr(), op.getIsVolatileAttr(), op.getFlagtreeHintsAttr(),
      distribution);
  load->setDiscardableAttrs(op->getDiscardableAttrDictionary());
  rewriter.replaceOp(op, load.getResult());
}

static void replaceWithWarpStore(RewriterBase &rewriter, triton::StoreOp op,
                                 DistributionAttr distribution) {
  auto store = warp::StoreOp::create(
      rewriter, op.getLoc(), op.getValue(), op.getPtr(), op.getMask(),
      op.getBoundaryCheckAttr(), op.getCacheAttr(), op.getEvictAttr(),
      op->getAttrOfType<BoolAttr>("tt.is_volatile"),
      op->getAttrOfType<StringAttr>("tt.flagtree_hints"), distribution,
      /*layout=*/nullptr);
  store->setDiscardableAttrs(op->getDiscardableAttrDictionary());
  rewriter.eraseOp(op);
}

void convertTritonOpsProgressively(ModuleOp module, int numWarps,
                                   int threadsPerWarp, int numCTAs) {
  IRRewriter rewriter(module.getContext());
  auto getDistribution = [&](Type valueType, Value ptr) -> DistributionAttr {
    auto type = dyn_cast<RankedTensorType>(valueType);
    auto pointers = dyn_cast<RankedTensorType>(ptr.getType());
    if (!type || type.getRank() == 0 || type.getEncoding() || !pointers ||
        pointers.getEncoding())
      return {};
    auto pointer = dyn_cast<triton::PointerType>(pointers.getElementType());
    constexpr int globalAddressSpace = 1;
    if (!pointer || pointer.getAddressSpace() != globalAddressSpace)
      return {};
    return inferDistribution(module.getContext(), type.getShape(), numWarps,
                             threadsPerWarp, numCTAs);
  };

  // Preserve the full tile and its SSA types until the TTGIR conversion.
  module.walk([&](Operation *op) {
    rewriter.setInsertionPoint(op);
    if (auto load = dyn_cast<triton::LoadOp>(op)) {
      if (auto dist = getDistribution(load.getType(), load.getPtr()))
        replaceWithWarpLoad(rewriter, load, load.getType(), load.getPtr(),
                            load.getMask(), load.getOther(), dist);
    } else if (auto store = dyn_cast<triton::StoreOp>(op)) {
      if (auto dist = getDistribution(store.getValue().getType(), store.getPtr()))
        replaceWithWarpStore(rewriter, store, dist);
    }
  });
}

class LoadOpConversionPattern : public OpConversionPattern<triton::LoadOp> {
  using OpConversionPattern::OpConversionPattern;
  public:
 
  LoadOpConversionPattern(TypeConverter &typeConverter, MLIRContext *context)
      : OpConversionPattern<triton::LoadOp>(typeConverter, context) {}

  LogicalResult
  matchAndRewrite(triton::LoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type resultType = getTypeConverter()->convertType(op.getType());
    if (!resultType)
      return failure();
    replaceWithWarpLoad(rewriter, op, resultType, adaptor.getPtr(),
                        adaptor.getMask(), adaptor.getOther(), {});
    return success();
}
};

void populateTritonPatterns(RewritePatternSet &patterns,
                            TypeConverter &typeConverter, 
                            int numWarps, int threadsPerWarp, int numCTAs){
    MLIRContext *context = patterns.getContext();
    patterns.add<LoadOpConversionPattern, MakeRangeOpConversionPattern, 
                 ExpandDimsOpConversionPattern, BroadcastOpConversionPattern>(typeConverter,context);

}
} // namespace warp
} // namespace triton
} // namespace mlir