#ifndef WARP_IR_TO_TRITON_GPU_H
#define WARP_IR_TO_TRITON_GPU_H

namespace mlir {
class ConversionTarget;
class RewritePatternSet;
class TypeConverter;

namespace triton::warp {
void populateWarpIRToTritonGPUPatterns(TypeConverter &typeConverter,
                                      RewritePatternSet &patterns,
                                      ConversionTarget &target);
} // namespace triton::warp
} // namespace mlir

#endif
