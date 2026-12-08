//===- WarpIROps.cpp - WarpIR operation implementations -------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements WarpIR operations with their verification logic.
//
//===----------------------------------------------------------------------===//

#include "mlir-ext/Dialect/WarpIR/IR/WarpIRDialect.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "triton/Tools/Sys/GetEnv.hpp"
#include "llvm/ADT/STLExtras.h"
#include <cstdint>

using namespace mlir;
using namespace mlir::triton::warp;
//===----------------------------------------------------------------------===//
// LoadOp
//===----------------------------------------------------------------------===//

void LoadOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  effects.emplace_back(MemoryEffects::Read::get(), &getPtrMutable(),
                       triton::GlobalMemory::get());
  if (getIsVolatile())
    effects.emplace_back(MemoryEffects::Write::get());
}

LogicalResult LoadOp::verify() {
  return success();
}

void StoreOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  if (isa<PtrType>(getPtr().getType())) {
    effects.emplace_back(MemoryEffects::Write::get(), &getPtrMutable());
    return;
  }
  effects.emplace_back(MemoryEffects::Write::get(), &getPtrMutable(),
                       triton::GlobalMemory::get());
}

LogicalResult StoreOp::verify() {
  if (isa<RegType>(getValue().getType()) || isa<PtrType>(getPtr().getType())) {
    if (!isa<RegType>(getValue().getType()) ||
        !isa<PtrType>(getPtr().getType()) || getMask())
      return emitOpError("expected a warp register and pointer for a legacy store");
    if (getDistributionAttr())
      return emitOpError("legacy stores use the layout attribute");
    return success();
  }

  if (getLayoutAttr())
    return emitOpError("tensor stores use the distribution attribute");

  auto valueType = dyn_cast<RankedTensorType>(getValue().getType());
  auto ptrType = dyn_cast<RankedTensorType>(getPtr().getType());
  if (!valueType || !ptrType || valueType.getRank() == 0 ||
      valueType.getShape() != ptrType.getShape() ||
      valueType.getEncoding() != ptrType.getEncoding())
    return emitOpError(
        "expected a value and pointer tensor with matching shape and encoding");

  auto pointer = dyn_cast<triton::PointerType>(ptrType.getElementType());
  if (!pointer || pointer.getAddressSpace() != 1 ||
      pointer.getPointeeType() != valueType.getElementType())
    return emitOpError("expected global pointers to the value element type");

  if (Value mask = getMask()) {
    auto maskType = dyn_cast<RankedTensorType>(mask.getType());
    if (!maskType || !maskType.getElementType().isInteger(1) ||
        maskType.getShape() != valueType.getShape() ||
        maskType.getEncoding() != valueType.getEncoding())
      return emitOpError("expected an i1 mask with matching shape and encoding");
  }
  return success();
}
LogicalResult ExpandDimsOp::verify() {
  return success();
}

LogicalResult BroadcastOp::verify() {
  return success();
}

LogicalResult RegToTensorOp::verify() {
  return success();
}

LogicalResult DistributionAttr::verify(
    function_ref<InFlightDiagnostic()> emitError,
    int64_t warpSize,
    ArrayRef<unsigned int> threadsPerWarp,
    ArrayRef<unsigned int> elementsPerThread,
    ArrayRef<unsigned int> order) {
  return success();
}


// LogicalResult MmaAttr::verify(
//     llvm::function_ref<mlir::InFlightDiagnostic()> emitError,
//     MmaKind kind,
//     llvm::ArrayRef<int64_t> instrShape,
//     MmaOperand operand,
//     int64_t elemBitWidth,
//     llvm::ArrayRef<int64_t> repeatOrder,
//     int64_t warpSize) {
//     return success();
// }