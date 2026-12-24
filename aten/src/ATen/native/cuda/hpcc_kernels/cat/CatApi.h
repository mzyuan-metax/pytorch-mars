#pragma once

#include <ATen/core/IListRef.h>
#include <ATen/core/Tensor.h>
#include <c10/core/MemoryFormat.h>

namespace at::native::hpcc_cat {

void hpcc_cat_out_kernel_selector(
    const Tensor& result,
    const MaterializedITensorListRef& materialized,
    int64_t dim,
    bool all_contiguous,
    bool all_same_dtype,
    c10::MemoryFormat memory_format,
    bool all32BitIndexable,
    int nDims);

} // namespace at::native::hpcc_cat