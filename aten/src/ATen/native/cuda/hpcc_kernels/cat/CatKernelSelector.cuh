#pragma once

#include <ATen/Context.h>
#include <ATen/Dispatch.h>
#include <ATen/Dispatch_v2.h>
#include <ATen/core/IListRef.h>
#include <ATen/core/ScalarType.h>
#include <ATen/core/Tensor.h>
#include <ATen/cuda/detail/IndexUtils.cuh>
#include <ATen/native/cuda/hpcc_kernels/cat/CatDefault.cuh>

#include <limits>
#include <sstream>
#include <string>
namespace at::native::hpcc_cat {

using at::MaterializedITensorListRef;
using at::Tensor;

enum class TuningStatus {
  OK,
  UNSUPPORTED,
};

struct HpccCatRuntimeContext {
  Tensor result;
  MaterializedITensorListRef inputs;
  int dim;
  int nDims;
  bool all_contiguous;
  bool all_same_dtype;
  bool all32BitIndexable;
  c10::MemoryFormat memory_format;
};

enum class HpccCatKernelId {
  kHpccContigNoPwVec8,
  kHpccContigNoPwVec4,
  kHpccContigNoPwVec2,
  kHpccAdaptVec4,
  kHpccBasic,
  kHpccNonContigLastDimVec8,

  kGenericVectorizedContig,
  kGenericContig,
  kGenericNonContig,
};

bool can_tunable_path_supported(const HpccCatRuntimeContext& ctx) {
  return  (ctx.inputs.size() > 1 && ctx.inputs.size() <= CAT_ARRAY_BATCH_SIZE) &&
          (ctx.nDims >= 1 && ctx.nDims <= CAT_ARRAY_MAX_INPUT_DIMS) &&
          (at::cuda::detail::canUse32BitIndexMath(ctx.result) && ctx.all32BitIndexable) &&
          ctx.all_same_dtype;
}

int normalize_hpcc_cat_dim(int dim, int nDims, c10::MemoryFormat memory_format) {
  if (memory_format == c10::MemoryFormat::Contiguous) {
    return dim;
  }
  switch (dim) {
    case 0:
      return dim;
    case 1:
      return nDims - dim;
    default:
      return dim - 1;
  }
}

uint64_t hpcc_cat_product_range(c10::IntArrayRef sizes, int64_t begin, int64_t end) {
  uint64_t product = 1;
  for (int64_t dim = begin; dim < end; ++dim) {
    product *= static_cast<uint64_t>(std::max<int64_t>(sizes[dim], 1));
  }
  return product;
}

int hpcc_cat_bucket_log2(uint64_t value) {
  if (value == 0) {
    return 0;
  }
  int bucket = 0;
  while (value > 1) {
    value >>= 1;
    ++bucket;
  }
  return bucket;
}

int hpcc_cat_bucket_num_inputs(size_t num_inputs) {
  if (num_inputs <= 4) {
    return static_cast<int>(num_inputs);
  }
  if (num_inputs <= 8) {
    return 8;
  }
  if (num_inputs <= 16) {
    return 16;
  }
  if (num_inputs <= 32) {
    return 32;
  }
  if (num_inputs <= 64) {
    return 64;
  }
  return 128;
}

bool hpcc_cat_is_half_like(c10::ScalarType scalar_type) {
  return scalar_type == at::ScalarType::Half ||
      scalar_type == at::ScalarType::BFloat16;
}

bool hpcc_cat_is_float_or_half_like(c10::ScalarType scalar_type) {
  return scalar_type == at::ScalarType::Float ||
      scalar_type == at::ScalarType::Half ||
      scalar_type == at::ScalarType::BFloat16;
}


// Byte-based divisibility uses the same convention as the element-count mask:
// the implicit baseline is 1 byte, and explicit bits start from 2/4/8/16/32 bytes.
int hpcc_cat_divisible_by_2_4_8_16_32_bytes_mask(uint64_t bytes) {
  int mask = 0;
  if (bytes % 2 == 0) {
    mask |= 1;
  }
  if (bytes % 4 == 0) {
    mask |= 2;
  }
  if (bytes % 8 == 0) {
    mask |= 4;
  }
  if (bytes % 16 == 0) {
    mask |= 8;
  }
  if (bytes % 32 == 0) {
    mask |= 16;
  }
  return mask;
}

int hpcc_cat_thread_tile_div_mask(uint64_t output_numel) {
  int mask = 0;
  const uint64_t tile = static_cast<uint64_t>(num_threads_per_block_no_partial);
  if (output_numel % tile == 0) {
    mask |= 1;
  }
  if (output_numel % (tile * 2) == 0) {
    mask |= 2;
  }
  if (output_numel % (tile * 4) == 0) {
    mask |= 4;
  }
  if (output_numel % (tile * 8) == 0) {
    mask |= 8;
  }
  return mask;
}

uint64_t hpcc_cat_exact_product_range(c10::IntArrayRef sizes, int64_t begin, int64_t end) {
  uint64_t product = 1;
  for (int64_t dim = begin; dim < end; ++dim) {
    const auto size = sizes[dim];
    if (size == 0) {
      return 0;
    }
    product *= static_cast<uint64_t>(size);
  }
  return product;
}

struct HpccCatKeyInfo {
  // Data type bit-width, 16 for fp16/bf16.
  int dtype_bits = 0;

  // tensor total dims
  int ndims = 0;
  // at dim after memory-format normalization.
  int normalized_dim = 0;

  // Bucketized input count
  int num_inputs_bucket = 0;

  bool all_contiguous = false;

  // Output/input pointer alignmen shared by the HPCC paths here.
  bool output_aligned4 = false;
  bool input_aligned4 = false;

  // The generic vectorized path requires 16-byte alignment. Keep it here.
  bool output_aligned16 = false;
  bool input_aligned16 = false;

  // generic kernels are skipped when all inputs is empty.
  bool has_non_empty_input = false;

  // element-count divisibility for all inputs. 
  // Bit 0/1/2 represent 2/4/8 divisible respectively.
  int input_numel_div_mask = 0;

  // Bit 0/1/2/3/4 mean divisible by 2/4/8/16/32 bytes respectively.
  int input_slice_bytes_div_mask = 0;
  int output_slice_bytes_div_mask = 0;

  // output.numel divisibility against the no-partial-write thread tile.
  // Bit 0/1/2/3 mean divisible by tile*1/tile*2/tile*4/tile*8 respectively.
  int thread_tile_div_mask = 0;

  // Coarse performance buckets.
  int out_numel_bucket = 0;
  int max_input_bucket = 0;
  int outer_bucket = 0;
  int slice_bucket = 0;
  int skew_bucket = 0;

  int dtype_bytes() const {
    return dtype_bits / 8;
  }

  bool is_output_aligned4() const {
    return output_aligned4;
  }

  bool are_inputs_aligned4() const {
    return input_aligned4;
  }

  bool is_output_aligned16() const {
    return output_aligned16;
  }

  bool are_inputs_aligned16() const {
    return input_aligned16;
  }

  bool has_non_empty_inputs() const {
    return has_non_empty_input;
  }

  bool input_numel_divisible_by(int divisor) const {
    switch (divisor) {
      case 2:
        return (input_numel_div_mask & 1) != 0;
      case 4:
        return (input_numel_div_mask & 2) != 0;
      case 8:
        return (input_numel_div_mask & 4) != 0;
      default:
        return divisor == 1;
    }
  }

  bool input_slice_bytes_divisible_by(int divisor) const {
    switch (divisor) {
      case 2:
        return (input_slice_bytes_div_mask & 1) != 0;
      case 4:
        return (input_slice_bytes_div_mask & 2) != 0;
      case 8:
        return (input_slice_bytes_div_mask & 4) != 0;
      case 16:
        return (input_slice_bytes_div_mask & 8) != 0;
      case 32:
        return (input_slice_bytes_div_mask & 16) != 0;
      default:
        return divisor == 1;
    }
  }

  bool output_slice_bytes_divisible_by(int divisor) const {
    switch (divisor) {
      case 2:
        return (output_slice_bytes_div_mask & 1) != 0;
      case 4:
        return (output_slice_bytes_div_mask & 2) != 0;
      case 8:
        return (output_slice_bytes_div_mask & 4) != 0;
      case 16:
        return (output_slice_bytes_div_mask & 8) != 0;
      case 32:
        return (output_slice_bytes_div_mask & 16) != 0;
      default:
        return divisor == 1;
    }
  }

  bool input_slice_supports_vec(int vec) const {
    return input_slice_bytes_divisible_by(vec * dtype_bytes());
  }

  bool output_slice_supports_vec(int vec) const {
    return output_slice_bytes_divisible_by(vec * dtype_bytes());
  }

  bool output_tile_divisible_by_vec(int vec) const {
    switch (vec) {
      case 1:
        return (thread_tile_div_mask & 1) != 0;
      case 2:
        return (thread_tile_div_mask & 2) != 0;
      case 4:
        return (thread_tile_div_mask & 4) != 0;
      case 8:
        return (thread_tile_div_mask & 8) != 0;
      default:
        return false;
    }
  }
};

HpccCatKeyInfo build_hpcc_cat_key_info_base(const HpccCatRuntimeContext& ctx) {
  HpccCatKeyInfo info;
  info.dtype_bits = static_cast<int>(ctx.result.element_size() * 8);
  info.ndims = static_cast<int>(ctx.result.dim());
  info.normalized_dim = normalize_hpcc_cat_dim(ctx.dim, ctx.nDims, ctx.memory_format);
  info.num_inputs_bucket = hpcc_cat_bucket_num_inputs(ctx.inputs.size());
  info.all_contiguous = ctx.all_contiguous;
  return info;
}

bool hpcc_cat_all_inputs_aligned_to(const HpccCatRuntimeContext& ctx, uint64_t alignment) {
  for (const Tensor& input : ctx.inputs) {
    if (reinterpret_cast<uint64_t>(input.data_ptr()) % alignment != 0) {
      return false;
    }
  }
  return true;
}

bool hpcc_cat_all_inputs_numel_divisible_by(const HpccCatRuntimeContext& ctx, int divisor) {
  for (const Tensor& input : ctx.inputs) {
    if (input.numel() % divisor != 0) {
      return false;
    }
  }
  return true;
}

bool hpcc_cat_all_input_slices_divisible_by(const HpccCatRuntimeContext& ctx, int normalized_dim, int divisor) {
  for (const Tensor& input : ctx.inputs) {
    uint64_t slice = 1;
    for (int dim = normalized_dim; dim < ctx.nDims; ++dim) {
      slice *= static_cast<uint64_t>(std::max<int64_t>(input.size(dim), 1));
    }
    if (slice % divisor != 0) {
      return false;
    }
  }
  return true;
}

// TODO: may be using number of elements to decide vec
bool hpcc_cat_all_input_slice_bytes_divisible_by(const HpccCatRuntimeContext& ctx, int normalized_dim, int byte_divisor) {
  const uint64_t element_size = static_cast<uint64_t>(ctx.result.element_size());
  for (const Tensor& input : ctx.inputs) {
    uint64_t slice_elems = 1;
    for (int dim = normalized_dim; dim < ctx.nDims; ++dim) {
      slice_elems *= static_cast<uint64_t>(std::max<int64_t>(input.size(dim), 1));
    }
    if ((slice_elems * element_size) % static_cast<uint64_t>(byte_divisor) != 0) {
      return false;
    }
  }
  return true;
}

bool hpcc_cat_all_concat_dims_divisible_by(const HpccCatRuntimeContext& ctx, int divisor) {
  for (const Tensor& input : ctx.inputs) {
    if (input.size(ctx.dim) % divisor != 0) {
      return false;
    }
  }
  return true;
}

bool hpcc_cat_has_non_empty_input(const HpccCatRuntimeContext& ctx) {
  for (const Tensor& input : ctx.inputs) {
    if (input.numel() > 0) {
      return true;
    }
  }
  return false;
}

int32_t hpcc_cat_max_input_numel(const HpccCatRuntimeContext& ctx) {
  int32_t max_input_numel = 0;
  for (const Tensor& input : ctx.inputs) {
    max_input_numel = std::max<int32_t>(max_input_numel, static_cast<int32_t>(input.numel()));
  }
  return max_input_numel;
}

uint64_t hpcc_cat_min_input_numel(const HpccCatRuntimeContext& ctx) {
  uint64_t min_input_numel = std::numeric_limits<uint64_t>::max();
  for (const Tensor& input : ctx.inputs) {
    min_input_numel = std::min<uint64_t>(
        min_input_numel,
        static_cast<uint64_t>(std::max<int64_t>(input.numel(), 1)));
  }
  return min_input_numel == std::numeric_limits<uint64_t>::max() ? 1 : min_input_numel;
}

bool can_launch_hpcc_ctg_basic(const HpccCatRuntimeContext& ctx) {
  return  (ctx.inputs.size() > 1 && ctx.inputs.size() <= CAT_ARRAY_BATCH_SIZE) &&
          (ctx.nDims >= 1 && ctx.nDims <= CAT_ARRAY_MAX_INPUT_DIMS) &&
          (at::cuda::detail::canUse32BitIndexMath(ctx.result) && ctx.all32BitIndexable) &&
          ctx.all_contiguous &&
          ctx.all_same_dtype;
}

bool can_launch_hpcc_ctg_nopw(const HpccCatRuntimeContext& ctx,  const HpccCatKeyInfo& key_info, int vec_width) {
  if ((ctx.inputs.size() > 1 && ctx.inputs.size() <= CAT_ARRAY_BATCH_SIZE) &&
      (ctx.nDims >= 1 && ctx.nDims <= CAT_ARRAY_MAX_INPUT_DIMS) &&
      (at::cuda::detail::canUse32BitIndexMath(ctx.result) && ctx.all32BitIndexable) &&
      ctx.all_contiguous &&
      ctx.all_same_dtype &&
      (ctx.memory_format == c10::MemoryFormat::Contiguous || ctx.memory_format == c10::MemoryFormat::ChannelsLast || ctx.memory_format == c10::MemoryFormat::ChannelsLast3d)) {
    switch (vec_width) {
      case 1:
        return key_info.output_tile_divisible_by_vec(1);
      case 8:
        return key_info.is_output_aligned4() &&
            key_info.are_inputs_aligned4() &&
            key_info.output_tile_divisible_by_vec(8) &&
            key_info.input_slice_supports_vec(8) &&
            hpcc_cat_is_half_like(ctx.result.scalar_type());
      case 4:
        return key_info.is_output_aligned4() &&
            key_info.are_inputs_aligned4() &&
            key_info.output_tile_divisible_by_vec(4) &&
            key_info.input_slice_supports_vec(4) &&
            hpcc_cat_is_float_or_half_like(ctx.result.scalar_type());
      case 2:
        return key_info.is_output_aligned4() &&
            key_info.are_inputs_aligned4() &&
            key_info.output_tile_divisible_by_vec(2) &&
            key_info.input_slice_supports_vec(2) &&
            hpcc_cat_is_float_or_half_like(ctx.result.scalar_type());
      default:
        return false;
    }
  }
  return false;
}

bool can_launch_hpcc_ctg_adapt(const HpccCatRuntimeContext& ctx, const HpccCatKeyInfo& key_info, int vec_width) {
 if ((ctx.inputs.size() > 1 && ctx.inputs.size() <= CAT_ARRAY_BATCH_SIZE) &&
     (ctx.nDims >= 1 && ctx.nDims <= CAT_ARRAY_MAX_INPUT_DIMS) &&
     (at::cuda::detail::canUse32BitIndexMath(ctx.result) && ctx.all32BitIndexable) &&
     ctx.all_contiguous &&
     ctx.all_same_dtype &&
     (ctx.memory_format == c10::MemoryFormat::Contiguous || ctx.memory_format == c10::MemoryFormat::ChannelsLast || ctx.memory_format == c10::MemoryFormat::ChannelsLast3d)) {
    switch (vec_width) {
    case 1:
        return key_info.are_inputs_aligned4();
      case 2:
        return key_info.are_inputs_aligned4() && key_info.input_numel_divisible_by(2);
      case 4:
        return key_info.are_inputs_aligned4() && key_info.input_numel_divisible_by(4);
      case 8:
        return key_info.are_inputs_aligned4() && key_info.input_numel_divisible_by(8);
      default:
        return false;
    }
  }
  return false;
}

// TODO: refactor from key.
bool can_launch_hpcc_noncontig_lastdim(const HpccCatRuntimeContext& ctx, int vec_width) {
  if ((ctx.inputs.size() > 1 && ctx.inputs.size() <= CAT_ARRAY_BATCH_SIZE) &&
      (ctx.nDims >= 1 && ctx.nDims <= CAT_ARRAY_MAX_INPUT_DIMS &&  ctx.result.dim() <= CAT_ARRAY_MAX_INPUT_DIMS) &&
      (at::cuda::detail::canUse32BitIndexMath(ctx.result) && ctx.all32BitIndexable) &&
      !ctx.all_contiguous &&
      ctx.all_same_dtype &&
      ctx.memory_format == c10::MemoryFormat::Contiguous) {

    if (vec_width == 8) {
      return hpcc_cat_is_half_like(ctx.result.scalar_type()) &&
          ctx.dim == ctx.nDims - 1 &&
          reinterpret_cast<uint64_t>(ctx.result.data_ptr()) % 4 == 0 &&
          ctx.result.numel() % (num_threads_per_block_no_partial * 8) == 0 &&
          hpcc_cat_all_concat_dims_divisible_by(ctx, 8);
    }
    if (vec_width == 4) {
      return hpcc_cat_is_float_or_half_like(ctx.result.scalar_type()) &&
          ctx.dim == ctx.nDims - 1 &&
          reinterpret_cast<uint64_t>(ctx.result.data_ptr()) % 4 == 0 &&
          ctx.result.numel() % (num_threads_per_block_no_partial * 4) == 0 &&
          hpcc_cat_all_concat_dims_divisible_by(ctx, 4);
    }
    if (vec_width == 2) {
      return hpcc_cat_is_float_or_half_like(ctx.result.scalar_type()) &&
          ctx.dim == ctx.nDims - 1 &&
          reinterpret_cast<uint64_t>(ctx.result.data_ptr()) % 4 == 0 &&
          ctx.result.numel() % (num_threads_per_block_no_partial * 2) == 0 &&
          hpcc_cat_all_concat_dims_divisible_by(ctx, 2);
    }
    if (vec_width == 1) {
      return hpcc_cat_is_float_or_half_like(ctx.result.scalar_type()) &&
          ctx.dim == ctx.nDims - 1 &&
          reinterpret_cast<uint64_t>(ctx.result.data_ptr()) % 4 == 0 &&
          ctx.result.numel() % (num_threads_per_block_no_partial) == 0;
    }
  }
  return false;
}

// Populate the key from raw runtime properties in ctx. These fields describe
// what the case is capable of, not which candidate eventually wins tuning.
void populate_hpcc_cat_key_features(const HpccCatRuntimeContext& ctx,  HpccCatKeyInfo& key_info) {
  key_info.output_aligned4 = reinterpret_cast<uint64_t>(ctx.result.data_ptr()) % 4 == 0;
  key_info.input_aligned4 = hpcc_cat_all_inputs_aligned_to(ctx, 4);
  key_info.output_aligned16 = reinterpret_cast<uint64_t>(ctx.result.data_ptr()) % 16 == 0;
  key_info.input_aligned16 = hpcc_cat_all_inputs_aligned_to(ctx, 16);
  key_info.has_non_empty_input = hpcc_cat_has_non_empty_input(ctx);
  key_info.input_numel_div_mask = 0;
  if (hpcc_cat_all_inputs_numel_divisible_by(ctx, 2)) {
    key_info.input_numel_div_mask |= 1;
  }
  if (hpcc_cat_all_inputs_numel_divisible_by(ctx, 4)) {
    key_info.input_numel_div_mask |= 2;
  }
  if (hpcc_cat_all_inputs_numel_divisible_by(ctx, 8)) {
    key_info.input_numel_div_mask |= 4;
  }
  key_info.input_slice_bytes_div_mask = 0;
  if (hpcc_cat_all_input_slice_bytes_divisible_by(ctx, key_info.normalized_dim, 2)) {
    key_info.input_slice_bytes_div_mask |= 1;
  }
  if (hpcc_cat_all_input_slice_bytes_divisible_by(ctx, key_info.normalized_dim, 4)) {
    key_info.input_slice_bytes_div_mask |= 2;
  }
  if (hpcc_cat_all_input_slice_bytes_divisible_by(ctx, key_info.normalized_dim, 8)) {
    key_info.input_slice_bytes_div_mask |= 4;
  }
  if (hpcc_cat_all_input_slice_bytes_divisible_by(ctx, key_info.normalized_dim, 16)) {
    key_info.input_slice_bytes_div_mask |= 8;
  }
  if (hpcc_cat_all_input_slice_bytes_divisible_by(ctx, key_info.normalized_dim, 32)) {
    key_info.input_slice_bytes_div_mask |= 16;
  }
  const uint64_t output_slice_elems = hpcc_cat_exact_product_range(ctx.result.sizes(), key_info.normalized_dim, ctx.result.dim());
  key_info.output_slice_bytes_div_mask = hpcc_cat_divisible_by_2_4_8_16_32_bytes_mask(output_slice_elems * static_cast<uint64_t>(ctx.result.element_size()));
  key_info.thread_tile_div_mask = hpcc_cat_thread_tile_div_mask(static_cast<uint64_t>(ctx.result.numel()));
}

void populate_hpcc_cat_key_buckets(const HpccCatRuntimeContext& ctx, HpccCatKeyInfo& key_info) {
  const uint64_t out_numel = static_cast<uint64_t>(ctx.result.numel());
  const uint64_t max_input_numel = static_cast<uint64_t>(std::max<int32_t>(hpcc_cat_max_input_numel(ctx), 1));
  const uint64_t min_input_numel = hpcc_cat_min_input_numel(ctx);
  const uint64_t outer_elems = hpcc_cat_product_range(ctx.result.sizes(), 0, key_info.normalized_dim);
  const uint64_t slice_elems = hpcc_cat_product_range(ctx.result.sizes(), key_info.normalized_dim, ctx.result.dim());
  const uint64_t skew_ratio = (max_input_numel + min_input_numel - 1) / min_input_numel;
  key_info.out_numel_bucket = hpcc_cat_bucket_log2(out_numel);
  key_info.max_input_bucket = hpcc_cat_bucket_log2(max_input_numel);
  key_info.outer_bucket = hpcc_cat_bucket_log2(outer_elems);
  key_info.slice_bucket = hpcc_cat_bucket_log2(slice_elems);
  key_info.skew_bucket = hpcc_cat_bucket_log2(skew_ratio);
}

HpccCatKeyInfo build_hpcc_cat_key_info(const HpccCatRuntimeContext& ctx) {
  HpccCatKeyInfo info = build_hpcc_cat_key_info_base(ctx);
  populate_hpcc_cat_key_features(ctx, info);
  populate_hpcc_cat_key_buckets(ctx, info);
  return info;
}

inline void hash_combine(std::size_t& seed, std::size_t value) {
  seed ^= value + 0x9e3779b9 + (seed << 6) + (seed >> 2);
}

template<typename T>
inline void hash_combine(std::size_t& seed, const T& v) {
  hash_combine(seed, std::hash<T>{}(v));
}

inline void hash_combine(std::size_t& seed, const char* v) {
  hash_combine(seed, std::hash<std::string>{}(v));
}

uint64_t build_hpcc_cat_kernel_signature(const HpccCatKeyInfo& key_info) {
  uint64_t seed = 0;
  hash_combine(seed, key_info.dtype_bits);
  hash_combine(seed, key_info.ndims);
  hash_combine(seed, key_info.normalized_dim);
  hash_combine(seed, key_info.num_inputs_bucket);
  hash_combine(seed, key_info.all_contiguous);
  hash_combine(seed, key_info.output_aligned4);
  hash_combine(seed, key_info.input_aligned4);

  hash_combine(seed, key_info.output_aligned16);
  hash_combine(seed, key_info.input_aligned16);
  hash_combine(seed, key_info.has_non_empty_input);

  hash_combine(seed, key_info.input_numel_div_mask);
  hash_combine(seed, key_info.input_slice_bytes_div_mask);
  hash_combine(seed, key_info.output_slice_bytes_div_mask);
  hash_combine(seed, key_info.thread_tile_div_mask);

  hash_combine(seed, key_info.out_numel_bucket);
  hash_combine(seed, key_info.max_input_bucket);
  hash_combine(seed, key_info.outer_bucket);
  hash_combine(seed, key_info.slice_bucket);
  hash_combine(seed, key_info.skew_bucket);
  return seed;
  // candidate_class
  //     << "db=" << key_info.dtype_bits
  //     << "|nd=" << key_info.ndims
  //     << "|cd=" << key_info.normalized_dim
  //     << "|ni=" << key_info.num_inputs_bucket
  //     << "|ctg=" << (key_info.all_contiguous ? 1 : 0)
  //     << "|oa4=" << (key_info.output_aligned4 ? 1 : 0)
  //     << "|ia4=" << (key_info.input_aligned4 ? 1 : 0)
  //     << "|oa16=" << (key_info.output_aligned16 ? 1 : 0)
  //     << "|ia16=" << (key_info.input_aligned16 ? 1 : 0)
  //     << "|nei=" << (key_info.has_non_empty_input ? 1 : 0)
  //     << "|inm=" << key_info.input_numel_div_mask
  //     << "|isb=" << key_info.input_slice_bytes_div_mask
  //     << "|osb=" << key_info.output_slice_bytes_div_mask
  //     << "|thr=" << key_info.thread_tile_div_mask;

  // std::ostringstream perf_class;
  // perf_class
  //     << "out=" << key_info.out_numel_bucket
  //     << "|max=" << key_info.max_input_bucket
  //     << "|outer=" << key_info.outer_bucket
  //     << "|sl=" << key_info.slice_bucket
  //     << "|sk=" << key_info.skew_bucket;
  // return candidate_class.str() + "|" + perf_class.str();
}

void hpcc_cat_append_int_array_key(std::ostringstream& stream, c10::IntArrayRef values) {
  if (values.empty()) {
    stream << "scalar";
    return;
  }
  for (size_t index = 0; index < values.size(); ++index) {
    if (index > 0) {
      stream << 'x';
    }
    stream << values[index];
  }
}

void hpcc_cat_append_tensor_shape_stride_key(std::ostringstream& stream, const Tensor& tensor) {
  hpcc_cat_append_int_array_key(stream, tensor.sizes());
  stream << '@';
  hpcc_cat_append_int_array_key(stream, tensor.strides());
}

// TODO: refactor. Now  unusable
uint64_t build_hpcc_cat_kernel_signature_exact_raw(
    const HpccCatRuntimeContext& ctx,
    const HpccCatKeyInfo& key_info) {
  std::ostringstream signature;
  signature
      << "sig=exact_raw_v1"
      << "|db=" << key_info.dtype_bits
      << "|nd=" << key_info.ndims
      << "|cd=" << key_info.normalized_dim
      << "|ni=" << ctx.inputs.size()
      << "|ctg=" << (key_info.all_contiguous ? 1 : 0)
      << "|oa4=" << (key_info.output_aligned4 ? 1 : 0)
      << "|ia4=" << (key_info.input_aligned4 ? 1 : 0)
      << "|oa16=" << (key_info.output_aligned16 ? 1 : 0)
      << "|ia16=" << (key_info.input_aligned16 ? 1 : 0)
      << "|nei=" << (key_info.has_non_empty_input ? 1 : 0)
      << "|inm=" << key_info.input_numel_div_mask
      << "|isb=" << key_info.input_slice_bytes_div_mask
      << "|osb=" << key_info.output_slice_bytes_div_mask
      << "|thr=" << key_info.thread_tile_div_mask
      << "|out=";
  hpcc_cat_append_tensor_shape_stride_key(signature, ctx.result);
  signature << "|in=";
  for (size_t index = 0; index < ctx.inputs.size(); ++index) {
    if (index > 0) {
      signature << ';';
    }
    hpcc_cat_append_tensor_shape_stride_key(signature, ctx.inputs[index].get());
  }
  // return signature.str();
  return 0;
}

template <typename scalar_t, int batch_size, int stride_size, int Vec>
TuningStatus launch_hpcc_ctg_nopw_any_kernel(const HpccCatRuntimeContext& ctx, const HpccCatKeyInfo& key_info) {
  if(!can_launch_hpcc_ctg_nopw(ctx, key_info, Vec)) return TuningStatus::UNSUPPORTED;
  CatArrTensorMetadataNoPartialWriteInfo nopw_info;  
  CatArrInputTensorMetadata<scalar_t, unsigned int, batch_size, stride_size> cat_meta;
  
  nopw_info.input_tensor_num = static_cast<int>(ctx.inputs.size());
  int64_t offset = 0;
  for (int index = 0; index < nopw_info.input_tensor_num; ++index) {
    int64_t dimSize = 0;
    const Tensor& input = ctx.inputs[index].get();
    if(input.numel() > 0){
      dimSize = input.size(ctx.dim);
    }
    cat_meta.input[index] = static_cast<scalar_t*>(input.data_ptr());
    cat_meta.offset[index] = offset;
    cat_meta.dimSize[index] = dimSize;
    cat_meta.nElements[index] = input.numel();
    cat_meta.isContiguous[index] = true;
    offset += dimSize;
    for (int dim = 0; dim < ctx.nDims; ++dim) {
      nopw_info.inputs_size_vec[index][dim] = input.size(dim);
      nopw_info.inputs_stride_vec[index][dim] = input.stride(dim);
    }
  }
  for (int dim = 0; dim < ctx.nDims; ++dim) {
    nopw_info.out_stride[dim] = ctx.result.stride(dim);
  }
  int normalized_dim = key_info.normalized_dim;
  scalar_t *data = static_cast<scalar_t*>(ctx.result.data_ptr());

  dim3 catGrid;
  dim3 applyBlock(num_threads_per_block_no_partial);
  auto stream = at::cuda::getCurrentCUDAStream();
  getNoPartialWriteCatGrid( nopw_info.input_tensor_num, catGrid, ctx.result.numel(), Vec);
#define HANDLE_CASE(DIMS) \
  HPCC_CatArrayBatchedCopyNoPartialWrite_any_any_any_0<scalar_t, unsigned int, DIMS, Vec, batch_size, stride_size><<< \
      catGrid, applyBlock, 0, stream.stream()>>>( \
       data, cat_meta, normalized_dim, nopw_info); \
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  switch (ctx.nDims) {
    case 1:
      HANDLE_CASE(1);
      break;
    case 2:
      HANDLE_CASE(2);
      break;
    case 3:
      HANDLE_CASE(3);
      break;
    case 4:
      HANDLE_CASE(4);
      break;
    default:
      return TuningStatus::UNSUPPORTED;
  }
#undef HANDLE_CASE
  return TuningStatus::OK;
}

template <typename scalar_t, int batch_size, int stride_size, int Vec>
TuningStatus launch_hpcc_ctg_adapt_kernel(const HpccCatRuntimeContext& ctx, const HpccCatKeyInfo& key_info) {
  if(!can_launch_hpcc_ctg_adapt(ctx, key_info, Vec)) return TuningStatus::UNSUPPORTED;

  CatArrInputTensorMetadata<scalar_t, unsigned int, batch_size, stride_size> catMetaData;
  TensorSizeStride<unsigned int, CAT_ARRAY_MAX_INPUT_DIMS> outputParam;
  scalar_t *data = (scalar_t *)(ctx.result.data_ptr());

  if (ctx.memory_format == c10::MemoryFormat::Contiguous) {
    for (int dim = 0; dim < ctx.nDims; ++dim) {
      outputParam.tensorSize[dim] = ctx.result.size(dim);
      outputParam.tensorStride[dim] = ctx.result.stride(dim);
    }
  } else {
    outputParam.tensorSize[0] = ctx.result.size(0);
    outputParam.tensorStride[0] = ctx.result.stride(0);
    for (int dim = 1; dim < ctx.nDims - 1; ++dim) {
      outputParam.tensorSize[dim] = ctx.result.size(dim + 1);
      outputParam.tensorStride[dim] = ctx.result.stride(dim + 1);
    }
    outputParam.tensorSize[ctx.nDims - 1] = ctx.result.size(1);
    outputParam.tensorStride[ctx.nDims - 1] = ctx.result.stride(1);
  }

  int input_tensor_num = static_cast<int>(ctx.inputs.size());
  int64_t offset = 0;
  for (int index = 0; index < input_tensor_num; ++index) {
    const Tensor& input = ctx.inputs[index].get();
    const int64_t dim_size = input.numel() > 0 ? input.size(ctx.dim) : 0;
    catMetaData.input[index] = static_cast<scalar_t*>(input.data_ptr());
    catMetaData.offset[index] = offset;
    catMetaData.dimSize[index] = dim_size;
    catMetaData.nElements[index] = input.numel();
    catMetaData.isContiguous[index] = true;
    offset += dim_size;
  }
  int normalized_dim = key_info.normalized_dim;

  dim3 catGrid;
  dim3 applyBlock(num_threads_per_block);
  auto stream = at::cuda::getCurrentCUDAStream();
  getAdaptCatGrid(input_tensor_num, catGrid, hpcc_cat_max_input_numel(ctx), Vec);
#define HANDLE_CASE(DIMS) \
    HPCC_CatArrayBatchedCopyAdaptGrid<scalar_t, unsigned int, DIMS, Vec, batch_size, stride_size><<<catGrid, applyBlock, 0, stream.stream()>>>( \
        data, catMetaData, outputParam, normalized_dim, outputParam.tensorStride[normalized_dim]); \
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    switch (ctx.nDims) {
      case 1:
        HANDLE_CASE(1);
        break;
      case 2:
        HANDLE_CASE(2);
        break;
      case 3:
        HANDLE_CASE(3);
        break;
      case 4:
        HANDLE_CASE(4);
        break;
      default:
        return TuningStatus::UNSUPPORTED;
    }
#undef HANDLE_CASE
  return TuningStatus::OK;
}

template <typename scalar_t, int batch_size, int stride_size>
TuningStatus launch_hpcc_ctg_basic_kernel(const HpccCatRuntimeContext& ctx, const HpccCatKeyInfo& key_info) {
  if(!can_launch_hpcc_ctg_basic(ctx)) return TuningStatus::UNSUPPORTED;

  CatArrInputTensorMetadata<scalar_t, unsigned int, batch_size, stride_size> catMetaData;
  TensorSizeStride<unsigned int, CAT_ARRAY_MAX_INPUT_DIMS> outputParam;
  scalar_t *data = (scalar_t *)(ctx.result.data_ptr());

  if (ctx.memory_format == c10::MemoryFormat::Contiguous) {
    for (int dim = 0; dim < ctx.nDims; ++dim) {
      outputParam.tensorSize[dim] = ctx.result.size(dim);
      outputParam.tensorStride[dim] = ctx.result.stride(dim);
    }
  } else {
    outputParam.tensorSize[0] = ctx.result.size(0);
    outputParam.tensorStride[0] = ctx.result.stride(0);
    for (int dim = 1; dim < ctx.nDims - 1; ++dim) {
      outputParam.tensorSize[dim] = ctx.result.size(dim + 1);
      outputParam.tensorStride[dim] = ctx.result.stride(dim + 1);
    }
    outputParam.tensorSize[ctx.nDims - 1] = ctx.result.size(1);
    outputParam.tensorStride[ctx.nDims - 1] = ctx.result.stride(1);
  }

  int input_tensor_num = static_cast<int>(ctx.inputs.size());
  int64_t offset = 0;
  for (int index = 0; index < input_tensor_num; ++index) {
    const Tensor& input = ctx.inputs[index].get();
    const int64_t dim_size = input.numel() > 0 ? input.size(ctx.dim) : 0;
    catMetaData.input[index] = static_cast<scalar_t*>(input.data_ptr());
    catMetaData.offset[index] = offset;
    catMetaData.dimSize[index] = dim_size;
    catMetaData.nElements[index] = input.numel();
    catMetaData.isContiguous[index] = true;
    offset += dim_size;
  }
  int normalized_dim = key_info.normalized_dim;

  auto stream = at::cuda::getCurrentCUDAStream();
  dim3 catGrid;
  dim3 applyBlock(num_threads_per_block);
  getCatGrid(input_tensor_num, catGrid);
#define HANDLE_CASE(DIMS) \
  HPCC_CatArrayBatchedCopy<scalar_t, unsigned int, DIMS, batch_size, stride_size><<< \
      catGrid, applyBlock, 0, stream.stream()>>>( \
      data, catMetaData, outputParam, normalized_dim, outputParam.tensorStride[normalized_dim]); \
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  switch (ctx.nDims) {
    case 1:
      HANDLE_CASE(1);
      break;
    case 2:
      HANDLE_CASE(2);
      break;
    case 3:
      HANDLE_CASE(3);
      break;
    case 4:
      HANDLE_CASE(4);
      break;
    default:
      return TuningStatus::UNSUPPORTED;
  }
#undef HANDLE_CASE
  return TuningStatus::OK;
}


template <typename scalar_t, int batch_size>
TuningStatus launch_hpcc_noncontig_kernel(const HpccCatRuntimeContext& ctx, int vec_width) {
  // noncontig optimization only support cat at last_dim
  if(!can_launch_hpcc_noncontig_lastdim(ctx, vec_width)) return TuningStatus::UNSUPPORTED;

  scalar_t* data = static_cast<scalar_t*>(ctx.result.data_ptr());
  CatArrInputTensorMetadataNotAllContiguous<scalar_t, batch_size> cat_meta{};
  for (int index = 0; index < static_cast<int>(ctx.inputs.size()); ++index) {
    cat_meta.input[index] = static_cast<scalar_t*>(ctx.inputs[index].get().data_ptr());
  }
  CatArrTensorMetadataNoPartialWriteInfo infos{};
  for (int index = 0; index < static_cast<int>(ctx.inputs.size()); ++index) {
    const Tensor& input = ctx.inputs[index].get();
    for (int dim = 0; dim < ctx.nDims; ++dim) {
      infos.inputs_size_vec[index][dim] = input.size(dim);
      infos.inputs_stride_vec[index][dim] = input.stride(dim);
    }
  }
  for (int dim = 0; dim < ctx.nDims; ++dim) {
    infos.out_stride[dim] = ctx.result.stride(dim);
  }
  infos.input_tensor_num = ctx.inputs.size();
  at::cuda::CUDAStream stream = at::cuda::getCurrentCUDAStream();
  dim3 applyBlock(num_threads_per_block_no_partial);
  dim3 catGrid;
  getNoPartialWriteCatGrid(static_cast<int>(ctx.inputs.size()), catGrid, ctx.result.numel(), vec_width);
  if (vec_width == 1) {
#define HANDLE_CASE(DIMS) \
    HPCC_CatArrayBatchedCopyNoPartialWrite_any_any_any_0_non_contiguous_input<scalar_t, unsigned int, DIMS, 1, batch_size, CAT_ARRAY_BATCH_SIZE / 2><<< \
        catGrid, applyBlock, 0, stream.stream()>>>(data, cat_meta, ctx.dim, infos); \
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    switch (ctx.nDims) {
      case 1:
        HANDLE_CASE(1);
        break;
      case 2:
        HANDLE_CASE(2);
        break;
      case 3:
        HANDLE_CASE(3);
        break;
      case 4:
        HANDLE_CASE(4);
        break;
      default:
        return TuningStatus::UNSUPPORTED;
    }
#undef HANDLE_CASE
  } else {
    if (vec_width == 8) {
#define HANDLE_CASE(DIMS) \
      HPCC_CatArrayBatchedCopyNoPartialWrite_any_any_any_0_non_contiguous_input_last_dim_cat<scalar_t, unsigned int, DIMS, 8, batch_size, CAT_ARRAY_BATCH_SIZE / 2><<< \
          catGrid, applyBlock, 0, stream.stream()>>>(data, cat_meta, ctx.dim, infos); \
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      switch (ctx.nDims) {
        case 1:
          HANDLE_CASE(1);
          break;
        case 2:
          HANDLE_CASE(2);
          break;
        case 3:
          HANDLE_CASE(3);
          break;
        case 4:
          HANDLE_CASE(4);
          break;
        default:
          return TuningStatus::UNSUPPORTED;
      }
#undef HANDLE_CASE
    } else if (vec_width == 4) {
#define HANDLE_CASE(DIMS) \
      HPCC_CatArrayBatchedCopyNoPartialWrite_any_any_any_0_non_contiguous_input_last_dim_cat<scalar_t, unsigned int, DIMS, 4, batch_size, CAT_ARRAY_BATCH_SIZE / 2><<< \
          catGrid, applyBlock, 0, stream.stream()>>>(data, cat_meta, ctx.dim, infos); \
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      switch (ctx.nDims) {
        case 1:
          HANDLE_CASE(1);
          break;
        case 2:
          HANDLE_CASE(2);
          break;
        case 3:
          HANDLE_CASE(3);
          break;
        case 4:
          HANDLE_CASE(4);
          break;
        default:
          return TuningStatus::UNSUPPORTED;
      }
#undef HANDLE_CASE
    } else {
#define HANDLE_CASE(DIMS) \
      HPCC_CatArrayBatchedCopyNoPartialWrite_any_any_any_0_non_contiguous_input_last_dim_cat<scalar_t, unsigned int, DIMS, 2, batch_size, CAT_ARRAY_BATCH_SIZE / 2><<< \
          catGrid, applyBlock, 0, stream.stream()>>>(data, cat_meta, ctx.dim, infos); \
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      switch (ctx.nDims) {
        case 1:
          HANDLE_CASE(1);
          break;
        case 2:
          HANDLE_CASE(2);
          break;
        case 3:
          HANDLE_CASE(3);
          break;
        case 4:
          HANDLE_CASE(4);
          break;
        default:
          return TuningStatus::UNSUPPORTED;
      }
#undef HANDLE_CASE
    }
  }
  return TuningStatus::OK;
}

bool can_launch_generic_cat_array_batched_copy_vectorized_kernel(const HpccCatRuntimeContext& ctx, const HpccCatKeyInfo& key_info) {
  if ((ctx.inputs.size() > 1 && ctx.inputs.size() <= CAT_ARRAY_BATCH_SIZE) &&
      (ctx.nDims >= 1 && ctx.nDims <= CAT_ARRAY_MAX_INPUT_DIMS) &&
      (at::cuda::detail::canUse32BitIndexMath(ctx.result) && ctx.all32BitIndexable) &&
      ctx.all_contiguous &&
      ctx.all_same_dtype &&
      ctx.memory_format == c10::MemoryFormat::Contiguous &&
      key_info.has_non_empty_inputs()) {
    constexpr int alignment = 16;
    return key_info.is_output_aligned16() &&
           key_info.are_inputs_aligned16() &&
           key_info.input_slice_bytes_divisible_by(alignment) &&
           (ctx.dim == 0 || key_info.output_slice_bytes_divisible_by(alignment));
  }
  return false;
}

template <typename scalar_t, int batch_size, int stride_size>
TuningStatus launch_generic_cat_array_batched_copy_vectorized_kernel(const HpccCatRuntimeContext& ctx, const HpccCatKeyInfo& key_info) {
  if(!can_launch_generic_cat_array_batched_copy_vectorized_kernel(ctx, key_info)) return TuningStatus::UNSUPPORTED;

  constexpr bool isContig = true;
  constexpr int alignment = 16;
  // GenericKernelState<scalar_t, batch_size, stride_size> state{};
  scalar_t *data = static_cast<scalar_t*>(ctx.result.mutable_data_ptr());
  CatArrInputTensorMetadata<scalar_t, unsigned int, batch_size, stride_size> catMetaData;
  TensorSizeStride<unsigned int, CAT_ARRAY_MAX_INPUT_DIMS> outputParam;

  unsigned int max_elements_per_tensor = 0;

  size_t stride0 = 1;
  // if (ctx.memory_format == c10::MemoryFormat::Contiguous) {
  for (int dim = ctx.nDims - 1; dim >= 0; --dim) {
    outputParam.tensorSize[dim] = ctx.result.size(dim);
    outputParam.tensorStride[dim] = stride0;
    stride0 *= ctx.result.size(dim);
  }
  // } 

  bool isInOutAligned = true;
  int64_t offset = 0;


  for (int i = 0; i < ctx.inputs.size(); ++i) {
    const Tensor& input = ctx.inputs[i].get();
    const int64_t dim_size = input.numel() > 0 ? input.size(ctx.dim) : 0;
    catMetaData.input[i] = const_cast<scalar_t*>(static_cast<const scalar_t*>(input.const_data_ptr()));
    catMetaData.offset[i] = offset;
    catMetaData.dimSize[i] = dim_size;
    catMetaData.nElements[i] = input.numel();
    catMetaData.isContiguous[i] = true;
    
    offset += dim_size;
    max_elements_per_tensor = std::max(max_elements_per_tensor, catMetaData.nElements[i]);
  }
  
  int32_t trailingSize = 0;
  int nDimsLocal = ctx.nDims;
  TensorSizeStride<unsigned int, CAT_ARRAY_MAX_INPUT_DIMS> kernelOutputParam;

  if (isInOutAligned) {
    kernelOutputParam = outputParam;
    nDimsLocal = ctx.dim + 1;
    constexpr auto elems_per_vec = alignment / sizeof(scalar_t);
    const auto out_size = ctx.dim == 0 ? ctx.result.numel() : kernelOutputParam.tensorStride[ctx.dim - 1];
    kernelOutputParam.tensorSize[ctx.dim] = out_size / elems_per_vec;
    trailingSize = outputParam.tensorStride[ctx.dim];
    kernelOutputParam.tensorStride[ctx.dim] = 1;
    for (int i = 0; i < ctx.dim; ++i) {
      kernelOutputParam.tensorStride[i] /= elems_per_vec;
    }
  }
  auto stream = at::cuda::getCurrentCUDAStream();
  auto [catGrid, applyBlock] = getCatGridContig<scalar_t, alignment>(max_elements_per_tensor, ctx.inputs.size());

#define HANDLE_CASE(DIMS) \
  CatArrayBatchedCopy_vectorized<scalar_t, unsigned int, DIMS, batch_size, stride_size, alignment, alignment / sizeof(scalar_t)><<< \
      catGrid, applyBlock, 0, stream.stream()>>>( \
      reinterpret_cast<char*>(data), catMetaData, kernelOutputParam, ctx.dim, trailingSize); \
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  switch (nDimsLocal) {
    case 1:
      HANDLE_CASE(1);
      break;
    case 2:
      HANDLE_CASE(2);
      break;
    case 3:
      HANDLE_CASE(3);
      break;
    case 4:
      HANDLE_CASE(4);
      break;
    default:
      return TuningStatus::UNSUPPORTED;
  }
#undef HANDLE_CASE
  return TuningStatus::OK;
}

bool can_launch_generic_cat_array_batched_copy_contig(const HpccCatRuntimeContext& ctx, const HpccCatKeyInfo& key_info, int batch_size) {
  if ((ctx.inputs.size() > 1 && ctx.inputs.size() <= CAT_ARRAY_BATCH_SIZE) &&
      (ctx.nDims >= 1 && ctx.nDims <= CAT_ARRAY_MAX_INPUT_DIMS) &&
      (at::cuda::detail::canUse32BitIndexMath(ctx.result) && ctx.all32BitIndexable) &&
      ctx.all_same_dtype &&
      key_info.has_non_empty_inputs()) {
        return ctx.all_contiguous;
  }
  return false;
}

template <typename scalar_t, int batch_size, int stride_size>
TuningStatus launch_generic_cat_array_batched_copy_contig(const HpccCatRuntimeContext& ctx, const HpccCatKeyInfo& key_info) {
  if(!can_launch_generic_cat_array_batched_copy_contig(ctx, key_info, batch_size)) return TuningStatus::UNSUPPORTED;

  scalar_t *data = static_cast<scalar_t*>(ctx.result.mutable_data_ptr());
  CatArrInputTensorMetadata<scalar_t, unsigned int, batch_size, stride_size> catMetaData;
  TensorSizeStride<unsigned int, CAT_ARRAY_MAX_INPUT_DIMS> outputParam;

  size_t stride0 = 1;
  if (ctx.memory_format == c10::MemoryFormat::Contiguous) {
    for (int dim = ctx.nDims - 1; dim >= 0; --dim) {
      outputParam.tensorSize[dim] = ctx.result.size(dim);
      outputParam.tensorStride[dim] = stride0;
      stride0 *= ctx.result.size(dim);
    }
  } else {
    outputParam.tensorSize[0] = ctx.result.size(0);
    outputParam.tensorStride[0] = ctx.result.stride(0);
    for (int dim = 1; dim < ctx.nDims - 1; ++dim) {
      outputParam.tensorSize[dim] = ctx.result.size(dim + 1);
      outputParam.tensorStride[dim] = ctx.result.stride(dim + 1);
    }
    outputParam.tensorSize[ctx.nDims - 1] = ctx.result.size(1);
    outputParam.tensorStride[ctx.nDims - 1] = ctx.result.stride(1);
  }

  int input_tensor_num = static_cast<int>(ctx.inputs.size());
  int64_t offset = 0;
  for (int index = 0; index < input_tensor_num; ++index) {
    const Tensor& input = ctx.inputs[index].get();
    const int64_t dim_size = input.numel() > 0 ? input.size(ctx.dim) : 0;
    // TODO
    catMetaData.input[index] = const_cast<scalar_t*>(static_cast<const scalar_t*>(input.const_data_ptr()));
    catMetaData.offset[index] = offset;
    catMetaData.dimSize[index] = dim_size;
    catMetaData.nElements[index] = input.numel();
    catMetaData.isContiguous[index] = true;
    offset += dim_size;
  }
  int normalized_dim = key_info.normalized_dim;

  dim3 applyBlock(32 * 16);
  dim3 catGrid;
  auto stream = at::cuda::getCurrentCUDAStream();
  getCatGrid(input_tensor_num, catGrid);
#define HANDLE_CASE(DIMS) \
    CatArrayBatchedCopy_contig<scalar_t, unsigned int, DIMS, batch_size, stride_size><<< \
        catGrid, applyBlock, 0, stream.stream()>>>( \
        data, catMetaData, outputParam, normalized_dim, outputParam.tensorStride[normalized_dim]); \
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    switch (ctx.nDims) {
      case 1:
        HANDLE_CASE(1);
        break;
      case 2:
        HANDLE_CASE(2);
        break;
      case 3:
        HANDLE_CASE(3);
        break;
      case 4:
        HANDLE_CASE(4);
        break;
      default:
        return TuningStatus::UNSUPPORTED;
    }
#undef HANDLE_CASE
  return TuningStatus::OK;
}

bool can_launch_generic_cat_array_batched_copy_non_contig(const HpccCatRuntimeContext& ctx, const HpccCatKeyInfo& key_info, int batch_size) {
  if ((ctx.inputs.size() > 1 && ctx.inputs.size() <= CAT_ARRAY_BATCH_SIZE) &&
      (ctx.nDims >= 1 && ctx.nDims <= CAT_ARRAY_MAX_INPUT_DIMS) &&
      (at::cuda::detail::canUse32BitIndexMath(ctx.result) && ctx.all32BitIndexable) &&
      ctx.all_same_dtype &&
      key_info.has_non_empty_inputs()) {
        return !ctx.all_contiguous &&  ctx.memory_format == c10::MemoryFormat::Contiguous;
  }
  return false;
}

template <typename scalar_t, int batch_size, int stride_size>
TuningStatus launch_generic_cat_array_batched_copy_non_contig(const HpccCatRuntimeContext& ctx, const HpccCatKeyInfo& key_info) {
  if(!can_launch_generic_cat_array_batched_copy_non_contig(ctx, key_info, batch_size)) return TuningStatus::UNSUPPORTED;

  scalar_t *data = static_cast<scalar_t*>(ctx.result.mutable_data_ptr());
  CatArrInputTensorMetadata<scalar_t, unsigned int, batch_size, stride_size> catMetaData;
  TensorSizeStride<unsigned int, CAT_ARRAY_MAX_INPUT_DIMS> outputParam;

  size_t stride0 = 1;
  // if (ctx.memory_format == c10::MemoryFormat::Contiguous) {
    for (int dim = ctx.nDims - 1; dim >= 0; --dim) {
      outputParam.tensorSize[dim] = ctx.result.size(dim);
      outputParam.tensorStride[dim] = ctx.result.stride(dim);
    }
  // }

  int input_tensor_num = static_cast<int>(ctx.inputs.size());
  int64_t offset = 0;
  for (int index = 0; index < input_tensor_num; ++index) {
    const Tensor& input = ctx.inputs[index].get();
    const int64_t dim_size = input.numel() > 0 ? input.size(ctx.dim) : 0;
    
    catMetaData.input[index] = const_cast<scalar_t*>(static_cast<const scalar_t*>(input.const_data_ptr()));
    catMetaData.offset[index] = offset;
    catMetaData.dimSize[index] = dim_size;
    catMetaData.nElements[index] = input.numel();

    for (int dim = 0; dim < ctx.nDims; ++dim) {
      catMetaData.tensorStride[index].tensorSize[dim] = input.size(dim);
      catMetaData.tensorStride[index].tensorStride[dim] = input.stride(dim);
    }
    catMetaData.isContiguous[index] = false;

    offset += dim_size;
  }
  int normalized_dim = key_info.normalized_dim;

  dim3 applyBlock(32 * 16);
  dim3 catGrid;
  auto stream = at::cuda::getCurrentCUDAStream();
  getCatGrid(input_tensor_num, catGrid);
#define HANDLE_CASE(DIMS) \
    CatArrayBatchedCopy<scalar_t, unsigned int, DIMS, batch_size, stride_size><<< \
        catGrid, applyBlock, 0, stream.stream()>>>( \
        data, catMetaData, outputParam, normalized_dim, outputParam.tensorStride[normalized_dim]); \
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    switch (ctx.nDims) {
      case 1:
        HANDLE_CASE(1);
        break;
      case 2:
        HANDLE_CASE(2);
        break;
      case 3:
        HANDLE_CASE(3);
        break;
      case 4:
        HANDLE_CASE(4);
        break;
      default:
        return TuningStatus::UNSUPPORTED;
    }
#undef HANDLE_CASE
  return TuningStatus::OK;
}




TuningStatus launch_hpcc_cat_kernel_candidate(
    const HpccCatRuntimeContext& ctx,
    const HpccCatKeyInfo& key_info,
    HpccCatKernelId kernel_id) {
  auto unsupported = TuningStatus::UNSUPPORTED;
  auto status = unsupported;
  switch (kernel_id) {
    case HpccCatKernelId::kHpccContigNoPwVec8:
      if (c10::isBitsType(ctx.result.scalar_type())) {
        AT_DISPATCH_BIT_TYPES(ctx.result.scalar_type(), "cat_cuda", [&]() {
          using dtype = OpaqueType<sizeof(scalar_t)>;
          status = launch_hpcc_ctg_nopw_any_kernel<scalar_t, CAT_ARRAY_BATCH_SIZE, 1, 8>(ctx, key_info);
        });
        return status;
      }
      AT_DISPATCH_V2(
        ctx.result.scalar_type(),
        "cat_cuda",
        AT_WRAP([&]() {
          using dtype = OpaqueType<sizeof(scalar_t)>;
          status = launch_hpcc_ctg_nopw_any_kernel<scalar_t, CAT_ARRAY_BATCH_SIZE, 1, 8>(ctx, key_info);
        }),
        AT_EXPAND(AT_ALL_TYPES_AND_COMPLEX),
        kComplexHalf,
        kHalf,
        kBool,
        kBFloat16,
        AT_EXPAND(AT_FLOAT8_TYPES),
        AT_EXPAND(AT_BAREBONES_UNSIGNED_TYPES));
      return status;
    case HpccCatKernelId::kHpccContigNoPwVec4:
      if (c10::isBitsType(ctx.result.scalar_type())) {
        AT_DISPATCH_BIT_TYPES(ctx.result.scalar_type(), "cat_cuda", [&]() {
          using dtype = OpaqueType<sizeof(scalar_t)>;
          status = launch_hpcc_ctg_nopw_any_kernel<scalar_t, CAT_ARRAY_BATCH_SIZE, 1, 4>(ctx, key_info);
        });
        return status;
      }
      AT_DISPATCH_V2(
        ctx.result.scalar_type(),
        "cat_cuda",
        AT_WRAP([&]() {
          using dtype = OpaqueType<sizeof(scalar_t)>;
          status = launch_hpcc_ctg_nopw_any_kernel<scalar_t, CAT_ARRAY_BATCH_SIZE, 1, 4>(ctx, key_info);
        }),
        AT_EXPAND(AT_ALL_TYPES_AND_COMPLEX),
        kComplexHalf,
        kHalf,
        kBool,
        kBFloat16,
        AT_EXPAND(AT_FLOAT8_TYPES),
        AT_EXPAND(AT_BAREBONES_UNSIGNED_TYPES));
      return status;
    case HpccCatKernelId::kHpccContigNoPwVec2:
      if (c10::isBitsType(ctx.result.scalar_type())) {
        AT_DISPATCH_BIT_TYPES(ctx.result.scalar_type(), "cat_cuda", [&]() {
          using dtype = OpaqueType<sizeof(scalar_t)>;
          status = launch_hpcc_ctg_nopw_any_kernel<scalar_t, CAT_ARRAY_BATCH_SIZE, 1, 2>(ctx, key_info);
        });
        return status;
      }
      AT_DISPATCH_V2(
        ctx.result.scalar_type(),
        "cat_cuda",
        AT_WRAP([&]() {
          using dtype = OpaqueType<sizeof(scalar_t)>;
          status = launch_hpcc_ctg_nopw_any_kernel<scalar_t, CAT_ARRAY_BATCH_SIZE, 1, 2>(ctx, key_info);
        }),
        AT_EXPAND(AT_ALL_TYPES_AND_COMPLEX),
        kComplexHalf,
        kHalf,
        kBool,
        kBFloat16,
        AT_EXPAND(AT_FLOAT8_TYPES),
        AT_EXPAND(AT_BAREBONES_UNSIGNED_TYPES));
      return status;
    case HpccCatKernelId::kHpccAdaptVec4:
      if (c10::isBitsType(ctx.result.scalar_type())) {
        AT_DISPATCH_BIT_TYPES(ctx.result.scalar_type(), "cat_cuda", [&]() {
          using dtype = OpaqueType<sizeof(scalar_t)>;
          status = launch_hpcc_ctg_adapt_kernel<scalar_t, CAT_ARRAY_BATCH_SIZE, 1, 4>(ctx, key_info);
        });
        return status;
      }
      AT_DISPATCH_V2(
        ctx.result.scalar_type(),
        "cat_cuda",
        AT_WRAP([&]() {
          using dtype = OpaqueType<sizeof(scalar_t)>;
          status = launch_hpcc_ctg_adapt_kernel<scalar_t, CAT_ARRAY_BATCH_SIZE, 1, 4>(ctx, key_info);
        }),
        AT_EXPAND(AT_ALL_TYPES_AND_COMPLEX),
        kComplexHalf,
        kHalf,
        kBool,
        kBFloat16,
        AT_EXPAND(AT_FLOAT8_TYPES),
        AT_EXPAND(AT_BAREBONES_UNSIGNED_TYPES));
      return status;
    case HpccCatKernelId::kHpccBasic:
      if (c10::isBitsType(ctx.result.scalar_type())) {
        AT_DISPATCH_BIT_TYPES(ctx.result.scalar_type(), "cat_cuda", [&]() {
          using dtype = OpaqueType<sizeof(scalar_t)>;
          status = launch_hpcc_ctg_basic_kernel<dtype, CAT_ARRAY_BATCH_SIZE, 1>(ctx, key_info);
        });
        return status;
      }
      AT_DISPATCH_V2(
          ctx.result.scalar_type(),
          "cat_cuda",
          AT_WRAP([&]() {
            using dtype = OpaqueType<sizeof(scalar_t)>;
            status = launch_hpcc_ctg_basic_kernel<dtype, CAT_ARRAY_BATCH_SIZE, 1>(ctx, key_info);
          }),
          AT_EXPAND(AT_ALL_TYPES_AND_COMPLEX),
          at::kComplexHalf,
          at::kHalf,
          at::kBool,
          at::kBFloat16,
          AT_EXPAND(AT_FLOAT8_TYPES),
          AT_EXPAND(AT_BAREBONES_UNSIGNED_TYPES));
      return status;
    case HpccCatKernelId::kGenericVectorizedContig:
      if (c10::isBitsType(ctx.result.scalar_type())) {
        AT_DISPATCH_BIT_TYPES(ctx.result.scalar_type(), "cat_cuda", [&]() {
          using dtype = OpaqueType<sizeof(scalar_t)>;
          status = launch_generic_cat_array_batched_copy_vectorized_kernel<dtype, CAT_ARRAY_BATCH_SIZE, 1>(
              ctx,
              key_info);
        });
        return status;
      }
      AT_DISPATCH_V2(
          ctx.result.scalar_type(),
          "cat_cuda",
          AT_WRAP([&]() {
            using dtype = OpaqueType<sizeof(scalar_t)>;
            status = launch_generic_cat_array_batched_copy_vectorized_kernel<dtype, CAT_ARRAY_BATCH_SIZE, 1>(
                ctx,
                key_info);
          }),
          AT_EXPAND(AT_ALL_TYPES_AND_COMPLEX),
          at::kComplexHalf,
          at::kHalf,
          at::kBool,
          at::kBFloat16,
          AT_EXPAND(AT_FLOAT8_TYPES),
          AT_EXPAND(AT_BAREBONES_UNSIGNED_TYPES));
      return status;
    case HpccCatKernelId::kGenericContig:
      if (c10::isBitsType(ctx.result.scalar_type())) {
        AT_DISPATCH_BIT_TYPES(ctx.result.scalar_type(), "cat_cuda", [&]() {
          using dtype = OpaqueType<sizeof(scalar_t)>;
          status = launch_generic_cat_array_batched_copy_contig<dtype, CAT_ARRAY_BATCH_SIZE, 1>(ctx, key_info);
        });
        return status;
      }
      AT_DISPATCH_V2(
          ctx.result.scalar_type(),
          "cat_cuda",
          AT_WRAP([&]() {
            using dtype = OpaqueType<sizeof(scalar_t)>;
            status = launch_generic_cat_array_batched_copy_contig<dtype, CAT_ARRAY_BATCH_SIZE, 1>(ctx, key_info);
          }),
          AT_EXPAND(AT_ALL_TYPES_AND_COMPLEX),
          at::kComplexHalf,
          at::kHalf,
          at::kBool,
          at::kBFloat16,
          AT_EXPAND(AT_FLOAT8_TYPES),
          AT_EXPAND(AT_BAREBONES_UNSIGNED_TYPES));
      return status;
    case HpccCatKernelId::kHpccNonContigLastDimVec8:
      AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND4(
          at::kComplexHalf, at::kHalf, at::kBool, at::kBFloat16,
          ctx.result.scalar_type(), "cat_cuda", [&]() {
        status = launch_hpcc_noncontig_kernel<scalar_t, CAT_ARRAY_BATCH_SIZE>(ctx, 8);
      });
      return status;
    case HpccCatKernelId::kGenericNonContig:
      if (c10::isBitsType(ctx.result.scalar_type())) {
        AT_DISPATCH_BIT_TYPES(ctx.result.scalar_type(), "cat_cuda", [&]() {
          using dtype = OpaqueType<sizeof(scalar_t)>;
          status = launch_generic_cat_array_batched_copy_non_contig<dtype, CAT_ARRAY_BATCH_SIZE, CAT_ARRAY_BATCH_SIZE>(ctx, key_info);
        });
        return status;
      }
      AT_DISPATCH_V2(
          ctx.result.scalar_type(),
          "cat_cuda",
          AT_WRAP([&]() {
            using dtype = OpaqueType<sizeof(scalar_t)>;
            status = launch_generic_cat_array_batched_copy_non_contig<dtype, CAT_ARRAY_BATCH_SIZE, CAT_ARRAY_BATCH_SIZE>(ctx, key_info);
          }),
          AT_EXPAND(AT_ALL_TYPES_AND_COMPLEX),
          at::kComplexHalf,
          at::kHalf,
          at::kBool,
          at::kBFloat16,
          at::kFloat8_e4m3fn,
          at::kFloat8_e4m3fnuz,
          at::kFloat8_e5m2,
          at::kFloat8_e5m2fnuz,
          AT_EXPAND(AT_BAREBONES_UNSIGNED_TYPES));
      return status;
  }
  return unsupported;
}

void launch_hpcc_cat_default_path(const HpccCatRuntimeContext& ctx) {
  hpcc_cat_out_default_path(
      ctx.result,
      ctx.inputs,
      ctx.dim,
      ctx.all_contiguous,
      ctx.all_same_dtype,
      ctx.memory_format,
      ctx.all32BitIndexable,
      ctx.nDims);
}

} // namespace at::native::hpcc_cat
