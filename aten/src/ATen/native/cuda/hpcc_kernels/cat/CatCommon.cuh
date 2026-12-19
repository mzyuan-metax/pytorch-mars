#pragma once

#include <ATen/ceil_div.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/native/cuda/MemoryAccess.cuh>

#include <algorithm>
#include <tuple>

namespace at::native::hpcc_cat::impl {

constexpr int CAT_ARRAY_BATCH_SIZE = 128;
constexpr int CAT_ARRAY_MAX_INPUT_DIMS = 4;
constexpr int num_threads_per_block = 512;
constexpr int num_threads_per_block_no_partial = 128;

constexpr int ALIGNED_VEC_LOAD_BYTES_16 = 16;
constexpr int ALIGNED_VEC_LOAD_BYTES_8 = 8;

template <typename T>
__inline__ size_t get_alignment(T* ptr) {
  auto val = reinterpret_cast<uintptr_t>(ptr);
  if (val % 16 == 0) {
    return 16;
  } else if (val % 8 == 0) {
    return 8;
  } else if (val % 4 == 0) {
    return 4;
  } else if (val % 2 == 0) {
    return 2;
  } else {
    return 1;
  }
}

template <typename T>
__inline__ size_t get_alignment(const T* ptr) {
  return get_alignment(const_cast<T*>(ptr));
}

__inline__ size_t get_alignment(size_t size) {
  return get_alignment(reinterpret_cast<void*>(size));
}

inline bool getCatGrid(ptrdiff_t nTensors, dim3& grid) {
  const int numSM = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;

  //X dim of grid for cat array cooperates on a single tensor in the cat.
  //Given half of the GPU, full utilization will always occur.
  grid = dim3( 2LL * numSM, (long long) nTensors );
  return true;
}

template <typename T, int aligned_vec_load_bytes>
inline std::tuple<dim3, dim3> getCatGridContig(
    unsigned int max_elements_per_tensor,
    ptrdiff_t nTensors) {
  constexpr unsigned int threads_per_block = 128;
  constexpr unsigned int min_aligned_vec_per_thread = 1;
  constexpr unsigned int max_tb_per_sm = 32;

  unsigned int elements_per_thread =
      aligned_vec_load_bytes / sizeof(T) * min_aligned_vec_per_thread;
  unsigned int max_threads =
      at::ceil_div(max_elements_per_tensor, elements_per_thread);
  unsigned int thread_blocks = at::ceil_div(max_threads, threads_per_block);

  const unsigned int num_sm =
      at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  thread_blocks = std::min(num_sm * max_tb_per_sm, thread_blocks);

  dim3 block = dim3(threads_per_block);
  dim3 grid = dim3(thread_blocks, (long long)nTensors);

  return std::make_tuple(grid, block);
}

inline bool getAdaptCatGrid(ptrdiff_t nTensors, dim3& grid, int32_t max_input_numel, const int vec) {
  grid = dim3((max_input_numel + num_threads_per_block * vec - 1) / (num_threads_per_block * vec), (long long) nTensors);

  return true;
}

inline bool getNoPartialWriteCatGrid(ptrdiff_t nTensors, dim3& grid, int32_t output_numel, const int vec) {
  grid = dim3((output_numel + num_threads_per_block_no_partial * vec - 1) / (num_threads_per_block_no_partial * vec));

  return true;
}

// Similar to any other IndexToOffset calculation for copying along a given
// dimension.
template <typename IndexType, int Dims>
struct CatArrIndexToOffset {
  static inline __device__ IndexType compute(
      const IndexType tensorSize[Dims],
      const IndexType tensorStride[Dims],
      const IndexType dimSize,
      const unsigned int concatDim,
      IndexType linearIndex) {
    // linearIndex is not really linear index, but instead the offset in
    // input tensor. If the input tensor is contiguous, then this offset
    // is the linear index, but if the input tensor is channels last, then
    // it is the linear index of the permuted contiguous tensor
    IndexType offset = 0;

#pragma unroll
    for (int i = Dims - 1; i >= 1; --i) {
      IndexType curDimSize = i == concatDim ? dimSize : tensorSize[i];
      IndexType nextDimIndex = linearIndex / curDimSize;
      IndexType curDimIndex = linearIndex - curDimSize * nextDimIndex;
      IndexType curDimOffset = curDimIndex * tensorStride[i];
      offset += curDimOffset;
      linearIndex = nextDimIndex;
    }

    return offset + linearIndex * tensorStride[0];
  }
};

template <typename IndexType, unsigned int MaxDims>
struct TensorSizeStride {
  IndexType tensorSize[MaxDims];
  IndexType tensorStride[MaxDims];
};

// pass meta data directly through kernel argument instead of pin memory
// In contiguous case, we will not need stride_size, setting it as 1 as placeholder
// to pass compile.
template <typename T, typename IndexType, int n, int stride_size>
struct CatArrInputTensorMetadata {
  T* input[n];
  IndexType offset[n];
  IndexType dimSize[n];
  IndexType nElements[n];
  bool isContiguous[n];
  TensorSizeStride<IndexType, CAT_ARRAY_MAX_INPUT_DIMS> tensorStride[stride_size];
};

template <unsigned N>
struct alignas(N) OpaqueType {
  char data[N];
};

template <typename T, typename IndexType, int Dims, int batch_size, int stride_size>
__global__ void CatArrayBatchedCopy(
    T* output,
    CatArrInputTensorMetadata<T, IndexType, batch_size, stride_size> inputs,
    TensorSizeStride<IndexType, CAT_ARRAY_MAX_INPUT_DIMS> os,
    const int concatDim,
    IndexType dimStride) {
  IndexType tid = blockIdx.x * blockDim.x + threadIdx.x;
  IndexType nElements = inputs.nElements[blockIdx.y];
  TensorSizeStride<IndexType, CAT_ARRAY_MAX_INPUT_DIMS> ins =
      stride_size > 1 ? inputs.tensorStride[blockIdx.y] : inputs.tensorStride[0];
  bool isContig = inputs.isContiguous[blockIdx.y];

  if (tid >= nElements) {
    return;
  }

  const T* data = inputs.input[blockIdx.y];
  IndexType offset = inputs.offset[blockIdx.y];
  IndexType dimSize = inputs.dimSize[blockIdx.y];
  IndexType dataOffset = offset * dimStride;
  IndexType stride = gridDim.x * blockDim.x;

  while (tid < nElements) {
    IndexType elementOffset = CatArrIndexToOffset<IndexType, Dims>::compute(
        os.tensorSize, os.tensorStride, dimSize, concatDim, tid);
    if (isContig) {
      output[dataOffset + elementOffset] = data[tid];
    } else {
      IndexType inElementOffset = CatArrIndexToOffset<IndexType, Dims>::compute(
          ins.tensorSize, ins.tensorStride, dimSize, concatDim, tid);
      output[dataOffset + elementOffset] = data[inElementOffset];
    }
    tid += stride;
  }
}

template <typename T, typename IndexType, int Dims, int batch_size, int stride_size>
__global__ void CatArrayBatchedCopy_contig(
    T* output,
    CatArrInputTensorMetadata<T, IndexType, batch_size, stride_size> inputs,
    TensorSizeStride<IndexType, CAT_ARRAY_MAX_INPUT_DIMS> os,
    const int concatDim,
    IndexType dimStride) {
  IndexType tid = blockIdx.x * blockDim.x + threadIdx.x;
  IndexType nElements = inputs.nElements[blockIdx.y];

  if (tid >= nElements) {
    return;
  }

  const T* data = inputs.input[blockIdx.y];
  IndexType offset = inputs.offset[blockIdx.y];
  IndexType dimSize = inputs.dimSize[blockIdx.y];
  IndexType dataOffset = offset * dimStride;
  IndexType stride = gridDim.x * blockDim.x;

  while (tid < nElements) {
    IndexType elementOffset = CatArrIndexToOffset<IndexType, Dims>::compute(
        os.tensorSize, os.tensorStride, dimSize, concatDim, tid);
    output[dataOffset + elementOffset] = data[tid];
    tid += stride;
  }
}

template <
    typename T,
    typename IndexType,
    int Dims,
    int batch_size,
    int stride_size,
    int alignment,
    int elems_per_vec>
__global__ void CatArrayBatchedCopy_vectorized(
    char* output,
    CatArrInputTensorMetadata<T, IndexType, batch_size, stride_size> inputs,
    TensorSizeStride<IndexType, CAT_ARRAY_MAX_INPUT_DIMS> os,
    const int concatDim,
    IndexType trailingSize) {
  IndexType tid = blockIdx.x * blockDim.x + threadIdx.x;
  IndexType nElements = inputs.nElements[blockIdx.y] / elems_per_vec;

  if (tid >= nElements) {
    return;
  }

  const char* data = reinterpret_cast<const char*>(inputs.input[blockIdx.y]);
  IndexType offset = inputs.offset[blockIdx.y] * trailingSize / elems_per_vec;
  IndexType dimSize = inputs.dimSize[blockIdx.y] * trailingSize / elems_per_vec;
  int64_t dataOffset = static_cast<int64_t>(offset) * alignment;
  IndexType stride = gridDim.x * blockDim.x;

  while (tid < nElements) {
    int64_t elementOffset = static_cast<int64_t>(
        CatArrIndexToOffset<IndexType, Dims>::compute(
            os.tensorSize, os.tensorStride, dimSize, concatDim, tid)) *
        alignment;
    using VecT = at::native::memory::aligned_vector<T, elems_per_vec>;
    auto vec = reinterpret_cast<const VecT*>(data + static_cast<int64_t>(alignment) * tid)[0];
    reinterpret_cast<VecT*>(output + dataOffset + elementOffset)[0] = vec;
    tid += stride;
  }
}

template <
    typename T,
    typename IndexType,
    int Dims,
    int batch_size,
    int stride_size,
    int aligned_vec_load_bytes>
__global__ void CatArrayBatchedCopy_alignedK_contig(
    T* output,
    CatArrInputTensorMetadata<T, IndexType, batch_size, stride_size> inputs,
    TensorSizeStride<IndexType, CAT_ARRAY_MAX_INPUT_DIMS> os,
    const int concatDim,
    IndexType dimStride) {
  constexpr int kILP = aligned_vec_load_bytes / sizeof(T) > 0
      ? aligned_vec_load_bytes / sizeof(T)
      : ALIGNED_VEC_LOAD_BYTES_16 / sizeof(T);

  IndexType inputOffset = (blockIdx.x * blockDim.x + threadIdx.x) * kILP;
  IndexType inputStride = gridDim.x * blockDim.x * kILP;

  IndexType nElements = inputs.nElements[blockIdx.y];
  if (inputOffset >= nElements) {
    return;
  }

  const T* data = inputs.input[blockIdx.y];
  IndexType offset = inputs.offset[blockIdx.y];
  IndexType dimSize = inputs.dimSize[blockIdx.y];
  IndexType dataOffset = offset * dimStride;

  IndexType v_elementOffset[kILP];
  T reg_data[kILP];

  while (inputOffset + kILP <= nElements) {
    for (int i = 0; i < kILP; ++i) {
      v_elementOffset[i] = CatArrIndexToOffset<IndexType, Dims>::compute(
          os.tensorSize, os.tensorStride, dimSize, concatDim, inputOffset + i);
    }

    using LT = at::native::memory::aligned_vector<T, kILP>;
    reinterpret_cast<LT*>(reg_data)[0] =
        const_cast<LT*>(reinterpret_cast<const LT*>(data + inputOffset))[0];

#pragma unroll
    for (int i = 0; i < kILP; ++i) {
      output[dataOffset + v_elementOffset[i]] = reg_data[i];
    }

    inputOffset += inputStride;
  }

  while (inputOffset < nElements) {
    v_elementOffset[0] = CatArrIndexToOffset<IndexType, Dims>::compute(
        os.tensorSize, os.tensorStride, dimSize, concatDim, inputOffset);
    output[dataOffset + v_elementOffset[0]] = data[inputOffset];
    ++inputOffset;
  }
}

} // namespace at::native::hpcc_cat::impl

namespace at::native::hpcc_cat {

using impl::CatArrIndexToOffset;
using impl::CatArrInputTensorMetadata;
using impl::CatArrayBatchedCopy;
using impl::CatArrayBatchedCopy_alignedK_contig;
using impl::CatArrayBatchedCopy_contig;
using impl::CatArrayBatchedCopy_vectorized;
using impl::getAdaptCatGrid;
using impl::getCatGrid;
using impl::getCatGridContig;
using impl::getNoPartialWriteCatGrid;
using impl::OpaqueType;
using impl::TensorSizeStride;

constexpr int CAT_ARRAY_BATCH_SIZE = impl::CAT_ARRAY_BATCH_SIZE;
constexpr int CAT_ARRAY_MAX_INPUT_DIMS = impl::CAT_ARRAY_MAX_INPUT_DIMS;
constexpr int num_threads_per_block = impl::num_threads_per_block;
constexpr int num_threads_per_block_no_partial = impl::num_threads_per_block_no_partial;

} // namespace at::native::hpcc_cat
