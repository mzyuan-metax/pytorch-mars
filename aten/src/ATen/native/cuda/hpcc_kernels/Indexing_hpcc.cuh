#pragma once
#include<sstream>

namespace at::native {

void print_indexing_backward_kernel(Tensor & self, IOptTensorListRef indices, const Tensor & value, bool accumulate, bool unsafe) {
  std::ostringstream oss;
  oss << "print_indexing_backward_kernel:";

  oss << "self shape(";
  for (int64_t i = 0; i < self.dim(); ++i)
        oss << to_string(self.size(i)) << ",";
  oss << ") stride(";
  for (int64_t i = 0; i < self.dim(); ++i)
      oss << to_string(self.stride(i)) << ",";
  oss << ") dtype:" << c10::str(self.scalar_type()) <<";";

  oss << "value shape(";
  for (int64_t i = 0; i < value.dim(); ++i)
        oss << to_string(value.size(i)) << ",";
  oss << ") stride(";
  for (int64_t i = 0; i < value.dim(); ++i)
      oss << to_string(value.stride(i)) << ",";
  oss << ") dtype:" << c10::str(value.scalar_type()) <<";";

  for (const auto& tensor : indices) {
    if (tensor.has_value() && tensor->defined()) {
      oss << "indices shape(";
      for (int64_t i = 0; i < tensor->dim(); ++i)
            oss << to_string(tensor->size(i)) << ",";
      oss << ") stride(";
      for (int64_t i = 0; i < tensor->dim(); ++i)
          oss << to_string(tensor->stride(i)) << ",";
      oss << ") dtype:" << c10::str(tensor->scalar_type()) <<";";
    } else {
      oss << "indices None;";
    }
  }

  oss << "accumulate:" << to_string(accumulate) << ", unsafe:" << to_string(unsafe) << "\n";
  printf(oss.str().c_str());
}

void print_indexing_backward_kernel_solved(const Tensor &src_, 
                                           const Tensor &expandedValue,
                                            Tensor &linearIndex,
                                            Tensor &orig_indices,
                                            Tensor &sorted_indices,
                                           int64_t num_indices, int64_t sliceSize, int64_t strideBefore, int64_t nElemBefore, bool accumulate) {
  std::ostringstream oss;
  oss << "print_indexing_backward_kernel_solved:";

  oss << "src_ shape(";
  for (int64_t i = 0; i < src_.dim(); ++i)
        oss << to_string(src_.size(i)) << ",";
  oss << ") stride(";
  for (int64_t i = 0; i < src_.dim(); ++i)
      oss << to_string(src_.stride(i)) << ",";
  oss << ") dtype:" << c10::str(src_.scalar_type()) <<";";

  oss << "expandedValue shape(";
  for (int64_t i = 0; i < expandedValue.dim(); ++i)
        oss << to_string(expandedValue.size(i)) << ",";
  oss << ") stride(";
  for (int64_t i = 0; i < expandedValue.dim(); ++i)
      oss << to_string(expandedValue.stride(i)) << ",";
  oss << ") dtype:" << c10::str(expandedValue.scalar_type()) <<";";

  oss << "linearIndex shape(";
  for (int64_t i = 0; i < linearIndex.dim(); ++i)
        oss << to_string(linearIndex.size(i)) << ",";
  oss << ") stride(";
  for (int64_t i = 0; i < linearIndex.dim(); ++i)
      oss << to_string(linearIndex.stride(i)) << ",";
  oss << ") dtype:" << c10::str(linearIndex.scalar_type()) <<";";

  oss << "orig_indices shape(";
  for (int64_t i = 0; i < orig_indices.dim(); ++i)
        oss << to_string(orig_indices.size(i)) << ",";
  oss << ") stride(";
  for (int64_t i = 0; i < orig_indices.dim(); ++i)
      oss << to_string(orig_indices.stride(i)) << ",";
  oss << ") dtype:" << c10::str(orig_indices.scalar_type()) <<";";

  oss << "sorted_indices shape(";
  for (int64_t i = 0; i < sorted_indices.dim(); ++i)
        oss << to_string(sorted_indices.size(i)) << ",";
  oss << ") stride(";
  for (int64_t i = 0; i < sorted_indices.dim(); ++i)
      oss << to_string(sorted_indices.stride(i)) << ",";
  oss << ") dtype:" << c10::str(sorted_indices.scalar_type()) <<";";

  oss << "num_indices:" << to_string(num_indices) << ", sliceSize:" << to_string(sliceSize)
        << ", strideBefore:" << to_string(strideBefore) << ", nElemBefore:" << to_string(nElemBefore)
        << ", accumulate:" << to_string(accumulate) << "\n";
  printf(oss.str().c_str());
}


template <typename scalar_t, int SZ>
__global__ void indexing_backward_kernel_opt(
  int64_t* sorted_indices, int64_t* indices, scalar_t* grad_output, scalar_t* grad_weight,
  int64_t numel, int64_t stride, int64_t stride_before, int64_t outer_dim, bool accumulate) {
  // this kernel only for sliceSize == stride == self.size(1): should sliceSize % (warp_size*UNROLL) == 0,
  // we need handle the self all, in another way, we need load and store all the self value.
  // for sliceSize == stride == 1, the original kernel only load some value from the self and src, so in this
  // situation, the load and store instrction maybe only a little
  using opmath_t = at::opmath_type<scalar_t>;
  using MemoryT = at::native::memory::aligned_vector<scalar_t, SZ>;

  for (int64_t z = blockIdx.z; z < outer_dim; z += gridDim.z){
    int64_t idx = blockIdx.x * blockDim.y + threadIdx.y;
    if (idx < numel
        && (idx == 0 || sorted_indices[idx] != sorted_indices[idx - 1])){
      do {
        int64_t start_feature = threadIdx.x * SZ + blockIdx.y * blockDim.x * SZ;
        // if not accumulate, we only keep the last duplicate index so skip those before it
        if (!accumulate && (idx < numel - 1) && sorted_indices[idx] == sorted_indices[idx + 1]) {
          idx++;
          continue;
        }
        const int64_t weight_row = ((int64_t) sorted_indices[idx]) * stride + z * stride_before;
        const int64_t grad_row = ((int64_t) indices[idx]) * stride + z * numel * stride;
        const opmath_t scale = (opmath_t)1.0;

        opmath_t gradient[SZ];
        opmath_t weight[SZ];

        scalar_t gradient_val[SZ];
        scalar_t weight_val[SZ];
        MemoryT* p_ld_grad = reinterpret_cast<MemoryT*>(&gradient_val);
        MemoryT* p_ld_weight = reinterpret_cast<MemoryT*>(&weight_val);

        while (start_feature < stride) {
          int64_t feature_dim = start_feature + SZ - 1;
          if (feature_dim < stride) {
            // load SZ grad value
            *p_ld_grad = *reinterpret_cast<MemoryT*>(grad_output + grad_row + start_feature);
            if (accumulate) {
              // load SZ weight value
              *p_ld_weight = *reinterpret_cast<MemoryT*>(grad_weight + weight_row + start_feature);
            }
            #pragma unroll
            for (int ii = 0; ii < SZ; ii++) {
              gradient[ii] = static_cast<opmath_t>(gradient_val[ii]);
              if (accumulate) {
                weight[ii] = static_cast<opmath_t>(weight_val[ii]);
              }
            }

            #pragma unroll
            for (int ii = 0; ii < SZ; ii++) {
              if (accumulate) {
                weight[ii] += gradient[ii] * scale;
              } else {
                weight[ii] = gradient[ii] * scale;
              }
            }

            #pragma unroll
            for (int ii = 0; ii < SZ; ii++) {
              weight_val[ii] = static_cast<scalar_t>(weight[ii]);
            }
            MemoryT* out = reinterpret_cast<MemoryT*>(grad_weight + weight_row + start_feature);
            *out = *p_ld_weight;
          }

          start_feature += gridDim.y * blockDim.x * SZ;
        }

        idx++;
      } while (idx < numel && sorted_indices[idx] == sorted_indices[idx - 1]);
    }
  }
}


//block:(64,4);
//grid:(num_indices/4, sliceSize/(64*4), nElemBefore)
template <typename scalar_t, int SZ>
__global__ void indexing_backward_kernel_opt1(
  int64_t* sorted_indices,    //sorted_indices
  int64_t* indices,           //orig_indices
  scalar_t* grad_output,      //expandedValue
  scalar_t* grad_weight,      //src_
  int64_t numel,              //num_indices
  int64_t stride,             //sliceSize
  int64_t stride_before,      //strideBefore
  int64_t outer_dim,          //nElemBefore
  bool accumulate
  ) {
  using opmath_t = at::opmath_type<scalar_t>;
  using MemoryT = at::native::memory::aligned_vector<scalar_t, SZ>;

  for (int64_t z = blockIdx.z; z < outer_dim; z += gridDim.z){
    int64_t idx = blockIdx.x * blockDim.y + threadIdx.y;
    if (idx < numel
        && (idx == 0 || sorted_indices[idx] != sorted_indices[idx - 1])){
      do {

        if (!accumulate && (idx < numel - 1) && sorted_indices[idx] == sorted_indices[idx + 1]) {
          idx++;
          continue;
        }
        const int64_t weight_row = ((int64_t) sorted_indices[idx]) * stride + z * stride_before;
        const int64_t grad_row = ((int64_t) indices[idx]) * stride + z * numel * stride;
        const opmath_t scale = (opmath_t)1.0;

        opmath_t gradient[SZ];
        opmath_t weight[SZ];

        MemoryT gradient_val;
        MemoryT weight_val;

        int64_t start_feature = threadIdx.x * SZ + blockIdx.y * blockDim.x * SZ;
        while (start_feature < stride) {
          gradient_val = *reinterpret_cast<MemoryT*>(grad_output + grad_row + start_feature);
          if (accumulate) {
            weight_val = *reinterpret_cast<MemoryT*>(grad_weight + weight_row + start_feature);
          }

          #pragma unroll
          for (int ii = 0; ii < SZ; ii++) {
            if (accumulate) {
              weight[ii] = static_cast<opmath_t>(weight_val.val[ii]) + static_cast<opmath_t>(gradient_val.val[ii]) * scale;
            } else {
              weight[ii] = static_cast<opmath_t>(gradient_val.val[ii]) * scale;
            }
          }

          #pragma unroll
          for (int ii = 0; ii < SZ; ii++) {
            weight_val.val[ii] = static_cast<scalar_t>(weight[ii]);
          }
          *(reinterpret_cast<MemoryT*>(grad_weight + weight_row + start_feature)) = weight_val;

          start_feature += gridDim.y * blockDim.x * SZ;
        }
        idx++;
      } while (idx < numel && sorted_indices[idx] == sorted_indices[idx - 1]);
    }
  }
}

template <typename scalar_t>
__global__ void indexing_backward_kernel_stride_1_opt0(
  const int64_t* sorted_indices, const int64_t* indices, const scalar_t* grad_output, scalar_t* grad_weight,
  int64_t numel, int64_t stride, int64_t stride_before, int64_t outer_dim, bool accumulate) {
  using opmath_t = at::opmath_type<scalar_t>;
  for (int64_t zt = blockIdx.x * blockDim.y + threadIdx.y; (zt * 2) < outer_dim; zt += gridDim.x * blockDim.y) {
    int64_t z = zt * 2 + threadIdx.x / (C10_WARP_SIZE / 2);
    if (z >= outer_dim) return;

    int64_t idx = threadIdx.x % (C10_WARP_SIZE / 2);
    int64_t crnt_sorted_idx = sorted_indices[idx];

    if ((idx < numel) && (idx == 0 || crnt_sorted_idx != sorted_indices[idx - 1])) {
      int64_t num_duplicates = 1;
      while (((idx + num_duplicates) < numel) && (sorted_indices[idx + num_duplicates] == crnt_sorted_idx)) {
        num_duplicates++;
      }

      const int64_t weight_row = crnt_sorted_idx * stride + z * stride_before;
      int64_t grad_row = 0;
      const opmath_t scale = (opmath_t)1.0;
      opmath_t gradient = (opmath_t)0.0;

      for (int64_t i = 0; i < num_duplicates; ++i) {
        grad_row = ((int64_t) indices[idx + i]) * stride + z * numel * stride;
        gradient += static_cast<opmath_t>(grad_output[grad_row]) * scale;
      }
      grad_weight[weight_row] = static_cast<scalar_t>(static_cast<opmath_t>(grad_weight[weight_row]) + gradient);
    }
  }
}

template <typename scalar_t>
__global__ void indexing_backward_kernel_stride_1_opt1(
  const int64_t* sorted_indices, const int64_t* indices, const scalar_t* grad_output, scalar_t* grad_weight,
  int64_t numel, int64_t stride, int64_t stride_before, int64_t outer_dim, bool accumulate) {
  using opmath_t = at::opmath_type<scalar_t>;

  for (int64_t z = blockIdx.x * blockDim.y + threadIdx.y; z < outer_dim; z += gridDim.x * blockDim.y) {
    int64_t idx = threadIdx.x;
    int64_t crnt_sorted_idx = sorted_indices[idx];

    if ((idx < numel) &&
        (idx == 0 || crnt_sorted_idx != sorted_indices[idx - 1]))
    {
      int64_t num_duplicates = 1;
      while (((idx + num_duplicates) < numel) && (sorted_indices[idx + num_duplicates] == crnt_sorted_idx)) {
        num_duplicates++;
      }

      const int64_t weight_row = crnt_sorted_idx * stride + z * stride_before;
      int64_t grad_row = 0;
      const opmath_t scale = (opmath_t)1.0;
      opmath_t gradient = (opmath_t)0.0;

      for (int64_t i = 0; i < num_duplicates; ++i) {
        grad_row = ((int64_t) indices[idx + i]) * stride + z * numel * stride;
        gradient += static_cast<opmath_t>(grad_output[grad_row]) * scale;
      }
      grad_weight[weight_row] = static_cast<scalar_t>(static_cast<opmath_t>(grad_weight[weight_row]) + gradient);
    }
  }
}

}