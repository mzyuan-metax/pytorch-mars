#include <hcblas/hcblas.h>
#include <ATen/cuda/CUDAContext.h>
#include <common/hpcc_fp16.hpp>
#include <ATen/TensorIndexing.h>
#include <ATen/ATen.h>
#include <ATen/core/TensorBody.h>
#include <ATen/core/TensorBase.h>
typedef enum { MCBLAS_COL_MAJOR = 0, MCBLAS_ROW_MAJOR = 1 } hcblasLayOut_t;
HCBLASAPIENTRY hcblasStatus_t flashattention(hcblasHandle_t handle,
                                              hcblas_half *Q,
                                              hcblas_half *K,
                                              hcblas_half *V,
                                              int batch_count0,
                                              int batch_count1,
                                              int mQ,
                                              int nQ,
                                              int ldbc0Q,
                                              int ldbc1Q,
                                              int ldmQ,
                                              int mK,
                                              int nK,
                                              int ldbc0K,
                                              int ldbc1K,
                                              int ldmK,
                                              int mV,
                                              int nV,
                                              int ldbc0V,
                                              int ldbc1V,
                                              int ldmV,
                                              hcblas_half *O,
                                              int mO,
                                              int nO,
                                              int ldbc0O,
                                              int ldbc1O,
                                              int ldmO,
                                              hcblasLayOut_t layout = MCBLAS_ROW_MAJOR);

namespace at{
namespace native {
    Tensor _scaled_dot_product_mha_blas_cuda(const Tensor& query_, const Tensor& key, const Tensor& value, double dropout_p, bool is_causal){
        // HPCC 3.10.2.6 SDK capability gap: the MHA-BLAS flashattention backend
        // symbol (provided by the older reference hcblas library) is not exported by
        // /opt/hpcc/lib/libhcblas.so in HPCC 3.10.2.6 (verified: nm=0; the
        // hcblas_htcore*.hcfb blobs carry no ELF exports). Op registration and
        // schema are preserved; fail cleanly at runtime. Use
        // torch.nn.functional.scaled_dot_product_attention or the math /
        // mem-efficient attention paths instead.
        TORCH_CHECK(false, "_scaled_dot_product_mha_blas_cuda is not available on HPCC 3.10.2.6: the MHA-BLAS flashattention backend symbol is missing from hcblas (SDK capability gap). Use torch.nn.functional.scaled_dot_product_attention or the math/mem-efficient attention paths.");
    }
}}
