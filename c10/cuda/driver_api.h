#pragma once
#include <cuda.h>
#define NVML_NO_UNVERSIONED_FUNC_DEFS
#include <nvml.h>

#ifdef USE_HPCC
  #include <htsml/HtSml.h>
#endif

#define C10_CUDA_DRIVER_CHECK(EXPR)                                        \
  do {                                                                     \
    CUresult __err = EXPR;                                                 \
    if (__err != CUDA_SUCCESS) {                                           \
      const char* err_str;                                                 \
      CUresult get_error_str_err [[maybe_unused]] =                        \
          c10::cuda::DriverAPI::get()->cuGetErrorString_(__err, &err_str); \
      if (get_error_str_err != CUDA_SUCCESS) {                             \
        TORCH_CHECK(false, "CUDA driver error: unknown error");            \
      } else {                                                             \
        TORCH_CHECK(false, "CUDA driver error: ", err_str);                \
      }                                                                    \
    }                                                                      \
  } while (0)

#ifdef USE_HPCC
  // Mars HPCC: map CUDA driver API names onto the Mars runtime (wcu*) and
  // NVML API names onto HtSml (htSml*) equivalents. The 2.6 driver APIs added
  // since 2.4 are included as well so that c10d symmetric-memory code
  // compiles against the HPCC runtime.
  #define C10_LIBCUDA_DRIVER_API(_)                                 \
    _(cuDeviceGetAttribute, wcuDeviceGetAttribute)                   \
    _(cuMemAddressReserve, wcuMemAddressReserve)                     \
    _(cuMemRelease, wcuMemRelease)                                   \
    _(cuMemMap, wcuMemMap)                                           \
    _(cuMemAddressFree, wcuMemAddressFree)                           \
    _(cuMemSetAccess, wcuMemSetAccess)                               \
    _(cuMemUnmap, wcuMemUnmap)                                       \
    _(cuMemCreate, wcuMemCreate)                                     \
    _(cuMemGetAllocationGranularity, wcuMemGetAllocationGranularity) \
    _(cuMemExportToShareableHandle, wcuMemExportToShareableHandle)   \
    _(cuMemImportFromShareableHandle, wcuMemImportFromShareableHandle) \
    _(cuMemsetD32Async, wcuMemsetD32Async)                           \
    _(cuStreamWriteValue32, wcuStreamWriteValue32)                   \
    _(cuGetErrorString, wcuGetErrorString)

  // The Mars runtime does not provide multicast driver APIs.
  #define C10_LIBCUDA_DRIVER_API_12030(_)

  #define C10_NVML_DRIVER_API(_)                                                      \
    _(nvmlInit_v2, htSmlInit)                                                         \
    _(nvmlDeviceGetHandleByPciBusId_v2, htSmlExDeviceGetHandleByUUID)                 \
    _(nvmlDeviceGetNvLinkRemoteDeviceType, htSmlExDeviceGetMarsLinkRemoteDeviceType) \
    _(nvmlDeviceGetNvLinkRemotePciInfo_v2, htSmlExDeviceGetMarsLinkRemotePciInfo_v2) \
    _(nvmlDeviceGetComputeRunningProcesses, htSmlExDeviceGetComputeRunningProcesses)
#else
  #define C10_LIBCUDA_DRIVER_API(_)   \
    _(cuDeviceGetAttribute)           \
    _(cuMemAddressReserve)            \
    _(cuMemRelease)                   \
    _(cuMemMap)                       \
    _(cuMemAddressFree)               \
    _(cuMemSetAccess)                 \
    _(cuMemUnmap)                     \
    _(cuMemCreate)                    \
    _(cuMemGetAllocationGranularity)  \
    _(cuMemExportToShareableHandle)   \
    _(cuMemImportFromShareableHandle) \
    _(cuMemsetD32Async)               \
    _(cuStreamWriteValue32)           \
    _(cuGetErrorString)

#if defined(CUDA_VERSION) && (CUDA_VERSION >= 12030)
#define C10_LIBCUDA_DRIVER_API_12030(_) \
  _(cuMulticastAddDevice)               \
  _(cuMulticastBindMem)                 \
  _(cuMulticastCreate)
#else
#define C10_LIBCUDA_DRIVER_API_12030(_)
#endif

#define C10_NVML_DRIVER_API(_)           \
  _(nvmlInit_v2)                         \
  _(nvmlDeviceGetHandleByPciBusId_v2)    \
  _(nvmlDeviceGetNvLinkRemoteDeviceType) \
  _(nvmlDeviceGetNvLinkRemotePciInfo_v2) \
  _(nvmlDeviceGetComputeRunningProcesses)
#endif

namespace c10::cuda {

#ifdef USE_HPCC
  struct DriverAPI {
  #define CREATE_MEMBER(name,name1) decltype(&name1) name##_;
    C10_LIBCUDA_DRIVER_API(CREATE_MEMBER)
    C10_NVML_DRIVER_API(CREATE_MEMBER)
  #undef CREATE_MEMBER
    static DriverAPI* get();
    static void* get_nvml_handle();
  };
#else
  struct DriverAPI {
  #define CREATE_MEMBER(name) decltype(&name) name##_;
    C10_LIBCUDA_DRIVER_API(CREATE_MEMBER)
    C10_LIBCUDA_DRIVER_API_12030(CREATE_MEMBER)
    C10_NVML_DRIVER_API(CREATE_MEMBER)
  #undef CREATE_MEMBER
    static DriverAPI* get();
    static void* get_nvml_handle();
  };
#endif

} // namespace c10::cuda
