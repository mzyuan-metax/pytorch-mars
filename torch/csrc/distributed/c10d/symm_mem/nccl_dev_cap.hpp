#pragma once

#if USE_NCCL

#include <nccl.h>
#include <torch/csrc/cuda/nccl.h>

#ifndef USE_HPCC
#if NCCL_VERSION_CODE >= NCCL_VERSION(2, 27, 0)
#define NCCL_HAS_SYMMEM_SUPPORT
#endif
#endif

// TODO:HPCC
#ifndef USE_HPCC
#if NCCL_VERSION_CODE >= NCCL_VERSION(2, 28, 0)
// The RCCL device API requires the 2.30.4 API and an nccl_device.h that host
// translation units can compile. Header presence and version macros alone do
// not establish host compatibility, so CMake probes the installed header.
#if !defined(USE_ROCM) ||                           \
    (NCCL_VERSION_CODE >= NCCL_VERSION(2, 30, 4) && \
     defined(RCCL_DEVICE_HEADER_HOST_COMPATIBLE))
#define NCCL_HAS_SYMMEM_DEVICE_SUPPORT
#include <nccl_device.h>
#endif
#endif
#endif // USE_HPCC

// Host-side device-communicator setup: ncclDevCommCreate together with
// ncclDevCommRequirements / NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER. These land
// in NCCL 2.29 (verified: absent in 2.28.9, present in 2.29.2), later than the
// device-side kernel symbols, so ops that construct a ncclDevComm gate on this
// rather than NCCL_HAS_SYMMEM_DEVICE_SUPPORT.
#if defined(NCCL_HAS_SYMMEM_DEVICE_SUPPORT) && \
    NCCL_VERSION_CODE >= NCCL_VERSION(2, 29, 0)
#define NCCL_HAS_DEVCOMM
#endif

// TODO:HPCC one-sided APIs operate on NCCL symmetric-memory windows and
// therefore depend on NCCL_HAS_SYMMEM_SUPPORT; gate with USE_HPCC as well so
// the hccl build (symm mem disabled above) compiles the #else stubs instead
// of referencing disabled types (NCCLSymmetricMemory / NCCLDevCommManager).
#ifndef USE_HPCC
#if defined(NCCL_HAS_SYMMEM_DEVICE_SUPPORT) && \
    NCCL_VERSION_CODE >= NCCL_VERSION(2, 29, 0)
#define NCCL_HAS_ONE_SIDED_API
#endif
#endif // USE_HPCC

// Device-side reduce/copy APIs were completed in NCCL 2.29.7.
#if defined(NCCL_HAS_SYMMEM_DEVICE_SUPPORT) && \
    NCCL_VERSION_CODE >= NCCL_VERSION(2, 29, 7)
#define NCCL_DEVICE_HAS_REDUCE_COPY
#endif

// Host-side CFT (Compute Fabric Transport) logical-endpoint queries:
// ncclGetPeerDeviceLeInfo / ncclGetMultimemDeviceLeInfo. They resolve a window
// offset into the `(leId, leOffset)` pair that the device-side `ncclCft`
// put/get/red family consumes, so a custom kernel can drive CFT without
// building a ncclDevComm. The LEs only exist if the communicator was created
// with `ncclConfig_t::hostCftMode` enabled (see NCCL_HAS_HOST_CFT_MODE).
// Not enabled on ROCm, where host-side CFT has not been validated.
#if defined(NCCL_HAS_SYMMEM_DEVICE_SUPPORT) && !defined(USE_ROCM) && \
    NCCL_VERSION_CODE >= NCCL_VERSION(2, 31, 2)
#define NCCL_HAS_HOST_CFT
#endif
#endif // USE_NCCL
