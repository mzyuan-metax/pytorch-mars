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
#if !defined(USE_ROCM)
#define NCCL_HAS_SYMMEM_DEVICE_SUPPORT
#include <nccl_device.h>
#endif
#endif
#endif // USE_HPCC

// TODO:HPCC one-sided APIs operate on NCCL symmetric-memory windows and
// therefore depend on NCCL_HAS_SYMMEM_SUPPORT; gate with USE_HPCC as well so
// the hccl build (symm mem disabled above) compiles the #else stubs instead
// of referencing disabled types (NCCLSymmetricMemory / NCCLDevCommManager).
#ifndef USE_HPCC
#if NCCL_VERSION_CODE >= NCCL_VERSION(2, 29, 0)
#define NCCL_HAS_ONE_SIDED_API
#endif
#endif // USE_HPCC

#if defined(NCCL_HAS_SYMMEM_DEVICE_SUPPORT) && \
    NCCL_VERSION_CODE >= NCCL_VERSION(2, 29, 7)
#define NCCL_DEVICE_HAS_REDUCE_COPY
#endif
#endif // USE_NCCL
