#pragma once

#include <cuda_runtime.h>

#include <ATen/native/cuda/hpcc_kernels/kernel_selector/Tunable.h>

namespace at::native::hpcc::kernel_selector  {

class StreamTimer : public ITimer {
  public:
    StreamTimer();
    ~StreamTimer() override;

    void Start() override;

    void End() override;

    float Duration() override;

  private:
    cudaEvent_t start_{};
    cudaEvent_t end_{};
};

} // at::native::hpcc::kernel_selector
