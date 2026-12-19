#pragma once

#include <c10/core/DispatchKey.h>
#include <c10/core/impl/LocalDispatchKeySet.h>

namespace at::hpcc {
inline bool get_hpcc_enable_hpccopt_key(){
  static char const* temp = std::getenv("PYTORCH_ENABLE_HPCCOPT_KEY"); \
  return temp != nullptr;
}


inline bool getHpccOptEnabled() {
  return !c10::impl::tls_is_dispatch_key_excluded(c10::DispatchKey::HpccOpt);
}

inline void setHpccOptEnabled(bool enabled) {
  c10::impl::tls_set_dispatch_key_excluded(c10::DispatchKey::HpccOpt, !enabled);
}

} // namespace at::hpcc
