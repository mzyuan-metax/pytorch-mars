#pragma once

#include <c10/macros/Export.h>
#include <c10/util/StringUtil.h>

#include <string>

namespace c10::ht_torch_log {

enum class LogLevel : int {
  Critical = 0,
  Error = 1,
  Warn = 2,
  Info = 3,
  Debug = 4,
  Trace = 5,
};

C10_API bool is_log_enabled(LogLevel level);

C10_API void log_mctorch_message(
    LogLevel level,
    const char* file,
    int line,
    const char* function,
    std::string message);

template <typename... Args>
inline void log(
    LogLevel level,
    const char* file,
    int line,
    const char* function,
    const Args&... args) {

  if (!is_log_enabled(level)) {
    return;
  }

  log_mctorch_message(level, file, line, function, c10::str(args...));
}

} // namespace c10::ht_torch_log

#define MCTORCH_LOG_CRITICAL(...)                                                  \
  ::c10::ht_torch_log::log(                                                        \
      ::c10::ht_torch_log::LogLevel::Critical, __FILE__, __LINE__, __func__,       \
      __VA_ARGS__)

#define MCTORCH_LOG_ERROR(...)                                                     \
  ::c10::ht_torch_log::log(                                                        \
      ::c10::ht_torch_log::LogLevel::Error, __FILE__, __LINE__, __func__,          \
      __VA_ARGS__)

#define MCTORCH_LOG_WARN(...)                                                      \
  ::c10::ht_torch_log::log(                                                        \
      ::c10::ht_torch_log::LogLevel::Warn, __FILE__, __LINE__, __func__,           \
      __VA_ARGS__)

#define MCTORCH_LOG_INFO(...)                                                      \
  ::c10::ht_torch_log::log(                                                        \
      ::c10::ht_torch_log::LogLevel::Info, __FILE__, __LINE__, __func__,           \
      __VA_ARGS__)

#define MCTORCH_LOG_DEBUG(...)                                                     \
  ::c10::ht_torch_log::log(                                                        \
      ::c10::ht_torch_log::LogLevel::Debug, __FILE__, __LINE__, __func__,          \
      __VA_ARGS__)

#define MCTORCH_LOG_TRACE(...)                                                     \
  ::c10::ht_torch_log::log(                                                        \
      ::c10::ht_torch_log::LogLevel::Trace, __FILE__, __LINE__, __func__,          \
      __VA_ARGS__)
