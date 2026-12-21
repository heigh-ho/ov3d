// Thread-safe stage timing (wall time per stage; concurrent stages each accumulate their own time,
// so their sum can exceed the scene's wall time). Disabled timing records nothing and reads no clock.
#pragma once

#include <chrono>
#include <map>
#include <mutex>
#include <string>

namespace ov3d {

class StageTimes {
 public:
  // Set before any thread uses the timer (it is not synchronized).
  void set_enabled(bool enabled) { enabled_ = enabled; }
  bool enabled() const { return enabled_; }
  // A classified interval contributes the same duration to its leaf and aggregate, under one lock.
  void add(const std::string& name, double seconds, const char* aggregate = nullptr) {
    if (!enabled_) return;
    std::lock_guard<std::mutex> lock(mutex_);
    times_[name] += seconds;
    if (aggregate) times_[aggregate] += seconds;
  }
  void touch(const std::string& name) {  // ensure a stage is reported (possibly with 0 s)
    if (!enabled_) return;
    std::lock_guard<std::mutex> lock(mutex_);
    times_.emplace(name, 0.0);
  }
  std::map<std::string, double> snapshot() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return times_;
  }

 private:
  mutable std::mutex mutex_;
  std::map<std::string, double> times_;
  bool enabled_ = true;
};

class ScopedStage {
 public:
  ScopedStage(StageTimes* times, const char* name, const char* aggregate = nullptr)
      : times_(times && times->enabled() ? times : nullptr),
        name_(name),
        aggregate_(aggregate),
        start_(times_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{}) {}
  ~ScopedStage() { stop(); }
  void stop() {
    if (!times_) return;
    const auto dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_).count();
    times_->add(name_, dt, aggregate_);
    times_ = nullptr;
  }

 private:
  StageTimes* times_;
  const char* name_;
  const char* aggregate_;
  std::chrono::steady_clock::time_point start_;
};

}  // namespace ov3d
