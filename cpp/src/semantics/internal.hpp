// Private helpers of the semantics module.
#pragma once

#include <algorithm>
#include <atomic>

#include "ov3d/parallel.hpp"

namespace ov3d {
namespace semantics_detail {

// Run fn(scratch, k) for k in [0, n) with dynamic scheduling: one task per pool thread plus the caller,
// each with its own scratch from make(). Every item must write only its own outputs, so the results do
// not depend on the number of threads. Without a pool everything runs on the caller.
template <class Make, class F>
void dynamic_for(ThreadPool* pool, i64 n, const Make& make, const F& fn) {
  std::atomic<i64> next{0};
  auto worker = [&](i64, i64) {
    auto scratch = make();
    for (i64 k = next.fetch_add(1); k < n; k = next.fetch_add(1)) fn(scratch, k);
  };
  const i64 tasks = pool ? std::min<i64>(pool_workers(pool), n) : 1;
  if (tasks > 1) {
    pool->parallel_for(0, tasks, 1, worker);
  } else if (n > 0) {
    worker(0, 1);
  }
}

}  // namespace semantics_detail
}  // namespace ov3d
