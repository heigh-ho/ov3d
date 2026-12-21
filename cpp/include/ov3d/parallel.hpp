// Thread pool used by every stage of the C++ pipeline.
//
// * ``parallel_for`` splits [begin, end) into chunks; the calling thread participates and only waits
//   for helpers that actually started, so it is safe to call from inside pool tasks (nested use).
// * ``TaskGroup`` tracks fire-and-forget tasks; ``wait`` helps by executing queued tasks, so it is
//   also safe on worker threads. The first exception thrown by any task is rethrown by ``wait``.
//   The task ``wait`` picks up may belong to someone else (e.g. a scene's frame worker), so it
//   can return up to that task's duration after its own group finished.
// * Background tasks (``enqueue_background``, a background ``TaskGroup``) are run by the workers only when no
//   other task is queued, and never by ``wait`` or ``try_run_one``: work done ahead of need (a scene's
//   frame_pre runs while its mesh is segmented) neither delays the tasks others wait for nor a ``wait``.
// * A pool with 0 workers runs every task inline, inside ``enqueue``.
// * The pool object never moves: ``resize`` (and ``set_global_threads``) change the number of workers
//   in place, so pointers to the pool held by running work (e.g. a Scene) stay valid.
// * Results must not depend on the number of threads or on scheduling: chunks write their own outputs,
//   and a floating-point reduction either runs inside one item or combines fixed chunks in chunk order,
//   never in completion order.
#pragma once

#include <atomic>
#include <condition_variable>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "ov3d/common.hpp"

namespace ov3d {

class ThreadPool {
 public:
  explicit ThreadPool(int num_threads);
  ~ThreadPool();
  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  int num_threads() const { return num_threads_.load(std::memory_order_acquire); }
  void enqueue(std::function<void()> task);
  // A task the workers run only when no other task is queued (see above).
  void enqueue_background(std::function<void()> task);
  // Enqueue ``copies`` instances of the same task with one lock acquisition and one wake-up.
  void enqueue_copies(const std::function<void()>& task, i64 copies);
  // Pop and run one queued (not background) task on the calling thread; false if there was none.
  bool try_run_one();
  // Change the number of workers (>= 1) in place; queued and running tasks are kept. Safe while other
  // threads use the pool; shrinking waits for the retiring workers' current tasks. Must not be called
  // from a task running on this pool.
  void resize(int num_threads);

  template <class F>
  void parallel_for(i64 begin, i64 end, i64 grain, F&& fn);

  // Process-wide pool (created on first use with ``default_threads()`` workers; never replaced or
  // destroyed, so it outlives every caller, also at process exit). A fork()ed child, which inherits
  // none of the workers, gets a new pool of the parent's size on first use.
  static ThreadPool& global();
  // Resize the global pool in place (no-op if the size is unchanged); safe while work is in flight.
  static void set_global_threads(int num_threads);
  // OV3D_CPU_WORKERS (one base-10 integer) clamped to [1, CPUs in the affinity mask]; otherwise that CPU count.
  static int default_threads();

 private:
  void worker_loop(int index);
  void run_loop(i64 begin, i64 end, i64 grain, std::function<void(i64, i64)> body);
  void shutdown();
  std::mutex resize_mutex_;          // serialises resize(); guards workers_
  std::vector<std::thread> workers_;
  std::atomic<int> num_threads_{0};
  std::deque<std::function<void()>> queue_;
  std::deque<std::function<void()>> background_;  // run by workers when queue_ is empty
  std::mutex mutex_;
  std::condition_variable cv_;

  // One slot per concurrent parallel_for, including nested calls. Slots live as long as the pool:
  // workers may see a stale available bit, but can only read the body after claiming a chunk.
  struct alignas(64) Loop {
    std::atomic<i64> left{0};
    i64 chunks, begin, end, grain;
    std::function<void(i64, i64)> body;
    alignas(64) std::atomic<i64> done{0};
    std::exception_ptr error;
    std::atomic<bool> waiting{false};
    std::condition_variable finished;
  };
  Loop loops_[32];
  std::atomic<u32> busy_{0};       // reserved by callers until all their chunks finish
  std::atomic<u32> available_{0};  // subset advertised to helpers while chunks remain

  std::atomic<int> sleeping_{0};
  std::atomic<bool> queued_{false};  // hint to spinning workers that a queue needs attention
  void help_loop(u32 bit);
  int active_ = 0;                   // guarded by mutex_: workers with index >= active_ retire
  bool stopping_ = false;
};

class TaskGroup {
 public:
  // A background group queues its tasks with enqueue_background: ``wait`` then helps with other tasks only.
  explicit TaskGroup(ThreadPool& pool, bool background = false)
      : pool_(pool), background_(background), state_(std::make_shared<State>()) {}
  ~TaskGroup();
  TaskGroup(const TaskGroup&) = delete;
  TaskGroup& operator=(const TaskGroup&) = delete;

  template <class F>
  void run(F&& fn) {
    auto state = state_;
    {
      std::lock_guard<std::mutex> lock(state->mutex);
      ++state->pending;
    }
    try {
      std::function<void()> task = [state, f = std::forward<F>(fn)]() mutable {
        try {
          f();
        } catch (...) {
          std::lock_guard<std::mutex> lock(state->mutex);
          if (!state->error) state->error = std::current_exception();
        }
        std::lock_guard<std::mutex> lock(state->mutex);
        if (--state->pending == 0) state->cv.notify_all();
      };
      if (background_) {
        pool_.enqueue_background(std::move(task));
      } else {
        pool_.enqueue(std::move(task));
      }
    } catch (...) {  // not queued (out of memory): nothing waits for it
      std::lock_guard<std::mutex> lock(state->mutex);
      --state->pending;
      throw;
    }
  }
  // ``help`` false: wait without running queued tasks (a queued task, e.g. a scene's frame worker, may run long).
  void wait(bool help = true);

 private:
  struct State {
    std::mutex mutex;
    std::condition_variable cv;
    i64 pending = 0;
    std::exception_ptr error;
  };
  ThreadPool& pool_;
  bool background_;
  std::shared_ptr<State> state_;
};

// Threads that run the chunks of a parallel_for on ``pool``: its workers and the caller (1 without a pool).
inline i64 pool_workers(const ThreadPool* pool) { return pool ? static_cast<i64>(pool->num_threads()) + 1 : 1; }

// fn(a, b) over [begin, end) in chunks of ``grain`` on ``pool`` (ThreadPool::parallel_for), or as a single
// call fn(begin, end) on the calling thread without a pool. Nothing runs for an empty range.
template <class F>
void parallel_for(ThreadPool* pool, i64 begin, i64 end, i64 grain, F&& fn) {
  if (pool) {
    pool->parallel_for(begin, end, grain, fn);
  } else if (end > begin) {
    fn(begin, end);
  }
}

// ----------------------------------------------------------------------------------------------
template <class F>
void ThreadPool::parallel_for(i64 begin, i64 end, i64 grain, F&& fn) {
  if (end <= begin) return;
  if (grain < 1) grain = 1;
  if (end - begin <= grain || num_threads() == 0) {
    fn(begin, end);
    return;
  }
  run_loop(begin, end, grain, [&fn](i64 a, i64 b) { fn(a, b); });
}

}  // namespace ov3d
