#include "ov3d/parallel.hpp"

#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <memory>

namespace ov3d {

namespace {
// Short gaps between adjacent loops are common in proposal generation and scoring.
constexpr int kSpins = 4096;
inline void relax() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#endif
}
}  // namespace

ThreadPool::ThreadPool(int num_threads) {
  if (num_threads <= 0) return;  // no workers: tasks run inline
  try {
    resize(num_threads);
  } catch (...) {
    // A thread could not be started (resource limits): stop the ones that did, otherwise destroying
    // the members would block in ~condition_variable under their waits (or terminate in ~thread).
    shutdown();
    throw;
  }
}

ThreadPool::~ThreadPool() { shutdown(); }

void ThreadPool::shutdown() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stopping_ = true;
  }
  cv_.notify_all();
  for (auto& t : workers_) t.join();  // workers drain the queue first
  workers_.clear();
  num_threads_.store(0, std::memory_order_release);
}

void ThreadPool::resize(int num_threads) {
  if (num_threads < 1) throw ValueError("number of threads must be >= 1");
  std::lock_guard<std::mutex> guard(resize_mutex_);
  const int current = static_cast<int>(workers_.size());
  if (num_threads == current) return;
  if (num_threads > current) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      active_ = num_threads;
    }
    try {
      workers_.reserve(static_cast<size_t>(num_threads));
      for (int i = current; i < num_threads; ++i) workers_.emplace_back([this, i] { worker_loop(i); });
    } catch (...) {  // keep the workers that started
      const int started = static_cast<int>(workers_.size());
      {
        std::lock_guard<std::mutex> lock(mutex_);
        active_ = started;
      }
      num_threads_.store(started, std::memory_order_release);
      throw;
    }
    num_threads_.store(num_threads, std::memory_order_release);
    return;
  }
  // Shrink: workers [num_threads, current) leave after their current task; the queue stays with the
  // others (a retiring worker passes on a wake-up it may have consumed, see worker_loop).
  num_threads_.store(num_threads, std::memory_order_release);
  {
    std::lock_guard<std::mutex> lock(mutex_);
    active_ = num_threads;
  }
  cv_.notify_all();
  for (int i = num_threads; i < current; ++i) workers_[static_cast<size_t>(i)].join();
  workers_.erase(workers_.begin() + num_threads, workers_.end());
}

void ThreadPool::enqueue(std::function<void()> task) {
  if (num_threads() == 0) {  // no workers: run inline
    task();
    return;
  }
  {
    std::lock_guard<std::mutex> lock(mutex_);
    queue_.push_back(std::move(task));
    queued_.store(true, std::memory_order_relaxed);
  }
  cv_.notify_one();
}

void ThreadPool::enqueue_background(std::function<void()> task) {
  if (num_threads() == 0) {  // no workers: run inline
    task();
    return;
  }
  {
    std::lock_guard<std::mutex> lock(mutex_);
    background_.push_back(std::move(task));
    queued_.store(true, std::memory_order_relaxed);
  }
  cv_.notify_one();
}

void ThreadPool::enqueue_copies(const std::function<void()>& task, i64 copies) {
  if (copies <= 0) return;
  const i64 workers = num_threads();
  if (workers == 0) {
    for (i64 i = 0; i < copies; ++i) task();
    return;
  }
  {
    std::lock_guard<std::mutex> lock(mutex_);
    for (i64 i = 0; i < copies; ++i) queue_.push_back(task);
    queued_.store(true, std::memory_order_relaxed);
  }
  if (copies >= workers) {
    cv_.notify_all();
  } else {
    for (i64 i = 0; i < copies; ++i) cv_.notify_one();
  }
}

bool ThreadPool::try_run_one() {
  std::function<void()> task;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (queue_.empty()) return false;
    task = std::move(queue_.front());
    queue_.pop_front();
    if (queue_.empty() && background_.empty()) queued_.store(false, std::memory_order_relaxed);
  }
  task();
  return true;
}

void ThreadPool::run_loop(i64 begin, i64 end, i64 grain, std::function<void(i64, i64)> body) {
  // Publishing one loop avoids allocating, queueing and retiring a task for every potential
  // helper. A nested caller must never wait for a free slot or a worker to start.
  u32 bit;
  do {
    const u32 slots = ~busy_.load(std::memory_order_relaxed);
    if (!slots) {
      for (i64 a = begin, b; a < end; a = b) {
        b = a + std::min(grain, end - a);
        body(a, b);
      }
      return;
    }
    bit = slots & -slots;
  } while (busy_.fetch_or(bit) & bit);
  Loop& s = loops_[__builtin_ctz(bit)];
  s.begin = begin;
  s.end = end;
  s.grain = grain;
  s.body = std::move(body);
  s.chunks = 1 + (end - begin - 1) / grain;
  s.done.store(0, std::memory_order_relaxed);
  // Set the hint first so even a very fast helper can clear it on the last claim. The release
  // store to left publishes the initialized body and bounds to successful claimants.
  available_.fetch_or(bit);
  s.left.store(s.chunks, std::memory_order_release);
  if (sleeping_.load()) {
    { std::lock_guard<std::mutex> lock(mutex_); }  // a sleeper has now either seen the bit or entered wait
    if (s.chunks >= 8) {
      cv_.notify_all();
    } else {
      for (i64 i = 1; i < s.chunks; ++i) cv_.notify_one();
    }
  }
  help_loop(bit);
  for (int i = 0; i < kSpins && s.done.load(std::memory_order_acquire) < s.chunks; ++i) relax();
  if (s.done.load(std::memory_order_acquire) < s.chunks) {
    std::unique_lock<std::mutex> lock(mutex_);
    s.waiting.store(true);
    s.finished.wait(lock, [&] { return s.done.load() == s.chunks; });
    s.waiting.store(false);
  }
  auto error = std::exchange(s.error, nullptr);
  s.body = {};
  busy_.fetch_and(~bit);
  if (error) std::rethrow_exception(error);
}

void ThreadPool::help_loop(u32 bit) {
  Loop& s = loops_[__builtin_ctz(bit)];
  i64 completed = 0;
  for (;;) {
    // A positive claim keeps the slot alive until this helper adds its count to done.
    const i64 left = s.left.fetch_sub(1, std::memory_order_acquire);
    if (left <= 0) break;
    if (left == 1) available_.fetch_and(~bit);
    const i64 a = s.begin + (s.chunks - left) * s.grain;
    ++completed;
    try {
      s.body(a, a + std::min(s.grain, s.end - a));
    } catch (...) {
      std::lock_guard<std::mutex> lock(mutex_);
      if (!s.error) s.error = std::current_exception();
      const i64 rest = s.left.exchange(0);  // count unclaimed chunks as cancelled
      if (rest > 0) {
        available_.fetch_and(~bit);
        completed += rest;
      }
      break;
    }
  }
  if (completed) {
    // After publishing completion only the pool-lifetime notification fields are safe to access.
    const i64 chunks = s.chunks;
    if (s.done.fetch_add(completed) + completed == chunks && s.waiting.load()) {
      std::lock_guard<std::mutex> lock(mutex_);
      s.finished.notify_one();
    }
  }
}

void ThreadPool::worker_loop(int index) {
  for (;;) {
    std::function<void()> task;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      if (queue_.empty() && background_.empty() && !available_.load()) {
        ++sleeping_;
        cv_.wait(lock, [&] {
          return stopping_ || index >= active_ || !queue_.empty() || !background_.empty() || available_.load();
        });
        --sleeping_;
      }
      if (index >= active_ && !stopping_) {
        if (!queue_.empty() || !background_.empty()) cv_.notify_one();
        return;
      }
      auto& from = queue_.empty() ? background_ : queue_;
      if (!from.empty() && (!queue_.empty() || !available_.load())) {
        task = std::move(from.front());
        from.pop_front();
        if (queue_.empty() && background_.empty()) queued_.store(false, std::memory_order_relaxed);
      } else if (stopping_ && from.empty()) return;
    }
    if (task) task();
    // Help successive loops without reacquiring the queue lock. Check for retirement and
    // queued tasks between loops, and sleep after a bounded idle interval.
    for (int idle = 0; idle < kSpins && index < num_threads();) {
      const u32 loops = available_.load(std::memory_order_relaxed);
      if (loops) {
        help_loop(loops & -loops);
        idle = 0;
      } else {
        relax();
        ++idle;
      }
      if (queued_.load(std::memory_order_relaxed)) break;
    }
  }
}

namespace {
// Created on first use and intentionally never destroyed: a thread still inside a C++ call when the
// process exits (a Python daemon thread, a scene left running) keeps a valid pool instead of racing the
// static destructors; the idle workers end with the process.
ThreadPool*& global_slot() {
  static ThreadPool* pool = nullptr;
  return pool;
}
std::mutex& global_mutex() {
  static std::mutex m;
  return m;
}

// fork(): the child inherits the pool object but none of its worker threads, so work it enqueued would
// never run (a Scene's frame workers would wait forever). The child leaves the inherited pool, and the
// work queued in it by the parent, behind (leaked: its destructor would join threads that do not exist)
// and creates a pool of the same size on first use. global_mutex is held across fork(), so the child
// gets it unlocked and the slot consistent. Objects created before the fork that run work (a Scene)
// are not usable in the child.
int forked_size = 0;  // guarded by global_mutex
void before_fork() { global_mutex().lock(); }
void after_fork_in_parent() { global_mutex().unlock(); }
void after_fork_in_child() {
  ThreadPool*& slot = global_slot();
  if (slot) {
    forked_size = std::max(1, slot->num_threads());
    slot = nullptr;
  }
  global_mutex().unlock();
}
// Registered when the module is loaded, not by the first use of the pool: a one-time initialisation
// there (a function-local static) can be in progress in another thread when the process forks, and the
// child then waits for its guard forever on its first use of the pool.
const bool fork_handlers_registered = pthread_atfork(before_fork, after_fork_in_parent, after_fork_in_child) == 0;

// ``s`` is one base-10 integer as std::strtol reads it (optional surrounding whitespace and sign; values
// beyond the range of long saturate) with nothing else after it.
bool parse_int(const char* s, long& out) {
  char* end = nullptr;
  out = std::strtol(s, &end, 10);
  if (end == s) return false;  // no digits
  while (std::isspace(static_cast<unsigned char>(*end))) ++end;
  return *end == '\0';
}

// CPUs this process may run on (its affinity mask, like os.sched_getaffinity in Python).
int available_cpus() {
#ifdef __linux__
  for (int cpus = 1024; cpus <= (1 << 20); cpus *= 2) {
    cpu_set_t* set = CPU_ALLOC(cpus);
    if (!set) break;
    const size_t size = CPU_ALLOC_SIZE(cpus);
    CPU_ZERO_S(size, set);
    const int rc = sched_getaffinity(0, size, set);
    const int error = errno;
    const int count = rc == 0 ? CPU_COUNT_S(size, set) : 0;
    CPU_FREE(set);
    if (rc == 0 && count > 0) return count;
    if (rc == 0 || error != EINVAL) break;  // EINVAL: the mask is larger than ``cpus``
  }
#endif
  const unsigned hw = std::thread::hardware_concurrency();
  return hw ? static_cast<int>(hw) : 1;
}
}  // namespace

int ThreadPool::default_threads() {
  const int available = available_cpus();
  long n = 0;
  const char* env = std::getenv("OV3D_CPU_WORKERS");
  if (env && parse_int(env, n)) return static_cast<int>(std::clamp<long>(n, 1, available));
  return available;
}

ThreadPool& ThreadPool::global() {
  std::lock_guard<std::mutex> lock(global_mutex());
  ThreadPool*& slot = global_slot();
  if (!slot) slot = new ThreadPool(forked_size > 0 ? forked_size : default_threads());
  return *slot;
}

void ThreadPool::set_global_threads(int num_threads) {
  if (num_threads < 1) throw ValueError("number of threads must be >= 1");
  ThreadPool* pool;
  {
    std::lock_guard<std::mutex> lock(global_mutex());
    ThreadPool*& slot = global_slot();
    if (!slot) {
      slot = new ThreadPool(num_threads);
      return;
    }
    pool = slot;
  }
  // In place: work in flight (and every ThreadPool* handed out, e.g. to a running Scene) keeps a valid
  // pool. Outside global_mutex because shrinking waits for the retiring workers' current tasks.
  pool->resize(num_threads);
}

TaskGroup::~TaskGroup() {
  try {
    wait();
  } catch (...) {
  }
}

void TaskGroup::wait(bool help) {
  for (;;) {
    {
      std::unique_lock<std::mutex> lock(state_->mutex);
      if (state_->pending == 0) break;
    }
    if (help && pool_.try_run_one()) continue;
    std::unique_lock<std::mutex> lock(state_->mutex);
    state_->cv.wait_for(lock, std::chrono::milliseconds(2), [&] { return state_->pending == 0; });
  }
  std::exception_ptr error;
  {
    std::lock_guard<std::mutex> lock(state_->mutex);
    error = state_->error;
    state_->error = nullptr;
  }
  if (error) std::rethrow_exception(error);
}

}  // namespace ov3d
