// A team of pool threads for a long sequence of short parallel steps (the segmentator, see segmentator.cpp).
//
// A Crew keeps the same workers across successive loops. Between two steps they spin for a moment, then
// sleep. The calling thread is member 0 and can run every step alone, so nothing ever waits for a member to join (the
// pool may be busy), only for the items that members have taken; a member joining late takes part from then on.
//
// Items go preferably to the same member in every step (run: blocks of consecutive items, one per member;
// run_sticky: whoever ran the item last), whose caches hold the item's data from the step before; the others take
// what is left. Who runs an item must not matter to the results.
//
// The first exception an item throws is rethrown on the calling thread by the step's run or finish.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#include "ov3d/parallel.hpp"

namespace ov3d {
namespace geometry_detail {

// A wait for another thread's work that is about to end: spins, then yields.
class Spin {
 public:
  void operator()() {
    if (++turns_ < 4096) {
      relax();
    } else {
      std::this_thread::yield();
    }
  }
  static void relax() {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#endif
  }

 private:
  int turns_ = 0;
};

class Crew {
 public:
  static constexpr i64 kSticky = 64;  // at most as many items in run_sticky

  // The calling thread and up to ``helpers`` workers of ``pool`` (none without a pool).
  Crew(ThreadPool* pool, i64 helpers) {
    if (!pool || pool->num_threads() == 0 || helpers <= 0) return;
    state_ = std::make_shared<State>(helpers + 1);
    const auto state = state_;
    try {
      pool->enqueue_copies([state] { member_loop(*state); }, helpers);
    } catch (...) {  // out of memory: some may have been queued, and nothing would close them
      state->closed.store(true, std::memory_order_seq_cst);
      wake(*state);
      throw;
    }
  }
  // Every member leaves. Must not be reached between start and finish.
  ~Crew() {
    if (!state_) return;
    state_->closed.store(true, std::memory_order_seq_cst);
    wake(*state_);
    for (Spin spin; state_->leaving.load(std::memory_order_seq_cst) > 0;) spin();
  }
  Crew(const Crew&) = delete;
  Crew& operator=(const Crew&) = delete;

  i64 members() const { return state_ ? std::min(state_->members, state_->keep.load(std::memory_order_relaxed)) : 1; }

  // fn(i) for every i in [0, n).
  template <class F>
  void run(i64 n, F&& fn) {
    if (!state_ || n <= 1) {
      for (i64 i = 0; i < n; ++i) fn(i);
      return;
    }
    start(n, fn);
    finish();
  }

  // run() in two halves: between them, the caller may do other work, and run items with help_once. ``fn`` must live
  // until finish returns, and finish must be reached.
  template <class F>
  void start(i64 n, F&& fn) {
    if (!state_) {
      alone_ = [&fn](i64 i) { fn(i); };
      alone_next_ = 0;
      alone_end_ = n;
      return;
    }
    State& s = *state_;
    const u32 id = ++step_;
    Step& step = s.steps[id & 1];
    step.fn = [&fn](i64 i) { fn(i); };
    const i64 blocks = members();
    step.count.store(n, std::memory_order_relaxed);
    step.blocks.store(blocks, std::memory_order_relaxed);
    step.done.store(0, std::memory_order_relaxed);
    for (i64 m = 0; m < s.members; ++m) {
      const i64 left = m < blocks ? n * (m + 1) / blocks - n * m / blocks : 0;
      s.blocks[m].store(static_cast<u64>(id) << 32 | static_cast<u64>(left), std::memory_order_release);
    }
    s.step.store(id, std::memory_order_seq_cst);
    wake(s);
  }
  // Runs one of the step's items here; false if none is left to take.
  bool help_once() {
    if (state_) return take_block(*state_, step_, 0);
    if (alone_next_ == alone_end_) return false;
    alone_(alone_next_++);
    return true;
  }
  void finish() {
    while (help_once()) {
    }
    if (state_) wait_done();
  }

  // run() for the same n <= kSticky items over and over: an item goes to the member that ran it last, and to another
  // one only if that one does not come for it within kGrace.
  template <class F>
  void run_sticky(i64 n, F&& fn) {
    if (!state_ || n <= 1) {
      for (i64 i = 0; i < n; ++i) fn(i);
      return;
    }
    State& s = *state_;
    const u32 id = ++step_;
    Step& step = s.steps[id & 1];
    step.fn = [&fn](i64 i) { fn(i); };
    step.count.store(n, std::memory_order_relaxed);
    step.done.store(0, std::memory_order_relaxed);
    for (i64 i = 0; i < n; ++i) s.items[i].step.store(id, std::memory_order_release);
    s.sticky.store(id, std::memory_order_release);
    s.step.store(id, std::memory_order_seq_cst);
    wake(s);
    take_sticky(s, id, 0);
    wait_done();
  }

  // From now on only ``keep`` members take part: each of the others runs farewell() once (at any time before the crew
  // is closed, if at all) and leaves. Nothing after dismiss(): the members that are leaving then may be reading farewell.
  void release(i64 keep, std::function<void()> farewell) {
    if (!state_ || state_->keep.load(std::memory_order_relaxed) == 1) return;
    State& s = *state_;
    s.farewell = std::move(farewell);
    s.keep.store(std::max<i64>(1, keep), std::memory_order_seq_cst);
    wake(s);
  }

  // Every member leaves (after the last step: the calling thread runs any further ones alone).
  void dismiss() {
    if (!state_) return;
    state_->keep.store(1, std::memory_order_seq_cst);
    wake(*state_);
  }

  // Whether an item has thrown: one that waits for another item's result gives up then.
  bool failed() const { return state_ && state_->failed.load(std::memory_order_acquire); }
  // Rethrows what a farewell has thrown, if no step has since (a step of one item runs without the crew).
  void rethrow_failure() {
    if (!failed()) return;
    std::lock_guard<std::mutex> lock(state_->mutex);
    std::rethrow_exception(state_->error);
  }

 private:
  struct Step {
    std::function<void(i64)> fn;
    std::atomic<i64> count{0}, blocks{1};
    alignas(64) std::atomic<i64> done{0};
  };
  // The items [count * m / blocks, count * (m + 1) / blocks) of a step: (step << 32) | how many are left to take, the
  // last ones. A late member may look at it when the step is over, and its Step in use by another one: none is left
  // then, and it looks no further.
  struct alignas(64) Block : std::atomic<u64> {
    Block() : std::atomic<u64>(0) {}
  };
  struct alignas(64) Item {
    std::atomic<u32> step{0};  // the step to run it in; with kTaken: someone runs (or ran) it
    std::atomic<i64> owner{-1};
  };
  static constexpr u32 kTaken = u32{1} << 31;
  static constexpr int kSpins = 20000;  // of an idle member (about 0.2 ms) before it sleeps
  static constexpr std::chrono::microseconds kGrace{100};

  struct State {
    explicit State(i64 m) : members(m), blocks(static_cast<size_t>(m)), keep(m) {}
    const i64 members;
    Step steps[2];  // the current step and the one before, which a late member may still look at
    std::vector<Block> blocks;
    Item items[kSticky];
    std::atomic<u32> step{0}, sticky{0};  // the current step; the last one by run_sticky
    std::atomic<i64> joined{1}, keep;
    std::atomic<int> sleeping{0}, leaving{0};
    std::atomic<bool> closed{false}, failed{false};
    std::function<void()> farewell;
    std::mutex mutex;
    std::condition_variable cv;
    std::exception_ptr error;
  };

  static void wake(State& s) {
    if (s.sleeping.load(std::memory_order_seq_cst) == 0) return;
    { std::lock_guard<std::mutex> lock(s.mutex); }
    s.cv.notify_all();
  }
  static void fail(State& s) {
    std::lock_guard<std::mutex> lock(s.mutex);
    if (!s.error) s.error = std::current_exception();
    s.failed.store(true, std::memory_order_release);
  }
  static void run_item(State& s, Step& step, i64 i) {
    try {
      step.fn(i);
    } catch (...) {
      fail(s);
    }
    step.done.fetch_add(1, std::memory_order_acq_rel);
  }
  void wait_done() {
    State& s = *state_;
    Step& step = s.steps[step_ & 1];
    const i64 n = step.count.load(std::memory_order_relaxed);
    for (Spin spin; step.done.load(std::memory_order_acquire) < n;) spin();
    rethrow_failure();
  }

  // Runs an item of step ``id``, of the member's own block if it has one left; false if there is none to take. An item
  // is taken by a compare-exchange on its block's counter, which holds the step: where it succeeds, the item was left to
  // take all along, so the step was not over and its Step not yet used again when that was read.
  static bool take_block(State& s, u32 id, i64 member) {
    Step& step = s.steps[id & 1];
    const i64 blocks = s.members;  // those of the step first; the others have no items
    for (i64 k = 0; k < blocks; ++k) {
      const i64 m = (member + k) % blocks;
      u64 now = s.blocks[m].load(std::memory_order_acquire);
      for (;;) {
        if (static_cast<u32>(now >> 32) != id) return false;
        const i64 left = static_cast<i64>(static_cast<u32>(now));
        if (left == 0) break;
        const i64 n = step.count.load(std::memory_order_relaxed), of = step.blocks.load(std::memory_order_relaxed);
        const i64 i = n * (m + 1) / of - left;
        if (!s.blocks[m].compare_exchange_weak(now, now - 1, std::memory_order_acq_rel, std::memory_order_acquire))
          continue;
        run_item(s, step, i);
        return true;
      }
    }
    return false;
  }

  // Runs items of step ``id`` until none is left to take.
  static void take_sticky(State& s, u32 id, i64 member) {
    Step& step = s.steps[id & 1];
    const auto start = std::chrono::steady_clock::now();
    bool late = false, left = true;
    while (left && s.step.load(std::memory_order_acquire) == id) {
      left = false;
      for (Item& item : s.items) {
        u32 at = item.step.load(std::memory_order_acquire);
        if (at != id) continue;
        const i64 owner = item.owner.load(std::memory_order_relaxed);
        if (owner != member && owner >= 0 && !late) {
          left = true;
          continue;
        }
        if (!item.step.compare_exchange_strong(at, id | kTaken, std::memory_order_acq_rel)) continue;
        item.owner.store(member, std::memory_order_relaxed);
        run_item(s, step, &item - s.items);
      }
      if (left) {
        Spin::relax();
        late = late || std::chrono::steady_clock::now() - start > kGrace;
      }
    }
  }

  static void member_loop(State& s) {
    const i64 member = s.joined.fetch_add(1, std::memory_order_relaxed);
    for (;;) {
      if (s.closed.load(std::memory_order_acquire)) return;
      if (member >= s.keep.load(std::memory_order_acquire)) {
        s.leaving.fetch_add(1, std::memory_order_seq_cst);
        if (!s.closed.load(std::memory_order_seq_cst)) {
          try {
            if (s.farewell) s.farewell();
          } catch (...) {
            fail(s);
          }
        }
        s.leaving.fetch_sub(1, std::memory_order_seq_cst);
        return;
      }
      const u32 id = s.step.load(std::memory_order_acquire);
      if (id != 0) {
        if (s.sticky.load(std::memory_order_acquire) == id) {
          take_sticky(s, id, member);
        } else {
          while (take_block(s, id, member)) {
          }
        }
      }
      const auto idle = [&] {
        return !s.closed.load(std::memory_order_seq_cst) && s.step.load(std::memory_order_seq_cst) == id &&
               member < s.keep.load(std::memory_order_seq_cst);
      };
      for (int spin = 0; spin < kSpins && idle(); ++spin) Spin::relax();
      if (idle()) {
        s.sleeping.fetch_add(1, std::memory_order_seq_cst);
        std::unique_lock<std::mutex> lock(s.mutex);
        s.cv.wait(lock, [&] { return !idle(); });
        s.sleeping.fetch_sub(1, std::memory_order_seq_cst);
      }
    }
  }

  std::shared_ptr<State> state_;  // shared with the members; null: the calling thread alone
  u32 step_ = 0;
  std::function<void(i64)> alone_;  // start's items without a crew
  i64 alone_next_ = 0, alone_end_ = 0;
};

}  // namespace geometry_detail
}  // namespace ov3d
