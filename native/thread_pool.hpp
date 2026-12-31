// Internal deterministic C++17 worker pool; no OpenMP dependency.
#pragma once
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdlib>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>
#if !defined(_WIN32)
#include <pthread.h>
#endif

namespace hsk {
namespace detail {
inline int default_num_threads() {
#ifdef EIGEN_DONT_PARALLELIZE
  return 1;
#else
  if (const char* value = std::getenv("HSK_NUM_THREADS")) {
    char* end = nullptr;
    errno = 0;
    const long n = std::strtol(value, &end, 10);
    if (errno || end == value || *end != '\0' || n < 1)
      throw std::invalid_argument("HSK_NUM_THREADS must be an integer >= 1");
    return static_cast<int>(std::min(64L, n));
  }
  return static_cast<int>(std::min(64u, std::max(1u, std::thread::hardware_concurrency())));
#endif
}
inline std::atomic<int>& thread_count() {
  static std::atomic<int> count{default_num_threads()};
  return count;
}
inline bool& in_pool_job() {
  static thread_local bool inside = false;
  return inside;
}

class thread_pool {
 public:
  thread_pool() = default;
  thread_pool(const thread_pool&) = delete;
  thread_pool& operator=(const thread_pool&) = delete;
  ~thread_pool() { stop_workers(); }

  template <class Fn> void run(int tasks, int count, Fn&& fn) {
    // Nested calls run inline, including calls made by the submitting thread.
    if (tasks <= 0) return;
    if (count <= 1 || tasks <= 1 || in_pool_job()) {
      for (int i = 0; i < tasks; ++i) fn(i);
      return;
    }
    std::unique_lock<std::mutex> submit(submit_mutex_);
    count = std::min(count, tasks);
    if (static_cast<int>(workers_.size()) != count - 1) {
      stop_workers();
      stopping_ = false;
      epoch_ = 0;
      try {
        for (int t = 1; t < count; ++t)
          workers_.emplace_back([this, t] { worker(t); });
      } catch (...) {
        stop_workers();
        throw;
      }
    }
    {
      std::lock_guard<std::mutex> lock(mutex_);
      tasks_ = tasks;
      count_ = count;
      job_ = [&fn](int i) { fn(i); };
      errors_.assign(static_cast<std::size_t>(count), nullptr);
      remaining_ = count - 1;
      ++epoch_;
    }
    ready_.notify_all();
    run_slot(0);
    {
      std::unique_lock<std::mutex> lock(mutex_);
      done_.wait(lock, [this] { return remaining_ == 0; });
      job_ = {};
    }
    for (const auto& error : errors_) if (error) std::rethrow_exception(error);
  }
 private:
  void run_slot(int t) noexcept {
    const bool previous = in_pool_job();
    in_pool_job() = true;
    try {
      // Static task assignment makes accumulation independent of scheduling.
      for (int i = t; i < tasks_; i += count_) job_(i);
    } catch (...) { errors_[static_cast<std::size_t>(t)] = std::current_exception(); }
    in_pool_job() = previous;
  }
  void worker(int t) {
    std::size_t seen = 0;
    std::unique_lock<std::mutex> lock(mutex_);
    for (;;) {
      ready_.wait(lock, [&] { return stopping_ || epoch_ != seen; });
      if (stopping_) return;
      seen = epoch_;
      lock.unlock();
      run_slot(t);
      lock.lock();
      if (--remaining_ == 0) done_.notify_one();
    }
  }
  void stop_workers() noexcept {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stopping_ = true;
    }
    ready_.notify_all();
    for (auto& thread : workers_) if (thread.joinable()) thread.join();
    workers_.clear();
  }
  std::mutex submit_mutex_, mutex_;
  std::condition_variable ready_, done_;
  std::vector<std::thread> workers_;
  std::vector<std::exception_ptr> errors_;
  std::function<void(int)> job_;
  std::size_t epoch_ = 0;
  int tasks_ = 0, count_ = 1, remaining_ = 0;
  bool stopping_ = false;
};
// Never destroyed: at process exit Windows has already killed the workers, and joining them can hang.
// A forked child gets a new pool, because it inherits the worker list but not the threads.
inline thread_pool& shared_thread_pool() {
  static thread_pool* pool = new thread_pool;
#if !defined(_WIN32)
  static const int registered = pthread_atfork(nullptr, nullptr, [] { pool = new thread_pool; });
  if (registered != 0) throw std::runtime_error("thread_pool: pthread_atfork failed");
#endif
  return *pool;
}
}  // namespace detail

inline int get_num_threads() { return detail::thread_count().load(std::memory_order_relaxed); }
inline void set_num_threads(int n) {
  if (n < 1) throw std::invalid_argument("num_threads must be >= 1");
#ifdef EIGEN_DONT_PARALLELIZE
  detail::thread_count().store(1, std::memory_order_relaxed);
#else
  detail::thread_count().store(std::min(n, 64), std::memory_order_relaxed);
#endif
}
namespace detail {
template <class Fn> inline void parallel_for(int n_tasks, Fn&& fn) {
#ifdef EIGEN_DONT_PARALLELIZE
  for (int i = 0; i < n_tasks; ++i) fn(i);
#else
  const int count = get_num_threads();
  if (count <= 1 || n_tasks <= 1 || in_pool_job()) {
    for (int i = 0; i < n_tasks; ++i) fn(i);
    return;
  }
  shared_thread_pool().run(n_tasks, count, std::forward<Fn>(fn));
#endif
}
}  // namespace detail
}  // namespace hsk
