/**
 * @file Pool.cpp
 * @brief ThreadPool worker loop and task queue.
 */

#include <tests/common/Pool.hpp>

tests::pool::ThreadPool::ThreadPool(unsigned int workers) {
  workers_.reserve(workers);

  for (unsigned int worker = 0; worker < workers; ++worker) {
    workers_.emplace_back(
        [this, st = stop_source_.get_token()] -> void { workerLoop(st); });
  }
}

tests::pool::ThreadPool::~ThreadPool() {
  stop_source_.request_stop();
  cv_.notify_all();
}

void tests::pool::ThreadPool::enqueue(std::function<void()> task) {
  {
    std::scoped_lock lock(mtx_);
    tasks_.push(std::move(task));
  }
  cv_.notify_one();
}

void tests::pool::ThreadPool::workerLoop(std::stop_token st) {
  while (true) {
    std::function<void()> task;
    {
      std::unique_lock<std::mutex> lock(mtx_);
      cv_.wait(lock, [this, &st] -> bool {
        return st.stop_requested() || !tasks_.empty();
      });
      if (st.stop_requested() && tasks_.empty()) {
        return;
      }
      task = std::move(tasks_.front());
      tasks_.pop();
    }
    task();
  }
}
