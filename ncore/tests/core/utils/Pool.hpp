/**
 * @file Pool.hpp
 * @brief Fixed-size worker thread pool for parallel test workloads.
 */

#pragma once

#include <condition_variable>
#include <functional>
#include <mutex>
#include <queue>
#include <stop_token>
#include <thread>
#include <vector>

namespace tests::pool {

/**
 * @brief Executes enqueued callables on a fixed set of worker threads.
 *
 * Workers block on a shared FIFO queue. Each task runs once on the first
 * idle worker. Destruction requests cooperative stop and drains queued work
 * before joining. A task that throws terminates the process.
 */
class ThreadPool {
public:
  /// @brief Spawns @p workers worker threads and starts their loops.
  explicit ThreadPool(unsigned int workers);

  /// @brief Stops and joins all worker threads after queued work drains.
  ~ThreadPool();

  /// @brief Queues @p task for the next available worker.
  void enqueue(std::function<void()> task);

private:
  /// @brief Waits for queued tasks or cooperative stop.
  void workerLoop(std::stop_token st);

  std::queue<std::function<void()>>
      tasks_;                    ///< Pending tasks, guarded by @c mtx_.
  std::stop_source stop_source_; ///< Cooperative stop for all workers.
  std::mutex mtx_;               ///< Guards @c tasks_ and the CV predicate.
  std::condition_variable cv_;   ///< Wakes workers on work or stop.
  std::vector<std::jthread>
      workers_; ///< Worker threads, joined on destruction.
};

} // namespace tests::pool
