/**
 * @file version.c
 * @brief Reference-counted atomic mutation counter shared across tensor views.
 *
 * The version advances independently of the storage reference count. A cell is
 * destroyed only after its own final handle is released, which lets a saved
 * version outlive the tensor that created it while other views still mutate
 * the data.
 *
 * @see version.h  Public handle contract and lifecycle operations.
 */

#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>

#include <ncore/core/status.h>
#include <ncore/core/version.h>

/**
 * @struct VersionCounter
 * @brief Control block shared by every handle to one mutation lineage.
 *
 * The version is unsigned and wraps after 2^32 advances. The owner count is
 * updated atomically so handles may be retained and released independently
 * without an external registry or lock.
 */
struct VersionCounter {
  _Atomic uint32_t version; ///< Advances once per accepted mutation.
  _Atomic size_t ref_count; ///< Number of handles that own the cell.
};

/**
 * @brief Build a success status with the shared default message.
 *
 * @return A @ref novaSuccess status carrying the runtime's default message.
 */
static novaStatus_t version_ok() {
  return (novaStatus_t){
      .err = novaSuccess,
      .message = nova_get_error_msg(novaSuccess, nullptr),
  };
}

/**
 * @brief Create an independent version counter initialized to zero.
 *
 * @details
 * Reserves one control block, initializes its version to zero and its owner
 * count to one. The handle returned on success owns that single reference.
 *
 * @param[out] status  Receives the allocation result. Must not be @c nullptr.
 *
 * @return A valid handle holding one reference, or an invalid handle when the
 *         control block cannot be allocated.
 */
VersionHandle version_handle_create(novaStatus_t *status) {
  VersionHandle handle = {.cell = nullptr};
  VersionCounter *cell = malloc(sizeof(*cell));
  if (cell == nullptr) {
    status->err = novaOutOfMemory;
    status->message = "Failed to allocate version counter.\n";
    return handle;
  }
  atomic_init(&cell->version, 0U);
  atomic_init(&cell->ref_count, (size_t)1);
  handle.cell = cell;
  *status = version_ok();
  return handle;
}

/**
 * @brief Retain one reference to an existing version counter.
 *
 * @details
 * Adds an owner through a compare-exchange loop so an exhausted reference
 * count is rejected instead of wrapping. The caller must already own the
 * reference represented by @p handle.
 *
 * @param[in,out] handle  Handle to retain. Must not be @c nullptr.
 *
 * @return @ref novaSuccess after adding an owner, @ref novaInvalidHandle for
 *         a null or invalid handle, or @ref novaOutOfMemory when the count
 *         has reached @c SIZE_MAX.
 */
novaStatus_t version_handle_retain(VersionHandle *handle) {
  if (handle == nullptr || handle->cell == nullptr) {
    return (novaStatus_t){
        .err = novaInvalidHandle,
        .message = "Cannot retain an invalid version handle.\n",
    };
  }

  VersionCounter *cell = handle->cell;
  size_t current = atomic_load_explicit(&cell->ref_count, memory_order_relaxed);
  for (;;) {
    if (current == SIZE_MAX) {
      return (novaStatus_t){
          .err = novaOutOfMemory,
          .message = "Version counter reference count is exhausted.\n",
      };
    }
    if (atomic_compare_exchange_weak_explicit(
            &cell->ref_count, &current, current + 1U, memory_order_relaxed,
            memory_order_relaxed)) {
      return version_ok();
    }
  }
}

/**
 * @brief Release one reference, destroying the cell after the final release.
 *
 * @details
 * Invalidates the caller's handle before decrementing the owner count. The
 * acquire-release decrement orders this release after every earlier access
 * through the handle; the final owner frees the control block after all other
 * owners have finished. Null and already-invalid handles are ignored.
 *
 * @param[in,out] handle  Handle whose reference is released. May be @c nullptr
 *                        or invalid.
 */
void version_handle_release(VersionHandle *handle) {
  if (handle == nullptr || handle->cell == nullptr) {
    return;
  }
  VersionCounter *cell = handle->cell;
  handle->cell = nullptr;
  if (atomic_fetch_sub_explicit(&cell->ref_count, (size_t)1,
                                memory_order_acq_rel) == (size_t)1) {
    free(cell);
  }
}

/**
 * @brief Read the current mutation version.
 *
 * @details
 * Performs one relaxed atomic load. The snapshot detects prior advances but
 * does not synchronize access to the tensor's data buffer.
 *
 * @param[in] handle  Handle to read. Must not be @c nullptr.
 *
 * @return The current unsigned version, or zero for a null or invalid handle.
 */
uint32_t version_handle_load(const VersionHandle *handle) {
  if (handle == nullptr || handle->cell == nullptr) {
    return 0U;
  }
  return atomic_load_explicit(&handle->cell->version, memory_order_relaxed);
}

/**
 * @brief Advance the shared mutation version by one.
 *
 * @details
 * Performs one relaxed fetch-add on the shared cell. The value wraps after
 * 2^32 advances and is visible through every handle that references the same
 * cell. A null or invalid handle is ignored.
 *
 * @param[in] handle  Handle to advance. Must not be @c nullptr.
 */
void version_handle_bump(const VersionHandle *handle) {
  if (handle == nullptr || handle->cell == nullptr) {
    return;
  }
  (void)atomic_fetch_add_explicit(&handle->cell->version, 1U,
                                  memory_order_relaxed);
}
