/**
 * @file version.h
 * @brief Shared mutation counter for tensors that alias the same data.
 *
 * A tensor owns one reference to a heap-allocated version counter. Views
 * retain that reference and copy the handle, so advancing the version through
 * any alias is observable through every other alias. Independent tensors own
 * independent counters.
 *
 * A handle with @c cell == nullptr is invalid. Each valid handle owns one
 * reference and must be released with @ref version_handle_release(). Copies
 * must be retained before both owners release independently.
 */

#pragma once

#include <stdint.h>

#include <ncore/core/status.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @struct VersionCounter
 * @brief Opaque reference-counted cell containing the mutation version.
 *
 * The cell owns a 32-bit atomic version and an atomic owner count. Its layout
 * is private to @c version.c; callers only interact through @ref VersionHandle
 * and the functions declared here.
 */
typedef struct VersionCounter VersionCounter;

/**
 * @struct VersionHandle
 * @brief Owned reference to a shared version counter.
 *
 * The structure is trivially copyable. Copying the value without calling
 * @ref version_handle_retain() produces a borrowed alias and must not be
 * released as an independent owner.
 */
typedef struct {
  VersionCounter *cell; ///< Shared cell, or @c nullptr for an invalid handle.
} VersionHandle;

/**
 * @brief Create an independent version counter initialized to zero.
 *
 * @details
 * Allocates a control block with version zero and one owning reference. Every
 * newly constructed tensor calls this once; views retain the resulting handle
 * instead of creating another counter.
 *
 * @param[out] status  Receives the operation result. Must not be @c nullptr.
 *
 * @return A handle holding one reference, or an invalid handle with
 *         @c status set to @ref novaOutOfMemory when allocation fails.
 *
 * @post On success, the caller owns the returned reference and must release
 *       it with @ref version_handle_release().
 *
 * @see version_handle_retain()
 * @see version_handle_release()
 */
VersionHandle version_handle_create(novaStatus_t *status);

/**
 * @brief Retain one reference to an existing version counter.
 *
 * @details
 * Records another owner for the shared cell, typically when a view copies a
 * tensor handle or when a future saved-tensor guard keeps the counter alive.
 * The increment is overflow-checked so the reference count can never wrap.
 *
 * @param[in,out] handle  Handle to retain. Must not be @c nullptr; a handle
 *                        with @c cell == nullptr is rejected.
 *
 * @return @ref novaSuccess after adding one owner, @ref novaInvalidHandle for
 *         a null or invalid handle, or @ref novaOutOfMemory when the reference
 *         count is exhausted.
 *
 * @post On success, the caller owns one additional reference through @p handle
 *       or through a copy of it.
 *
 * @see version_handle_release()
 */
novaStatus_t version_handle_retain(VersionHandle *handle);

/**
 * @brief Release one reference, destroying the cell after the final release.
 *
 * @details
 * Invalidates the caller's handle and drops one owner. When another handle
 * still owns the cell, the version remains readable through it. The final
 * release destroys the control block and frees its storage.
 *
 * A null handle or a handle whose @c cell is @c nullptr is a no-op, so
 * cleanup code can safely collect zero-initialized tensors.
 *
 * @param[in,out] handle  Handle whose reference is released. May be @c nullptr
 *                        or invalid.
 *
 * @post On return, @c handle->cell is @c nullptr when @p handle is non-null.
 *
 * @see version_handle_retain()
 */
void version_handle_release(VersionHandle *handle);

/**
 * @brief Read the current mutation version.
 *
 * @details
 * Performs an atomic load of the shared 32-bit counter. The value is a
 * mutation snapshot, not a synchronization primitive for the tensor data.
 *
 * @param[in] handle  Handle to read. Must not be @c nullptr; an invalid handle
 *                    returns zero.
 *
 * @return The current version, initially zero, or zero for an invalid handle.
 *
 * @see version_handle_bump()
 */
uint32_t version_handle_load(const VersionHandle *handle);

/**
 * @brief Advance the shared mutation version by one.
 *
 * @details
 * Atomically increments the shared counter. All tensors and views that retain
 * the same handle observe the new value. The counter is unsigned and wraps
 * after 2^32 advances. Calling this on an invalid handle is a no-op so cleanup
 * paths on zero-initialized tensors remain safe.
 *
 * @param[in] handle  Handle to advance. Must not be @c nullptr; an invalid
 *                    handle is ignored.
 *
 * @post On a valid handle, @ref version_handle_load() returns the previous
 *       value plus one modulo 2^32.
 *
 * @see version_handle_load()
 */
void version_handle_bump(const VersionHandle *handle);

#ifdef __cplusplus
}
#endif
