/**
 * @file SumKernel.h
 * @brief Native CUDA leaf of the sum reduction.
 *
 * @details
 * The device kernel selected when the native CUDA rung serves
 * the call. It consumes the canonical problem of the dispatch
 * (see @c canonical.h) and reports the CPU leaf's unsupported-dtype
 * and invalid-layout errors for calls it cannot describe.
 *
 * @see SumKernel.cu  Leaf implementation.
 */

#pragma once

#include <ncore/core/status.h>
#include <ncore/headeronly/stream_types.h>
#include <ncore/ops/reduction/punary.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Run the native CUDA leaf of a sum.
 *
 * @details
 * Called only after dispatch selected this rung. A call the
 * kernel cannot serve is reported back for the dispatch to
 * descend.
 *
 * @param[in] params  Traversal sum parameters.
 * @param[in] stream  CUDA stream that receives the launch, normally the
 *                    device engine stream.
 *
 * @return @ref novaDtypeNotSupported for an unsupported compute dtype,
 *         @ref novaInvalidMemoryLayout when the problem cannot be
 *         canonicalized, or the launch/copy status.
 */
novaStatus_t launchCudaSumKernel(const TraversalSumOpParams *params,
                                 cudaStream_t stream);

#ifdef __cplusplus
}
#endif
