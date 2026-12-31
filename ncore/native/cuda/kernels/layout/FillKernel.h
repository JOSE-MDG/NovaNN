/**
 * @file FillKernel.h
 * @brief Declarations for the fill CUDA kernels.
 *
 * @details
 * Declares @ref launchCudaFillKernel(), the CUDA entry point for
 * writing one storage-unit value into every element of a tensor.
 * The device-agnostic dispatcher in @c FillDispatchImpl.cpp calls it
 * after resolving the active backend and the device engine stream.
 *
 * @see FillKernel.cu  Kernel implementation.
 */

#pragma once

#include <ncore/core/status.h>
#include <ncore/headeronly/stream_types.h>
#include <ncore/tensor.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Fill a CUDA tensor with one value.
 *
 * @details
 * Dense layouts with a uniform byte pattern use @c cudaMemsetAsync;
 * other dense layouts take a vectorized contiguous kernel with aligned
 * 16-byte stores. Strided layouts collapse and sort dimensions before
 * choosing a direct, row-vectorized, or coordinate-decoding path.
 * Launch geometry comes from
 * @ref ncore::heuristics::kernels::resolveLaunchConfig().
 * On success, @c ten->version_ advances once before returning.
 *
 * @param[in,out] ten    Tensor in CUDA device memory to fill in place.
 * @param[in]     value  Host value, read as @c ten->item_size bytes.
 * @param[in]     stream CUDA stream that receives the operation, normally
 *                       the device engine stream. Never synchronized or
 *                       destroyed here.
 *
 * @return @ref novaStatus_t with the launch outcome
 *         (@ref novaKernelLaunchError on launch failure), the property
 *         query error, or the validation or dtype error.
 */
novaStatus_t launchCudaFillKernel(Tensor *ten, data_ptr value,
                                  cudaStream_t stream);

#ifdef __cplusplus
}
#endif
