/**
 * @file UniformKernel.h
 * @brief Declarations for the HIP uniform fill kernels.
 *
 * @details
 * Same contract as the CUDA header; the implementation is generated
 * from @c UniformKernel.cu at build time.
 */

#pragma once

#include <ncore/core/status.h>
#include <ncore/headeronly/stream_types.h>
#include <ncore/native/kernels/random/uniform.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Launch a uniform fill on HIP device memory.
 *
 * @param[in] args   Launch description with generator, range and layout.
 * @param[in] stream Engine stream receiving the launch.
 *
 * @return @ref novaSuccess on success, or the backend status.
 */
novaStatus_t launchHipUniformKernel(const UniformKernelArgs *args,
                                    hipStream_t stream);

#ifdef __cplusplus
}
#endif
