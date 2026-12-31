/**
 * @file SumDispatchImpl.cpp
 * @brief GPU sum launch.
 *
 * @details
 * Device-agnostic launch point behind which the per-backend kernels
 * and vendor rungs sit. Each selected rung consumes the canonical
 * problem of the dispatch (see @c canonical.h) and reports
 * @ref novaStepDown whenever it cannot serve the call, so the
 * ladder descends.
 *
 * @see sum.h  Launch declaration.
 */

#include <unordered_map>

#include <ncore/core/backend.h>
#include <ncore/core/device.h>
#include <ncore/core/status.h>
#include <ncore/memory/ffi.hpp>
#include <ncore/native/kernels/reduction/sum.h>
#include <ncore/ops/reduction/punary.h>

#include "utils/KernelDispatcher.hpp"

#ifdef NOVA_HAS_CUDA
#include "cuda/kernels/reduction/SumKernel.h"
#endif

#ifdef NOVA_HAS_CUDNN
#include "cudnn/reduction/SumKernel.h"
#endif

#ifdef NOVA_HAS_HIP
#include "hip/kernels/reduction/SumKernel.h"
#endif

#ifdef NOVA_HAS_MIOPEN
#include "miopen/reduction/SumKernel.h"
#endif

namespace {

using kernel_t = novaStatus_t (*)(const TraversalSumOpParams *params);
using DispatchTable = std::unordered_map<DeviceKind, kernel_t>;

const DispatchTable NATIVE_KERNEL_DISPATCHER = {
#if defined(NOVA_HAS_CUDA) && !defined(NOVA_HAS_HIP)
    {
        CUDA_DEVICE,
        [](const TraversalSumOpParams *params) {
          void *streamRaw = nullptr;
          const novaStatus_t status = deviceEngineStream(-1, &streamRaw);
          if (status.err != novaSuccess) {
            return status;
          }
          return launchCudaSumKernel(params,
                                     static_cast<cudaStream_t>(streamRaw));
        },
    },
    {HIP_DEVICE, nullptr},
    {NULL_DEVICE, nullptr}
#elif defined(NOVA_HAS_HIP) && !defined(NOVA_HAS_CUDA)
    {CUDA_DEVICE, nullptr},
    {
        HIP_DEVICE,
        [](const TraversalSumOpParams *params) {
          void *streamRaw = nullptr;
          const novaStatus_t status = deviceEngineStream(-1, &streamRaw);
          if (status.err != novaSuccess) {
            return status;
          }
          return launchHipSumKernel(params,
                                    static_cast<hipStream_t>(streamRaw));
        },
    },
    {NULL_DEVICE, nullptr},
#else
    {CUDA_DEVICE, nullptr}, {HIP_DEVICE, nullptr}, {NULL_DEVICE, nullptr}
#endif
};

const DispatchTable CUDNN_KERNEL_DISPATCHER = {
#ifdef NOVA_HAS_CUDNN
    {
        CUDA_DEVICE,
        [](const TraversalSumOpParams *params) {
          return launchCuDNNSumKernel(params);
        },
    },
    {HIP_DEVICE, nullptr},
    {NULL_DEVICE, nullptr}
#else
    {CUDA_DEVICE, nullptr}, {HIP_DEVICE, nullptr}, {NULL_DEVICE, nullptr}
#endif
};

const DispatchTable MIOPEN_KERNEL_DISPATCHER = {
#ifdef NOVA_HAS_MIOPEN
    {CUDA_DEVICE, nullptr},
    {
        HIP_DEVICE,
        [](const TraversalSumOpParams *params) {
          return launchMIOpenSumKernel(params);
        },
    },
    {NULL_DEVICE, nullptr}
#else
    {CUDA_DEVICE, nullptr}, {HIP_DEVICE, nullptr}, {NULL_DEVICE, nullptr}
#endif
};

const std::unordered_map<BackendTag, const DispatchTable *> DISPATCHERS = {
    {kNatGPU, &NATIVE_KERNEL_DISPATCHER},
    {kCuDNN, &CUDNN_KERNEL_DISPATCHER},
    {kMIOpen, &MIOPEN_KERNEL_DISPATCHER},
};

} // namespace

/**
 * @brief Launch the GPU sum kernel of one rung.
 *
 * @details
 * Device-agnostic launch; the per-backend kernels and vendor rungs
 * implement it behind dispatch.
 *
 * @param[in] params   Traversal sum parameters.
 * @param[in] backend  Selected GPU rung.
 *
 * @return The selected backend's status, or
 *         @ref novaStepDown when the rung does not match the
 *         detected device.
 */
extern "C" novaStatus_t launchSumKernel(const TraversalSumOpParams *params,
                                        BackendTag backend) {
  const DeviceKind detected = get_detected_device_kind();
  if ((backend == kCuDNN && detected != CUDA_DEVICE) ||
      (backend == kMIOpen && detected != HIP_DEVICE)) {
    return {
        .err = novaStepDown,
        .message = "The selected vendor rung does not match the "
                   "detected device.\n",
    };
  }

  auto it = DISPATCHERS.find(backend);
  if (it == DISPATCHERS.end()) {
    return {
        .err = novaStepDown,
        .message = "The backend has no GPU sum launch.\n",
    };
  }

  return ncore::dispatch::launch(params->output->device.id, *it->second,
                                 params);
}
