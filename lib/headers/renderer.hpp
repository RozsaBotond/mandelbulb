#pragma once

#include <cuda_runtime_api.h>

#include <expected>

#include "cudaError.hpp"
#include "distanceVolume.hpp"
#include "renderSettings.hpp"
#include "renderTarget.hpp"

namespace mandelbulb {

[[nodiscard]] std::expected<void, CudaError> render(const RenderTarget& target, const DistanceVolume& volume,
                                                    const Camera& camera, const RenderSettings& settings,
                                                    cudaStream_t stream);

}  // namespace mandelbulb
