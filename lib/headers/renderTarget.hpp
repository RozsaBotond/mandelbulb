#pragma once

#include <cuda_runtime_api.h>

#include "geometry.hpp"

namespace mandelbulb {

struct RenderTarget {
  cudaSurfaceObject_t surface{};
  Extent2D extent{};

  [[nodiscard]] constexpr float aspect_ratio() const noexcept {
    return static_cast<float>(extent.width) / static_cast<float>(extent.height);
  }

  [[nodiscard]] constexpr bool empty() const noexcept {
    return surface == cudaSurfaceObject_t{} || extent.pixel_count() == 0;
  }
};

}  // namespace mandelbulb
