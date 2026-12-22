#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>
#include <expected>

#include "distanceVolume.hpp"
#include "fractalParams.hpp"
#include "geometry.hpp"
#include "cudaError.hpp"

namespace mandelbulb {

class Voxelizer {
 public:
  struct Progress {
    std::uint32_t slabs_done;
    std::uint32_t slabs_total;

    [[nodiscard]] constexpr float fraction() const noexcept {
      return static_cast<float>(slabs_done) / static_cast<float>(slabs_total);
    }
    [[nodiscard]] constexpr bool complete() const noexcept { return slabs_done == slabs_total; }
  };

  [[nodiscard]] static std::expected<Voxelizer, VolumeError> start(const FractalParams& fractal,
                                                                   VoxelResolution resolution,
                                                                   VolumeBounds bounds);

  [[nodiscard]] std::expected<Progress, CudaError> advance(std::uint32_t max_slabs, cudaStream_t stream);

  [[nodiscard]] Progress progress() const noexcept;
  [[nodiscard]] bool done() const noexcept { return progress().complete(); }
  [[nodiscard]] const FractalParams& fractal() const noexcept { return fractal_; }

  [[nodiscard]] DistanceVolume take() &&;

 private:
  Voxelizer(DistanceVolume volume, const FractalParams& fractal) noexcept;

  DistanceVolume volume_;
  FractalParams fractal_;
  std::uint32_t next_slab_{0};
};

}  // namespace mandelbulb
