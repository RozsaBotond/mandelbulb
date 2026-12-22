#pragma once

#include <cuda_runtime_api.h>

#include <expected>
#include <span>
#include <string_view>

#include "cudaHandle.hpp"
#include "geometry.hpp"

namespace mandelbulb {

enum class VolumeError { OutOfDeviceMemory, ExceedsDeviceLimits };

[[nodiscard]] std::string_view describe(VolumeError error) noexcept;

class DistanceVolume {
 public:
  [[nodiscard]] static std::expected<DistanceVolume, VolumeError> create(VoxelResolution resolution,
                                                                         VolumeBounds bounds);

  [[nodiscard]] VoxelResolution resolution() const noexcept { return resolution_; }
  [[nodiscard]] VolumeBounds bounds() const noexcept { return bounds_; }

  [[nodiscard]] cudaTextureObject_t texture() const noexcept { return texture_.get(); }
  [[nodiscard]] cudaSurfaceObject_t surface() noexcept { return surface_.get(); }

  void upload(std::span<const float> voxels, cudaStream_t stream);
  void download(std::span<float> voxels, cudaStream_t stream) const;

 private:
  DistanceVolume(UniqueArray array, UniqueSurface surface, UniqueTexture texture,
                 VoxelResolution resolution, VolumeBounds bounds) noexcept;

  UniqueArray array_;
  UniqueSurface surface_;
  UniqueTexture texture_;
  VoxelResolution resolution_;
  VolumeBounds bounds_;
};

}  // namespace mandelbulb
