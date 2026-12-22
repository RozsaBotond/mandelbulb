#include "voxelizer.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

#include "deviceTypes.hpp"

namespace mandelbulb {

Voxelizer::Voxelizer(DistanceVolume volume, const FractalParams& fractal) noexcept
    : volume_{std::move(volume)}, fractal_{fractal} {}

std::expected<Voxelizer, VolumeError> Voxelizer::start(const FractalParams& fractal,
                                                       VoxelResolution resolution, VolumeBounds bounds) {
  return DistanceVolume::create(resolution, bounds).transform([&](DistanceVolume&& volume) {
    return Voxelizer{std::move(volume), fractal};
  });
}

Voxelizer::Progress Voxelizer::progress() const noexcept {
  return Progress{.slabs_done = next_slab_, .slabs_total = volume_.resolution().edge()};
}

std::expected<Voxelizer::Progress, CudaError> Voxelizer::advance(std::uint32_t max_slabs,
                                                                 cudaStream_t stream) {
  const std::uint32_t total = volume_.resolution().edge();
  const std::uint32_t end = next_slab_ + std::min(max_slabs, total - next_slab_);

  const detail::VoxelizeLaunch launch{
      .surface = volume_.surface(),
      .edge = total,
      .half_extent = volume_.bounds().half_extent,
      .z_begin = next_slab_,
      .z_end = end,
      .fractal = {.power = fractal_.power,
                  .bailout = fractal_.bailout,
                  .max_iterations = fractal_.max_iterations},
  };

  return check(detail::launch_voxelize(launch, stream)).transform([&] {
    next_slab_ = end;
    return progress();
  });
}

DistanceVolume Voxelizer::take() && {
  if (!done()) throw std::logic_error{"Voxelizer::take: the volume is not complete"};
  return std::move(volume_);
}

}  // namespace mandelbulb
