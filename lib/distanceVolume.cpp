#include "distanceVolume.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>

#include "cudaError.hpp"

namespace mandelbulb {
namespace {

std::uint32_t max_volume_edge() {
  int device = 0;
  throw_on_error(cudaGetDevice(&device));

  constexpr std::array attributes{
      cudaDevAttrMaxTexture3DWidth,  cudaDevAttrMaxTexture3DHeight,  cudaDevAttrMaxTexture3DDepth,
      cudaDevAttrMaxSurface3DWidth,  cudaDevAttrMaxSurface3DHeight,  cudaDevAttrMaxSurface3DDepth,
  };
  return std::ranges::fold_left(attributes, std::numeric_limits<std::uint32_t>::max(),
                                [device](std::uint32_t limit, cudaDeviceAttr attribute) {
                                  int value = 0;
                                  throw_on_error(cudaDeviceGetAttribute(&value, attribute, device));
                                  return std::min(limit, static_cast<std::uint32_t>(value));
                                });
}

std::expected<void, VolumeError> as_volume_error(std::expected<void, CudaError> result) {
  return result.transform_error([](const CudaError& error) {
    if (error.code == cudaErrorMemoryAllocation) {
      return VolumeError::OutOfDeviceMemory;
    }
    throw CudaException{error};
  });
}

constexpr cudaExtent volume_extent(VoxelResolution resolution) noexcept {
  const std::size_t edge = resolution.edge();
  return cudaExtent{edge, edge, edge};
}

constexpr cudaPitchedPtr host_layout(void* data, VoxelResolution resolution) noexcept {
  const std::size_t edge = resolution.edge();
  return cudaPitchedPtr{data, edge * sizeof(float), edge, edge};
}

void require_voxel_count(std::size_t size, VoxelResolution resolution) {
  if (size != resolution.voxel_count()) {
    throw std::invalid_argument{"DistanceVolume: span size does not match the voxel count"};
  }
}

std::expected<UniqueArray, VolumeError> allocate_array(VoxelResolution resolution) {
  const cudaChannelFormatDesc format = cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindFloat);
  cudaArray_t raw{};
  return as_volume_error(
             check(cudaMalloc3DArray(&raw, &format, volume_extent(resolution), cudaArraySurfaceLoadStore)))
      .transform([raw] { return UniqueArray{raw}; });
}

std::expected<UniqueSurface, VolumeError> create_surface(cudaArray_t array) {
  cudaResourceDesc resource{};
  resource.resType = cudaResourceTypeArray;
  resource.res.array.array = array;

  cudaSurfaceObject_t raw{};
  return as_volume_error(check(cudaCreateSurfaceObject(&raw, &resource)))
      .transform([raw] { return UniqueSurface{raw}; });
}

std::expected<UniqueTexture, VolumeError> create_texture(cudaArray_t array) {
  cudaResourceDesc resource{};
  resource.resType = cudaResourceTypeArray;
  resource.res.array.array = array;

  cudaTextureDesc sampling{};
  sampling.addressMode[0] = cudaAddressModeClamp;
  sampling.addressMode[1] = cudaAddressModeClamp;
  sampling.addressMode[2] = cudaAddressModeClamp;
  sampling.filterMode = cudaFilterModeLinear;
  sampling.readMode = cudaReadModeElementType;
  sampling.normalizedCoords = 1;

  cudaTextureObject_t raw{};
  return as_volume_error(check(cudaCreateTextureObject(&raw, &resource, &sampling, nullptr)))
      .transform([raw] { return UniqueTexture{raw}; });
}

}  // namespace

std::string_view describe(VolumeError error) noexcept {
  switch (error) {
    case VolumeError::OutOfDeviceMemory:
      return "not enough device memory for the distance volume";
    case VolumeError::ExceedsDeviceLimits:
      return "volume resolution exceeds the device's 3D texture limits";
  }
  std::unreachable();
}

DistanceVolume::DistanceVolume(UniqueArray array, UniqueSurface surface, UniqueTexture texture,
                               VoxelResolution resolution, VolumeBounds bounds) noexcept
    : array_{std::move(array)},
      surface_{std::move(surface)},
      texture_{std::move(texture)},
      resolution_{resolution},
      bounds_{bounds} {}

std::expected<DistanceVolume, VolumeError> DistanceVolume::create(VoxelResolution resolution,
                                                                  VolumeBounds bounds) {
  if (resolution.edge() > max_volume_edge()) {
    return std::unexpected{VolumeError::ExceedsDeviceLimits};
  }

  return allocate_array(resolution).and_then([&](UniqueArray array) {
    return create_surface(array.get()).and_then([&](UniqueSurface surface) {
      return create_texture(array.get()).transform([&](UniqueTexture texture) {
        return DistanceVolume{std::move(array), std::move(surface), std::move(texture), resolution, bounds};
      });
    });
  });
}

void DistanceVolume::upload(std::span<const float> voxels, cudaStream_t stream) {
  require_voxel_count(voxels.size(), resolution_);

  cudaMemcpy3DParms copy{};
  copy.srcPtr = host_layout(const_cast<float*>(voxels.data()), resolution_);
  copy.dstArray = array_.get();
  copy.extent = volume_extent(resolution_);
  copy.kind = cudaMemcpyHostToDevice;

  throw_on_error(cudaMemcpy3DAsync(&copy, stream));
  throw_on_error(cudaStreamSynchronize(stream));
}

void DistanceVolume::download(std::span<float> voxels, cudaStream_t stream) const {
  require_voxel_count(voxels.size(), resolution_);

  cudaMemcpy3DParms copy{};
  copy.srcArray = array_.get();
  copy.dstPtr = host_layout(voxels.data(), resolution_);
  copy.extent = volume_extent(resolution_);
  copy.kind = cudaMemcpyDeviceToHost;

  throw_on_error(cudaMemcpy3DAsync(&copy, stream));
  throw_on_error(cudaStreamSynchronize(stream));
}

}  // namespace mandelbulb
