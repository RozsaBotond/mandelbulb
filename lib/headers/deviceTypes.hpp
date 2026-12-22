#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>

namespace mandelbulb::detail {

struct DeviceFractal {
  float power;
  float bailout;
  std::uint32_t max_iterations;
};

struct VoxelizeLaunch {
  cudaSurfaceObject_t surface;
  std::uint32_t edge;
  float half_extent;
  std::uint32_t z_begin;
  std::uint32_t z_end;
  DeviceFractal fractal;
};

struct DeviceCamera {
  float3 position;
  float3 forward;
  float3 right;
  float3 up;
  float tan_half_fov_y;
  float aspect;
};

struct DeviceMarch {
  float hit_epsilon;
  float normal_epsilon;
  float max_distance;
  std::uint32_t max_steps;
};

struct DeviceLighting {
  bool enabled;
  bool shadows;
  float3 light_direction;
  float ambient;
  std::uint32_t shadow_steps;
  float shadow_strength;
};

struct RenderLaunch {
  cudaSurfaceObject_t target;
  std::uint32_t width;
  std::uint32_t height;
  cudaTextureObject_t volume;
  float half_extent;
  DeviceCamera camera;
  DeviceMarch march;
  DeviceLighting lighting;
};

[[nodiscard]] cudaError_t launch_voxelize(const VoxelizeLaunch& launch, cudaStream_t stream) noexcept;
[[nodiscard]] cudaError_t launch_render(const RenderLaunch& launch, cudaStream_t stream) noexcept;

}  // namespace mandelbulb::detail
