#include "renderer.hpp"

#include <cmath>
#include <numbers>

#include "deviceTypes.hpp"

namespace mandelbulb {
namespace {

constexpr float dot(Vec3 a, Vec3 b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }

constexpr Vec3 cross(Vec3 a, Vec3 b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

float length(Vec3 v) noexcept { return std::sqrt(dot(v, v)); }

Vec3 normalize(Vec3 v) noexcept { return v * (1.0F / length(v)); }

constexpr float3 to_device(Vec3 v) noexcept { return float3{v.x, v.y, v.z}; }

detail::DeviceCamera device_camera(const Camera& camera, float aspect) noexcept {
  constexpr float degenerate = 1e-5F;
  const Vec3 forward = normalize(camera.target - camera.position);
  Vec3 right = cross(forward, camera.up);
  right = length(right) < degenerate ? Vec3{1.0F, 0.0F, 0.0F} : normalize(right);
  const Vec3 up = cross(right, forward);

  const float half_fov = camera.vertical_fov_degrees * std::numbers::pi_v<float> / 360.0F;
  return detail::DeviceCamera{
      .position = to_device(camera.position),
      .forward = to_device(forward),
      .right = to_device(right),
      .up = to_device(up),
      .tan_half_fov_y = std::tan(half_fov) / std::fmax(camera.zoom, 0.01F),
      .aspect = aspect,
  };
}

}  // namespace

std::expected<void, CudaError> render(const RenderTarget& target, const DistanceVolume& volume,
                                      const Camera& camera, const RenderSettings& settings,
                                      cudaStream_t stream) {
  if (target.empty()) return {};

  const MarchSettings& march = settings.march;
  const LightingSettings& lighting = settings.lighting;
  const detail::RenderLaunch launch{
      .target = target.surface,
      .width = target.extent.width,
      .height = target.extent.height,
      .volume = volume.texture(),
      .half_extent = volume.bounds().half_extent,
      .camera = device_camera(camera, target.aspect_ratio()),
      .march = {.hit_epsilon = march.hit_epsilon,
                .normal_epsilon = march.normal_epsilon,
                .max_distance = march.max_distance,
                .max_steps = march.max_steps},
      .lighting = {.enabled = lighting.enabled,
                   .shadows = lighting.shadows,
                   .light_direction = to_device(normalize(lighting.light_direction)),
                   .ambient = lighting.ambient,
                   .shadow_steps = lighting.shadow_steps,
                   .shadow_strength = lighting.shadow_strength},
  };
  return check(detail::launch_render(launch, stream));
}

}  // namespace mandelbulb
