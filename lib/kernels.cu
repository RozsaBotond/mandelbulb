#include "deviceTypes.hpp"

namespace mandelbulb::detail {
namespace {

__device__ float3 operator+(float3 a, float3 b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
__device__ float3 operator*(float3 v, float s) { return make_float3(v.x * s, v.y * s, v.z * s); }
__device__ float3 operator-(float3 a, float3 b) { return make_float3(a.x - b.x, a.y - b.y, a.z - b.z); }
__device__ float3 operator-(float3 v) { return make_float3(-v.x, -v.y, -v.z); }
__device__ float dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ float length(float3 v) { return sqrtf(dot(v, v)); }
__device__ float3 normalize(float3 v) { return v * rsqrtf(dot(v, v)); }
__device__ float3 reflect(float3 incident, float3 normal) { return incident - normal * (2.0F * dot(normal, incident)); }
__device__ float3 lerp(float3 a, float3 b, float t) { return a * (1.0F - t) + b * t; }

__device__ float mandelbulb_distance(float3 c, DeviceFractal fractal) {
  float3 z = make_float3(0.0F, 0.0F, 0.0F);
  float dr = 1.0F;
  float r = 0.0F;

  for (std::uint32_t i = 0; i < fractal.max_iterations && r <= fractal.bailout; ++i) {
    const float safe_r = fmaxf(r, 1e-6F);
    const float theta = acosf(fminf(fmaxf(z.z / safe_r, -1.0F), 1.0F)) * fractal.power;
    const float phi = atan2f(z.y, z.x) * fractal.power;
    const float r_pow = powf(safe_r, fractal.power - 1.0F);
    dr = r_pow * fractal.power * dr + 1.0F;

    const float sin_theta = sinf(theta);
    z = make_float3(sin_theta * cosf(phi), sin_theta * sinf(phi), cosf(theta)) * (r_pow * safe_r) + c;
    r = length(z);
  }

  if (r < 1e-6F) return 0.0F;
  return 0.5F * logf(r) * r / dr;
}

__device__ float voxel_center(std::uint32_t index, std::uint32_t edge, float half_extent) {
  return (2.0F * (static_cast<float>(index) + 0.5F) / static_cast<float>(edge) - 1.0F) * half_extent;
}

__global__ void voxelize_kernel(VoxelizeLaunch launch) {
  const std::uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
  const std::uint32_t z = launch.z_begin + blockIdx.z * blockDim.z + threadIdx.z;
  if (x >= launch.edge || y >= launch.edge || z >= launch.z_end) return;

  const float3 position = make_float3(voxel_center(x, launch.edge, launch.half_extent),
                                      voxel_center(y, launch.edge, launch.half_extent),
                                      voxel_center(z, launch.edge, launch.half_extent));
  surf3Dwrite(mandelbulb_distance(position, launch.fractal), launch.surface,
              static_cast<int>(x * sizeof(float)), static_cast<int>(y), static_cast<int>(z));
}

struct Ray {
  float3 origin;
  float3 direction;

  __device__ float3 at(float t) const { return origin + direction * t; }
};

struct Interval {
  float begin;
  float end;

  __device__ bool empty() const { return end < begin; }
};

__device__ Interval intersect_volume(const Ray& ray, float half_extent) {
  const float3 inverse = make_float3(1.0F / ray.direction.x, 1.0F / ray.direction.y, 1.0F / ray.direction.z);
  const float3 t_low = (make_float3(-half_extent, -half_extent, -half_extent) - ray.origin);
  const float3 t_high = (make_float3(half_extent, half_extent, half_extent) - ray.origin);
  const float3 t0 = make_float3(t_low.x * inverse.x, t_low.y * inverse.y, t_low.z * inverse.z);
  const float3 t1 = make_float3(t_high.x * inverse.x, t_high.y * inverse.y, t_high.z * inverse.z);
  const float begin = fmaxf(fmaxf(fminf(t0.x, t1.x), fminf(t0.y, t1.y)), fminf(t0.z, t1.z));
  const float end = fminf(fminf(fmaxf(t0.x, t1.x), fmaxf(t0.y, t1.y)), fmaxf(t0.z, t1.z));
  return Interval{fmaxf(begin, 0.0F), end};
}

__device__ float sample_distance(const RenderLaunch& launch, float3 p) {
  const float scale = 0.5F / launch.half_extent;
  return tex3D<float>(launch.volume, (p.x + launch.half_extent) * scale, (p.y + launch.half_extent) * scale,
                      (p.z + launch.half_extent) * scale);
}

struct Hit {
  bool found;
  float t;
};

__device__ Hit march(const RenderLaunch& launch, const Ray& ray) {
  const Interval inside = intersect_volume(ray, launch.half_extent);
  if (inside.empty()) return Hit{false, 0.0F};

  const float limit = fminf(inside.end, launch.march.max_distance);
  float t = inside.begin;
  for (std::uint32_t step = 0; step < launch.march.max_steps && t <= limit; ++step) {
    const float distance = sample_distance(launch, ray.at(t));
    if (distance < launch.march.hit_epsilon) return Hit{true, t};
    t += fmaxf(distance * 0.95F, launch.march.hit_epsilon * 0.5F);
  }
  return Hit{false, t};
}

__device__ float3 surface_normal(const RenderLaunch& launch, float3 p) {
  const float e = launch.march.normal_epsilon;
  const float3 dx = make_float3(e, 0.0F, 0.0F);
  const float3 dy = make_float3(0.0F, e, 0.0F);
  const float3 dz = make_float3(0.0F, 0.0F, e);
  return normalize(make_float3(sample_distance(launch, p + dx) - sample_distance(launch, p - dx),
                               sample_distance(launch, p + dy) - sample_distance(launch, p - dy),
                               sample_distance(launch, p + dz) - sample_distance(launch, p - dz)));
}

__device__ float soft_shadow(const RenderLaunch& launch, const Ray& ray) {
  const Interval inside = intersect_volume(ray, launch.half_extent);
  const float limit = fminf(inside.end, launch.march.max_distance);
  float shadow = 1.0F;
  float t = launch.march.hit_epsilon * 4.0F;
  for (std::uint32_t step = 0; step < launch.lighting.shadow_steps && t < limit; ++step) {
    const float distance = sample_distance(launch, ray.at(t));
    if (distance < launch.march.hit_epsilon) return 0.0F;
    shadow = fminf(shadow, launch.lighting.shadow_strength * distance / t);
    t += fmaxf(distance, 0.01F);
  }
  return __saturatef(shadow);
}

__device__ float3 shade(const RenderLaunch& launch, const Ray& ray, float t) {
  const float3 base = make_float3(0.8F, 0.6F, 0.4F);
  if (!launch.lighting.enabled) return base;

  const float3 p = ray.at(t);
  const float3 n = surface_normal(launch, p);
  const float3 l = launch.lighting.light_direction;
  const float diffuse = fmaxf(0.0F, dot(n, l));
  const float shadow =
      launch.lighting.shadows ? soft_shadow(launch, Ray{p + n * (launch.march.hit_epsilon * 3.0F), l}) : 1.0F;
  const float specular = powf(fmaxf(0.0F, dot(reflect(-l, n), -ray.direction)), 22.0F);

  const float light = launch.lighting.ambient + 1.25F * diffuse * shadow;
  return base * light + make_float3(1.35F, 1.18F, 0.95F) * (specular * (0.7F + 0.3F * shadow));
}

__device__ std::uint32_t pack_rgba8(float3 color) {
  const auto channel = [](float value) { return static_cast<std::uint32_t>(__saturatef(value) * 255.0F); };
  return (255U << 24U) | (channel(color.z) << 16U) | (channel(color.y) << 8U) | channel(color.x);
}

__global__ void render_kernel(RenderLaunch launch) {
  const std::uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= launch.width || y >= launch.height) return;

  const float px = 2.0F * (static_cast<float>(x) + 0.5F) / static_cast<float>(launch.width) - 1.0F;
  const float py = 1.0F - 2.0F * (static_cast<float>(y) + 0.5F) / static_cast<float>(launch.height);

  const DeviceCamera& camera = launch.camera;
  const Ray ray{camera.position,
                normalize(camera.forward + camera.right * (px * camera.aspect * camera.tan_half_fov_y) +
                          camera.up * (py * camera.tan_half_fov_y))};

  float3 color = make_float3(0.16F + 0.12F * py, 0.12F + 0.09F * py, 0.10F + 0.06F * py);
  if (const Hit hit = march(launch, ray); hit.found) {
    const float fog = expf(-0.02F * hit.t);
    color = lerp(make_float3(0.18F, 0.12F, 0.09F), shade(launch, ray, hit.t), fog);
  }

  surf2Dwrite(pack_rgba8(color), launch.target, static_cast<int>(x * sizeof(std::uint32_t)), static_cast<int>(y));
}

std::uint32_t blocks_for(std::uint32_t count, std::uint32_t block) { return (count + block - 1) / block; }

}  // namespace

cudaError_t launch_voxelize(const VoxelizeLaunch& launch, cudaStream_t stream) noexcept {
  if (launch.z_begin >= launch.z_end) return cudaSuccess;

  const dim3 block{8, 8, 4};
  const dim3 grid{blocks_for(launch.edge, block.x), blocks_for(launch.edge, block.y),
                  blocks_for(launch.z_end - launch.z_begin, block.z)};
  voxelize_kernel<<<grid, block, 0, stream>>>(launch);
  return cudaGetLastError();
}

cudaError_t launch_render(const RenderLaunch& launch, cudaStream_t stream) noexcept {
  const dim3 block{16, 16, 1};
  const dim3 grid{blocks_for(launch.width, block.x), blocks_for(launch.height, block.y), 1};
  render_kernel<<<grid, block, 0, stream>>>(launch);
  return cudaGetLastError();
}

}  // namespace mandelbulb::detail
