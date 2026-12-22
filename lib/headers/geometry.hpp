#pragma once
#include <cstdint>
#include <stdexcept>

namespace mandelbulb {

struct Vec3 {
  float x{};
  float y{};
  float z{};

  friend constexpr bool operator==(const Vec3&, const Vec3&) noexcept = default;
};

[[nodiscard]] constexpr Vec3 operator+(Vec3 a, Vec3 b) noexcept {
  return {a.x + b.x, a.y + b.y, a.z + b.z};
}
[[nodiscard]] constexpr Vec3 operator-(Vec3 a, Vec3 b) noexcept {
  return {a.x - b.x, a.y - b.y, a.z - b.z};
}
[[nodiscard]] constexpr Vec3 operator*(Vec3 v, float s) noexcept { return {v.x * s, v.y * s, v.z * s}; }
[[nodiscard]] constexpr Vec3 operator*(float s, Vec3 v) noexcept { return v * s; }

class VoxelResolution {
 public:
  constexpr explicit VoxelResolution(std::uint32_t edge) : edge_{edge} {
    if (edge == 0) throw std::invalid_argument{"VoxelResolution: edge must be positive"};
  }

  [[nodiscard]] constexpr std::uint32_t edge() const noexcept { return edge_; }

  [[nodiscard]] constexpr std::uint64_t voxel_count() const noexcept {
    const std::uint64_t e = edge_;
    return e * e * e;
  }

  friend constexpr bool operator==(VoxelResolution, VoxelResolution) noexcept = default;

 private:
  std::uint32_t edge_;
};

struct VolumeBounds {
  float half_extent{1.25F};

  [[nodiscard]] constexpr float voxel_size(VoxelResolution resolution) const noexcept {
    return 2.0F * half_extent / static_cast<float>(resolution.edge());
  }

  friend constexpr bool operator==(const VolumeBounds&, const VolumeBounds&) noexcept = default;
};

struct Extent2D {
  std::uint32_t width{};
  std::uint32_t height{};

  [[nodiscard]] constexpr std::uint64_t pixel_count() const noexcept {
    return std::uint64_t{width} * height;
  }

  friend constexpr bool operator==(const Extent2D&, const Extent2D&) noexcept = default;
};

}  // namespace mandelbulb
