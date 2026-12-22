#pragma once

#include <cstdint>

#include "geometry.hpp"

namespace mandelbulb {

struct Camera {
  Vec3 position{3.5F, 2.0F, 3.5F};
  Vec3 target{};
  Vec3 up{0.0F, 1.0F, 0.0F};
  float vertical_fov_degrees{45.0F};
  float zoom{1.0F};

  friend constexpr bool operator==(const Camera&, const Camera&) noexcept = default;
};

struct MarchSettings {
  float hit_epsilon{0.0015F};
  float normal_epsilon{0.0008F};
  float max_distance{50.0F};
  std::uint32_t max_steps{180};

  friend constexpr bool operator==(const MarchSettings&, const MarchSettings&) noexcept = default;
};

struct LightingSettings {
  bool enabled{true};
  bool shadows{true};
  Vec3 light_direction{0.7F, 1.25F, 0.4F};
  float ambient{0.34F};
  std::uint32_t shadow_steps{20};
  float shadow_strength{8.0F};

  friend constexpr bool operator==(const LightingSettings&, const LightingSettings&) noexcept = default;
};

struct RenderSettings {
  MarchSettings march{};
  LightingSettings lighting{};

  friend constexpr bool operator==(const RenderSettings&, const RenderSettings&) noexcept = default;
};

}  // namespace mandelbulb
