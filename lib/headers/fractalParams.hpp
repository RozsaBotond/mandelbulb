#pragma once

#include <cstdint>

namespace mandelbulb {

struct FractalParams {
  float power{8.0F};
  float bailout{8.0F};
  std::uint32_t max_iterations{12};

  friend constexpr bool operator==(const FractalParams&, const FractalParams&) noexcept = default;
};

}  // namespace mandelbulb
