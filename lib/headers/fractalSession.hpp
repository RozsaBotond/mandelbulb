#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>
#include <expected>
#include <optional>
#include <string>
#include <variant>

#include "cudaError.hpp"
#include "distanceVolume.hpp"
#include "renderSettings.hpp"
#include "renderTarget.hpp"
#include "volumeCache.hpp"
#include "voxelizer.hpp"

namespace mandelbulb {

class FractalSession {
 public:
  struct Empty {};
  struct Building {
    Voxelizer voxelizer;
  };
  struct Ready {
    DistanceVolume volume;
    bool from_cache;
  };
  struct Failed {
    std::string reason;
  };
  using State = std::variant<Empty, Building, Ready, Failed>;

  explicit FractalSession(std::optional<VolumeCache> cache = std::nullopt, std::uint32_t slabs_per_update = 8);

  void request(const VolumeKey& key, cudaStream_t stream);
  void update(cudaStream_t stream);

  [[nodiscard]] std::expected<void, CudaError> render(const RenderTarget& target, const Camera& camera,
                                                      const RenderSettings& settings, cudaStream_t stream) const;

  [[nodiscard]] const State& state() const noexcept { return state_; }
  [[nodiscard]] const std::optional<VolumeKey>& key() const noexcept { return key_; }
  [[nodiscard]] float progress() const noexcept;
  [[nodiscard]] const std::optional<CacheError>& last_cache_error() const noexcept { return last_cache_error_; }

 private:
  void finish(DistanceVolume volume, cudaStream_t stream);

  std::optional<VolumeCache> cache_;
  std::uint32_t slabs_per_update_;
  std::optional<VolumeKey> key_;
  State state_;
  std::optional<CacheError> last_cache_error_;
};

}  // namespace mandelbulb
