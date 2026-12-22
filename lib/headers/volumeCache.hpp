#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <span>
#include <string_view>
#include <vector>

#include "fractalParams.hpp"
#include "geometry.hpp"

namespace mandelbulb {

struct VolumeKey {
  FractalParams fractal;
  VoxelResolution resolution;
  VolumeBounds bounds;

  [[nodiscard]] std::uint64_t hash() const noexcept;

  friend bool operator==(const VolumeKey&, const VolumeKey&) noexcept = default;
};

enum class CacheError { NotFound, BadHeader, VersionMismatch, KeyMismatch, Truncated, IoError };

[[nodiscard]] std::string_view describe(CacheError error) noexcept;

class VolumeCache {
 public:
  explicit VolumeCache(std::filesystem::path directory);

  [[nodiscard]] const std::filesystem::path& directory() const noexcept { return directory_; }
  [[nodiscard]] std::filesystem::path path_for(const VolumeKey& key) const;

  [[nodiscard]] std::expected<std::vector<float>, CacheError> load(const VolumeKey& key) const;
  [[nodiscard]] std::expected<void, CacheError> store(const VolumeKey& key, std::span<const float> voxels) const;

 private:
  std::filesystem::path directory_;
};

}  // namespace mandelbulb
