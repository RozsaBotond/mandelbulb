#include <filesystem>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "check.hpp"
#include "volumeCache.hpp"

namespace {

using namespace mandelbulb;
namespace fs = std::filesystem;

struct TempDir {
  fs::path path;

  explicit TempDir(const char* name) : path{fs::temp_directory_path() / name} { fs::remove_all(path); }
  ~TempDir() {
    std::error_code ignored;
    fs::remove_all(path, ignored);
  }
};

VolumeKey key_with(float power, std::uint32_t edge = 8) {
  return VolumeKey{FractalParams{.power = power}, VoxelResolution{edge}, VolumeBounds{}};
}

std::vector<float> ramp(const VolumeKey& key) {
  std::vector<float> voxels(static_cast<std::size_t>(key.resolution.voxel_count()));
  std::iota(voxels.begin(), voxels.end(), 0.0F);
  return voxels;
}

void key_hash() {
  const VolumeKey base = key_with(8.0F);
  check::expect(base.hash() == key_with(8.0F).hash(), "hash is deterministic");
  check::expect(base.hash() != key_with(8.001F).hash(), "small power changes change the hash");
  check::expect(base.hash() != key_with(8.0F, 9).hash(), "resolution changes the hash");

  VolumeKey bailout = base;
  bailout.fractal.bailout = 10.0F;
  check::expect(bailout.hash() != base.hash(), "bailout changes the hash");

  VolumeKey iterations = base;
  iterations.fractal.max_iterations = 16;
  check::expect(iterations.hash() != base.hash(), "max_iterations changes the hash");

  VolumeKey bounds = base;
  bounds.bounds.half_extent = 1.5F;
  check::expect(bounds.hash() != base.hash(), "bounds change the hash");
}

void round_trip(const VolumeCache& cache) {
  const VolumeKey key = key_with(8.0F);
  check::expect(cache.load(key).error() == CacheError::NotFound, "missing file is NotFound");
  check::expect(cache.store(key, ramp(key)).has_value(), "store succeeds");
  const auto loaded = cache.load(key);
  check::expect(loaded.has_value() && *loaded == ramp(key), "load returns the stored voxels");
  check::expect(!fs::exists(fs::path{cache.path_for(key)} += ".tmp"), "no temporary file is left behind");
}

void store_validates_voxel_count(const VolumeCache& cache) {
  const VolumeKey key = key_with(8.0F, 4);
  const std::vector<float> wrong_size(10, 0.0F);
  check::expect_throws<std::invalid_argument>(
      [&] { static_cast<void>(cache.store(key, wrong_size)); }, "store rejects mismatched voxel count");
}

void corrupted_files(const VolumeCache& cache) {
  const VolumeKey key = key_with(7.0F);
  check::expect(cache.store(key, ramp(key)).has_value(), "store succeeds");
  const fs::path path = cache.path_for(key);

  fs::resize_file(path, 4);
  check::expect(cache.load(key).error() == CacheError::Truncated, "truncated header is Truncated");

  check::expect(cache.store(key, ramp(key)).has_value(), "store succeeds again");
  fs::resize_file(path, fs::file_size(path) - 4);
  check::expect(cache.load(key).error() == CacheError::Truncated, "truncated payload is Truncated");

  check::expect(cache.store(key, ramp(key)).has_value(), "store succeeds for extra-bytes test");
  {
    std::ofstream file{path, std::ios::binary | std::ios::app};
    file.put('\0');
  }
  check::expect(cache.load(key).error() == CacheError::BadHeader, "trailing bytes are rejected as BadHeader");

  check::expect(cache.store(key, ramp(key)).has_value(), "store succeeds for magic test");
  {
    std::fstream file{path, std::ios::in | std::ios::out | std::ios::binary};
    file.seekp(0);
    file.put('X');
  }
  check::expect(cache.load(key).error() == CacheError::BadHeader, "wrong magic is BadHeader");

  check::expect(cache.store(key, ramp(key)).has_value(), "store succeeds for version test");
  {
    std::fstream file{path, std::ios::in | std::ios::out | std::ios::binary};
    file.seekp(8);
    file.put('\x02');
  }
  check::expect(cache.load(key).error() == CacheError::VersionMismatch, "wrong version is VersionMismatch");

  const VolumeKey other = key_with(6.0F);
  fs::copy_file(cache.path_for(key_with(8.0F)), cache.path_for(other), fs::copy_options::overwrite_existing);
  check::expect(cache.load(other).error() == CacheError::KeyMismatch, "file of another key is KeyMismatch");
}

}  // namespace

int main() {
  const TempDir temp{"mandelbulb_volume_cache_test"};
  const VolumeCache cache{temp.path};

  key_hash();
  round_trip(cache);
  store_validates_voxel_count(cache);
  corrupted_files(cache);

  return check::report("volumeCacheTest");
}
