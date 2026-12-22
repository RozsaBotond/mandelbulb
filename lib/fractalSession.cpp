#include "fractalSession.hpp"

#include <string>
#include <utility>
#include <vector>

#include "renderer.hpp"

namespace mandelbulb {
namespace {

template <typename... Visitors>
struct Overloaded : Visitors... {
  using Visitors::operator()...;
};

}  // namespace

FractalSession::FractalSession(std::optional<VolumeCache> cache, std::uint32_t slabs_per_update)
    : cache_{std::move(cache)}, slabs_per_update_{slabs_per_update == 0 ? 1 : slabs_per_update} {}

void FractalSession::request(const VolumeKey& key, cudaStream_t stream) {
  if (key_ == key && !std::holds_alternative<Failed>(state_)) return;
  key_ = key;
  last_cache_error_.reset();
  state_ = Empty{};

  if (cache_) {
    if (auto voxels = cache_->load(key)) {
      auto volume = DistanceVolume::create(key.resolution, key.bounds);
      if (!volume) {
        state_ = Failed{std::string{describe(volume.error())}};
        return;
      }
      volume->upload(*voxels, stream);
      state_ = Ready{std::move(*volume), true};
      return;
    } else if (voxels.error() != CacheError::NotFound) {
      last_cache_error_ = voxels.error();
    }
  }

  auto voxelizer = Voxelizer::start(key.fractal, key.resolution, key.bounds);
  if (!voxelizer) {
    state_ = Failed{std::string{describe(voxelizer.error())}};
    return;
  }
  state_ = Building{std::move(*voxelizer)};
}

void FractalSession::update(cudaStream_t stream) {
  auto* building = std::get_if<Building>(&state_);
  if (building == nullptr) return;

  auto progress = building->voxelizer.advance(slabs_per_update_, stream);
  if (!progress) {
    state_ = Failed{progress.error().describe()};
    return;
  }
  if (progress->complete()) finish(std::move(building->voxelizer).take(), stream);
}

void FractalSession::finish(DistanceVolume volume, cudaStream_t stream) {
  if (cache_ && key_) {
    std::vector<float> voxels(static_cast<std::size_t>(volume.resolution().voxel_count()));
    volume.download(voxels, stream);
    if (auto stored = cache_->store(*key_, voxels); !stored) last_cache_error_ = stored.error();
  }
  state_ = Ready{std::move(volume), false};
}

std::expected<void, CudaError> FractalSession::render(const RenderTarget& target, const Camera& camera,
                                                      const RenderSettings& settings, cudaStream_t stream) const {
  const auto* ready = std::get_if<Ready>(&state_);
  if (ready == nullptr) return {};
  return mandelbulb::render(target, ready->volume, camera, settings, stream);
}

float FractalSession::progress() const noexcept {
  return std::visit(Overloaded{
                        [](const Empty&) { return 0.0F; },
                        [](const Building& b) { return b.voxelizer.progress().fraction(); },
                        [](const Ready&) { return 1.0F; },
                        [](const Failed&) { return 0.0F; },
                    },
                    state_);
}

}  // namespace mandelbulb
