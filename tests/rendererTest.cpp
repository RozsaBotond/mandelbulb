#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "check.hpp"
#include "cudaError.hpp"
#include "cudaHandle.hpp"
#include "fractalSession.hpp"
#include "renderer.hpp"
#include "voxelizer.hpp"

namespace {

using namespace mandelbulb;

class TestImage {
 public:
  explicit TestImage(Extent2D extent) : extent_{extent} {
    const cudaChannelFormatDesc format = cudaCreateChannelDesc(8, 8, 8, 8, cudaChannelFormatKindUnsigned);
    cudaArray_t raw_array{};
    throw_on_error(cudaMallocArray(&raw_array, &format, extent.width, extent.height, cudaArraySurfaceLoadStore));
    array_.reset(raw_array);

    cudaResourceDesc resource{};
    resource.resType = cudaResourceTypeArray;
    resource.res.array.array = array_.get();
    cudaSurfaceObject_t raw_surface{};
    throw_on_error(cudaCreateSurfaceObject(&raw_surface, &resource));
    surface_.reset(raw_surface);
  }

  [[nodiscard]] RenderTarget target() const noexcept { return RenderTarget{surface_.get(), extent_}; }

  [[nodiscard]] std::vector<std::uint8_t> download() const {
    throw_on_error(cudaDeviceSynchronize());
    const std::size_t row_bytes = std::size_t{extent_.width} * 4uz;
    std::vector<std::uint8_t> pixels(row_bytes * extent_.height);
    throw_on_error(cudaMemcpy2DFromArray(pixels.data(), row_bytes, array_.get(), 0, 0, row_bytes, extent_.height,
                                         cudaMemcpyDeviceToHost));
    return pixels;
  }

 private:
  Extent2D extent_;
  UniqueArray array_;
  UniqueSurface surface_;
};

DistanceVolume make_test_volume() {
  auto voxelizer = Voxelizer::start(FractalParams{}, VoxelResolution{64}, VolumeBounds{});
  check::expect(voxelizer.has_value(), "test volume voxelizer starts");
  while (!voxelizer->done()) {
    check::expect(voxelizer->advance(16, nullptr).has_value(), "test volume advance succeeds");
  }
  return std::move(*voxelizer).take();
}

void empty_target_is_noop(const DistanceVolume& volume) {
  check::expect(render(RenderTarget{}, volume, Camera{}, RenderSettings{}, nullptr).has_value(),
                "empty RenderTarget is a no-op");
}

void renders_fractal_and_background(const DistanceVolume& volume) {
  const Extent2D extent{160, 120};
  const TestImage image{extent};

  check::expect(render(image.target(), volume, Camera{}, RenderSettings{}, nullptr).has_value(),
                "render succeeds");
  const auto lit = image.download();

  bool all_opaque = true;
  for (std::size_t i = 3uz; i < lit.size(); i += 4uz) {
    if (lit[i] != 255U) {
      all_opaque = false;
      break;
    }
  }
  check::expect(all_opaque, "rendered alpha channel is 255 for all pixels");

  const std::size_t corner = 0uz;
  const std::size_t center = ((std::size_t{extent.height} / 2uz) * extent.width + extent.width / 2uz) * 4uz;
  const bool center_differs_from_corner =
      lit[center] != lit[corner] || lit[center + 1] != lit[corner + 1] || lit[center + 2] != lit[corner + 2];
  check::expect(center_differs_from_corner, "fractal center pixel differs from background corner");

  RenderSettings unlit_settings{};
  unlit_settings.lighting.enabled = false;
  check::expect(render(image.target(), volume, Camera{}, unlit_settings, nullptr).has_value(),
                "unlit render succeeds");
  const auto unlit = image.download();
  check::expect(lit != unlit, "disabling lighting changes the rendered image");

  RenderSettings no_shadow_settings{};
  no_shadow_settings.lighting.shadows = false;
  check::expect(render(image.target(), volume, Camera{}, no_shadow_settings, nullptr).has_value(),
                "no-shadow render succeeds");
  const auto no_shadows = image.download();
  check::expect(lit != no_shadows, "disabling shadows changes the rendered image");
}

void degenerate_camera_is_safe(const DistanceVolume& volume) {
  const TestImage image{Extent2D{64, 64}};
  const Camera top_down{.position = {0.0F, 4.0F, 0.0F}, .target = {0.0F, 0.0F, 0.0F}, .up = {0.0F, 1.0F, 0.0F}};
  check::expect(render(image.target(), volume, top_down, RenderSettings{}, nullptr).has_value(),
                "render handles camera.up parallel to view direction");
}

void session_render_matches_direct_render() {
  const VolumeKey key{FractalParams{}, VoxelResolution{32}, VolumeBounds{}};
  FractalSession session{std::nullopt, 16};
  session.request(key, nullptr);
  while (std::holds_alternative<FractalSession::Building>(session.state())) {
    session.update(nullptr);
  }

  const Extent2D extent{64, 64};
  const TestImage session_img{extent};
  const TestImage direct_img{extent};

  check::expect(session.render(session_img.target(), Camera{}, RenderSettings{}, nullptr).has_value(),
                "FractalSession::render succeeds");
  const auto* ready = std::get_if<FractalSession::Ready>(&session.state());
  check::expect(ready != nullptr, "session is Ready");
  if (ready == nullptr) return;

  check::expect(render(direct_img.target(), ready->volume, Camera{}, RenderSettings{}, nullptr).has_value(),
                "direct render succeeds");
  check::expect(session_img.download() == direct_img.download(),
                "FractalSession::render matches direct render pixel-for-pixel");
}

}  // namespace

int main() {
  const DistanceVolume volume = make_test_volume();
  empty_target_is_noop(volume);
  renders_fractal_and_background(volume);
  degenerate_camera_is_safe(volume);
  session_render_matches_direct_render();
  return check::report("rendererTest");
}
