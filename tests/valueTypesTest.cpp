#include <stdexcept>
#include <type_traits>

#include "check.hpp"
#include "cudaError.hpp"
#include "cudaHandle.hpp"
#include "distanceVolume.hpp"
#include "fractalParams.hpp"
#include "geometry.hpp"
#include "renderSettings.hpp"
#include "renderTarget.hpp"
#include "volumeCache.hpp"

namespace {

using namespace mandelbulb;

static_assert(Vec3{1, 2, 3} + Vec3{1, 1, 1} == Vec3{2, 3, 4});
static_assert(Vec3{3, 4, 5} - Vec3{1, 2, 3} == Vec3{2, 2, 2});
static_assert(2.0F * Vec3{1, 2, 3} == Vec3{2, 4, 6});
static_assert(Vec3{1, 2, 3} * 2.0F == Vec3{2, 4, 6});
static_assert(VoxelResolution{2048}.voxel_count() == 8'589'934'592ULL);
static_assert(VolumeBounds{}.voxel_size(VoxelResolution{250}) == 0.01F);
static_assert(Extent2D{1920, 1080}.pixel_count() == 2'073'600ULL);
static_assert(!std::is_convertible_v<int, VoxelResolution>);
static_assert(FractalParams{.power = 9.0F}.bailout == 8.0F);
static_assert(RenderSettings{} == RenderSettings{MarchSettings{}, LightingSettings{}});
static_assert(RenderTarget{}.empty());
static_assert(!RenderTarget{.surface = 1, .extent = {4, 4}}.empty());
static_assert(RenderTarget{.surface = 1, .extent = {16, 8}}.aspect_ratio() == 2.0F);

int destroyed = 0;
int last_destroyed = 0;

int fake_destroy(int handle) {
  ++destroyed;
  last_destroyed = handle;
  return 0;
}

using FakeHandle = UniqueCudaHandle<int, &fake_destroy>;

static_assert(!std::is_copy_constructible_v<FakeHandle>);
static_assert(!std::is_copy_assignable_v<FakeHandle>);
static_assert(std::is_nothrow_move_constructible_v<FakeHandle>);
static_assert(std::is_nothrow_move_assignable_v<FakeHandle>);

void handle_ownership() {
  {
    FakeHandle a{7};
    FakeHandle b{std::move(a)};
    check::expect(!a && b.get() == 7, "move transfers the handle");
    b = FakeHandle{9};
    check::expect(destroyed == 1 && last_destroyed == 7, "move assignment destroys the old handle");
    FakeHandle& alias = b;
    b = std::move(alias);
    check::expect(b.get() == 9 && destroyed == 1, "self-move keeps the handle");
    check::expect(b.release() == 9 && !b, "release gives up ownership");
  }
  check::expect(destroyed == 1, "released and empty handles are not destroyed");
  {
    FakeHandle c{3};
    c.reset();
    check::expect(destroyed == 2 && last_destroyed == 3, "reset destroys");
  }
  check::expect(destroyed == 2, "empty handle is not destroyed again");
}

void invalid_resolution() {
  check::expect_throws<std::invalid_argument>(
      [] { static_cast<void>(VoxelResolution{0}); }, "zero resolution is rejected");
}

void error_types() {
  check::expect(mandelbulb::check(cudaSuccess).has_value(), "check(cudaSuccess) succeeds");

  const auto failed = mandelbulb::check(cudaErrorInvalidValue);
  check::expect(!failed && failed.error().code == cudaErrorInvalidValue, "check() captures error code");
  check::expect(!failed.error().describe().empty(), "CudaError::describe() is non-empty");

  throw_on_error(cudaSuccess);

  bool caught_matching_code = false;
  try {
    throw_on_error(cudaErrorMemoryAllocation);
  } catch (const CudaException& exception) {
    caught_matching_code =
        exception.error().code == cudaErrorMemoryAllocation && !std::string_view{exception.what()}.empty();
  }
  check::expect(caught_matching_code, "throw_on_error throws CudaException with code and message");

  check::expect(!describe(VolumeError::OutOfDeviceMemory).empty(), "describe(OutOfDeviceMemory) is non-empty");
  check::expect(!describe(VolumeError::ExceedsDeviceLimits).empty(), "describe(ExceedsDeviceLimits) is non-empty");

  for (const CacheError err : {CacheError::NotFound, CacheError::BadHeader, CacheError::VersionMismatch,
                               CacheError::KeyMismatch, CacheError::Truncated, CacheError::IoError}) {
    check::expect(!describe(err).empty(), "describe(CacheError) is non-empty");
  }
}

}  // namespace

int main() {
  handle_ownership();
  invalid_resolution();
  error_types();
  return check::report("valueTypesTest");
}
