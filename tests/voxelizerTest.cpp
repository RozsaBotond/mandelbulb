#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <print>
#include <stdexcept>
#include <vector>

#include "check.hpp"
#include "voxelizer.hpp"

namespace {

using namespace mandelbulb;

double reference_distance(double cx, double cy, double cz, const FractalParams& fractal) {
  double zx = 0.0;
  double zy = 0.0;
  double zz = 0.0;
  double dr = 1.0;
  double r = 0.0;
  for (std::uint32_t i = 0; i < fractal.max_iterations && r <= fractal.bailout; ++i) {
    const double safe_r = std::max(r, 1e-6);
    const double theta = std::acos(std::clamp(zz / safe_r, -1.0, 1.0)) * fractal.power;
    const double phi = std::atan2(zy, zx) * fractal.power;
    const double r_pow = std::pow(safe_r, fractal.power - 1.0);
    dr = r_pow * fractal.power * dr + 1.0;
    const double scale = r_pow * safe_r;
    zx = std::sin(theta) * std::cos(phi) * scale + cx;
    zy = std::sin(theta) * std::sin(phi) * scale + cy;
    zz = std::cos(theta) * scale + cz;
    r = std::sqrt(zx * zx + zy * zy + zz * zz);
  }
  return r < 1e-6 ? 0.0 : 0.5 * std::log(r) * r / dr;
}

void matches_cpu_reference() {
  const FractalParams fractal{};
  const VoxelResolution resolution{96};
  const VolumeBounds bounds{};

  auto voxelizer = Voxelizer::start(fractal, resolution, bounds);
  check::expect(voxelizer.has_value(), "voxelizer starts");
  if (!voxelizer) return;

  check::expect(voxelizer->progress().slabs_done == 0 && voxelizer->progress().slabs_total == 96,
                "initial progress is 0/96");
  check::expect(voxelizer->fractal() == fractal, "voxelizer preserves fractal params");

  std::uint32_t calls = 0;
  while (!voxelizer->done()) {
    const auto progress = voxelizer->advance(10, nullptr);
    check::expect(progress.has_value(), "advance succeeds");
    if (!progress) return;
    ++calls;
  }
  check::expect(calls == 10, "96 slabs in steps of 10 take 10 calls");
  check::expect(voxelizer->progress().fraction() == 1.0F, "completed fraction is 1.0");

  const auto extra = voxelizer->advance(10, nullptr);
  check::expect(extra.has_value() && extra->complete(), "advance after completion is a safe no-op");

  DistanceVolume volume = std::move(*voxelizer).take();
  std::vector<float> field(static_cast<std::size_t>(resolution.voxel_count()));
  volume.download(field, nullptr);

  const std::uint32_t n = resolution.edge();
  const auto center = [&](std::uint32_t i) { return (2.0 * (i + 0.5) / n - 1.0) * bounds.half_extent; };
  std::vector<double> errors;
  for (std::uint32_t z = 0; z < n; z += 5) {
    for (std::uint32_t y = 0; y < n; y += 3) {
      for (std::uint32_t x = 0; x < n; x += 2) {
        const double expected = reference_distance(center(x), center(y), center(z), fractal);
        const float actual = field[(std::size_t{z} * n + y) * n + x];
        errors.push_back(std::abs(expected - actual));
      }
    }
  }
  std::ranges::sort(errors);
  const double voxel = bounds.voxel_size(resolution);
  std::println("voxel {:.3e}  median {:.3e}  p99 {:.3e}  max {:.3e}", voxel, errors[errors.size() / 2],
               errors[errors.size() * 99 / 100], errors.back());
  check::expect(errors[errors.size() * 99 / 100] < 1e-3 * voxel, "99% of GPU distances match the double reference");
  check::expect(errors.back() < voxel, "every GPU distance is within one voxel of the reference");
}

void volume_upload_download_round_trip() {
  const VoxelResolution resolution{16};
  auto volume = DistanceVolume::create(resolution, VolumeBounds{});
  check::expect(volume.has_value(), "DistanceVolume::create succeeds");
  if (!volume) return;

  std::vector<float> input(static_cast<std::size_t>(resolution.voxel_count()));
  std::iota(input.begin(), input.end(), 0.25F);
  volume->upload(input, nullptr);

  std::vector<float> output(input.size(), 0.0F);
  volume->download(output, nullptr);
  check::expect(output == input, "DistanceVolume upload/download round-trips exactly");

  std::vector<float> wrong(4, 0.0F);
  check::expect_throws<std::invalid_argument>([&] { volume->upload(wrong, nullptr); },
                                              "upload rejects mismatched span size");
  check::expect_throws<std::invalid_argument>([&] { volume->download(wrong, nullptr); },
                                              "download rejects mismatched span size");
}

void rejects_impossible_volume() {
  auto voxelizer = Voxelizer::start(FractalParams{}, VoxelResolution{1U << 20U}, VolumeBounds{});
  check::expect(!voxelizer && voxelizer.error() == VolumeError::ExceedsDeviceLimits, "oversized volume is rejected");
}

void take_requires_completion() {
  auto voxelizer = Voxelizer::start(FractalParams{}, VoxelResolution{16}, VolumeBounds{});
  check::expect(voxelizer.has_value(), "small voxelizer starts");
  if (!voxelizer) return;

  check::expect_throws<std::logic_error>([&] { static_cast<void>(std::move(*voxelizer).take()); },
                                         "take() before completion throws");
}

}  // namespace

int main() {
  matches_cpu_reference();
  volume_upload_download_round_trip();
  rejects_impossible_volume();
  take_requires_completion();
  return check::report("voxelizerTest");
}
