#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <optional>
#include <print>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <variant>
#include <vector>

#include <CLI/CLI.hpp>

#include "cudaError.hpp"
#include "cudaHandle.hpp"
#include "fractalSession.hpp"
#include "geometry.hpp"
#include "renderSettings.hpp"
#include "renderTarget.hpp"
#include "volumeCache.hpp"

namespace {

using namespace mandelbulb;

struct AppOptions {
  std::uint32_t resolution{256};
  std::uint32_t width{1280};
  std::uint32_t height{720};
  std::uint32_t slabs_per_update{16};

  FractalParams fractal{};
  VolumeBounds bounds{};
  Camera camera{};
  RenderSettings settings{};

  bool no_lighting{false};
  bool no_shadows{false};

  std::optional<std::filesystem::path> output;
  std::optional<std::filesystem::path> cache_dir;
};

std::filesystem::path default_output_path() {
  const auto now = std::chrono::current_zone()->to_local(
      std::chrono::floor<std::chrono::seconds>(std::chrono::system_clock::now()));
  return std::filesystem::path{"output"} / std::format("mandelbulb_{:%Y_%m_%d_%H_%M_%S}.png", now);
}

class OffscreenImage {
 public:
  explicit OffscreenImage(Extent2D extent) : extent_{extent} {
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

  [[nodiscard]] std::vector<std::byte> download(cudaStream_t stream) const {
    const std::size_t row_bytes = std::size_t{extent_.width} * 4uz;
    std::vector<std::byte> pixels(row_bytes * extent_.height);
    throw_on_error(cudaMemcpy2DFromArrayAsync(pixels.data(), row_bytes, array_.get(), 0, 0, row_bytes,
                                              extent_.height, cudaMemcpyDeviceToHost, stream));
    throw_on_error(cudaStreamSynchronize(stream));
    return pixels;
  }

 private:
  Extent2D extent_;
  UniqueArray array_;
  UniqueSurface surface_;
};

void append_be_u32(std::vector<std::byte>& out, std::uint32_t value) {
  for (int shift = 24; shift >= 0; shift -= 8) {
    out.push_back(static_cast<std::byte>((value >> shift) & 0xFFU));
  }
}

std::uint32_t crc32(std::span<const std::byte> bytes) noexcept {
  std::uint32_t crc = 0xFFFFFFFFU;
  for (const std::byte b : bytes) {
    crc ^= std::to_integer<std::uint32_t>(b);
    for (int bit = 0; bit < 8; ++bit) {
      crc = (crc >> 1U) ^ (0xEDB88320U & (0U - (crc & 1U)));
    }
  }
  return ~crc;
}

std::vector<std::byte> zlib_stored(std::span<const std::byte> data) {
  constexpr std::size_t max_block = 65535uz;
  std::vector<std::byte> out{std::byte{0x78}, std::byte{0x01}};

  std::uint32_t a = 1;
  std::uint32_t b = 0;
  for (const std::byte byte : data) {
    a = (a + std::to_integer<std::uint32_t>(byte)) % 65521U;
    b = (b + a) % 65521U;
  }

  for (std::size_t offset = 0uz; offset < data.size() || offset == 0uz; offset += max_block) {
    const std::size_t length = std::min(max_block, data.size() - offset);
    const bool last = offset + length >= data.size();
    const auto len16 = static_cast<std::uint16_t>(length);
    const auto nlen16 = static_cast<std::uint16_t>(~len16);

    out.push_back(static_cast<std::byte>(last ? 1U : 0U));
    out.push_back(static_cast<std::byte>(len16 & 0xFFU));
    out.push_back(static_cast<std::byte>(len16 >> 8U));
    out.push_back(static_cast<std::byte>(nlen16 & 0xFFU));
    out.push_back(static_cast<std::byte>(nlen16 >> 8U));

    const auto block = data.subspan(offset, length);
    out.append_range(block);
    if (last) break;
  }

  append_be_u32(out, (b << 16U) | a);
  return out;
}

void write_bytes(std::ostream& out, std::span<const std::byte> bytes) {
  out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
}

void write_chunk(std::ostream& out, std::array<char, 4> type, std::span<const std::byte> payload) {
  std::vector<std::byte> chunk;
  chunk.reserve(12uz + payload.size());
  append_be_u32(chunk, static_cast<std::uint32_t>(payload.size()));
  chunk.append_range(std::as_bytes(std::span{type}));
  chunk.append_range(payload);
  append_be_u32(chunk, crc32(std::span{chunk}.subspan(4)));
  write_bytes(out, chunk);
}

void write_png_rgba8(const std::filesystem::path& path, Extent2D extent, std::span<const std::byte> rgba) {
  if (rgba.size() != extent.pixel_count() * 4uz) {
    throw std::invalid_argument{"PNG writer: pixel buffer size mismatch"};
  }

  if (path.has_parent_path()) {
    std::filesystem::create_directories(path.parent_path());
  }

  const std::size_t row_bytes = std::size_t{extent.width} * 4uz;
  std::vector<std::byte> raw;
  raw.reserve((row_bytes + 1uz) * extent.height);
  for (std::size_t y = 0uz; y < extent.height; ++y) {
    raw.push_back(std::byte{0});
    raw.append_range(rgba.subspan(y * row_bytes, row_bytes));
  }

  std::vector<std::byte> ihdr;
  ihdr.reserve(13uz);
  append_be_u32(ihdr, extent.width);
  append_be_u32(ihdr, extent.height);
  constexpr std::array<std::byte, 5> ihdr_tail{
      std::byte{8}, std::byte{6}, std::byte{0}, std::byte{0}, std::byte{0},
  };
  ihdr.append_range(ihdr_tail);

  std::ofstream out{path, std::ios::binary | std::ios::trunc};
  constexpr std::array<std::uint8_t, 8> signature{0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};
  write_bytes(out, std::as_bytes(std::span{signature}));
  write_chunk(out, {'I', 'H', 'D', 'R'}, ihdr);
  write_chunk(out, {'I', 'D', 'A', 'T'}, zlib_stored(raw));
  write_chunk(out, {'I', 'E', 'N', 'D'}, {});

  if (!out) {
    throw std::runtime_error{std::format("failed to write PNG file: {}", path.string())};
  }
}

void render_to_file(const AppOptions& options) {
  UniqueStream stream;
  {
    cudaStream_t raw{};
    throw_on_error(cudaStreamCreateWithFlags(&raw, cudaStreamNonBlocking));
    stream.reset(raw);
  }

  std::optional<VolumeCache> cache;
  if (options.cache_dir) {
    cache.emplace(*options.cache_dir);
  }

  const VolumeKey key{options.fractal, VoxelResolution{options.resolution}, options.bounds};
  FractalSession session{std::move(cache), options.slabs_per_update};

  const auto start_time = std::chrono::steady_clock::now();
  session.request(key, stream.get());
  while (std::holds_alternative<FractalSession::Building>(session.state())) {
    session.update(stream.get());
  }

  if (const auto* failed = std::get_if<FractalSession::Failed>(&session.state())) {
    throw std::runtime_error{std::format("volume generation failed: {}", failed->reason)};
  }

  const auto* ready = std::get_if<FractalSession::Ready>(&session.state());
  if (ready == nullptr) {
    throw std::runtime_error{"fractal session did not reach Ready state"};
  }

  const Extent2D extent{options.width, options.height};
  const OffscreenImage image{extent};

  RenderSettings settings = options.settings;
  if (options.no_lighting) settings.lighting.enabled = false;
  if (options.no_shadows) settings.lighting.shadows = false;

  if (auto rendered = session.render(image.target(), options.camera, settings, stream.get()); !rendered) {
    throw CudaException{rendered.error()};
  }

  const std::vector<std::byte> pixels = image.download(stream.get());
  const std::filesystem::path output_path = options.output.value_or(default_output_path());
  write_png_rgba8(output_path, extent, pixels);

  const std::chrono::duration<double, std::milli> elapsed = std::chrono::steady_clock::now() - start_time;
  std::println("Saved {} ({}x{}, volume {}^3, power={}, iterations={}, {}, {:.1f} ms)", output_path.string(),
               extent.width, extent.height, options.resolution, options.fractal.power,
               options.fractal.max_iterations, ready->from_cache ? "cache hit" : "voxelized", elapsed.count());
}

}  // namespace

int main(int argc, char** argv) {
  CLI::App app{"Render a 3D Mandelbulb fractal to a PNG image using CUDA ray marching"};
  AppOptions options;

  std::tuple<float, float, float> camera_pos{options.camera.position.x, options.camera.position.y,
                                             options.camera.position.z};
  std::tuple<float, float, float> camera_target{options.camera.target.x, options.camera.target.y,
                                                options.camera.target.z};
  std::tuple<float, float, float> light_dir{options.settings.lighting.light_direction.x,
                                            options.settings.lighting.light_direction.y,
                                            options.settings.lighting.light_direction.z};

  app.add_option("-o,--output", options.output,
                 "Output PNG path (default: output/mandelbulb_<YYYY_MM_DD_HH_MM_SS>.png)")
      ->group("Output");
  app.add_option("--cache", options.cache_dir, "Directory for caching distance volumes")->group("Output");

  app.add_option("-W,--width", options.width, "Image width in pixels")
      ->capture_default_str()
      ->check(CLI::PositiveNumber)
      ->group("Image");
  app.add_option("-H,--height", options.height, "Image height in pixels")
      ->capture_default_str()
      ->check(CLI::PositiveNumber)
      ->group("Image");

  app.add_option("-r,--resolution", options.resolution, "Voxel volume edge resolution (N^3)")
      ->capture_default_str()
      ->check(CLI::PositiveNumber)
      ->group("Fractal");
  app.add_option("-p,--power", options.fractal.power, "Mandelbulb exponent / power")
      ->capture_default_str()
      ->check(CLI::PositiveNumber)
      ->group("Fractal");
  app.add_option("-b,--bailout", options.fractal.bailout, "Escape bailout radius")
      ->capture_default_str()
      ->check(CLI::PositiveNumber)
      ->group("Fractal");
  app.add_option("-i,--iterations", options.fractal.max_iterations, "Maximum fractal iterations")
      ->capture_default_str()
      ->check(CLI::PositiveNumber)
      ->group("Fractal");
  app.add_option("--bounds", options.bounds.half_extent, "Volume half-extent [-B, B]^3")
      ->capture_default_str()
      ->check(CLI::PositiveNumber)
      ->group("Fractal");
  app.add_option("--slabs", options.slabs_per_update, "Z-slabs computed per voxelizer step")
      ->capture_default_str()
      ->check(CLI::PositiveNumber)
      ->group("Fractal");

  app.add_option("--camera-pos", camera_pos, "Camera position (x y z)")
      ->capture_default_str()
      ->group("Camera");
  app.add_option("--camera-target", camera_target, "Camera look-at target (x y z)")
      ->capture_default_str()
      ->group("Camera");
  app.add_option("--fov", options.camera.vertical_fov_degrees, "Vertical field of view in degrees")
      ->capture_default_str()
      ->check(CLI::Range(1.0F, 179.0F))
      ->group("Camera");
  app.add_option("-z,--zoom", options.camera.zoom, "Camera zoom factor")
      ->capture_default_str()
      ->check(CLI::PositiveNumber)
      ->group("Camera");

  app.add_option("--max-steps", options.settings.march.max_steps, "Maximum ray marching steps")
      ->capture_default_str()
      ->check(CLI::PositiveNumber)
      ->group("Rendering");
  app.add_option("--hit-epsilon", options.settings.march.hit_epsilon, "Surface hit distance threshold")
      ->capture_default_str()
      ->check(CLI::PositiveNumber)
      ->group("Rendering");
  app.add_option("--normal-epsilon", options.settings.march.normal_epsilon, "Normal gradient epsilon")
      ->capture_default_str()
      ->check(CLI::PositiveNumber)
      ->group("Rendering");
  app.add_option("--max-distance", options.settings.march.max_distance, "Maximum ray marching distance")
      ->capture_default_str()
      ->check(CLI::PositiveNumber)
      ->group("Rendering");
  app.add_option("--light-dir", light_dir, "Directional light vector (x y z)")
      ->capture_default_str()
      ->group("Rendering");
  app.add_option("--ambient", options.settings.lighting.ambient, "Ambient light intensity")
      ->capture_default_str()
      ->check(CLI::Range(0.0F, 2.0F))
      ->group("Rendering");
  app.add_option("--shadow-steps", options.settings.lighting.shadow_steps, "Soft shadow marching steps")
      ->capture_default_str()
      ->group("Rendering");
  app.add_option("--shadow-strength", options.settings.lighting.shadow_strength, "Soft shadow sharpness")
      ->capture_default_str()
      ->check(CLI::PositiveNumber)
      ->group("Rendering");
  app.add_flag("--no-lighting", options.no_lighting, "Disable lighting and shading")->group("Rendering");
  app.add_flag("--no-shadows", options.no_shadows, "Disable soft shadows")->group("Rendering");

  CLI11_PARSE(app, argc, argv);

  options.camera.position = std::make_from_tuple<Vec3>(camera_pos);
  options.camera.target = std::make_from_tuple<Vec3>(camera_target);
  options.settings.lighting.light_direction = std::make_from_tuple<Vec3>(light_dir);

  try {
    render_to_file(options);
    return 0;
  } catch (const std::exception& error) {
    std::println(stderr, "error: {}", error.what());
    return 1;
  }
}
