#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <format>
#include <numeric>
#include <print>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/resource.h>
#include <thread>
#include <vector>

#include <CLI/CLI.hpp>

#include "cudaError.hpp"
#include "cudaHandle.hpp"
#include "distanceVolume.hpp"
#include "fractalParams.hpp"
#include "geometry.hpp"
#include "renderSettings.hpp"
#include "renderTarget.hpp"
#include "renderer.hpp"
#include "volumeCache.hpp"
#include "voxelizer.hpp"

namespace {

using namespace mandelbulb;
namespace fs = std::filesystem;

constexpr double ops_per_fractal_iter = 31.0;  // 23 FP32 ALU ops + 8 SFU/transcendental calls
constexpr double ops_per_voxel_epilogue = 4.0; // logf + 2 mul + 1 div

struct BenchOptions {
  std::vector<std::uint32_t> resolutions{64, 128, 256, 512};
  std::uint32_t cpu_max_res{128};
  std::uint32_t render_volume_res{256};
  std::uint32_t frames{60};
  std::uint32_t slabs{16};
  FractalParams fractal{};
  VolumeBounds bounds{};
  bool markdown{false};
  bool skip_cache{false};
};

struct TempDir {
  fs::path path;

  explicit TempDir(const char* name) : path{fs::temp_directory_path() / name} {
    std::error_code ignored;
    fs::remove_all(path, ignored);
  }
  ~TempDir() {
    std::error_code ignored;
    fs::remove_all(path, ignored);
  }
};

double process_cpu_seconds() noexcept {
  rusage usage{};
  getrusage(RUSAGE_SELF, &usage);
  const auto to_sec = [](timeval tv) {
    return static_cast<double>(tv.tv_sec) + static_cast<double>(tv.tv_usec) * 1e-6;
  };
  return to_sec(usage.ru_utime) + to_sec(usage.ru_stime);
}

struct CpuUsageSample {
  double wall_ms{};
  double cpu_ms{};
  double utilization_percent{};  // 100% = 1 full core
};

class CpuUsageScope {
 public:
  CpuUsageScope() noexcept
      : wall_start_{std::chrono::steady_clock::now()}, cpu_start_{process_cpu_seconds()} {}

  [[nodiscard]] CpuUsageSample finish() const noexcept {
    const double wall_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_start_).count();
    const double cpu_sec = std::max(0.0, process_cpu_seconds() - cpu_start_);
    const double util = wall_sec > 0.0 ? 100.0 * cpu_sec / wall_sec : 0.0;
    return CpuUsageSample{
        .wall_ms = wall_sec * 1e3,
        .cpu_ms = cpu_sec * 1e3,
        .utilization_percent = util,
    };
  }

 private:
  std::chrono::steady_clock::time_point wall_start_;
  double cpu_start_;
};

class GpuTimer {
 public:
  GpuTimer() {
    cudaEvent_t raw_start{};
    cudaEvent_t raw_stop{};
    throw_on_error(cudaEventCreate(&raw_start));
    start_.reset(raw_start);
    throw_on_error(cudaEventCreateWithFlags(&raw_stop, cudaEventBlockingSync));
    stop_.reset(raw_stop);
  }

  void start(cudaStream_t stream) { throw_on_error(cudaEventRecord(start_.get(), stream)); }

  [[nodiscard]] double stop_ms(cudaStream_t stream) {
    throw_on_error(cudaEventRecord(stop_.get(), stream));
    throw_on_error(cudaEventSynchronize(stop_.get()));
    float ms = 0.0F;
    throw_on_error(cudaEventElapsedTime(&ms, start_.get(), stop_.get()));
    return static_cast<double>(ms);
  }

 private:
  UniqueEvent start_;
  UniqueEvent stop_;
};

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

 private:
  Extent2D extent_;
  UniqueArray array_;
  UniqueSurface surface_;
};

// CPU reference matching kernels.cu (FP32) + exact executed iteration counter
struct CpuVoxelResult {
  double wall_ms{};
  double cpu_ms{};
  double cpu_util_percent{};
  std::uint64_t total_iterations{};
};

float mandelbulb_distance_cpu(float cx, float cy, float cz, const FractalParams& fractal,
                              std::uint64_t& iter_count) noexcept {
  float zx = 0.0F;
  float zy = 0.0F;
  float zz = 0.0F;
  float dr = 1.0F;
  float r = 0.0F;

  for (std::uint32_t i = 0; i < fractal.max_iterations && r <= fractal.bailout; ++i) {
    ++iter_count;
    const float safe_r = std::fmax(r, 1e-6F);
    const float theta = std::acos(std::fmin(std::fmax(zz / safe_r, -1.0F), 1.0F)) * fractal.power;
    const float phi = std::atan2(zy, zx) * fractal.power;
    const float r_pow = std::pow(safe_r, fractal.power - 1.0F);
    dr = r_pow * fractal.power * dr + 1.0F;

    const float sin_theta = std::sin(theta);
    const float scale = r_pow * safe_r;
    zx = sin_theta * std::cos(phi) * scale + cx;
    zy = sin_theta * std::sin(phi) * scale + cy;
    zz = std::cos(theta) * scale + cz;
    r = std::sqrt(zx * zx + zy * zy + zz * zz);
  }

  if (r < 1e-6F) return 0.0F;
  return 0.5F * std::log(r) * r / dr;
}

float voxel_center(std::uint32_t index, std::uint32_t edge, float half_extent) noexcept {
  return (2.0F * (static_cast<float>(index) + 0.5F) / static_cast<float>(edge) - 1.0F) * half_extent;
}

CpuVoxelResult voxelize_cpu(const FractalParams& fractal, VoxelResolution resolution, VolumeBounds bounds,
                            unsigned int threads) {
  const std::uint32_t n = resolution.edge();
  std::vector<float> field(static_cast<std::size_t>(resolution.voxel_count()));
  std::atomic<std::uint64_t> total_iters{0};

  const CpuUsageScope usage;
  if (threads <= 1U) {
    std::uint64_t local_iters = 0;
    for (std::uint32_t z = 0; z < n; ++z) {
      const float cz = voxel_center(z, n, bounds.half_extent);
      for (std::uint32_t y = 0; y < n; ++y) {
        const float cy = voxel_center(y, n, bounds.half_extent);
        const std::size_t row = (std::size_t{z} * n + y) * n;
        for (std::uint32_t x = 0; x < n; ++x) {
          field[row + x] =
              mandelbulb_distance_cpu(voxel_center(x, n, bounds.half_extent), cy, cz, fractal, local_iters);
        }
      }
    }
    total_iters.store(local_iters, std::memory_order_relaxed);
  } else {
    const unsigned int worker_count = std::min<unsigned int>(threads, n);
    std::vector<std::jthread> workers;
    workers.reserve(worker_count);
    for (unsigned int t = 0; t < worker_count; ++t) {
      const std::uint32_t z_begin = static_cast<std::uint32_t>((std::uint64_t{n} * t) / worker_count);
      const std::uint32_t z_end = static_cast<std::uint32_t>((std::uint64_t{n} * (t + 1)) / worker_count);
      workers.emplace_back([&, z_begin, z_end] {
        std::uint64_t local_iters = 0;
        for (std::uint32_t z = z_begin; z < z_end; ++z) {
          const float cz = voxel_center(z, n, bounds.half_extent);
          for (std::uint32_t y = 0; y < n; ++y) {
            const float cy = voxel_center(y, n, bounds.half_extent);
            const std::size_t row = (std::size_t{z} * n + y) * n;
            for (std::uint32_t x = 0; x < n; ++x) {
              field[row + x] =
                  mandelbulb_distance_cpu(voxel_center(x, n, bounds.half_extent), cy, cz, fractal, local_iters);
            }
          }
        }
        total_iters.fetch_add(local_iters, std::memory_order_relaxed);
      });
    }
  }
  const CpuUsageSample sample = usage.finish();

  // Prevent dead-store elimination
  volatile float sink = field.front() + field.back();
  static_cast<void>(sink);

  return CpuVoxelResult{
      .wall_ms = sample.wall_ms,
      .cpu_ms = sample.cpu_ms,
      .cpu_util_percent = sample.utilization_percent,
      .total_iterations = total_iters.load(std::memory_order_relaxed),
  };
}

struct GpuVoxelResult {
  DistanceVolume volume;
  double gpu_ms{};
  double ms_per_chunk{};
  double host_cpu_ms{};
  double host_cpu_util_percent{};
  std::uint32_t chunks{};
};

GpuVoxelResult voxelize_gpu(const FractalParams& fractal, VoxelResolution resolution, VolumeBounds bounds,
                            std::uint32_t slabs, cudaStream_t stream) {
  auto voxelizer = Voxelizer::start(fractal, resolution, bounds);
  if (!voxelizer) {
    throw std::runtime_error{std::format("Voxelizer::start({}^3) failed: {}", resolution.edge(),
                                         describe(voxelizer.error()))};
  }

  GpuTimer gpu_timer;
  const CpuUsageScope cpu_scope;
  gpu_timer.start(stream);
  std::uint32_t chunks = 0;
  while (!voxelizer->done()) {
    if (auto step = voxelizer->advance(slabs, stream); !step) {
      throw CudaException{step.error()};
    }
    ++chunks;
  }
  const double gpu_ms = gpu_timer.stop_ms(stream);
  const CpuUsageSample host_usage = cpu_scope.finish();

  return GpuVoxelResult{
      .volume = std::move(*voxelizer).take(),
      .gpu_ms = gpu_ms,
      .ms_per_chunk = chunks > 0 ? gpu_ms / chunks : 0.0,
      .host_cpu_ms = host_usage.cpu_ms,
      .host_cpu_util_percent = host_usage.utilization_percent,
      .chunks = chunks,
  };
}

double compute_gflops(std::uint64_t voxels, double avg_iters, double elapsed_ms) noexcept {
  if (elapsed_ms <= 0.0) return 0.0;
  const double total_ops = static_cast<double>(voxels) * (avg_iters * ops_per_fractal_iter + ops_per_voxel_epilogue);
  return total_ops / (elapsed_ms * 1e6);  // ops / (ms * 1e6) == GFLOP/s
}

void print_system_info() {
  int device = 0;
  throw_on_error(cudaGetDevice(&device));
  cudaDeviceProp prop{};
  throw_on_error(cudaGetDeviceProperties(&prop, device));

  int core_clock_khz = 0;
  int mem_clock_khz = 0;
  throw_on_error(cudaDeviceGetAttribute(&core_clock_khz, cudaDevAttrClockRate, device));
  throw_on_error(cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, device));

  std::size_t free_bytes = 0;
  std::size_t total_bytes = 0;
  throw_on_error(cudaMemGetInfo(&free_bytes, &total_bytes));

  const double peak_bw_gbs =
      2.0 * static_cast<double>(mem_clock_khz) * 1e3 * (static_cast<double>(prop.memoryBusWidth) / 8.0) / 1e9;
  const double total_gib = static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0);
  const double free_gib = static_cast<double>(free_bytes) / (1024.0 * 1024.0 * 1024.0);
  const double l2_mib = static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0);

  std::println("=== System & Hardware ===");
  std::println("GPU : {} (SM {}.{}, {} SMs, {:.2f} GHz boost, L2 {:.1f} MiB)", prop.name, prop.major, prop.minor,
               prop.multiProcessorCount, static_cast<double>(core_clock_khz) * 1e-6, l2_mib);
  std::println("VRAM: {:.2f} GiB total ({:.2f} GiB free), {}-bit bus, ~{:.0f} GB/s peak bandwidth", total_gib,
               free_gib, prop.memoryBusWidth, peak_bw_gbs);
  std::println("CPU : {} hardware threads\n", std::thread::hardware_concurrency());
}

struct RenderBenchResult {
  double gpu_ms_per_frame{};
  double fps{};
  double mpixels_per_sec{};
  double host_cpu_ms_per_frame{};
  double host_cpu_util_percent{};
};

RenderBenchResult benchmark_render(const DistanceVolume& volume, Extent2D extent, const Camera& camera,
                                   const RenderSettings& settings, std::uint32_t frames, cudaStream_t stream) {
  const OffscreenImage image{extent};

  // Warmup
  if (auto warmup = render(image.target(), volume, camera, settings, stream); !warmup) {
    throw CudaException{warmup.error()};
  }
  throw_on_error(cudaStreamSynchronize(stream));

  GpuTimer gpu_timer;
  const CpuUsageScope cpu_scope;
  gpu_timer.start(stream);
  for (std::uint32_t i = 0; i < frames; ++i) {
    if (auto res = render(image.target(), volume, camera, settings, stream); !res) {
      throw CudaException{res.error()};
    }
  }
  const double total_gpu_ms = gpu_timer.stop_ms(stream);
  const CpuUsageSample host_usage = cpu_scope.finish();

  const double ms_per_frame = total_gpu_ms / static_cast<double>(frames);
  const double fps = ms_per_frame > 0.0 ? 1000.0 / ms_per_frame : 0.0;
  const double mpixels_per_sec =
      ms_per_frame > 0.0 ? (static_cast<double>(extent.pixel_count()) / 1e6) / (ms_per_frame * 1e-3) : 0.0;

  return RenderBenchResult{
      .gpu_ms_per_frame = ms_per_frame,
      .fps = fps,
      .mpixels_per_sec = mpixels_per_sec,
      .host_cpu_ms_per_frame = host_usage.cpu_ms / static_cast<double>(frames),
      .host_cpu_util_percent = host_usage.utilization_percent,
  };
}

void run_benchmarks(const BenchOptions& options) {
  print_system_info();

  UniqueStream stream;
  {
    cudaStream_t raw{};
    throw_on_error(cudaStreamCreateWithFlags(&raw, cudaStreamNonBlocking));
    stream.reset(raw);
  }

  // GPU warmup (CUDA context + JIT initialization)
  {
    static_cast<void>(voxelize_gpu(options.fractal, VoxelResolution{32}, options.bounds, 16, stream.get()));
  }

  const unsigned int hw_threads = std::max(1U, std::thread::hardware_concurrency());

  // ---------------------------------------------------------------------------
  // 1. Volume Calculation (Voxelization): GPU vs CPU (1T & MT) + GFLOP/s
  // ---------------------------------------------------------------------------
  std::println("=== 1. Volume Calculation (Voxelization): GPU vs CPU ===");
  std::println("Fractal: power={}, bailout={}, max_iterations={}, bounds=+/-{}, slabs/call={}",
               options.fractal.power, options.fractal.bailout, options.fractal.max_iterations,
               options.bounds.half_extent, options.slabs);

  if (options.markdown) {
    std::println("\n| Grid | VRAM (MiB) | GPU (ms) | ms/chunk | GPU Gvox/s | GPU GFLOP/s | Host CPU % | CPU 1T (ms) | CPU {}T (ms) | CPU {}T GFLOP/s | CPU {}T Util | Speedup (vs 1T / {}T) |",
                 hw_threads, hw_threads, hw_threads, hw_threads);
    std::println("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
  } else {
    std::println("{:>8} {:>8} {:>9} {:>9} {:>10} {:>10} {:>8} {:>10} {:>10} {:>10} {:>9} {:>15}",
                 "Grid", "VRAM MiB", "GPU ms", "ms/chunk", "GPU Gvox/s", "GPU GFLOPs", "HostCPU%",
                 "CPU1T ms", std::format("CPU{}T ms", hw_threads), "CPU GFLOPs", "CPU Util%", "Speedup 1T/MT");
    std::println("{}", std::string(126, '-'));
  }

  // Sample average fractal iterations per voxel on a 64^3 reference grid (used if resolution > cpu_max_res)
  double fallback_avg_iters = 0.0;
  {
    const CpuVoxelResult ref = voxelize_cpu(options.fractal, VoxelResolution{64}, options.bounds, hw_threads);
    fallback_avg_iters = static_cast<double>(ref.total_iterations) / static_cast<double>(VoxelResolution{64}.voxel_count());
  }

  struct VolumeBenchRecord {
    std::uint32_t edge{};
    double gpu_ms{};
    DistanceVolume volume;
  };
  std::vector<VolumeBenchRecord> built_volumes;

  for (const std::uint32_t edge : options.resolutions) {
    const VoxelResolution res{edge};
    const std::uint64_t voxels = res.voxel_count();
    const double vram_mib = static_cast<double>(voxels * sizeof(float)) / (1024.0 * 1024.0);

    GpuVoxelResult gpu = voxelize_gpu(options.fractal, res, options.bounds, options.slabs, stream.get());

    double avg_iters = fallback_avg_iters;
    std::string cpu1t_str = "-";
    std::string cpumt_str = "-";
    std::string cpu_gflops_str = "-";
    std::string cpu_util_str = "-";
    std::string speedup_str = "-";

    if (edge <= options.cpu_max_res) {
      const CpuVoxelResult cpu1t = voxelize_cpu(options.fractal, res, options.bounds, 1U);
      const CpuVoxelResult cpumt = voxelize_cpu(options.fractal, res, options.bounds, hw_threads);
      avg_iters = static_cast<double>(cpumt.total_iterations) / static_cast<double>(voxels);
      fallback_avg_iters = avg_iters;

      const double cpu_mt_gflops = compute_gflops(voxels, avg_iters, cpumt.wall_ms);
      cpu1t_str = std::format("{:.2f}", cpu1t.wall_ms);
      cpumt_str = std::format("{:.2f}", cpumt.wall_ms);
      cpu_gflops_str = std::format("{:.2f}", cpu_mt_gflops);
      cpu_util_str = std::format("{:.0f}%", cpumt.cpu_util_percent);
      speedup_str = std::format("{:.1f}x / {:.1f}x", cpu1t.wall_ms / gpu.gpu_ms, cpumt.wall_ms / gpu.gpu_ms);
    }

    const double gpu_gvox = (static_cast<double>(voxels) / 1e9) / (gpu.gpu_ms * 1e-3);
    const double gpu_gflops = compute_gflops(voxels, avg_iters, gpu.gpu_ms);

    if (options.markdown) {
      std::println("| {}^3 | {:.1f} | {:.2f} | {:.3f} | {:.2f} | {:.1f} | {:.1f}% | {} | {} | {} | {} | {} |",
                   edge, vram_mib, gpu.gpu_ms, gpu.ms_per_chunk, gpu_gvox, gpu_gflops, gpu.host_cpu_util_percent,
                   cpu1t_str, cpumt_str, cpu_gflops_str, cpu_util_str, speedup_str);
    } else {
      std::println("{:>8} {:>8.1f} {:>9.2f} {:>9.3f} {:>10.2f} {:>10.1f} {:>7.1f}% {:>10} {:>10} {:>10} {:>9} {:>15}",
                   std::format("{}^3", edge), vram_mib, gpu.gpu_ms, gpu.ms_per_chunk, gpu_gvox, gpu_gflops,
                   gpu.host_cpu_util_percent, cpu1t_str, cpumt_str, cpu_gflops_str, cpu_util_str, speedup_str);
    }

    built_volumes.push_back(VolumeBenchRecord{edge, gpu.gpu_ms, std::move(gpu.volume)});
  }
  std::println("Note: avg {:.2f} fractal iters/voxel; FLOPs = iters * 31 (23 FP32 ALU + 8 SFU) + voxels * 4.",
               fallback_avg_iters);
  std::println("      CPU Util% = (user+sys CPU time / wall time) * 100% (100% = 1 full core).\n");

  // ---------------------------------------------------------------------------
  // 2. Ray Marching Speed across Volume Sizes (fixed 1280x720)
  // ---------------------------------------------------------------------------
  const Extent2D hd{1280, 720};
  const Camera camera{};
  const RenderSettings full_settings{};

  std::println("=== 2. Ray Marching vs Volume Resolution ({}x{}, {} frames avg) ===", hd.width, hd.height,
               options.frames);
  if (options.markdown) {
    std::println("\n| Volume | GPU (ms/frame) | FPS | Mpixels/s | Host CPU (ms/frame) | Host CPU % |");
    std::println("|---:|---:|---:|---:|---:|---:|");
  } else {
    std::println("{:>8} {:>14} {:>10} {:>12} {:>19} {:>11}", "Volume", "GPU ms/frame", "FPS", "Mpixels/s",
                 "Host CPU ms/frame", "Host CPU%");
    std::println("{}", std::string(80, '-'));
  }

  for (const auto& rec : built_volumes) {
    const RenderBenchResult r =
        benchmark_render(rec.volume, hd, camera, full_settings, options.frames, stream.get());
    if (options.markdown) {
      std::println("| {}^3 | {:.3f} | {:.1f} | {:.1f} | {:.4f} | {:.1f}% |", rec.edge, r.gpu_ms_per_frame, r.fps,
                   r.mpixels_per_sec, r.host_cpu_ms_per_frame, r.host_cpu_util_percent);
    } else {
      std::println("{:>8} {:>14.3f} {:>10.1f} {:>12.1f} {:>19.4f} {:>10.1f}%", std::format("{}^3", rec.edge),
                   r.gpu_ms_per_frame, r.fps, r.mpixels_per_sec, r.host_cpu_ms_per_frame, r.host_cpu_util_percent);
    }
  }
  std::println("");

  // Pick volume for image resolution & shading benchmarks
  const VolumeBenchRecord* render_vol = nullptr;
  for (const auto& rec : built_volumes) {
    if (rec.edge == options.render_volume_res) {
      render_vol = &rec;
      break;
    }
  }
  if (render_vol == nullptr && !built_volumes.empty()) {
    render_vol = &built_volumes.back();
  }

  // ---------------------------------------------------------------------------
  // 3. Ray Marching Speed across Image Resolutions
  // ---------------------------------------------------------------------------
  if (render_vol != nullptr) {
    constexpr std::array image_sizes{
        Extent2D{640, 360},
        Extent2D{1280, 720},
        Extent2D{1920, 1080},
        Extent2D{2560, 1440},
        Extent2D{3840, 2160},
    };

    std::println("=== 3. Ray Marching vs Image Resolution (volume {}^3, {} frames avg) ===", render_vol->edge,
                 options.frames);
    if (options.markdown) {
      std::println("\n| Image | Pixels | GPU (ms/frame) | FPS | Mpixels/s | Host CPU (ms/frame) | Host CPU % |");
      std::println("|---:|---:|---:|---:|---:|---:|---:|");
    } else {
      std::println("{:>11} {:>10} {:>14} {:>10} {:>12} {:>19} {:>11}", "Image", "Pixels", "GPU ms/frame", "FPS",
                   "Mpixels/s", "Host CPU ms/frame", "Host CPU%");
      std::println("{}", std::string(93, '-'));
    }

    for (const Extent2D extent : image_sizes) {
      const RenderBenchResult r =
          benchmark_render(render_vol->volume, extent, camera, full_settings, options.frames, stream.get());
      if (options.markdown) {
        std::println("| {}x{} | {} | {:.3f} | {:.1f} | {:.1f} | {:.4f} | {:.1f}% |", extent.width, extent.height,
                     extent.pixel_count(), r.gpu_ms_per_frame, r.fps, r.mpixels_per_sec, r.host_cpu_ms_per_frame,
                     r.host_cpu_util_percent);
      } else {
        std::println("{:>11} {:>10} {:>14.3f} {:>10.1f} {:>12.1f} {:>19.4f} {:>10.1f}%",
                     std::format("{}x{}", extent.width, extent.height), extent.pixel_count(), r.gpu_ms_per_frame,
                     r.fps, r.mpixels_per_sec, r.host_cpu_ms_per_frame, r.host_cpu_util_percent);
      }
    }
    std::println("");

    // -------------------------------------------------------------------------
    // 4. Shading Cost Breakdown (1280x720)
    // -------------------------------------------------------------------------
    RenderSettings unlit{};
    unlit.lighting.enabled = false;

    RenderSettings no_shadows{};
    no_shadows.lighting.shadows = false;

    const std::array<std::pair<std::string_view, RenderSettings>, 3> modes{{
        {"March only (unlit)", unlit},
        {"March + normals + Phong", no_shadows},
        {"Full (+ soft shadows)", full_settings},
    }};

    std::println("=== 4. Ray Marching Shading Breakdown ({}x{}, volume {}^3, {} frames avg) ===", hd.width, hd.height,
                 render_vol->edge, options.frames);
    if (options.markdown) {
      std::println("\n| Mode | GPU (ms/frame) | FPS | Mpixels/s |");
      std::println("|:---|---:|---:|---:|");
    } else {
      std::println("{:<28} {:>14} {:>10} {:>12}", "Mode", "GPU ms/frame", "FPS", "Mpixels/s");
      std::println("{}", std::string(68, '-'));
    }

    for (const auto& [label, settings] : modes) {
      const RenderBenchResult r =
          benchmark_render(render_vol->volume, hd, camera, settings, options.frames, stream.get());
      if (options.markdown) {
        std::println("| {} | {:.3f} | {:.1f} | {:.1f} |", label, r.gpu_ms_per_frame, r.fps, r.mpixels_per_sec);
      } else {
        std::println("{:<28} {:>14.3f} {:>10.1f} {:>12.1f}", label, r.gpu_ms_per_frame, r.fps, r.mpixels_per_sec);
      }
    }
    std::println("");
  }

  // ---------------------------------------------------------------------------
  // 5. Disk Cache Store / Load+Upload vs Cold GPU Voxelization
  // ---------------------------------------------------------------------------
  if (!options.skip_cache) {
    const TempDir cache_dir{"mandelbulb_bench_cache"};
    const VolumeCache cache{cache_dir.path};

    std::println("=== 5. Volume Cache (Disk I/O + H2D Upload vs Cold GPU Build) ===");
    if (options.markdown) {
      std::println("\n| Volume | Size (MiB) | Cold GPU (ms) | Download+Store (ms) | Load+Upload (ms) | Load+Upload (GB/s) |");
      std::println("|---:|---:|---:|---:|---:|---:|");
    } else {
      std::println("{:>8} {:>10} {:>13} {:>19} {:>16} {:>18}", "Volume", "Size MiB", "Cold GPU ms",
                   "Download+Store ms", "Load+Upload ms", "Load+Upload GB/s");
      std::println("{}", std::string(90, '-'));
    }

    for (const auto& rec : built_volumes) {
      if (rec.edge > 256U) continue;  // Keep disk benchmark fast & clean
      const VoxelResolution res{rec.edge};
      const VolumeKey key{options.fractal, res, options.bounds};
      const double size_bytes = static_cast<double>(res.voxel_count() * sizeof(float));
      const double size_mib = size_bytes / (1024.0 * 1024.0);

      const auto store_begin = std::chrono::steady_clock::now();
      std::vector<float> voxels(static_cast<std::size_t>(res.voxel_count()));
      rec.volume.download(voxels, stream.get());
      if (auto stored = cache.store(key, voxels); !stored) {
        throw std::runtime_error{std::format("cache store failed: {}", describe(stored.error()))};
      }
      const double store_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - store_begin).count();

      const auto load_begin = std::chrono::steady_clock::now();
      auto loaded = cache.load(key);
      if (!loaded) {
        throw std::runtime_error{std::format("cache load failed: {}", describe(loaded.error()))};
      }
      auto uploaded_vol = DistanceVolume::create(res, options.bounds);
      if (!uploaded_vol) {
        throw std::runtime_error{std::string{describe(uploaded_vol.error())}};
      }
      uploaded_vol->upload(*loaded, stream.get());
      const double load_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - load_begin).count();
      const double load_gbs = load_ms > 0.0 ? (size_bytes / 1e9) / (load_ms * 1e-3) : 0.0;

      if (options.markdown) {
        std::println("| {}^3 | {:.1f} | {:.2f} | {:.2f} | {:.2f} | {:.2f} |", rec.edge, size_mib, rec.gpu_ms,
                     store_ms, load_ms, load_gbs);
      } else {
        std::println("{:>8} {:>10.1f} {:>13.2f} {:>19.2f} {:>16.2f} {:>18.2f}", std::format("{}^3", rec.edge),
                     size_mib, rec.gpu_ms, store_ms, load_ms, load_gbs);
      }
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  CLI::App app{"Benchmark Mandelbulb CUDA voxelization, CPU comparison, FLOPS, ray marching, and disk cache"};
  BenchOptions options;

  app.add_option("-r,--resolutions", options.resolutions, "Volume edge resolutions to benchmark (e.g. 64 128 256 512)")
      ->capture_default_str()
      ->check(CLI::PositiveNumber);
  app.add_option("--cpu-max-res", options.cpu_max_res, "Max volume edge resolution for full CPU 1T/MT benchmark")
      ->capture_default_str()
      ->check(CLI::PositiveNumber);
  app.add_option("--render-volume", options.render_volume_res, "Volume edge resolution for image-size & shading tests")
      ->capture_default_str()
      ->check(CLI::PositiveNumber);
  app.add_option("-f,--frames", options.frames, "Frames averaged per ray-marching benchmark")
      ->capture_default_str()
      ->check(CLI::PositiveNumber);
  app.add_option("--slabs", options.slabs, "Z-slabs per Voxelizer::advance() call")
      ->capture_default_str()
      ->check(CLI::PositiveNumber);
  app.add_option("-p,--power", options.fractal.power, "Mandelbulb power")
      ->capture_default_str()
      ->check(CLI::PositiveNumber);
  app.add_option("-b,--bailout", options.fractal.bailout, "Mandelbulb bailout radius")
      ->capture_default_str()
      ->check(CLI::PositiveNumber);
  app.add_option("-i,--iterations", options.fractal.max_iterations, "Maximum fractal iterations")
      ->capture_default_str()
      ->check(CLI::PositiveNumber);
  app.add_flag("--markdown", options.markdown, "Format tables as GitHub-flavored Markdown");
  app.add_flag("--no-cache", options.skip_cache, "Skip disk cache benchmark");

  CLI11_PARSE(app, argc, argv);

  try {
    run_benchmarks(options);
    return 0;
  } catch (const std::exception& error) {
    std::println(stderr, "error: {}", error.what());
    return 1;
  }
}
