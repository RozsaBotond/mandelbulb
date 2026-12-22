# Mandelbulb

A modern **C++23 / CUDA** library and CLI toolset for computing 3D [Mandelbulb](https://www.skytopia.com/project/fractal/2mandelbulb.html) signed-distance fields on the GPU, building volumes incrementally, caching them on disk, and ray-marching them into any writable CUDA surface.

> [!NOTE]
> The original university GPU / Vulkan Programming lab project (with the full Vulkan–CUDA interoperability viewer) is preserved on the [`main`](https://github.com/RozsaBotond/mandelbulb/tree/main) branch. This branch is the standalone C++23 / CUDA refactor.

## Background & Motivation

This project started as the **CUDA interoperability** component of a university **GPU / Vulkan Programming** lab (`vulkancudainterop`), where a Vulkan viewer shared an image and semaphores with CUDA to ray-march a 3D Mandelbulb fractal in real time.

In this repository, the fractal computation and rendering core has been refactored out of the lab framework into a standalone, window- and Vulkan-independent C++23/CUDA library. Decoupling the core from Vulkan, GLFW, and ImGui makes it possible to:
- build, unit-test, and benchmark the GPU pipeline headlessly,
- verify the CUDA distance estimator numerically against a double-precision CPU reference,
- render high-resolution PNG images directly from the command line, and
- plug the core back into any interactive Vulkan/OpenGL viewer via `FractalSession` and a non-owning `RenderTarget`.

### Example Render

![Mandelbulb render output](output/mandelbulb_2026_12_22_16_56_14.png)

---

## Project Layout

```text
mandelbulb/
├── CMakeLists.txt
├── lib/
│   ├── headers/
│   │   ├── cudaError.hpp        # CudaError (code + source_location), check() -> expected, CudaException
│   │   ├── cudaHandle.hpp       # UniqueCudaHandle<Handle, Destroy>: move-only RAII for CUDA handles
│   │   ├── geometry.hpp         # Strong value types: Vec3, VoxelResolution, VolumeBounds, Extent2D
│   │   ├── fractalParams.hpp    # FractalParams (power, bailout, max_iterations)
│   │   ├── renderSettings.hpp   # Camera, MarchSettings, LightingSettings, RenderSettings
│   │   ├── renderTarget.hpp     # Non-owning view over a writable 2D cudaSurfaceObject_t + Extent2D
│   │   ├── distanceVolume.hpp   # Owns 3D cudaArray + surface + trilinear texture, upload/download
│   │   ├── voxelizer.hpp        # Incremental Z-slab volume builder (advance(), take() &&)
│   │   ├── volumeCache.hpp      # Content-addressed VolumeKey + validated atomic disk cache
│   │   ├── renderer.hpp         # Stateless render() free function (ray march, normals, soft shadows)
│   │   ├── fractalSession.hpp   # std::variant state machine (Empty / Building / Ready / Failed)
│   │   └── deviceTypes.hpp      # C++20-compatible POD launch boundary for nvcc (mandelbulb::detail)
│   ├── kernels.cu               # CUDA kernels (mandelbulb DE, voxelizer, ray marcher, soft shadows)
│   └── *.cpp                    # Library implementations
├── tools/
│   ├── render.cpp               # CLI image renderer (CLI11 + self-contained RGBA8 PNG writer)
│   └── bench.cpp                # GPU vs. CPU benchmark (cudaEvent, GFLOP/s, CPU usage, L2 & cache)
└── tests/
    ├── check.hpp                # Lightweight C++23 assertion helper (source_location + std::println)
    ├── valueTypesTest.cpp       # Value types, RAII handle ownership, error types (CPU-only)
    ├── volumeCacheTest.cpp      # Hash sensitivity, round-trip, header/version/corruption checks (CPU-only)
    ├── voxelizerTest.cpp        # GPU DE vs. double-precision CPU reference, upload/download (GPU)
    ├── rendererTest.cpp         # Offscreen ray marching, shading toggles, degenerate camera (GPU)
    └── fractalSessionTest.cpp   # State transitions, cache recovery, OOM failure & recovery (GPU)
```

---

## Design Decisions

- **RAII & Rule of Zero (`UniqueCudaHandle`)**: Every CUDA resource (`cudaArray_t`, `cudaSurfaceObject_t`, `cudaTextureObject_t`, `cudaStream_t`, `cudaEvent_t`, external memory/semaphores) is wrapped in a single move-only template parameterized by its handle type and destroyer function. Owning classes like `DistanceVolume` follow the rule of zero; member declaration order (`array_` before `surface_` and `texture_`) guarantees views are destroyed before their backing memory.
- **Explicit Error Strategy (`std::expected` vs. Exceptions)**:
  - Expected runtime failures (GPU out-of-memory, exceeding 3D texture limits, missing/corrupted cache files) are returned as values via C++23 `std::expected` and composed monadically (`and_then`, `transform`, `transform_error`).
  - Unexpected CUDA runtime failures capture `std::source_location` (`CudaError`) and throw `CudaException`.
  - Contract/precondition violations (e.g. `VoxelResolution{0}`, mismatched `std::span` sizes, calling `Voxelizer::take()` before completion) throw `std::invalid_argument` / `std::logic_error`.
- **Incremental Z-Slab Voxelization (`Voxelizer`)**: Computing a `1024³` volume in one monolithic kernel can stall an interactive UI or trigger OS GPU watchdogs. `Voxelizer::advance(max_slabs, stream)` launches bounded chunks of Z-slices asynchronously (~4.2 ms/chunk even at `1024³`), and `take() &&` uses ref-qualification so the type system enforces single consumption once finished.
- **Impossible-States-Unrepresentable Session (`FractalSession`)**: Instead of loosely coupled boolean flags, `FractalSession` uses `std::variant<Empty, Building, Ready, Failed>`. GPU resources exist only in the states that own them (`Building` holds the `Voxelizer`, `Ready` holds the `DistanceVolume`).
- **Precomputed 3D Distance Field + Hardware Trilinear Sampling**: Ray marching samples a 3D CUDA texture (`tex3D<float>`) with `cudaFilterModeLinear` and `cudaAddressModeClamp` instead of evaluating trigonometric/power fractal iterations at every step. Voxels are evaluated at texel centers `(i + 0.5) / N` to align exactly with hardware normalized texture coordinates.
- **Validated, Atomic Disk Cache (`VolumeCache`)**: `VolumeKey` hashes a canonical little-endian `std::bit_cast` encoding of all parameters (FNV-1a). Cache files store a magic header, format version, and full key bytes verified on load, and writes are atomic (`.tmp` + `rename`) so partial files are never read.
- **Clean C++23 / CUDA C++20 Boundary**: Host code compiles as C++23 (`std::expected` in the public headers; `<format>`, `<algorithm>` ranges, and `std::unreachable` in `lib/*.cpp`; `<print>` in `tools/` and `tests/`). Only `lib/kernels.cu` and the plain POD structs in `lib/headers/deviceTypes.hpp` (`mandelbulb::detail`) are compiled by `nvcc` under C++20, keeping C++23 headers isolated from the device compiler.
- **Consistent Namespaces & Internal Linkage**: All public types and functions live in `mandelbulb` (no redundant sub-namespaces or `render::render` stuttering), kernel launch internals live in `mandelbulb::detail`, and translation-unit helpers live in anonymous `namespace {}` blocks so no `.cpp` helper symbols leak from `libmandelbulb.a`.
- **Non-Owning `RenderTarget`**: `render()` is a stateless free function taking a non-owning `{cudaSurfaceObject_t, Extent2D}` view, allowing the same kernel to target a Vulkan external-memory interop image, an offscreen PNG buffer, unit tests, or benchmarks.

---

## Building

### Prerequisites
- **Linux / POSIX** (required by `mandelbulb_bench` for `getrusage`; the `mandelbulb` library and `mandelbulb_render` use only standard C++23 + CUDA)
- **CMake** ≥ 3.25 (Ninja recommended)
- **CUDA Toolkit** 12 or 13 with an NVIDIA GPU (for GPU tests, rendering, and benchmarks)
- **C++23 compiler** (GCC ≥ 14 or Clang ≥ 18 with C++23 standard library support)
- Internet access on first configure for CMake `FetchContent` to download [CLI11](https://github.com/CLIUtils/CLI11) (used only by `tools/`, not by the `mandelbulb` library)

### Configure & Build

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

Useful CMake options:
- `-DCMAKE_CUDA_ARCHITECTURES=89` — target a specific SM architecture (defaults to `native`)
- `-DMANDELBULB_BUILD_TESTS=OFF` — disable building the test suite
- `-DMANDELBULB_BUILD_TOOLS=OFF` — disable CLI tools (`mandelbulb_render`, `mandelbulb_bench`) and skip fetching CLI11

---

## Running Tests

Run the entire test suite (CPU + GPU tests):

```bash
ctest --test-dir build --output-on-failure
```

Run only the CPU tests (useful in CI environments without a GPU):

```bash
ctest --test-dir build -LE gpu --output-on-failure
```

Test coverage:
- `valueTypesTest` *(CPU)* — geometry/settings value types, `UniqueCudaHandle` move/reset/release semantics, `CudaError` / `CudaException` / `describe()`.
- `volumeCacheTest` *(CPU)* — `VolumeKey` hash determinism & sensitivity, round-trip I/O, truncated header/payload, wrong magic, version mismatch, key mismatch, trailing bytes.
- `voxelizerTest` *(GPU)* — GPU distance field verified against a `double`-precision CPU reference (`p99 < 1e-3 * voxel`, `max < voxel`), `DistanceVolume` upload/download round-trip, device limit rejection, `take()` precondition.
- `rendererTest` *(GPU)* — offscreen CUDA surface rendering, alpha integrity, fractal vs. background contrast, lighting/shadow toggles, degenerate camera safety, `FractalSession::render()` equivalence.
- `fractalSessionTest` *(GPU)* — `Empty → Building → Ready`, cache hits, corrupted cache recovery, mid-build key changes, `slabs_per_update == 0` clamping, OOM failure and recovery.

---

## Generating a Sample Image

`mandelbulb_render` renders a Mandelbulb to an RGBA8 PNG image. By default, it writes to `output/mandelbulb_<YYYY_MM_DD_HH_MM_SS>.png`:

```bash
# Default 1280x720 render from a 256^3 volume -> output/mandelbulb_<timestamp>.png
./build/mandelbulb_render

# High-resolution 1080p render with custom fractal & camera settings
./build/mandelbulb_render \
  -W 1920 -H 1080 \
  -r 512 -p 8 -b 8 -i 14 \
  --zoom 1.15 \
  --camera-pos 3.2 1.8 3.2 \
  -o output/mandelbulb_1080p.png

# Reuse a disk cache across renders with the same fractal/volume parameters
./build/mandelbulb_render -r 512 --cache cache_dir

# List all available CLI options (fractal, camera, ray marching, lighting, output)
./build/mandelbulb_render --help
```

---

## Running Benchmarks

`mandelbulb_bench` measures GPU voxelization (via `cudaEventElapsedTime` after warmup), single- and multi-threaded CPU voxelization, effective FP32 GFLOP/s, host CPU utilization (`getrusage`), ray-marching speed across volume and image resolutions, shading breakdown, and disk cache I/O:

```bash
# Default benchmark suite (64^3 .. 512^3)
./build/mandelbulb_bench

# Include 1024^3 and output GitHub-flavored Markdown tables
./build/mandelbulb_bench --resolutions 64 128 256 512 1024 --frames 60 --markdown

# All benchmark flags
./build/mandelbulb_bench --help
```

### Sample Measurements

Measured on **NVIDIA RTX 2000 Ada Generation** (SM 8.9, 22 SMs, 2.13 GHz boost, 24 MiB L2, 16 GB VRAM, ~224 GB/s) and a **12-thread CPU**, CUDA 13.4, GCC 16.2 (`-O3`, Release build), default fractal (`power=8, bailout=8, max_iterations=12, bounds=±1.25, slabs=16`):

#### 1. Volume Calculation (Voxelization): GPU vs. CPU

| Grid | VRAM (MiB) | GPU (ms) | ms/chunk | GPU Gvox/s | GPU GFLOP/s | Host CPU % | CPU 1T (ms) | CPU 12T (ms) | CPU 12T GFLOP/s | CPU 12T Util | Speedup (vs 1T / 12T) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64³ | 1.0 | 0.12 | 0.029 | 2.25 | 308.2 | 42.7% | 75.19 | 15.09 | 2.38 | 777% | 644.1× / 129.3× |
| 128³ | 8.0 | 0.63 | 0.079 | 3.31 | 453.9 | 11.6% | 590.60 | 116.82 | 2.46 | 789% | 931.8× / 184.3× |
| 256³ | 64.0 | 4.42 | 0.276 | 3.80 | 520.8 | 2.8% | — | — | — | — | — |
| 512³ | 512.0 | 35.04 | 1.095 | 3.83 | 525.5 | 0.5% | — | — | — | — | — |
| 1024³ | 4096.0 | 271.71 | 4.246 | 3.95 | 542.2 | 0.2% | — | — | — | — | — |

*Effective FLOPs are computed from the exact measured average of 4.30 fractal iterations/voxel (`31 ops/iter = 23 FP32 ALU + 8 SFU/transcendentals`, plus `4 ops` epilogue). Voxelization is heavily SFU-bound (`acosf`, `atan2f`, `powf`, `sinf`, `cosf`, `sqrtf`), reaching ~542 GFLOP/s at 1024³ with < 0.5% host CPU overhead.*

*Cells marked `—` indicate resolutions skipped on the CPU by the default `--cpu-max-res 128` cap to keep the benchmark fast: since work scales as $O(N^3)$, a full `1024³` run has $512\times$ more voxels than `128³` (~5 min single-threaded / ~1 min on 12 threads). Pass `--cpu-max-res <N>` to run larger CPU comparisons.*

#### 2. Ray Marching vs. Volume Resolution (`1280×720`, 60 frames avg)

| Volume | GPU (ms/frame) | FPS | Mpixels/s | Host CPU (ms/frame) | Host CPU % |
|---:|---:|---:|---:|---:|---:|
| 64³ | 0.110 | 9075.9 | 8364.3 | 0.0033 | 3.0% |
| 128³ | 0.124 | 8071.9 | 7439.0 | 0.0033 | 2.6% |
| 256³ | 0.219 | 4576.6 | 4217.8 | 0.0030 | 1.4% |
| 512³ | 0.895 | 1116.7 | 1029.2 | 0.0033 | 0.4% |
| 1024³ | 2.461 | 406.4 | 374.5 | 0.0037 | 0.1% |

*Notice the L2 cache cliff: both `64³` (1 MiB) and `128³` (8 MiB) fit inside the 24 MiB L2 cache (~0.11–0.12 ms/frame). At `256³` (64 MiB) and above, ray marching spills to VRAM, while still sustaining > 400 FPS even on a 4 GiB `1024³` volume.*

#### 3. Ray Marching vs. Image Resolution (`256³` volume, 60 frames avg)

| Image | Pixels | GPU (ms/frame) | FPS | Mpixels/s | Host CPU (ms/frame) | Host CPU % |
|---:|---:|---:|---:|---:|---:|---:|
| 640×360 | 230,400 | 0.138 | 7265.2 | 1673.9 | 0.0033 | 2.4% |
| 1280×720 | 921,600 | 0.213 | 4693.9 | 4325.9 | 0.0031 | 1.4% |
| 1920×1080 | 2,073,600 | 0.326 | 3064.2 | 6353.9 | 0.0033 | 1.0% |
| 2560×1440 | 3,686,400 | 0.460 | 2176.1 | 8022.0 | 0.0031 | 0.7% |
| 3840×2160 | 8,294,400 | 0.930 | 1074.8 | 8914.5 | 0.0035 | 0.4% |

#### 4. Shading Breakdown (`1280×720`, `256³` volume) & Cache Trade-Off

| Mode | GPU (ms/frame) | FPS | Mpixels/s |
|:---|---:|---:|---:|
| March only (unlit) | 0.197 | 5081.0 | 4682.6 |
| March + normals + Phong | 0.189 | 5289.2 | 4874.5 |
| Full (+ soft shadows) | 0.229 | 4363.9 | 4021.7 |

| Volume | Size (MiB) | Cold GPU (ms) | Download+Store (ms) | Load+Upload (ms) | Load+Upload (GB/s) |
|---:|---:|---:|---:|---:|---:|
| 64³ | 1.0 | 0.12 | 1.00 | 0.37 | 2.81 |
| 128³ | 8.0 | 0.63 | 6.81 | 6.36 | 1.32 |
| 256³ | 64.0 | 4.42 | 86.76 | 63.94 | 1.05 |

*On a fast Ada GPU, recomputing a `256³` volume (4.4 ms) is faster than reading 64 MiB from disk and uploading it over PCIe (63.9 ms). Disk caching becomes beneficial on slower GPUs or with high iteration counts — which is why `VolumeCache` is optional in `FractalSession`.*
