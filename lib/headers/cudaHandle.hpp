#pragma once


#include <cuda_runtime_api.h>

#include <concepts>
#include <utility>

namespace mandelbulb {

template <typename Handle, auto Destroy>
  requires std::default_initializable<Handle> && std::equality_comparable<Handle> &&
           std::invocable<decltype(Destroy), Handle>
class UniqueCudaHandle {
 public:
  UniqueCudaHandle() noexcept = default;
  explicit UniqueCudaHandle(Handle handle) noexcept : handle_{handle} {}
  ~UniqueCudaHandle() { reset(); }

  UniqueCudaHandle(const UniqueCudaHandle&) = delete;
  UniqueCudaHandle& operator=(const UniqueCudaHandle&) = delete;

  UniqueCudaHandle(UniqueCudaHandle&& other) noexcept : handle_{other.release()} {}

  UniqueCudaHandle& operator=(UniqueCudaHandle&& other) noexcept {
    reset(other.release());
    return *this;
  }

  [[nodiscard]] Handle get() const noexcept { return handle_; }
  explicit operator bool() const noexcept { return handle_ != Handle{}; }

  [[nodiscard]] Handle release() noexcept { return std::exchange(handle_, Handle{}); }

  void reset(Handle handle = Handle{}) noexcept {
    if (Handle old = std::exchange(handle_, handle); old != Handle{}) {
      static_cast<void>(Destroy(old));
    }
  }

 private:
  Handle handle_{};
};

using UniqueArray = UniqueCudaHandle<cudaArray_t, &cudaFreeArray>;
using UniqueMipmappedArray = UniqueCudaHandle<cudaMipmappedArray_t, &cudaFreeMipmappedArray>;
using UniqueSurface = UniqueCudaHandle<cudaSurfaceObject_t, &cudaDestroySurfaceObject>;
using UniqueTexture = UniqueCudaHandle<cudaTextureObject_t, &cudaDestroyTextureObject>;
using UniqueStream = UniqueCudaHandle<cudaStream_t, &cudaStreamDestroy>;
using UniqueEvent = UniqueCudaHandle<cudaEvent_t, &cudaEventDestroy>;
using UniqueDeviceMemory = UniqueCudaHandle<void*, &cudaFree>;
using UniqueExternalMemory = UniqueCudaHandle<cudaExternalMemory_t, &cudaDestroyExternalMemory>;
using UniqueExternalSemaphore =
    UniqueCudaHandle<cudaExternalSemaphore_t, &cudaDestroyExternalSemaphore>;

}  // namespace mandelbulb
