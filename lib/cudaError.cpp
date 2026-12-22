#include "cudaError.hpp"
#include <format>

namespace mandelbulb {

std::string CudaError::describe() const {
  return std::format("{} ({}) at {}:{}", cudaGetErrorName(code),
                     cudaGetErrorString(code), location.file_name(),
                     location.line());
}

CudaException::CudaException(CudaError error)
    : std::runtime_error{error.describe()}, error_{error} {}

std::expected<void, CudaError> check(cudaError_t code,
                                     std::source_location location) noexcept {
  if (code == cudaSuccess) {
    return {};
  }
  static_cast<void>(cudaGetLastError());
  return std::unexpected{CudaError{code, location}};
}

void throw_on_error(cudaError_t code, std::source_location location) {
  if (auto result = check(code, location); !result) {
    throw CudaException{result.error()};
  }
}

}  // namespace mandelbulb
