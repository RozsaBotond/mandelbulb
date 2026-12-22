#pragma once

#include <cuda_runtime_api.h>

#include <expected>
#include <source_location>
#include <stdexcept>
#include <string>

namespace mandelbulb {

struct CudaError {
  cudaError_t code;
  std::source_location location;

  [[nodiscard]] std::string describe() const;
};

class CudaException : public std::runtime_error {
 public:
  explicit CudaException(CudaError error);

  [[nodiscard]] const CudaError& error() const noexcept { return error_; }

 private:
  CudaError error_;
};

[[nodiscard]] std::expected<void, CudaError> check(
    cudaError_t code, std::source_location location = std::source_location::current()) noexcept;

void throw_on_error(cudaError_t code,
                    std::source_location location = std::source_location::current());

}  // namespace mandelbulb

