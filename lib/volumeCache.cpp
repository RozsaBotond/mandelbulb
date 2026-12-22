#include "volumeCache.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <format>
#include <fstream>
#include <stdexcept>
#include <system_error>
#include <utility>

namespace mandelbulb {
namespace {

static_assert(std::endian::native == std::endian::little, "the voxel payload is stored little-endian");

constexpr std::array magic{'M', 'B', 'V', 'O', 'L', 'U', 'M', 'E'};
constexpr std::uint32_t format_version = 1;

constexpr std::size_t key_size = 5uz * sizeof(std::uint32_t);
constexpr std::size_t header_size = magic.size() + sizeof(std::uint32_t) + key_size;

using KeyBytes = std::array<std::byte, key_size>;
using HeaderBytes = std::array<std::byte, header_size>;

constexpr void put_u32(std::span<std::byte, sizeof(std::uint32_t)> out, std::uint32_t value) noexcept {
  for (std::size_t i = 0uz; i < sizeof(value); ++i) {
    out[i] = static_cast<std::byte>((value >> (8uz * i)) & 0xFFU);
  }
}

constexpr std::uint32_t get_u32(std::span<const std::byte, sizeof(std::uint32_t)> in) noexcept {
  std::uint32_t value = 0;
  for (std::size_t i = 0uz; i < sizeof(value); ++i) {
    value |= std::to_integer<std::uint32_t>(in[i]) << (8uz * i);
  }
  return value;
}

constexpr KeyBytes encode(const VolumeKey& key) noexcept {
  KeyBytes bytes{};
  const auto view = std::span{bytes};
  put_u32(view.subspan<0, 4>(), std::bit_cast<std::uint32_t>(key.fractal.power));
  put_u32(view.subspan<4, 4>(), std::bit_cast<std::uint32_t>(key.fractal.bailout));
  put_u32(view.subspan<8, 4>(), key.fractal.max_iterations);
  put_u32(view.subspan<12, 4>(), key.resolution.edge());
  put_u32(view.subspan<16, 4>(), std::bit_cast<std::uint32_t>(key.bounds.half_extent));
  return bytes;
}

constexpr HeaderBytes encode_header(const VolumeKey& key) noexcept {
  HeaderBytes header{};
  const auto view = std::span{header};
  for (std::size_t i = 0uz; i < magic.size(); ++i) {
    header[i] = static_cast<std::byte>(magic[i]);
  }
  put_u32(view.subspan<magic.size(), sizeof(std::uint32_t)>(), format_version);
  std::ranges::copy(encode(key), view.subspan<magic.size() + sizeof(std::uint32_t)>().begin());
  return header;
}

std::expected<void, CacheError> validate_header(const HeaderBytes& header, const VolumeKey& key) noexcept {
  const auto view = std::span{header};
  if (!std::ranges::equal(view.first<magic.size()>(), std::as_bytes(std::span{magic}))) {
    return std::unexpected{CacheError::BadHeader};
  }
  if (get_u32(view.subspan<magic.size(), sizeof(std::uint32_t)>()) != format_version) {
    return std::unexpected{CacheError::VersionMismatch};
  }
  if (header != encode_header(key)) {
    return std::unexpected{CacheError::KeyMismatch};
  }
  return {};
}

bool read_bytes(std::istream& in, std::span<std::byte> out) {
  return static_cast<bool>(in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size())));
}

void write_bytes(std::ostream& out, std::span<const std::byte> data) {
  out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
}

}  // namespace

std::uint64_t VolumeKey::hash() const noexcept {
  constexpr std::uint64_t fnv_offset = 0xcbf29ce484222325ULL;
  constexpr std::uint64_t fnv_prime = 0x100000001b3ULL;
  return std::ranges::fold_left(encode(*this), fnv_offset, [](std::uint64_t value, std::byte b) {
    return (value ^ std::to_integer<std::uint64_t>(b)) * fnv_prime;
  });
}

std::string_view describe(CacheError error) noexcept {
  switch (error) {
    case CacheError::NotFound:
      return "no cached volume for these parameters";
    case CacheError::BadHeader:
      return "cache file is not a volume file";
    case CacheError::VersionMismatch:
      return "cache file has an unsupported format version";
    case CacheError::KeyMismatch:
      return "cache file belongs to different parameters";
    case CacheError::Truncated:
      return "cache file is truncated";
    case CacheError::IoError:
      return "cache file could not be read or written";
  }
  std::unreachable();
}

VolumeCache::VolumeCache(std::filesystem::path directory) : directory_{std::move(directory)} {}

std::filesystem::path VolumeCache::path_for(const VolumeKey& key) const {
  return directory_ / std::format("volume_{:016x}.bin", key.hash());
}

std::expected<std::vector<float>, CacheError> VolumeCache::load(const VolumeKey& key) const {
  const std::filesystem::path path = path_for(key);
  std::ifstream in{path, std::ios::binary};
  if (!in) {
    std::error_code ignored;
    return std::unexpected{std::filesystem::exists(path, ignored) ? CacheError::IoError : CacheError::NotFound};
  }

  HeaderBytes header{};
  if (!read_bytes(in, header)) return std::unexpected{CacheError::Truncated};

  return validate_header(header, key).and_then([&]() -> std::expected<std::vector<float>, CacheError> {
    std::vector<float> voxels(static_cast<std::size_t>(key.resolution.voxel_count()));
    if (!read_bytes(in, std::as_writable_bytes(std::span{voxels}))) {
      return std::unexpected{CacheError::Truncated};
    }
    if (in.peek() != std::ifstream::traits_type::eof()) {
      return std::unexpected{CacheError::BadHeader};
    }
    return voxels;
  });
}

std::expected<void, CacheError> VolumeCache::store(const VolumeKey& key, std::span<const float> voxels) const {
  if (voxels.size() != key.resolution.voxel_count()) {
    throw std::invalid_argument{"VolumeCache::store: span size does not match the voxel count"};
  }

  std::error_code error;
  std::filesystem::create_directories(directory_, error);
  if (error) return std::unexpected{CacheError::IoError};

  const std::filesystem::path path = path_for(key);
  std::filesystem::path temporary = path;
  temporary += ".tmp";
  {
    std::ofstream out{temporary, std::ios::binary | std::ios::trunc};
    const HeaderBytes header = encode_header(key);
    write_bytes(out, header);
    write_bytes(out, std::as_bytes(voxels));
    if (!out.flush()) {
      std::filesystem::remove(temporary, error);
      return std::unexpected{CacheError::IoError};
    }
  }

  std::filesystem::rename(temporary, path, error);
  if (error) {
    std::filesystem::remove(temporary, error);
    return std::unexpected{CacheError::IoError};
  }
  return {};
}

}  // namespace mandelbulb
