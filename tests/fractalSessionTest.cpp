#include <filesystem>
#include <fstream>
#include <variant>

#include "check.hpp"
#include "fractalSession.hpp"

namespace {

using namespace mandelbulb;
namespace fs = std::filesystem;

struct TempDir {
  fs::path path;

  explicit TempDir(const char* name) : path{fs::temp_directory_path() / name} { fs::remove_all(path); }
  ~TempDir() {
    std::error_code ignored;
    fs::remove_all(path, ignored);
  }
};

VolumeKey small_key(float power = 8.0F) {
  return VolumeKey{FractalParams{.power = power}, VoxelResolution{32}, VolumeBounds{}};
}

void builds_then_hits_cache(const fs::path& directory) {
  FractalSession session{VolumeCache{directory}, 8};
  check::expect(std::holds_alternative<FractalSession::Empty>(session.state()), "starts Empty");
  check::expect(session.progress() == 0.0F, "Empty progress is 0");
  check::expect(session.render(RenderTarget{}, Camera{}, RenderSettings{}, nullptr).has_value(),
                "rendering without a volume is a no-op");

  session.request(small_key(), nullptr);
  check::expect(std::holds_alternative<FractalSession::Building>(session.state()), "cache miss starts Building");
  check::expect(session.key() == small_key(), "key() reflects active request");

  int updates = 0;
  while (std::holds_alternative<FractalSession::Building>(session.state())) {
    session.update(nullptr);
    ++updates;
  }
  check::expect(updates == 4, "32 slabs at 8 per update take 4 updates");
  const auto* ready = std::get_if<FractalSession::Ready>(&session.state());
  check::expect(ready != nullptr && !ready->from_cache, "built volume is Ready");
  check::expect(session.progress() == 1.0F, "progress is complete");
  check::expect(!session.last_cache_error().has_value(), "volume was stored");

  FractalSession second{VolumeCache{directory}};
  second.request(small_key(), nullptr);
  const auto* cached = std::get_if<FractalSession::Ready>(&second.state());
  check::expect(cached != nullptr && cached->from_cache, "second session loads from the cache");
}

void corrupted_cache_recovers_and_records_error(const fs::path& directory) {
  const VolumeCache cache{directory};
  const VolumeKey key = small_key(6.0F);
  fs::create_directories(directory);
  {
    std::ofstream bad{cache.path_for(key), std::ios::binary | std::ios::trunc};
    bad << "NOT_A_VALID_VOLUME_FILE_HEADER_PAYLOAD";
  }

  FractalSession session{cache, 16};
  session.request(key, nullptr);
  check::expect(std::holds_alternative<FractalSession::Building>(session.state()),
                "corrupted cache falls back to Building");
  check::expect(session.last_cache_error() == CacheError::BadHeader, "corrupted cache records BadHeader");

  while (std::holds_alternative<FractalSession::Building>(session.state())) {
    session.update(nullptr);
  }
  const auto* ready = std::get_if<FractalSession::Ready>(&session.state());
  check::expect(ready != nullptr && !ready->from_cache, "session recovers from bad cache to Ready");
}

void same_request_is_ignored_and_new_key_restarts() {
  FractalSession session{std::nullopt, 8};
  session.request(small_key(8.0F), nullptr);
  session.update(nullptr);
  const float progress = session.progress();
  session.request(small_key(8.0F), nullptr);
  check::expect(session.progress() == progress, "repeating the same request keeps the progress");

  session.request(small_key(9.0F), nullptr);
  check::expect(session.key() == small_key(9.0F), "new key updates session.key()");
  check::expect(session.progress() == 0.0F, "new key restarts progress from 0");
}

void zero_slabs_per_update_still_makes_progress() {
  FractalSession session{std::nullopt, 0};
  session.request(VolumeKey{FractalParams{}, VoxelResolution{4}, VolumeBounds{}}, nullptr);
  int steps = 0;
  while (std::holds_alternative<FractalSession::Building>(session.state()) && steps < 10) {
    session.update(nullptr);
    ++steps;
  }
  check::expect(steps == 4 && std::holds_alternative<FractalSession::Ready>(session.state()),
                "slabs_per_update=0 is clamped to 1 slab per update");
}

void out_of_memory_fails_and_can_recover() {
  FractalSession session;
  session.request(VolumeKey{FractalParams{}, VoxelResolution{4096}, VolumeBounds{}}, nullptr);
  const auto* failed = std::get_if<FractalSession::Failed>(&session.state());
  check::expect(failed != nullptr && !failed->reason.empty(), "impossible volume ends in Failed");
  check::expect(session.progress() == 0.0F, "Failed progress is 0");

  session.request(small_key(), nullptr);
  check::expect(std::holds_alternative<FractalSession::Building>(session.state()),
                "valid request after Failed transitions back to Building");
}

}  // namespace

int main() {
  const TempDir temp{"mandelbulb_session_test"};
  builds_then_hits_cache(temp.path);
  corrupted_cache_recovers_and_records_error(temp.path);
  same_request_is_ignored_and_new_key_restarts();
  zero_slabs_per_update_still_makes_progress();
  out_of_memory_fails_and_can_recover();
  return check::report("fractalSessionTest");
}
