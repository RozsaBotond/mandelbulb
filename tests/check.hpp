#pragma once

#include <cstdio>
#include <print>
#include <source_location>
#include <string_view>

namespace check {

inline int failures = 0;

inline void expect(bool condition, std::string_view what,
                   std::source_location where = std::source_location::current()) {
  if (condition) return;
  ++failures;
  std::println(stderr, "{}:{}: FAILED: {}", where.file_name(), where.line(), what);
}

template <typename Exception, typename Fn>
inline void expect_throws(Fn&& fn, std::string_view what,
                          std::source_location where = std::source_location::current()) {
  bool threw = false;
  try {
    fn();
  } catch (const Exception&) {
    threw = true;
  }
  expect(threw, what, where);
}

[[nodiscard]] inline int report(std::string_view suite) {
  std::println("{}: {}", suite, failures == 0 ? "ok" : "FAILED");
  return failures == 0 ? 0 : 1;
}

}  // namespace check
