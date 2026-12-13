#pragma once

#include <array>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>
#include <sys/socket.h>

namespace strata::core {

struct NdnsfEpRelay
{
  static constexpr std::size_t WIDTH = 2048;
  struct Activation
  {
    std::array<std::int64_t, 2> ids;
    std::array<float, WIDTH> values;
  };
  struct Contributions
  {
    std::array<std::int64_t, 2> ids;
    std::array<float, 2 * WIDTH> values;
  };
  static_assert(sizeof(Activation) == 16 + WIDTH * sizeof(float));
  static_assert(sizeof(Contributions) == 16 + 2 * WIDTH * sizeof(float));

  static const NdnsfEpRelay& settings()
  {
    static const NdnsfEpRelay value = [] {
      NdnsfEpRelay relay;
      const auto* main = std::getenv("STRATA_NDNSF_EP_MAIN_FD");
      const auto* worker = std::getenv("STRATA_NDNSF_EP_REMOTE_FD");
      const auto* layer = std::getenv("STRATA_NDNSF_EP_LAYER");
      relay.requested = main || worker || layer;
      relay.mainFd = readNumber(main);
      relay.remoteFd = readNumber(worker);
      relay.layer = readNumber(layer);
      return relay;
    }();
    return value;
  }

  bool valid() const
  {
    return layer >= 0 && mainFd != remoteFd && socketOk(mainFd) && socketOk(remoteFd);
  }

  static bool writeAll(int fd, const void* buffer, std::size_t size)
  {
    const auto* bytes = static_cast<const char*>(buffer);
    while (size != 0) {
      const auto n = ::send(fd, bytes, size, MSG_NOSIGNAL);
      if (n < 0 && errno == EINTR) continue;
      if (n <= 0) return false;
      bytes += n;
      size -= static_cast<std::size_t>(n);
    }
    return true;
  }

  static bool readAll(int fd, void* buffer, std::size_t size)
  {
    auto* bytes = static_cast<char*>(buffer);
    while (size != 0) {
      const auto n = ::recv(fd, bytes, size, 0);
      if (n < 0 && errno == EINTR) continue;
      if (n <= 0) return false;
      bytes += n;
      size -= static_cast<std::size_t>(n);
    }
    return true;
  }

  bool requested = false;
  int mainFd = -1, remoteFd = -1, layer = -1;

private:
  static int readNumber(const char* value)
  {
    if (!value) return -1;
    const std::string_view text(value);
    int result = -1;
    const auto end = text.data() + text.size();
    const auto parsed = std::from_chars(text.data(), end, result);
    return parsed.ec == std::errc{} && parsed.ptr == end && result >= 0 ? result : -1;
  }

  static bool socketOk(int fd)
  {
    int type = 0;
    socklen_t size = sizeof(type);
    return fd >= 3 && ::getsockopt(fd, SOL_SOCKET, SO_TYPE, &type, &size) == 0 &&
           type == SOCK_STREAM;
  }
};

}  // namespace strata::core
