#pragma once

#include <array>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>
#include <sys/socket.h>

namespace strata::core {

class ExpertCache;
class ExpertSource;

struct NdnsfEpRelay
{
  static constexpr std::size_t WIDTH = 2048;
  static constexpr std::size_t MAX_BLOCK_EXPERTS = 8;
  static constexpr std::size_t FIXED_EXPERTS = 4;
  struct Activation
  {
    std::array<std::int64_t, FIXED_EXPERTS> ids;
    std::array<float, WIDTH> values;
  };
  struct Contributions
  {
    std::array<std::int64_t, FIXED_EXPERTS> ids;
    std::array<float, FIXED_EXPERTS * WIDTH> values;
  };
  static_assert(sizeof(Activation) == FIXED_EXPERTS * sizeof(std::int64_t) + WIDTH * sizeof(float));
  static_assert(sizeof(Contributions) == FIXED_EXPERTS * sizeof(std::int64_t) + FIXED_EXPERTS * WIDTH * sizeof(float));

  static const NdnsfEpRelay& settings()
  {
    static const NdnsfEpRelay value = [] {
      NdnsfEpRelay relay;
      const auto* main = std::getenv("STRATA_NDNSF_EP_MAIN_FD");
      const auto* worker = std::getenv("STRATA_NDNSF_EP_REMOTE_FD");
      const auto* layer = std::getenv("STRATA_NDNSF_EP_LAYER");
      const auto* block = std::getenv("STRATA_NDNSF_EP_BLOCK");
      const auto* partition = std::getenv("STRATA_NDNSF_EP_PARTITION");
      const auto* role = std::getenv("STRATA_NDNSF_EP_ROLE");
      const auto* peerComputes = std::getenv("STRATA_NDNSF_EP_PEER_COMPUTES");
      const auto* noAdmission = std::getenv("STRATA_NDNSF_EP_NO_ADMISSION");
      const auto* strict = std::getenv("STRATA_NDNSF_EP_TRUE_EP");
      relay.strict = strict && std::string_view(strict) == "1";
      relay.requested = relay.strict || main || worker || layer;
      relay.block = block != nullptr && block[0] == '1';
      relay.mainFd = readNumber(main);
      relay.remoteFd = readNumber(worker);
      relay.layer = readNumber(layer);
      if (partition != nullptr) {
        // "I/N": this role's share of the experts; the peer holds the rest.
        const std::string_view text(partition);
        const auto slash = text.find('/');
        if (slash != std::string_view::npos) {
          relay.partitionIndex = readNumber(std::string(text.substr(0, slash)).c_str());
          relay.partitionCount = readNumber(std::string(text.substr(slash + 1)).c_str());
        }
      }
      relay.remoteRole = role != nullptr && std::string(role) == "remote";
      relay.peerComputes = peerComputes != nullptr && peerComputes[0] == '1';
      relay.noAdmission = noAdmission != nullptr && noAdmission[0] == '1';
      return relay;
    }();
    return value;
  }

  bool valid() const
  {
    if (strict && (!block || partitionCount < 2 || partitionCount > 256 ||
                   partitionIndex < 0 || partitionIndex >= partitionCount ||
                   (partitionIndex != 0) != remoteRole ||
                   peerComputes == remoteRole || std::getenv("STRATA_NDNSF_EP_NO_HELPER")))
      return false;
    return (layer >= 0 || layer == -1) && mainFd != remoteFd && socketOk(mainFd) && socketOk(remoteFd);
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

  bool strict = false;
  bool requested = false;
  bool block = false;
  int mainFd = -1, remoteFd = -1, layer = -1;
  int partitionIndex = 0, partitionCount = 1;
  bool remoteRole = false;    ///< this process serves relayed blocks instead of dispatching
  bool peerComputes = false;  ///< the peer computes; this role waits for its contributions
  bool noAdmission = false;   ///< skip the separate admission round trip (engine-side cost probe)

  /** True when this role owns the expert in the selected striped partition. */
  bool owns(int64_t expert) const
  {
    return partitionCount <= 1 || (expert % partitionCount) == partitionIndex;
  }

  /**
   * Block framing, byte-compatible with the host relay: a 16-byte little-endian
   * header (expert count, row count) followed by the expert ids and the values.
   * A dispatch carries rowCount * WIDTH activations; a return carries
   * expertCount * rowCount * WIDTH contributions laid out [expert][row]
   * for dense blocks, or one WIDTH vector per sparse prompt route.
   */
  static constexpr std::size_t MAX_BLOCK_ROWS = 32;
  static constexpr std::size_t HEADER_BYTES = 16;

  // Sparse prompt routes use bit 62, a layer, the block start, a compact
  // activation row and the original expert ID. The dense decode IDs stay unchanged.
  static constexpr std::int64_t PROMPT = 1LL << 62;
  static constexpr std::size_t MAX_ROUTES = MAX_BLOCK_ROWS * MAX_BLOCK_EXPERTS;

  struct BlockFrame
  {
    std::size_t experts = 0;
    std::size_t rows = 0;
    std::array<std::int64_t, MAX_ROUTES> ids{};
    std::vector<float> values;
  };

  using PromptHandler = bool (*)(const ExpertCache&, const ExpertSource&, const BlockFrame&,
                                 BlockFrame&, void*, std::string&);

  static bool writeBlock(int fd, const BlockFrame& frame)
  {
    std::array<std::uint8_t, HEADER_BYTES> header{};
    const std::uint64_t counts[2] = {static_cast<std::uint64_t>(frame.experts),
                                     static_cast<std::uint64_t>(frame.rows)};
    for (std::size_t field = 0; field < 2; ++field)
      for (std::size_t index = 0; index < 8; ++index)
        header[field * 8 + index] = static_cast<std::uint8_t>(counts[field] >> (8 * index));
    if (frame.experts == 0 || frame.experts > MAX_ROUTES) return false;
    if (frame.rows == 0 || frame.rows > MAX_BLOCK_ROWS) return false;
    if (!writeAll(fd, header.data(), header.size())) return false;
    std::vector<std::uint8_t> bytes(frame.experts * 8 + frame.values.size() * 4);
    std::size_t offset = 0;
    for (std::size_t expert = 0; expert < frame.experts; ++expert) {
      const auto value = static_cast<std::uint64_t>(frame.ids[expert]);
      for (std::size_t index = 0; index < 8; ++index)
        bytes[offset + index] = static_cast<std::uint8_t>(value >> (8 * index));
      offset += 8;
    }
    for (const auto number : frame.values) {
      std::uint32_t bits = 0;
      std::memcpy(&bits, &number, sizeof(bits));
      for (std::size_t index = 0; index < 4; ++index)
        bytes[offset + index] = static_cast<std::uint8_t>(bits >> (8 * index));
      offset += 4;
    }
    return writeAll(fd, bytes.data(), bytes.size());
  }

  static bool readBlock(int fd, BlockFrame& frame, std::size_t expectedValues,
                        bool rowValues = false)
  {
    std::array<std::uint8_t, HEADER_BYTES> header{};
    if (!readAll(fd, header.data(), header.size())) return false;
    std::uint64_t counts[2] = {0, 0};
    for (std::size_t field = 0; field < 2; ++field)
      for (std::size_t index = 0; index < 8; ++index)
        counts[field] |= static_cast<std::uint64_t>(header[field * 8 + index]) << (8 * index);
    frame.experts = static_cast<std::size_t>(counts[0]);
    frame.rows = static_cast<std::size_t>(counts[1]);
    if (frame.experts == 0 || frame.experts > MAX_ROUTES) return false;
    if (frame.rows == 0 || frame.rows > MAX_BLOCK_ROWS) return false;
    if (rowValues) expectedValues = frame.rows * WIDTH;
    std::vector<std::uint8_t> bytes(frame.experts * 8 + expectedValues * 4);
    if (!readAll(fd, bytes.data(), bytes.size())) return false;
    std::size_t offset = 0;
    for (std::size_t expert = 0; expert < frame.experts; ++expert) {
      std::uint64_t value = 0;
      for (std::size_t index = 0; index < 8; ++index)
        value |= static_cast<std::uint64_t>(bytes[offset + index]) << (8 * index);
      offset += 8;
      frame.ids[expert] = static_cast<std::int64_t>(value);
    }
    frame.values.resize(expectedValues);
    for (auto& number : frame.values) {
      std::uint32_t bits = 0;
      for (std::size_t index = 0; index < 4; ++index)
        bits |= static_cast<std::uint32_t>(bytes[offset + index]) << (8 * index);
      offset += 4;
      std::memcpy(&number, &bits, sizeof(number));
    }
    return true;
  }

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
