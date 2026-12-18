#include "strata/prefill/ndnsf-ep.hpp"

#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/prefill/moe_fused_iq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <bitset>
#include <cmath>
#include <cstdio>
#include <memory>
#include <numeric>

namespace strata::prefill {
namespace {
using Relay = core::NdnsfEpRelay;
using Block = Relay::BlockFrame;
constexpr auto geometry = core::kCompiledGeometry;
constexpr size_t width = Relay::WIDTH;
constexpr size_t top = geometry.n_expert_used;

bool fail(std::string& error, const char* what) {
    error = std::string("NDNSF EP: ") + what;
    return false;
}

bool finite(const std::vector<float>& values) {
    return std::all_of(values.begin(), values.end(), [](float x) { return std::isfinite(x); });
}
}  // namespace

static bool computeBlock(const core::ExpertCache& cache, const core::ExpertSource& source,
                        const Block& input, Block& output, void* stream, std::string& error,
                        const int32_t* resident) {
    const auto& relay = Relay::settings();
    const size_t count = input.experts;
    if (geometry.n_embd != width || geometry.n_expert > 256 || top > Relay::MAX_BLOCK_EXPERTS ||
        !input.rows || input.rows > Relay::MAX_BLOCK_ROWS || !count || count > top * input.rows ||
        input.values.size() != input.rows * width || !finite(input.values))
        return fail(error, "bad prompt dimensions or activations");
    const auto prefix = input.ids[0] & ~0xffffLL;
    const auto layer = (prefix ^ Relay::PROMPT) >> 32;
    if (layer < 0 || layer >= geometry.n_layers)
        return fail(error, "invalid prompt layer");
    const auto& layout = kernels::cpu::expert_layout();
    if (!layout.native || static_cast<size_t>(layer) >= layout.fmt.size())
        return fail(error, "native prompt layout required");
    const auto& fmt = layout.fmt[layer];
    if (fmt.had_gu || fmt.had_d || !fused::native_supported(fmt.gu_type, fmt.d_type))
        return fail(error, "unsupported prompt quantization");

    // Build the same expert groups as the staged native prefill kernel. Keep the
    // input index of every row so sorting the groups never changes router order.
    std::array<std::bitset<256>, Relay::MAX_BLOCK_ROWS> seen{};
    std::array<int32_t, 257> bounds{};
    for (size_t i = 0; i < count; ++i) {
        const auto id = input.ids[i];
        const int expert = id & 255;
        const size_t row = (id >> 8) & 255;
        if ((id & ~0xffffLL) != prefix || row >= input.rows || expert >= geometry.n_expert ||
            !relay.owns(expert) || seen[row].test(expert) || seen[row].count() >= top)
            return fail(error, "invalid or misassigned prompt route");
        seen[row].set(expert);
        ++bounds[expert + 1];
    }
    for (size_t r = 0; r < input.rows; ++r)
        if (seen[r].none()) return fail(error, "unreferenced activation");
    std::partial_sum(bounds.begin(), bounds.end(), bounds.begin());
    auto cursor = bounds;
    std::vector<int32_t> tokens(count), original(count);
    for (size_t i = 0; i < count; ++i) {
        const size_t dst = cursor[input.ids[i] & 255]++;
        original[dst] = static_cast<int32_t>(i);
        tokens[dst] = (input.ids[i] >> 8) & 255;
    }
    fused::Batch batch;
    std::vector<int32_t> offsets{0};
    size_t hot = 0;
    for (int e = 0; e < geometry.n_expert; ++e) {
        if (bounds[e] == bounds[e + 1]) continue;
        // The main role lends slots to prompt scratch. Only its current host
        // residency map reflects these temporary evictions.
        const auto slot = resident ? resident[layer * geometry.n_expert + e] : cache.slot_of(layer, e);
        if (slot >= 0) hot += bounds[e + 1] - bounds[e];
        const auto* weight = slot < 0 ? source.device_alias(layer, e) : cache.device_slot(slot);
        if (!weight || batch.e1 >= fused::kMaxBatch)
            return fail(error, "unmapped prompt weights or unsupported group count");
        batch.blob[batch.e1++] = weight;
        offsets.push_back(bounds[e + 1]);
    }

    // A bounded scratch allocation on the owning device. Sizes are in bytes,
    // with a separate 256-byte aligned region for each native kernel argument.
    const auto s = static_cast<cudaStream_t>(stream);
    size_t bytes = 0;
    const auto region = [&](size_t n) {
        const auto at = bytes;
        bytes += (n + 255) & ~size_t(255);
        return at;
    };
    const auto x = region(input.values.size() * sizeof(float));
    const auto xa = region(fused::act_bytes(input.rows, width));
    const auto ha = region(fused::act_bytes(count, geometry.n_ff));
    const auto table = region(fused::group_bytes(count, batch.e1));
    const auto src = region(count * sizeof(int32_t));
    const auto groups = region(offsets.size() * sizeof(int32_t));
    const auto dm = region(count * width * sizeof(float));
    std::vector<float> grouped(count * width);
    void* allocation = nullptr;
    if (cudaMalloc(&allocation, bytes) != cudaSuccess)
        return fail(error, "prompt scratch allocation failed");
    const std::unique_ptr<void, decltype(&cudaFree)> owner(allocation, cudaFree);
    auto* base = static_cast<uint8_t*>(allocation);
    auto* rowIds = reinterpret_cast<int32_t*>(base + src);
    auto* limits = reinterpret_cast<int32_t*>(base + groups);
    if (cudaMemcpyAsync(base + x, input.values.data(), input.values.size() * sizeof(float),
                        cudaMemcpyHostToDevice, s) != cudaSuccess ||
        cudaMemcpyAsync(rowIds, tokens.data(), count * sizeof(int32_t), cudaMemcpyHostToDevice, s) != cudaSuccess ||
        cudaMemcpyAsync(limits, offsets.data(), offsets.size() * sizeof(int32_t), cudaMemcpyHostToDevice, s) != cudaSuccess)
        return fail(error, "prompt input upload failed");
    fused::quantize_act_native(reinterpret_cast<float*>(base + x), input.rows, width, base + xa, s);
    fused::group_bounds(limits, batch.e1, base + table, s);
    const fused::NativeGeom shape{fmt.gu_type, fmt.d_type, fmt.gu_row, fmt.d_row, fmt.up_off, fmt.down_off};
    fused::want_dm_f16(false);
    fused::experts_native(batch, shape, batch.e1, count, base + table, base + xa, rowIds,
                          base + ha, reinterpret_cast<float*>(base + dm), s);
    if (cudaMemcpyAsync(grouped.data(), base + dm, grouped.size() * sizeof(float),
                        cudaMemcpyDeviceToHost, s) != cudaSuccess ||
        cudaStreamSynchronize(s) != cudaSuccess || !finite(grouped))
        return fail(error, "prompt kernel or readback failed");
    if (relay.remoteRole || relay.gather)
        std::fprintf(stderr, "NDNSF_EP_PROMPT_PEER layer=%lld start=%lld rows=%zu hot=%zu cold=%zu\n",
                     (long long)layer, (long long)((prefix >> 16) & 65535), input.rows, hot, count - hot);
    output.experts = count;
    output.rows = input.rows;
    output.ids = input.ids;
    output.values.resize(grouped.size());
    for (size_t i = 0; i < count; ++i)
        std::copy_n(grouped.data() + i * width, width, output.values.data() + original[i] * width);
    return true;
}

bool computeExpertBlock(const core::ExpertCache& cache, const core::ExpertSource& source,
                        const Block& input, Block& output, void* stream, std::string& error) {
    return computeBlock(cache, source, input, output, stream, error, nullptr);
}

bool dispatchExpertLayer(const core::ExpertCache& cache, const core::ExpertSource& source,
                         const int32_t* resident, int64_t layer, int64_t first, int64_t tokens, const int32_t* ids,
                         const float* mixed, float* rows, int32_t* slots, void* stream,
                         std::string& error) {
    const auto& relay = Relay::settings();
    if (!resident || tokens <= 0 || first < 0 || first > 65535 || tokens > 65536 - first ||
        layer < 0 || layer >= geometry.n_layers || top > Relay::MAX_BLOCK_EXPERTS ||
        geometry.n_expert > 256 || geometry.n_embd != width || !rows || !slots)
        return fail(error, "unsupported prompt layer");
    const auto s = static_cast<cudaStream_t>(stream);
    size_t peerRows = 0, peerRoutes = 0, peerBlocks = 0;
    for (int64_t start = 0; start < tokens; start += Relay::MAX_BLOCK_ROWS) {
        const size_t n = std::min<int64_t>(tokens - start, Relay::MAX_BLOCK_ROWS);
        std::vector<int32_t> routes(n * top);
        std::vector<float> x(n * width);
        if (cudaMemcpyAsync(routes.data(), ids + start * top, routes.size() * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, s) != cudaSuccess ||
            cudaMemcpyAsync(x.data(), mixed + start * width, x.size() * sizeof(float),
                            cudaMemcpyDeviceToHost, s) != cudaSuccess || cudaStreamSynchronize(s) != cudaSuccess)
            return fail(error, "cannot read prompt routes");
        const auto prefix = Relay::PROMPT | (layer << 32) | ((first + start) << 16);
        Block input[2], result[2];
        std::array<int64_t, Relay::MAX_ROUTES> orderedIds;
        std::vector<size_t> destination[2];
        for (size_t r = 0; r < n; ++r) {
            bool added[2]{};
            std::bitset<256> seen;
            for (size_t k = 0; k < top; ++k) {
                const size_t index = r * top + k;
                const auto expert = routes[index];
                if (expert < 0 || expert >= geometry.n_expert || seen.test(expert))
                    return fail(error, "invalid or duplicate prompt expert");
                seen.set(expert);
                const int side = relay.owns(expert) ? 0 : 1;
                if (relay.gather) orderedIds[index] = prefix | (r << 8) | expert;
                auto& block = input[side];
                if (!added[side]) {
                    if (!relay.gather || side == 0)
                        block.values.insert(block.values.end(), x.begin() + r * width, x.begin() + (r + 1) * width);
                    ++block.rows;
                    added[side] = true;
                }
                block.ids[block.experts++] = prefix | ((block.rows - 1) << 8) | expert;
                destination[side].push_back(index);
            }
        }
        const auto& peer = input[1];
        if (!relay.gather && peer.experts && !Relay::writeBlock(relay.mainFd, peer))
            return fail(error, "prompt dispatch failed");
        if (input[0].experts && !computeBlock(cache, source, input[0], result[0], s, error, resident))
            return false;
        if (relay.gather) {
            if (!relay.exchange(orderedIds.data(), n * top, n, result[0].values, result[1].values))
                return fail(error, "prompt gather failed");
        } else if (peer.experts && (!Relay::readBlock(relay.remoteFd, result[1], peer.experts * width) ||
            result[1].rows != peer.rows || result[1].experts != peer.experts ||
            result[1].ids != peer.ids || !finite(result[1].values)))
            return fail(error, "invalid prompt return");
        peerBlocks += relay.gather || peer.experts != 0;
        peerRows += peer.rows;
        peerRoutes += peer.experts;
        std::vector<float> ordered(n * top * width);
        for (int side = 0; side < 2; ++side)
            for (size_t i = 0; i < destination[side].size(); ++i)
                std::copy_n(result[side].values.data() + i * width, width,
                            ordered.data() + destination[side][i] * width);
        std::iota(routes.begin(), routes.end(), static_cast<int32_t>(start * top));
        if (cudaMemcpyAsync(rows + start * top * width, ordered.data(), ordered.size() * sizeof(float),
                            cudaMemcpyHostToDevice, s) != cudaSuccess ||
            cudaMemcpyAsync(slots + start * top, routes.data(), routes.size() * sizeof(int32_t),
                            cudaMemcpyHostToDevice, s) != cudaSuccess || cudaStreamSynchronize(s) != cudaSuccess)
            return fail(error, "prompt result upload failed");
    }
    std::fprintf(stderr, "NDNSF_EP_PROMPT layer=%lld start=%lld tokens=%lld peerRows=%zu peerRoutes=%zu peerBlocks=%zu\n",
                 (long long)layer, (long long)first, (long long)tokens, peerRows, peerRoutes, peerBlocks);
    return true;
}

}  // namespace strata::prefill
