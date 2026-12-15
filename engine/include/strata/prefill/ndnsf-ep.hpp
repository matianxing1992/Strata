#pragma once

#include "strata/core/ndnsf-ep-relay.hpp"

namespace strata::prefill {

// One contribution for each (activation row, expert) in the admitted block.
bool computeExpertBlock(const core::ExpertCache& cache, const core::ExpertSource& source,
                        const core::NdnsfEpRelay::BlockFrame& input,
                        core::NdnsfEpRelay::BlockFrame& output, void* stream,
                        std::string& error);

// Only the main role owns the original router order and combine weights.
bool dispatchExpertLayer(const core::ExpertCache& cache, const core::ExpertSource& source,
                         const int32_t* resident, int64_t layer, int64_t first, int64_t tokens,
                         const int32_t* ids, const float* mixed, float* rows,
                         int32_t* slots, void* stream, std::string& error);

}  // namespace strata::prefill
