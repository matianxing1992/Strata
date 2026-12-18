#include "strata/core/remote_experts.hpp"
#include "strata/core/ndnsf-ep-relay.hpp"
#include "strata/core/device.hpp"   // primary_device() (STRATA_PRIMARY_DEVICE)
#include "strata/core/remote_expert_opt.hpp"

#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/hadamard.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
#include "strata/kernels/window_limits.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>

namespace strata::core {
namespace {
constexpr int64_t H = strata::kernels::cpu::H;
constexpr int64_t FF = strata::kernels::cpu::FF;
constexpr int64_t CAP = strata::kernels::kWindowMaxT * 10;   // a window's rows x top-10

// Small enough to copy as one pinned buffer per layer. The kernels read the
// individual arrays through pointers into the same device allocation.
struct RemoteMeta {
    unsigned long long ptr[CAP];
    int32_t start[CAP + 1];
    int32_t dst[CAP];
    int32_t tok[CAP];
    int32_t count;
};

struct DeviceScope {
    int previous = -1;
    bool ok = false;
    cudaError_t status = cudaSuccess;
    const char* failed_step = nullptr;
    explicit DeviceScope(int device) {
        status = cudaGetDevice(&previous);
        if (status != cudaSuccess) {
            previous = -1;
            failed_step = "cudaGetDevice";
            return;
        }
        status = cudaSetDevice(device);
        if (status != cudaSuccess) {
            failed_step = "cudaSetDevice";
            return;
        }
        ok = true;
    }
    ~DeviceScope() { if (previous >= 0) cudaSetDevice(previous); }
    std::string error(int device) const {
        return std::string("CUDA") + std::to_string(device) + " experts: " +
               (failed_step ? failed_step : "device switch") +
               "(" + std::to_string(device) + ") failed: " + cudaGetErrorString(status) +
               " (CUDA error " + std::to_string((int) status) + ")";
    }
};

bool check(cudaError_t result, const char* what, std::string& err, int device) {
    if (result == cudaSuccess) return true;
    err = "CUDA" + std::to_string(device) + " experts: " + what + ": " + cudaGetErrorString(result);
    return false;
}

} // namespace

struct RemoteExperts::RelayWorkerState {
    std::mutex mu;
    std::condition_variable cv;
    std::thread thread;
    bool stop = false;
    bool has_job = false;
    bool job_done = false;
    bool job_ok = false;
    int64_t layer = -1;
    int64_t n_tok = 0;
    int64_t n = 0;
    bool reduce = false;
    std::array<int64_t, NdnsfEpRelay::MAX_BLOCK_EXPERTS> req_ids{};
    std::array<int64_t, NdnsfEpRelay::MAX_BLOCK_EXPERTS> group_ids{};
    std::size_t req_count = 0;
    struct Coverage {
        uint64_t blocks = 0;
        uint64_t hot = 0;
        uint64_t cold = 0;
        uint64_t mixed = 0;
        uint64_t cpu = 0;
        uint64_t slots = 0;
        uint64_t peer = 0;
    };
    std::vector<Coverage> coverage;
    std::vector<float> x_snapshot;
    NdnsfEpRelay::Contributions admitted{};
    bool block_result = false;
    std::size_t block_rows = 0;
    std::vector<float> block_values;
    std::string err;
};

RemoteExperts::RemoteExperts() = default;
RemoteExperts::~RemoteExperts() { close(); }

bool RemoteExperts::preflight(int device, double& free_gib, std::string& err) {
    int count = 0;
    if (!check(cudaGetDeviceCount(&count), "cudaGetDeviceCount", err, device)) return false;
    if (device < 0 || device >= count) {
        err = "CUDA" + std::to_string(device) + " experts: CUDA device is not visible";
        return false;
    }
    if (device == primary_device() && !NdnsfEpRelay::settings().requested) {
        err = "CUDA" + std::to_string(device) + " experts: the helper cannot be the primary device "
                                                 "(STRATA_PRIMARY_DEVICE)";
        return false;
    }
    // The layer waits for this GPU on the CPU pool's critical path: spin instead of sleeping, whose wake-up
    // costs more than a small expert batch takes (measured: ~0.3 ms per round trip on Windows).  Only possible
    // before the device's context exists, so first thing; STRATA_REMOTE_SPIN=0 keeps the driver's default.
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL)
    const char* spin = std::getenv("STRATA_REMOTE_SPIN");
    if (device != primary_device() && !(spin && spin[0] == '0')) cudaInitDevice(device, cudaDeviceScheduleSpin | cudaDeviceMapHost, 0);
    cudaGetLastError();
#endif
    // HIP has no cudaInitDevice equivalent; retain its default scheduling policy.
    DeviceScope scope(device);
    if (!scope.ok) { err = scope.error(device); return false; }
    size_t free_bytes = 0, total_bytes = 0;
    if (!check(cudaMemGetInfo(&free_bytes, &total_bytes), "preflight free memory", err, device)) return false;
    free_gib = (double) free_bytes / 1073741824.0;
    return true;
}

void RemoteExperts::close() {
    if (worker_) {
        {
            std::lock_guard<std::mutex> lock(worker_->mu);
            worker_->stop = true;
        }
        const auto& relay = NdnsfEpRelay::settings();
        ::shutdown(relay.mainFd, SHUT_RDWR);
        ::shutdown(relay.remoteFd, SHUT_RDWR);
        worker_->cv.notify_all();
        if (worker_->thread.joinable()) worker_->thread.join();
        if (relay.remoteRole || relay.gather) {
            for (size_t l = 0; l < worker_->coverage.size(); ++l) {
                const auto& c = worker_->coverage[l];
                std::fprintf(stderr, "NDNSF_EP_COVERAGE layer=%zu blocks=%llu hot=%llu cold=%llu mixed=%llu cpu=%llu\n",
                             l, (unsigned long long)c.blocks, (unsigned long long)c.hot,
                             (unsigned long long)c.cold, (unsigned long long)c.mixed,
                             (unsigned long long)c.cpu);
            }
        }
        if (relay.strict && !relay.remoteRole) {
            for (size_t l = 0; l < worker_->coverage.size(); ++l) {
                const auto& c = worker_->coverage[l];
                std::fprintf(stderr, "NDNSF_EP_ROUTING layer=%zu blocks=%llu slots=%llu peer=%llu\n",
                             l, (unsigned long long)c.blocks, (unsigned long long)c.slots,
                             (unsigned long long)c.peer);
            }
        }
        worker_.reset();
    }
    source_ = nullptr;
    if (device_ < 0) return;
    DeviceScope scope(device_);
    if (scope.ok) {
        if (stream_) cudaStreamSynchronize(stream_);
        if (read_stream_) cudaStreamSynchronize(read_stream_);
        cache_.close();
        if (d_x_) cudaFree(d_x_);
        if (d_out_) cudaFree(d_out_);
        if (d_q8_) cudaFree(d_q8_);
        if (d_scales_) cudaFree(d_scales_);
        if (d_xr_) cudaFree(d_xr_);
        if (d_scratch_) cudaFree(d_scratch_);
        if (d_meta_) cudaFree(d_meta_);
        if (h_x_) cudaFreeHost(h_x_);
        if (h_out_) cudaFreeHost(h_out_);
        if (h_meta_) cudaFreeHost(h_meta_);
        if (stream_) cudaStreamDestroy(stream_);
        if (read_stream_) cudaStreamDestroy(read_stream_);
    }
    device_ = -1;
    stream_ = nullptr;
    read_stream_ = nullptr;
    h_x_ = h_out_ = d_x_ = d_out_ = nullptr;
    h_meta_ = d_meta_ = nullptr;
    d_q8_ = nullptr;
    d_scales_ = nullptr;
    d_xr_ = nullptr;
    d_sx_ = d_sh_ = nullptr;
    d_scratch_ = nullptr;
    d_start_ = d_dst_ = d_tok_ = d_count_ = nullptr;
    d_ptr_ = nullptr;
    original_row_.clear();
    layers_present_.clear();
}

bool RemoteExperts::open(int device, int slots, int64_t layers, int64_t experts,
                         const std::vector<std::pair<int32_t, int32_t>>& ranked,
                         const ExpertCache& primary, ExpertSource& source,
                         std::vector<uint8_t>& claimed, std::string& err, bool auto_size,
                         NdnsfEpRelay::PromptHandler prompt) {
    close();
    source_ = &source;
    int count = 0;
    if (!check(cudaGetDeviceCount(&count), "cudaGetDeviceCount", err, device)) return false;
    if (device < 0 || device >= count || slots <= 0 || ranked.empty() ||
        layers <= 0 || experts <= 0 || claimed.size() != (size_t) layers * (size_t) experts ||
        (device == primary_device() && !NdnsfEpRelay::settings().requested)) {
        err = "CUDA" + std::to_string(device) + " experts: need the device, ranked experts and positive slot count";
        return false;
    }
    DeviceScope scope(device);
    if (!scope.ok) { err = scope.error(device); return false; }
    device_ = device;
    n_expert_ = experts;
    const auto& lay = strata::kernels::cpu::expert_layout();
    size_t free_bytes = 0, total_bytes = 0;
    if (!check(cudaMemGetInfo(&free_bytes, &total_bytes), "free memory", err, device)) { close(); return false; }
    uint64_t needed = 0;
    std::vector<std::pair<int32_t, int32_t>> selected;
    selected.reserve((size_t) std::min<int64_t>(slots, layers * experts));
    std::vector<uint8_t> picked(claimed.size(), 0);
    for (const auto& pair : ranked) {
        if (pair.first < 0 || pair.first >= layers || pair.second < 0 || pair.second >= experts) continue;
        const size_t index = (size_t) pair.first * (size_t) experts + (size_t) pair.second;
        // Relay runs keep main's complement rule (the secondary device takes what
        // the primary does not hold) and flip it only while a relay is requested,
        // which is the verified block-job selection.
        const bool resident = primary.slot_of(pair.first, pair.second) >= 0;
        const auto& relaySettings = NdnsfEpRelay::settings();
        const bool relay = relaySettings.requested;
        const bool twoRole = relay && relaySettings.partitionCount > 1;
        if ((twoRole || resident == relay) && !claimed[index] && !picked[index]) {
#if defined(STRATA_HAVE_Q4S)
            const uint64_t bytes = lay.native ? (lay.blob_bytes(pair.first, pair.second) + 255) / 256 * 256 : lay.max_blob;
#else
            const uint64_t bytes = lay.native ? (lay.blob_bytes(pair.first) + 255) / 256 * 256 : lay.max_blob;
#endif
            if (auto_size && needed + bytes + (512ull << 20) > free_bytes) break;
            selected.push_back(pair);
            needed += bytes;
            picked[index] = 1;
            if ((int) selected.size() >= slots) break;
        }
    }
    if (selected.empty()) {
        err = "CUDA" + std::to_string(device) + (auto_size ? " experts: no unclaimed expert fits with 512 MiB free"
                                                          : " experts: no unclaimed experts remain");
        close(); return false;
    }
    std::vector<int64_t> sizes;
    if (lay.native) {
        sizes.reserve(selected.size());
#if defined(STRATA_HAVE_Q4S)
        for (const auto& pair : selected) sizes.push_back((int64_t) lay.blob_bytes(pair.first, pair.second));
#else
        for (const auto& pair : selected) sizes.push_back((int64_t) lay.blob_bytes(pair.first));
#endif
    }
    // Leave room for the CUDA context, staging and later driver allocations, especially under WDDM.
    if (needed + (512ull << 20) > free_bytes) {
        err = "CUDA" + std::to_string(device) + " experts: slots leave less than 512 MiB free; reduce --expert-cache-device" + std::to_string(device);
        close(); return false;
    }
    const bool cache_ok = lay.native ? cache_.open_sized(sizes, layers, experts, err)
                                     : cache_.open((int64_t) selected.size(), layers, experts,
                                                   (int64_t) lay.max_blob, err);
    if (!cache_ok) { err = "CUDA" + std::to_string(device) + " experts: " + err; close(); return false; }
    for (const auto& pair : selected) {
        const int32_t slot = cache_.admit(pair.first, pair.second);
        const uint8_t* blob = source.blob(pair.first, pair.second);
#if defined(STRATA_HAVE_Q4S)
        if (slot < 0 || !blob || !cache_.fill_slot_blocking(slot, blob, err, (int64_t) lay.blob_bytes(pair.first, pair.second))) {
#else
        if (slot < 0 || !blob || !cache_.fill_slot_blocking(slot, blob, err, (int64_t) lay.blob_bytes(pair.first))) {
#endif
            err = "CUDA" + std::to_string(device) + " experts: " +
                  (err.empty() ? "cache fill failed" : err);
            close(); return false;
        }
    }
    const auto& first = selected.front();
    if (!cache_.verify_slot(cache_.slot_of(first.first, first.second), source.blob(first.first, first.second),
#if defined(STRATA_HAVE_Q4S)
                            err, (int64_t) lay.blob_bytes(first.first, first.second))) {
#else
                            err, (int64_t) lay.blob_bytes(first.first))) {
#endif
        err = "CUDA" + std::to_string(device) + " experts: " + err;
        close(); return false;
    }
    if (std::getenv("STRATA_NDNSF_EP_DIAG")) {
        int bad = 0;
        for (const auto& pair : selected) {
            const int32_t slot = cache_.slot_of(pair.first, pair.second);
            const bool good = cache_.verify_slot(slot, source.blob(pair.first, pair.second), err,
#if defined(STRATA_HAVE_Q4S)
                                                 (int64_t) lay.blob_bytes(pair.first, pair.second)
#else
                                                 (int64_t) lay.blob_bytes(pair.first)
#endif
            );
            if (!good) {
                std::fprintf(stderr, "NDNSF_HELPER_VERIFY_BAD layer=%d expert=%d\n",
                             (int) pair.first, (int) pair.second);
                if (++bad >= 5) break;
            }
        }
        std::fprintf(stderr, "NDNSF_HELPER_VERIFY selected=%zu bad=%d\n", selected.size(), bad);
    }

    const size_t scratch = std::max<size_t>(
        (size_t) strata::kernels::moe_hit_grouped_scratch_bytes(CAP, H, FF),
        strata::kernels::native_expert_scratch_bytes(CAP, FF));
    const size_t meta_bytes = sizeof(RemoteMeta) + (remote_opt_ ? remote_opt_->metadata_bytes() : 0);
    const bool allocated =
        check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "stream", err, device) &&
        check(cudaHostAlloc((void**) &h_x_, (size_t) CAP * H * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped), "input staging", err, device) &&
        check(cudaHostAlloc((void**) &h_out_, (size_t) CAP * H * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped), "result staging", err, device) &&
        check(cudaHostAlloc(&h_meta_, meta_bytes, cudaHostAllocPortable), "metadata staging", err, device) &&
        check(cudaMalloc((void**) &d_x_, (size_t) CAP * H * sizeof(float)), "input", err, device) &&
        check(cudaMalloc((void**) &d_out_, (size_t) CAP * H * sizeof(float)), "result", err, device) &&
        check(cudaMalloc((void**) &d_q8_, (size_t) CAP * (H / 32) * 36), "activation", err, device) &&
        check(cudaMalloc((void**) &d_scales_, (size_t) CAP * (H / 32) * sizeof(float)), "activation scales", err, device) &&
        check(cudaMalloc(&d_scratch_, scratch), "scratch", err, device) &&
        check(cudaMalloc(&d_meta_, meta_bytes), "group metadata", err, device) &&
        (!strata::kernels::cpu::hadamard_spec().any() ||
         check(cudaMalloc((void**) &d_xr_, (size_t) CAP * H * sizeof(float)), "rotated input", err, device));
    if (!allocated) { close(); return false; }
    if (!check(cudaStreamCreateWithFlags(&read_stream_, cudaStreamNonBlocking), "cache read stream", err, device)) {
        close();
        return false;
    }
    if (strata::kernels::cpu::hadamard_spec().any()) {   // APR: this device's copies of the sign vectors
        d_sx_ = strata::kernels::hadamard_device_signs(strata::kernels::cpu::hadamard_signs((int) H), (int) H);
        d_sh_ = strata::kernels::hadamard_device_signs(strata::kernels::cpu::hadamard_signs((int) FF), (int) FF);
    }
    // Zero-copy: the helper reads its input from, and writes its compact rows into, the pinned host buffers
    // directly - two copies fewer per layer, each of which is a PCIe round trip.  STRATA_REMOTE_ZEROCOPY=0 copies.
    const char* zc = std::getenv("STRATA_REMOTE_ZEROCOPY");
    zero_copy_ = !(zc && zc[0] == '0') &&
                 cudaHostGetDevicePointer((void**) &z_x_, h_x_, 0) == cudaSuccess &&
                 cudaHostGetDevicePointer((void**) &z_out_, h_out_, 0) == cudaSuccess;
    cudaGetLastError();
    auto* meta = (RemoteMeta*) d_meta_;
    d_ptr_ = meta->ptr;
    d_start_ = meta->start;
    d_dst_ = meta->dst;
    d_tok_ = meta->tok;
    d_count_ = &meta->count;
    owned_.resize(CAP);
    layers_present_.assign((size_t) layers, 0);
    group_of_.resize(CAP);
    group_id_.reserve(CAP);
    ptr_.reserve(CAP);
    start_.reserve(CAP + 1);
    dst_.reserve(CAP);
    tok_.reserve(CAP);
    original_row_.reserve(CAP);
    computed_ = 0;
    launched_layers_ = 0;
    returned_bytes_ = full_row_bytes_ = 0;
    for (const auto& pair : selected) {
        layers_present_[(size_t) pair.first] = 1;
        claimed[(size_t) pair.first * (size_t) experts + (size_t) pair.second] = 1;
    }
    if (NdnsfEpRelay::settings().requested) {
        auto worker = std::make_unique<RelayWorkerState>();
        RelayWorkerState* const w = worker.get();
        w->coverage.resize(static_cast<size_t>(layers));
        if (NdnsfEpRelay::settings().gather) {
            // The verifier hands off local rows after the GPU plan completes.
            worker_ = std::move(worker);
            return true;
        }
        w->thread = std::thread([this, w, prompt]() {
            const auto& relay = NdnsfEpRelay::settings();
            const auto& lay = strata::kernels::cpu::expert_layout();
            for (;;) {
                int64_t layer = -1;
                int64_t n_tok = 0;
                int64_t n = 0;
                bool reduce = false;
                std::array<int64_t, NdnsfEpRelay::MAX_BLOCK_EXPERTS> req_ids{};
                std::array<int64_t, NdnsfEpRelay::MAX_BLOCK_EXPERTS> group_ids{};
                std::array<int64_t, NdnsfEpRelay::MAX_BLOCK_EXPERTS> frame_ids{};
                std::size_t req_count = 0;
                std::size_t incomingExperts = 0;
                if (relay.remoteRole) {
                    // Peer role: a dispatch frame is the job.
                    NdnsfEpRelay::BlockFrame incoming;
                    if (!NdnsfEpRelay::readBlock(relay.mainFd, incoming, 0, true)) {
                        return;   // the main role closed the channel
                    }
                    if ((incoming.ids[0] & NdnsfEpRelay::PROMPT) != 0) {
                        DeviceScope device(device_);
                        std::string message;
                        NdnsfEpRelay::BlockFrame response;
                        if (!relay.strict || !relay.noAdmission || !prompt || !device.ok ||
                            !prompt(cache_, *source_, incoming, response, stream_, message) ||
                            !NdnsfEpRelay::writeBlock(relay.remoteFd, response)) {
                            std::fprintf(stderr, "NDNSF EP: prompt block failed: %s\n", message.c_str());
                            ::shutdown(relay.remoteFd, SHUT_RDWR);
                            return;
                        }
                        continue;
                    }
                    layer = static_cast<int64_t>(static_cast<std::uint64_t>(incoming.ids[0]) >> 32);
                    bool valid = (relay.layer < 0 || layer == relay.layer) &&
                        static_cast<size_t>(layer) < layers_present_.size() && H == NdnsfEpRelay::WIDTH &&
                        incoming.rows <= strata::kernels::kWindowMaxT &&
                        incoming.experts <= req_ids.size() &&
                        incoming.experts <= strata::core::kCompiledGeometry.n_expert_used &&
                        incoming.rows * incoming.experts <= CAP;
                    for (size_t i = 0; i < incoming.experts && valid; ++i) {
                        const auto id = static_cast<uint64_t>(incoming.ids[i]);
                        const auto expert = static_cast<int64_t>(id & 0xffffffffULL);
                        valid = (id >> 32) == static_cast<uint64_t>(layer) && expert < n_expert_ &&
                            relay.owns(expert) && std::find(incoming.ids.begin(), incoming.ids.begin() + i,
                                                           incoming.ids[i]) == incoming.ids.begin() + i;
                    }
                    if (!valid) {
                        std::fprintf(stderr, "NDNSF EP: invalid layer, partition or expert block\n");
                        ::shutdown(relay.remoteFd, SHUT_RDWR);
                        return;
                    }
                    n_tok = static_cast<int64_t>(incoming.rows);
                    n = n_tok * static_cast<int64_t>(incoming.experts);
                    reduce = false;
                    incomingExperts = incoming.experts;
                    req_count = incoming.experts;
                    std::copy_n(incoming.ids.begin(), incoming.experts, frame_ids.begin());
                    for (std::size_t i = 0; i < incoming.experts && i < req_ids.size(); ++i) {
                        req_ids[i] = incoming.ids[i] & 0xffffffffLL;
                        group_ids[i] = req_ids[i];
                    }
                    w->x_snapshot.assign(incoming.values.begin(), incoming.values.end());
                }
                else {
                    std::unique_lock<std::mutex> lock(w->mu);
                    w->cv.wait(lock, [&]() { return w->stop || w->has_job; });
                    if (w->stop) return;
                    layer = w->layer;
                    n_tok = w->n_tok;
                    n = w->n;
                    reduce = w->reduce;
                    req_ids = w->req_ids;
                    group_ids = w->group_ids;
                    req_count = w->req_count;
                    for (std::size_t i = 0; i < req_count && i < frame_ids.size(); ++i)
                        frame_ids[i] = req_ids[i] |
                            (static_cast<int64_t>(layer) << 32);
                }
                std::string local_err;
                bool ok = true;
                NdnsfEpRelay::Contributions admitted_out{};
                NdnsfEpRelay::Activation activation{};
                NdnsfEpRelay::Activation admitted_in{};
                NdnsfEpRelay::BlockFrame admitted_block_in{};
                size_t coldRows = 0;
                std::vector<size_t> cpu;
                if (relay.remoteRole) {
                    // An arena alias keeps cold weights in the owner's mapped RAM.
                    // The same native kernel reads hot slots and mapped weights.
                    // Only unmapped sources need the CPU arithmetic path.
                    group_id_.clear(); ptr_.clear(); start_.clear(); dst_.clear(); tok_.clear();
                    for (std::size_t e = 0; e < incomingExperts; ++e) {
                        const int32_t expert = static_cast<int32_t>(req_ids[e]);
                        const int32_t slot = cache_.slot_of(layer, expert);
                        const auto* weights = slot >= 0 ? cache_.device_slot(slot)
                                                        : source_->device_alias(layer, expert);
                        if (slot < 0) coldRows += n_tok;
                        if (!weights) {
                            cpu.push_back(e);
                            continue;
                        }
                        group_id_.push_back(expert);
                        ptr_.push_back(reinterpret_cast<unsigned long long>(weights));
                        start_.push_back(static_cast<int32_t>(dst_.size()));
                        for (int64_t row = 0; row < n_tok; ++row) {
                            dst_.push_back(static_cast<int32_t>(e * n_tok + row));
                            tok_.push_back(static_cast<int32_t>(row));
                        }
                    }
                    if (!group_id_.empty()) {
                        start_.push_back(static_cast<int32_t>(dst_.size()));
                        groups_ = static_cast<int32_t>(group_id_.size());
                        auto* meta = static_cast<RemoteMeta*>(h_meta_);
                        std::memcpy(meta->ptr, ptr_.data(), ptr_.size() * sizeof(ptr_[0]));
                        std::memcpy(meta->start, start_.data(), start_.size() * sizeof(start_[0]));
                        std::memcpy(meta->dst, dst_.data(), dst_.size() * sizeof(dst_[0]));
                        std::memcpy(meta->tok, tok_.data(), tok_.size() * sizeof(tok_[0]));
                        meta->count = groups_;
                    }
                }
                if (relay.remoteRole) {
                    // Peer role: admit the dispatch the main role just sent.  The admission frame is a
                    // separate round trip; STRATA_NDNSF_EP_NO_ADMISSION removes it (the dispatch itself
                    // already carries the activation), so both roles must skip it together.
                    if (!relay.noAdmission) {
                        NdnsfEpRelay::BlockFrame admitted_frame;
                        admitted_frame.experts = req_count;
                        admitted_frame.rows = static_cast<std::size_t>(n_tok);
                        std::copy_n(frame_ids.begin(), req_count, admitted_frame.ids.begin());
                        admitted_frame.values = w->x_snapshot;
                        if (!NdnsfEpRelay::writeBlock(relay.remoteFd, admitted_frame)) {
                            local_err = "NDNSF EP: peer admission delivery failed";
                            ok = false;
                        }
                    }

                } else if (relay.block) {
                    NdnsfEpRelay::BlockFrame request;
                    request.experts = req_count;
                    request.rows = static_cast<std::size_t>(n_tok);
                    std::copy_n(frame_ids.begin(), req_count, request.ids.begin());
                    request.values = w->x_snapshot;
                    if (!NdnsfEpRelay::writeBlock(relay.mainFd, request) ||
                        (!relay.noAdmission &&
                         (!NdnsfEpRelay::readBlock(relay.remoteFd, admitted_block_in,
                                                   static_cast<std::size_t>(n_tok) *
                                                       NdnsfEpRelay::WIDTH) ||
                          admitted_block_in.experts != request.experts ||
                          admitted_block_in.rows != request.rows ||
                          admitted_block_in.ids != request.ids ||
                          std::memcmp(admitted_block_in.values.data(), request.values.data(),
                                      request.values.size() * sizeof(float)) != 0))) {
                        local_err = "NDNSF EP: block activation delivery failed";
                        ok = false;
                    }
                } else {
                    std::copy_n(req_ids.begin(), activation.ids.size(), activation.ids.begin());
                    std::memcpy(activation.values.data(), w->x_snapshot.data(), sizeof(activation.values));
                    if (!NdnsfEpRelay::writeAll(relay.mainFd, &activation, sizeof(activation)) ||
                        !NdnsfEpRelay::readAll(relay.remoteFd, &admitted_in, sizeof(admitted_in)) ||
                        admitted_in.ids != activation.ids ||
                        std::memcmp(admitted_in.values.data(), w->x_snapshot.data(), sizeof(admitted_in.values)) != 0) {
                        local_err = "NDNSF EP: activation delivery failed";
                        ok = false;
                    }
                }
                if (ok && relay.peerComputes) {
                    // The peer role computes these experts; wait for its frame.
                    NdnsfEpRelay::BlockFrame peer;
                    const std::size_t expected =
                        req_count * static_cast<std::size_t>(n_tok) * NdnsfEpRelay::WIDTH;
                    decltype(peer.ids) expected_peer_ids{};
                    for (std::size_t i = 0; i < req_count && i < expected_peer_ids.size(); ++i)
                        expected_peer_ids[i] = group_ids[i] |
                            (static_cast<int64_t>(layer) << 32);
                    if (!NdnsfEpRelay::readBlock(relay.remoteFd, peer, expected) ||
                        peer.experts != req_count ||
                        peer.rows != static_cast<std::size_t>(n_tok) || peer.ids != expected_peer_ids) {
                        local_err = "NDNSF EP: peer contribution frame invalid";
                        ok = false;
                    } else {
                        w->block_result = true;
                        w->block_rows = peer.rows;
                        w->block_values = peer.values;
                    }
                } else if (ok) {
                    std::memcpy(h_x_, w->x_snapshot.data(), w->x_snapshot.size() * sizeof(float));
                    const bool run_gpu = !relay.remoteRole || !group_id_.empty();
                    const size_t output_rows = reduce ? n_tok : relay.remoteRole ? n : dst_.size();
                    const size_t compact_bytes = output_rows * H * sizeof(float);
                    if (run_gpu) {
                        DeviceScope scope(device_);
                        if (!scope.ok) {
                            local_err = scope.error(device_);
                            ok = false;
                        }
                        else {
                            const cudaStream_t s = stream_;
                            const bool staged =
                                (zero_copy_ || check(cudaMemcpyAsync(d_x_, h_x_, (size_t) n_tok * H * sizeof(float), cudaMemcpyHostToDevice, s), "copy input", local_err, device_)) &&
                                check(cudaMemcpyAsync(d_meta_, h_meta_, sizeof(RemoteMeta) + (reduce ? remote_opt_->metadata_bytes() : 0),
                                                      cudaMemcpyHostToDevice, s), "copy group metadata", local_err, device_);
                            if (!staged) {
                                ok = false;
                            }
                            else {
                                if (lay.native) {
                                    const auto& fmt = lay.fmt[(size_t) layer];
                                    const float* xe = zero_copy_ ? z_x_ : d_x_;
                                    if (fmt.had_gu) {
                                        strata::kernels::hadamard_rows(xe, d_xr_, n_tok, H, fmt.had_block, d_sx_, s);
                                        xe = d_xr_;
                                        strata::kernels::quantize_q8_1_rows(xe, n_tok, H, d_q8_, s);
                                    } else {
                                        strata::kernels::native_quantize_q8_1(xe, d_q8_, (int) H, (int) n_tok, s);
                                    }
                                    if (const char* const q8Dir = std::getenv("NDNSF_MOE_DUMP_HELPER_Q8")) {
                                        static int helperQ8Seq = 0;
                                        const int seq = helperQ8Seq++;
                                        const size_t q8Bytes = (size_t) n_tok * (size_t) (H / 32) * 36;
                                        std::vector<uint8_t> q8Host(q8Bytes);
                                        if (cudaMemcpy(q8Host.data(), d_q8_, q8Bytes, cudaMemcpyDeviceToHost) == cudaSuccess) {
                                            const std::string q8Path = std::string(q8Dir) + "/helperq8_l" +
                                                std::to_string(layer) + "_" + std::to_string(seq) + ".bin";
                                            if (FILE* const qf = std::fopen(q8Path.c_str(), "wb")) {
                                                std::fwrite(q8Host.data(), 1, q8Host.size(), qf);
                                                std::fclose(qf);
                                            }
                                        }
                                    }
                                    auto L = strata::kernels::native_expert_layout(fmt.gu_type, fmt.d_type, fmt.n_embd, fmt.n_ff);
                                    if (fmt.had_d) { L.had_block = fmt.had_block; L.d_signs = d_sh_; }
                                    const int64_t kernel_cap = relay.remoteRole
                                        ? n_tok * strata::core::kCompiledGeometry.n_expert_used : n;
                                    strata::kernels::native_expert_grouped(L, d_ptr_, d_start_, d_count_, d_dst_, d_tok_,
                                                                           kernel_cap, kernel_cap, d_q8_, d_scratch_, zero_copy_ && !reduce ? z_out_ : d_out_, s, 4);
                                } else {
                                    strata::kernels::quantize_q8_0_scaled(zero_copy_ ? z_x_ : d_x_, d_q8_, d_scales_, n_tok * H, s);
                                    const int64_t kernel_cap = relay.remoteRole
                                        ? n_tok * strata::core::kCompiledGeometry.n_expert_used : n;
                                    strata::kernels::moe_grouped_s2_window(d_ptr_, d_start_, d_count_, d_dst_, d_tok_,
                                                                           kernel_cap, kernel_cap, d_q8_, d_scales_, d_scratch_, zero_copy_ && !reduce ? z_out_ : d_out_, s,
                                                                           (int) n_tok);
                                }
                                if (reduce) {
                                    if (!remote_opt_->reduce(*this, (RemoteMeta*) d_meta_ + 1, local_err)) ok = false;
                                } else if (!zero_copy_ && !check(cudaMemcpyAsync(h_out_, d_out_, (size_t) compact_bytes, cudaMemcpyDeviceToHost, s),
                                           "copy results", local_err, device_)) {
                                    ok = false;
                                }
                                if (ok && !check(cudaStreamSynchronize(s), "finish", local_err, device_))
                                    ok = false;
                            }
                        }
                    }
                    // GPU writes its routed positions first. Fill only unmapped positions on CPU.
                    if (ok && !cpu.empty() && !lay.native) {
                        local_err = "NDNSF EP: cold tier requires native experts";
                        ok = false;
                    }
                    if (ok && !cpu.empty()) {
                        const auto& nf = lay.fmt[static_cast<size_t>(layer)];
                        std::vector<std::uint8_t> act(strata::kernels::cpu::kNativeActBytes);
                        std::vector<std::uint8_t> hq(strata::kernels::cpu::kNativeHBytes);
                        std::vector<float> ff(FF), out(H);
                        for (const size_t e : cpu) {
                            if (!ok) break;
                            const std::uint8_t* blob = source_ ? source_->blob(layer, req_ids[e]) : nullptr;
                            if (!blob) { local_err = "NDNSF EP: cold expert source missing"; ok = false; break; }
                            for (int64_t row = 0; row < n_tok && ok; ++row) {
                                strata::kernels::cpu::native_quant_act(nf, h_x_ + row * H, act.data());
                                const void* ap = act.data(); float* fp = ff.data();
                                strata::kernels::cpu::native_gu_rows(nf, blob, &ap, 1, &fp, 0, (int) FF);
                                strata::kernels::cpu::native_quant_h(nf, ff.data(), hq.data());
                                const void* hp = hq.data(); float* op = out.data();
                                strata::kernels::cpu::native_down_rows(nf, blob, &hp, 1, &op, 0, (int) H);
                                std::memcpy(h_out_ + (e * (std::size_t) n_tok + (std::size_t) row) * H,
                                            out.data(), (std::size_t) H * sizeof(float));
                            }
                        }
                    }
                    if (ok) {
                        ++launched_layers_;
                        returned_bytes_ += compact_bytes;
                        full_row_bytes_ += (uint64_t) n * H * sizeof(float);
                        if (!reduce && relay.block) {
                            NdnsfEpRelay::BlockFrame result;
                            result.experts = req_count;
                            result.rows = static_cast<std::size_t>(n_tok);
                            const auto& ids = relay.remoteRole ? frame_ids : group_ids;
                            std::copy_n(ids.begin(), req_count, result.ids.begin());
                            result.values.assign(
                                h_out_, h_out_ + req_count *
                                    static_cast<std::size_t>(n_tok) *
                                    NdnsfEpRelay::WIDTH);
                            if (!NdnsfEpRelay::writeBlock(relay.remoteFd, result)) {
                                local_err = "NDNSF EP: contribution delivery failed";
                                ok = false;
                            } else if (!relay.remoteRole) {
                                NdnsfEpRelay::BlockFrame response;
                                if (!NdnsfEpRelay::readBlock(relay.mainFd, response, result.values.size()) ||
                                    response.experts != result.experts || response.rows != result.rows ||
                                    response.ids != result.ids || response.values != result.values) {
                                    local_err = "NDNSF EP: contribution mismatch";
                                    ok = false;
                                } else {
                                    w->block_result = true;
                                    w->block_rows = response.rows;
                                    w->block_values = std::move(response.values);
                                }
                            }
                        } else if (!reduce) {
                            NdnsfEpRelay::Contributions computed{};
                            std::copy_n(group_ids.begin(), computed.ids.size(), computed.ids.begin());
                            std::memcpy(computed.values.data(), h_out_, compact_bytes);
                            if (!NdnsfEpRelay::writeAll(relay.remoteFd, &computed, sizeof(computed)) ||
                                !NdnsfEpRelay::readAll(relay.mainFd, &admitted_out, sizeof(admitted_out)) ||
                                admitted_out.ids != computed.ids ||
                                std::memcmp(admitted_out.values.data(), computed.values.data(), compact_bytes) != 0) {
                                local_err = "NDNSF EP: contribution delivery failed";
                                ok = false;
                            }
                        }
                    }
                }
                if (relay.remoteRole) {
                    if (!ok) {
                        std::fprintf(stderr, "%s\n", local_err.c_str());
                        ::shutdown(relay.remoteFd, SHUT_RDWR);
                        return;
                    }
                    auto& c = w->coverage[static_cast<size_t>(layer)];
                    ++c.blocks;
                    c.hot += n - coldRows;
                    c.cold += coldRows;
                    c.cpu += cpu.size() * n_tok;
                    if (coldRows > 0 && coldRows < static_cast<size_t>(n)) ++c.mixed;
                    continue;
                }
                {
                    std::lock_guard<std::mutex> lock(w->mu);
                    w->has_job = false;
                    w->job_ok = ok;
                    w->err = std::move(local_err);
                    w->admitted = admitted_out;
                    if (!relay.block) { w->block_result = false; w->block_values.clear(); }
                    w->job_done = true;
                }
                w->cv.notify_one();
            }
        });
        worker_ = std::move(worker);
    }
    return true;
}

bool RemoteExperts::begin(int64_t layer, const float* x, const int32_t* ids, int64_t n_tok,
                          int64_t k, const int32_t* kind, const int32_t* primary_res,
                          std::string& err) {
    if (std::getenv("NDNSF_MOE_FULL_SYNC")) {
        const cudaError_t syncError = cudaDeviceSynchronize();
        if (syncError != cudaSuccess) {
            err = std::string("full sync begin: ") + cudaGetErrorString(syncError);
            return false;
        }
    }

    // cumulative host time in here (staging and launches), reported per request by the driver
    struct Timer { double& acc; std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
        ~Timer() { acc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); } } timer{ms_begin_};
    oracle_n_tok_ = n_tok;
    oracle_layer_ = layer;
    const int64_t n = n_tok * k;
    if (n <= 0 || n > CAP || n_tok > strata::kernels::kWindowMaxT || k != (int) strata::core::kCompiledGeometry.n_expert_used || layer < 0 ||
        (size_t) layer >= layers_present_.size() || device_ < 0) {
        err = "CUDA" + std::to_string(device_) + " experts: invalid layer, routing width or window size";
        return false;
    }
    if (NdnsfEpRelay::settings().remoteRole) {
        err = "NDNSF EP: expert-only role cannot plan local generation";
        return false;
    }
    if (std::getenv("STRATA_NDNSF_EP_NO_HELPER")) return true;
    std::fill(owned_.begin(), owned_.begin() + n, 0);
    group_id_.clear(); ptr_.clear(); start_.clear(); dst_.clear(); tok_.clear(); original_row_.clear();
    const auto& relay = NdnsfEpRelay::settings();
    const bool trueEpDispatcher = relay.requested && relay.strict && !relay.remoteRole;
    if ((!trueEpDispatcher && !layers_present_[(size_t) layer]) ||
        (relay.requested && ((relay.layer >= 0 && layer != relay.layer) ||
                             (!relay.block && n_tok != 1)))) return true;
    std::size_t selected = 0;
    std::fill(group_of_.begin(), group_of_.begin() + n, -1);
    std::vector<int32_t> relay_rows;
    relay_dst_.clear();
    if (relay.requested) {
        std::array<int32_t, NdnsfEpRelay::MAX_BLOCK_EXPERTS> chosen{};
        std::size_t chosenCount = 0;
        for (int64_t i = 0; i < n && chosenCount < NdnsfEpRelay::MAX_BLOCK_EXPERTS; ++i) {
            const int32_t e = ids[i];
            if ((kind && kind[i] != -1) || e < 0 || e >= n_expert_) continue;
            const bool resident = primary_res &&
                primary_res[(size_t) layer * (size_t) n_expert_ + (size_t) e] >= 0;
            // In strict mode residency never changes ownership.
            if (relay.partitionCount <= 1 && resident != relay.requested) continue;
            if (trueEpDispatcher ? relay.owns(e) : cache_.slot_of(layer, e) < 0) continue;
            bool seen = false;
            for (std::size_t c = 0; c < chosenCount; ++c) if (chosen[c] == e) seen = true;
            if (seen) continue;
            chosen[chosenCount++] = e;
        }
        if (std::getenv("STRATA_NDNSF_EP_DIAG"))
            std::fprintf(stderr, "NDNSF_HELPER_EP layer=%lld n_tok=%lld peer=%d role=%d pidx=%d pcount=%d chosenCount=%zu chosen=%d,%d res0=%d res1=%d\n",
                         (long long) layer, (long long) n_tok, (int) relay.peerComputes,
                         (int) relay.remoteRole, (int) relay.partitionIndex, (int) relay.partitionCount,
                         chosenCount, (int) chosen[0], (int) chosen[1],
                         chosenCount > 0 && primary_res ? (int) primary_res[(size_t) layer * (size_t) n_expert_ + (size_t) chosen[0]] : -99,
                         chosenCount > 1 && primary_res ? (int) primary_res[(size_t) layer * (size_t) n_expert_ + (size_t) chosen[1]] : -99);
        if (trueEpDispatcher) {
            if (!worker_) {
                err = "NDNSF EP: dispatcher is not running";
                return false;
            }
            auto& coverage = worker_->coverage[static_cast<size_t>(layer)];
            coverage.slots += n;
            for (int64_t i = 0; i < n; ++i) {
                if (ids[i] < 0 || ids[i] >= n_expert_ || H != NdnsfEpRelay::WIDTH ||
                    (!relay.owns(ids[i]) && std::find(chosen.begin(), chosen.begin() + chosenCount,
                                                     ids[i]) == chosen.begin() + chosenCount)) {
                    err = "NDNSF EP: missing or invalid peer-owned expert";
                    return false;
                }
                if (!relay.owns(ids[i])) ++coverage.peer;
            }
            if (relay.gather) {
                if (n_tok != 1 || !primary_res || !kind) {
                    err = "NDNSF EP: gather requires a single-token host plan";
                    return false;
                }
                ++coverage.blocks;
                bool hot = false, cold = false;
                for (int64_t i = 0; i < n; ++i) {
                    if (!relay.owns(ids[i])) {
                        owned_[i] = 1;
                        continue;
                    }
                    if (kind[i] == 0) {
                        ++coverage.hot;
                        hot = true;
                    } else {
                        ++coverage.cold;
                        cold = true;
                        if (kind[i] == -1) ++coverage.cpu;
                    }
                }
                coverage.mixed += hot && cold;
                return true;
            }
            if (chosenCount) ++coverage.blocks;
        }
        if (chosenCount == 0 || H != NdnsfEpRelay::WIDTH) return true;
        for (int64_t i = 0; i < n; ++i) {
            const int32_t e = ids[i];
            if ((kind && kind[i] != -1) || e < 0 || e >= n_expert_) continue;
            int32_t group = -1;
            for (std::size_t c = 0; c < chosenCount; ++c) if (chosen[c] == e) group = (int32_t) c;
            if (group < 0) continue;
            owned_[(size_t) i] = 1;
            group_of_[(size_t) i] = group;
            ++selected;
            ++computed_;
        }
        if (selected == 0) return true;
        for (std::size_t c = 0; c < chosenCount; ++c) {
            group_id_.push_back(chosen[c]);
            const int32_t slot = cache_.slot_of(layer, chosen[c]);
            ptr_.push_back(slot >= 0
                ? (unsigned long long) cache_.device_slot(slot) : 0ULL);
        }
        for (int64_t i = 0; i < n; ++i) {
            if (!owned_[(size_t) i]) continue;
            const int32_t tok = (int32_t) (i / k);
            if (std::find(relay_rows.begin(), relay_rows.end(), tok) == relay_rows.end())
                relay_rows.push_back(tok);
        }
        std::sort(relay_rows.begin(), relay_rows.end());
        for (size_t g = 0; g < group_id_.size(); ++g) {
            start_.push_back((int32_t) dst_.size());
            for (size_t r = 0; r < relay_rows.size(); ++r) {
                dst_.push_back((int32_t) dst_.size());
                tok_.push_back((int32_t) r);
            }
        }
        start_.push_back((int32_t) dst_.size());
        for (int64_t i = 0; i < n; ++i) {
            if (!owned_[(size_t) i]) continue;
            const int32_t tok = (int32_t) (i / k);
            const auto r = (int32_t) (std::find(relay_rows.begin(), relay_rows.end(), tok) -
                                      relay_rows.begin());
            original_row_.push_back((int32_t) i);
            relay_dst_.push_back((int32_t) (group_of_[(size_t) i] * (int32_t) relay_rows.size() + r));
        }
    } else {
    for (int64_t i = 0; i < n; ++i) {
        const int32_t e = ids[i];
        if ((kind && kind[i] != -1) || e < 0 || e >= n_expert_) continue;
        const bool resident = primary_res &&
            primary_res[(size_t) layer * (size_t) n_expert_ + (size_t) e] >= 0;
        if (resident != relay.requested) continue;
        const int32_t slot = cache_.slot_of(layer, e);
        if (slot < 0) continue;
        if (relay.requested && selected == 2) break;
        owned_[(size_t) i] = 1;
        ++selected;
        int32_t group = -1;
        for (size_t g = 0; g < group_id_.size(); ++g)
            if (group_id_[g] == e) { group = (int32_t) g; break; }
        if (group < 0) {
            group = (int32_t) group_id_.size();
            group_id_.push_back(e);
            ptr_.push_back((unsigned long long) cache_.device_slot(slot));
        }
        group_of_[(size_t) i] = group;
        ++computed_;
    }
    if (group_id_.empty()) return true;
    if (relay.requested && selected != 2) {
        std::fill(owned_.begin(), owned_.begin() + n, 0);
        group_id_.clear();
        computed_ -= selected;
        return true;
    }
    for (size_t g = 0; g < group_id_.size(); ++g) {
        start_.push_back((int32_t) dst_.size());
        for (int64_t i = 0; i < n; ++i) if (group_of_[(size_t) i] == (int32_t) g) {
            // The grouped kernels read the activation from `tok`, so their
            // output row can instead be packed densely for the USB4 return.
            original_row_.push_back((int32_t) i);
            dst_.push_back((int32_t) dst_.size());
            tok_.push_back((int32_t) (i / k));
        }
    }
    start_.push_back((int32_t) dst_.size());
    }
    // Private pinned buffers survive until this GPU has consumed them. The CPU
    // pool can write other output rows without a cross-device race.
    auto* meta = (RemoteMeta*) h_meta_;
    std::memcpy(meta->ptr, ptr_.data(), ptr_.size() * sizeof(ptr_[0]));
    std::memcpy(meta->start, start_.data(), start_.size() * sizeof(start_[0]));
    std::memcpy(meta->dst, dst_.data(), dst_.size() * sizeof(dst_[0]));
    std::memcpy(meta->tok, tok_.data(), tok_.size() * sizeof(tok_[0]));
    meta->count = (int32_t) group_id_.size();
    const bool reduce = remote_opt_ && remote_opt_->active();
    if (reduce) remote_opt_->prepare(*this, meta + 1);
    groups_ = (int32_t) group_id_.size();
    if (relay.requested) {
        if (H != NdnsfEpRelay::WIDTH || group_id_.empty() || group_id_.size() > (relay.block ? NdnsfEpRelay::MAX_BLOCK_EXPERTS : NdnsfEpRelay::FIXED_EXPERTS) ||
            relay_rows.empty() || relay_rows.size() * group_id_.size() > CAP ||
            original_row_.size() != relay_dst_.size()) {
            err = "NDNSF EP: unsupported activation geometry";
            return false;
        }
        RelayWorkerState* const w = worker_.get();
        if (!w) {
            err = "NDNSF EP: relay worker is not running";
            return false;
        }
        {
            std::lock_guard<std::mutex> lock(w->mu);
            if (w->has_job) {
                err = "NDNSF EP: previous relay job is still active";
                return false;
            }
            w->layer = layer;
            w->n_tok = (int64_t) relay_rows.size();
            w->n = n;
            w->reduce = reduce;
            w->req_ids = {};
            w->group_ids = {};
            w->req_count = group_id_.size();
            for (std::size_t i = 0; i < group_id_.size() && i < w->req_ids.size(); ++i) {
                w->req_ids[i] = group_id_[i];
                w->group_ids[i] = group_id_[i];
            }
            w->x_snapshot.resize(relay_rows.size() * NdnsfEpRelay::WIDTH);
            for (size_t r = 0; r < relay_rows.size(); ++r)
                std::memcpy(w->x_snapshot.data() + r * NdnsfEpRelay::WIDTH,
                            x + (size_t) relay_rows[r] * H,
                            NdnsfEpRelay::WIDTH * sizeof(float));
            w->job_done = false;
            w->job_ok = false;
            w->err.clear();
            w->has_job = true;
        }
        w->cv.notify_one();
        return true;
    }
    std::memcpy(h_x_, x, (size_t) n_tok * H * sizeof(float));
    DeviceScope scope(device_);
    if (!scope.ok) { err = scope.error(device_); return false; }
    const cudaStream_t s = stream_;
    const bool staged =
        (zero_copy_ || check(cudaMemcpyAsync(d_x_, h_x_, (size_t) n_tok * H * sizeof(float), cudaMemcpyHostToDevice, s), "copy input", err, device_)) &&
        check(cudaMemcpyAsync(d_meta_, h_meta_, sizeof(RemoteMeta) + (reduce ? remote_opt_->metadata_bytes() : 0),
                              cudaMemcpyHostToDevice, s), "copy group metadata", err, device_);
    if (!staged) return false;
    const auto& lay = strata::kernels::cpu::expert_layout();
    if (lay.native) {
        const auto& fmt = lay.fmt[(size_t) layer];
        const float* xe = zero_copy_ ? z_x_ : d_x_;
        if (fmt.had_gu) {   // APR: Hadamard-folded gate/up take H (s * x)
            strata::kernels::hadamard_rows(xe, d_xr_, n_tok, H, fmt.had_block, d_sx_, s);
            xe = d_xr_;
            strata::kernels::quantize_q8_1_rows(xe, n_tok, H, d_q8_, s);
        } else {
            strata::kernels::native_quantize_q8_1(xe, d_q8_, (int) H, (int) n_tok, s);
        }
        if (const char* const q8Dir = std::getenv("NDNSF_MOE_DUMP_HELPER_Q8")) {
            static int helperQ8Seq2 = 0;
            const int seq = helperQ8Seq2++;
            const size_t q8Bytes = (size_t) n_tok * (size_t) (H / 32) * 36;
            std::vector<uint8_t> q8Host(q8Bytes);
            if (cudaMemcpy(q8Host.data(), d_q8_, q8Bytes, cudaMemcpyDeviceToHost) == cudaSuccess) {
                const std::string q8Path = std::string(q8Dir) + "/helperq8_l" +
                    std::to_string(layer) + "_" + std::to_string(seq) + ".bin";
                if (FILE* const qf = std::fopen(q8Path.c_str(), "wb")) {
                    std::fwrite(q8Host.data(), 1, q8Host.size(), qf);
                    std::fclose(qf);
                }
            }
        }
        auto L = strata::kernels::native_expert_layout(fmt.gu_type, fmt.d_type, fmt.n_embd, fmt.n_ff);
        if (fmt.had_d) { L.had_block = fmt.had_block; L.d_signs = d_sh_; }
        strata::kernels::native_expert_grouped(L, d_ptr_, d_start_, d_count_, d_dst_, d_tok_,
                                               n, n, d_q8_, d_scratch_, zero_copy_ && !reduce ? z_out_ : d_out_, s, 4);
    } else {
        strata::kernels::quantize_q8_0_scaled(zero_copy_ ? z_x_ : d_x_, d_q8_, d_scales_, n_tok * H, s);
        strata::kernels::moe_grouped_s2_window(d_ptr_, d_start_, d_count_, d_dst_, d_tok_,
                                               n, n, d_q8_, d_scales_, d_scratch_, zero_copy_ && !reduce ? z_out_ : d_out_, s,
                                               (int) n_tok);
    }
    const uint64_t compact_bytes = (uint64_t) (reduce ? n_tok : dst_.size()) * H * sizeof(float);
    if (reduce) {
        if (!remote_opt_->reduce(*this, (RemoteMeta*) d_meta_ + 1, err)) return false;
    } else if (!zero_copy_ && !check(cudaMemcpyAsync(h_out_, d_out_, (size_t) compact_bytes, cudaMemcpyDeviceToHost, s),
               "copy results", err, device_)) return false;
    ++launched_layers_;
    returned_bytes_ += compact_bytes;
    full_row_bytes_ += (uint64_t) n * H * sizeof(float);
    return true;
}

bool RemoteExperts::finish(float* out, std::string& err) {
    if (group_id_.empty()) return true;
    const auto& relay = NdnsfEpRelay::settings();
    if (relay.requested) {
        RelayWorkerState* const w = worker_.get();
        if (!w) {
            err = "NDNSF EP: relay worker is not running";
            return false;
        }
        const auto w0 = std::chrono::steady_clock::now();
        if (std::getenv("NDNSF_MOE_FULL_SYNC")) {
            const cudaError_t syncError = cudaDeviceSynchronize();
            if (syncError != cudaSuccess) {
                err = std::string("full sync wait: ") + cudaGetErrorString(syncError);
                return false;
            }
        }
        std::unique_lock<std::mutex> lock(w->mu);
        w->cv.wait(lock, [&]() { return w->job_done; });
        ms_wait_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count();
        if (!w->job_ok) {
            err = w->err.empty() ? "NDNSF EP: worker failed" : w->err;
            return false;
        }
        if (const char* const oracleDir = std::getenv("NDNSF_MOE_ORACLE_DIR")) {
            static int oracleIndex = 0;
            if (oracle_layer_ == (std::getenv("NDNSF_MOE_ORACLE_LAYER")
                    ? std::atoi(std::getenv("NDNSF_MOE_ORACLE_LAYER")) : 18) &&
                !tok_.empty() && !group_id_.empty() && w->block_result && !w->block_values.empty()) {
                const int32_t token = tok_[0];
                if (token >= 0 && token < oracle_n_tok_) {
                    std::vector<float> xrow((size_t) H), outrow((size_t) H);
                    if ((size_t) token * H + H <= w->x_snapshot.size())
                        std::memcpy(xrow.data(), w->x_snapshot.data() + (size_t) token * H,
                                    (size_t) H * sizeof(float));
                    std::memcpy(outrow.data(), w->block_values.data(), (size_t) H * sizeof(float));
                    const std::string dir(oracleDir);
                    const int thisIndex = oracleIndex++;
                    auto writeFile = [&](const std::string& name, const void* data, size_t bytes) {
                        FILE* const file = std::fopen((dir + "/" + name).c_str(), "wb");
                        if (file != nullptr) { std::fwrite(data, 1, bytes, file); std::fclose(file); }
                    };
                    const std::string suffix = "_" + std::to_string(thisIndex);
                    writeFile("remote_x" + suffix + ".bin", xrow.data(), xrow.size() * sizeof(float));
                    writeFile("remote_out" + suffix + ".bin", outrow.data(), outrow.size() * sizeof(float));
                    if (group_id_.size() > 1 && w->block_values.size() >= (size_t) 2 * H) {
                        std::memcpy(outrow.data(), w->block_values.data() + (size_t) H,
                                    (size_t) H * sizeof(float));
                        writeFile("remote_out2" + suffix + ".bin", outrow.data(), outrow.size() * sizeof(float));
                    }
                    const std::string meta = "index " + std::to_string(thisIndex) +
                        " layer " + std::to_string(oracle_layer_) +
                        " expert " + std::to_string(group_id_[0]) +
                        (group_id_.size() > 1 ? " expert2 " + std::to_string(group_id_[1]) : "") +
                        " token " + std::to_string(token) +
                        " n_tok " + std::to_string(oracle_n_tok_) + "\n";
                    writeFile("remote_meta" + suffix + ".txt", meta.data(), meta.size());
                }
            }
        }
        if (remote_opt_ && remote_opt_->active()) { remote_opt_->accumulate(*this); return true; }
        if (w->block_result && relay_dst_.size() == original_row_.size()) {
            const float* block = w->block_values.data();
            for (size_t i = 0; i < original_row_.size(); ++i)
                std::memcpy(out + (size_t) original_row_[i] * H,
                            block + (size_t) relay_dst_[i] * H, (size_t) H * sizeof(float));
            return true;
        }
        const float* result = w->admitted.values.data();
        for (size_t i = 0; i < original_row_.size(); ++i)
            std::memcpy(out + (size_t) original_row_[i] * H, result + i * H, (size_t) H * sizeof(float));
        return true;
    }
    DeviceScope scope(device_);
    if (!scope.ok) { err = scope.error(device_); return false; }
    const auto w0 = std::chrono::steady_clock::now();
    // Spin on the stream like PeerExperts::finish instead of the blocking sync: the layer waits for this helper
    // on the CPU pool's critical path, and a blocking sync's wake-up costs more than the helper's small batch
    // takes - on HIP especially, where the CUDA branch's cudaInitDevice(ScheduleSpin) does not exist and the
    // device keeps its default policy.  STRATA_REMOTE_SPIN=0 keeps the blocking sync (the same switch the CUDA
    // branch reads).
#if defined(STRATA_USE_HIP)   // HIP only: the CUDA branch's cudaInitDevice(ScheduleSpin) already makes the sync spin
    static const bool spin = [] {
        const char* v = std::getenv("STRATA_REMOTE_SPIN");
        return !(v != nullptr && v[0] == '0');
    }();
    if (spin) {
        cudaError_t e;
        while ((e = cudaStreamQuery(stream_)) == cudaErrorNotReady) {
        }
        if (!check(e, "finish", err, device_)) return false;
    } else if (!check(cudaStreamSynchronize(stream_), "finish", err, device_)) {
        return false;
    }
#else
    if (!check(cudaStreamSynchronize(stream_), "finish", err, device_)) return false;
#endif
    ms_wait_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count();
    if (remote_opt_ && remote_opt_->active()) { remote_opt_->accumulate(*this); return true; }
    for (size_t i = 0; i < original_row_.size(); ++i)
        std::memcpy(out + (size_t) original_row_[i] * H, h_out_ + i * H, (size_t) H * sizeof(float));
    return true;
}

bool RemoteExperts::copy_cached_blobs(const int32_t* layers, const int32_t* experts, uint8_t* const* dst,
                                      size_t n, uint8_t* hit, std::string& err) {
    std::fill(hit, hit + n, 0);
    if (device_ < 0 || read_stream_ == nullptr || n == 0) return true;
    const auto& lay = strata::kernels::cpu::expert_layout();
    DeviceScope scope(device_);
    if (!scope.ok) { err = scope.error(device_); return false; }
    std::lock_guard<std::mutex> lock(read_mu_);
    bool queued = false;
    for (size_t i = 0; i < n; ++i) {
        if (dst[i] == nullptr) continue;
        const int32_t slot = cache_.slot_of(layers[i], experts[i]);
        if (slot < 0) continue;
#if defined(STRATA_HAVE_Q4S)
        const size_t bytes = (size_t) lay.blob_bytes(layers[i], experts[i]);
#else
        const size_t bytes = (size_t) lay.blob_bytes(layers[i]);
#endif
        if (!check(cudaMemcpyAsync(dst[i], cache_.device_slot(slot), bytes, cudaMemcpyDeviceToHost, read_stream_),
                   "cache read", err, device_)) {
            // Nothing may still be writing a caller's buffer when this returns.  If the drain succeeds, the
            // hits queued before the failure are complete and the caller may keep them; if it does not,
            // forget every hit and let the caller refill all of them from its fallback.
            if (cudaStreamSynchronize(read_stream_) != cudaSuccess) std::fill(hit, hit + n, 0);
            return false;
        }
        hit[i] = 1;
        queued = true;
    }
    if (queued && !check(cudaStreamSynchronize(read_stream_), "cache read wait", err, device_)) {
        std::fill(hit, hit + n, 0);   // a failed wait means no copied buffer may be trusted
        return false;
    }
    return true;
}

bool RemotePrefillSource::copy_blob(int64_t layer, int64_t expert, uint8_t* dst) {
    if (dst != nullptr && from_helper(layer, expert)) {
        const int32_t l = (int32_t) layer, e = (int32_t) expert;
        uint8_t* d = dst;
        std::string err;
        for (RemoteExperts* h : helpers_) {
            uint8_t got = 0;
            const bool ok = h->copy_cached_blobs(&l, &e, &d, 1, &got, err);
            if (got) {
                helper_blobs_.fetch_add(1, std::memory_order_relaxed);
#if defined(STRATA_HAVE_Q4S)
                helper_bytes_.fetch_add(strata::kernels::cpu::expert_layout().blob_bytes(layer, expert),
#else
                helper_bytes_.fetch_add(strata::kernels::cpu::expert_layout().blob_bytes(layer),
#endif
                                        std::memory_order_relaxed);
                return true;
            }
            if (!ok) break;
        }
        warn(err);
    }
    return fallback_.copy_blob(layer, expert, dst);
}

bool RemotePrefillSource::copy_blobs(const int32_t* layers, const int32_t* experts, uint8_t* const* dst, size_t n) {
    if (helpers_.empty() || n == 0) return fallback_.copy_blobs(layers, experts, dst, n);
    thread_local std::vector<int32_t> hl, he;
    thread_local std::vector<uint8_t*> hd;
    thread_local std::vector<size_t> idx;
    thread_local std::vector<uint8_t> got;
    thread_local std::vector<uint8_t> served;
    thread_local std::vector<int32_t> ml, me;
    thread_local std::vector<uint8_t*> md;
    thread_local std::vector<int> which;
    which.assign(n, -1);
    served.assign(n, 0);
    for (size_t i = 0; i < n; ++i) {
        if (dst[i] == nullptr) continue;
        for (size_t k = 0; k < helpers_.size(); ++k)
            if (helpers_[k]->holds(layers[i], experts[i])) { which[i] = (int) k; break; }
    }
    // One stream batch per helper, so several hits pay one wait; the misses go to the file source in one
    // call, which keeps its own batched-read merging for them.
    uint64_t blobs = 0, bytes = 0;
    const auto& lay = strata::kernels::cpu::expert_layout();
    for (size_t k = 0; k < helpers_.size(); ++k) {
        hl.clear(); he.clear(); hd.clear(); idx.clear();
        for (size_t i = 0; i < n; ++i)
            if (which[i] == (int) k) {
                hl.push_back(layers[i]); he.push_back(experts[i]); hd.push_back(dst[i]); idx.push_back(i);
            }
        if (hl.empty()) continue;
        got.assign(hl.size(), 0);
        std::string err;
        if (!helpers_[k]->copy_cached_blobs(hl.data(), he.data(), hd.data(), hl.size(), got.data(), err)) warn(err);
        for (size_t j = 0; j < got.size(); ++j)
            if (got[j]) {
                served[idx[j]] = 1;
                ++blobs;
#if defined(STRATA_HAVE_Q4S)
                bytes += lay.blob_bytes(hl[j], he[j]);
#else
                bytes += lay.blob_bytes(hl[j]);
#endif
            }
    }
    if (blobs != 0) {
        helper_blobs_.fetch_add(blobs, std::memory_order_relaxed);
        helper_bytes_.fetch_add(bytes, std::memory_order_relaxed);
    }
    ml.clear(); me.clear(); md.clear();
    for (size_t i = 0; i < n; ++i)
        if (!served[i]) { ml.push_back(layers[i]); me.push_back(experts[i]); md.push_back(dst[i]); }
    if (ml.empty()) return true;
    return fallback_.copy_blobs(ml.data(), me.data(), md.data(), ml.size());
}

void RemotePrefillSource::warn(const std::string& err) {
    if (err.empty() || warned_.exchange(true)) return;
    std::fprintf(stderr, "prefill: a helper cache read failed (%s); the file source fills that blob instead\n",
                 err.c_str());
}
} // namespace strata::core
