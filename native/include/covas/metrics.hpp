#pragma once

#include <cstdint>
#include <deque>
#include <mutex>
#include <unordered_map>
#include <string>
#include <vector>

#include "covas/types.hpp"

namespace covas {

struct RequestMetricRecord {
    std::string task_hash;
    int32_t prompt_tokens = 0;
    int32_t cached_tokens = 0;
    int32_t decoded_tokens = 0;
    int32_t completion_tokens = 0;
    double ttfb_ms = 0.0;
    double prefill_total_ms = 0.0;
    double prefill_decode_ms = 0.0;
    double cache_restore_ms = 0.0;
    double cache_rerope_ms = 0.0;
    double cache_store_ms = 0.0;
    double generation_ms = 0.0;
    uint64_t stored_bytes = 0;
    uint64_t evicted_bytes = 0;
    int32_t evicted_entries = 0;
    bool aborted = false;
    int32_t stored_entries = 0;
};

/// Thread-safe aggregate latency, throughput, and cache-efficiency metrics collector.
class COVAS_API MetricsCollector {
public:
    void record(const RequestMetricRecord& rec);
    void reset();
    std::string snapshot_json(const std::string& kv_stats_json = "") const;

private:
    mutable std::mutex mu_;
    uint64_t requests_total_ = 0;
    uint64_t requests_aborted_ = 0;
    uint64_t prompt_tokens_ = 0;
    uint64_t cached_tokens_ = 0;
    uint64_t decoded_tokens_ = 0;
    uint64_t completion_tokens_ = 0;
    double prefill_total_ms_ = 0.0;
    double prefill_decode_ms_ = 0.0;
    double cache_restore_ms_ = 0.0;
    double cache_rerope_ms_ = 0.0;
    double cache_store_ms_ = 0.0;
    double generation_ms_ = 0.0;
    uint64_t stored_bytes_ = 0;
    uint64_t evicted_bytes_ = 0;
    uint64_t evicted_entries_ = 0;
    std::vector<double> ttfb_samples_ms_;
    std::deque<RequestMetricRecord> recent_;
    struct TaskTotals {
        uint64_t requests = 0;
        uint64_t prompt = 0;
        uint64_t cached = 0;
    };
    std::unordered_map<std::string, TaskTotals> by_task_;
    uint64_t stored_entries_ = 0;
    uint64_t task_switches_ = 0;
};

} // namespace covas
