#include "covas/metrics.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

#include "nlohmann/json.hpp"

namespace covas {
namespace {

using json = nlohmann::json;

double percentile(std::vector<double> vals, double p) {
    if (vals.empty()) {
        return 0.0;
    }
    std::sort(vals.begin(), vals.end());
    const double idx = (p / 100.0) * static_cast<double>(vals.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(idx));
    const size_t hi = std::min(vals.size() - 1, lo + 1);
    const double frac = idx - static_cast<double>(lo);
    return vals[lo] * (1.0 - frac) + vals[hi] * frac;
}

double round2(double v) {
    return std::round(v * 100.0) / 100.0;
}

} // namespace

void MetricsCollector::record(const RequestMetricRecord& rec) {
    std::lock_guard<std::mutex> lock(mu_);
    ++requests_total_;
    if (rec.aborted) {
        ++requests_aborted_;
    }
    prompt_tokens_ += static_cast<uint64_t>(std::max(0, rec.prompt_tokens));
    cached_tokens_ += static_cast<uint64_t>(std::max(0, rec.cached_tokens));
    decoded_tokens_ += static_cast<uint64_t>(std::max(0, rec.decoded_tokens));
    completion_tokens_ += static_cast<uint64_t>(std::max(0, rec.completion_tokens));
    prefill_total_ms_ += rec.prefill_total_ms;
    prefill_decode_ms_ += rec.prefill_decode_ms;
    cache_restore_ms_ += rec.cache_restore_ms;
    cache_rerope_ms_ += rec.cache_rerope_ms;
    cache_store_ms_ += rec.cache_store_ms;
    generation_ms_ += rec.generation_ms;
    stored_bytes_ += rec.stored_bytes;
    evicted_bytes_ += rec.evicted_bytes;
    evicted_entries_ += static_cast<uint64_t>(std::max(0, rec.evicted_entries));
    if (rec.ttfb_ms > 0.0) {
        if (ttfb_samples_ms_.size() >= 4096) {
            ttfb_samples_ms_.erase(ttfb_samples_ms_.begin());
        }
        ttfb_samples_ms_.push_back(rec.ttfb_ms);
    }
}

void MetricsCollector::reset() {
    std::lock_guard<std::mutex> lock(mu_);
    requests_total_ = 0;
    requests_aborted_ = 0;
    prompt_tokens_ = 0;
    cached_tokens_ = 0;
    decoded_tokens_ = 0;
    completion_tokens_ = 0;
    prefill_total_ms_ = 0.0;
    prefill_decode_ms_ = 0.0;
    cache_restore_ms_ = 0.0;
    cache_rerope_ms_ = 0.0;
    cache_store_ms_ = 0.0;
    generation_ms_ = 0.0;
    stored_bytes_ = 0;
    evicted_bytes_ = 0;
    evicted_entries_ = 0;
    ttfb_samples_ms_.clear();
}

std::string MetricsCollector::snapshot_json(const std::string& kv_stats_json) const {
    std::lock_guard<std::mutex> lock(mu_);
    const double hit_pct = prompt_tokens_ > 0
        ? (100.0 * static_cast<double>(cached_tokens_) / static_cast<double>(prompt_tokens_))
        : 0.0;
    const double eff_pp = prefill_total_ms_ > 0.0
        ? (static_cast<double>(prompt_tokens_) / (prefill_total_ms_ / 1000.0))
        : 0.0;
    const double raw_pp = prefill_decode_ms_ > 0.0
        ? (static_cast<double>(decoded_tokens_) / (prefill_decode_ms_ / 1000.0))
        : 0.0;
    const double tg_tps = generation_ms_ > 0.0
        ? (static_cast<double>(completion_tokens_) / (generation_ms_ / 1000.0))
        : 0.0;
    const double ttfb_mean = ttfb_samples_ms_.empty()
        ? 0.0
        : std::accumulate(ttfb_samples_ms_.begin(), ttfb_samples_ms_.end(), 0.0) /
              static_cast<double>(ttfb_samples_ms_.size());

    json out = {
        {"requests_total", requests_total_},
        {"requests_aborted", requests_aborted_},
        {"tokens", {
            {"prompt_tokens", prompt_tokens_},
            {"cached_tokens", cached_tokens_},
            {"decoded_tokens", decoded_tokens_},
            {"completion_tokens", completion_tokens_},
            {"cache_hit_pct", round2(hit_pct)},
        }},
        {"throughput", {
            {"effective_prompt_tps", round2(eff_pp)},
            {"raw_decode_tps", round2(raw_pp)},
            {"generation_tps", round2(tg_tps)},
        }},
        {"latency_ms", {
            {"ttfb_p50", round2(percentile(ttfb_samples_ms_, 50.0))},
            {"ttfb_p95", round2(percentile(ttfb_samples_ms_, 95.0))},
            {"ttfb_mean", round2(ttfb_mean)},
            {"cache_restore_total", round2(cache_restore_ms_)},
            {"cache_rerope_total", round2(cache_rerope_ms_)},
            {"cache_store_total", round2(cache_store_ms_)},
        }},
        {"eviction", {
            {"stored_bytes", stored_bytes_},
            {"evicted_bytes", evicted_bytes_},
            {"evicted_entries", evicted_entries_},
        }},
    };
    if (!kv_stats_json.empty()) {
        try {
            out["cache"] = json::parse(kv_stats_json);
        } catch (...) {
        }
    }
    return out.dump();
}

} // namespace covas
