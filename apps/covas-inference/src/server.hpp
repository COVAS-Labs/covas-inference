#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "covas/covas_c.h"
#include "downloader.hpp"

namespace covas_app {

struct AppServerConfig {
    std::string host = "127.0.0.1";
    int port = 8000;
    std::string models_dir; // Optional: override default downloaded models directory
    std::string initial_engine_config_json; // Optional: auto-start engine on boot
};

/// Embedded OpenAI-compatible HTTP/SSE + Config/Visualizer server talking exclusively
/// to `libcovas_native` via the C ABI (`covas_c.h`).
class AppServer {
public:
    explicit AppServer(AppServerConfig cfg);
    ~AppServer();

    AppServer(const AppServer&) = delete;
    AppServer& operator=(const AppServer&) = delete;

    /// Start HTTP server in a background thread. Returns the bound port (>0) or -1 on error.
    int start();
    void stop();

    bool start_engine(const std::string& config_json, std::string& err_out);
    void stop_engine();
    bool engine_running() const;

    const std::string& host() const noexcept { return cfg_.host; }
    int port() const noexcept { return bound_port_; }

private:
    void push_log_event(const std::string& event_json);
    void bump_metrics();

    AppServerConfig cfg_;
    ModelDownloader downloader_;
    int bound_port_ = 0;
    std::atomic<bool> running_{false};

    mutable std::mutex engine_mu_;
    std::shared_ptr<covas_engine_t> engine_;
    std::string active_config_json_;
    std::string model_id_;
    int64_t started_at_ = 0;

    // SSE log broadcaster
    struct LogEntry {
        uint64_t seq = 0;
        double timestamp = 0.0;
        std::string event_json;
    };
    mutable std::mutex log_mu_;
    std::condition_variable log_cv_;
    std::deque<LogEntry> log_history_;
    uint64_t log_seq_ = 0;

    // SSE metrics version notifier
    mutable std::mutex metrics_mu_;
    std::condition_variable metrics_cv_;
    uint64_t metrics_ver_ = 0;

    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::thread server_thread_;
};

} // namespace covas_app
