#pragma once

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "nlohmann/json.hpp"

namespace covas_app {

struct DownloadState {
    std::string status = "idle"; // idle | downloading | completed | cancelled | error
    std::string filename;
    std::string url;
    std::string local_path;
    uint64_t downloaded_bytes = 0;
    uint64_t total_bytes = 0;
    double speed_bps = 0.0;
    double pct = 0.0;
    std::string error;

    nlohmann::json to_json() const;
};

/// Cross-platform GGUF model downloader and local directory browser.
/// Uses the OS-provided `curl` executable (preinstalled on Windows 10/11, macOS, and Linux)
/// so HTTPS + 302 redirects + `-C -` resume work without extra TLS link dependencies.
class ModelDownloader {
public:
    explicit ModelDownloader(std::string models_dir = "");
    ~ModelDownloader();

    ModelDownloader(const ModelDownloader&) = delete;
    ModelDownloader& operator=(const ModelDownloader&) = delete;

    const std::string& models_dir() const noexcept { return models_dir_; }

    /// Start downloading `url` into `<models_dir>/<filename>`.
    /// Returns false with `err_out` if a download is already active or inputs are invalid.
    bool start_download(
        const std::string& filename,
        const std::string& url,
        uint64_t expected_bytes,
        std::string& err_out
    );

    /// Cancel the active download (if any). Returns true if a download was running.
    bool cancel_download(bool remove_partial = false);

    /// Current or most recent download state snapshot.
    DownloadState status() const;

    /// Discover local `.gguf` files in `models_dir` and Hugging Face cache.
    nlohmann::json list_local_models() const;

    /// Browse a local directory for subdirectories and `.gguf` files.
    nlohmann::json browse_directory(const std::string& dir) const;

    static std::string default_models_dir();
    static std::string user_home_dir();

private:
    void worker_loop(
        std::string filename,
        std::string url,
        std::string part_path,
        std::string final_path,
        uint64_t expected_bytes
    );

    std::string models_dir_;

    mutable std::mutex mu_;
    DownloadState state_;
    std::atomic<bool> cancel_requested_{false};
    std::atomic<bool> remove_partial_on_cancel_{false};
    std::atomic<bool> worker_active_{false};
    std::thread worker_;
};

} // namespace covas_app
