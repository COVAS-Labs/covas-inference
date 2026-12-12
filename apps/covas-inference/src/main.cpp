#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <iostream>
#include <string>
#include <thread>

#include "nlohmann/json.hpp"
#include "server.hpp"

#ifdef COVAS_APP_HAS_WEBVIEW
#  include "webview/webview.h"
#endif

namespace {

std::atomic<bool> g_stop_requested{false};

void handle_signal(int) {
    g_stop_requested.store(true, std::memory_order_relaxed);
}

void print_usage() {
    std::cout
        << "COVAS Inference Standalone Desktop UI & OpenAI Server\n"
        << "Usage: covas-inference [options]\n\n"
        << "Options:\n"
        << "  --host <addr>             Bind host (default: 127.0.0.1)\n"
        << "  --port <port>             Bind port (default: 8000, 0 = auto)\n"
        << "  --model <path.gguf>       Auto-load model on startup\n"
        << "  --models-dir <dir>        Directory for downloaded GGUF models\n"
        << "  --n-ctx <tokens>          Context size (default: 16384)\n"
        << "  --kv-cache-mode <mode>    auto | rerope | prefix (default: auto)\n"
        << "  --kv-cache-storage <tier> ram | vram (default: ram)\n"
        << "  --kv-cache-max-mb <mb>    Cache budget in MiB (default: auto)\n"
        << "  --no-window, --headless   Run server only without opening a GUI window\n"
        << "  --help                    Show this help message\n";
}

} // namespace

int main(int argc, char** argv) {
    covas_app::AppServerConfig cfg;
    bool headless = false;
    std::string model_path;
    int n_ctx = 16384;
    std::string kv_mode = "auto";
    std::string kv_storage = "ram";
    double kv_max_mb = -1.0;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next_val = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << arg << "\n";
                std::exit(2);
            }
            return argv[++i];
        };
        if (arg == "--help" || arg == "-h") {
            print_usage();
            return 0;
        } else if (arg == "--host") {
            cfg.host = next_val();
        } else if (arg == "--port") {
            cfg.port = std::stoi(next_val());
        } else if (arg == "--model") {
            model_path = next_val();
        } else if (arg == "--models-dir") {
            cfg.models_dir = next_val();
        } else if (arg == "--n-ctx") {
            n_ctx = std::stoi(next_val());
        } else if (arg == "--kv-cache-mode") {
            kv_mode = next_val();
        } else if (arg == "--kv-cache-storage") {
            kv_storage = next_val();
        } else if (arg == "--kv-cache-max-mb") {
            kv_max_mb = std::stod(next_val());
        } else if (arg == "--no-window" || arg == "--headless") {
            headless = true;
        } else {
            std::cerr << "Unknown option: " << arg << "\n";
            print_usage();
            return 2;
        }
    }

    if (!model_path.empty()) {
        nlohmann::json ec = {
            {"model_path", model_path},
            {"n_ctx", n_ctx},
            {"kv_cache_mode", kv_mode},
            {"kv_cache_storage", kv_storage},
            {"default_enable_thinking", false},
        };
        if (kv_max_mb >= 0.0) {
            ec["kv_cache_max_mb"] = kv_max_mb;
        }
        cfg.initial_engine_config_json = ec.dump();
    }

    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    covas_app::AppServer server(cfg);
    const int bound_port = server.start();
    if (bound_port <= 0) {
        std::cerr << "Failed to bind HTTP server on " << cfg.host << ":" << cfg.port << "\n";
        return 1;
    }

    const std::string ui_host = (cfg.host == "0.0.0.0" || cfg.host == "::") ? "127.0.0.1" : cfg.host;
    const std::string url = "http://" + ui_host + ":" + std::to_string(bound_port) + "/";
    std::cout << "COVAS Inference UI:         " << url << "\n"
              << "OpenAI-compatible endpoint: " << url << "v1/chat/completions\n"
              << std::flush;

#ifdef COVAS_APP_HAS_WEBVIEW
    if (!headless) {
        webview::webview w(false, nullptr);
        w.set_title("COVAS Inference");
        w.set_size(1280, 860, WEBVIEW_HINT_NONE);
        w.navigate(url);
        w.run();
        server.stop();
        return 0;
    }
#else
    if (!headless) {
        std::cout << "(Built without native WebView; open " << url << " in your browser)\n" << std::flush;
    }
#endif

    while (!g_stop_requested.load(std::memory_order_relaxed)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    server.stop();
    return 0;
}
