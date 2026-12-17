#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <string>
#include <thread>

#include "embedded_assets.hpp"
#include "nlohmann/json.hpp"
#include "server.hpp"

#ifdef COVAS_APP_HAS_WEBVIEW
#  include <type_traits>
#  include "webview/webview.h"
#  ifdef _WIN32
#    include <windows.h>
#    include <dwmapi.h>
#  elif defined(__linux__)
#    include <gtk/gtk.h>
#    include <gdk-pixbuf/gdk-pixbuf.h>
#  elif defined(__APPLE__)
namespace covas_app {
void set_macos_app_icon(const unsigned char* png_bytes, std::size_t png_size);
}
#  endif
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
        << "  --default-temperature <n>  Override the model temperature (0 to 2)\n"
        << "  --no-normalize-requested-temperature  Use client temperatures directly\n"
        << "  --kv-cache-mode <mode>    auto | rerope | prefix (default: auto)\n"
        << "  --kv-cache-storage <tier> ram | vram (default: ram)\n"
        << "  --kv-cache-max-mb <mb>    Cache budget in MiB (default: auto)\n"
        << "  --no-window, --headless   Run server only without opening a GUI window\n"
        << "  --help                    Show this help message\n";
}

#ifdef COVAS_APP_HAS_WEBVIEW
template <typename T, typename = void>
struct has_ok_value : std::false_type {};
template <typename T>
struct has_ok_value<T, std::void_t<decltype(std::declval<const T&>().ok()), decltype(std::declval<const T&>().value())>>
    : std::true_type {};

template <typename T, typename = void>
struct has_has_value : std::false_type {};
template <typename T>
struct has_has_value<T, std::void_t<decltype(std::declval<const T&>().has_value()), decltype(std::declval<const T&>().value())>>
    : std::true_type {};

template <typename T>
void* extract_native_window(const T& res) {
    if constexpr (std::is_pointer_v<T>) {
        return static_cast<void*>(res);
    } else if constexpr (has_ok_value<T>::value) {
        return res.ok() ? res.value() : nullptr;
    } else if constexpr (has_has_value<T>::value) {
        return res.has_value() ? res.value() : nullptr;
    } else {
        return nullptr;
    }
}

void apply_native_window_chrome(void* native_win) {
#  ifdef _WIN32
    if (!native_win) return;
    HWND hwnd = static_cast<HWND>(native_win);
    HINSTANCE hinst = GetModuleHandleW(nullptr);
    if (HICON hBig = static_cast<HICON>(LoadImageW(hinst, MAKEINTRESOURCEW(1), IMAGE_ICON, 0, 0, LR_DEFAULTSIZE | LR_SHARED))) {
        SendMessageW(hwnd, WM_SETICON, ICON_BIG, reinterpret_cast<LPARAM>(hBig));
    }
    if (HICON hSmall = static_cast<HICON>(LoadImageW(hinst, MAKEINTRESOURCEW(1), IMAGE_ICON, GetSystemMetrics(SM_CXSMICON), GetSystemMetrics(SM_CYSMICON), LR_SHARED))) {
        SendMessageW(hwnd, WM_SETICON, ICON_SMALL, reinterpret_cast<LPARAM>(hSmall));
    }
    // Enable dark title bar on Windows 10 (build 19041+) and Windows 11
    BOOL dark = TRUE;
    constexpr DWORD kDwmwaUseImmersiveDarkMode = 20;
    constexpr DWORD kDwmwaUseImmersiveDarkModeBefore20H1 = 19;
    if (FAILED(DwmSetWindowAttribute(hwnd, kDwmwaUseImmersiveDarkMode, &dark, sizeof(dark)))) {
        DwmSetWindowAttribute(hwnd, kDwmwaUseImmersiveDarkModeBefore20H1, &dark, sizeof(dark));
    }
#  elif defined(__linux__)
    if (!native_win) return;
    GdkPixbufLoader* loader = gdk_pixbuf_loader_new();
    if (loader) {
        if (gdk_pixbuf_loader_write(loader, covas_app::kEmbeddedIconPngBytes, covas_app::kEmbeddedIconPngSize, nullptr) &&
            gdk_pixbuf_loader_close(loader, nullptr)) {
            if (GdkPixbuf* pb = gdk_pixbuf_loader_get_pixbuf(loader)) {
                gtk_window_set_icon(GTK_WINDOW(native_win), pb);
            }
        }
        g_object_unref(loader);
    }
#  elif defined(__APPLE__)
    (void)native_win;
    covas_app::set_macos_app_icon(covas_app::kEmbeddedIconPngBytes, covas_app::kEmbeddedIconPngSize);
#  else
    (void)native_win;
#  endif
}
#endif

} // namespace

int main(int argc, char** argv) {
    covas_app::AppServerConfig cfg;
    bool headless = false;
    std::string model_path;
    int n_ctx = 16384;
    std::string kv_mode = "auto";
    std::string kv_storage = "ram";
    double kv_max_mb = -1.0;
    std::optional<double> default_temperature;
    bool normalize_requested_temperature = true;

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
        } else if (arg == "--default-temperature") {
            const auto value = next_val();
            char* end = nullptr;
            const double temp = std::strtod(value.c_str(), &end);
            if (end == value.c_str() || *end != '\0' || !(temp >= 0 && temp <= 2)) {
                std::cerr << "--default-temperature must be between 0 and 2\n";
                return 2;
            }
            default_temperature = temp;
        } else if (arg == "--no-normalize-requested-temperature") {
            normalize_requested_temperature = false;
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
            {"normalize_requested_temperature", normalize_requested_temperature},
        };
        if (default_temperature) ec["default_temperature"] = *default_temperature;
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
        apply_native_window_chrome(extract_native_window(w.window()));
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
