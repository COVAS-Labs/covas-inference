#include "downloader.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>

#if defined(_WIN32)
#  define WIN32_LEAN_AND_MEAN
#  include <windows.h>
#else
#  include <fcntl.h>
#  include <signal.h>
#  include <sys/types.h>
#  include <sys/wait.h>
#  include <unistd.h>
#endif

namespace covas_app {
namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

bool is_valid_gguf_filename(const std::string& name) {
    if (name.empty() || name.size() > 240) return false;
    if (name.find('/') != std::string::npos || name.find('\\') != std::string::npos) return false;
    if (name == "." || name == ".." || name.find("..") != std::string::npos) return false;
    for (unsigned char c : name) {
        if (c < 0x20 || c == 0x7f) return false;
    }
    return true;
}

bool is_valid_url(const std::string& url) {
    return url.rfind("https://", 0) == 0 || url.rfind("http://", 0) == 0;
}

bool ends_with_ci(const std::string& s, const std::string& suffix) {
    if (s.size() < suffix.size()) return false;
    const size_t off = s.size() - suffix.size();
    for (size_t i = 0; i < suffix.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(s[off + i])) !=
            std::tolower(static_cast<unsigned char>(suffix[i]))) {
            return false;
        }
    }
    return true;
}

std::string trim(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

uint64_t safe_file_size(const fs::path& p) {
    std::error_code ec;
    const auto sz = fs::file_size(p, ec);
    return ec ? 0ULL : static_cast<uint64_t>(sz);
}

#if defined(_WIN32)
std::string quote_win_arg(const std::string& a) {
    if (a.find_first_of(" \t\"") == std::string::npos) return a;
    std::string out = "\"";
    for (char c : a) {
        if (c == '"') out += "\\\"";
        else out += c;
    }
    out += "\"";
    return out;
}
#endif

/// Probe remote Content-Length via `curl -sI -L <url>` (best-effort, fast).
uint64_t probe_remote_content_length(const std::string& url) {
#if !defined(_WIN32)
    int pipefd[2];
    if (pipe(pipefd) != 0) return 0;
    pid_t pid = fork();
    if (pid < 0) {
        close(pipefd[0]);
        close(pipefd[1]);
        return 0;
    }
    if (pid == 0) {
        close(pipefd[0]);
        dup2(pipefd[1], STDOUT_FILENO);
        int devnull = open("/dev/null", O_WRONLY);
        if (devnull >= 0) {
            dup2(devnull, STDERR_FILENO);
            close(devnull);
        }
        close(pipefd[1]);
        const char* argv[] = {
            "curl", "-s", "-I", "-L", "--max-time", "10", "--", url.c_str(), nullptr
        };
        execvp("curl", const_cast<char* const*>(argv));
        _exit(127);
    }
    close(pipefd[1]);
    std::string headers;
    char buf[1024];
    ssize_t n = 0;
    while ((n = read(pipefd[0], buf, sizeof(buf))) > 0) {
        headers.append(buf, static_cast<size_t>(n));
    }
    close(pipefd[0]);
    int status = 0;
    waitpid(pid, &status, 0);

    // Take the last Content-Length header (after redirects).
    uint64_t content_len = 0;
    std::istringstream iss(headers);
    std::string line;
    while (std::getline(iss, line)) {
        std::string lower = line;
        std::transform(lower.begin(), lower.end(), lower.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (lower.rfind("content-length:", 0) == 0) {
            try {
                const uint64_t v = std::stoull(trim(line.substr(15)));
                if (v > 0) content_len = v;
            } catch (...) {
            }
        }
    }
    return content_len;
#else
    (void)url;
    return 0;
#endif
}

} // namespace

json DownloadState::to_json() const {
    return json{
        {"status", status},
        {"filename", filename},
        {"url", url},
        {"local_path", local_path},
        {"downloaded_bytes", downloaded_bytes},
        {"total_bytes", total_bytes},
        {"speed_bps", speed_bps},
        {"pct", pct},
        {"error", error},
    };
}

std::string ModelDownloader::user_home_dir() {
#if defined(_WIN32)
    if (const char* p = std::getenv("USERPROFILE"); p && *p) return p;
    return "C:\\";
#else
    if (const char* p = std::getenv("HOME"); p && *p) return p;
    return "/";
#endif
}

std::string ModelDownloader::default_models_dir() {
    if (const char* env = std::getenv("COVAS_MODELS_DIR"); env && *env) {
        return std::string(env);
    }
#if defined(_WIN32)
    if (const char* lad = std::getenv("LOCALAPPDATA"); lad && *lad) {
        return (fs::path(lad) / "covas-inference" / "models").string();
    }
    return (fs::path(user_home_dir()) / ".cache" / "covas-inference" / "models").string();
#elif defined(__APPLE__)
    return (fs::path(user_home_dir()) / "Library" / "Caches" / "covas-inference" / "models").string();
#else
    if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg && *xdg) {
        return (fs::path(xdg) / "covas-inference" / "models").string();
    }
    return (fs::path(user_home_dir()) / ".cache" / "covas-inference" / "models").string();
#endif
}

ModelDownloader::ModelDownloader(std::string models_dir)
    : models_dir_(models_dir.empty() ? default_models_dir() : std::move(models_dir)) {}

ModelDownloader::~ModelDownloader() {
    cancel_download(false);
    if (worker_.joinable()) {
        worker_.join();
    }
}

bool ModelDownloader::start_download(
    const std::string& filename,
    const std::string& url,
    uint64_t expected_bytes,
    std::string& err_out
) {
    if (!is_valid_gguf_filename(filename)) {
        err_out = "Invalid target filename";
        return false;
    }
    if (!is_valid_url(url)) {
        err_out = "URL must start with https:// or http://";
        return false;
    }
    if (worker_active_.load(std::memory_order_acquire)) {
        err_out = "A download is already in progress";
        return false;
    }
    if (worker_.joinable()) {
        worker_.join();
    }

    std::error_code ec;
    fs::create_directories(models_dir_, ec);
    if (ec) {
        err_out = "Failed to create models directory: " + ec.message();
        return false;
    }

    const fs::path final_p = fs::path(models_dir_) / filename;
    const fs::path part_p = fs::path(models_dir_) / (filename + ".part");

    {
        std::lock_guard<std::mutex> lock(mu_);
        state_ = DownloadState{};
        state_.status = "downloading";
        state_.filename = filename;
        state_.url = url;
        state_.local_path = final_p.string();
        state_.downloaded_bytes = safe_file_size(part_p);
        state_.total_bytes = expected_bytes;
        if (expected_bytes > 0 && state_.downloaded_bytes > 0) {
            state_.pct = std::min(99.9, 100.0 * static_cast<double>(state_.downloaded_bytes) /
                                            static_cast<double>(expected_bytes));
        }
    }

    cancel_requested_.store(false, std::memory_order_release);
    remove_partial_on_cancel_.store(false, std::memory_order_release);
    worker_active_.store(true, std::memory_order_release);

    worker_ = std::thread(
        &ModelDownloader::worker_loop,
        this,
        filename,
        url,
        part_p.string(),
        final_p.string(),
        expected_bytes
    );
    return true;
}

bool ModelDownloader::cancel_download(bool remove_partial) {
    if (!worker_active_.load(std::memory_order_acquire)) {
        return false;
    }
    remove_partial_on_cancel_.store(remove_partial, std::memory_order_release);
    cancel_requested_.store(true, std::memory_order_release);
    return true;
}

DownloadState ModelDownloader::status() const {
    std::lock_guard<std::mutex> lock(mu_);
    return state_;
}

void ModelDownloader::worker_loop(
    std::string filename,
    std::string url,
    std::string part_path,
    std::string final_path,
    uint64_t expected_bytes
) {
    struct Guard {
        std::atomic<bool>& flag;
        ~Guard() { flag.store(false, std::memory_order_release); }
    } guard{worker_active_};

    // Probe exact remote size if not provided (or to refine estimate)
    const uint64_t probed = probe_remote_content_length(url);
    uint64_t total_bytes = probed > 0 ? probed : expected_bytes;
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (total_bytes > 0) {
            state_.total_bytes = total_bytes;
        }
    }

    const std::string err_log_path = part_path + ".err";
    std::error_code ec;
    fs::remove(err_log_path, ec);

    int exit_code = -1;
    bool cancelled = false;

    auto update_progress = [&](uint64_t cur_bytes, double speed) {
        std::lock_guard<std::mutex> lock(mu_);
        state_.downloaded_bytes = cur_bytes;
        state_.speed_bps = speed;
        if (state_.total_bytes > 0) {
            state_.pct = std::min(99.9, 100.0 * static_cast<double>(cur_bytes) /
                                            static_cast<double>(state_.total_bytes));
        }
    };

    auto t_prev = std::chrono::steady_clock::now();
    uint64_t prev_bytes = safe_file_size(part_path);
    double smooth_speed = 0.0;

#if defined(_WIN32)
    std::string cmd = "curl.exe -L -C - --fail --silent --show-error --output " +
                      quote_win_arg(part_path) + " --stderr " + quote_win_arg(err_log_path) +
                      " -- " + quote_win_arg(url);
    STARTUPINFOA si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    std::vector<char> cmd_buf(cmd.begin(), cmd.end());
    cmd_buf.push_back('\0');

    if (!CreateProcessA(nullptr, cmd_buf.data(), nullptr, nullptr, FALSE,
                        CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi)) {
        std::lock_guard<std::mutex> lock(mu_);
        state_.status = "error";
        state_.error = "Failed to launch curl.exe";
        return;
    }

    while (true) {
        if (cancel_requested_.load(std::memory_order_acquire)) {
            cancelled = true;
            TerminateProcess(pi.hProcess, 1);
            WaitForSingleObject(pi.hProcess, 2000);
            break;
        }
        const DWORD w = WaitForSingleObject(pi.hProcess, 150);
        const auto now = std::chrono::steady_clock::now();
        const uint64_t cur = safe_file_size(part_path);
        const double dt = std::chrono::duration<double>(now - t_prev).count();
        if (dt >= 0.25) {
            const double inst = (cur >= prev_bytes) ? static_cast<double>(cur - prev_bytes) / dt : 0.0;
            smooth_speed = smooth_speed > 0.0 ? (0.65 * smooth_speed + 0.35 * inst) : inst;
            t_prev = now;
            prev_bytes = cur;
        }
        update_progress(cur, smooth_speed);
        if (w == WAIT_OBJECT_0) {
            DWORD code = 1;
            GetExitCodeProcess(pi.hProcess, &code);
            exit_code = static_cast<int>(code);
            break;
        }
    }
    CloseHandle(pi.hProcess);
    CloseHandle(pi.hThread);
#else
    pid_t pid = fork();
    if (pid < 0) {
        std::lock_guard<std::mutex> lock(mu_);
        state_.status = "error";
        state_.error = "Failed to fork curl process";
        return;
    }
    if (pid == 0) {
        int err_fd = open(err_log_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (err_fd >= 0) {
            dup2(err_fd, STDERR_FILENO);
            close(err_fd);
        }
        int devnull = open("/dev/null", O_WRONLY);
        if (devnull >= 0) {
            dup2(devnull, STDOUT_FILENO);
            close(devnull);
        }
        const char* argv[] = {
            "curl",
            "-L",
            "-C", "-",
            "--fail",
            "--silent",
            "--show-error",
            "--output", part_path.c_str(),
            "--", url.c_str(),
            nullptr
        };
        execvp("curl", const_cast<char* const*>(argv));
        _exit(127);
    }

    while (true) {
        if (cancel_requested_.load(std::memory_order_acquire)) {
            cancelled = true;
            kill(pid, SIGTERM);
            for (int i = 0; i < 20; ++i) {
                int st = 0;
                if (waitpid(pid, &st, WNOHANG) == pid) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            kill(pid, SIGKILL);
            int st = 0;
            waitpid(pid, &st, 0);
            break;
        }
        int st = 0;
        const pid_t r = waitpid(pid, &st, WNOHANG);
        const auto now = std::chrono::steady_clock::now();
        const uint64_t cur = safe_file_size(part_path);
        const double dt = std::chrono::duration<double>(now - t_prev).count();
        if (dt >= 0.25) {
            const double inst = (cur >= prev_bytes) ? static_cast<double>(cur - prev_bytes) / dt : 0.0;
            smooth_speed = smooth_speed > 0.0 ? (0.65 * smooth_speed + 0.35 * inst) : inst;
            t_prev = now;
            prev_bytes = cur;
        }
        update_progress(cur, smooth_speed);
        if (r == pid) {
            if (WIFEXITED(st)) {
                exit_code = WEXITSTATUS(st);
            } else {
                exit_code = 1;
            }
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
    }
#endif

    std::string err_text;
    {
        std::ifstream ef(err_log_path);
        if (ef) {
            std::ostringstream oss;
            oss << ef.rdbuf();
            err_text = trim(oss.str());
        }
    }
    fs::remove(err_log_path, ec);

    if (cancelled) {
        if (remove_partial_on_cancel_.load(std::memory_order_acquire)) {
            fs::remove(part_path, ec);
        }
        std::lock_guard<std::mutex> lock(mu_);
        state_.status = "cancelled";
        state_.speed_bps = 0.0;
        state_.error = "Cancelled by user";
        return;
    }

    if (exit_code == 0 && fs::exists(part_path, ec)) {
        fs::rename(part_path, final_path, ec);
        if (ec) {
            std::lock_guard<std::mutex> lock(mu_);
            state_.status = "error";
            state_.speed_bps = 0.0;
            state_.error = "Failed to finalize file: " + ec.message();
            return;
        }
        const uint64_t final_sz = safe_file_size(final_path);
        std::lock_guard<std::mutex> lock(mu_);
        state_.status = "completed";
        state_.downloaded_bytes = final_sz;
        state_.total_bytes = final_sz;
        state_.speed_bps = 0.0;
        state_.pct = 100.0;
        state_.local_path = final_path;
        state_.error.clear();
        return;
    }

    std::lock_guard<std::mutex> lock(mu_);
    state_.status = "error";
    state_.speed_bps = 0.0;
    state_.error = err_text.empty()
                       ? ("curl exited with code " + std::to_string(exit_code))
                       : err_text;
}

json ModelDownloader::list_local_models() const {
    json files = json::array();
    json by_filename = json::object();

    auto add_file = [&](const fs::path& p, const std::string& source) {
        std::error_code ec;
        if (!fs::is_regular_file(p, ec)) return;
        const std::string fname = p.filename().string();
        if (!ends_with_ci(fname, ".gguf")) return;
        const uint64_t sz = safe_file_size(p);
        const std::string full = fs::weakly_canonical(p, ec).string();
        const std::string chosen_path = ec ? p.string() : full;
        json item = {
            {"filename", fname},
            {"path", chosen_path},
            {"size_bytes", sz},
            {"source", source},
        };
        files.push_back(item);
        if (!by_filename.contains(fname)) {
            by_filename[fname] = item;
        }
    };

    // 1. Primary models_dir
    std::error_code ec;
    if (fs::exists(models_dir_, ec) && fs::is_directory(models_dir_, ec)) {
        for (const auto& entry : fs::directory_iterator(models_dir_, ec)) {
            add_file(entry.path(), "models_dir");
        }
    }

    // 2. Also detect already-downloaded GGUFs in Hugging Face cache (~/.cache/huggingface/hub)
    const fs::path hf_hub = fs::path(user_home_dir()) / ".cache" / "huggingface" / "hub";
    if (fs::exists(hf_hub, ec) && fs::is_directory(hf_hub, ec)) {
        for (const auto& repo_dir : fs::directory_iterator(hf_hub, ec)) {
            if (!repo_dir.is_directory(ec)) continue;
            const fs::path snaps = repo_dir.path() / "snapshots";
            if (!fs::exists(snaps, ec) || !fs::is_directory(snaps, ec)) continue;
            for (const auto& rev : fs::directory_iterator(snaps, ec)) {
                if (!rev.is_directory(ec)) continue;
                for (const auto& f : fs::directory_iterator(rev.path(), ec)) {
                    add_file(f.path(), "hf_cache");
                }
            }
        }
    }

    return json{
        {"models_dir", models_dir_},
        {"files", files},
        {"by_filename", by_filename},
    };
}

json ModelDownloader::browse_directory(const std::string& dir) const {
    std::error_code ec;
    fs::path target;
    if (!dir.empty()) {
        target = fs::path(dir);
    } else if (fs::exists(models_dir_, ec) && fs::is_directory(models_dir_, ec)) {
        target = fs::path(models_dir_);
    } else {
        target = fs::path(user_home_dir());
    }

    if (!fs::exists(target, ec) || !fs::is_directory(target, ec)) {
        target = fs::path(user_home_dir());
    }
    const fs::path canon = fs::weakly_canonical(target, ec);
    if (!ec) target = canon;

    json entries = json::array();
    struct Entry {
        std::string name;
        std::string path;
        bool is_dir;
        uint64_t size_bytes;
    };
    std::vector<Entry> dirs;
    std::vector<Entry> ggufs;

    for (const auto& it : fs::directory_iterator(target, fs::directory_options::skip_permission_denied, ec)) {
        const std::string name = it.path().filename().string();
        if (name.empty() || name[0] == '.') continue; // skip dotfiles by default
        std::error_code iec;
        if (it.is_directory(iec)) {
            dirs.push_back(Entry{name, it.path().string(), true, 0});
        } else if (it.is_regular_file(iec) && ends_with_ci(name, ".gguf")) {
            ggufs.push_back(Entry{name, it.path().string(), false, safe_file_size(it.path())});
        }
    }
    auto by_name = [](const Entry& a, const Entry& b) { return a.name < b.name; };
    std::sort(dirs.begin(), dirs.end(), by_name);
    std::sort(ggufs.begin(), ggufs.end(), by_name);

    for (const auto& d : dirs) {
        entries.push_back({{"name", d.name}, {"path", d.path}, {"is_dir", true}, {"size_bytes", 0}});
    }
    for (const auto& f : ggufs) {
        entries.push_back({{"name", f.name}, {"path", f.path}, {"is_dir", false}, {"size_bytes", f.size_bytes}});
    }

    json shortcuts = json::array();
    shortcuts.push_back({{"label", "Models Folder"}, {"path", models_dir_}});
    shortcuts.push_back({{"label", "Home"}, {"path", user_home_dir()}});
    const fs::path hf_hub = fs::path(user_home_dir()) / ".cache" / "huggingface" / "hub";
    if (fs::exists(hf_hub, ec)) {
        shortcuts.push_back({{"label", "HF Cache"}, {"path", hf_hub.string()}});
    }

    const fs::path parent = target.has_parent_path() ? target.parent_path() : target;
    return json{
        {"current_dir", target.string()},
        {"parent_dir", parent.string()},
        {"shortcuts", shortcuts},
        {"entries", entries},
    };
}

} // namespace covas_app
