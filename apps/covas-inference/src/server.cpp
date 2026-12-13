#include "server.hpp"

#include <chrono>
#include <ctime>
#include <fstream>
#include <sstream>
#include <utility>

#include "embedded_assets.hpp"
#include "httplib.h"
#include "nlohmann/json.hpp"

#if defined(_WIN32)
#  include <windows.h>
#elif defined(__APPLE__)
#  include <mach/mach.h>
#  include <mach/vm_statistics.h>
#  include <unistd.h>
#elif defined(__unix__)
#  include <unistd.h>
#endif

namespace covas_app {
namespace {

using json = nlohmann::json;

double now_wall_s() {
    return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}

uint64_t read_total_ram_bytes() {
#if defined(_WIN32)
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st)) {
        return static_cast<uint64_t>(st.ullTotalPhys);
    }
#elif defined(_SC_PHYS_PAGES) && defined(_SC_PAGE_SIZE)
    const long pages = sysconf(_SC_PHYS_PAGES);
    const long psize = sysconf(_SC_PAGE_SIZE);
    if (pages > 0 && psize > 0) {
        return static_cast<uint64_t>(pages) * static_cast<uint64_t>(psize);
    }
#endif
    return 0;
}

uint64_t read_avail_ram_bytes() {
#if defined(_WIN32)
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st)) {
        return static_cast<uint64_t>(st.ullAvailPhys);
    }
#elif defined(__linux__)
    std::ifstream fh("/proc/meminfo");
    std::string line;
    while (std::getline(fh, line)) {
        if (line.rfind("MemAvailable:", 0) == 0) {
            std::istringstream iss(line.substr(13));
            uint64_t kb = 0;
            if (iss >> kb && kb > 0) {
                return kb * 1024ULL;
            }
        }
    }
#elif defined(__APPLE__)
    mach_port_t host_port = mach_host_self();
    vm_size_t page_size = 0;
    vm_statistics64_data_t vm_stats{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_page_size(host_port, &page_size) == KERN_SUCCESS &&
        host_statistics64(
            host_port, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm_stats), &count
        ) == KERN_SUCCESS) {
        const uint64_t avail_pages =
            static_cast<uint64_t>(vm_stats.free_count) +
            static_cast<uint64_t>(vm_stats.inactive_count) +
            static_cast<uint64_t>(vm_stats.purgeable_count);
        return avail_pages * static_cast<uint64_t>(page_size);
    }
#endif
    return 0;
}

std::string take_c_string(char* p) {
    if (!p) {
        return {};
    }
    std::string out(p);
    covas_string_free(p);
    return out;
}

std::string make_req_id(const char* prefix) {
    static std::atomic<uint64_t> counter{1};
    const uint64_t id = counter.fetch_add(1, std::memory_order_relaxed);
    return std::string(prefix) + "-" + std::to_string(static_cast<uint64_t>(std::time(nullptr))) + "-" + std::to_string(id);
}

void set_cors(httplib::Response& res) {
    res.set_header("Access-Control-Allow-Origin", "*");
    res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
    res.set_header("Access-Control-Allow-Headers", "Content-Type, Authorization");
}

} // namespace

struct AppServer::Impl {
    httplib::Server svr;
};

AppServer::AppServer(AppServerConfig cfg)
    : cfg_(std::move(cfg)),
      downloader_(cfg_.models_dir),
      started_at_(static_cast<int64_t>(std::time(nullptr))),
      impl_(std::make_unique<Impl>()) {}

AppServer::~AppServer() {
    stop();
}

void AppServer::push_log_event(const std::string& event_json) {
    {
        std::lock_guard<std::mutex> lock(log_mu_);
        ++log_seq_;
        log_history_.push_back(LogEntry{log_seq_, now_wall_s(), event_json});
        while (log_history_.size() > 250) {
            log_history_.pop_front();
        }
    }
    log_cv_.notify_all();
}

void AppServer::bump_metrics() {
    {
        std::lock_guard<std::mutex> lock(metrics_mu_);
        ++metrics_ver_;
    }
    metrics_cv_.notify_all();
}

static json make_error_payload(const std::string& err_msg, int& http_status_out) {
    const bool is_ctx_err =
        err_msg.find("exceeds context size") != std::string::npos ||
        err_msg.find("Context KV cache full") != std::string::npos;
    const bool is_bad_req =
        is_ctx_err ||
        err_msg.find("Invalid") != std::string::npos ||
        err_msg.find("invalid") != std::string::npos ||
        err_msg.find("must be") != std::string::npos ||
        err_msg.find("required") != std::string::npos;
    http_status_out = is_bad_req ? 400 : 500;
    json err_obj = {{"message", err_msg.empty() ? "Internal inference error" : err_msg}};
    if (is_ctx_err) {
        err_obj["type"] = "invalid_request_error";
        err_obj["code"] = "context_length_exceeded";
    } else if (is_bad_req) {
        err_obj["type"] = "invalid_request_error";
    } else {
        err_obj["type"] = "server_error";
    }
    return json{{"error", err_obj}};
}

bool AppServer::start_engine(const std::string& config_json, std::string& err_out) {
    // Validate model_path before unloading any currently running engine, and enrich with
    // catalog chat_template_patches / split_tokens when matching a known model filename.
    std::string effective_config_json = config_json;
    try {
        auto cfg_j = json::parse(config_json);
        const std::string mp = cfg_j.value("model_path", "");
        if (mp.empty()) {
            err_out = "model_path is required";
            return false;
        }
        std::error_code ec;
        if (!std::filesystem::is_regular_file(std::filesystem::path(mp), ec)) {
            err_out = "Model file not found: " + mp;
            return false;
        }
        const std::string fname = std::filesystem::path(mp).filename().string();
        try {
            const auto cat = json::parse(kEmbeddedModelProfilesJson);
            if (cat.contains("models") && cat["models"].is_object() && cat["models"].contains(fname)) {
                const auto& entry = cat["models"][fname];
                bool modified = false;
                if (!cfg_j.contains("chat_template_patches") && entry.contains("chat_template_patches")) {
                    cfg_j["chat_template_patches"] = entry["chat_template_patches"];
                    modified = true;
                }
                if (!cfg_j.contains("split_tokens") && entry.contains("split_tokens")) {
                    cfg_j["split_tokens"] = entry["split_tokens"];
                    modified = true;
                }
                if (modified) {
                    effective_config_json = cfg_j.dump();
                }
            }
        } catch (...) {}
    } catch (const std::exception& e) {
        err_out = std::string("Invalid engine config JSON: ") + e.what();
        return false;
    }

    std::lock_guard<std::mutex> lock(engine_mu_);
    // Release old engine first to free VRAM; clear metadata immediately so a failed load
    // never leaves stale model_id/config reported by /api/status.
    if (engine_) {
        engine_.reset();
        model_id_.clear();
        active_config_json_.clear();
        bump_metrics();
    }
    char* err = nullptr;
    covas_engine_t* raw = covas_engine_create(effective_config_json.c_str(), &err);
    if (!raw) {
        err_out = take_c_string(err);
        if (err_out.empty()) {
            err_out = "Failed to initialize native engine";
        }
        return false;
    }
    engine_ = std::shared_ptr<covas_engine_t>(raw, covas_engine_destroy);
    active_config_json_ = config_json;
    const std::string info_str = take_c_string(covas_engine_model_info_json(engine_.get()));
    try {
        model_id_ = json::parse(info_str).value("id", "default");
    } catch (...) {
        model_id_ = "default";
    }
    {
        std::lock_guard<std::mutex> llock(log_mu_);
        log_history_.clear();
    }
    bump_metrics();
    return true;
}

void AppServer::stop_engine() {
    std::lock_guard<std::mutex> lock(engine_mu_);
    if (engine_) {
        engine_.reset();
        model_id_.clear();
        active_config_json_.clear();
        bump_metrics();
    }
}

bool AppServer::engine_running() const {
    std::lock_guard<std::mutex> lock(engine_mu_);
    return engine_ != nullptr;
}

int AppServer::start() {
    covas_init_backend();
    auto& svr = impl_->svr;

    svr.Options(".*", [](const httplib::Request&, httplib::Response& res) {
        set_cors(res);
        res.status = 204;
    });

    // Serve embedded unified Launcher + Runtime Visualizer UI
    auto serve_ui = [](const httplib::Request&, httplib::Response& res) {
        res.set_content(kEmbeddedIndexHtml, "text/html; charset=utf-8");
    };
    svr.Get("/", serve_ui);
    svr.Get("/ui", serve_ui);

    auto serve_icon = [](const httplib::Request&, httplib::Response& res) {
        res.set_header("Cache-Control", "public, max-age=3600");
        res.set_content(reinterpret_cast<const char*>(kEmbeddedIconPngBytes), kEmbeddedIconPngSize, "image/png");
    };
    svr.Get("/favicon.png", serve_icon);
    svr.Get("/favicon.ico", serve_icon);

    // Hardware & model catalog API for Config UI
    svr.Get("/api/system", [this](const httplib::Request&, httplib::Response& res) {
        set_cors(res);
        json out;
        try {
            out["backend"] = json::parse(take_c_string(covas_backend_info_json()));
        } catch (...) {
            out["backend"] = json::object();
        }
        out["ram_total_bytes"] = read_total_ram_bytes();
        out["ram_available_bytes"] = read_avail_ram_bytes();
#if defined(__APPLE__) && defined(__aarch64__)
        out["unified_memory"] = true;
#else
        out["unified_memory"] = false;
#endif
        out["models_dir"] = downloader_.models_dir();
        try {
            out["model_catalog"] = json::parse(kEmbeddedModelProfilesJson);
        } catch (...) {
            out["model_catalog"] = json{{"schema_version", 1}, {"models", json::object()}};
        }
        res.set_content(out.dump(), "application/json");
    });

    // Model downloader & local GGUF discovery API
    svr.Get("/api/models/local", [this](const httplib::Request&, httplib::Response& res) {
        set_cors(res);
        res.set_content(downloader_.list_local_models().dump(), "application/json");
    });

    svr.Get("/api/models/download/status", [this](const httplib::Request&, httplib::Response& res) {
        set_cors(res);
        res.set_content(downloader_.status().to_json().dump(), "application/json");
    });

    svr.Post("/api/models/download", [this](const httplib::Request& req, httplib::Response& res) {
        set_cors(res);
        std::string filename;
        std::string url;
        uint64_t expected_bytes = 0;
        try {
            const auto j = json::parse(req.body);
            filename = j.value("filename", "");
            url = j.value("url", "");
            expected_bytes = j.value("expected_bytes", 0ULL);
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json{{"ok", false}, {"error", e.what()}}.dump(), "application/json");
            return;
        }
        if (url.empty() && !filename.empty()) {
            try {
                const auto cat = json::parse(kEmbeddedModelProfilesJson);
                if (cat.contains("models") && cat["models"].contains(filename)) {
                    const auto& m = cat["models"][filename];
                    url = m.value("url", "");
                    if (expected_bytes == 0) {
                        expected_bytes = m.value("weights_bytes", 0ULL);
                    }
                }
            } catch (...) {
            }
        }
        std::string err;
        if (!downloader_.start_download(filename, url, expected_bytes, err)) {
            res.status = 400;
            res.set_content(json{{"ok", false}, {"error", err}}.dump(), "application/json");
            return;
        }
        res.set_content(json{{"ok", true}, {"download", downloader_.status().to_json()}}.dump(), "application/json");
    });

    svr.Post("/api/models/download/cancel", [this](const httplib::Request& req, httplib::Response& res) {
        set_cors(res);
        bool remove_partial = false;
        if (!req.body.empty()) {
            try {
                remove_partial = json::parse(req.body).value("remove_partial", false);
            } catch (...) {
            }
        }
        const bool cancelled = downloader_.cancel_download(remove_partial);
        res.set_content(json{{"ok", true}, {"cancelled", cancelled}}.dump(), "application/json");
    });

    svr.Get("/api/fs/browse", [this](const httplib::Request& req, httplib::Response& res) {
        set_cors(res);
        const std::string dir = req.has_param("dir") ? req.get_param_value("dir") : "";
        res.set_content(downloader_.browse_directory(dir).dump(), "application/json");
    });

    svr.Post("/api/probe", [](const httplib::Request& req, httplib::Response& res) {
        set_cors(res);
        char* err = nullptr;
        std::string out = take_c_string(covas_probe_model_json(req.body.c_str(), &err));
        if (out.empty()) {
            const std::string emsg = take_c_string(err);
            res.status = 400;
            res.set_content(json{{"error", emsg.empty() ? "Probe failed" : emsg}}.dump(), "application/json");
            return;
        }
        res.set_content(out, "application/json");
    });

    svr.Get("/api/status", [this](const httplib::Request&, httplib::Response& res) {
        set_cors(res);
        std::lock_guard<std::mutex> lock(engine_mu_);
        json out = {
            {"running", engine_ != nullptr},
            {"host", cfg_.host},
            {"port", bound_port_},
            {"model_id", model_id_},
        };
        if (engine_) {
            try {
                out["model_info"] = json::parse(take_c_string(covas_engine_model_info_json(engine_.get())));
                out["profile"] = json::parse(take_c_string(covas_engine_profile_json(engine_.get())));
                out["kv_status"] = json::parse(take_c_string(covas_engine_kv_status_json(engine_.get())));
            } catch (...) {
            }
        }
        res.set_content(out.dump(), "application/json");
    });

    svr.Post("/api/start", [this](const httplib::Request& req, httplib::Response& res) {
        set_cors(res);
        std::string err;
        if (!start_engine(req.body, err)) {
            res.status = 400;
            res.set_content(json{{"ok", false}, {"error", err}}.dump(), "application/json");
            return;
        }
        res.set_content(json{{"ok", true}, {"model_id", model_id_}}.dump(), "application/json");
    });

    svr.Post("/api/stop", [this](const httplib::Request&, httplib::Response& res) {
        set_cors(res);
        stop_engine();
        res.set_content(json{{"ok", true}}.dump(), "application/json");
    });

    // OpenAI-compatible endpoints
    svr.Get("/health", [this](const httplib::Request&, httplib::Response& res) {
        set_cors(res);
        std::lock_guard<std::mutex> lock(engine_mu_);
        json j = {
            {"status", engine_ ? "ok" : "no_model"},
            {"model_loaded", engine_ != nullptr},
            {"model_id", engine_ ? json(model_id_) : json(nullptr)},
        };
        res.set_content(j.dump(), "application/json");
    });

    svr.Get("/v1/models", [this](const httplib::Request&, httplib::Response& res) {
        set_cors(res);
        std::lock_guard<std::mutex> lock(engine_mu_);
        json data = json::array();
        if (engine_) {
            data.push_back({
                {"id", model_id_},
                {"object", "model"},
                {"created", started_at_},
                {"owned_by", "covas-inference"},
                {"meta", json::parse(take_c_string(covas_engine_model_info_json(engine_.get())))},
            });
        }
        res.set_content(json{{"object", "list"}, {"data", data}}.dump(), "application/json");
    });

    svr.Get("/v1/models/profile", [this](const httplib::Request&, httplib::Response& res) {
        set_cors(res);
        std::lock_guard<std::mutex> lock(engine_mu_);
        if (!engine_) {
            res.status = 503;
            res.set_content(json{{"error", "No model loaded"}}.dump(), "application/json");
            return;
        }
        res.set_content(take_c_string(covas_engine_profile_json(engine_.get())), "application/json");
    });

    svr.Post("/v1/chat/completions", [this](const httplib::Request& req, httplib::Response& res) {
        set_cors(res);
        std::shared_ptr<covas_engine_t> eng;
        std::string mid;
        {
            std::lock_guard<std::mutex> lock(engine_mu_);
            eng = engine_;
            mid = model_id_;
        }
        if (!eng) {
            res.status = 503;
            res.set_content(json{{"error", {{"message", "No model loaded"}}}}.dump(), "application/json");
            return;
        }

        bool stream = false;
        bool include_usage = false;
        try {
            const auto j = json::parse(req.body);
            stream = j.value("stream", false);
            if (j.contains("stream_options") && j["stream_options"].is_object()) {
                include_usage = j["stream_options"].value("include_usage", false);
            }
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json{{"error", {{"message", e.what()}}}}.dump(), "application/json");
            return;
        }

        const std::string req_id = make_req_id("chatcmpl");
        const int64_t created = static_cast<int64_t>(std::time(nullptr));

        if (!stream) {
            char* err = nullptr;
            auto ev_cb = [](const char* ev_s, void* ud) {
                if (ev_s && ud) {
                    static_cast<AppServer*>(ud)->push_log_event(ev_s);
                }
            };
            const std::string out_str = take_c_string(
                covas_engine_chat(eng.get(), req.body.c_str(), nullptr, ev_cb, nullptr, this, &err)
            );
            bump_metrics();
            if (out_str.empty()) {
                const std::string err_msg = take_c_string(err);
                int status = 500;
                const json payload = make_error_payload(err_msg, status);
                res.status = status;
                res.set_content(payload.dump(), "application/json");
                return;
            }
            const auto out = json::parse(out_str);
            json openai = {
                {"id", req_id},
                {"object", "chat.completion"},
                {"created", created},
                {"model", mid},
                {"choices", json::array({
                    {
                        {"index", 0},
                        {"message", out.value("message", json::object())},
                        {"finish_reason", out.value("finish_reason", "stop")},
                    }
                })},
                {"usage", out.value("usage", json::object())},
                {"timings", out.value("timings", json::object())},
            };
            res.set_content(openai.dump(), "application/json");
            return;
        }

        // Streaming SSE chat completion
        const std::string req_body = req.body;
        res.set_chunked_content_provider(
            "text/event-stream",
            [this, eng, mid, req_id, created, include_usage, req_body](size_t, httplib::DataSink& sink) {
                auto send_sse = [&](const std::string& payload) {
                    const std::string frame = "data: " + payload + "\n\n";
                    sink.write(frame.data(), frame.size());
                };
                send_sse(json{
                    {"id", req_id},
                    {"object", "chat.completion.chunk"},
                    {"created", created},
                    {"model", mid},
                    {"choices", json::array({
                        {{"index", 0}, {"delta", {{"role", "assistant"}, {"content", ""}}}, {"finish_reason", nullptr}}
                    })},
                }.dump());

                struct StreamCtx {
                    AppServer* self;
                    httplib::DataSink* sink;
                    std::string req_id;
                    int64_t created;
                    std::string mid;
                } sctx{this, &sink, req_id, created, mid};

                auto d_cb = [](const char* d_s, void* ud) {
                    auto* c = static_cast<StreamCtx*>(ud);
                    if (!d_s || !c) return;
                    try {
                        const auto d = json::parse(d_s);
                        json delta = json::object();
                        if (d.contains("content")) delta["content"] = d["content"];
                        if (d.contains("reasoning_content")) delta["reasoning_content"] = d["reasoning_content"];
                        if (d.contains("tool_call")) {
                            const auto& tc = d["tool_call"];
                            delta["tool_calls"] = json::array({
                                {
                                    {"index", tc.value("index", 0)},
                                    {"id", tc.value("id", "")},
                                    {"type", "function"},
                                    {"function", {{"name", tc.value("name", "")}, {"arguments", tc.value("arguments", "")}}},
                                }
                            });
                        }
                        const std::string frame = "data: " + json{
                            {"id", c->req_id},
                            {"object", "chat.completion.chunk"},
                            {"created", c->created},
                            {"model", c->mid},
                            {"choices", json::array({{{"index", 0}, {"delta", delta}, {"finish_reason", nullptr}}})},
                        }.dump() + "\n\n";
                        c->sink->write(frame.data(), frame.size());
                    } catch (...) {
                    }
                };
                auto e_cb = [](const char* ev_s, void* ud) {
                    auto* c = static_cast<StreamCtx*>(ud);
                    if (ev_s && c) {
                        c->self->push_log_event(ev_s);
                    }
                };

                char* err = nullptr;
                const std::string out_str = take_c_string(
                    covas_engine_chat(eng.get(), req_body.c_str(), d_cb, e_cb, nullptr, &sctx, &err)
                );
                bump_metrics();
                if (!out_str.empty()) {
                    const auto out = json::parse(out_str);
                    send_sse(json{
                        {"id", req_id},
                        {"object", "chat.completion.chunk"},
                        {"created", created},
                        {"model", mid},
                        {"choices", json::array({
                            {{"index", 0}, {"delta", json::object()}, {"finish_reason", out.value("finish_reason", "stop")}}
                        })},
                    }.dump());
                    if (include_usage) {
                        send_sse(json{
                            {"id", req_id},
                            {"object", "chat.completion.chunk"},
                            {"created", created},
                            {"model", mid},
                            {"choices", json::array()},
                            {"usage", out.value("usage", json::object())},
                        }.dump());
                    }
                } else {
                    const std::string err_msg = take_c_string(err);
                    int status = 500;
                    send_sse(make_error_payload(err_msg, status).dump());
                }
                const std::string done = "data: [DONE]\n\n";
                sink.write(done.data(), done.size());
                sink.done();
                return false;
            }
        );
    });

    svr.Post("/v1/completions", [this](const httplib::Request& req, httplib::Response& res) {
        set_cors(res);
        std::shared_ptr<covas_engine_t> eng;
        std::string mid;
        {
            std::lock_guard<std::mutex> lock(engine_mu_);
            eng = engine_;
            mid = model_id_;
        }
        if (!eng) {
            res.status = 503;
            res.set_content(json{{"error", {{"message", "No model loaded"}}}}.dump(), "application/json");
            return;
        }
        bool stream = false;
        bool include_usage = false;
        try {
            const auto j = json::parse(req.body);
            stream = j.value("stream", false);
            if (j.contains("stream_options") && j["stream_options"].is_object()) {
                include_usage = j["stream_options"].value("include_usage", false);
            }
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json{{"error", {{"message", e.what()}, {"type", "invalid_request_error"}}}}.dump(), "application/json");
            return;
        }

        const std::string req_id = make_req_id("cmpl");
        const int64_t created = static_cast<int64_t>(std::time(nullptr));

        if (!stream) {
            char* err = nullptr;
            auto e_cb = [](const char* ev_s, void* ud) {
                if (ev_s && ud) static_cast<AppServer*>(ud)->push_log_event(ev_s);
            };
            const std::string out_str = take_c_string(
                covas_engine_complete(eng.get(), req.body.c_str(), nullptr, e_cb, nullptr, this, &err)
            );
            bump_metrics();
            if (out_str.empty()) {
                const std::string err_msg = take_c_string(err);
                int status = 500;
                const json payload = make_error_payload(err_msg, status);
                res.status = status;
                res.set_content(payload.dump(), "application/json");
                return;
            }
            const auto out = json::parse(out_str);
            json choice = {
                {"text", out.value("text", "")},
                {"index", 0},
                {"finish_reason", out.value("finish_reason", "stop")},
            };
            if (out.contains("logprobs") && !out["logprobs"].is_null()) {
                choice["logprobs"] = out["logprobs"];
            }
            res.set_content(json{
                {"id", req_id},
                {"object", "text_completion"},
                {"created", created},
                {"model", mid},
                {"choices", json::array({choice})},
                {"usage", out.value("usage", json::object())},
            }.dump(), "application/json");
            return;
        }

        const std::string req_body = req.body;
        res.set_chunked_content_provider(
            "text/event-stream",
            [this, eng, mid, req_id, created, include_usage, req_body](size_t, httplib::DataSink& sink) {
                auto send_sse = [&](const std::string& payload) {
                    const std::string frame = "data: " + payload + "\n\n";
                    sink.write(frame.data(), frame.size());
                };
                struct TextStreamCtx {
                    AppServer* self;
                    std::function<void(const std::string&)> send;
                    std::string req_id;
                    int64_t created;
                    std::string mid;
                } sctx{this, send_sse, req_id, created, mid};

                auto d_cb = [](const char* dj, void* ud) {
                    auto* c = static_cast<TextStreamCtx*>(ud);
                    if (!dj || !c) return;
                    try {
                        const auto d = json::parse(dj);
                        const std::string txt = d.value("text", d.value("content", ""));
                        if (!txt.empty()) {
                            c->send(json{
                                {"id", c->req_id},
                                {"object", "text_completion"},
                                {"created", c->created},
                                {"model", c->mid},
                                {"choices", json::array({
                                    {{"text", txt}, {"index", 0}, {"finish_reason", nullptr}}
                                })},
                            }.dump());
                        }
                    } catch (...) {}
                };
                auto e_cb = [](const char* ev_s, void* ud) {
                    auto* c = static_cast<TextStreamCtx*>(ud);
                    if (ev_s && c) c->self->push_log_event(ev_s);
                };

                char* err = nullptr;
                const std::string out_str = take_c_string(
                    covas_engine_complete(eng.get(), req_body.c_str(), d_cb, e_cb, nullptr, &sctx, &err)
                );
                bump_metrics();
                if (!out_str.empty()) {
                    const auto out = json::parse(out_str);
                    send_sse(json{
                        {"id", req_id},
                        {"object", "text_completion"},
                        {"created", created},
                        {"model", mid},
                        {"choices", json::array({
                            {{"text", ""}, {"index", 0}, {"finish_reason", out.value("finish_reason", "stop")}}
                        })},
                    }.dump());
                    if (include_usage) {
                        send_sse(json{
                            {"id", req_id},
                            {"object", "text_completion"},
                            {"created", created},
                            {"model", mid},
                            {"choices", json::array()},
                            {"usage", out.value("usage", json::object())},
                        }.dump());
                    }
                } else {
                    const std::string err_msg = take_c_string(err);
                    int status = 500;
                    send_sse(make_error_payload(err_msg, status).dump());
                }
                const std::string done = "data: [DONE]\n\n";
                sink.write(done.data(), done.size());
                sink.done();
                return false;
            }
        );
    });

    svr.Post("/v1/tokenize", [this](const httplib::Request& req, httplib::Response& res) {
        set_cors(res);
        std::shared_ptr<covas_engine_t> eng;
        { std::lock_guard<std::mutex> lock(engine_mu_); eng = engine_; }
        if (!eng) { res.status = 503; return; }
        char* err = nullptr;
        const std::string out = take_c_string(covas_engine_tokenize_json(eng.get(), req.body.c_str(), &err));
        if (out.empty()) {
            res.status = 400;
            res.set_content(json{{"error", take_c_string(err)}}.dump(), "application/json");
            return;
        }
        res.set_content(out, "application/json");
    });

    svr.Post("/v1/detokenize", [this](const httplib::Request& req, httplib::Response& res) {
        set_cors(res);
        std::shared_ptr<covas_engine_t> eng;
        { std::lock_guard<std::mutex> lock(engine_mu_); eng = engine_; }
        if (!eng) { res.status = 503; return; }
        char* err = nullptr;
        const std::string out = take_c_string(covas_engine_detokenize_json(eng.get(), req.body.c_str(), &err));
        if (out.empty()) {
            res.status = 400;
            res.set_content(json{{"error", take_c_string(err)}}.dump(), "application/json");
            return;
        }
        res.set_content(out, "application/json");
    });

    svr.Get("/v1/kv/status", [this](const httplib::Request&, httplib::Response& res) {
        set_cors(res);
        std::shared_ptr<covas_engine_t> eng;
        { std::lock_guard<std::mutex> lock(engine_mu_); eng = engine_; }
        if (!eng) { res.status = 503; return; }
        res.set_content(take_c_string(covas_engine_kv_status_json(eng.get())), "application/json");
    });

    svr.Post("/v1/kv/clear", [this](const httplib::Request& req, httplib::Response& res) {
        set_cors(res);
        std::shared_ptr<covas_engine_t> eng;
        { std::lock_guard<std::mutex> lock(engine_mu_); eng = engine_; }
        if (!eng) { res.status = 503; return; }
        int32_t seq_id = -1;
        std::string th;
        if (!req.body.empty()) {
            try {
                const auto j = json::parse(req.body);
                if (j.contains("seq_id") && !j["seq_id"].is_null()) seq_id = j["seq_id"].get<int32_t>();
                if (j.contains("task_hash") && j["task_hash"].is_string()) th = j["task_hash"].get<std::string>();
            } catch (...) {}
        }
        covas_engine_kv_clear(eng.get(), seq_id, th.empty() ? nullptr : th.c_str());
        bump_metrics();
        res.set_content(take_c_string(covas_engine_kv_status_json(eng.get())), "application/json");
    });

    svr.Post("/v1/kv/prune", [this](const httplib::Request& req, httplib::Response& res) {
        set_cors(res);
        std::shared_ptr<covas_engine_t> eng;
        { std::lock_guard<std::mutex> lock(engine_mu_); eng = engine_; }
        if (!eng) { res.status = 503; return; }
        const std::string out = take_c_string(
            covas_engine_kv_prune_json(eng.get(), req.body.empty() ? "{}" : req.body.c_str())
        );
        bump_metrics();
        res.set_content(out, "application/json");
    });

    svr.Get("/v1/metrics", [this](const httplib::Request&, httplib::Response& res) {
        set_cors(res);
        std::shared_ptr<covas_engine_t> eng;
        { std::lock_guard<std::mutex> lock(engine_mu_); eng = engine_; }
        if (!eng) { res.status = 503; return; }
        res.set_content(take_c_string(covas_engine_metrics_json(eng.get())), "application/json");
    });

    svr.Post("/v1/metrics/reset", [this](const httplib::Request&, httplib::Response& res) {
        set_cors(res);
        std::shared_ptr<covas_engine_t> eng;
        { std::lock_guard<std::mutex> lock(engine_mu_); eng = engine_; }
        if (!eng) { res.status = 503; return; }
        covas_engine_metrics_reset(eng.get());
        bump_metrics();
        res.set_content(take_c_string(covas_engine_metrics_json(eng.get())), "application/json");
    });

    svr.Get("/v1/metrics/stream", [this](const httplib::Request&, httplib::Response& res) {
        set_cors(res);
        res.set_header("Cache-Control", "no-cache");
        res.set_header("X-Accel-Buffering", "no");
        res.set_chunked_content_provider(
            "text/event-stream",
            [this](size_t, httplib::DataSink& sink) {
                uint64_t last_ver = 0;
                auto send_snapshot = [&]() -> bool {
                    std::shared_ptr<covas_engine_t> eng;
                    {
                        std::lock_guard<std::mutex> lock(engine_mu_);
                        eng = engine_;
                    }
                    std::string snap;
                    if (eng) {
                        snap = take_c_string(covas_engine_metrics_json(eng.get()));
                    }
                    if (!snap.empty()) {
                        const std::string frame =
                            "id: " + std::to_string(last_ver) + "\nevent: metrics\ndata: " + snap + "\n\n";
                        return sink.write(frame.data(), frame.size());
                    }
                    constexpr char kConn[] = ": connected\n\n";
                    return sink.write(kConn, sizeof(kConn) - 1);
                };
                if (!send_snapshot()) return false;
                while (running_.load(std::memory_order_relaxed)) {
                    std::unique_lock<std::mutex> lk(metrics_mu_);
                    const bool changed = metrics_cv_.wait_for(
                        lk, std::chrono::seconds(10), [&]() { return metrics_ver_ != last_ver || !running_; }
                    );
                    if (!running_) break;
                    if (!changed) {
                        constexpr char kKa[] = ": keepalive\n\n";
                        if (!sink.write(kKa, sizeof(kKa) - 1)) break;
                        continue;
                    }
                    last_ver = metrics_ver_;
                    lk.unlock();
                    if (!send_snapshot()) break;
                }
                sink.done();
                return false;
            }
        );
    });

    svr.Get("/v1/logs/stream", [this](const httplib::Request&, httplib::Response& res) {
        set_cors(res);
        res.set_header("Cache-Control", "no-cache");
        res.set_header("X-Accel-Buffering", "no");
        res.set_chunked_content_provider(
            "text/event-stream",
            [this](size_t, httplib::DataSink& sink) {
                constexpr char kConn[] = ": connected\n\n";
                if (!sink.write(kConn, sizeof(kConn) - 1)) {
                    sink.done();
                    return false;
                }
                uint64_t last_seq = 0;
                while (running_.load(std::memory_order_relaxed)) {
                    std::vector<LogEntry> batch;
                    {
                        std::unique_lock<std::mutex> lk(log_mu_);
                        log_cv_.wait_for(lk, std::chrono::seconds(10), [&]() {
                            return log_seq_ > last_seq || !running_;
                        });
                        if (!running_) break;
                        for (const auto& e : log_history_) {
                            if (e.seq > last_seq) {
                                batch.push_back(e);
                            }
                        }
                        if (!batch.empty()) {
                            last_seq = batch.back().seq;
                        }
                    }
                    if (batch.empty()) {
                        constexpr char kKa[] = ": keepalive\n\n";
                        if (!sink.write(kKa, sizeof(kKa) - 1)) break;
                        continue;
                    }
                    for (const auto& e : batch) {
                        json payload = {
                            {"seq", e.seq},
                            {"timestamp", e.timestamp},
                            {"level", "INFO"},
                            {"logger", "covas_native"},
                            {"message", ""},
                        };
                        try {
                            payload["event"] = json::parse(e.event_json);
                        } catch (...) {
                            payload["message"] = e.event_json;
                        }
                        const std::string frame =
                            "id: " + std::to_string(e.seq) + "\nevent: log\ndata: " + payload.dump() + "\n\n";
                        if (!sink.write(frame.data(), frame.size())) {
                            sink.done();
                            return false;
                        }
                    }
                }
                sink.done();
                return false;
            }
        );
    });

    if (!cfg_.initial_engine_config_json.empty()) {
        std::string err;
        start_engine(cfg_.initial_engine_config_json, err);
    }

    if (cfg_.port == 0) {
        bound_port_ = svr.bind_to_any_port(cfg_.host);
        if (bound_port_ <= 0) {
            return -1;
        }
    } else {
        if (!svr.bind_to_port(cfg_.host, cfg_.port)) {
            return -1;
        }
        bound_port_ = cfg_.port;
    }

    running_.store(true, std::memory_order_relaxed);
    server_thread_ = std::thread([this]() { impl_->svr.listen_after_bind(); });
    return bound_port_;
}

void AppServer::stop() {
    if (running_.exchange(false)) {
        log_cv_.notify_all();
        metrics_cv_.notify_all();
        impl_->svr.stop();
        if (server_thread_.joinable()) {
            server_thread_.join();
        }
    }
    stop_engine();
}

} // namespace covas_app
