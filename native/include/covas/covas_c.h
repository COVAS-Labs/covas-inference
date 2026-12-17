#pragma once

#include <stdint.h>

#if defined(COVAS_STATIC)
#  define COVAS_C_API
#elif defined(_WIN32)
#  if defined(COVAS_BUILDING_SHARED)
#    define COVAS_C_API __declspec(dllexport)
#  else
#    define COVAS_C_API __declspec(dllimport)
#  endif
#else
#  define COVAS_C_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct covas_engine covas_engine_t;
typedef struct covas_cancel_token covas_cancel_token_t;

/// Streaming callbacks invoked on the inference thread.
/// `delta_json` / `event_json` are valid only for the duration of the callback.
typedef void (*covas_delta_cb)(const char* delta_json, void* user_data);
typedef void (*covas_event_cb)(const char* event_json, void* user_data);

/// Free any heap-allocated string returned by `covas_*` functions (including `*err_out`).
COVAS_C_API void covas_string_free(char* str);

/// Initialize native ggml/llama backends (idempotent).
COVAS_C_API void covas_init_backend(void);

/// Set native log level: 0=error, 1=warn, 2=info, 3=debug.
COVAS_C_API void covas_set_log_level(int32_t level);

/// Embedded catalog JSON. The returned pointer is static and must not be freed.
COVAS_C_API const char* covas_model_catalog_json(void);

/// Return JSON describing available backends and GPU/CPU devices. Caller must `covas_string_free`.
COVAS_C_API char* covas_backend_info_json(void);

/// Run the hardware-independent model/KV/decay probe from JSON config (`{"model_path": "...", ...}`).
/// Returns JSON profile string (caller frees) or NULL on error (details in `*err_out`).
COVAS_C_API char* covas_probe_model_json(const char* config_json, char** err_out);

/// Create an inference engine from JSON config (`{"model_path": "...", "n_ctx": 16384, ...}`).
/// Returns opaque engine handle or NULL on error (details in `*err_out`).
COVAS_C_API covas_engine_t* covas_engine_create(const char* config_json, char** err_out);

/// Destroy an engine and release all VRAM/RAM KV caches and model weights.
COVAS_C_API void covas_engine_destroy(covas_engine_t* engine);

/// Cancellation token for aborting in-flight prefill or generation.
COVAS_C_API covas_cancel_token_t* covas_cancel_create(void);
COVAS_C_API void covas_cancel_trigger(covas_cancel_token_t* token);
COVAS_C_API void covas_cancel_reset(covas_cancel_token_t* token);
COVAS_C_API void covas_cancel_destroy(covas_cancel_token_t* token);

/// Run a chat completion (OpenAI-style JSON request).
/// Optional `on_delta` and `on_event` stream incremental token deltas and KV/PP/TG events.
/// Returns final JSON response (caller frees) or NULL on error (details in `*err_out`).
COVAS_C_API char* covas_engine_chat(
    covas_engine_t* engine,
    const char* request_json,
    covas_delta_cb on_delta,
    covas_event_cb on_event,
    covas_cancel_token_t* cancel_token,
    void* user_data,
    char** err_out
);

/// Run a raw text completion (OpenAI-style JSON request).
COVAS_C_API char* covas_engine_complete(
    covas_engine_t* engine,
    const char* request_json,
    covas_delta_cb on_delta,
    covas_event_cb on_event,
    covas_cancel_token_t* cancel_token,
    void* user_data,
    char** err_out
);

/// Inspection, KV cache management, metrics, and tokenization. Caller frees returned strings.
COVAS_C_API char* covas_engine_model_info_json(covas_engine_t* engine);
COVAS_C_API char* covas_engine_profile_json(covas_engine_t* engine);
COVAS_C_API char* covas_engine_kv_status_json(covas_engine_t* engine);
/// Clear KV cache: pass `seq_id >= 0` for one slot, non-empty `task_hash` for one task,
/// or `seq_id = -1, task_hash = NULL` to clear everything.
COVAS_C_API void  covas_engine_kv_clear(covas_engine_t* engine, int32_t seq_id, const char* task_hash);
COVAS_C_API char* covas_engine_kv_prune_json(covas_engine_t* engine, const char* prune_json);
COVAS_C_API char* covas_engine_metrics_json(covas_engine_t* engine);
COVAS_C_API void  covas_engine_metrics_reset(covas_engine_t* engine);
COVAS_C_API char* covas_engine_tokenize_json(covas_engine_t* engine, const char* req_json, char** err_out);
COVAS_C_API char* covas_engine_detokenize_json(covas_engine_t* engine, const char* req_json, char** err_out);

#ifdef __cplusplus
}
#endif
