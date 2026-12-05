#pragma once

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/// Opaque handle to a loaded model + context + sampler.
typedef struct llama_wrapper_handle llama_wrapper_handle_t;

/// Callback invoked for each generated token piece.
/// @param piece  UTF-8 bytes of the token (not NUL-terminated, use piece_len).
///               A multi-byte character may be split across two pieces.
/// @param piece_len  Length of piece in bytes.
/// @param user_data  Opaque pointer passed to llama_wrapper_generate.
/// @return  Return false to stop generation early, true to continue.
typedef bool (*llama_token_callback)(const char * piece, size_t piece_len, void * user_data);

/// Callback for llama.cpp / ggml log lines (warnings and errors only).
/// May be called from any thread. `text` is NUL-terminated.
typedef void (*llama_wrapper_log_callback)(int32_t level, const char * text);

/// Error codes returned by llama_wrapper_generate (all negative).
enum {
    LLAMA_WRAPPER_ERR_INVALID_ARGS   = -10,
    LLAMA_WRAPPER_ERR_NO_MEMORY_CTX  = -11,
    LLAMA_WRAPPER_ERR_TOKENIZE       = -12,
    LLAMA_WRAPPER_ERR_MALLOC         = -13,
    LLAMA_WRAPPER_ERR_TOKENIZE_FILL  = -14,
    LLAMA_WRAPPER_ERR_PROMPT_TOO_LONG = -15,
    LLAMA_WRAPPER_ERR_DECODE_PROMPT  = -16,
    LLAMA_WRAPPER_ERR_DECODE_TOKEN   = -17,
    LLAMA_WRAPPER_ERR_ABORTED        = -18,
    // Multimodal (llama_wrapper_*_mmproj, llama_wrapper_*_mm)
    LLAMA_WRAPPER_ERR_MMPROJ_LOAD    = -20, // mtmd_init_from_file failed
    LLAMA_WRAPPER_ERR_NO_VISION      = -21, // the mmproj has no vision encoder
    LLAMA_WRAPPER_ERR_NO_MMPROJ      = -22, // generate_mm called without a loaded mmproj
    LLAMA_WRAPPER_ERR_BITMAP         = -23, // couldn't create an image bitmap
    LLAMA_WRAPPER_ERR_MM_TOKENIZE    = -24, // mtmd_tokenize failed (marker/image count mismatch or bad image)
    LLAMA_WRAPPER_ERR_MM_EVAL        = -25, // image encode or prompt decode failed
    // Embedding (RAG) via llama_wrapper_embed
    LLAMA_WRAPPER_ERR_EMBED_INVALID  = -40, // bad arguments (NULL handle/texts/out, n_texts <= 0, out_dim <= 0, NULL text)
    LLAMA_WRAPPER_ERR_EMBED_TOKENIZE = -41, // couldn't tokenize an input text
    LLAMA_WRAPPER_ERR_EMBED_DECODE   = -42, // decode failed or no pooled embedding produced
    LLAMA_WRAPPER_ERR_EMBED_DIM      = -43, // model embedding dim != out_dim
};

/// Why the most recent generation stopped (Build 4: decode failures
/// used to be reported as success; the end reason is the truth).
enum {
    LLAMA_WRAPPER_END_NONE         = 0,
    LLAMA_WRAPPER_END_EOG          = 1, // end-of-generation token sampled
    LLAMA_WRAPPER_END_MAX_TOKENS   = 2, // hit the caller's max_tokens
    LLAMA_WRAPPER_END_CTX_FULL     = 3, // context/KV full (incl. clamped cap)
    LLAMA_WRAPPER_END_CALLBACK     = 4, // token callback asked to stop
    LLAMA_WRAPPER_END_ABORTED      = 5, // llama_wrapper_request_abort
    LLAMA_WRAPPER_END_DECODE_ERROR = 6, // llama_decode failed mid-generation
};

/// Timings of the most recent llama_wrapper_generate(_mm) call.
typedef struct llama_wrapper_perf {
    int32_t n_prompt_tokens;  // tokens in the prompt (including image tokens)
    int32_t n_prompt_reused;  // of those, served from the KV cache (not decoded)
    double  prompt_ms;        // time decoding the non-reused prompt tokens
    int32_t n_generated;      // tokens generated
    double  gen_ms;           // time spent generating them
    int32_t end_reason;       // LLAMA_WRAPPER_END_* of the last generate
    int32_t last_decode_rc;   // raw llama_decode rc when end_reason is
                              // DECODE_ERROR or CTX_FULL, else 0
    int32_t max_tokens_eff;   // max_tokens after the n_ctx clamp
    int32_t n_ctx;            // context size of the handle
    int32_t n_ubatch;         // ubatch size of the handle
} llama_wrapper_perf_t;

/// Route llama.cpp/ggml warnings and errors to `callback` (NULL restores stderr).
void llama_wrapper_set_log_callback(llama_wrapper_log_callback callback);

/// Build 11 diagnostics (PersonaSpike): this target's ggml build
/// identity + the ggml_tensor layout it was compiled with (ggml
/// version/commit, GGML_MAX_NAME, sizeof(struct ggml_tensor), field
/// offsets). The process links TWO ggml copies — this one
/// (GGML_MAX_NAME=64) and CSDiffusion's (160) — whose tensor layouts
/// differ; PersonaSpike logs both diag strings side by side as
/// dual-ggml evidence (see sdw_ggml_diag on the CSDiffusion side).
const char * llama_wrapper_ggml_diag(void);

/// Progress callback for model loading: progress in [0, 1].
/// Invoked from the thread running llama_wrapper_init as tensors load.
typedef void (*llama_wrapper_load_progress_fn)(float progress, void * user_data);

/// Set the load-progress callback fired during the next
/// llama_wrapper_init (NULL clears it). Set it immediately before init;
/// loads are serialized on the caller's queue, so no locking is needed.
void llama_wrapper_set_load_progress(llama_wrapper_load_progress_fn fn, void * user_data);

/// The user's CPU-cores choice: a fixed thread count for contexts
/// created after this call, or 0 for auto (the performance-core count,
/// the fastest setting). Applies at the next llama_wrapper_init.
void llama_wrapper_set_threads(int32_t n);

/// Micro-batch size for contexts created after this call (chat path
/// only). 0 = the built-in default (512). Smaller values shrink the
/// Metal/CPU compute buffer — the logits term alone is
/// n_ubatch × n_vocab × 4 B (~297 MiB at 512 for a 151k vocab).
/// Applies at the next llama_wrapper_init.
void llama_wrapper_set_ubatch(int32_t n);

/// True when the loaded handle's KV cache is Q8_0 (Metal path);
/// false when context creation fell back to an F16 cache (which
/// costs ~+270 MiB at 4096 ctx on a 36-layer model). Build 4.
bool llama_wrapper_kv_is_q8(const llama_wrapper_handle_t * handle);

/// GPU layer override for contexts created after this call (Build 6).
/// -1 (the default) keeps the built-in behaviour: all layers on Metal
/// when the device supports it, else CPU. 0 forces a CPU load — no
/// Metal buffers are allocated for the weights at all, which removes
/// the Metal residency-set wiring from the load peak on memory-tight
/// tiers (slower generation, but the load fits). n > 0 offloads
/// exactly n layers. Applies at the next llama_wrapper_init.
void llama_wrapper_set_gpu_layers(int32_t n);

/// Load-stage callback (Build 6): fired synchronously from inside
/// llama_wrapper_init at each sub-stage boundary, so the caller can
/// bracket a death inside the load path (Build 5 died inside init on
/// a 4 GB device and no existing log line could say where). Set it
/// immediately before init; loads are serialized on the caller's
/// queue, so no locking is needed.
enum {
    LLAMA_WRAPPER_STAGE_INIT_BEGIN   = 0, // init entered, nothing allocated yet
    LLAMA_WRAPPER_STAGE_MODEL_LOADED = 1, // llama_model_load_from_file returned
    LLAMA_WRAPPER_STAGE_CTX_BEGIN    = 2, // about to create the context (KV + compute)
    LLAMA_WRAPPER_STAGE_CTX_CREATED  = 3, // context created (incl. any F16 retry)
    LLAMA_WRAPPER_STAGE_INIT_DONE    = 4, // sampler chain built; init is returning
};
typedef void (*llama_wrapper_stage_fn)(int32_t stage, void * user_data);
void llama_wrapper_set_stage_callback(llama_wrapper_stage_fn fn, void * user_data);

/// The auto thread count on this device, for resolving an "Auto" choice.
int32_t llama_wrapper_default_threads_count(void);

/// Load a GGUF model and create a context.
/// @param model_path  Absolute path to the .gguf file.
/// @param context_size  Context window in tokens (e.g. 4096). 0 = 4096.
/// @return  Handle on success, NULL on failure (details go to the log callback).
llama_wrapper_handle_t * llama_wrapper_init(const char * model_path, int32_t context_size);

/// Context window size (tokens) of a loaded handle.
int32_t llama_wrapper_n_ctx(const llama_wrapper_handle_t * handle);

/// CPU threads used for generation (the device's performance-core count).
int32_t llama_wrapper_n_threads(const llama_wrapper_handle_t * handle);

/// Timings of the last llama_wrapper_generate call (all zero before the first).
/// Call on the same thread/queue as generate.
llama_wrapper_perf_t llama_wrapper_last_perf(const llama_wrapper_handle_t * handle);

/// Number of tokens `text` tokenizes to (with BOS if the model adds one),
/// or a negative error code.
int32_t llama_wrapper_count_tokens(const llama_wrapper_handle_t * handle, const char * text);

/// Format a conversation with the model's built-in chat template
/// (falls back to ChatML if the model has none / an unsupported one).
/// @param roles     Array of n_msg role strings ("system", "user", "assistant").
/// @param contents  Array of n_msg message strings.
/// @param buf       Output buffer (may be NULL when buf_len is 0).
/// @return  Number of bytes of the formatted prompt (excluding NUL). If this is
///          >= buf_len, re-call with a larger buffer. Negative on failure.
int32_t llama_wrapper_format_chat(
    const llama_wrapper_handle_t * handle,
    const char * const * roles,
    const char * const * contents,
    size_t n_msg,
    char * buf,
    int32_t buf_len);

/// Generate text from a prompt. The prompt must fit in the context window;
/// generation stops early (without error) when the context fills up.
/// KV-cache entries for the longest prefix shared with the previous call
/// (its prompt + generated tokens) are reused, so in a chat only the new turn
/// is decoded.
/// Must not be called concurrently on the same handle.
/// @param handle  Handle from llama_wrapper_init.
/// @param prompt  UTF-8 prompt text (NUL-terminated), already chat-formatted.
/// @param max_tokens  Maximum new tokens to generate.
/// @param callback  Called with each generated token piece. May be NULL.
/// @param user_data  Passed through to callback.
/// @return  Number of tokens generated (>= 0), or a LLAMA_WRAPPER_ERR_* code.
int32_t llama_wrapper_generate(
    llama_wrapper_handle_t * handle,
    const char * prompt,
    int32_t max_tokens,
    llama_token_callback callback,
    void * user_data);

// --- Multimodal (vision) via llama.cpp's mtmd ------------------------------
//
// A vision model is a normal GGUF plus an "mmproj" GGUF (image encoder +
// projector). The mmproj is not mmapped: its weights are read into RAM, so
// load it lazily (first image) and free it when memory is tight.

/// Load (or reload) the mmproj for this model. CPU only, P-core threads, no
/// warm-up encode. `max_image_tokens` caps image tokens for dynamic-resolution
/// encoders (Qwen-VL etc.); <= 0 means 256. Fixed-size encoders ignore it.
/// @return 0 on success, LLAMA_WRAPPER_ERR_MMPROJ_LOAD, or
///         LLAMA_WRAPPER_ERR_NO_VISION (the mmproj is unloaded again).
int32_t llama_wrapper_load_mmproj(llama_wrapper_handle_t * handle, const char * mmproj_path, int32_t max_image_tokens);

/// Bitmask of the loaded mmproj's inputs: 1 = vision, 2 = audio.
/// 0 if no mmproj is loaded, -1 for an invalid handle.
int32_t llama_wrapper_mmproj_caps(const llama_wrapper_handle_t * handle);

/// Free the mmproj (no-op if none is loaded). Images already decoded stay in
/// the KV cache as embeddings, so this is safe right after generate_mm.
void llama_wrapper_unload_mmproj(llama_wrapper_handle_t * handle);

/// Number of tokens (text + image) `prompt` with these images takes in the
/// context, or a negative error code. Requires a loaded mmproj. Arguments as
/// for llama_wrapper_generate_mm.
int32_t llama_wrapper_count_tokens_mm(
    const llama_wrapper_handle_t * handle,
    const char * prompt,
    const uint8_t * const * images_rgb,
    const int32_t * widths,
    const int32_t * heights,
    int32_t n_images);

/// Like llama_wrapper_generate, for a prompt with images. `prompt` is already
/// chat-formatted and contains the media marker "<__media__>" once per image,
/// in order. images_rgb[i] is packed RGB (3 bytes per pixel, no padding),
/// widths[i] x heights[i] pixels. Requires a loaded mmproj.
/// The KV cache is cleared first (no prefix reuse with images yet), and is
/// not reusable by the next llama_wrapper_generate either: that call starts
/// from scratch.
/// @return  Number of tokens generated (>= 0), or a LLAMA_WRAPPER_ERR_* code.
int32_t llama_wrapper_generate_mm(
    llama_wrapper_handle_t * handle,
    const char * prompt,
    const uint8_t * const * images_rgb,
    const int32_t * widths,
    const int32_t * heights,
    int32_t n_images,
    int32_t max_tokens,
    llama_token_callback callback,
    void * user_data);

/// Ask an in-flight llama_wrapper_generate to stop as soon as possible.
/// Safe to call from any thread. The flag is cleared at the start of each generate.
void llama_wrapper_request_abort(llama_wrapper_handle_t * handle);

// --- Embedding (RAG) --------------------------------------------------------
//
// A separate handle for an embedding model (e.g. BGE-small). It is a
// different model with a different vocab from the chat model, so it must
// never share a context with it. The handle is freed with llama_wrapper_free.

/// Load an embedding model: context with embeddings=true, MEAN pooling.
/// @param context_size  Per-sequence context window in tokens (e.g. 512).
///   The context holds up to 8 sequences at once (see llama_wrapper_embed),
///   so the total context is 8 × context_size. 0 = 512.
/// @return  Handle on success, NULL on failure.
llama_wrapper_handle_t * llama_wrapper_embed_init(const char * model_path, int32_t context_size);

/// Embedding dimension (n_embd) of an embedding handle, or 0 for an invalid handle.
int32_t llama_wrapper_embed_dim(const llama_wrapper_handle_t * handle);

/// Embed `n_texts` strings into `out` (n_texts * out_dim floats, row-major).
/// Texts are grouped into sub-batches (at most 8 texts / 2048 tokens each)
/// and each sub-batch goes through ONE llama_decode with one sequence per
/// text, so the pooled (MEAN) embedding of each text attends only to its own
/// tokens. This is the batched form of the old one-decode-per-text loop:
/// same vectors up to floating-point summation order, far fewer graph
/// launches and wider matmuls. Texts longer than the per-sequence context
/// are truncated. The caller L2-normalises if it needs cosine = dot.
/// Must not be called concurrently on the same handle.
/// @return  0 on success, or a LLAMA_WRAPPER_ERR_EMBED_* code.
int32_t llama_wrapper_embed(
    llama_wrapper_handle_t * handle,
    const char * const * texts,
    int32_t n_texts,
    float * out,
    int32_t out_dim);

/// Free all resources associated with a handle.
/// Must not be called while llama_wrapper_generate is running on it.
void llama_wrapper_free(llama_wrapper_handle_t * handle);

/// Returns true if the model was loaded with Metal GPU acceleration.
/// True when the device supports MTLGPUFamilyApple7 (A14+/M-series) and
/// default.metallib is present in the app bundle; false on the CPU path.
bool llama_wrapper_uses_metal(const llama_wrapper_handle_t * handle);

/// P0-7: runtime Metal availability for the llama.cpp backend. Returns 1 when
/// Metal inference can be used (A14+/M-series GPU family AND default.metallib
/// in the app bundle), 0 otherwise. Always 0 on hosts without Metal.
int perotta_metal_supported(void);

#ifdef __cplusplus
}
#endif
