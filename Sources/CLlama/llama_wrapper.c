// Minimal C wrapper around llama.cpp for LocalhostAI.
// Exposes: init (load GGUF), chat formatting, token counting, generate
// (token-by-token callback), abort, free, and vision input through mtmd
// (load/unload mmproj, generate_mm). See MULTIMODAL.md.
// Layers are offloaded to Metal when perotta_metal_supported() says so (A14+
// with default.metallib in the bundle; see metal_detect.m); otherwise CPU.

#include "llama_wrapper.h"
#include "llama.h"
// mtmd types stay inside this file; Swift only sees llama_wrapper.h.
#include "mtmd.h"
#include "mtmd-helper.h"

#include <stdlib.h>
#include <stddef.h>
#include <string.h>
#include <stdio.h>
#include <stdatomic.h>
#include <pthread.h>
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

// Embedding sub-batch limits (see llama_wrapper_init_impl). Grouping is by
// TOKEN budget, not text count: one 512-token text fills a quarter of a
// sub-batch, four ~250-token chunks fill one. The caller (Swift) may pass
// any number of texts; this function splits them into sub-batches itself.
#define LLAMA_WRAPPER_EMBED_MAX_SEQS 8
#define LLAMA_WRAPPER_EMBED_MAX_TOKENS 2048

struct llama_wrapper_handle {
    struct llama_model   * model;
    struct llama_context * ctx;
    struct llama_sampler * sampler;
    const struct llama_vocab * vocab;
    atomic_bool abort_requested;

    // Tokens whose K/V are currently in the context's memory (sequence 0), in
    // position order. Lets the next generate() skip re-decoding the shared
    // prefix (system prompt + earlier turns) instead of clearing everything.
    llama_token * cached_tokens;
    int32_t       n_cached;
    int32_t       cached_cap;

    // Vision encoder + projector (mmproj), NULL until llama_wrapper_load_mmproj.
    mtmd_context * mctx;

    // P0-7: true when the model was loaded with Metal GPU offload
    // (n_gpu_layers > 0 on a Metal-capable device with default.metallib).
    bool used_metal;

    // Build 4: true when the KV cache really is Q8_0; false when
    // context creation fell back to F16 (silently +270 MiB at 4096).
    bool kv_q8;

    llama_wrapper_perf_t last_perf;
};

// --- Logging ---------------------------------------------------------------

static _Atomic(llama_wrapper_log_callback) g_log_callback = NULL;
static _Atomic int32_t g_last_log_level = 0;

static void llama_wrapper_log_trampoline(enum ggml_log_level level, const char * text, void * user_data) {
    (void) user_data;
    llama_wrapper_log_callback cb = atomic_load(&g_log_callback);
    if (!cb || !text) return;

    // Continuation lines inherit the level of the line they continue.
    int32_t effective = (int32_t) level;
    if (level == GGML_LOG_LEVEL_CONT) {
        effective = atomic_load(&g_last_log_level);
    } else {
        atomic_store(&g_last_log_level, (int32_t) level);
    }

    // Only forward warnings and errors — INFO/DEBUG is hundreds of lines per load.
    if (effective >= GGML_LOG_LEVEL_WARN && effective != GGML_LOG_LEVEL_CONT) {
        cb(effective, text);
        return;
    }
    // Build 4: also forward the INFO lines that state real buffer
    // sizes (KV cache, compute buffer, working set) — the on-disk
    // run log needs the measured numbers, not estimates.
    if (effective == GGML_LOG_LEVEL_INFO &&
        (strstr(text, "buffer size") || strstr(text, "compute buffer") ||
         strstr(text, "KV buffer") || strstr(text, "kv_cache") ||
         strstr(text, "MaxWorkingSet") || strstr(text, "residency"))) {
        cb(effective, text);
    }
}

void llama_wrapper_set_log_callback(llama_wrapper_log_callback callback) {
    atomic_store(&g_log_callback, callback);
    llama_log_set(callback ? llama_wrapper_log_trampoline : NULL, NULL);
    // mtmd/clip log separately (NULL restores their stderr default).
    mtmd_helper_log_set(callback ? llama_wrapper_log_trampoline : NULL, NULL);
}

const char * llama_wrapper_ggml_diag(void) {
    // Build 11: same field order as CSDiffusion's sdw_ggml_diag() so
    // the two run-log lines diff cleanly.
    static char buf[512];
    snprintf(buf, sizeof(buf),
             "target=CLlama ggml_version=%s ggml_commit=%s GGML_MAX_NAME=%d "
             "sizeof(ggml_tensor)=%zu offsetof(name)=%zu offsetof(op)=%zu "
             "offsetof(src)=%zu offsetof(buffer)=%zu offsetof(data)=%zu "
             "offsetof(ne)=%zu offsetof(nb)=%zu",
             ggml_version(), ggml_commit(), GGML_MAX_NAME,
             sizeof(struct ggml_tensor),
             offsetof(struct ggml_tensor, name),
             offsetof(struct ggml_tensor, op),
             offsetof(struct ggml_tensor, src),
             offsetof(struct ggml_tensor, buffer),
             offsetof(struct ggml_tensor, data),
             offsetof(struct ggml_tensor, ne),
             offsetof(struct ggml_tensor, nb));
    return buf;
}

// --- Load progress (P0-8: real progress bar) --------------------------------

static llama_wrapper_load_progress_fn g_load_progress_fn = NULL;
static void * g_load_progress_ud = NULL;

void llama_wrapper_set_load_progress(llama_wrapper_load_progress_fn fn, void * user_data) {
    g_load_progress_fn = fn;
    g_load_progress_ud = user_data;
}

// Shim installed as llama_model_params.progress_callback: forwards to the
// callback registered above. Always returns true (loading continues;
// cancellation is handled by the caller's generation guards).
static bool llama_wrapper_load_progress_shim(float progress, void * user_data) {
    (void)user_data;
    if (g_load_progress_fn) {
        g_load_progress_fn(progress, g_load_progress_ud);
    }
    return true;
}

// --- Init / free -----------------------------------------------------------

static pthread_once_t g_backend_once = PTHREAD_ONCE_INIT;

static void llama_wrapper_backend_init(void) {
    llama_backend_init();
}

// Number of performance cores (A15: 2, M1/M2 iPad: 4). Matches llama.cpp's
// own default on Apple (common_cpu_get_num_physical_cores). ggml's default of 4
// threads puts work on the slow efficiency cores, and every op waits at a
// barrier for its slowest thread.
static int32_t llama_wrapper_default_threads(void) {
    int32_t n = 0;
#if defined(__APPLE__)
    size_t len = sizeof(n);
    if (sysctlbyname("hw.perflevel0.physicalcpu", &n, &len, NULL, 0) != 0 || n <= 0) {
        len = sizeof(n);
        if (sysctlbyname("hw.physicalcpu", &n, &len, NULL, 0) != 0) n = 0;
    }
#endif
    if (n <= 0) n = 4;
    if (n > 8) n = 8;
    return n;
}

// The user's CPU-cores choice from Settings: 0 = auto (the default
// above). Set before llama_wrapper_init; read once per context, like
// the load-progress callback, so a change applies at the next load.
static int32_t g_thread_override = 0;

void llama_wrapper_set_threads(int32_t n) {
    g_thread_override = n > 0 ? n : 0;
}

int32_t llama_wrapper_default_threads_count(void) {
    return llama_wrapper_default_threads();
}

// Build 4: ubatch override for memory-tight tiers (see header).
static int32_t g_ubatch_override = 0;

void llama_wrapper_set_ubatch(int32_t n) {
    g_ubatch_override = n > 0 ? n : 0;
}

// Build 6: GPU-layer override + load-stage callback (see header).
// -1 = built-in behaviour (all layers on Metal when supported).
static int32_t g_gpu_layers_override = -1;

void llama_wrapper_set_gpu_layers(int32_t n) {
    g_gpu_layers_override = n >= 0 ? n : -1;
}

static llama_wrapper_stage_fn g_stage_fn = NULL;
static void * g_stage_ud = NULL;

void llama_wrapper_set_stage_callback(llama_wrapper_stage_fn fn, void * user_data) {
    g_stage_fn = fn;
    g_stage_ud = user_data;
}

static void llama_wrapper_stage(int32_t stage) {
    if (g_stage_fn) {
        g_stage_fn(stage, g_stage_ud);
    }
}

bool llama_wrapper_kv_is_q8(const llama_wrapper_handle_t * handle) {
    if (!handle) return false;
    return handle->kv_q8;
}

// Forward declaration: defined in the Tokenization section below.
static int32_t llama_wrapper_tokenize_alloc(
    const llama_wrapper_handle_t * handle, const char * text, llama_token ** out_tokens);

static bool llama_wrapper_abort_cb(void * data) {
    struct llama_wrapper_handle * h = (struct llama_wrapper_handle *) data;
    return h && atomic_load(&h->abort_requested);
}

llama_wrapper_handle_t * llama_wrapper_init_impl(
    const char * model_path, int32_t context_size, bool embeddings, enum llama_pooling_type pooling) {
    if (!model_path) return NULL;

    pthread_once(&g_backend_once, llama_wrapper_backend_init);

    llama_wrapper_handle_t * h = (llama_wrapper_handle_t *) calloc(1, sizeof(*h));
    if (!h) return NULL;
    atomic_init(&h->abort_requested, false);

    llama_wrapper_stage(LLAMA_WRAPPER_STAGE_INIT_BEGIN);

    // --- Load model ---
    struct llama_model_params mparams = llama_model_default_params();
    // P0-7 Metal: offload all layers when running on A14+/M-series with
    // default.metallib present in the bundle; otherwise stay on CPU.
    // perotta_metal_supported() is 0 on hosts without Metal (incl. Linux),
    // so non-Apple builds are unaffected.
    // Build 6: a tier may override the layer count (0 = CPU load on the
    // compact tier — no Metal weight buffers, no residency-set wiring).
    const bool want_metal = perotta_metal_supported() != 0;
    mparams.n_gpu_layers = g_gpu_layers_override >= 0
        ? g_gpu_layers_override
        : (want_metal ? 99 : 0);
    h->used_metal = mparams.n_gpu_layers > 0;
    // load_mode stays LLAMA_LOAD_MODE_AUTO (= mmap). On iOS, mmapped weights are
    // clean file-backed pages, so they weigh less in the jetsam footprint than
    // a full read into malloc'd memory. Don't use mlock: iOS may refuse it, and
    // wired pages make jetsam kills more likely on 4 GB devices.
    // P0-8: real load progress — llama.cpp calls this per tensor/file as
    // the model loads; the shim forwards to the Swift-registered callback.
    mparams.progress_callback = llama_wrapper_load_progress_shim;
    mparams.progress_callback_user_data = NULL;

    h->model = llama_model_load_from_file(model_path, mparams);
    if (!h->model) {
        free(h);
        return NULL;
    }
    llama_wrapper_stage(LLAMA_WRAPPER_STAGE_MODEL_LOADED);

    h->vocab = llama_model_get_vocab(h->model);

    // --- Create context ---
    struct llama_context_params cparams = llama_context_default_params();
    if (embeddings) {
        // Embedding contexts run MANY texts in one llama_decode: each text is
        // its own sequence (seq_id), so the context needs one per-sequence
        // slot per text in a sub-batch, and one ubatch big enough for the
        // whole sub-batch at once — non-causal attention requires every token
        // of the decode in a single ubatch (llama-context.cpp asserts
        // n_ubatch >= n_tokens_all for non-causal models). `context_size`
        // is the PER-SEQUENCE budget (512 for BGE); the total context is
        // that times the sequence count. n_ctx_seq (= n_ctx / n_seq_max)
        // is what caps a single text's length. The compute buffer scales
        // with n_ubatch; 2048 tokens of a 33M encoder is tens of MB, safe
        // next to a loaded chat model even on 4 GB devices.
        const uint32_t per_seq = context_size > 0 ? (uint32_t) context_size : 512;
        cparams.n_seq_max = LLAMA_WRAPPER_EMBED_MAX_SEQS;
        cparams.n_ctx = per_seq * LLAMA_WRAPPER_EMBED_MAX_SEQS;
        cparams.n_batch = LLAMA_WRAPPER_EMBED_MAX_TOKENS;
        cparams.n_ubatch = LLAMA_WRAPPER_EMBED_MAX_TOKENS;
    } else {
        cparams.n_ctx = context_size > 0 ? (uint32_t) context_size : 4096;
        // 512/512 suits CPU prompt processing; a larger ubatch mostly grows the
        // compute buffer (RAM) without making the CPU path faster.
        // Build 4: a tier may cap the ubatch (phone tier uses 256) —
        // the compute buffer's logits term is n_ubatch × n_vocab × 4 B.
        cparams.n_batch = 512;
        cparams.n_ubatch = g_ubatch_override > 0 && g_ubatch_override < 512
            ? (uint32_t) g_ubatch_override : 512;
    }
    const int32_t n_threads = g_thread_override > 0
        ? (g_thread_override > 8 ? 8 : g_thread_override)
        : llama_wrapper_default_threads();
    cparams.n_threads = n_threads;
    cparams.n_threads_batch = n_threads;
    // KV cache: on the Metal path it is Q8_0 with flash attention forced
    // on (a quantised V cache requires it) — halving the cache's RAM
    // (~220 MiB at 4,096 ctx for the chat models) is the margin that keeps
    // a big model plus a long chat under the jetsam ceiling on 4 GB
    // devices. On CPU the cache stays F16 with flash attention AUTO:
    // q8_0 is no faster there and sometimes slower (see PERFORMANCE.md).
    const bool want_q8_kv = !embeddings && h->used_metal;
    if (want_q8_kv) {
        cparams.type_k = GGML_TYPE_Q8_0;
        cparams.type_v = GGML_TYPE_Q8_0;
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    }
    cparams.abort_callback = llama_wrapper_abort_cb;
    cparams.abort_callback_data = h;
    // Embedding contexts extract pooled embeddings instead of sampling.
    cparams.embeddings = embeddings;
    cparams.pooling_type = pooling;

    llama_wrapper_stage(LLAMA_WRAPPER_STAGE_CTX_BEGIN);
    h->ctx = llama_init_from_model(h->model, cparams);
    h->kv_q8 = h->ctx != NULL && want_q8_kv;
    if (!h->ctx && want_q8_kv) {
        // No device/model combination may turn a working load into a
        // failed one: retry once with the F16 cache and AUTO attention.
        // Build 4: kv_q8 stays false so the caller can see (and log)
        // that the bigger F16 cache is what got allocated.
        cparams.type_k = GGML_TYPE_F16;
        cparams.type_v = GGML_TYPE_F16;
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
        h->ctx = llama_init_from_model(h->model, cparams);
    }
    if (!h->ctx) {
        llama_model_free(h->model);
        free(h);
        return NULL;
    }
    llama_wrapper_stage(LLAMA_WRAPPER_STAGE_CTX_CREATED);

    h->cached_cap = (int32_t) llama_n_ctx(h->ctx);
    h->cached_tokens = (llama_token *) malloc(sizeof(llama_token) * (size_t) h->cached_cap);
    if (!h->cached_tokens) {
        llama_free(h->ctx);
        llama_model_free(h->model);
        free(h);
        return NULL;
    }
    h->n_cached = 0;

    if (embeddings) {
        // Embedding handles never sample; no sampler chain needed.
        llama_wrapper_stage(LLAMA_WRAPPER_STAGE_INIT_DONE);
        return h;
    }

    // --- Sampler chain: (top-k prefilter) -> penalties -> top-k -> top-p -> min-p -> temp -> dist ---
    struct llama_sampler_chain_params schain_params = llama_sampler_chain_default_params();
    h->sampler = llama_sampler_chain_init(schain_params);
    if (!h->sampler) {
        free(h->cached_tokens);
        llama_free(h->ctx);
        llama_model_free(h->model);
        free(h);
        return NULL;
    }
    // Mild repetition penalty: small models (0.5B-3B) loop easily without it.
    // The penalty sampler does a hash lookup for every candidate, i.e. the
    // whole vocabulary (151k for Qwen3) on every token. These settings only
    // ever lower the logits of the <= penalty_last_n distinct recent tokens,
    // so the final top 40 always lies within the pre-penalty top
    // (40 + penalty_last_n). Prefiltering to that keeps the result identical
    // (barring exact logit ties at the cut) while the penalty pass touches
    // 104 candidates instead of the vocabulary. Keep the three numbers in step.
    enum { SAMPLER_TOP_K = 40, SAMPLER_PENALTY_LAST_N = 64 };
    llama_sampler_chain_add(h->sampler, llama_sampler_init_top_k(SAMPLER_TOP_K + SAMPLER_PENALTY_LAST_N));
    llama_sampler_chain_add(h->sampler, llama_sampler_init_penalties(
        llama_vocab_n_tokens(h->vocab), SAMPLER_PENALTY_LAST_N, 1.1f, 0.0f, 0.0f));
    llama_sampler_chain_add(h->sampler, llama_sampler_init_top_k(SAMPLER_TOP_K));
    llama_sampler_chain_add(h->sampler, llama_sampler_init_top_p(0.9f, 1));
    llama_sampler_chain_add(h->sampler, llama_sampler_init_min_p(0.05f, 1));
    llama_sampler_chain_add(h->sampler, llama_sampler_init_temp(0.7f));
    llama_sampler_chain_add(h->sampler, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));

    llama_wrapper_stage(LLAMA_WRAPPER_STAGE_INIT_DONE);
    return h;
}

llama_wrapper_handle_t * llama_wrapper_init(const char * model_path, int32_t context_size) {
    return llama_wrapper_init_impl(model_path, context_size, false, LLAMA_POOLING_TYPE_NONE);
}

llama_wrapper_handle_t * llama_wrapper_embed_init(const char * model_path, int32_t context_size) {
    return llama_wrapper_init_impl(model_path, context_size > 0 ? context_size : 512,
                                   true, LLAMA_POOLING_TYPE_MEAN);
}

int32_t llama_wrapper_embed_dim(const llama_wrapper_handle_t * handle) {
    if (!handle || !handle->model) return 0;
    return (int32_t) llama_model_n_embd(handle->model);
}

int32_t llama_wrapper_embed(
    llama_wrapper_handle_t * handle,
    const char * const * texts,
    int32_t n_texts,
    float * out,
    int32_t out_dim) {

    if (!handle || !handle->ctx || !handle->model || !texts || n_texts <= 0 || !out || out_dim <= 0) {
        return LLAMA_WRAPPER_ERR_EMBED_INVALID;
    }
    const int32_t n_embd = (int32_t) llama_model_n_embd(handle->model);
    if (n_embd != out_dim) return LLAMA_WRAPPER_ERR_EMBED_DIM;
    // Do NOT require a KV-cache memory object here. Non-causal embedding
    // architectures (the BERT family — BGE-small included) have no KV cache
    // by design: llama_model::create_memory() returns NULL for them, and
    // llama_context::decode() forwards to encode() in that case. Requiring
    // non-NULL memory made every BGE embed fail with -40 even though the
    // model had loaded fine and its dimension checked out. The
    // llama_memory_clear() call below stays correct for both kinds of
    // model: clearing a NULL memory is a safe no-op in llama.cpp.
    llama_memory_t mem = llama_get_memory(handle->ctx);
    // Per-sequence budget: the total context is per-seq * n_seq_max, so a
    // single text may use at most its own slot. Chunks are ~250 tokens and
    // queries are short, so truncation is a safety net, not the normal path.
    const int32_t n_seq_max = (int32_t) llama_n_seq_max(handle->ctx);
    const int32_t n_ctx_seq = n_seq_max > 0
        ? (int32_t) llama_n_ctx(handle->ctx) / n_seq_max
        : (int32_t) llama_n_ctx(handle->ctx);

    // Texts are grouped into sub-batches (<= MAX_SEQS texts, <= MAX_TOKENS
    // tokens) and each sub-batch goes through ONE llama_decode with one
    // sequence per text. The old code decoded one text per llama_decode:
    // 812 separate graph launches, each with its own scheduler reserve and
    // thread-barrier synchronisation, and matmuls too small to use the CPU
    // well. Batching keeps the same per-text pooled embeddings (each
    // sequence attends only to its own tokens; MEAN pooling is per-seq) —
    // the vectors are identical up to floating-point summation order — while
    // amortising the fixed per-decode cost and widening the matmuls.
    int32_t i = 0;
    while (i < n_texts) {
        // --- Tokenize the next group (greedy by token budget) ---
        llama_token * group_tokens[LLAMA_WRAPPER_EMBED_MAX_SEQS];
        int32_t group_lens[LLAMA_WRAPPER_EMBED_MAX_SEQS];
        int32_t group_count = 0;
        int32_t group_total = 0;
        int32_t rc = 0;
        for (; group_count < LLAMA_WRAPPER_EMBED_MAX_SEQS && i + group_count < n_texts; group_count++) {
            const char * text = texts[i + group_count];
            if (!text) { rc = LLAMA_WRAPPER_ERR_EMBED_INVALID; break; }
            llama_token * tokens = NULL;
            int32_t n_tokens = llama_wrapper_tokenize_alloc(handle, text, &tokens);
            if (n_tokens < 0) { rc = LLAMA_WRAPPER_ERR_EMBED_TOKENIZE; break; }
            if (n_tokens > n_ctx_seq) n_tokens = n_ctx_seq;
            if (group_count > 0 && group_total + n_tokens > LLAMA_WRAPPER_EMBED_MAX_TOKENS) {
                // Would overflow this sub-batch: leave this text for the next one.
                free(tokens);
                break;
            }
            group_tokens[group_count] = tokens;
            group_lens[group_count] = n_tokens;
            group_total += n_tokens;
        }
        if (rc != 0) {
            for (int32_t k = 0; k < group_count; k++) free(group_tokens[k]);
            return rc;
        }
        if (group_count == 0) {
            // A single text longer than the whole token budget cannot happen
            // (each text is truncated to n_ctx_seq <= MAX_TOKENS), so this is
            // unreachable; guard anyway to avoid an infinite loop.
            return LLAMA_WRAPPER_ERR_EMBED_INVALID;
        }

        // --- One decode for the whole group ---
        struct llama_batch batch = llama_batch_init(group_total, 0, n_seq_max);
        int32_t pos = 0;
        for (int32_t s = 0; s < group_count; s++) {
            for (int32_t t = 0; t < group_lens[s]; t++) {
                batch.token[pos] = group_tokens[s][t];
                batch.pos[pos] = t;              // positions restart per sequence
                batch.n_seq_id[pos] = 1;
                batch.seq_id[pos][0] = s;        // this token belongs to sequence s
                batch.logits[pos] = 1;            // all tokens are outputs (embeddings)
                pos++;
            }
        }
        batch.n_tokens = group_total;
        llama_memory_clear(mem, true);
        rc = llama_decode(handle->ctx, batch);
        llama_batch_free(batch);
        if (rc != 0) {
            for (int32_t k = 0; k < group_count; k++) free(group_tokens[k]);
            llama_memory_clear(mem, true);
            return LLAMA_WRAPPER_ERR_EMBED_DECODE;
        }
        for (int32_t s = 0; s < group_count; s++) {
            float * emb = llama_get_embeddings_seq(handle->ctx, s);
            if (!emb) {
                for (int32_t k = 0; k < group_count; k++) free(group_tokens[k]);
                llama_memory_clear(mem, true);
                return LLAMA_WRAPPER_ERR_EMBED_DECODE;
            }
            memcpy(out + (size_t) (i + s) * (size_t) out_dim, emb, sizeof(float) * (size_t) out_dim);
        }
        for (int32_t k = 0; k < group_count; k++) free(group_tokens[k]);
        i += group_count;
    }
    return 0;
}

void llama_wrapper_free(llama_wrapper_handle_t * handle) {
    if (!handle) return;
    llama_wrapper_unload_mmproj(handle); // before the model it was created from
    if (handle->sampler) llama_sampler_free(handle->sampler);
    if (handle->ctx) llama_free(handle->ctx);
    if (handle->model) llama_model_free(handle->model);
    free(handle->cached_tokens);
    free(handle);
}

int32_t llama_wrapper_n_threads(const llama_wrapper_handle_t * handle) {
    if (!handle || !handle->ctx) return 0;
    return llama_n_threads(handle->ctx);
}

llama_wrapper_perf_t llama_wrapper_last_perf(const llama_wrapper_handle_t * handle) {
    llama_wrapper_perf_t empty = {0};
    return handle ? handle->last_perf : empty;
}

int32_t llama_wrapper_n_ctx(const llama_wrapper_handle_t * handle) {
    if (!handle || !handle->ctx) return 0;
    return (int32_t) llama_n_ctx(handle->ctx);
}

void llama_wrapper_request_abort(llama_wrapper_handle_t * handle) {
    if (!handle) return;
    atomic_store(&handle->abort_requested, true);
}

bool llama_wrapper_uses_metal(const llama_wrapper_handle_t * handle) {
    if (!handle) return false;
    return handle->used_metal;
}

// --- Tokenization / chat formatting ---------------------------------------

// Tokenizes `text` into a newly malloc'd array. Returns token count (> 0) and
// sets *out_tokens, or a negative LLAMA_WRAPPER_ERR_* code.
static int32_t llama_wrapper_tokenize_alloc(
    const llama_wrapper_handle_t * handle, const char * text, llama_token ** out_tokens) {

    *out_tokens = NULL;
    const int32_t text_len = (int32_t) strlen(text);

    // With a NULL/0 buffer llama_tokenize returns the NEGATED number of tokens
    // required. (The previous code treated that negative value as failure, so
    // every generation returned -12 before decoding anything.)
    int32_t n_needed = llama_tokenize(handle->vocab, text, text_len, NULL, 0, true, true);
    if (n_needed == INT32_MIN) return LLAMA_WRAPPER_ERR_TOKENIZE;
    if (n_needed < 0) n_needed = -n_needed;
    if (n_needed == 0) return LLAMA_WRAPPER_ERR_TOKENIZE;

    llama_token * tokens = (llama_token *) malloc(sizeof(llama_token) * (size_t) n_needed);
    if (!tokens) return LLAMA_WRAPPER_ERR_MALLOC;

    int32_t n_tokens = llama_tokenize(handle->vocab, text, text_len, tokens, n_needed, true, true);
    if (n_tokens <= 0) {
        free(tokens);
        return LLAMA_WRAPPER_ERR_TOKENIZE_FILL;
    }

    *out_tokens = tokens;
    return n_tokens;
}

int32_t llama_wrapper_count_tokens(const llama_wrapper_handle_t * handle, const char * text) {
    if (!handle || !text) return LLAMA_WRAPPER_ERR_INVALID_ARGS;
    llama_token * tokens = NULL;
    int32_t n = llama_wrapper_tokenize_alloc(handle, text, &tokens);
    free(tokens);
    return n;
}

int32_t llama_wrapper_format_chat(
    const llama_wrapper_handle_t * handle,
    const char * const * roles,
    const char * const * contents,
    size_t n_msg,
    char * buf,
    int32_t buf_len) {

    if (!handle || !roles || !contents || n_msg == 0) return LLAMA_WRAPPER_ERR_INVALID_ARGS;

    struct llama_chat_message * msgs =
        (struct llama_chat_message *) malloc(sizeof(struct llama_chat_message) * n_msg);
    if (!msgs) return LLAMA_WRAPPER_ERR_MALLOC;
    for (size_t i = 0; i < n_msg; i++) {
        msgs[i].role = roles[i] ? roles[i] : "user";
        msgs[i].content = contents[i] ? contents[i] : "";
    }

    // Model's own template (NULL => llama.cpp uses ChatML). If the model ships a
    // Jinja template llama.cpp doesn't recognise, fall back to ChatML.
    const char * tmpl = llama_model_chat_template(handle->model, NULL);
    int32_t res = llama_chat_apply_template(tmpl, msgs, n_msg, true, buf, buf_len);
    if (res < 0 && tmpl != NULL) {
        res = llama_chat_apply_template("chatml", msgs, n_msg, true, buf, buf_len);
    }
    // llama_chat_apply_template does not NUL-terminate; do it when there is room.
    if (res >= 0 && buf && res < buf_len) {
        buf[res] = '\0';
    }

    free(msgs);
    return res;
}

// --- Generation ------------------------------------------------------------

// Samples up to max_tokens tokens after the prompt has been decoded, feeding
// each one back.
// n_past < 0 (text prompts): llama.cpp assigns positions (seq_pos_max + 1),
//   and every decoded token is appended to cached_tokens for prefix reuse.
// n_past >= 0 (image prompts): tokens go at explicit positions from n_past,
//   because with M-RoPE the next position isn't the number of tokens in
//   memory. cached_tokens is not touched (n_cached stays 0).
static int32_t llama_wrapper_sample_loop(
    llama_wrapper_handle_t * handle,
    llama_memory_t mem,
    int32_t max_tokens,
    bool ctx_capped,
    llama_pos n_past,
    int64_t t_gen_start,
    llama_token_callback callback,
    void * user_data) {

    const bool track_cache = n_past < 0;
    int32_t n_generated = 0;
    char stack_piece[256];
    // Build 4: record WHY generation ends; decode failures and aborts
    // return negative codes (pre-Build-4 they returned the token
    // count, so a Metal failure looked like success and triggered a
    // second full generation on a possibly poisoned context).
    handle->last_perf.end_reason = LLAMA_WRAPPER_END_NONE;
    handle->last_perf.last_decode_rc = 0;

    // One-token batch with an explicit position (image prompts only).
    llama_token    pos_token = 0;
    llama_pos      pos_value = 0;
    int32_t        pos_n_seq_id = 1;
    llama_seq_id   pos_seq_id = 0;
    llama_seq_id * pos_seq_ids = &pos_seq_id;
    int8_t         pos_logits = 1;

    while (n_generated < max_tokens) {
        if (atomic_load(&handle->abort_requested)) {
            handle->last_perf.end_reason = LLAMA_WRAPPER_END_ABORTED;
            break;
        }

        llama_token token = llama_sampler_sample(handle->sampler, handle->ctx, -1);
        if (token == LLAMA_TOKEN_NULL || llama_vocab_is_eog(handle->vocab, token)) {
            handle->last_perf.end_reason = LLAMA_WRAPPER_END_EOG;
            break;
        }

        // Convert token to text (special=false: never render control tokens).
        char * piece = stack_piece;
        int32_t piece_len = llama_token_to_piece(
            handle->vocab, token, stack_piece, (int32_t) sizeof(stack_piece), 0, false);
        char * heap_piece = NULL;
        if (piece_len < 0) {
            // Buffer too small: -piece_len is the required size.
            heap_piece = (char *) malloc((size_t) -piece_len);
            if (heap_piece) {
                piece_len = llama_token_to_piece(handle->vocab, token, heap_piece, -piece_len, 0, false);
                piece = heap_piece;
            } else {
                piece_len = 0;
            }
        }
        bool keep_going = true;
        if (piece_len > 0 && callback) {
            keep_going = callback(piece, (size_t) piece_len, user_data);
        }
        free(heap_piece);

        n_generated++;
        if (!keep_going) { // caller asked to stop
            handle->last_perf.end_reason = LLAMA_WRAPPER_END_CALLBACK;
            break;
        }
        if (n_generated >= max_tokens) break; // no need to decode a token we won't sample from

        // Feed token back for next iteration
        struct llama_batch batch;
        if (track_cache) {
            batch = llama_batch_get_one(&token, 1);
        } else {
            pos_token = token;
            pos_value = n_past;
            batch.n_tokens = 1;
            batch.token    = &pos_token;
            batch.embd     = NULL;
            batch.pos      = &pos_value;
            batch.n_seq_id = &pos_n_seq_id;
            batch.seq_id   = &pos_seq_ids;
            batch.logits   = &pos_logits;
        }
        int32_t rc = llama_decode(handle->ctx, batch);
        if (rc == 1) {
            // KV cache full (memory state unchanged), so return what we have.
            handle->last_perf.end_reason = LLAMA_WRAPPER_END_CTX_FULL;
            handle->last_perf.last_decode_rc = rc;
            break;
        }
        if (rc != 0) {
            // Aborted or fatal: the memory may be partially updated.
            llama_memory_clear(mem, true);
            handle->n_cached = 0;
            handle->last_perf.n_generated = n_generated;
            handle->last_perf.gen_ms = (double) (llama_time_us() - t_gen_start) / 1000.0;
            if (rc == 2 || atomic_load(&handle->abort_requested)) {
                handle->last_perf.end_reason = LLAMA_WRAPPER_END_ABORTED;
                return LLAMA_WRAPPER_ERR_ABORTED;
            }
            handle->last_perf.end_reason = LLAMA_WRAPPER_END_DECODE_ERROR;
            handle->last_perf.last_decode_rc = rc;
            return LLAMA_WRAPPER_ERR_DECODE_TOKEN;
        }
        if (!track_cache) {
            n_past++;
            continue;
        }
        if (handle->n_cached < handle->cached_cap) {
            handle->cached_tokens[handle->n_cached++] = token;
        } else {
            // Can't happen (prompt + max_tokens <= n_ctx), but never let the
            // cache bookkeeping drift from the real KV contents.
            llama_memory_clear(mem, true);
            handle->n_cached = 0;
            break;
        }
    }

    if (handle->last_perf.end_reason == LLAMA_WRAPPER_END_NONE) {
        handle->last_perf.end_reason = ctx_capped
            ? LLAMA_WRAPPER_END_CTX_FULL : LLAMA_WRAPPER_END_MAX_TOKENS;
    }
    handle->last_perf.n_generated = n_generated;
    handle->last_perf.gen_ms = (double) (llama_time_us() - t_gen_start) / 1000.0;
    return n_generated;
}

int32_t llama_wrapper_generate(
    llama_wrapper_handle_t * handle,
    const char * prompt,
    int32_t max_tokens,
    llama_token_callback callback,
    void * user_data) {

    if (!handle || !handle->ctx || !prompt || max_tokens <= 0) {
        return LLAMA_WRAPPER_ERR_INVALID_ARGS;
    }

    atomic_store(&handle->abort_requested, false);
    memset(&handle->last_perf, 0, sizeof(handle->last_perf));

    // The caller passes the full chat-formatted conversation each time. The KV
    // cache is reused for the prefix it shares with the previous call (below).
    // The sampler's repetition history is always reset.
    llama_memory_t mem = llama_get_memory(handle->ctx);
    if (!mem) {
        return LLAMA_WRAPPER_ERR_NO_MEMORY_CTX;
    }
    llama_sampler_reset(handle->sampler);

    // --- Tokenize prompt ---
    llama_token * prompt_tokens = NULL;
    int32_t n_tokens = llama_wrapper_tokenize_alloc(handle, prompt, &prompt_tokens);
    if (n_tokens < 0) {
        return n_tokens;
    }

    // The caller trims history to fit; refuse rather than silently cutting the
    // end of the prompt (which would drop the assistant turn marker).
    const int32_t n_ctx = (int32_t) llama_n_ctx(handle->ctx);
    if (n_tokens >= n_ctx - 8) {
        free(prompt_tokens);
        return LLAMA_WRAPPER_ERR_PROMPT_TOO_LONG;
    }
    bool ctx_capped = false;
    if (max_tokens > n_ctx - n_tokens) {
        max_tokens = n_ctx - n_tokens;
        ctx_capped = true;
    }
    handle->last_perf.max_tokens_eff = max_tokens;
    handle->last_perf.n_ctx = n_ctx;
    handle->last_perf.n_ubatch = (int32_t) llama_n_ubatch(handle->ctx);

    // --- Reuse the KV cache for the prefix shared with the previous call ---
    // In a chat, each prompt starts with the previous prompt plus the reply, so
    // only the new user turn has to be decoded instead of the whole history.
    int32_t n_keep = 0;
    {
        const int32_t n_cmp = handle->n_cached < n_tokens ? handle->n_cached : n_tokens;
        while (n_keep < n_cmp && handle->cached_tokens[n_keep] == prompt_tokens[n_keep]) {
            n_keep++;
        }
        // Decode at least one prompt token so there are fresh logits to sample.
        if (n_keep >= n_tokens) n_keep = n_tokens - 1;

        // Partial removal can fail (recurrent/hybrid models), and SWA caches
        // may have dropped early positions. In either case start from scratch.
        if (n_keep > 0) {
            if (!llama_memory_seq_rm(mem, 0, n_keep, -1) ||
                llama_memory_seq_pos_min(mem, 0) != 0 ||
                llama_memory_seq_pos_max(mem, 0) != n_keep - 1) {
                n_keep = 0;
            }
        }
        if (n_keep == 0) {
            llama_memory_clear(mem, true);
        }
        handle->n_cached = n_keep; // cached_tokens[0, n_keep) already == prompt prefix
    }

    // --- Decode the rest of the prompt in n_batch-sized chunks ---
    const int64_t t_prompt_start = llama_time_us();
    const int32_t n_batch = (int32_t) llama_n_batch(handle->ctx);
    for (int32_t i = n_keep; i < n_tokens; i += n_batch) {
        int32_t n_chunk = n_tokens - i;
        if (n_chunk > n_batch) n_chunk = n_batch;
        struct llama_batch batch = llama_batch_get_one(prompt_tokens + i, n_chunk);
        int32_t rc = llama_decode(handle->ctx, batch);
        if (rc != 0) {
            free(prompt_tokens);
            // Some ubatches may have been committed; don't trust the cache.
            llama_memory_clear(mem, true);
            handle->n_cached = 0;
            if (atomic_load(&handle->abort_requested)) return LLAMA_WRAPPER_ERR_ABORTED;
            return LLAMA_WRAPPER_ERR_DECODE_PROMPT;
        }
        memcpy(handle->cached_tokens + handle->n_cached, prompt_tokens + i, sizeof(llama_token) * (size_t) n_chunk);
        handle->n_cached += n_chunk;
    }
    free(prompt_tokens);
    prompt_tokens = NULL;

    const int64_t t_gen_start = llama_time_us();
    handle->last_perf.n_prompt_tokens = n_tokens;
    handle->last_perf.n_prompt_reused = n_keep;
    handle->last_perf.prompt_ms = (double) (t_gen_start - t_prompt_start) / 1000.0;

    return llama_wrapper_sample_loop(handle, mem, max_tokens, ctx_capped, -1, t_gen_start, callback, user_data);
}

// --- Multimodal (mtmd) -----------------------------------------------------

void llama_wrapper_unload_mmproj(llama_wrapper_handle_t * handle) {
    if (!handle || !handle->mctx) return;
    mtmd_free(handle->mctx);
    handle->mctx = NULL;
}

int32_t llama_wrapper_load_mmproj(llama_wrapper_handle_t * handle, const char * mmproj_path, int32_t max_image_tokens) {
    if (!handle || !handle->model || !handle->ctx || !mmproj_path) return LLAMA_WRAPPER_ERR_INVALID_ARGS;
    llama_wrapper_unload_mmproj(handle);

    struct mtmd_context_params mparams = mtmd_context_params_default();
    // P0-7: use the Metal backend for the vision encoder on the same
    // condition as the LLM offload (A14+/M-series + default.metallib).
    mparams.use_gpu = perotta_metal_supported() != 0;
    mparams.n_threads = llama_n_threads(handle->ctx); // same P-core count as the LLM
    mparams.warmup = false;                           // faster load, lower peak RAM
    mparams.image_max_tokens = max_image_tokens > 0 ? max_image_tokens : 256;

    handle->mctx = mtmd_init_from_file(mmproj_path, handle->model, mparams);
    if (!handle->mctx) return LLAMA_WRAPPER_ERR_MMPROJ_LOAD;
    // Only image input is wired up so far, so an audio-only mmproj is useless.
    if (!mtmd_support_vision(handle->mctx)) {
        llama_wrapper_unload_mmproj(handle);
        return LLAMA_WRAPPER_ERR_NO_VISION;
    }
    return 0;
}

int32_t llama_wrapper_mmproj_caps(const llama_wrapper_handle_t * handle) {
    if (!handle) return -1;
    if (!handle->mctx) return 0;
    int32_t caps = 0;
    if (mtmd_support_vision(handle->mctx)) caps |= 1;
    if (mtmd_support_audio(handle->mctx))  caps |= 2;
    return caps;
}

// Turns packed-RGB images into bitmaps and splits the prompt into text and
// image chunks. On success returns 0 and sets *out_chunks (free it with
// mtmd_input_chunks_free). The bitmaps can go right away: image chunks keep
// their own preprocessed copy.
static int32_t llama_wrapper_tokenize_mm(
    const llama_wrapper_handle_t * handle,
    const char * prompt,
    const uint8_t * const * images_rgb,
    const int32_t * widths,
    const int32_t * heights,
    int32_t n_images,
    mtmd_input_chunks ** out_chunks) {

    *out_chunks = NULL;
    if (!handle->mctx) return LLAMA_WRAPPER_ERR_NO_MMPROJ;
    if (n_images < 0 || (n_images > 0 && (!images_rgb || !widths || !heights))) {
        return LLAMA_WRAPPER_ERR_INVALID_ARGS;
    }

    int32_t rc = 0;
    mtmd_input_chunks * chunks = NULL;
    mtmd_bitmap ** bitmaps = NULL;
    if (n_images > 0) {
        bitmaps = (mtmd_bitmap **) calloc((size_t) n_images, sizeof(*bitmaps));
        if (!bitmaps) return LLAMA_WRAPPER_ERR_MALLOC;
    }
    for (int32_t i = 0; i < n_images; i++) {
        if (!images_rgb[i] || widths[i] <= 0 || heights[i] <= 0) {
            rc = LLAMA_WRAPPER_ERR_INVALID_ARGS;
            goto done;
        }
        bitmaps[i] = mtmd_bitmap_init((uint32_t) widths[i], (uint32_t) heights[i], images_rgb[i]);
        if (!bitmaps[i]) {
            rc = LLAMA_WRAPPER_ERR_BITMAP;
            goto done;
        }
    }

    chunks = mtmd_input_chunks_init();
    if (!chunks) {
        rc = LLAMA_WRAPPER_ERR_MALLOC;
        goto done;
    }
    // Same flags as the text path: BOS if the model wants one, and special
    // tokens in the chat template are parsed as such.
    mtmd_input_text text;
    text.text = prompt;
    text.text_len = strlen(prompt);
    text.add_special = true;
    text.parse_special = true;
    if (mtmd_tokenize(handle->mctx, chunks, &text, (const mtmd_bitmap * const *) bitmaps, (size_t) n_images) != 0) {
        mtmd_input_chunks_free(chunks);
        rc = LLAMA_WRAPPER_ERR_MM_TOKENIZE;
        goto done;
    }
    *out_chunks = chunks;

done:
    for (int32_t i = 0; bitmaps && i < n_images; i++) {
        if (bitmaps[i]) mtmd_bitmap_free(bitmaps[i]);
    }
    free(bitmaps);
    return rc;
}

int32_t llama_wrapper_count_tokens_mm(
    const llama_wrapper_handle_t * handle,
    const char * prompt,
    const uint8_t * const * images_rgb,
    const int32_t * widths,
    const int32_t * heights,
    int32_t n_images) {

    if (!handle || !prompt) return LLAMA_WRAPPER_ERR_INVALID_ARGS;
    mtmd_input_chunks * chunks = NULL;
    int32_t rc = llama_wrapper_tokenize_mm(handle, prompt, images_rgb, widths, heights, n_images, &chunks);
    if (rc < 0) return rc;
    const int32_t n_tokens = (int32_t) mtmd_helper_get_n_tokens(chunks);
    mtmd_input_chunks_free(chunks);
    return n_tokens;
}

int32_t llama_wrapper_generate_mm(
    llama_wrapper_handle_t * handle,
    const char * prompt,
    const uint8_t * const * images_rgb,
    const int32_t * widths,
    const int32_t * heights,
    int32_t n_images,
    int32_t max_tokens,
    llama_token_callback callback,
    void * user_data) {

    if (!handle || !handle->ctx || !prompt || max_tokens <= 0) {
        return LLAMA_WRAPPER_ERR_INVALID_ARGS;
    }
    if (!handle->mctx) return LLAMA_WRAPPER_ERR_NO_MMPROJ;

    atomic_store(&handle->abort_requested, false);
    memset(&handle->last_perf, 0, sizeof(handle->last_perf));

    llama_memory_t mem = llama_get_memory(handle->ctx);
    if (!mem) {
        return LLAMA_WRAPPER_ERR_NO_MEMORY_CTX;
    }
    llama_sampler_reset(handle->sampler);

    // --- Split the prompt into text and image chunks ---
    mtmd_input_chunks * chunks = NULL;
    int32_t rc = llama_wrapper_tokenize_mm(handle, prompt, images_rgb, widths, heights, n_images, &chunks);
    if (rc < 0) return rc;

    // KV cells hold tokens (text + image embeddings), so the context limit is
    // about tokens, not positions.
    const int32_t n_tokens = (int32_t) mtmd_helper_get_n_tokens(chunks);
    const int32_t n_ctx = (int32_t) llama_n_ctx(handle->ctx);
    if (n_tokens >= n_ctx - 8) {
        mtmd_input_chunks_free(chunks);
        return LLAMA_WRAPPER_ERR_PROMPT_TOO_LONG;
    }
    bool ctx_capped = false;
    if (max_tokens > n_ctx - n_tokens) {
        max_tokens = n_ctx - n_tokens;
        ctx_capped = true;
    }
    handle->last_perf.max_tokens_eff = max_tokens;
    handle->last_perf.n_ctx = n_ctx;
    handle->last_perf.n_ubatch = (int32_t) llama_n_ubatch(handle->ctx);

    // --- No KV prefix reuse with images (yet) ---
    // cached_tokens compares token ids, and image embeddings have none, so
    // decode the whole prompt from position 0. n_cached stays 0 afterwards
    // as well: the cache then holds image embeddings that a later text-only
    // generate() can't match, so that call clears it and starts clean.
    // Chunk-aware reuse (mtmd_input_chunk_get_id) is phase 2.
    llama_memory_clear(mem, true);
    handle->n_cached = 0;

    // --- Encode images and decode everything ---
    // The helper handles batching, non-causal image blocks (Gemma 3) and
    // M-RoPE positions (Qwen-VL): there an image advances the position by
    // less than its token count, so n_past != n_tokens afterwards.
    const int64_t t_prompt_start = llama_time_us();
    llama_pos n_past = 0;
    int32_t res = mtmd_helper_eval_chunks(handle->mctx, handle->ctx, chunks,
                                          /*n_past*/ 0, /*seq_id*/ 0,
                                          (int32_t) llama_n_batch(handle->ctx),
                                          /*logits_last*/ true, &n_past);
    mtmd_input_chunks_free(chunks);
    chunks = NULL;
    if (res != 0) {
        llama_memory_clear(mem, true);
        if (atomic_load(&handle->abort_requested)) return LLAMA_WRAPPER_ERR_ABORTED;
        return LLAMA_WRAPPER_ERR_MM_EVAL;
    }

    const int64_t t_gen_start = llama_time_us();
    handle->last_perf.n_prompt_tokens = n_tokens;
    handle->last_perf.n_prompt_reused = 0;
    handle->last_perf.prompt_ms = (double) (t_gen_start - t_prompt_start) / 1000.0;

    return llama_wrapper_sample_loop(handle, mem, max_tokens, ctx_capped, n_past, t_gen_start, callback, user_data);
}
