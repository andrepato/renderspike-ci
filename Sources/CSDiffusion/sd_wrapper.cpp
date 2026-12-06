// PersonaSpike wrapper over stable-diffusion.cpp's public C API.
// See include/sd_wrapper.h. API usage follows upstream
// docs/guides/c_api.md exactly (opaque option objects + setters,
// sd_ctx_create, sd_generate_image, sd_result_* accessors).

#include "sd_wrapper.h"

#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>

#include "stable-diffusion.h"

#include <cstddef>
#include <deque>

#include "core/gpu_fault.h"
#include "core/sha256.h"
#include "ggml.h"

#if defined(__APPLE__)
#include <mach/mach.h>
#include <mach/task_info.h>
#include <os/proc.h>
#endif

namespace {

// The upstream progress/preview callbacks are process-global, and the
// Swift side serialises generation — so the active call's callbacks
// live here.
sdw_progress_fn g_progress = nullptr;
sdw_preview_fn g_preview = nullptr;
sdw_log_fn g_log = nullptr;
void * g_user = nullptr;
sd_ctx_t * g_ctx = nullptr;

// Build 7: wrapper + engine log lines flow to the Swift run log. The
// engine's own log stream (component loads, residency plan, VAE
// decode) is the sub-stage breadcrumb source for the image stage's
// measured peak; the wrapper's SDW lines state the exact option set
// requested and the backend that actually initialised.
void wlog(const std::string & line) {
    if (g_log) g_log(line.c_str(), g_user);
}

// Build 11 (Claude review §3.1): FAILTRAIL — a ring of the last 200
// engine lines at WARN or above plus every DIAG line, re-emitted as a
// block when generation fails, and the last ERR line is appended to
// the user-visible error so the failure names its cause even if the
// log file is never shared.
std::mutex g_trail_mutex;
std::deque<std::string> g_trail;
std::string g_last_err_line;

void trail_push(const std::string & line, bool is_err) {
    std::lock_guard<std::mutex> lock(g_trail_mutex);
    g_trail.push_back(line);
    while (g_trail.size() > 200) g_trail.pop_front();
    if (is_err) g_last_err_line = line;
}

// Build 7 (RenderSpike diagnostics): the RESOLVED flash-attention
// truth, harvested from the engine's own log lines as they stream
// past — "ENC FA module=diffusion ... resolved=on/off" (per module,
// model_runtime.cpp) and the probe's verdict line ("flash attention
// auto: MTL0 -> on/off (probe: ...)"). Build 6 logged only the
// REQUESTED mode ("auto"); when its fix was falsified on device
// there was no way to tell which path the probe had actually
// picked. The wrapper now tracks the last resolution per run and
// re-emits it as an SDW RESOLVED line at generate exit.
std::mutex g_resolved_mutex;
std::string g_resolved_fa_diffusion;
std::string g_fa_probe_line;

void resolved_track(const std::string & line) {
    if (line.find("ENC FA module=diffusion") != std::string::npos) {
        const std::string key = "resolved=";
        const size_t pos = line.find(key);
        if (pos != std::string::npos) {
            const size_t begin = pos + key.size();
            size_t end = begin;
            while (end < line.size() && !std::isspace(static_cast<unsigned char>(line[end]))) end++;
            std::lock_guard<std::mutex> lock(g_resolved_mutex);
            g_resolved_fa_diffusion = line.substr(begin, end - begin);
        }
    }
    if (line.find("flash attention auto:") != std::string::npos) {
        std::lock_guard<std::mutex> lock(g_resolved_mutex);
        g_fa_probe_line = line;
    }
}

void resolved_reset() {
    std::lock_guard<std::mutex> lock(g_resolved_mutex);
    g_resolved_fa_diffusion.clear();
    g_fa_probe_line.clear();
}

void wlog_resolved() {
    std::string fa, probe;
    {
        std::lock_guard<std::mutex> lock(g_resolved_mutex);
        fa = g_resolved_fa_diffusion;
        probe = g_fa_probe_line;
    }
    wlog("SDW RESOLVED flash_attn_diffusion=" + (fa.empty() ? std::string("unknown") : fa) +
         " probe=" + (probe.empty() ? std::string("none") : probe));
}

// Build 11 (Claude C8): the memory figures at the wrapper's phase
// boundaries — per-process headroom (what jetsam enforces), the app's
// footprint, and the system-wide free+inactive the engine gate reads.
std::string diag_ram_str() {
#if defined(__APPLE__)
    std::string out = "proc_avail=" + std::to_string(static_cast<unsigned long long>(os_proc_available_memory()));
    task_vm_info_data_t tinfo{};
    mach_msg_type_number_t tcount = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&tinfo), &tcount) == KERN_SUCCESS) {
        out += " phys_footprint=" + std::to_string(static_cast<unsigned long long>(tinfo.phys_footprint));
    }
    vm_size_t page = 0;
    host_page_size(mach_host_self(), &page);
    vm_statistics64_data_t stats{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&stats), &count) == KERN_SUCCESS) {
        out += " sys_free=" + std::to_string(static_cast<unsigned long long>(stats.free_count) * page);
        out += " sys_inactive=" + std::to_string(static_cast<unsigned long long>(stats.inactive_count) * page);
    }
    return out;
#else
    return "ram=n/a(non-apple)";
#endif
}

void on_sd_log(sd_log_level_t level, const char * text, void * /*data*/) {
    if (!g_log || !text) return;
    const char * tag = level == SD_LOG_ERROR   ? "ERR"
                       : level == SD_LOG_WARN  ? "WRN"
                       : level == SD_LOG_INFO  ? "INF"
                       : level == SD_LOG_DEBUG ? "DBG"
                                               : "VRB";
    std::string line(text);
    while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.pop_back();
    // Build 11: error lines are NEVER truncated — the 300-byte cap
    // could cut exactly the shape/allocation suffix that identifies a
    // failure (Codex review J). Other levels keep a generous cap so a
    // pathological engine line cannot flood the run log.
    if (level != SD_LOG_ERROR && line.size() > 2048) line.resize(2048);
    const std::string full = std::string("SD ") + tag + " " + line;
    if (level == SD_LOG_ERROR || level == SD_LOG_WARN || line.find("DIAG") != std::string::npos) {
        trail_push(full, level == SD_LOG_ERROR);
    }
    resolved_track(full);
    wlog(full);
}
// Build 6: g_ctx is read by sdw_cancel (any thread — Stop button,
// BG expiration) while the generate thread creates and frees it.
// Builds ≤5 raced: cleanup freed the context and only then nulled
// g_ctx, so a cancel landing in that window called
// sd_cancel_generation on freed memory. All g_ctx access now goes
// through this mutex, and cleanup nulls BEFORE freeing.
std::mutex g_ctx_mutex;
std::atomic<bool> g_cancelled{false};

void on_progress(int step, int steps, float /*time*/, void * /*data*/) {
    if (g_progress) g_progress(step, steps, g_user);
}

// sd tensors: U8 image, dims listed [C, W, H] with dim 0 the most
// contiguous — i.e. packed per-pixel channel-interleaved storage.
// Convert defensively: find which dim is 3 (channels).
bool tensor_to_rgb(const sd_tensor_t * tensor, uint8_t ** out_rgb, int * out_w, int * out_h) {
    if (!tensor || sd_tensor_type(tensor) != SD_TENSOR_U8 || sd_tensor_rank(tensor) != 3) return false;
    const int64_t d0 = sd_tensor_dim(tensor, 0);
    const int64_t d1 = sd_tensor_dim(tensor, 1);
    const int64_t d2 = sd_tensor_dim(tensor, 2);
    const uint8_t * data = static_cast<const uint8_t *>(sd_tensor_data(tensor));
    if (!data) return false;

    int w = 0, h = 0;
    // Layout A (documented): dims [C=3, W, H], channel fastest.
    // Layout B: dims [W, H, C=3], channel slowest-plane — handled by
    // de-planarising. Layout C: dims [H, W, C] channel fastest per row.
    uint8_t * rgb = nullptr;
    if (d0 == 3) {
        w = static_cast<int>(d1);
        h = static_cast<int>(d2);
        rgb = static_cast<uint8_t *>(malloc(static_cast<size_t>(w) * h * 3));
        if (!rgb) return false;
        memcpy(rgb, data, static_cast<size_t>(w) * h * 3);
    } else if (d2 == 3) {
        // Could be [W, H, 3] planar (channel planes of W*H) — the sd
        // convention "contiguous dimension first" makes dim0 fastest,
        // so [W, H, C] means W fastest, then H, then C: NOT planar;
        // pixel (x, y) channel c sits at ((c * d1) + y) * d0 + x.
        w = static_cast<int>(d0);
        h = static_cast<int>(d1);
        rgb = static_cast<uint8_t *>(malloc(static_cast<size_t>(w) * h * 3));
        if (!rgb) return false;
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                for (int c = 0; c < 3; c++) {
                    rgb[(static_cast<size_t>(y) * w + x) * 3 + c] =
                        data[(static_cast<size_t>(c) * h + y) * w + x];
                }
            }
        }
    } else {
        return false;
    }
    *out_rgb = rgb;
    *out_w = w;
    *out_h = h;
    return true;
}

void on_preview(int step, int /*frame_count*/, const sd_tensor_t * const * frames, bool /*is_noisy*/, void * /*data*/) {
    if (!g_preview || !frames || !frames[0]) return;
    uint8_t * rgb = nullptr;
    int w = 0, h = 0;
    if (tensor_to_rgb(frames[0], &rgb, &w, &h)) {
        g_preview(rgb, w, h, step, g_user);
        free(rgb);
    }
}

void set_error(char * err_buf, int err_buf_len, const std::string & fallback) {
    if (!err_buf || err_buf_len <= 0) return;
    const char * last = sd_get_last_error();
    const std::string message = (last && last[0]) ? std::string(last) : fallback;
    snprintf(err_buf, static_cast<size_t>(err_buf_len), "%s", message.c_str());
}

}  // namespace

int sdw_generate(const sdw_params_t * params,
                 sdw_progress_fn progress,
                 sdw_preview_fn preview,
                 void * user_data,
                 uint8_t ** out_rgb, int * out_width, int * out_height,
                 char * err_buf, int err_buf_len) {
    if (!params || !params->model_path || !params->prompt || !out_rgb || !out_width || !out_height) {
        if (err_buf && err_buf_len > 0) snprintf(err_buf, static_cast<size_t>(err_buf_len), "invalid arguments");
        return -1;
    }
    *out_rgb = nullptr;
    *out_width = 0;
    *out_height = 0;
    g_progress = progress;
    g_preview = preview;
    g_log = params->log;
    g_user = user_data;
    g_cancelled = false;
    // Build 11: the GPU-fault record is per-generate (it gates GPU
    // previews for the rest of the run once a command-buffer
    // failure has been recovered from).
    sd::gpu_fault::reset();

    // Engine logs from here on land in the run log (component load
    // order, residency plan, decode) — installed before ctx creation
    // so the load itself is covered.
    sd_set_log_callback(on_sd_log, nullptr);
    sd_set_progress_callback(on_progress, nullptr);
    if (preview) {
        // Build 11: latent-projection preview ("proj") — a pure-CPU
        // latent→RGB projection in the engine (preview.cpp's
        // PREVIEW_PROJ branch; SDXL uses sdxl_latent_rgb_proj). Zero
        // GPU work: it cannot contend with the sampler, cannot be
        // watchdog-killed, and cannot poison the Metal backend.
        // Build 10 deliberately chose VAE-decoded previews (the
        // actual emerging image); its device record reversed that
        // call — a preview step cost ~70 s of tiled VAE decoding
        // (step 9→10 gap), and the step-15 preview tile's command
        // buffer was watchdog-killed, latching the backend error
        // state that then killed the whole run. The real tiled VAE
        // decode now runs exactly once per generate: the final
        // image. Interval stays 5; the frame is latent-resolution
        // (104×152 at 832×1216), upscaled by the app's PiP view.
        const int preview_interval = params->preview_interval > 0 ? params->preview_interval : 5;
        if (sd_set_preview_callback(on_preview, "proj", preview_interval, true, false, nullptr) != SD_STATUS_OK) {
            wlog("SDW preview callback registration (proj) was refused");
        }
    } else {
        sd_set_preview_callback(nullptr, "none", 0, false, false, nullptr);
    }

    sd_img_gen_opt_t * img_opt = sd_img_gen_opt_create();
    sd_ctx_t * ctx = nullptr;
    sd_result_t * result = nullptr;
    int rc = 1;

    // Build 7: context options are built by this lambda so a failed
    // Metal context can be retried once with backend "cpu" (the
    // runtime backend switch: Metal preferred, CPU fallback, both
    // logged). Option names are the ones registered in the vendored
    // sd/api/options.cpp; a rejected option is logged, never silent.
    auto build_ctx_opt = [&](const char * backend) -> sd_ctx_opt_t * {
        sd_ctx_opt_t * opt = sd_ctx_opt_create();
        if (!opt) return nullptr;
        if (sd_opt_set_string(opt, "model_path", params->model_path) != SD_STATUS_OK) {
            sd_opt_free(opt);
            return nullptr;
        }
        if (params->vae_path && params->vae_path[0]) {
            if (sd_opt_set_string(opt, "vae_path", params->vae_path) != SD_STATUS_OK) {
                sd_opt_free(opt);
                return nullptr;
            }
        }
        // Build 11: these two setters were previously unchecked —
        // log their returned status like every other option.
        if (params->n_threads > 0) {
            if (sd_opt_set_int(opt, "n_threads", params->n_threads) != SD_STATUS_OK)
                wlog("SDW OPT REJECTED n_threads");
        }
        if (sd_opt_set_bool(opt, "enable_mmap", true) != SD_STATUS_OK)
            wlog("SDW OPT REJECTED enable_mmap");
        // Build 10 (RenderSpike): force segmented graph execution for
        // the image context. The engine's own segmentation decision is
        // memory-only; with the weight-fit ledger fixed (Build 9) the
        // SDXL UNet "fits" monolithically, and one 5,661-node graph
        // compute (~22 s on the iPad Pro M2) was killed mid-step by
        // the iOS GPU watchdog (Build 9 record: command buffer status
        // 5, "Impacting Interactivity"). Segmented execution — the
        // behaviour the engine itself chose under memory pressure in
        // Builds 7-9 — bounds each compute to one annotated block
        // (17 UNet segments, observed <= ~2.3 s each). The video path
        // builds its own ctx options and is NOT forced.
        if (sd_opt_set_bool(opt, "force_segmented_compute", params->segmented_compute != 0) != SD_STATUS_OK)
            wlog("SDW OPT REJECTED force_segmented_compute");
        if (backend && backend[0]) {
            if (sd_opt_set_string(opt, "backend", backend) != SD_STATUS_OK)
                wlog("SDW OPT REJECTED backend");
        }
        if (params->wtype && params->wtype[0]) {
            if (sd_opt_set_string(opt, "wtype", params->wtype) != SD_STATUS_OK)
                wlog("SDW OPT REJECTED wtype");
        }
        if (params->tensor_type_rules && params->tensor_type_rules[0]) {
            if (sd_opt_set_string(opt, "tensor_type_rules", params->tensor_type_rules) != SD_STATUS_OK)
                wlog("SDW OPT REJECTED tensor_type_rules");
        }
        // Build 6 (RenderSpike): flash attention is set through the
        // "flash_attn_mode" STRING option as "auto"/"off" — never
        // forced "on". History of this block:
        //
        // Build 10: the generic "flash_attn" option was dropped
        // (it forced flash_attn_mode=on for EVERY module, CLIP and
        // VAE included, bypassing the engine's per-backend probe)
        // in favour of "diffusion_flash_attn", which resolves the
        // diffusion module to "on" and the others to "off"
        // (loader_options in sd/api/generation_program.cpp).
        //
        // RenderSpike Build 5 on device (iPad Pro M2, 2026-12-05):
        // with diffusion resolved to "on", the FIRST UNet compute
        // of the run failed inside the Metal graph execution —
        // "ENC runner 'unet' compute FAILED phase=engine_execute
        // status=GGML status: error (operation failed)(-1)
        // backend=MTL0 graph_nodes=5241 device_memory_error=''"
        // (ggml_runner.cpp diag line) — while the text-encoder
        // runners, resolved to "off" in the very same session,
        // completed. "on" trusts the backend blindly:
        // ModelRuntime::flash_attention_for resolves On without
        // ever executing a flash-attention graph. Auto instead
        // runs the engine's own probe (sd/core/probe/
        // flash_attn.cpp), which EXECUTES candidate flash-attn
        // graphs on the real backend at representative shapes
        // (512x64, 1024x128) and enables flash attention only
        // when a candidate completes and beats the decomposed
        // path; a candidate that fails to complete resolves to
        // "off" and attention decomposes into standard ops. So:
        // flash_attn requested -> "auto" (probe-gated, every
        // module); not requested -> "off" (explicit, matching the
        // decomposed path the encoders already proved on device).
        {
            const char * fa_mode = params->flash_attn ? "auto" : "off";
            if (sd_opt_set_string(opt, "flash_attn_mode", fa_mode) != SD_STATUS_OK)
                wlog("SDW OPT REJECTED flash_attn_mode");
        }
        return opt;
    };

    const std::string requested_backend = params->backend ? params->backend : "";
    wlog(std::string("SDW CONFIG backend=") + (requested_backend.empty() ? "default" : requested_backend) +
         " wtype=" + (params->wtype ? params->wtype : "keep") +
         " rules=" + (params->tensor_type_rules ? params->tensor_type_rules : "none") +
         " flash_attn_mode=" + (params->flash_attn ? "auto" : "off") +
         " segmented=forced" +
         " vae_tile=" + std::to_string(params->vae_tile_size) +
         " auto_fit=default(on) mmap=on");

    // Build 7 turned GGML_METAL_GRAPH_DEBUG on unconditionally so a
    // faulting command buffer's node list landed in the record.
    // Build 11: OFF by default — the Build 10 device record carried
    // 60,070 per-node encode lines for a 15-step partial run, the
    // encode timestamps spanned each segment's whole window, and
    // steady-state steps cost ~18 s against ~3 ms of segment prep:
    // the per-node log path (ggml_log → sd callback → this wrapper
    // → the Swift recorder) is the dominant per-step cost, paid by
    // every graph in every configuration. The switch is now the
    // app's explicit diagnostics toggle (params->graph_debug): on
    // request we set 1 (an operator-set value such as 2, which
    // adds shapes, is respected); otherwise we pin 0 so a previous
    // in-process run cannot leave it on. Read by ggml-metal at
    // context creation, so it is set here, before sd_ctx_create.
    // Everything else in the record (waypoints, measure lines,
    // registry verdicts, resolved-FA footer, FAILTRAIL) is
    // unaffected. Process-wide, as before.
    {
        if (params->graph_debug) {
            const char * existing = getenv("GGML_METAL_GRAPH_DEBUG");
            if (!existing || !existing[0]) setenv("GGML_METAL_GRAPH_DEBUG", "1", 1);
        } else {
            setenv("GGML_METAL_GRAPH_DEBUG", "0", 1);
        }
        const char * now = getenv("GGML_METAL_GRAPH_DEBUG");
        wlog(std::string("SDW DIAG ggml_metal_graph_debug=") + (now ? now : "?"));
    }
    resolved_reset();

    // Build 11 diagnostics: fingerprint the EXACT byte sequences the
    // engine will receive, so the run log can prove the wrapper, the
    // DGL prompt op and the Swift side all saw identical prompts
    // (Codex review §2 cause 8 / §3B). Hash + byte length only — the
    // prompt text itself is already logged by the app layer.
    wlog(std::string("SDW GGML DIAG ") + sdw_ggml_diag());
    {
        const std::string pos(params->prompt);
        const std::string neg(params->negative_prompt ? params->negative_prompt : "");
        wlog("SDW PROMPT pos_bytes=" + std::to_string(pos.size()) +
             " pos_sha256=" + sd::diag::sha256_hex(pos) +
             " neg_bytes=" + std::to_string(neg.size()) +
             " neg_sha256=" + sd::diag::sha256_hex(neg));
        wlog(std::string("SDW PARAMS model_null=") + (params->model_path ? "0" : "1") +
             " vae_null=" + (params->vae_path ? "0" : "1") +
             " w=" + std::to_string(params->width) + " h=" + std::to_string(params->height) +
             " steps=" + std::to_string(params->steps) + " seed=" + std::to_string(params->seed) +
             " cfg=" + std::to_string(params->cfg_scale));
    }

    {
        std::lock_guard<std::mutex> lock(g_trail_mutex);
        g_trail.clear();
        g_last_err_line.clear();
    }
    // DIAG (Build 11, Claude C8): memory at the wrapper's boundaries.
    wlog("SDW RAM point=before_ctx_create " + diag_ram_str() +
         " n_threads_param=" + std::to_string(params->n_threads) +
         " physical_cores=" + std::to_string(sd_get_num_physical_cores()));

    sd_ctx_opt_t * ctx_opt = build_ctx_opt(params->backend);
    if (!ctx_opt || !img_opt) {
        set_error(err_buf, err_buf_len, "out of memory creating options");
        goto cleanup;
    }

    {
        // Build 11: log the returned status separately from the
        // pointer — "status OK but null ctx" and "status failed" are
        // different failures and were previously indistinguishable.
        const sd_status_t create_status = sd_ctx_create(ctx_opt, &ctx);
        wlog("SDW CTX CREATE status=" + std::to_string(static_cast<int>(create_status)) +
             " ctx_null=" + (ctx ? "0" : "1"));
        if (create_status == SD_STATUS_OK && ctx) {
            wlog(std::string("SDW CTX OK backend=") + (requested_backend.empty() ? "default" : requested_backend));
            wlog("SDW RAM point=after_ctx_ok " + diag_ram_str());
        } else if (requested_backend.find("metal") != std::string::npos) {
            ctx = nullptr;
            // Runtime fallback: log it and retry once on CPU with
            // the same weights/precision options.
            wlog("SDW BACKEND FALLBACK metal->cpu (sd_ctx_create failed)");
            sd_opt_free(ctx_opt);
            ctx_opt = build_ctx_opt("cpu");
            const sd_status_t retry_status = ctx_opt ? sd_ctx_create(ctx_opt, &ctx) : SD_STATUS_OUT_OF_MEMORY;
            wlog("SDW CTX CREATE (cpu fallback) status=" + std::to_string(static_cast<int>(retry_status)) +
                 " ctx_null=" + (ctx ? "0" : "1"));
            if (!ctx_opt || retry_status != SD_STATUS_OK || !ctx) {
                set_error(err_buf, err_buf_len, "sd_ctx_create failed (metal and cpu)");
                goto cleanup;
            }
            wlog("SDW CTX OK backend=cpu (fallback)");
        } else {
            set_error(err_buf, err_buf_len, "sd_ctx_create failed");
            goto cleanup;
        }
    }
    {
        std::lock_guard<std::mutex> lock(g_ctx_mutex);
        g_ctx = ctx;
    }

    if (sd_opt_set_string(img_opt, "prompt", params->prompt) != SD_STATUS_OK ||
        sd_opt_set_string(img_opt, "negative_prompt", params->negative_prompt ? params->negative_prompt : "") != SD_STATUS_OK ||
        sd_opt_set_int(img_opt, "width", params->width) != SD_STATUS_OK ||
        sd_opt_set_int(img_opt, "height", params->height) != SD_STATUS_OK ||
        sd_opt_set_int(img_opt, "seed", params->seed) != SD_STATUS_OK ||
        sd_opt_set_int(img_opt, "batch_count", 1) != SD_STATUS_OK ||
        sd_opt_set_int(img_opt, "sample.steps", params->steps) != SD_STATUS_OK ||
        sd_opt_set_string(img_opt, "sample.method", params->sampler_method && params->sampler_method[0] ? params->sampler_method : "euler_a") != SD_STATUS_OK ||
        sd_opt_set_float(img_opt, "sample.guidance.txt_cfg", params->cfg_scale) != SD_STATUS_OK) {
        set_error(err_buf, err_buf_len, "generation options rejected");
        goto cleanup;
    }
    if (params->sampler_scheduler && params->sampler_scheduler[0]) {
        if (sd_opt_set_string(img_opt, "sample.scheduler", params->sampler_scheduler) != SD_STATUS_OK)
            wlog("SDW OPT REJECTED sample.scheduler");
    }

    // Build 7: tiled VAE decode. Tile sizes are in OUTPUT pixels
    // (the engine divides by the VAE scale factor); 256 px tiles on
    // the compact tier cut the decode working set ~9x at 512x768.
    // target_overlap keeps the engine default (0.5).
    if (params->vae_tile_size > 0) {
        if (sd_opt_set_bool(img_opt, "vae_tiling.enabled", true) != SD_STATUS_OK ||
            sd_opt_set_int(img_opt, "vae_tiling.tile_size_w", params->vae_tile_size) != SD_STATUS_OK ||
            sd_opt_set_int(img_opt, "vae_tiling.tile_size_h", params->vae_tile_size) != SD_STATUS_OK) {
            wlog("SDW OPT REJECTED vae_tiling");
        } else {
            wlog(std::string("SDW VAE TILING on tile=") + std::to_string(params->vae_tile_size) + "px");
        }
    }

    // Build 9: apply the LoRA (if any) on the image options. The
    // engine merges it into the model weights at generation time
    // (lora_apply_mode on the context defaults to applying at load).
    // A rejected LoRA option is fatal to the call, not silent: the
    // A/B proof depends on the LoRA actually being applied.
    if (params->lora_path && params->lora_path[0]) {
        sd_lora_t lora;
        lora.is_high_noise = false;
        lora.multiplier = params->lora_multiplier;
        lora.path = params->lora_path;
        if (sd_opt_set_loras(img_opt, "loras", &lora, 1) != SD_STATUS_OK) {
            set_error(err_buf, err_buf_len, "loras option rejected");
            goto cleanup;
        }
        wlog(std::string("SDW LORA path=") + params->lora_path +
             " multiplier=" + std::to_string(params->lora_multiplier));
    }

    wlog("DIAG phase=generate.enter");
    wlog("SDW RAM point=before_generate " + diag_ram_str());
    {
        const sd_status_t gen_status = sd_generate_image(ctx, img_opt, &result);
        wlog("DIAG phase=generate.exit status=" + std::to_string(static_cast<int>(gen_status)) +
             " result_null=" + (result ? "0" : "1"));
        // Build 7: the resolved flash-attention truth for this
        // run, harvested from the engine's own lines (see
        // resolved_track) — emitted on BOTH the success and the
        // failure path (the failure branch below gotos cleanup
        // from inside this block, after this line).
        wlog_resolved();
        if (gen_status != SD_STATUS_OK || !result) {
            if (g_cancelled.load()) {
                if (err_buf && err_buf_len > 0) snprintf(err_buf, static_cast<size_t>(err_buf_len), "cancelled");
                rc = -18;
            } else {
                // Build 11: the engine's full last-error text goes
                // into the persisted run log UNTRUNCATED — this is
                // the DGL-formatted message ("line 47, column 21:
                // ...") that the 512-byte err_buf and the old
                // 300-byte log cap could both cut (Codex review §3B/J).
                const char * last = sd_get_last_error();
                wlog(std::string("SDW GENERATE FAILED last_error=") + (last && last[0] ? last : "<none>"));
                // Build 11 (Claude §3.1): re-emit the FAILTRAIL ring
                // as a block at the failure point, and append the
                // last engine ERR line to the user-visible error.
                {
                    std::deque<std::string> trail;
                    std::string last_err;
                    {
                        std::lock_guard<std::mutex> lock(g_trail_mutex);
                        trail = g_trail;
                        last_err = g_last_err_line;
                    }
                    wlog("SDW FAILTRAIL BEGIN lines=" + std::to_string(trail.size()));
                    for (const auto & entry : trail) wlog(entry);
                    wlog("SDW FAILTRAIL END");
                    set_error(err_buf, err_buf_len, "sd_generate_image failed");
                    if (err_buf && err_buf_len > 0 && !last_err.empty()) {
                        const size_t used = std::strlen(err_buf);
                        const std::string suffix = " <- " + last_err;
                        if (used + 1 < static_cast<size_t>(err_buf_len)) {
                            std::snprintf(err_buf + used, static_cast<size_t>(err_buf_len) - used, "%s", suffix.c_str());
                        }
                    }
                }
            }
            goto cleanup;
        }
    }
    if (sd_result_get_image_count(result) < 1) {
        set_error(err_buf, err_buf_len, "generation produced no image");
        goto cleanup;
    }
    if (!tensor_to_rgb(sd_result_get_image(result, 0), out_rgb, out_width, out_height)) {
        set_error(err_buf, err_buf_len, "result image tensor has an unexpected layout");
        goto cleanup;
    }
    {
        // Build 13: statistics of the exact bytes that become the
        // saved PNG — the last link of the stats chain (sampler
        // latent -> vae-in -> vae-out -> these U8 values). A
        // healthy photograph has per-channel std well under the
        // mean's scale and little mass at 0/255; uniform rainbow
        // static (Build 12's output) reads as near-maximal std
        // with heavy saturation at both rails.
        const uint8_t * rgb = *out_rgb;
        const size_t pixels = static_cast<size_t>(*out_width) * static_cast<size_t>(*out_height);
        if (rgb && pixels > 0) {
            std::string line = "SDW OUTPUT STATS";
            for (int c = 0; c < 3; ++c) {
                double sum = 0.0, sumsq = 0.0;
                int mn = 255, mx = 0;
                uint64_t rail_lo = 0, rail_hi = 0;
                for (size_t i = 0; i < pixels; ++i) {
                    const int v = rgb[i * 3 + c];
                    sum += v;
                    sumsq += static_cast<double>(v) * v;
                    if (v < mn) mn = v;
                    if (v > mx) mx = v;
                    if (v == 0) ++rail_lo;
                    if (v == 255) ++rail_hi;
                }
                const double mean = sum / static_cast<double>(pixels);
                double var = sumsq / static_cast<double>(pixels) - mean * mean;
                if (var < 0) var = 0;
                char buf[192];
                snprintf(buf, sizeof(buf), " ch%d mean=%.2f std=%.2f min=%d max=%d at0=%.3f at255=%.3f",
                         c, mean, sqrt(var), mn, mx,
                         static_cast<double>(rail_lo) / static_cast<double>(pixels),
                         static_cast<double>(rail_hi) / static_cast<double>(pixels));
                line += buf;
            }
            wlog(line);
        }
    }
    rc = 0;

cleanup:
    if (result) sd_result_free(result);
    if (ctx) {
        // Null BEFORE free, under the mutex (build 6): a concurrent
        // sdw_cancel either sees the live context (and cancels a
        // generation that is ending anyway) or sees nullptr — never
        // a dangling pointer.
        {
            std::lock_guard<std::mutex> lock(g_ctx_mutex);
            if (g_ctx == ctx) g_ctx = nullptr;
        }
        sd_ctx_free(ctx);
    }
    if (ctx_opt) sd_opt_free(ctx_opt);
    if (img_opt) sd_opt_free(img_opt);
    sd_set_progress_callback(nullptr, nullptr);
    sd_set_preview_callback(nullptr, "none", 0, false, false, nullptr);
    sd_set_log_callback(nullptr, nullptr);
    g_progress = nullptr;
    g_preview = nullptr;
    g_log = nullptr;
    g_user = nullptr;
    return rc;
}

// ---------------------------------------------------------------------------
// Video (RenderSpike addition): Wan image-to-video via sd_generate_video.
// Separate globals from the image path so a video run never disturbs an
// image run's callback registration; the Swift side serialises jobs.
// ---------------------------------------------------------------------------
namespace {

sdw_progress_fn g_vid_progress = nullptr;
sdw_log_fn g_vid_log = nullptr;
void * g_vid_user = nullptr;
sd_ctx_t * g_vid_ctx = nullptr;
std::mutex g_vid_ctx_mutex;
std::atomic<bool> g_vid_cancelled{false};

void vlog(const std::string & line) {
    if (g_vid_log) g_vid_log(line.c_str(), g_vid_user);
}

void on_gen_progress(const sd_generation_progress_t * progress, void * /*data*/) {
    if (!g_vid_progress || !progress) return;
    if (progress->total > 0) {
        g_vid_progress(static_cast<int>(progress->completed),
                       static_cast<int>(progress->total), g_vid_user);
    }
}

}  // namespace

int sdw_generate_video(const sdw_video_params_t * params,
                       sdw_progress_fn progress,
                       void * user_data,
                       uint8_t ** out_rgb, int * out_frames,
                       int * out_width, int * out_height,
                       char * err_buf, int err_buf_len) {
    if (!params || !params->diffusion_model_path || !params->vae_path || !params->llm_path ||
        !params->prompt || !params->init_image || !out_rgb || !out_frames ||
        !out_width || !out_height ||
        params->width <= 0 || params->height <= 0 || params->video_frames <= 0) {
        if (err_buf && err_buf_len > 0) snprintf(err_buf, static_cast<size_t>(err_buf_len), "invalid arguments");
        return -1;
    }
    *out_rgb = nullptr;
    *out_frames = 0;
    *out_width = 0;
    *out_height = 0;
    g_vid_progress = progress;
    g_vid_log = params->log;
    g_vid_user = user_data;
    g_vid_cancelled = false;
    sd::gpu_fault::reset();
    // on_sd_log (shared with the image path) reads g_log/g_user;
    // jobs are serialised, so point them at this run's sink too.
    g_log = params->log;
    g_user = user_data;

    // The engine log callback is process-global (shared with the
    // image path, which installs the same sink shape); install ours
    // for the duration of the video run.
    sd_set_log_callback(on_sd_log, nullptr);

    sd_ctx_opt_t * ctx_opt = sd_ctx_opt_create();
    sd_vid_gen_opt_t * vid_opt = sd_vid_gen_opt_create();
    sd_ctx_t * ctx = nullptr;
    sd_result_t * result = nullptr;
    sd_tensor_t * init_tensor = nullptr;
    int rc = 1;

    if (!ctx_opt || !vid_opt) {
        set_error(err_buf, err_buf_len, "out of memory creating options");
        goto cleanup;
    }
    // The UMT5 file goes in as BOTH llm_path and t5xxl_path: the
    // engine resolves the text-encoder source as llm_path first, but
    // t5xxl_path is the weight source for the text encoder's
    // "text_encoders.t5xxl.transformer." prefix — upstream's own
    // examples point both at the UMT5 file (setting only t5xxl_path
    // would leave the text source pointing at the DiT file).
    if (sd_opt_set_string(ctx_opt, "diffusion_model_path", params->diffusion_model_path) != SD_STATUS_OK ||
        sd_opt_set_string(ctx_opt, "vae_path", params->vae_path) != SD_STATUS_OK ||
        sd_opt_set_string(ctx_opt, "llm_path", params->llm_path) != SD_STATUS_OK ||
        sd_opt_set_string(ctx_opt, "t5xxl_path", params->llm_path) != SD_STATUS_OK) {
        set_error(err_buf, err_buf_len, "video model paths rejected");
        goto cleanup;
    }
    if (sd_opt_set_bool(ctx_opt, "enable_mmap", true) != SD_STATUS_OK)
        vlog("SDW OPT REJECTED enable_mmap (video ctx)");

    vlog(std::string("SDW VIDEO CONFIG diffusion=") + params->diffusion_model_path +
         " vae=" + params->vae_path + " llm=" + params->llm_path +
         " w=" + std::to_string(params->width) + " h=" + std::to_string(params->height) +
         " frames=" + std::to_string(params->video_frames) + " fps=" + std::to_string(params->fps) +
         " steps=" + std::to_string(params->steps) + " cfg=" + std::to_string(params->cfg_scale) +
         " seed=" + std::to_string(params->seed));
    vlog("SDW RAM point=video_before_ctx_create " + diag_ram_str());

    {
        const sd_status_t create_status = sd_ctx_create(ctx_opt, &ctx);
        vlog("SDW VIDEO CTX CREATE status=" + std::to_string(static_cast<int>(create_status)) +
             " ctx_null=" + (ctx ? "0" : "1"));
        if (create_status != SD_STATUS_OK || !ctx) {
            set_error(err_buf, err_buf_len, "sd_ctx_create failed for the video model set");
            goto cleanup;
        }
    }
    {
        std::lock_guard<std::mutex> lock(g_vid_ctx_mutex);
        g_vid_ctx = ctx;
    }
    if (!sd_ctx_supports_video_generation(ctx)) {
        if (err_buf && err_buf_len > 0)
            snprintf(err_buf, static_cast<size_t>(err_buf_len),
                     "the loaded model set does not support video generation");
        goto cleanup;
    }
    vlog("SDW RAM point=video_after_ctx_ok " + diag_ram_str());
    sd_set_generation_progress_callback(ctx, on_gen_progress, nullptr);

    {
        const int64_t shape[3] = {3, params->width, params->height};
        const size_t bytes = static_cast<size_t>(params->width) * params->height * 3;
        init_tensor = sd_tensor_create(SD_TENSOR_U8, 3, shape, params->init_image, bytes);
        if (!init_tensor) {
            set_error(err_buf, err_buf_len, "could not create the init-image tensor");
            goto cleanup;
        }
    }
    if (sd_opt_set_string(vid_opt, "prompt", params->prompt) != SD_STATUS_OK ||
        sd_opt_set_string(vid_opt, "negative_prompt", params->negative_prompt ? params->negative_prompt : "") != SD_STATUS_OK ||
        sd_opt_set_tensor(vid_opt, "init_image", init_tensor) != SD_STATUS_OK ||
        sd_opt_set_int(vid_opt, "width", params->width) != SD_STATUS_OK ||
        sd_opt_set_int(vid_opt, "height", params->height) != SD_STATUS_OK ||
        sd_opt_set_int(vid_opt, "video_frames", params->video_frames) != SD_STATUS_OK ||
        sd_opt_set_int(vid_opt, "fps", params->fps) != SD_STATUS_OK ||
        sd_opt_set_int(vid_opt, "seed", params->seed) != SD_STATUS_OK ||
        sd_opt_set_int(vid_opt, "sample.steps", params->steps) != SD_STATUS_OK ||
        sd_opt_set_string(vid_opt, "sample.method", "euler") != SD_STATUS_OK ||
        sd_opt_set_float(vid_opt, "sample.guidance.txt_cfg", params->cfg_scale) != SD_STATUS_OK ||
        // Wan TI2V-5B's official server recipe uses flow_shift 5.0
        // (CLI examples use 3.0); set it explicitly rather than
        // depending on the model-definition default. The scheduler
        // stays unset on purpose: the model default is the
        // upstream-tested path.
        sd_opt_set_float(vid_opt, "sample.flow_shift", 5.0) != SD_STATUS_OK) {
        set_error(err_buf, err_buf_len, "video generation options rejected");
        goto cleanup;
    }

    vlog("DIAG phase=video_generate.enter");
    {
        const sd_status_t gen_status = sd_generate_video(ctx, vid_opt, &result);
        vlog("DIAG phase=video_generate.exit status=" + std::to_string(static_cast<int>(gen_status)) +
             " result_null=" + (result ? "0" : "1"));
        if (gen_status != SD_STATUS_OK || !result) {
            if (g_vid_cancelled.load()) {
                if (err_buf && err_buf_len > 0) snprintf(err_buf, static_cast<size_t>(err_buf_len), "cancelled");
                rc = -18;
            } else {
                const char * last = sd_get_last_error();
                vlog(std::string("SDW VIDEO GENERATE FAILED last_error=") + (last && last[0] ? last : "<none>"));
                set_error(err_buf, err_buf_len, "sd_generate_video failed");
            }
            goto cleanup;
        }
    }
    {
        // Drain per frame (the result stores one [C,W,H] tensor per
        // frame; sd_result_get_video would materialise a second full
        // copy). The engine aligns sizes/frame counts to the model
        // grid, so the RESULT's dims — read from the first frame —
        // are authoritative and returned to the caller.
        if (sd_result_get_kind(result) != SD_RESULT_VIDEO) {
            set_error(err_buf, err_buf_len, "generation did not produce a video result");
            goto cleanup;
        }
        const size_t count = sd_result_get_image_count(result);
        if (count < 1) {
            set_error(err_buf, err_buf_len, "video generation produced no frames");
            goto cleanup;
        }
        uint8_t * first_rgb = nullptr;
        int fw = 0, fh = 0;
        if (!tensor_to_rgb(sd_result_get_image(result, 0), &first_rgb, &fw, &fh)) {
            set_error(err_buf, err_buf_len, "video frame tensor has an unexpected layout");
            goto cleanup;
        }
        const size_t frame_bytes = static_cast<size_t>(fw) * fh * 3;
        uint8_t * frames = static_cast<uint8_t *>(malloc(frame_bytes * count));
        if (!frames) {
            free(first_rgb);
            set_error(err_buf, err_buf_len, "out of memory copying video frames");
            goto cleanup;
        }
        memcpy(frames, first_rgb, frame_bytes);
        free(first_rgb);
        bool drain_ok = true;
        for (size_t i = 1; i < count; i++) {
            uint8_t * rgb = nullptr;
            int w = 0, h = 0;
            if (!tensor_to_rgb(sd_result_get_image(result, i), &rgb, &w, &h) || w != fw || h != fh) {
                free(rgb);
                drain_ok = false;
                break;
            }
            memcpy(frames + i * frame_bytes, rgb, frame_bytes);
            free(rgb);
        }
        if (!drain_ok) {
            free(frames);
            set_error(err_buf, err_buf_len, "video frames have inconsistent layouts");
            goto cleanup;
        }
        *out_rgb = frames;
        *out_frames = static_cast<int>(count);
        *out_width = fw;
        *out_height = fh;
        vlog("SDW VIDEO OK frames=" + std::to_string(count) +
             " size=" + std::to_string(fw) + "x" + std::to_string(fh) +
             " fps=" + std::to_string(sd_result_get_fps(result)));
    }
    rc = 0;

cleanup:
    if (init_tensor) sd_tensor_free(init_tensor);
    if (result) sd_result_free(result);
    if (ctx) {
        sd_set_generation_progress_callback(ctx, nullptr, nullptr);
        {
            std::lock_guard<std::mutex> lock(g_vid_ctx_mutex);
            if (g_vid_ctx == ctx) g_vid_ctx = nullptr;
        }
        sd_ctx_free(ctx);
    }
    if (ctx_opt) sd_opt_free(ctx_opt);
    if (vid_opt) sd_opt_free(vid_opt);
    sd_set_log_callback(nullptr, nullptr);
    g_vid_progress = nullptr;
    g_vid_log = nullptr;
    g_vid_user = nullptr;
    g_log = nullptr;
    g_user = nullptr;
    return rc;
}

void sdw_video_cancel(void) {
    g_vid_cancelled = true;
    // Same discipline as sdw_cancel (build 11 fix): hold the mutex
    // across the call so cleanup cannot free the context mid-cancel.
    std::lock_guard<std::mutex> lock(g_vid_ctx_mutex);
    if (g_vid_ctx) sd_cancel_generation(g_vid_ctx, SD_CANCEL_ALL);
}

void sdw_free_image(uint8_t * rgb) { free(rgb); }

void sdw_cancel(void) {
    g_cancelled = true;
    // Build 11 (Codex review §4, CRITICAL — the one approved
    // behavioural fix in this build): the previous code copied g_ctx
    // under the mutex, RELEASED it, then called sd_cancel_generation
    // — while cleanup could concurrently null g_ctx and free the
    // context, leaving cancel with a dangling pointer (use-after-
    // free). The mutex is now held ACROSS the cancel call, so the
    // context cannot be freed until the call returns; cleanup's
    // null-then-free simply waits. sd_cancel_generation only flags
    // cancellation state inside the context and never calls back
    // into this wrapper, so holding the lock cannot deadlock.
    std::lock_guard<std::mutex> lock(g_ctx_mutex);
    if (g_ctx) sd_cancel_generation(g_ctx, SD_CANCEL_ALL);
}

const char * sdw_version(void) {
    return "stable-diffusion.cpp master 52491bd (vendored, CPU+Metal backends, embedded metallib, build 7 opts + build 9 loras)";
}

const char * sdw_ggml_diag(void) {
    // Build 11: this target's ggml identity + tensor layout, in the
    // same field order as CLlama's llama_wrapper_ggml_diag() so the
    // two lines diff cleanly in the run log.
    static char buf[512];
    snprintf(buf, sizeof(buf),
             "target=CSDiffusion ggml_version=%s ggml_commit=%s GGML_MAX_NAME=%d "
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
