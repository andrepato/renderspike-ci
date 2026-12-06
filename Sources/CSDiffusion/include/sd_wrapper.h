#pragma once

// PersonaSpike's thin C wrapper over stable-diffusion.cpp's public C
// API (include/stable-diffusion.h of the vendored tree). One blocking
// generate call; progress + preview callbacks; cooperative cancel.
// Generation is serialised by the Swift side — the wrapper keeps the
// active callbacks in globals, exactly like the upstream global
// progress/preview callback registration it wraps.
//
// Build 7 (Draw Things-class image stage): the wrapper now also
// passes the engine's own optimisation surface through to Swift —
// per-module backend assignment, weight-type override with per-tensor
// rules (fp16 everywhere, Q8_0 UNet on the compact tier), diffusion
// flash attention, tiled VAE decode, and the engine log stream (which
// doubles as the sub-stage breadcrumb source). Every knob maps to a
// context/image option registered in the vendored sd/api/options.cpp;
// nothing here invents an API.

#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef void (*sdw_progress_fn)(int step, int steps, void * user_data);
/// Preview frame: packed interleaved RGB, width*height*3 bytes.
typedef void (*sdw_preview_fn)(const uint8_t * rgb, int width, int height, int step, void * user_data);
/// One engine/wrapper log line (no trailing newline).
typedef void (*sdw_log_fn)(const char * line, void * user_data);

typedef struct {
    const char * model_path;       // safetensors checkpoint (SD1.5 or SDXL)
    const char * vae_path;         // NULL when the checkpoint has a baked VAE
    const char * prompt;
    const char * negative_prompt;
    int width;
    int height;
    int steps;
    int seed;
    float cfg_scale;
    int n_threads;                 // <= 0 = auto (performance cores)
    // Build 7 optimisation surface (NULL/0 = engine default):
    const char * backend;          // ctx "backend": per-module assignment,
                                   // e.g. "clip:cpu,vae:cpu,diffusion:metal",
                                   // "metal", or "cpu". If context creation
                                   // fails with a Metal assignment, the
                                   // wrapper retries once with "cpu" and
                                   // logs the fallback.
    const char * wtype;            // ctx "wtype": ggml type name, e.g. "f16"
    const char * tensor_type_rules;// ctx "tensor_type_rules": comma list of
                                   // regex=type, first match wins, e.g.
                                   // "model\\.diffusion_model\\.=q8_0"
    int flash_attn;                // != 0 → ctx "diffusion_flash_attn" +
                                   // "flash_attn" true
    int vae_tile_size;             // > 0 → img "vae_tiling.enabled" with
                                   // tile_size_w/h = this many OUTPUT pixels
    // Build 9 (LoRA training spike): one optional LoRA applied at
    // generation time via the engine's img-gen "loras" option
    // (sd_opt_set_loras; the loader in sd/model/adapter/lora.hpp
    // matches kohya-dialect tensor names against the model's).
    const char * lora_path;        // NULL/empty = no LoRA
    float lora_multiplier;         // strength, used when lora_path set
    // RenderSpike: sampler selection (the PersonaSpike original
    // hardcoded euler_a). Engine strings: "dpm++2m", "dpm++2m_sde",
    // "euler_a", ... and scheduler "karras"/"discrete"/... —
    // NULL/empty keeps the previous behaviour (euler_a, engine
    // default scheduler).
    const char * sampler_method;   // img "sample.method"
    const char * sampler_scheduler;// img "sample.scheduler"
    sdw_log_fn log;                // engine log sink (may be NULL)
    // Build 11: != 0 → GGML_METAL_GRAPH_DEBUG=1 for this generate
    // (per-node Metal encode logging in the diagnostics record).
    // Default 0: the logging path costs ~ms per graph node through
    // the log callback and dominated per-step time on device
    // (Build 10 record: 60,070 encode lines, ~18 s/step). It is a
    // diagnostics-only switch now, off in normal runs.
    int graph_debug;
    // Build 13: preview callback interval in steps (<= 0 keeps the
    // historical 5). The engine's preview op also logs per-channel
    // latent statistics at every preview point, so interval 1 in
    // the app's short diagnostic run yields the full per-step
    // latent trajectory in the diagnostics record.
    int preview_interval;
    // Build 13: != 0 → force_segmented_compute (the behaviour of
    // every build so far: the UNet graph is cut into segments so
    // no single command buffer trips the GPU watchdog). 0 →
    // monolithic graph, a DIAGNOSTIC COMPARISON ONLY (both Build
    // 13 reviewers ranked the segmented handoff the #1 suspect
    // for the completed-but-noise output): at full canvas the
    // monolithic graph is expected to be watchdog-killed, so the
    // comparison run belongs at 512x512, where one step's
    // eps-correlation line is all it needs to produce.
    int segmented_compute;
} sdw_params_t;

/// Blocking text-to-image generation (Euler a, CFG via
/// sample.guidance.txt_cfg). On success returns 0 and hands back a
/// malloc'd packed-RGB image (free with sdw_free_image). On failure
/// returns non-zero and writes a message into err_buf.
int sdw_generate(const sdw_params_t * params,
                 sdw_progress_fn progress,
                 sdw_preview_fn preview,
                 void * user_data,
                 uint8_t ** out_rgb, int * out_width, int * out_height,
                 char * err_buf, int err_buf_len);

void sdw_free_image(uint8_t * rgb);

/// Ask the in-flight sdw_generate to stop (sd_cancel_generation,
/// graceful). Safe from any thread.
void sdw_cancel(void);

// ---------------------------------------------------------------------------
// Video generation (Wan image-to-video) — RenderSpike addition; the
// PersonaSpike original has no video path. Uses the engine's generic
// C API (sd_generate_video + sd_vid_gen_opt). The engine auto-detects
// the model family from the diffusion GGUF; the app supplies the
// three Wan component paths and an init frame. No DGL script is
// bundled or supplied: sd_generate_video builds its program from the
// engine's embedded video template.
// ---------------------------------------------------------------------------

typedef struct {
    const char * diffusion_model_path; // Wan GGUF (e.g. Wan2.2-TI2V-5B-Q5_K_M.gguf)
    const char * vae_path;             // wan2.2_vae.safetensors
    const char * llm_path;             // umt5-xxl encoder GGUF (ctx "llm_path")
    const char * prompt;
    const char * negative_prompt;      // may be NULL
    const uint8_t * init_image;        // packed interleaved RGB, width*height*3
    int width;
    int height;
    int video_frames;                  // e.g. 81 (5 s at 16 fps)
    int fps;                           // e.g. 16
    int steps;
    float cfg_scale;                   // vid "sample.guidance.txt_cfg"
    int64_t seed;
    sdw_log_fn log;                    // engine log sink (may be NULL)
} sdw_video_params_t;

/// Blocking image-to-video generation. On success returns 0 and hands
/// back a malloc'd buffer of *out_frames frames, each
/// *out_width * *out_height * 3 packed interleaved RGB (free with
/// sdw_free_image). The out dims are the RESULT's: the engine aligns
/// sizes/frame counts to the model's grid, so never assume they
/// equal the request. On failure returns non-zero and writes the
/// engine's error into err_buf.
int sdw_generate_video(const sdw_video_params_t * params,
                       sdw_progress_fn progress,
                       void * user_data,
                       uint8_t ** out_rgb, int * out_frames,
                       int * out_width, int * out_height,
                       char * err_buf, int err_buf_len);

/// Ask the in-flight sdw_generate_video to stop. Safe from any thread.
void sdw_video_cancel(void);

/// Vendored stable-diffusion.cpp version/commit string.
const char * sdw_version(void);

/// Build 11 diagnostics: this target's ggml build identity + the
/// ggml_tensor layout it was compiled with (ggml version/commit,
/// GGML_MAX_NAME, sizeof(struct ggml_tensor), field offsets). The
/// process links TWO ggml copies (CLlama's and this one) whose
/// GGML_MAX_NAME differs (64 vs 160), so the layout numbers are
/// evidence, logged next to CLlama's llama_wrapper_ggml_diag().
const char * sdw_ggml_diag(void);

#ifdef __cplusplus
}
#endif
