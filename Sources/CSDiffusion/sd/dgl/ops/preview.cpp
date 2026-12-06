#include "dgl/ops/preview.h"

#include "dgl/models/denoising_parameterization.h"

#include <cmath>
#include <cstdint>

#include "api/tensor.h"
#include "core/ggml_tensor_utils.h"
#include "core/gpu_fault.h"
#include "core/tensor_stats.h"
#include "dgl/models/circular_axes.h"
#include "dgl/models/diffusion_prediction.h"
#include "dgl/models/dit.h"
#include "dgl/models/fwd.h"
#include "dgl/models/vae.h"
#include "dgl/run_events.h"
#include "model/vae/vae.hpp"
#include "model_definition.h"
#include "runtime/denoiser.hpp"
#include "runtime/latent-preview.h"

namespace sd::dgl::ops {
    // Returns false only when a VAE/TAE preview decode was attempted and
    // produced nothing (e.g. the decode graph did not fit device
    // memory); the session turns that into a one-time, clean
    // degradation. All other outcomes (images delivered, projection
    // preview, unsupported mode) return true.
    static bool preview_image(int step, const Tensor<float>& latents, SDVersion version, preview_t preview_mode, models::VAE* decoder, sd_preview_cb_t step_callback, void* step_callback_data, bool is_noisy) {
        bool is_video           = preview_latent_tensor_is_video(latents);
        // Build 13: per-channel statistics of the tensor being
        // previewed — for denoised previews (the app's mode) that
        // is the x0 prediction, NOT the sampler state (the state
        // and the finished latent are logged by PreviewSession as
        // where=state / where=final). Build 12's completed-but-
        // noise run had no such measurement in its record.
        LOG_INFO("%s", sd::diag::tensor_stats_line("sample", latents, is_video ? 3 : 2, step).c_str());
        uint32_t dim            = is_video ? static_cast<uint32_t>(latents.shape()[3]) : static_cast<uint32_t>(latents.shape()[2]);
        const bool sefi         = sd_version_is_sefi_image(version);
        const int channel_start = sefi ? SefiFlowDenoiser::kSemChannels : 0;
        const int channels      = sefi                                      ? SefiFlowDenoiser::kTotalChannels - channel_start
                                  : decoder && preview_mode != PREVIEW_PROJ ? decoder->get_latent_channel()
                                                                            : find_model_definition(version)->geometry.latent_channels;
        auto _latents           = channels != dim || channel_start
                                      ? sd::ops::slice(latents, is_video ? 3 : 2, channel_start, channel_start + channels)
                                      : latents;
        if (preview_mode == PREVIEW_PROJ) {
            int patch_sz                      = 1;
            const float (*latent_rgb_proj)[3] = nullptr;
            float* latent_rgb_bias            = nullptr;
            const float* latent_alpha_proj    = nullptr;
            float latent_alpha_bias           = 1.f;

            if (channels == 128) {
                if (sd_version_uses_flux2_vae(version)) {
                    latent_rgb_proj = flux2_latent_rgb_proj;
                    latent_rgb_bias = flux2_latent_rgb_bias;
                    patch_sz        = 2;
                } else if (version == VERSION_LTXAV) {
                    latent_rgb_proj = ltxav_latent_rgb_proj;
                    latent_rgb_bias = ltxav_latent_rgb_bias;
                } else {
                    LOG_WARN("No latent to RGB projection known for this model");
                    return true;
                }
            } else if (channels == 64) {
                if (version == VERSION_QWEN_IMAGE_2_1) {
                    latent_rgb_proj   = qwen21_latent_rgb_proj;
                    latent_rgb_bias   = qwen21_latent_rgb_bias;
                    latent_alpha_proj = qwen21_latent_alpha_proj;
                    latent_alpha_bias = qwen21_latent_alpha_bias;
                } else {
                    LOG_WARN("No latent to RGB projection known for this model");
                    return true;
                }
            } else if (channels == 48) {
                if (sd_version_is_wan(version)) {
                    latent_rgb_proj = wan_22_latent_rgb_proj;
                    latent_rgb_bias = wan_22_latent_rgb_bias;
                } else {
                    LOG_WARN("No latent to RGB projection known for this model");
                    return true;
                }
            } else if (channels == 24) {
                if (sd_version_is_minimax_h3(version)) {
                    latent_rgb_proj = minimax_latent_rgb_proj;
                    latent_rgb_bias = minimax_latent_rgb_bias;
                } else {
                    LOG_WARN("No latent to RGB projection known for this model");
                    return true;
                }
            } else if (channels == 16) {
                if (sd_version_is_sd3(version)) {
                    latent_rgb_proj = sd3_latent_rgb_proj;
                    latent_rgb_bias = sd3_latent_rgb_bias;
                } else if (sd_version_uses_flux_vae(version)) {
                    latent_rgb_proj = flux_latent_rgb_proj;
                    latent_rgb_bias = flux_latent_rgb_bias;
                } else if (sd_version_uses_wan_vae(version)) {
                    latent_rgb_proj = wan_21_latent_rgb_proj;
                    latent_rgb_bias = wan_21_latent_rgb_bias;
                } else {
                    LOG_WARN("No latent to RGB projection known for this model");
                    return true;
                }
            } else if (channels == 4) {
                if (sd_version_is_sdxl(version)) {
                    latent_rgb_proj = sdxl_latent_rgb_proj;
                    latent_rgb_bias = sdxl_latent_rgb_bias;
                } else if (sd_version_is_sd1(version) || sd_version_is_sd2(version)) {
                    latent_rgb_proj = sd_latent_rgb_proj;
                    latent_rgb_bias = sd_latent_rgb_bias;
                } else {
                    LOG_WARN("No latent to RGB projection known for this model");
                    return true;
                }
            } else if (channels != 3) {
                LOG_WARN("No latent to RGB projection known for this model (dim = %d)", dim);
                return true;
            }

            uint32_t frames     = is_video ? static_cast<uint32_t>(_latents.shape()[2]) : 1;
            uint32_t img_width  = static_cast<uint32_t>(_latents.shape()[0]) * patch_sz;
            uint32_t img_height = static_cast<uint32_t>(_latents.shape()[1]) * patch_sz;

            uint32_t img_channels = latent_alpha_proj != nullptr ? 4 : 3;
            const size_t stride   = size_t(img_width) * img_height * img_channels;
            std::vector<uint8_t> data(frames * stride);
            preview_latent_video(data.data(), _latents, latent_rgb_proj, latent_rgb_bias, patch_sz, latent_alpha_proj, latent_alpha_bias);
            std::vector<sd::Image> images(frames);
            for (uint32_t i = 0; i < frames; i++) {
                images[i] = {img_width, img_height, img_channels, data.data() + i * stride};
            }
            sd::api::preview_images(step_callback, step, frames, images.data(), is_noisy, step_callback_data);
            return true;
        }

        if (decoder && (preview_mode == PREVIEW_VAE || preview_mode == PREVIEW_TAE)) {
            auto vae_latents = decoder->dit_to_vae_latents(_latents);
            auto decoded     = decoder->first_stage_model->decode(decoder->n_threads, vae_latents, decoder->vae_tiling_params, is_video,
                                                                  decoder->circular_x, decoder->circular_y, true);
            if (decoded.empty()) {
                return false;
            }

            is_video        = preview_latent_tensor_is_video(decoded);
            uint32_t frames = is_video ? static_cast<uint32_t>(decoded.shape()[2]) : 1;
            std::vector<sd::Image> images(frames);
            std::vector<std::unique_ptr<uint8_t, decltype(&std::free)>> pixels;
            pixels.reserve(frames);
            for (uint32_t i = 0; i < frames; ++i) {
                images[i] = tensor_to_sd_image(decoded, static_cast<int>(i));
                pixels.emplace_back(images[i].data, std::free);
            }

            sd::api::preview_images(step_callback, step, frames, images.data(), is_noisy, step_callback_data);
            return true;
        }

        if (preview_mode != PREVIEW_NONE) {
            LOG_WARN("Unsupported preview mode: %d", static_cast<int>(preview_mode));
        }
        // Build 13: this bool function previously fell off its
        // end on this path (undefined behaviour under clang;
        // unreachable with the modes the app registers).
        return false;
    }

    class PreviewSession final : public SamplingObserverSession {
        SamplingRun run_;
        std::shared_ptr<models::VAE> decoder_;
        preview_t mode_;
        bool circular_x_;
        bool circular_y_;
        std::optional<sd::TilingConfig> tiling_;
        bool vae_preview_unavailable_ = false;

        bool selected(const SamplingStep& step) const {
            if (!step.completes_step)
                return false;
            const auto interval = run_.events.callbacks().interval;
            if (interval > 0)
                return step.index % interval == 0;
            if (interval < 0)
                return step.index == -static_cast<int64_t>(interval);
            return step.index == run_.total_steps &&
                   (run_.events.uses_legacy_preview() || run_.events.preview_info().sample_pass == 1);
        }

        void show(const SamplingStep& step, const Tensor<float>& latent, bool noisy) {
            auto& events = run_.events;
            events.check_cancelled();
            const auto mode = mode_;
            if (mode == PREVIEW_PROJ) {
                sd::ParallelScope scope(run_.dit.tensor_executor.get());
                preview_image(step.index, latent, run_.dit.version(), mode, nullptr,
                              events.preview_callback(), &events, noisy);
            } else {
                if (vae_preview_unavailable_)
                    return;
                // Build 11: after a recovered GPU command-buffer
                // failure, GPU (VAE/TAE) previews stay off for the
                // rest of the run — a preview must never again be
                // in a position to endanger sampling (Build 10: a
                // preview tile's watchdog kill poisoned the
                // backend and killed the run). Proj previews are
                // CPU-only, cannot fault, and are not gated.
                if (sd::gpu_fault::seen()) {
                    vae_preview_unavailable_ = true;
                    LOG_INFO("previews disabled for this run after a GPU command-buffer failure; continuing without previews");
                    return;
                }
                models::Model::ExecutionScope model_scope(*decoder_);
                model_scope.require_ready();
                models::CircularAxesScope axes(*decoder_, circular_x_, circular_y_);
                // Build 10 (RenderSpike): apply the program's tiling
                // configuration to the preview decode with the same
                // save/restore semantics as VAETilingScope (ops/vae.cpp).
                // Without it the decode read the VAE model's default —
                // tiling disabled — and built the full-frame graph,
                // which the fit check refused on every step.
                const auto previous_tiling = decoder_->vae_tiling_params;
                if (tiling_)
                    decoder_->vae_tiling_params = *tiling_;
                const bool shown = preview_image(step.index, latent, run_.dit.version(), mode, decoder_.get(),
                                                 events.preview_callback(), &events, noisy);
                decoder_->vae_tiling_params = previous_tiling;
                if (!shown) {
                    // Clean one-time degradation: no per-step ERR spam;
                    // sampling continues without previews.
                    vae_preview_unavailable_ = true;
                    LOG_INFO("preview decode unavailable for this run (VAE decode produced no image); continuing without previews");
                }
            }
            events.check_cancelled();
        }

    public:
        PreviewSession(SamplingRun run, std::shared_ptr<models::VAE> decoder, preview_t mode, bool circular_x, bool circular_y,
                       std::optional<sd::TilingConfig> tiling)
            : run_(run), decoder_(std::move(decoder)), mode_(mode), circular_x_(circular_x), circular_y_(circular_y), tiling_(std::move(tiling)) {}

        void before_prediction(const SamplingStep& step, const Tensor<float>& x) override {
            // Build 13: statistics of the sampler STATE itself at
            // every completed step — step 0 is the injected noise
            // (std ~= sigma_max ~= 14.6 on the Karras schedule),
            // and the trajectory shows whether sampling converges
            // toward a structured latent or wanders. Logged
            // unconditionally (not just at preview points): the
            // denoised-prediction stats in preview_image cannot
            // see this tensor.
            if (step.completes_step)
                LOG_INFO("%s", sd::diag::tensor_stats_line("state", x, x.dim() == 5 ? 3 : 2, static_cast<int>(step.index)).c_str());
            if (!selected(step) || !run_.events.callbacks().noisy)
                return;
            auto noisy = x * run_.parameterization.scalings(step.sigma)[2];
            if (step.prediction.mask_input)
                step.prediction.blend_mask(noisy);
            show(step, noisy, true);
        }

        void after_prediction(const SamplingStep& step, const Tensor<float>& x, const sd::guidance::GuiderOutput& prediction) override {
            if (selected(step)) {
                // Build 13: the single most decisive number for a
                // completed-but-noise run. The denoised prediction
                // is x0 = x - sigma * eps_pred, so (x - pred) is
                // eps_pred up to the positive factor sigma, and
                // cos(x - pred, x) is the correlation between the
                // predicted eps and the sampler state. At step 0
                // the state IS the injected noise: a healthy UNet
                // scores ~0.99+; a broken one (wrong weights path,
                // bad attention, stale segment handoff) scores far
                // lower, and DPM++ 2M then integrates the mismatch
                // into a noise-like final latent no matter how
                // clean the sampler math is. Decided ~20 s into
                // the run instead of after 11 minutes.
                const auto& xv = x.values();
                const auto& pv = prediction.pred.values();
                if (!xv.empty() && xv.size() == pv.size()) {
                    double dot = 0.0, nx = 0.0, nd = 0.0, sx = 0.0;
                    for (size_t i = 0; i < xv.size(); ++i) {
                        const double d = static_cast<double>(xv[i]) - pv[i];
                        dot += d * xv[i];
                        nx += static_cast<double>(xv[i]) * xv[i];
                        nd += d * d;
                        sx += xv[i];
                    }
                    const double n    = static_cast<double>(xv.size());
                    const double mean = sx / n;
                    double var        = nx / n - mean * mean;
                    if (var < 0)
                        var = 0;
                    const double denom = std::sqrt(nx * nd);
                    LOG_INFO("LATENT STATS where=pred-eps step=%d eps_corr=%.4f x_mean=%.4f x_std=%.4f",
                             static_cast<int>(step.index),
                             denom > 0 ? dot / denom : 0.0, mean, std::sqrt(var));
                }
            }
            if (selected(step) && run_.events.callbacks().denoised)
                show(step, prediction.pred, false);
        }

        void end(const Tensor<float>& output) override {
            // Build 13: the sampler's finished latent, before any
            // conversion or decode — the tensor whose statistics
            // decide "sampling side" vs "decode side" together
            // with the vae-in / vae-raw / vae-out lines.
            LOG_INFO("%s", sd::diag::tensor_stats_line("final", output, output.dim() == 5 ? 3 : 2).c_str());
        }
    };

    PreviewObserver::PreviewObserver(std::shared_ptr<models::VAE> decoder, bool circular_x, bool circular_y,
                                     std::optional<sd::TilingConfig> tiling)
        : decoder_(std::move(decoder)), circular_x_(circular_x), circular_y_(circular_y), tiling_(std::move(tiling)) {}

    std::unique_ptr<SamplingObserverSession> PreviewObserver::start(const SamplingRun& run) const {
        const auto& callbacks = run.events.callbacks();
        if (callbacks.mode == PREVIEW_NONE || !run.events.preview_callback() || (!callbacks.noisy && !callbacks.denoised))
            return {};
        return std::make_unique<PreviewSession>(run, decoder_, decoder_ ? callbacks.mode : PREVIEW_PROJ, circular_x_, circular_y_, tiling_);
    }
}  // namespace sd::dgl::ops
