#pragma once

// Build 13 (RenderSpike) — per-channel statistics of a host
// sd::Tensor<float>, logged at the sampling / decode boundaries.
//
// Why: Build 12's device run completed all 30 steps and the final
// VAE decode, reported outcome=success — and the saved image was
// uniform rainbow static. The record contained no measurement of
// WHAT the sampler produced or WHAT the decoder emitted, so the
// fault could not be split between {UNet sampling, conditioning,
// weights path, flash-attention kernels} and {VAE decode}. These
// one-line stats are that measurement:
//
//   LATENT STATS where=state step=k ...    (sampler state x at step k)
//   LATENT STATS where=final ...           (the sampler's output latent)
//   LATENT STATS where=sample step=k ...   (the DENOISED x0 prediction)
//   LATENT STATS where=pred-eps step=k ... (eps correlation, see preview.cpp)
//   LATENT STATS where=vae-in ...          (decode_vae input, post to_vae)
//   LATENT STATS where=vae-raw ...         (decoder output BEFORE the [0,1] map)
//   LATENT STATS where=vae-out ...         (decoder output in [0,1] space)
//
// Mean/std alone cannot tell a structured latent from white noise
// of the same scale, so every line also carries ac1, the pooled
// lag-1 spatial autocorrelation per channel: a real SDXL latent
// sits around 0.6-0.9, white noise around 0. A healthy denoised
// prediction has per-channel std ~0.6-1.3 and non-trivial channel
// means; the initial sampler state has std ~= sigma_max (~14.6
// for the Karras schedule here). The stats are computed on the
// host tensor values (sd::Tensor is host storage) — a few passes,
// no GPU work, negligible against a ~20 s sampling step or a
// tiled decode.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "core/tensor.hpp"

namespace sd::diag {

    // One line: shape, then per-channel mean/std/min/max/ac1, then
    // the NaN/Inf totals. `channel_dim` is the shape axis holding
    // the channels (2 for image tensors [W,H,C,B], 3 for video
    // latents [W,H,T,C,B]); elements are laid out with axis 0
    // fastest, so the channel of flat index i is
    // (i / stride) % channels with stride = product of the axes
    // below channel_dim. With `rail_fractions`, the line also
    // carries the whole-tensor fractions of values <= 0 and >= 1
    // (the clipped fraction for a tensor in [0,1] space).
    inline std::string tensor_stats_line(const char* where, const Tensor<float>& tensor, int channel_dim, int step = -1, bool rail_fractions = false) {
        std::string out = "LATENT STATS where=";
        out += where;
        if (step >= 0)
            out += " step=" + std::to_string(step);
        const auto& shape = tensor.shape();
        if (tensor.empty() || shape.size() < 3 || channel_dim < 0 || channel_dim >= static_cast<int>(shape.size())) {
            out += " empty-or-unexpected-shape dims=" + std::to_string(shape.size());
            return out;
        }
        const int64_t channels = shape[channel_dim];
        int64_t stride         = 1;
        for (int i = 0; i < channel_dim; ++i)
            stride *= shape[i];
        out += " shape=[";
        for (size_t i = 0; i < shape.size(); ++i) {
            if (i)
                out += "x";
            out += std::to_string(shape[i]);
        }
        out += "]";

        const auto& values = tensor.values();
        std::vector<double> sum(channels, 0.0), sumsq(channels, 0.0);
        std::vector<double> mn(channels, 0.0), mx(channels, 0.0);
        std::vector<uint64_t> count(channels, 0);
        uint64_t nan_count = 0, inf_count = 0;
        const int64_t plane = stride * channels;
        for (size_t i = 0; i < values.size(); ++i) {
            const float v = values[i];
            if (std::isnan(v)) {
                ++nan_count;
                continue;
            }
            if (std::isinf(v)) {
                ++inf_count;
                continue;
            }
            const int64_t c = plane > 0 ? static_cast<int64_t>((i / static_cast<size_t>(stride)) % static_cast<size_t>(channels)) : 0;
            if (count[c] == 0) {
                mn[c] = mx[c] = v;
            } else {
                if (v < mn[c])
                    mn[c] = v;
                if (v > mx[c])
                    mx[c] = v;
            }
            sum[c] += v;
            sumsq[c] += static_cast<double>(v) * v;
            ++count[c];
        }
        // Lag-1 spatial autocorrelation per channel, pooling the
        // x (+1) and y (+shape[0]) neighbour pairs of each channel
        // plane. Axes 0/1 are W/H in every layout this engine
        // produces; pairs containing a non-finite value are
        // skipped. White noise scores ~0; structured content
        // scores well above 0.5.
        std::vector<double> ac1(channels, 0.0);
        if (shape[0] > 1 || shape[1] > 1) {
            const int64_t W = shape[0], H = shape[1];
            std::vector<double> pa(channels, 0.0), pb(channels, 0.0), pab(channels, 0.0),
                paa(channels, 0.0), pbb(channels, 0.0);
            std::vector<uint64_t> pn(channels, 0);
            for (size_t i = 0; i < values.size(); ++i) {
                const int64_t pos = stride > 0 ? static_cast<int64_t>(i) % stride : 0;
                const int64_t x   = W > 0 ? pos % W : 0;
                const int64_t y   = W > 0 ? (pos / W) % (H > 0 ? H : 1) : 0;
                const int64_t c   = plane > 0 ? static_cast<int64_t>((i / static_cast<size_t>(stride)) % static_cast<size_t>(channels)) : 0;
                const float a     = values[i];
                if (!std::isfinite(a))
                    continue;
                const size_t offsets[2] = {1, static_cast<size_t>(W)};
                const bool ok[2]        = {x + 1 < W, y + 1 < H};
                for (int d = 0; d < 2; ++d) {
                    if (!ok[d] || i + offsets[d] >= values.size())
                        continue;
                    const float b = values[i + offsets[d]];
                    if (!std::isfinite(b))
                        continue;
                    pa[c] += a;
                    pb[c] += b;
                    pab[c] += static_cast<double>(a) * b;
                    paa[c] += static_cast<double>(a) * a;
                    pbb[c] += static_cast<double>(b) * b;
                    ++pn[c];
                }
            }
            for (int64_t c = 0; c < channels; ++c) {
                if (pn[c] < 2)
                    continue;
                const double n    = static_cast<double>(pn[c]);
                const double cov  = pab[c] - pa[c] * pb[c] / n;
                const double va   = paa[c] - pa[c] * pa[c] / n;
                const double vb   = pbb[c] - pb[c] * pb[c] / n;
                const double denom = std::sqrt(va * vb);
                ac1[c]              = denom > 0 ? cov / denom : 0.0;
            }
        }

        char buf[256];
        for (int64_t c = 0; c < channels; ++c) {
            const double n    = count[c] > 0 ? static_cast<double>(count[c]) : 1.0;
            const double mean = sum[c] / n;
            double var        = sumsq[c] / n - mean * mean;
            if (var < 0)
                var = 0;
            std::snprintf(buf, sizeof(buf), " ch%lld mean=%.4f std=%.4f min=%.4f max=%.4f ac1=%.3f",
                          static_cast<long long>(c), mean, std::sqrt(var),
                          count[c] ? mn[c] : 0.0, count[c] ? mx[c] : 0.0, ac1[c]);
            out += buf;
        }
        std::snprintf(buf, sizeof(buf), " nan=%llu inf=%llu",
                      static_cast<unsigned long long>(nan_count),
                      static_cast<unsigned long long>(inf_count));
        out += buf;
        if (rail_fractions && !values.empty()) {
            uint64_t lo = 0, hi = 0;
            for (float v : values) {
                if (v <= 0.0f)
                    ++lo;
                if (v >= 1.0f)
                    ++hi;
            }
            std::snprintf(buf, sizeof(buf), " frac_le0=%.4f frac_ge1=%.4f",
                          static_cast<double>(lo) / static_cast<double>(values.size()),
                          static_cast<double>(hi) / static_cast<double>(values.size()));
            out += buf;
        }
        return out;
    }

}  // namespace sd::diag
