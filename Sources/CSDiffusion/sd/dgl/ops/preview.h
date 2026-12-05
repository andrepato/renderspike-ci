#ifndef __SD_DGL_OPS_PREVIEW_H__
#define __SD_DGL_OPS_PREVIEW_H__

#include <optional>

#include "config.h"
#include "dgl/models/fwd.h"

#include "dgl/ops/sampling_observer.h"

namespace sd::dgl::ops {

    class PreviewObserver final : public SamplingObserver {
        std::shared_ptr<models::VAE> decoder_;
        bool circular_x_;
        bool circular_y_;
        // Build 10 (RenderSpike): the image tiling configuration from
        // the generation program, applied to the VAE preview decode
        // with VAETilingScope semantics. Without it the preview decode
        // used the VAE model's default (tiling disabled) and built the
        // full-frame decode graph on every step.
        std::optional<sd::TilingConfig> tiling_;

    public:
        explicit PreviewObserver(std::shared_ptr<models::VAE> decoder = {}, bool circular_x = false, bool circular_y = false,
                                 std::optional<sd::TilingConfig> tiling = std::nullopt);
        std::unique_ptr<SamplingObserverSession> start(const SamplingRun& run) const override;
    };
}

#endif  // __SD_DGL_OPS_PREVIEW_H__
