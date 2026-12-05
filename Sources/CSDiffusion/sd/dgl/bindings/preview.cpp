#include "dgl/bindings/preview.h"

#include "dgl/bindings/arguments.h"
#include "dgl/bindings/values.h"
#include "dgl/models/vae.h"
#include "dgl/ops/preview.h"

namespace sd::dgl {
    Value make_preview(Values& args, RunState&) {
        auto decoder = args.count("decoder") ? object<models::VAE>(args, "decoder") : std::shared_ptr<models::VAE>{};
        // Build 10 (RenderSpike): the image tiling configuration, when
        // the program supplies one, reaches the preview decode — the
        // same TilingConfig the vae_decode op applies via
        // VAETilingScope. Parsed with the shared tiling_options helper
        // (dgl/bindings/values.h), exactly like vae_options().
        std::optional<sd::TilingConfig> tiling;
        if (args.count("tiling"))
            tiling = tiling_options(args.at("tiling").fields);
        std::shared_ptr<ops::SamplingObserver> observer = std::make_shared<ops::PreviewObserver>(
            std::move(decoder), get_bool(args, "circular_x"), get_bool(args, "circular_y"), std::move(tiling));
        return Value::object(std::move(observer));
    }
}  // namespace sd::dgl
