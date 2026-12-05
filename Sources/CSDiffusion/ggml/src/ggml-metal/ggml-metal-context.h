#pragma once

#include "ggml-metal-device.h"
#include "ggml-ext-metal.h"

#ifdef __cplusplus
extern "C" {
#endif

//
// backend context
//

typedef struct ggml_metal * ggml_metal_t;

ggml_metal_t ggml_metal_init(ggml_metal_device_t dev);
void ggml_metal_free(ggml_metal_t ctx);

const char * ggml_metal_get_name(ggml_metal_t ctx);

void ggml_metal_synchronize(ggml_metal_t ctx);
enum ggml_status ggml_metal_ext_submit(ggml_metal_t ctx, ggml_ext_metal_encode_fn encode, void * user_data);

// Build 11 (RenderSpike): command-buffer failure recovery. A failed
// command buffer (e.g. an iOS GPU-watchdog kill, status 5 /
// "Impacting Interactivity") latches ctx->has_error, after which
// every graph_compute and ext_submit refuses — one killed buffer
// poisons the backend for the rest of the process. The Metal
// device and queue themselves are unaffected (the failure is per
// command buffer, not device-lost), so the latch can be cleared
// once the queue has drained: reset_error waits for the last
// submitted buffer (the queue is serial, so this drains all
// outstanding work), reaps completed ext buffers so a later reap
// cannot re-latch the error from a stale errored buffer, and only
// then clears has_error (the graph command-buffer slots are also
// released, so a later synchronize cannot re-latch the error from
// the stale errored buffer). Returns true when an error state was
// cleared. Callers must treat the failed compute's outputs as
// garbage and recompute. Inputs need care on retry: segment inputs
// bound from the cut cache are external buffers a compute never
// writes, but tensors flagged INPUT that the scheduler allocated
// can be overwritten in place (ggml-alloc reuses a single-child
// parent's memory), so the engine re-uploads the graph's inputs
// before recomputing. Weights are never written by sampling graphs
// (LoRA merge graphs during weight preparation are the exception;
// a fault there is not retried).
bool ggml_metal_context_has_error(ggml_metal_t ctx);
bool ggml_metal_context_reset_error(ggml_metal_t ctx);

void ggml_metal_set_tensor_async(ggml_metal_t ctx, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size);
void ggml_metal_get_tensor_async(ggml_metal_t ctx, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size);
bool ggml_metal_cpy_tensor_async(ggml_metal_t ctx_src, ggml_metal_t ctx_dst, const struct ggml_tensor * src, struct ggml_tensor * dst);

enum ggml_status ggml_metal_graph_compute (ggml_metal_t ctx, struct ggml_cgraph * gf);
void             ggml_metal_graph_optimize(ggml_metal_t ctx, struct ggml_cgraph * gf);

void ggml_metal_event_record(ggml_metal_t ctx, ggml_metal_event_t ev);
void ggml_metal_event_wait  (ggml_metal_t ctx, ggml_metal_event_t ev);

ggml_metal_event_t ggml_metal_get_ev_cpy(ggml_metal_t ctx);

void ggml_metal_set_n_cb            (ggml_metal_t ctx, int n_cb);
void ggml_metal_set_abort_callback  (ggml_metal_t ctx, ggml_abort_callback abort_callback, void * user_data);

bool ggml_metal_supports_family     (ggml_metal_t ctx, int family);
void ggml_metal_capture_next_compute(ggml_metal_t ctx);

#ifdef __cplusplus
}
#endif
