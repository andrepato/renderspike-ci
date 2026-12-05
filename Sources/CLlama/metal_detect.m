// PEROTTA P0-7: runtime Metal support detection for the llama.cpp backend.
//
// Returns 1 when the Metal path can be used for inference, 0 otherwise.
// Conditions (all must hold):
//   1. A Metal device exists and supports MTLGPUFamilyApple7 (A14+ / M-series
//      and later). A12/A13 stay on the CPU path — no devices are dropped.
//   2. default.metallib is present in the app bundle (built by the macOS CI
//      job; see the ios.yml workflow patch). Without it, ggml-metal would
//      fail model load, so local xtool builds (no metallib) stay on CPU.
//
// The whole TU is guarded so the Linux/xtool build — which has no Metal or
// Objective-C frameworks — still compiles (the function then always
// returns 0).
#if defined(__APPLE__) && __has_include(<Metal/Metal.h>)

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>

// Neither the GPU nor the bundle changes while the app runs, so the answer
// is worked out once (it is asked on every model and mmproj load).
static int g_metal_supported = 0;

static void perotta_metal_detect(void * unused) {
    (void) unused;
    // CLlama builds with -fno-objc-arc: the "Create" function returns a +1
    // reference that must be released here, or every check leaks one.
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (device == nil) {
        return;
    }
    // A14+ / M-series and later. Older chips keep the CPU path.
    const BOOL family_ok = [device supportsFamily:MTLGPUFamilyApple7];
    [device release];
    if (!family_ok) {
        return;
    }
    // ggml-metal loads "default.metallib" from the main bundle (see
    // ggml-metal-device.m: ggml_metal_find_metallib). Without it, fall back
    // to CPU instead of failing the model load.
    @autoreleasepool {
        NSString * path = [[NSBundle mainBundle] pathForResource:@"default" ofType:@"metallib"];
        g_metal_supported = path != nil ? 1 : 0;
    }
}

int perotta_metal_supported(void) {
    static dispatch_once_t once;
    dispatch_once_f(&once, NULL, perotta_metal_detect);
    return g_metal_supported;
}

#else

int perotta_metal_supported(void) {
    return 0;
}

#endif
