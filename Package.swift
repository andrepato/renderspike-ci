// swift-tools-version: 6.1

import PackageDescription

/// RenderSpike: a fully local, on-device generation studio (stills +
/// image-to-video) for iPad. Two engine targets: CSDiffusion, the
/// stable-diffusion.cpp tree vendored byte-identical from PersonaSpike
/// (leejet master @ 52491bd + leejet/ggml @ eeda9ec4), which carries
/// both the SDXL image path and the Wan video path; and (Build 6)
/// CLlama, the llama.cpp tree vendored byte-identical from
/// PersonaSpike, which powers the Create tab's prompt assistant.
/// Nothing in this app needs Apple's `metal` tool at build time
/// (CSDiffusion's ggml-metal shaders are embedded as sources and
/// compiled by the device at runtime; CLlama's are the precompiled
/// ci/default.metallib staged into the bundle), so the package
/// builds under Linux xtool and on the macOS CI runner alike; the
/// Mac runner is still the ship route because Assets.car needs
/// actool.

/// Apple-only settings for the C/C++ engine. The package only
/// targets iOS; the condition keeps a Linux host `swift build` from
/// passing Apple flags/frameworks to the host compiler.
let iOSOnlyPlatforms: [Platform] = [.iOS]

/// xtool builds Debug (-O0 last wins over a plain -O3); `-Xclang -O3`
/// is what actually optimises (proven Perotta/AgentSpike pattern).
let optFlags: [String] = [
    "-O3",
    "-Xclang", "-O3",
    "-Xclang", "-vectorize-loops",
    "-Xclang", "-vectorize-slp",
]
let cpuFlags: [String] = ["-mcpu=apple-a12"]

// MARK: - CLlama (vendored byte-identical from PersonaSpike, Build 6)
//
// The prompt assistant's text engine. Its ggml copy is UNPREFIXED —
// CSDiffusion's ggml carries sd_symbol_prefix.h, which is exactly
// what lets the two ggml copies coexist in one binary (the
// PersonaSpike arrangement, proven on device there).
//
// Shader delivery differs from CSDiffusion's: this fork's
// ggml-metal is NOT built with GGML_METAL_EMBED_LIBRARY. Its
// device init (ggml-metal-device.m, "Perotta deviation") looks for
// a precompiled default.metallib at the APP BUNDLE ROOT first and
// only falls back to compiling kernel sources from bundle
// resources — resources this target deliberately does not ship
// (ggml-metal/kernels is excluded, as in PersonaSpike). The
// metallib is the PersonaSpike-staged ci/default.metallib,
// compiled from THESE kernel sources; prepare_renderspike.py
// stages it into the .app before signing (and build-local.sh for
// the local smoke build). Without it the wrapper reports CPU-only
// (llama_wrapper_uses_metal == false).

let cllamaSettings: [CSetting] = [
    .headerSearchPath("."),
    .headerSearchPath("llama"),
    .headerSearchPath("llama/models"),
    .headerSearchPath("ggml"),
    .headerSearchPath("ggml-cpu"),
    .headerSearchPath("ggml-cpu/amx"),
    .headerSearchPath("ggml-cpu/tiled"),
    .headerSearchPath("mtmd"),
    .headerSearchPath("vendor"),
    .headerSearchPath("vendor/hash"),
    .define("GGML_USE_METAL", .when(platforms: iOSOnlyPlatforms)),
    .define("GGML_USE_CPU"),
    // GGML_BACKEND_DL must NOT be defined at all (see AgentSpike).
    .define("GGML_USE_ACCELERATE", .when(platforms: iOSOnlyPlatforms)),
    .define("LLAMA_BUILD"),
    .define("NDEBUG"),
    .unsafeFlags(["-w"]),
    .unsafeFlags(optFlags),
    .unsafeFlags(cpuFlags, .when(platforms: iOSOnlyPlatforms)),
]
let cllamaCXXSettings: [CXXSetting] = [
    .headerSearchPath("."),
    .headerSearchPath("llama"),
    .headerSearchPath("llama/models"),
    .headerSearchPath("ggml"),
    .headerSearchPath("ggml-cpu"),
    .headerSearchPath("ggml-cpu/amx"),
    .headerSearchPath("ggml-cpu/tiled"),
    .headerSearchPath("mtmd"),
    .headerSearchPath("vendor"),
    .headerSearchPath("vendor/hash"),
    .define("GGML_USE_METAL", .when(platforms: iOSOnlyPlatforms)),
    .define("GGML_USE_CPU"),
    .define("GGML_USE_ACCELERATE", .when(platforms: iOSOnlyPlatforms)),
    .define("LLAMA_BUILD"),
    .define("NDEBUG"),
    .unsafeFlags(["-w"]),
    .unsafeFlags(optFlags),
    .unsafeFlags(cpuFlags, .when(platforms: iOSOnlyPlatforms)),
]

let cllamaTarget: Target = .target(
    name: "CLlama",
    path: "Sources/CLlama",
    exclude: [
        "vendor/hash/sha1/sha1.c",
        "vendor/hash/xxhash/LICENSE",
        "vendor/hash/rotate-bits/LICENSE.md",
        "vendor/hash/sha256/LICENSE",
        "ggml-metal/kernels",
    ],
    publicHeadersPath: "include",
    cSettings: cllamaSettings + [.unsafeFlags(["-fno-objc-arc"])],
    cxxSettings: cllamaCXXSettings,
    linkerSettings: [
        .linkedFramework("Accelerate", .when(platforms: iOSOnlyPlatforms)),
        .linkedFramework("Metal", .when(platforms: iOSOnlyPlatforms)),
        .linkedFramework("Foundation", .when(platforms: iOSOnlyPlatforms)),
    ]
)

// MARK: - CSDiffusion (stable-diffusion.cpp master 52491bd + leejet/ggml eeda9ec4)
//
// CPU + Metal backends. The ggml-metal sources of THIS ggml copy are
// compiled in. Shader delivery uses the fork's own
// GGML_METAL_EMBED_LIBRARY route: the per-kind kernel sources,
// flattened exactly as ggml-metal's CMakeLists.txt prescribes, are
// generated as C string arrays in generated/metal_embed/, and
// ggml-metal-device.m compiles them at runtime. No bundle resource
// or Mac metallib step is involved. Other non-CPU/Metal backends
// stay excluded.

let sdHeaderPaths: [String] = [
    ".", "include", "sd", "sd/api", "sd/conditioning", "sd/core", "sd/core/cpu", "sd/core/probe",
    "sd/dgl", "sd/dgl/syntax", "sd/dgl/bindings", "sd/dgl/models", "sd/dgl/ops",
    "sd/extensions", "sd/model", "sd/model/adapter", "sd/model/audio", "sd/model/common",
    "sd/model/detector", "sd/model/diffusion", "sd/model/integrations", "sd/model/te",
    "sd/model/upscaler", "sd/model/vae", "sd/runtime", "sd/model_io", "sd/tokenizers",
    "sd/tokenizers/vocab", "ggml/include", "ggml/src", "ggml/src/ggml-cpu",
    "ggml/src/ggml-cpu/llamafile", "ggml/src/ggml-cpu/tiled", "ggml/src/ggml-metal",
    "thirdparty", "thirdparty/utf8proc", "thirdparty/oniguruma", "generated",
]
let sdDefines: [String] = [
    "GGML_USE_CPU",
    "ONIG_STATIC",
    "NDEBUG",
]
let sdVersionSettingsC: [CSetting] = [
    .define("GGML_MAX_NAME", to: "160"),  // upstream CMake adds this for its ggml
    .define("SDCPP_BUILD_VERSION", to: "renderspike"),
    .define("SDCPP_BUILD_COMMIT", to: "52491bd"),
]
let sdVersionSettingsCXX: [CXXSetting] = [
    .define("GGML_MAX_NAME", to: "160"),
    .define("SDCPP_BUILD_VERSION", to: "renderspike"),
    .define("SDCPP_BUILD_COMMIT", to: "52491bd"),
]
let sdCSettings: [CSetting] =
    sdHeaderPaths.map { .headerSearchPath($0) } +
    sdDefines.map { .define($0) } + sdVersionSettingsC + [
        .define("GGML_USE_ACCELERATE", .when(platforms: iOSOnlyPlatforms)),
        // Metal backend (iOS only; the Linux host build of this
        // target stays CPU-only). EMBED_LIBRARY makes
        // ggml-metal-device.m read the generated ggml_metallib_*
        // symbols instead of a bundle metallib.
        .define("GGML_USE_METAL", .when(platforms: iOSOnlyPlatforms)),
        .define("GGML_METAL_EMBED_LIBRARY", .when(platforms: iOSOnlyPlatforms)),
        .unsafeFlags(["-w"]),
        .unsafeFlags(["-fno-objc-arc"]),
        // Prefix this target's ggml symbols (see sd_symbol_prefix.h).
        .unsafeFlags(["-include", "sd_symbol_prefix.h"]),
        .unsafeFlags(optFlags),
        .unsafeFlags(cpuFlags, .when(platforms: iOSOnlyPlatforms)),
    ]
let sdCXXSettings: [CXXSetting] =
    sdHeaderPaths.map { .headerSearchPath($0) } +
    sdDefines.map { .define($0) } + sdVersionSettingsCXX + [
        .define("GGML_USE_ACCELERATE", .when(platforms: iOSOnlyPlatforms)),
        .define("GGML_USE_METAL", .when(platforms: iOSOnlyPlatforms)),
        .define("GGML_METAL_EMBED_LIBRARY", .when(platforms: iOSOnlyPlatforms)),
        .unsafeFlags(["-w"]),
        .unsafeFlags(["-include", "sd_symbol_prefix.h"]),
        .unsafeFlags(optFlags),
        .unsafeFlags(cpuFlags, .when(platforms: iOSOnlyPlatforms)),
    ]

let csdiffusionTarget: Target = .target(
    name: "CSDiffusion",
    path: "Sources/CSDiffusion",
    exclude: [
        // ggml-metal is IN; only its shader sources (embedded via
        // generated/metal_embed) and its CMake file stay out. Other
        // non-CPU backends excluded.
        "ggml/src/ggml-metal/kernels", "ggml/src/ggml-metal/CMakeLists.txt",
        "ggml/src/ggml-cuda", "ggml/src/ggml-hip",
        "ggml/src/ggml-sycl", "ggml/src/ggml-vulkan", "ggml/src/ggml-opencl",
        "ggml/src/ggml-cann", "ggml/src/ggml-et", "ggml/src/ggml-hexagon",
        "ggml/src/ggml-musa", "ggml/src/ggml-openvino", "ggml/src/ggml-rpc",
        "ggml/src/ggml-virtgpu", "ggml/src/ggml-webgpu", "ggml/src/ggml-zdnn",
        "ggml/src/ggml-zendnn", "ggml/src/ggml-blas",
        "ggml/src/ggml-cpu/amx", "ggml/src/ggml-cpu/kleidiai",
        "ggml/src/ggml-cpu/spacemit",
        // Non-ARM ggml-cpu arch backends: SwiftPM compiles every .c in
        // the target and each arch's quants.c emits the same generic
        // symbols — keep arch/arm only, as upstream CMake does.
        "ggml/src/ggml-cpu/arch/x86", "ggml/src/ggml-cpu/arch/loongarch",
        "ggml/src/ggml-cpu/arch/powerpc", "ggml/src/ggml-cpu/arch/riscv",
        "ggml/src/ggml-cpu/arch/s390", "ggml/src/ggml-cpu/arch/wasm",
        "ggml/src/ggml-cpu/CMakeLists.txt", "ggml/src/CMakeLists.txt",
        // Data tables #included by their parent TU, not standalone.
        "thirdparty/utf8proc/utf8proc_data.c",
        "thirdparty/oniguruma/unicode_egcb_data.c",
        "thirdparty/oniguruma/unicode_fold_data.c",
        "thirdparty/oniguruma/unicode_property_data.c",
        "thirdparty/oniguruma/unicode_wb_data.c",
        // Other-GPU sd core dirs + template sources.
        "sd/core/cuda", "sd/core/metal", "sd/core/vulkan",
        "sd/api/templates",
        // Licenses / docs inside the vendored tree.
        "SD-LICENSE", "GGML-LICENSE",
        "sd/tokenizers/vocab/README.md",
    ],
    publicHeadersPath: "include",
    cSettings: sdCSettings,
    cxxSettings: sdCXXSettings,
    linkerSettings: [
        .linkedFramework("Accelerate", .when(platforms: iOSOnlyPlatforms)),
        .linkedFramework("Foundation", .when(platforms: iOSOnlyPlatforms)),
        .linkedFramework("Metal", .when(platforms: iOSOnlyPlatforms)),
        .linkedFramework("MetalKit", .when(platforms: iOSOnlyPlatforms)),
    ]
)

let package = Package(
    name: "RenderSpike",
    platforms: [
        .iOS("26.0"),
    ],
    products: [
        .library(name: "RenderSpikeApp", targets: ["RenderSpikeApp"]),
    ],
    dependencies: [],
    targets: [
        .target(
            name: "RenderSpikeApp",
            dependencies: [
                .target(name: "CSDiffusion", condition: .when(platforms: iOSOnlyPlatforms)),
                .target(name: "CLlama", condition: .when(platforms: iOSOnlyPlatforms)),
            ],
            path: "Sources/RenderSpikeApp"
        ),
        cllamaTarget,
        csdiffusionTarget,
    ],
    // C++17: upstream sd.cpp pins cxx_std_17 (its sources rely on
    // C++17 std::filesystem::path::u8string() returning std::string).
    cxxLanguageStandard: .cxx17
)
