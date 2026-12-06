import Foundation
import CSDiffusion

// C callbacks (file scope; capture nothing — state rides in userData).
private func sdProgressThunk(_ step: Int32, _ steps: Int32, _ userData: UnsafeMutableRawPointer?) {
    guard let userData else { return }
    let box = Unmanaged<SDCallbackBox>.fromOpaque(userData).takeUnretainedValue()
    box.onProgress?(Int(step), Int(steps))
}

private func sdPreviewThunk(_ rgb: UnsafePointer<UInt8>?, _ width: Int32, _ height: Int32,
                            _ step: Int32, _ userData: UnsafeMutableRawPointer?) {
    guard let userData, let rgb, width > 0, height > 0 else { return }
    let box = Unmanaged<SDCallbackBox>.fromOpaque(userData).takeUnretainedValue()
    let data = Data(bytes: rgb, count: Int(width * height * 3))
    box.onPreview?(data, Int(width), Int(height), Int(step))
}

private func sdLogThunk(_ line: UnsafePointer<CChar>?, _ userData: UnsafeMutableRawPointer?) {
    guard let userData, let line else { return }
    let box = Unmanaged<SDCallbackBox>.fromOpaque(userData).takeUnretainedValue()
    box.onLogLine?(String(cString: line))
}

private final class SDCallbackBox: @unchecked Sendable {
    var onProgress: (@Sendable (Int, Int) -> Void)?
    var onPreview: (@Sendable (Data, Int, Int, Int) -> Void)?
    var onLogLine: (@Sendable (String) -> Void)?
}

struct SDRequest: Sendable {
    var modelPath: String
    var vaePath: String?
    var prompt: String
    var negativePrompt: String
    var width: Int
    var height: Int
    var steps: Int
    var seed: Int
    var cfgScale: Float = 7.0
    var sampler: String = "DPM++ 2M Karras"
    // Engine optimisation surface (vendored wrapper): per-module
    // backend assignment, weight type, flash attention, tiled VAE.
    var backend: String = "metal"
    var wtype: String? = nil
    var tensorTypeRules: String? = nil
    /// Build 6: "allow flash attention" — the wrapper now resolves
    /// this to the engine's flash_attn_mode "auto" (its on-device
    /// probe executes candidate flash-attn graphs on the real
    /// backend and only enables the path when one completes and
    /// wins); false resolves to "off". It is NEVER forced "on" any
    /// more: Build 5's forced-on diffusion flash attention is the
    /// prime suspect in the on-device UNet engine_execute failure
    /// (see sd_wrapper.cpp).
    var flashAttn: Bool = true
    /// Build 11: per-node Metal graph-debug logging
    /// (GGML_METAL_GRAPH_DEBUG). Diagnostics-only: Build 10's
    /// device record showed the per-node encode log path
    /// dominating per-step time (~18 s/step, 60,070 lines for a
    /// 15-step partial run). Off in normal runs; the Create
    /// settings toggle turns it on for a diagnostics run.
    var graphDebug: Bool = false
    /// Build 13: preview interval in steps (the wrapper's default
    /// is 5). The engine's preview op logs per-channel latent
    /// statistics at every preview point, so the short diagnostic
    /// run sets 1 and gets the full per-step latent trajectory.
    var previewInterval: Int = 5
    /// Build 13: true when this request is the Create tab's short
    /// diagnostic run (5 steps, fixed seed) — recorded in the
    /// diagnostics header so the record self-describes.
    var diagnosticRun: Bool = false
    /// Build 13: forced segmented UNet compute (the behaviour of
    /// every build so far). False runs the monolithic graph — a
    /// diagnostic comparison for the segmented handoff, viable
    /// only at small canvas (the watchdog kills the monolithic
    /// graph at full size).
    var segmentedCompute: Bool = true

    /// One-line run context appended to a surfaced generation
    /// failure (Build 6): everything needed to diagnose the run
    /// from a screenshot of the error alone — size, steps, sampler,
    /// CFG, the flash-attention mode actually in force, backend,
    /// and the device's memory position at failure time.
    /// Build 7: `resolvedFA` is the mode the engine's probe
    /// ACTUALLY resolved (extracted from its own ENC FA / probe
    /// log lines by the diagnostics recorder) — Build 6 printed
    /// only the requested "auto", which is exactly what a
    /// falsified fix must not do.
    func failureContext(resolvedFA: String?) -> String {
        let phys = Double(ProcessInfo.processInfo.physicalMemory) / 1_073_741_824
        let avail = Double(os_proc_available_memory()) / 1_073_741_824
        let fa = "flash-attn \(flashAttn ? "auto" : "off") · resolved \(resolvedFA ?? "unknown")"
        return "[\(width)×\(height) · \(steps) steps · \(sampler) · CFG \(String(format: "%.1f", cfgScale)) · \(fa) · backend \(backend) · device RAM \(String(format: "%.0f", phys)) GB · avail \(String(format: "%.1f", avail)) GB]"
    }
    var vaeTileSize: Int = 512
    var loraPath: String? = nil
    var loraStrength: Float = 1.0
}

struct SDOutput: Sendable {
    var rgb: Data
    var width: Int
    var height: Int
}

private func withOptCString(_ s: String?, _ body: (UnsafePointer<CChar>?) -> Int32) -> Int32 {
    if let s { return s.withCString { body($0) } }
    return body(nil)
}

/// Serialised stable-diffusion.cpp engine (image path). One
/// generate at a time; cancel() is thread-safe. The wrapper retries
/// once on CPU if a Metal context fails to initialise, and logs the
/// fallback through the log callback.
final class SDEngine: @unchecked Sendable {
    static let shared = SDEngine()
    private let queue = DispatchQueue(label: "renderspike.sd")
    private let box = SDCallbackBox()

    var engineVersion: String { String(cString: sdw_version()) }

    /// Blocking — call from a background queue (not main).
    func generate(_ request: SDRequest,
                  onProgress: @escaping @Sendable (Int, Int) -> Void,
                  onPreview: @escaping @Sendable (Data, Int, Int, Int) -> Void,
                  onLogLine: @escaping @Sendable (String) -> Void) -> Result<SDOutput, NSError> {
        queue.sync {
            // Build 7: full diagnostics record for this run.
            // Every engine/wrapper line lands in the persisted
            // record (Documents/diagnostics), timestamped; the
            // caller's callbacks still fire as before.
            let diag = GenerateDiagnostics.shared
            let appVersion = Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? "?"
            let appBuild = Bundle.main.infoDictionary?["CFBundleVersion"] as? String ?? "?"
            diag.begin(header: [
                "=== RenderSpike generate diagnostics ===",
                "app=\(appVersion) (\(appBuild)) engine=\(engineVersion)",
                "model=\(request.modelPath)",
                "prompt=\(request.prompt)",
                "negative=\(request.negativePrompt)",
                "size=\(request.width)x\(request.height) steps=\(request.steps) seed=\(request.seed) cfg=\(request.cfgScale) sampler=\(request.sampler)",
                "flash_attn_requested=\(request.flashAttn ? "auto" : "off") backend=\(request.backend) graph_debug=\(request.graphDebug ? "on" : "off") diagnostic_run=\(request.diagnosticRun ? "on" : "off") preview_interval=\(request.previewInterval) segmented=\(request.segmentedCompute ? "on" : "off")",
                "metal \(MetalSnapshot.line())",
            ])
            box.onProgress = { step, steps in
                diag.appendLine("DIAG step \(step)/\(steps)")
                onProgress(step, steps)
            }
            box.onPreview = { data, w, h, step in
                diag.notePreview()
                onPreview(data, w, h, step)
            }
            box.onLogLine = { line in
                diag.appendLine(line)
                onLogLine(line)
            }
            defer { box.onProgress = nil; box.onPreview = nil; box.onLogLine = nil }

            var outRGB: UnsafeMutablePointer<UInt8>?
            var outW: Int32 = 0
            var outH: Int32 = 0
            var errBuf = [CChar](repeating: 0, count: 1024)

            // Display name → engine strings (vendored options.cpp).
            let engineSampler: (method: String, scheduler: String?) = switch request.sampler {
            case "DPM++ 2M Karras": ("dpm++2m", "karras")
            case "DPM++ SDE Karras": ("dpm++2m_sde", "karras")
            default: ("euler_a", nil)
            }

            diag.waypoint("engine-call", detail: "sdw_generate")
            let rc: Int32 = request.modelPath.withCString { model in
                request.prompt.withCString { prompt in
                    request.negativePrompt.withCString { negative in
                        request.backend.withCString { backend in
                            withOptCString(request.vaePath) { vae in
                                withOptCString(request.wtype) { wtype in
                                    withOptCString(request.tensorTypeRules) { rules in
                                    withOptCString(request.loraPath) { lora in
                                    engineSampler.method.withCString { method in
                                    withOptCString(engineSampler.scheduler) { scheduler in
                                        var params = sdw_params_t(
                                            model_path: model, vae_path: vae,
                                            prompt: prompt, negative_prompt: negative,
                                            width: Int32(request.width), height: Int32(request.height),
                                            steps: Int32(request.steps), seed: Int32(request.seed),
                                            cfg_scale: request.cfgScale, n_threads: 0,
                                            backend: backend, wtype: wtype,
                                            tensor_type_rules: rules,
                                            flash_attn: request.flashAttn ? 1 : 0,
                                            vae_tile_size: Int32(request.vaeTileSize),
                                            lora_path: lora,
                                            lora_multiplier: request.loraStrength,
                                            sampler_method: method,
                                            sampler_scheduler: scheduler,
                                            log: sdLogThunk,
                                            graph_debug: request.graphDebug ? 1 : 0,
                                            preview_interval: Int32(request.previewInterval),
                                            segmented_compute: request.segmentedCompute ? 1 : 0)
                                        return sdw_generate(&params, sdProgressThunk, sdPreviewThunk,
                                                            Unmanaged.passUnretained(box).toOpaque(),
                                                            &outRGB, &outW, &outH, &errBuf, 1024)
                                    }
                                    }
                                    }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            guard rc == 0, let outRGB else {
                let message = String(cString: errBuf)
                let text = message.isEmpty ? "generation failed (\(rc))" : message
                diag.waypoint("generate-failed", detail: "rc=\(rc)")
                diag.finish(outcome: "failed", errorText: text)
                return .failure(NSError(domain: "SDEngine", code: Int(rc),
                                        userInfo: [NSLocalizedDescriptionKey: text]))
            }
            defer { sdw_free_image(outRGB) }
            let data = Data(bytes: outRGB, count: Int(outW * outH * 3))
            diag.waypoint("generate-succeeded", detail: "\(outW)x\(outH)")
            diag.finish(outcome: "success", errorText: nil)
            return .success(SDOutput(rgb: data, width: Int(outW), height: Int(outH)))
        }
    }

    func cancel() { sdw_cancel() }
}
