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
    var flashAttn: Bool = true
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
            box.onProgress = onProgress
            box.onPreview = onPreview
            box.onLogLine = onLogLine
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
                                            log: sdLogThunk)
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
                return .failure(NSError(domain: "SDEngine", code: Int(rc),
                                        userInfo: [NSLocalizedDescriptionKey: message.isEmpty ? "generation failed (\(rc))" : message]))
            }
            defer { sdw_free_image(outRGB) }
            let data = Data(bytes: outRGB, count: Int(outW * outH * 3))
            return .success(SDOutput(rgb: data, width: Int(outW), height: Int(outH)))
        }
    }

    func cancel() { sdw_cancel() }
}
