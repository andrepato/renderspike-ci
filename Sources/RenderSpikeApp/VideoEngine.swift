import Foundation
import CSDiffusion

// C callbacks for the video wrapper (file scope; state rides in
// userData, mirroring SDEngine's box pattern).
private func vidProgressThunk(_ step: Int32, _ steps: Int32, _ userData: UnsafeMutableRawPointer?) {
    guard let userData else { return }
    let box = Unmanaged<VideoCallbackBox>.fromOpaque(userData).takeUnretainedValue()
    box.onProgress?(Int(step), Int(steps))
}

private func vidLogThunk(_ line: UnsafePointer<CChar>?, _ userData: UnsafeMutableRawPointer?) {
    guard let userData, let line else { return }
    let box = Unmanaged<VideoCallbackBox>.fromOpaque(userData).takeUnretainedValue()
    box.onLogLine?(String(cString: line))
}

private final class VideoCallbackBox: @unchecked Sendable {
    var onProgress: (@Sendable (Int, Int) -> Void)?
    var onLogLine: (@Sendable (String) -> Void)?
}

struct VideoRequest: Sendable {
    var diffusionPath: String
    var vaePath: String
    var llmPath: String
    var prompt: String
    var negativePrompt: String
    var initRGB: Data
    var width: Int
    var height: Int
    var frames: Int = 81          // 5 s at 16 fps
    var fps: Int = 16
    var steps: Int = 30
    var cfgScale: Float = 5.0
    var seed: Int64 = 42
}

struct VideoOutput: Sendable {
    /// All frames concatenated, each width*height*3 interleaved RGB.
    var framesRGB: Data
    var frameCount: Int
    var width: Int
    var height: Int
}

/// Serialised Wan image-to-video engine (the vendored
/// stable-diffusion.cpp sd_generate_video path via sdw_generate_video).
/// One run at a time; cancel() is thread-safe.
final class VideoEngine: @unchecked Sendable {
    static let shared = VideoEngine()
    private let queue = DispatchQueue(label: "renderspike.video")
    private let box = VideoCallbackBox()

    /// Blocking — call from a background queue (not main).
    func generate(_ request: VideoRequest,
                  onProgress: @escaping @Sendable (Int, Int) -> Void,
                  onLogLine: @escaping @Sendable (String) -> Void) -> Result<VideoOutput, NSError> {
        queue.sync {
            box.onProgress = onProgress
            box.onLogLine = onLogLine
            defer { box.onProgress = nil; box.onLogLine = nil }

            var outRGB: UnsafeMutablePointer<UInt8>?
            var outFrames: Int32 = 0
            var outW: Int32 = 0
            var outH: Int32 = 0
            var errBuf = [CChar](repeating: 0, count: 1024)

            let rc: Int32 = request.diffusionPath.withCString { diffusion in
                request.vaePath.withCString { vae in
                    request.llmPath.withCString { llm in
                        request.prompt.withCString { prompt in
                            request.negativePrompt.withCString { negative in
                                request.initRGB.withUnsafeBytes { (raw: UnsafeRawBufferPointer) -> Int32 in
                                    let initPtr = raw.baseAddress?.assumingMemoryBound(to: UInt8.self)
                                    var params = sdw_video_params_t(
                                        diffusion_model_path: diffusion,
                                        vae_path: vae,
                                        llm_path: llm,
                                        prompt: prompt,
                                        negative_prompt: negative,
                                        init_image: initPtr,
                                        width: Int32(request.width),
                                        height: Int32(request.height),
                                        video_frames: Int32(request.frames),
                                        fps: Int32(request.fps),
                                        steps: Int32(request.steps),
                                        cfg_scale: request.cfgScale,
                                        seed: request.seed,
                                        log: vidLogThunk)
                                    return sdw_generate_video(&params, vidProgressThunk,
                                                              Unmanaged.passUnretained(box).toOpaque(),
                                                              &outRGB, &outFrames, &outW, &outH,
                                                              &errBuf, 1024)
                                }
                            }
                        }
                    }
                }
            }
            guard rc == 0, let outRGB else {
                let message = String(cString: errBuf)
                return .failure(NSError(domain: "VideoEngine", code: Int(rc),
                                        userInfo: [NSLocalizedDescriptionKey: message.isEmpty ? "video generation failed (\(rc))" : message]))
            }
            defer { sdw_free_image(outRGB) }
            // The engine aligns sizes to the model grid — the
            // wrapper returns the RESULT's dims; slice with those.
            let frameBytes = Int(outW * outH * 3)
            let data = Data(bytes: outRGB, count: frameBytes * Int(outFrames))
            return .success(VideoOutput(framesRGB: data, frameCount: Int(outFrames),
                                        width: Int(outW), height: Int(outH)))
        }
    }

    func cancel() { sdw_video_cancel() }
}
