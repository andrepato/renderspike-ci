import Foundation
import AVFoundation
import CoreVideo

/// Frames (packed RGB) → H.264 MP4 at a fixed frame rate, via
/// AVAssetWriter. Used by the Video tab to package the engine's raw
/// frames. Runs off the main thread; completion-based.
enum VideoEncoder {
    enum EncodeError: Error { case writerSetup, pixelBuffer, append, finish(String) }

    static func encode(frames: [Data], width: Int, height: Int, fps: Int32,
                       to url: URL) async throws {
        try? FileManager.default.removeItem(at: url)
        let writer = try AVAssetWriter(outputURL: url, fileType: .mp4)
        let settings: [String: Any] = [
            AVVideoCodecKey: AVVideoCodecType.h264,
            AVVideoWidthKey: width,
            AVVideoHeightKey: height,
            AVVideoCompressionPropertiesKey: [
                AVVideoAverageBitRateKey: max(1_000_000, width * height * 4),
                AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel,
            ],
        ]
        let input = AVAssetWriterInput(mediaType: .video, outputSettings: settings)
        input.expectsMediaDataInRealTime = false
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(
            assetWriterInput: input,
            sourcePixelBufferAttributes: [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
                kCVPixelBufferWidthKey as String: width,
                kCVPixelBufferHeightKey as String: height,
            ])
        guard writer.canAdd(input) else { throw EncodeError.writerSetup }
        writer.add(input)
        guard writer.startWriting() else { throw EncodeError.writerSetup }
        writer.startSession(atSourceTime: .zero)

        let frameDuration = CMTime(value: 1, timescale: fps)
        var index: Int64 = 0
        for frame in frames {
            while !input.isReadyForMoreMediaData {
                try await Task.sleep(nanoseconds: 20_000_000)
            }
            guard let pool = adaptor.pixelBufferPool,
                  let buffer = makePixelBuffer(pool: pool, rgb: frame, width: width, height: height) else {
                throw EncodeError.pixelBuffer
            }
            let time = CMTimeMultiply(frameDuration, multiplier: Int32(index))
            if !adaptor.append(buffer, withPresentationTime: time) {
                throw EncodeError.append
            }
            index += 1
        }
        input.markAsFinished()
        await writer.finishWriting()
        if writer.status != .completed {
            throw EncodeError.finish(writer.error?.localizedDescription ?? "unknown writer error")
        }
    }

    private static func makePixelBuffer(pool: CVPixelBufferPool, rgb: Data,
                                        width: Int, height: Int) -> CVPixelBuffer? {
        var pixelBuffer: CVPixelBuffer?
        guard CVPixelBufferPoolCreatePixelBuffer(nil, pool, &pixelBuffer) == kCVReturnSuccess,
              let buffer = pixelBuffer else { return nil }
        CVPixelBufferLockBaseAddress(buffer, [])
        defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
        guard let base = CVPixelBufferGetBaseAddress(buffer) else { return nil }
        let bytesPerRow = CVPixelBufferGetBytesPerRow(buffer)
        let dest = base.assumingMemoryBound(to: UInt8.self)
        rgb.withUnsafeBytes { raw in
            guard let src = raw.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
            for y in 0..<height {
                for x in 0..<width {
                    let s = (y * width + x) * 3
                    let d = y * bytesPerRow + x * 4
                    dest[d + 0] = src[s + 2] // B
                    dest[d + 1] = src[s + 1] // G
                    dest[d + 2] = src[s + 0] // R
                    dest[d + 3] = 255        // A
                }
            }
        }
        return buffer
    }
}
