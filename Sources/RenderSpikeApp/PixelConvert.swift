import Foundation

/// Packed-pixel layout conversions between the platform decode
/// format and the engine's packed RGB. Pure Foundation (no
/// CoreGraphics) so the host suite covers it — the device decode
/// in ImageUtil.loadRGB funnels through here.
enum PixelConvert {
    /// Drop the 4th byte of each pixel from 32-bit RGBA/RGBX data
    /// (row-major, tightly packed, 4 bytes/px) producing the
    /// packed interleaved RGB (3 bytes/px) the video engine's
    /// init frame expects. The source channels are copied
    /// verbatim — no premultiplication or colour conversion
    /// happens here. Returns nil on any size mismatch.
    static func rgb(fromRGBA rgba: Data, width: Int, height: Int) -> Data? {
        guard width > 0, height > 0, rgba.count == width * height * 4 else { return nil }
        var out = Data(count: width * height * 3)
        rgba.withUnsafeBytes { src in
            out.withUnsafeMutableBytes { dst in
                guard let s = src.baseAddress?.assumingMemoryBound(to: UInt8.self),
                      let d = dst.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
                let pixels = width * height
                for i in 0..<pixels {
                    d[i * 3] = s[i * 4]
                    d[i * 3 + 1] = s[i * 4 + 1]
                    d[i * 3 + 2] = s[i * 4 + 2]
                }
            }
        }
        return out
    }
}
