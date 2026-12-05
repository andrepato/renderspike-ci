import Foundation
import CoreGraphics
import ImageIO

/// Packed-RGB (interleaved, 3 bytes/px) conversions shared by the
/// engine outputs, gallery saves and the video encoder.
enum ImageUtil {
    static func cgImage(rgb: Data, width: Int, height: Int) -> CGImage? {
        guard rgb.count >= width * height * 3 else { return nil }
        let data = rgb as CFData
        guard let provider = CGDataProvider(data: data) else { return nil }
        return CGImage(width: width, height: height,
                       bitsPerComponent: 8, bitsPerPixel: 24,
                       bytesPerRow: width * 3,
                       space: CGColorSpaceCreateDeviceRGB(),
                       bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
                       provider: provider,
                       decode: nil, shouldInterpolate: false,
                       intent: .defaultIntent)
    }

    static func pngData(rgb: Data, width: Int, height: Int) -> Data? {
        guard let image = cgImage(rgb: rgb, width: width, height: height) else { return nil }
        let out = NSMutableData()
        guard let dest = CGImageDestinationCreateWithData(out, "public.png" as CFString, 1, nil) else { return nil }
        CGImageDestinationAddImage(dest, image, nil)
        guard CGImageDestinationFinalize(dest) else { return nil }
        return out as Data
    }

    /// Decode an image file to packed interleaved RGB (the video
    /// engine's init-frame format). Returns nil on any decode issue.
    ///
    /// Build 12 fix: the render target is a 32-bit RGBX context,
    /// NOT 24-bit. CoreGraphics bitmap contexts do not support
    /// 24-bit RGB (3 bytes/px) — CGContext creation returned nil
    /// for every input, so this returned nil for every still and
    /// the Video tab always reported "could not be decoded" even
    /// though the same file decoded fine for the picker thumbnail
    /// (UIImage uses a supported format internally). The alpha
    /// byte of the supported 32-bit layout is stripped explicitly
    /// by PixelConvert.
    static func loadRGB(fromFile url: URL) -> (rgb: Data, width: Int, height: Int)? {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else { return nil }
        let width = image.width
        let height = image.height
        guard width > 0, height > 0 else { return nil }
        var rgba = Data(count: width * height * 4)
        let drawn = rgba.withUnsafeMutableBytes { raw -> Bool in
            guard let base = raw.baseAddress,
                  let ctx = CGContext(data: base, width: width, height: height,
                                      bitsPerComponent: 8, bytesPerRow: width * 4,
                                      space: CGColorSpaceCreateDeviceRGB(),
                                      bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)
            else { return false }
            ctx.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
            return true
        }
        guard drawn, let rgb = PixelConvert.rgb(fromRGBA: rgba, width: width, height: height)
        else { return nil }
        return (rgb, width, height)
    }

    /// Load a PNG/JPEG file's pixel size without decoding it fully.
    static func pixelSize(ofFile url: URL) -> (width: Int, height: Int)? {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let props = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
              let w = props[kCGImagePropertyPixelWidth] as? Int,
              let h = props[kCGImagePropertyPixelHeight] as? Int else { return nil }
        return (w, h)
    }
}
