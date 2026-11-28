import Foundation

/// One gallery item's provenance: every generation is logged with
/// its model, LoRA, seed, settings and wall time (preflight skill —
/// claims rest on measured runs). Stored as a JSON sidecar next to
/// the media file in Documents/Gallery.
struct GenerationRecord: Codable, Identifiable, Sendable {
    var id: String
    var createdAt: Date
    var kind: String            // "image" | "video"
    var fileName: String
    var modelName: String
    var loraName: String?
    var prompt: String
    var negativePrompt: String
    var seed: Int
    var steps: Int
    var cfg: Double
    var sampler: String
    var width: Int
    var height: Int
    var wallSeconds: Double
    var note: String            // video: source still + frames/fps; image: backend/fallback notes

    var fileURL: URL { ModelCatalog.galleryDir.appendingPathComponent(fileName) }
    var sidecarURL: URL { ModelCatalog.galleryDir.appendingPathComponent(fileName + ".json") }
}

final class GalleryStore: @unchecked Sendable {
    static let shared = GalleryStore()
    private let lock = NSLock()

    func items() -> [GenerationRecord] {
        lock.withLock {
            let fm = FileManager.default
            guard let files = try? fm.contentsOfDirectory(at: ModelCatalog.galleryDir, includingPropertiesForKeys: nil) else { return [] }
            let decoder = JSONDecoder()
            decoder.dateDecodingStrategy = .iso8601
            return files.filter { $0.pathExtension == "json" }
                .compactMap { url -> GenerationRecord? in
                    guard let data = try? Data(contentsOf: url) else { return nil }
                    return try? decoder.decode(GenerationRecord.self, from: data)
                }
                .sorted { $0.createdAt > $1.createdAt }
        }
    }

    @discardableResult
    func saveImage(rgb: Data, width: Int, height: Int, record: GenerationRecord) -> GenerationRecord? {
        guard let png = ImageUtil.pngData(rgb: rgb, width: width, height: height) else { return nil }
        return save(data: png, record: record)
    }

    @discardableResult
    func save(data: Data, record: GenerationRecord) -> GenerationRecord? {
        lock.withLock {
            do {
                try data.write(to: record.fileURL, options: [.atomic])
                let encoder = JSONEncoder()
                encoder.dateEncodingStrategy = .iso8601
                encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
                try encoder.encode(record).write(to: record.sidecarURL, options: [.atomic])
                return record
            } catch {
                return nil
            }
        }
    }

    /// Write only the JSON sidecar — for media files another
    /// component already wrote to `record.fileURL` (the video
    /// encoder streams the MP4 itself).
    func saveSidecarOnly(_ record: GenerationRecord) {
        lock.withLock {
            let encoder = JSONEncoder()
            encoder.dateEncodingStrategy = .iso8601
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            try? encoder.encode(record).write(to: record.sidecarURL, options: [.atomic])
        }
    }

    func delete(_ record: GenerationRecord) {
        lock.withLock {
            try? FileManager.default.removeItem(at: record.fileURL)
            try? FileManager.default.removeItem(at: record.sidecarURL)
        }
    }

    static func makeFileName(kind: String) -> String {
        let formatter = DateFormatter()
        formatter.dateFormat = "yyyyMMdd-HHmmss"
        let stamp = formatter.string(from: Date())
        let suffix = String(UUID().uuidString.prefix(6)).lowercased()
        return kind == "video" ? "video-\(stamp)-\(suffix).mp4" : "img-\(stamp)-\(suffix).png"
    }
}
