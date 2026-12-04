import Foundation

/// The model catalogue: every model the studio can use, where its
/// files live, and whether they are present AND verified. The app
/// ships with no models bundled — capability arrives by download or
/// Files import, and a file only counts as present after it passes
/// header + SHA-256 validation (a `.sha256` marker file written by
/// the Downloader after a successful verify). Size alone never
/// counts (standing preflight rule).

struct ModelFileSpec: Codable, Sendable, Equatable {
    /// On-disk file name inside Documents/Models.
    var fileName: String
    /// Direct-download URL, or nil when the file is Files-import only.
    var urlString: String?
    /// Expected size in bytes from the publisher (-1 = unknown).
    var size: Int64
    /// Expected SHA-256 (lowercase hex), or nil when the publisher
    /// does not publish one — header validation still applies.
    var sha256: String?
    /// "checkpoint" | "vae" | "textEncoder" | "lora"
    var role: String

    var url: URL? { urlString.flatMap(URL.init(string:)) }
}

struct ModelEntry: Identifiable, Sendable {
    enum Kind: Sendable { case checkpoint, loraSlot, videoSet }
    var id: String
    var name: String
    var kind: Kind
    var blurb: String
    var files: [ModelFileSpec]

    var totalBytes: Int64 { files.reduce(0) { $0 + max(0, $1.size) } }
}

enum ModelCatalog {
    // MARK: - Catalogue (URLs/sizes/hashes verified against the
    // publishers' Hugging Face metadata — see BUILD-REPORT.md).

    static let lustify = ModelEntry(
        id: "lustify-apex-v8",
        name: "LUSTIFY Apex V8 (SDXL)",
        kind: .checkpoint,
        blurb: "SDXL checkpoint, single file. Files import only: the publisher distributes this file through a gated page, and no independently verified mirror exists, so the app does not download it. Import validation checks the file header.",
        files: [
            ModelFileSpec(
                fileName: "lustifyNSFWCheckpoint_apexV8.safetensors",
                urlString: nil,
                size: -1,
                sha256: nil,
                role: "checkpoint"),
        ])

    static let juggernaut = ModelEntry(
        id: "juggernaut-xl-v9",
        name: "Juggernaut XL v9 (SDXL)",
        kind: .checkpoint,
        blurb: "SDXL checkpoint, single file, from the publisher's repository. General-purpose control model.",
        files: [
            ModelFileSpec(
                fileName: "Juggernaut-XL_v9_RunDiffusionPhoto_v2.safetensors",
                urlString: "https://huggingface.co/RunDiffusion/Juggernaut-XL-v9/resolve/main/Juggernaut-XL_v9_RunDiffusionPhoto_v2.safetensors",
                size: 7_105_348_188,
                sha256: "c9e3e68f89b8e38689e1097d4be4573cf308de4e3fd044c64ca697bdb4aa8bca",
                role: "checkpoint"),
        ])

    static let loraSlot = ModelEntry(
        id: "lora-import",
        name: "LoRA (Files import)",
        kind: .loraSlot,
        blurb: "Import .safetensors LoRA files from Files. Imported LoRAs appear in the Create tab.",
        files: [])

    static let wanVideo = ModelEntry(
        id: "wan22-ti2v-5b",
        name: "Wan 2.2 TI2V 5B (video)",
        kind: .videoSet,
        blurb: "Image-to-video set: diffusion model (GGUF Q5_K_M), VAE and text encoder (GGUF Q4_K_M). All three files are required before the Video tab can run. No distilled step-reduction LoRA exists for this model; generation uses full step counts.",
        files: [
            ModelFileSpec(
                fileName: "Wan2.2-TI2V-5B-Q5_K_M.gguf",
                urlString: "https://huggingface.co/QuantStack/Wan2.2-TI2V-5B-GGUF/resolve/main/Wan2.2-TI2V-5B-Q5_K_M.gguf",
                size: 3_810_603_360,
                sha256: "4424633a876511b9be58a41119f7c9d762ea92b3cb74649cdb43cac850e42dba",
                role: "checkpoint"),
            ModelFileSpec(
                fileName: "wan2.2_vae.safetensors",
                urlString: "https://huggingface.co/Comfy-Org/Wan-2.2/resolve/main/split_files/vae/wan2.2_vae.safetensors",
                size: 1_409_400_960,
                sha256: "e40321bd36b9709991dae2530eb4ac303dd168276980d3e9bc4b6e2b75fed156",
                role: "vae"),
            ModelFileSpec(
                fileName: "umt5-xxl-encoder-Q4_K_M.gguf",
                urlString: "https://huggingface.co/city96/umt5-xxl-encoder-gguf/resolve/main/umt5-xxl-encoder-Q4_K_M.gguf",
                size: 3_655_145_312,
                sha256: "17cf97a5bbbc60a646d6105b832b6f657ce904a8a1ad970e4b59df0c67584a40",
                role: "textEncoder"),
        ])

    static let entries: [ModelEntry] = [lustify, juggernaut, loraSlot, wanVideo]

    static func entry(id: String) -> ModelEntry? { entries.first { $0.id == id } }
    static func file(named name: String) -> ModelFileSpec? {
        entries.flatMap(\.files).first { $0.fileName == name }
    }
    static func entry(containingFile name: String) -> ModelEntry? {
        entries.first { $0.files.contains { $0.fileName == name } }
    }

    // MARK: - On-disk layout

    static var modelsDir: URL {
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        let dir = docs.appendingPathComponent("Models", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }
    static var lorasDir: URL {
        let dir = modelsDir.appendingPathComponent("loras", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }
    static var galleryDir: URL {
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        let dir = docs.appendingPathComponent("Gallery", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }
    static func url(forFile name: String) -> URL { modelsDir.appendingPathComponent(name) }
    static func stagingURL(forFile name: String) -> URL { modelsDir.appendingPathComponent(name + ".verifying") }
    static func markerURL(forFile name: String) -> URL { modelsDir.appendingPathComponent(name + ".sha256") }

    /// Segmented downloads (Build 3): per-segment part files and
    /// the persisted segment offsets for one catalogue file.
    static func partsDir(forFile name: String) -> URL {
        let dir = modelsDir.appendingPathComponent(name + ".parts", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }
    static func partURL(forFile name: String, segment: Int) -> URL {
        partsDir(forFile: name).appendingPathComponent("seg-\(segment).part")
    }
    static func segmentStateURL(forFile name: String) -> URL {
        modelsDir.appendingPathComponent(name + ".segments.json")
    }

    // MARK: - Verification status

    enum FileStatus: Equatable, Sendable {
        case missing
        case presentUnverified        // file exists but no valid marker
        case verified                 // marker matches current file hash record + size
    }

    /// A file counts as verified only when the marker exists, the
    /// recorded hash equals the catalogue hash (when one is known),
    /// and the on-disk size equals the expected size (when known).
    static func status(of spec: ModelFileSpec) -> FileStatus {
        let fm = FileManager.default
        let path = url(forFile: spec.fileName).path
        guard fm.fileExists(atPath: path) else { return .missing }
        if spec.size > 0 {
            let attrs = try? fm.attributesOfItem(atPath: path)
            let onDisk = (attrs?[.size] as? NSNumber)?.int64Value ?? -1
            if onDisk != spec.size { return .presentUnverified }
        }
        guard let marker = try? String(contentsOf: markerURL(forFile: spec.fileName), encoding: .utf8) else {
            return .presentUnverified
        }
        let recorded = marker.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if let expected = spec.sha256 {
            return recorded == expected.lowercased() ? .verified : .presentUnverified
        }
        return recorded.isEmpty ? .presentUnverified : .verified
    }

    static func isReady(_ entry: ModelEntry) -> Bool {
        !entry.files.isEmpty && entry.files.allSatisfy { status(of: $0) == .verified }
    }

    static func readyCheckpoints() -> [ModelEntry] {
        entries.filter { $0.kind == .checkpoint && isReady($0) }
    }

    /// Imported LoRAs available to the Create/Video tabs.
    static func importedLoRAs() -> [URL] {
        let files = (try? FileManager.default.contentsOfDirectory(at: lorasDir, includingPropertiesForKeys: nil)) ?? []
        return files.filter { $0.pathExtension.lowercased() == "safetensors" }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
    }

    // MARK: - Storage preflight (pure — host-tested)

    /// Working margin kept free on top of the bytes still needed:
    /// staging copies, the OS, and the gallery need headroom.
    static let workingMarginBytes: Int64 = 512 * 1024 * 1024

    static func freeDiskBytes() -> Int64 {
        let url = modelsDir
        #if canImport(Darwin)
        if let values = try? url.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]),
           let capacity = values.volumeAvailableCapacityForImportantUsage {
            return capacity
        }
        #endif
        if let attrs = try? FileManager.default.attributesOfFileSystem(forPath: url.path),
           let free = (attrs[.systemFreeSize] as? NSNumber)?.int64Value {
            return free
        }
        return -1
    }

    /// Bytes that still have to arrive for this entry (files not yet
    /// verified). Unknown-size files contribute 0 — the per-file
    /// check before each transfer covers those.
    static func bytesStillNeeded(for entry: ModelEntry) -> Int64 {
        entry.files.reduce(0) { sum, spec in
            status(of: spec) == .verified ? sum : sum + max(0, spec.size)
        }
    }

    /// Exact shortfall if a download of `needed` bytes cannot fit in
    /// `free` bytes while keeping the working margin; nil when it fits.
    static func shortfall(needed: Int64, free: Int64, margin: Int64 = workingMarginBytes) -> Int64? {
        guard free >= 0 else { return nil } // unknown capacity: per-file checks still apply
        let deficit = needed + margin - free
        return deficit > 0 ? deficit : nil
    }

    static func humanBytes(_ bytes: Int64) -> String {
        if bytes < 0 { return "unknown size" }
        let f = ByteCountFormatter()
        f.countStyle = .file
        return f.string(fromByteCount: bytes)
    }

    // MARK: - File inspection + streamed copying (pure — host-tested)

    /// Header validation: safetensors files start with an 8-byte
    /// little-endian JSON header length followed by a JSON object;
    /// GGUF files start with the "GGUF" magic. Anything else is not
    /// a model file we can use. Reads ONLY the length prefix + the
    /// header bytes — never the whole file (a checkpoint is ~7 GB).
    static func headerProblem(at url: URL) -> String? {
        guard let handle = try? FileHandle(forReadingFrom: url) else { return "file cannot be opened" }
        defer { try? handle.close() }
        guard let head = try? handle.read(upToCount: 8), head.count == 8 else { return "file is too small" }
        let bytes = [UInt8](head)
        if bytes[0] == 0x47, bytes[1] == 0x47, bytes[2] == 0x55, bytes[3] == 0x46 { return nil } // "GGUF"
        var headerLen: UInt64 = 0
        for i in 0..<8 { headerLen |= UInt64(bytes[i]) << (8 * i) }
        guard headerLen > 0, headerLen < 512 * 1024 * 1024 else { return "safetensors header length is implausible" }
        guard let jsonData = try? handle.read(upToCount: Int(headerLen)), jsonData.count == Int(headerLen) else {
            return "safetensors header is truncated"
        }
        guard (try? JSONSerialization.jsonObject(with: jsonData)) is [String: Any] else {
            return "safetensors header is not valid JSON"
        }
        return nil
    }

    /// Copy a file in 1 MiB chunks — constant memory regardless of
    /// file size — reporting cumulative progress; the progress
    /// closure returns false to cancel. Returns the total bytes
    /// copied. Throws StreamCopyFailure naming the step that failed
    /// so callers can show the actual failure, never a bare
    /// "import failed".
    static func streamCopy(from source: URL, to destination: URL,
                           progress: @Sendable (Int64) -> Bool) throws -> Int64 {
        guard let input = try? FileHandle(forReadingFrom: source) else {
            throw StreamCopyFailure(step: .openSource, bytesWritten: 0, underlying: nil)
        }
        defer { try? input.close() }
        try? FileManager.default.removeItem(at: destination)
        _ = FileManager.default.createFile(atPath: destination.path, contents: nil)
        guard let output = try? FileHandle(forWritingTo: destination) else {
            throw StreamCopyFailure(step: .createDestination, bytesWritten: 0, underlying: nil)
        }
        defer { try? output.close() }
        var total: Int64 = 0
        while true {
            let chunk: Data
            do {
                chunk = try input.read(upToCount: 1 << 20) ?? Data()
            } catch {
                throw StreamCopyFailure(step: .read, bytesWritten: total, underlying: error)
            }
            if chunk.isEmpty { break }
            do {
                try output.write(contentsOf: chunk)
            } catch {
                throw StreamCopyFailure(step: .write, bytesWritten: total, underlying: error)
            }
            total += Int64(chunk.count)
            if !progress(total) {
                throw StreamCopyFailure(step: .cancelled, bytesWritten: total, underlying: nil)
            }
        }
        return total
    }
}

/// Which step of a streamed copy failed, so the import UI can name
/// the actual failure (André's standing no-silent-no-ops rule).
struct StreamCopyFailure: Error {
    enum Step: String {
        case openSource, createDestination, read, write, cancelled
    }
    var step: Step
    var bytesWritten: Int64
    var underlying: Error?
}
