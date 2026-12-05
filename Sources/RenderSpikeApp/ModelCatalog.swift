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
    /// The tensor-layout family this file's safetensors header
    /// must match (Build 5), or nil when no signature is pinned
    /// (structural offset validation still applies).
    var family: ModelFamily? = nil

    var url: URL? { urlString.flatMap(URL.init(string:)) }
}

/// The tensor-layout family a catalogue safetensors file must
/// have. Header-only validation (Builds 1–4) could not tell a
/// truncated file or a wrong-architecture file from a good one:
/// both parse as JSON and only fail inside the engine at
/// generation time (André's 2026-12-05 LUSTIFY import showed
/// Ready, then sd.cpp refused its tensors).
enum ModelFamily: String, Codable, Sendable {
    case sdxlCheckpoint

    /// What the family signature looks for, in user terms.
    var expectation: String {
        switch self {
        case .sdxlCheckpoint: return "an SDXL checkpoint (model.diffusion_model.* UNet tensors)"
        }
    }
}

/// Outcome of a full structural validation of a safetensors
/// file (Build 5): header parse + every tensor's data_offsets
/// checked against the real file size + (when the catalogue
/// pins a family) the tensor-key signature. A file that fails
/// must never present as Ready — these are exactly the defects
/// that otherwise surface only inside the engine at generation
/// time ("data offsets out of bounds for tensor ...").
enum SafetensorsValidation: Equatable, Sendable {
    case ok(tensorCount: Int)
    /// Not a readable safetensors file at all (implausible
    /// length prefix, truncated header, invalid JSON, GGUF...).
    case notSafetensors(String)
    /// A tensor's offsets are missing or not a sane range.
    case malformedOffsets(String)
    /// The header promises more data than the file holds:
    /// expectedBytes is the size the header implies
    /// (8 + header + largest tensor end), actualBytes the
    /// real file size.
    case incomplete(expectedBytes: Int64, actualBytes: Int64)
    /// The tensor keys are a different architecture's;
    /// `found` describes the layout actually present.
    case wrongFamily(found: String)

    var isOK: Bool { if case .ok = self { return true }; return false }
}

struct ModelEntry: Identifiable, Sendable {
    enum Kind: Sendable { case checkpoint, loraSlot, videoSet, textModel }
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
        blurb: "SDXL checkpoint, single file. The publisher's page needs a sign-in and defaults to the incompatible V10 (Krea 2) file, so the app downloads a byte-identical copy from a Hugging Face mirror — size and SHA-256 are pinned below and verified after download (mirror LFS hash == the publisher's Civitai hash for APEX V8; the file's own header confirms the SDXL layout and the exact byte count). Files import stays available and passes the same full validation.",
        files: [
            ModelFileSpec(
                fileName: "lustifyNSFWCheckpoint_apexV8.safetensors",
                urlString: "https://huggingface.co/magic1988/lustify-apex-checkpoint/resolve/main/lustifyNSFWCheckpoint_apexV8.safetensors",
                size: 6_938_044_450,
                sha256: "6d2828e22e259d25cc5b965e47a8c53647a7e6edd3406560d2559d1128171bdb",
                role: "checkpoint",
                family: .sdxlCheckpoint),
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
                role: "checkpoint",
                family: .sdxlCheckpoint),
        ])

    /// Build 6: the Create tab's prompt assistant — an
    /// abliterated Qwen3-8B (huihui-ai's refusal-removed build,
    /// GGUF-quantised by mradermacher) that writes image prompts
    /// from a rough idea and improves the user's own prompts,
    /// adult content included, entirely on-device. Verified
    /// against the Hugging Face API 2026-12-05: size and LFS
    /// SHA-256 below match the repo metadata exactly, and a
    /// ranged fetch confirmed the GGUF v3 header (399 tensors,
    /// general.architecture = qwen3). GGUF validation is the
    /// header-magic check + size + SHA-256 — the safetensors
    /// validator does not apply (Downloader.runVerify only runs
    /// it for .safetensors files).
    static let promptAssistant = ModelEntry(
        id: "qwen3-prompt-assistant",
        name: "Prompt assistant (text model)",
        kind: .textModel,
        blurb: "Qwen3-8B (abliterated) in GGUF Q4_K_M, run by the on-device llama.cpp engine. Powers the Create tab's prompt assistant: it writes SDXL prompts from a rough idea and improves your own prompts — including adult ones, without refusing or sanitising. It loads only while you use the assistant and unloads before any image or video generation, so the two engines are never resident together.",
        files: [
            ModelFileSpec(
                fileName: "Huihui-Qwen3-8B-abliterated-v2.Q4_K_M.gguf",
                urlString: "https://huggingface.co/mradermacher/Huihui-Qwen3-8B-abliterated-v2-GGUF/resolve/main/Huihui-Qwen3-8B-abliterated-v2.Q4_K_M.gguf",
                size: 5_027_780_352,
                sha256: "0bdba3b32d450374b3c404d9ad531703db139b33798149efc84e2bce45eedbb5",
                role: "textModel"),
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

    static let entries: [ModelEntry] = [lustify, juggernaut, promptAssistant, loraSlot, wanVideo]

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

    /// The prompt assistant's file spec, and whether the verified
    /// model is on disk (Build 6).
    static var promptAssistantSpec: ModelFileSpec { promptAssistant.files[0] }
    static func promptAssistantReady() -> Bool { isReady(promptAssistant) }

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

    /// The Models-row live-counter format (Build 4, André's
    /// request): one decimal MORE than humanBytes at GB scale,
    /// so the downloaded amount visibly ticks over as bytes land
    /// instead of sitting on the same rounded figure for minutes
    /// at a time — at 2.8 MB/s a 0.01 GB step takes ~4 s to flip,
    /// a 0.001 GB step well under a second. (The coarse format
    /// also hid the Build 3 wedge completely: 1,409,362,688 of
    /// 1,409,400,960 bytes read as "1.41 GB of 1.41 GB".) Below
    /// 1 GB the standard formatter already resolves finely
    /// enough (MB with a decimal), so it is used unchanged.
    /// Decimal GB, matching ByteCountFormatter's .file style.
    static func humanBytesPrecise(_ bytes: Int64) -> String {
        if bytes < 0 { return "unknown size" }
        let gb = Double(bytes) / 1_000_000_000
        if gb >= 1 { return String(format: "%.3f GB", gb) }
        return humanBytes(bytes)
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

    // MARK: - Full safetensors validation (Build 5, host-tested)

    /// The pure verdict over a parsed header: every tensor's
    /// data_offsets must form a sane range inside the file's
    /// data region (the bytes after the 8-byte length prefix +
    /// header), and — when the catalogue pins a family — the
    /// tensor-key set must carry that family's signature.
    /// Structural soundness is judged before family, so a file
    /// that is BOTH wrong and truncated reports the truncation
    /// (its offsets are the first thing the engine trips on).
    static func safetensorsVerdict(header: [String: Any], headerLength: Int64,
                                   fileSize: Int64, family: ModelFamily?) -> SafetensorsValidation {
        var tensorCount = 0
        var maxEnd: Int64 = 0
        for (key, value) in header where key != "__metadata__" {
            guard let tensor = value as? [String: Any],
                  let offsets = tensor["data_offsets"] as? [Any], offsets.count == 2,
                  let begin = (offsets[0] as? NSNumber)?.int64Value,
                  let end = (offsets[1] as? NSNumber)?.int64Value else {
                return .malformedOffsets("tensor '\(key)' has no valid data_offsets")
            }
            guard begin >= 0, end >= begin else {
                return .malformedOffsets("tensor '\(key)' has an invalid range [\(begin), \(end))")
            }
            tensorCount += 1
            if end > maxEnd { maxEnd = end }
        }
        let dataRegion = fileSize - 8 - headerLength
        if dataRegion < 0 || maxEnd > dataRegion {
            return .incomplete(expectedBytes: 8 + headerLength + maxEnd, actualBytes: fileSize)
        }
        if let family {
            switch family {
            case .sdxlCheckpoint:
                let keys = header.keys
                if !keys.contains(where: { $0.hasPrefix("model.diffusion_model.") }) {
                    // Name what WAS found. André's bad import was
                    // a DiT-layout file (the Krea 2 generation of
                    // the same model line): keys like
                    // blocks.4.attn.wq.weight — a different
                    // architecture the SDXL engine cannot load.
                    if keys.contains(where: { $0.hasPrefix("blocks.") }) {
                        return .wrongFamily(found: "DiT-style tensor keys (blocks.*.attn.*) — the layout of a different architecture (e.g. Krea 2), not SDXL")
                    }
                    return .wrongFamily(found: "no SDXL UNet tensors (model.diffusion_model.*) among its \(tensorCount) tensors")
                }
            }
        }
        return .ok(tensorCount: tensorCount)
    }

    /// Validate a safetensors file on disk: read ONLY the length
    /// prefix + header (never the whole file), take the real
    /// size from the filesystem, and judge the parsed header.
    static func validateSafetensors(at url: URL, family: ModelFamily?) -> SafetensorsValidation {
        let attrs = try? FileManager.default.attributesOfItem(atPath: url.path)
        guard let fileSize = (attrs?[.size] as? NSNumber)?.int64Value else {
            return .notSafetensors("file cannot be opened")
        }
        guard let handle = try? FileHandle(forReadingFrom: url) else {
            return .notSafetensors("file cannot be opened")
        }
        defer { try? handle.close() }
        guard let head = try? handle.read(upToCount: 8), head.count == 8 else {
            return .notSafetensors("file is too small")
        }
        let bytes = [UInt8](head)
        if bytes[0] == 0x47, bytes[1] == 0x47, bytes[2] == 0x55, bytes[3] == 0x46 {
            return .notSafetensors("file is GGUF, not safetensors")
        }
        var headerLen: UInt64 = 0
        for i in 0..<8 { headerLen |= UInt64(bytes[i]) << (8 * i) }
        guard headerLen > 0, headerLen < 512 * 1024 * 1024 else {
            return .notSafetensors("safetensors header length is implausible")
        }
        guard let jsonData = try? handle.read(upToCount: Int(headerLen)), jsonData.count == Int(headerLen) else {
            return .notSafetensors("safetensors header is truncated")
        }
        guard let object = try? JSONSerialization.jsonObject(with: jsonData),
              let header = object as? [String: Any] else {
            return .notSafetensors("safetensors header is not valid JSON")
        }
        return safetensorsVerdict(header: header, headerLength: Int64(headerLen),
                                  fileSize: fileSize, family: family)
    }

    /// Plain-language verdict for the verify-failure surfaces:
    /// what is wrong, in numbers where numbers exist, and what
    /// to do about it. (The copy in the app is removed by the
    /// caller; a Files original is never touched.)
    static func validationMessage(_ verdict: SafetensorsValidation, spec: ModelFileSpec) -> String {
        let entryName = entry(containingFile: spec.fileName)?.name ?? spec.fileName
        switch verdict {
        case .ok:
            return "\(spec.fileName) passed validation."
        case .notSafetensors(let problem):
            return "\(spec.fileName) is not a valid model file (\(problem)). The copy in the app was removed — download it again or import a complete copy."
        case .malformedOffsets(let problem):
            return "\(spec.fileName) has a damaged header (\(problem)). The copy in the app was removed — download it again or import a complete copy."
        case .incomplete(let expected, let actual):
            return "\(spec.fileName) is incomplete — its header expects \(humanBytesPrecise(expected)) but the file has \(humanBytesPrecise(actual)). The copy in the app was removed — download it again; only that file needs to come down."
        case .wrongFamily(let found):
            let needs = spec.family.map { " This entry needs \($0.expectation)." } ?? ""
            return "\(spec.fileName) is the wrong model file for \(entryName): it contains \(found).\(needs) The copy in the app was removed — use Download to fetch the correct file, or import the correct one."
        }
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
