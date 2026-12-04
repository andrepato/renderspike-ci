import Foundation

// Host tests for RenderSpike's pure logic (ModelCatalog +
// DownloadSource): storage preflight shortfall maths, catalogue
// integrity, the safetensors/GGUF header check and streamed copy
// behind Files import, and the fastest-source race decisions.
// Run with:
//   swiftc Sources/RenderSpikeApp/ModelCatalog.swift Sources/RenderSpikeApp/DownloadSource.swift tools/hosttest/main.swift -o /tmp/rs-host-test && /tmp/rs-host-test
// Exits non-zero on the first failed expectation.

var failures = 0
func expect(_ condition: Bool, _ label: String) {
    if condition {
        print("PASS \(label)")
    } else {
        print("FAIL \(label)")
        failures += 1
    }
}

// MARK: - Shortfall maths (exact shortfall, never a vague refusal)

expect(ModelCatalog.shortfall(needed: 100, free: 1000, margin: 10) == nil,
       "fits with headroom -> nil")
expect(ModelCatalog.shortfall(needed: 100, free: 50, margin: 10) == 60,
       "shortfall is exact: 100 + 10 - 50 = 60")
expect(ModelCatalog.shortfall(needed: 0, free: 600_000_000) == nil,
       "zero needed fits when free > default margin")
expect(ModelCatalog.shortfall(needed: 1_000_000_000, free: -1) == nil,
       "unknown capacity -> nil (per-file checks still apply)")
expect(ModelCatalog.shortfall(needed: 7_105_348_188, free: 7_000_000_000) != nil,
       "Juggernaut-sized download refused on a 7.0 GB-free device")

// MARK: - Catalogue integrity

let ids = ModelCatalog.entries.map(\.id)
expect(Set(ids).count == ids.count, "entry ids unique")

for entry in ModelCatalog.entries {
    for file in entry.files {
        if file.urlString != nil {
            expect(file.size > 0, "\(file.fileName): downloadable file has a publisher size")
            expect(file.sha256?.count == 64, "\(file.fileName): downloadable file has a SHA-256")
            expect(URL(string: file.urlString!) != nil, "\(file.fileName): URL parses")
        }
    }
}

let wan = ModelCatalog.entry(id: "wan22-ti2v-5b")
expect(wan?.files.count == 3, "Wan set has exactly 3 files")
expect(wan?.files.contains { $0.role == "vae" } == true, "Wan set includes a VAE")
expect(wan?.files.contains { $0.role == "textEncoder" } == true, "Wan set includes a text encoder")
let wanTotal = wan?.totalBytes ?? 0
expect(wanTotal > 8_000_000_000 && wanTotal < 10_000_000_000,
       "Wan set total is ~8.9 GB (got \(wanTotal))")

let lustify = ModelCatalog.entry(id: "lustify-apex-v8")
expect(lustify?.files.first?.urlString == nil,
       "LUSTIFY is Files-import only (no verified mirror)")

expect(ModelCatalog.file(named: "Wan2.2-TI2V-5B-Q5_K_M.gguf") != nil,
       "file lookup by publisher file name works")
expect(ModelCatalog.entry(containingFile: "wan2.2_vae.safetensors")?.id == "wan22-ti2v-5b",
       "entry lookup by file works")

// MARK: - Header check (the Files-import validation path)

let tmp = FileManager.default.temporaryDirectory
    .appendingPathComponent("rs-hosttest-\(UUID().uuidString)", isDirectory: true)
try! FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
defer { try? FileManager.default.removeItem(at: tmp) }

func writeTemp(_ name: String, _ data: Data) -> URL {
    let url = tmp.appendingPathComponent(name)
    try! data.write(to: url)
    return url
}

// A minimal valid safetensors file: 8-byte LE header length, a
// JSON header, then payload bytes.
var stJSON = Data(#"{"__metadata__":{"format":"pt"},"model.weight":{"dtype":"F16","shape":[2],"data_offsets":[0,4]}}"#.utf8)
var stData = Data()
var stLen = UInt64(stJSON.count)
for i in 0..<8 { stData.append(UInt8((stLen >> (8 * i)) & 0xff)) }
stData.append(stJSON)
stData.append(Data([0, 0, 0, 0]))
let stURL = writeTemp("ok.safetensors", stData)
expect(ModelCatalog.headerProblem(at: stURL) == nil,
       "valid safetensors header passes")

var ggufData = Data("GGUF".utf8)
ggufData.append(Data(repeating: 0, count: 64))
let ggufURL = writeTemp("ok.gguf", ggufData)
expect(ModelCatalog.headerProblem(at: ggufURL) == nil,
       "GGUF magic passes")

let tinyURL = writeTemp("tiny.safetensors", Data([1, 2, 3]))
expect(ModelCatalog.headerProblem(at: tinyURL) != nil,
       "3-byte file rejected by header check")

var badLenData = Data()
for _ in 0..<8 { badLenData.append(0xff) }
badLenData.append(Data(repeating: 0, count: 32))
let badLenURL = writeTemp("badlen.safetensors", badLenData)
expect(ModelCatalog.headerProblem(at: badLenURL) != nil,
       "implausible safetensors header length rejected")

var truncData = Data()
var truncLen = UInt64(100)
for i in 0..<8 { truncData.append(UInt8((truncLen >> (8 * i)) & 0xff)) }
truncData.append(Data(#"{"a":1}"#.utf8)) // header promises 100 bytes, gives 6
let truncURL = writeTemp("trunc.safetensors", truncData)
expect(ModelCatalog.headerProblem(at: truncURL) != nil,
       "truncated safetensors header rejected")

expect(ModelCatalog.headerProblem(at: tmp.appendingPathComponent("missing.safetensors")) != nil,
       "missing file rejected by header check")

// MARK: - Streamed copy (the import copy path)

var payload = Data()
payload.reserveCapacity(3 * 1024 * 1024)
for i in 0..<(3 * 1024 * 1024) { payload.append(UInt8(i % 251)) }
let copySrc = writeTemp("copy-src.bin", payload)
let copyDst = tmp.appendingPathComponent("copy-dst.bin")
var lastProgress: Int64 = -1
let copied = try! ModelCatalog.streamCopy(from: copySrc, to: copyDst) { bytes in
    lastProgress = bytes
    return true
}
expect(copied == Int64(payload.count), "streamCopy copies every byte (got \(copied))")
expect(lastProgress == Int64(payload.count), "streamCopy progress ends at the total")
expect((try! Data(contentsOf: copyDst)) == payload, "streamCopy output is byte-identical")

do {
    _ = try ModelCatalog.streamCopy(from: tmp.appendingPathComponent("nope.bin"),
                                    to: tmp.appendingPathComponent("never.bin")) { _ in true }
    expect(false, "streamCopy of a missing source throws")
} catch let failure as StreamCopyFailure {
    expect(failure.step == .openSource, "streamCopy missing source -> .openSource (got \(failure.step))")
} catch {
    expect(false, "streamCopy missing source throws StreamCopyFailure")
}

do {
    _ = try ModelCatalog.streamCopy(from: copySrc, to: tmp.appendingPathComponent("cancelled.bin")) { _ in false }
    expect(false, "streamCopy cancelled by progress closure throws")
} catch let failure as StreamCopyFailure {
    expect(failure.step == .cancelled, "streamCopy cancel -> .cancelled (got \(failure.step))")
} catch {
    expect(false, "streamCopy cancel throws StreamCopyFailure")
}

// MARK: - Fastest-source racing (pure decisions)

let jug = ModelCatalog.entry(id: "juggernaut-xl-v9")!.files[0]
expect(DownloadSource.huggingFace.url(for: jug)?.host == "huggingface.co",
       "HF source keeps the catalogue host")
expect(DownloadSource.hfMirror.url(for: jug)?.host == "hf-mirror.com",
       "mirror source rewrites the host")
expect(DownloadSource.hfMirror.url(for: jug)?.path == DownloadSource.huggingFace.url(for: jug)?.path,
       "mirror URL keeps the HF path 1:1")
expect(DownloadSource.source(for: DownloadSource.hfMirror.url(for: jug)) == .hfMirror,
       "source(for:) recognises the mirror")
expect(DownloadSource.source(for: jug.url) == .huggingFace,
       "source(for:) recognises HF")

expect(SourceRacer.pickWinner([.huggingFace: 5_000_000, .hfMirror: 9_000_000]) == .hfMirror,
       "race: faster mirror wins")
expect(SourceRacer.pickWinner([.huggingFace: 9_000_000, .hfMirror: 5_000_000]) == .huggingFace,
       "race: faster HF wins")
expect(SourceRacer.pickWinner([.huggingFace: -1, .hfMirror: -1]) == .huggingFace,
       "race: all probes failed -> HF default")
expect(SourceRacer.pickWinner([.huggingFace: -1, .hfMirror: 3_000_000]) == .hfMirror,
       "race: failed probe is excluded by measurement")
expect(SourceRacer.pickWinner([.huggingFace: 4_000_000, .hfMirror: 4_000_000]) == .huggingFace,
       "race: tie keeps HF")

expect(SourceRacer.canUseResume(resumeSourceRaw: nil, current: .huggingFace),
       "resume: pre-Build 2 blob (nil provenance) resumes on HF")
expect(!SourceRacer.canUseResume(resumeSourceRaw: nil, current: .hfMirror),
       "resume: pre-Build 2 blob does NOT resume on the mirror")
expect(SourceRacer.canUseResume(resumeSourceRaw: "hfMirror", current: .hfMirror),
       "resume: mirror blob resumes on the mirror")
expect(!SourceRacer.canUseResume(resumeSourceRaw: "huggingFace", current: .hfMirror),
       "resume: HF blob does NOT resume on the mirror")

expect(SourceRaceResult.formatSpeed(8_400_000) == "8.4 MB/s", "speed formats as MB/s")
expect(SourceRaceResult.formatSpeed(-1) == "—", "unmeasured speed formats as —")
expect(DownloadSourcePreference.auto.forcedSource == nil, "Auto preference forces nothing")
expect(DownloadSourcePreference.hfMirror.forcedSource == .hfMirror, "Mirror preference pins the mirror")

print(failures == 0 ? "ALL PASS" : "\(failures) FAILURES")
exit(failures == 0 ? 0 : 1)
