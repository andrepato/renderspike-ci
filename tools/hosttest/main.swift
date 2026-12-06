import Foundation

// Host tests for RenderSpike's pure logic (ModelCatalog +
// DownloadSource + SegmentedDownload): storage preflight
// shortfall maths, catalogue integrity, the safetensors/GGUF
// header check and streamed copy behind Files import, the
// fastest-source race decisions, and (Build 3) the segment
// split maths, assembly byte-identity, the 200-fallback signal,
// handover offset persistence, and the honest probe meter.
// Build 4 adds: the scheduling decision (SegmentPlanner
// .actions), the endgame-wedge event-sequence simulation, and
// the extra-decimal counter formats. Build 5 adds: the
// downloadable LUSTIFY catalogue pins (size + SHA-256 from the
// publisher's metadata) and the full safetensors validation
// (tensor offsets vs the real file size + family key
// signature) over synthetic headers. Build 6 adds: the
// prompt-assistant Qwen catalogue pin (HF API size + LFS
// SHA-256) and the PROMPT / NEGATIVE output parser.
// Build 12 adds: the video init-frame conversion (PixelConvert
// RGBA->RGB) and a fixture decode of a still in the app's own
// saved format (RGB8 PNG, as GalleryStore writes) through that
// conversion — the path whose 24-bit bitmap context made every
// still "could not be decoded" on the Video tab.
// Run with:
//   swiftc Sources/RenderSpikeApp/ModelCatalog.swift Sources/RenderSpikeApp/DownloadSource.swift Sources/RenderSpikeApp/SegmentedDownload.swift Sources/RenderSpikeApp/PromptAssistant.swift Sources/RenderSpikeApp/Diagnostics.swift Sources/RenderSpikeApp/PixelConvert.swift Sources/RenderSpikeApp/VideoGate.swift tools/hosttest/main.swift -o /tmp/rs-host-test && /tmp/rs-host-test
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
expect(lustify?.files.first?.urlString != nil,
       "LUSTIFY is downloadable since Build 5 (hash-pinned mirror)")
expect(lustify?.files.first?.size == 6_938_044_450,
       "LUSTIFY size pinned to the Apex V8 byte count (Civitai sizeKB == HF LFS size)")
expect(lustify?.files.first?.sha256 == "6d2828e22e259d25cc5b965e47a8c53647a7e6edd3406560d2559d1128171bdb",
       "LUSTIFY SHA-256 pinned to the publisher's Apex V8 hash (Civitai metadata == mirror LFS hash)")
expect(lustify?.files.first?.family == .sdxlCheckpoint,
       "LUSTIFY expects the SDXL key signature")
expect(lustify?.files.first?.fileName == "lustifyNSFWCheckpoint_apexV8.safetensors",
       "LUSTIFY internal file name unchanged (downloaded and imported copies share it)")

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

expect(SourceRaceResult.formatSpeed(8_400_000) == "8.40 MB/s", "speed formats as MB/s (two decimals since Build 4)")
expect(SourceRaceResult.formatSpeed(-1) == "—", "unmeasured speed formats as —")
expect(DownloadSourcePreference.auto.forcedSource == nil, "Auto preference forces nothing")
expect(DownloadSourcePreference.hfMirror.forcedSource == .hfMirror, "Mirror preference pins the mirror")

// MARK: - Build 3: segment split maths

let mib: Int64 = 1024 * 1024
expect(SegmentPlanner.segmentCount(forSize: 100 * mib) == 1,
       "segments: 100 MB stays single-stream")
expect(SegmentPlanner.segmentCount(forSize: SegmentPlanner.segmentedThreshold) == 1,
       "segments: exactly at the threshold stays single-stream")
expect(SegmentPlanner.segmentCount(forSize: SegmentPlanner.segmentedThreshold + 1) == 2,
       "segments: just over the threshold gets 2")
expect(SegmentPlanner.segmentCount(forSize: 300 * mib) == 2,
       "segments: 300 MB gets 2")
expect(SegmentPlanner.segmentCount(forSize: 1_409_400_960) == 3,
       "segments: Wan VAE (1.41 GB) gets 3")
expect(SegmentPlanner.segmentCount(forSize: 3_810_603_360) == 8,
       "segments: Wan 5B (3.81 GB) gets 8")
expect(SegmentPlanner.segmentCount(forSize: 7_105_348_188) == 8,
       "segments: Juggernaut (7.1 GB) is capped at 8")

let wanPlan = SegmentPlanner.plan(fileName: "wan.gguf", totalBytes: 3_810_603_360, source: .huggingFace)
expect(wanPlan.segments.count == 8, "plan: 8 segments for the Wan 5B file")
expect(wanPlan.segments.first?.start == 0, "plan: first segment starts at 0")
expect(wanPlan.segments.last?.end == 3_810_603_360 - 1, "plan: last segment ends at size - 1")
var tilesExactly = true
for i in wanPlan.segments.indices {
    let seg = wanPlan.segments[i]
    if seg.length <= 0 { tilesExactly = false }
    if i > 0, seg.start != wanPlan.segments[i - 1].end + 1 { tilesExactly = false }
}
expect(tilesExactly, "plan: segments tile [0, size) contiguously with no gaps or overlaps")
expect(wanPlan.segments.reduce(0) { $0 + $1.length } == 3_810_603_360,
       "plan: segment lengths sum to the file size")
expect(wanPlan.sourceRaw == DownloadSource.huggingFace.rawValue,
       "plan: the bound source is recorded in the state")
expect(wanPlan.totalReceived == 0 && !wanPlan.isComplete,
       "plan: a fresh state has nothing landed")

// MARK: - Build 3: chunk ranges + offset resume

var chunkSeg = SegmentPlan(index: 0, start: 1000, end: 1000 + 40 * mib - 1)
let chunk1 = SegmentPlanner.nextChunk(for: chunkSeg)
expect(chunk1?.start == 1000 && chunk1?.end == 1000 + SegmentPlanner.chunkBytes - 1,
       "chunk: a fresh segment starts at its start, one chunk long")
chunkSeg.received = 8 * mib
let chunk2 = SegmentPlanner.nextChunk(for: chunkSeg)
expect(chunk2?.start == 1000 + 8 * mib && chunk2?.end == 1000 + 8 * mib + SegmentPlanner.chunkBytes - 1,
       "chunk: a partial segment resumes exactly at its persisted offset")
chunkSeg.received = 40 * mib - 100
let chunk3 = SegmentPlanner.nextChunk(for: chunkSeg)
expect(chunk3?.start == chunkSeg.end - 99 && chunk3?.end == chunkSeg.end,
       "chunk: the final chunk clamps to the segment end")
chunkSeg.received = chunkSeg.length
expect(SegmentPlanner.nextChunk(for: chunkSeg) == nil,
       "chunk: a fully landed segment has no next chunk")

// MARK: - Build 3: reconcile against on-disk parts (handover/relaunch)

var recState = SegmentPlanner.plan(fileName: "x.gguf", totalBytes: 3_810_603_360, source: .hfMirror)
recState.segments[0].received = 1000
recState.segments[1].received = recState.segments[1].length
let reconciled = SegmentPlanner.reconcile(
    state: recState,
    partSizes: [0: 400, 1: recState.segments[1].length - 5])
expect(reconciled.segments[0].received == 400,
       "reconcile: the offset clamps down to the part file's real size")
expect(reconciled.segments[1].received == recState.segments[1].length - 5
       && !reconciled.segments[1].complete,
       "reconcile: a short part file un-completes its segment")
let reconciledLong = SegmentPlanner.reconcile(state: recState, partSizes: [0: 5000])
expect(reconciledLong.segments[0].received == 1000,
       "reconcile: an over-long part does not inflate the offset (the caller truncates it)")

var handState = SegmentPlanner.plan(fileName: "handover.gguf", totalBytes: 3_810_603_360, source: .hfMirror)
handState.segments[0].received = SegmentPlanner.chunkBytes
handState.segments[2].received = 5_000_000
if let handData = try? JSONEncoder().encode(handState),
   let handBack = try? JSONDecoder().decode(SegmentedFileState.self, from: handData) {
    expect(handBack == handState, "handover: the segment state Codable round-trips exactly")
    expect(handBack.totalReceived == SegmentPlanner.chunkBytes + 5_000_000,
           "handover: persisted offsets survive a relaunch")
    expect(handBack.sourceRaw == "hfMirror",
           "handover: the bound source survives (segments never mix sources)")
    let handRec = SegmentPlanner.reconcile(
        state: handBack,
        partSizes: [0: SegmentPlanner.chunkBytes, 2: 5_000_000])
    expect(handRec.segments[0].received == SegmentPlanner.chunkBytes,
           "handover: a landed chunk is kept after reconcile")
    expect(SegmentPlanner.nextChunk(for: handRec.segments[0])?.start
           == handRec.segments[0].start + SegmentPlanner.chunkBytes,
           "handover: the resume Range starts exactly at the persisted offset")
} else {
    expect(false, "handover: the segment state Codable round-trips exactly")
}

// MARK: - Build 3: 200-instead-of-206 fallback signal + resume-blob rule

expect(SegmentPlanner.rangeWasIgnored(expectedToReceive: 3_810_603_360,
                                      chunkLength: SegmentPlanner.chunkBytes),
       "fallback: a whole-file expectation means the Range was ignored (200)")
expect(!SegmentPlanner.rangeWasIgnored(expectedToReceive: SegmentPlanner.chunkBytes,
                                       chunkLength: SegmentPlanner.chunkBytes),
       "fallback: an exact chunk expectation is a true 206")

expect(SegmentPlanner.shouldFinishViaResumeBlob(bytesWritten: 2_000_000_000, totalBytes: 3_810_603_360),
       "blob: over half of a big file finishes via the resume blob")
expect(SegmentPlanner.shouldFinishViaResumeBlob(bytesWritten: 1_905_301_680, totalBytes: 3_810_603_360),
       "blob: exactly half finishes via the resume blob")
expect(!SegmentPlanner.shouldFinishViaResumeBlob(bytesWritten: 1_000_000_000, totalBytes: 3_810_603_360),
       "blob: a quarter of a big file restarts segmented")
expect(!SegmentPlanner.shouldFinishViaResumeBlob(bytesWritten: 150_000_000, totalBytes: 200_000_000),
       "blob: below-threshold files never take the blob shortcut")
expect(!SegmentPlanner.shouldFinishViaResumeBlob(bytesWritten: 0, totalBytes: 3_810_603_360),
       "blob: zero bytes never resumes")

// MARK: - Build 3: assembly byte-identity on synthetic files

let tmpRoot = URL(fileURLWithPath: NSTemporaryDirectory())
    .appendingPathComponent("rs-seg-test-\(UUID().uuidString)")
try? FileManager.default.createDirectory(at: tmpRoot, withIntermediateDirectories: true)
var segPayload = Data()
var rngState: UInt64 = 0x1234_5678_9abc_def0
for _ in 0..<300_000 {
    rngState = rngState &* 6364136223846793005 &+ 1442695040888963407
    segPayload.append(UInt8(truncatingIfNeeded: rngState >> 33))
}
let third = segPayload.count / 3
let manualState = SegmentedFileState(
    fileName: "synthetic.bin", totalBytes: Int64(segPayload.count), sourceRaw: "huggingFace",
    segments: [
        SegmentPlan(index: 0, start: 0, end: Int64(third) - 1,
                    received: Int64(third), complete: true),
        SegmentPlan(index: 1, start: Int64(third), end: Int64(2 * third) - 1,
                    received: Int64(third), complete: true),
        SegmentPlan(index: 2, start: Int64(2 * third), end: Int64(segPayload.count) - 1,
                    received: Int64(segPayload.count - 2 * third), complete: true),
    ])
for seg in manualState.segments {
    try? segPayload.subdata(in: Int(seg.start)..<(Int(seg.end) + 1))
        .write(to: tmpRoot.appendingPathComponent("seg-\(seg.index).part"))
}
let assembledURL = tmpRoot.appendingPathComponent("assembled.bin")
let partOf = { (i: Int) in tmpRoot.appendingPathComponent("seg-\(i).part") }
let assembledCount = try? SegmentAssembler.assemble(state: manualState, partURL: partOf, into: assembledURL)
expect(assembledCount == Int64(segPayload.count), "assembly: the byte count matches")
expect((try? Data(contentsOf: assembledURL)) == segPayload,
       "assembly: the assembled bytes are identical to the original segPayload")

try? FileManager.default.removeItem(at: partOf(1))
do {
    _ = try SegmentAssembler.assemble(state: manualState, partURL: partOf, into: assembledURL)
    expect(false, "assembly: a missing part throws")
} catch let failure as SegmentAssembler.AssemblyFailure {
    expect(failure == .missingPart(segment: 1), "assembly: a missing part throws .missingPart(1)")
} catch {
    expect(false, "assembly: a missing part throws .missingPart(1)")
}

try? segPayload.subdata(in: Int(manualState.segments[1].start)..<(Int(manualState.segments[1].start) + 10))
    .write(to: partOf(1))
do {
    _ = try SegmentAssembler.assemble(state: manualState, partURL: partOf, into: assembledURL)
    expect(false, "assembly: a short part throws")
} catch let failure as SegmentAssembler.AssemblyFailure {
    expect(failure == .shortPart(segment: 1, expected: manualState.segments[1].length, actual: 10),
           "assembly: a short part throws .shortPart with exact sizes")
} catch {
    expect(false, "assembly: a short part throws .shortPart with exact sizes")
}

let chunkA = tmpRoot.appendingPathComponent("chunkA.bin")
let chunkB = tmpRoot.appendingPathComponent("chunkB.bin")
let appendPart = tmpRoot.appendingPathComponent("append.part")
try? Data([1, 2, 3]).write(to: chunkA)
try? Data([4, 5]).write(to: chunkB)
let appended1 = try? SegmentAssembler.appendContents(of: chunkA, to: appendPart)
let appended2 = try? SegmentAssembler.appendContents(of: chunkB, to: appendPart)
expect(appended1 == 3 && appended2 == 2, "append: returns the bytes appended per chunk")
expect((try? Data(contentsOf: appendPart)) == Data([1, 2, 3, 4, 5]),
       "append: a part file accumulates its chunks in order")
try? FileManager.default.removeItem(at: tmpRoot)

// MARK: - Build 3: the honest probe meter

func probeSample(_ bytes: Int64, _ t: TimeInterval) -> ProbeMeter.Sample {
    ProbeMeter.Sample(bytes: bytes, at: Date(timeIntervalSince1970: t))
}
let steady = [probeSample(0, 0), probeSample(2_000_000, 1),
              probeSample(4_000_000, 2), probeSample(6_000_000, 3)]
expect(abs(ProbeMeter.sustainedSpeed(samples: steady) - 2_000_000) < 1,
       "probe: a constant stream measures its true rate")
let bursty = [probeSample(0, 0), probeSample(5_000_000, 0.1),
              probeSample(7_000_000, 1.1), probeSample(9_000_000, 2.1)]
let burstySpeed = ProbeMeter.sustainedSpeed(samples: bursty)
expect(abs(burstySpeed - 2_000_000) < 1,
       "probe: the warm-up burst is discarded and the sustained rate is measured")
expect(abs(9_000_000.0 / 2.1 - burstySpeed) > 1_000_000,
       "probe: the sustained rate differs from the naive whole-sample average")
expect(ProbeMeter.sustainedSpeed(samples: [probeSample(0, 0), probeSample(500_000, 1)]) == -1,
       "probe: a sample that never crosses warm-up is unusable")
expect(ProbeMeter.sustainedSpeed(samples: []) == -1,
       "probe: no samples is unusable")
expect(ProbeMeter.sustainedSpeed(samples: [probeSample(0, 0), probeSample(2_000_000, 0.6),
                                           probeSample(2_100_000, 0.7)]) == -1,
       "probe: a sub-0.25 s window is unusable")
let byteCapSamples = [probeSample(0, 0), probeSample(2_000_000, 1),
                      probeSample(2_000_000 + ProbeMeter.maxMeasureBytes, 3)]
expect(ProbeMeter.shouldStop(samples: byteCapSamples, now: Date(timeIntervalSince1970: 3)),
       "probe: stops at the measured-byte cap")
let timeCapSamples = [probeSample(0, 0), probeSample(2_000_000, 1),
                      probeSample(3_000_000, 1 + ProbeMeter.maxMeasureSeconds)]
expect(ProbeMeter.shouldStop(samples: timeCapSamples, now: Date(timeIntervalSince1970: 7)),
       "probe: stops at the measured-time cap")
expect(ProbeMeter.shouldStop(samples: [probeSample(0, 0), probeSample(10, 29)],
                             now: Date(timeIntervalSince1970: ProbeMeter.hardTimeoutSeconds)),
       "probe: the hard timeout stops a stalled probe")
expect(!ProbeMeter.shouldStop(samples: steady, now: Date(timeIntervalSince1970: 3)),
       "probe: does not stop mid-measurement")

// MARK: - Build 4: the VAE endgame wedge (André's 2026-12-05 report)
//
// Build 3 on the iPad: wan2.2_vae.safetensors sat at
// "1.41 GB of 1.41 GB · 99% · ~0s left" forever. Root cause,
// proven from Downloader.swift: a chunk's bytes are appended
// in didFinishDownloadingTo, whose scheduling pass ran while
// the finished task was STILL registered as live — so the
// finisher's segment was skipped — and didCompleteWithError
// (which removes the registration) ran no scheduling pass on
// success. A segment's next chunk was therefore launched only
// by a DIFFERENT segment's append, an error, or a handover.
// In the endgame (one incomplete segment, its chunk the last
// in flight) nothing ever launched the final chunk.

let vaePlan = SegmentPlanner.plan(fileName: "wan2.2_vae.safetensors",
                                  totalBytes: 1_409_400_960, source: .huggingFace)
expect(vaePlan.segments.count == 3, "VAE plan: exactly 3 segments")
expect(vaePlan.segments.allSatisfy { $0.length == 469_800_320 },
       "VAE plan: each segment is 469,800,320 bytes (28 full chunks + a tail)")
var vaeTailSeg = vaePlan.segments[2]
vaeTailSeg.received = vaeTailSeg.length - 38_272
let vaeTailChunk = SegmentPlanner.nextChunk(for: vaeTailSeg)
expect(vaeTailChunk != nil && vaeTailChunk!.start == vaeTailSeg.end - 38_271
       && vaeTailChunk!.end == vaeTailSeg.end,
       "VAE plan: the end-clamped tail chunk is the last 38,272 bytes of the segment")
expect(Int((1 - 38_272.0 / 1_409_400_960.0) * 100) == 99,
       "VAE wedge arithmetic: missing one tail chunk displays as exactly 99%")

// MARK: - Build 4: the scheduling decision (SegmentPlanner.actions)

let freshActs = SegmentPlanner.actions(state: vaePlan, liveSegments: [])
expect(freshActs.launchSegments == [0, 1, 2] && !freshActs.assemble,
       "actions: a fresh plan launches every segment, no assembly")
let allLiveActs = SegmentPlanner.actions(state: vaePlan, liveSegments: [0, 1, 2])
expect(allLiveActs.launchSegments.isEmpty && !allLiveActs.assemble,
       "actions: segments with a live task are never double-launched")
var endgameState = vaePlan
endgameState.segments[0].received = endgameState.segments[0].length
endgameState.segments[0].complete = true
endgameState.segments[1].received = endgameState.segments[1].length
endgameState.segments[1].complete = true
endgameState.segments[2].received = endgameState.segments[2].length - 38_272
let wedgedActs = SegmentPlanner.actions(state: endgameState, liveSegments: [])
expect(wedgedActs.launchSegments == [2] && !wedgedActs.assemble,
       "actions: the wedged endgame state relaunches exactly the missing tail chunk (watchdog sweep decision)")
var completeState = endgameState
completeState.segments[2].received = completeState.segments[2].length
completeState.segments[2].complete = true
expect(SegmentPlanner.actions(state: completeState, liveSegments: []).assemble,
       "actions: fully landed + no live tasks -> assemble")
expect(!SegmentPlanner.actions(state: completeState, liveSegments: [2]).assemble,
       "actions: fully landed but a task still registered -> no assembly yet")

// MARK: - Build 4: event-sequence simulation of the choreography
//
// Drives the REAL planner (plan/nextChunk/actions) and the REAL
// assembler through the exact callback sequence the Downloader
// performs, in two policies:
// - legacy (Build 3): the append-time scheduling pass runs
//   with the finisher still registered; didComplete runs none.
// - fixed (Build 4): didComplete runs a second pass after the
//   registration is removed.
// Segment shape mirrors the VAE: two tiny segments plus one of
// (one full chunk + a 38,272-byte tail).

let simTail: Int64 = 38_272
let simSeg2Length = SegmentPlanner.chunkBytes + simTail
let simTotal = Int64(200) + simSeg2Length
var simPayload = Data()
let simBlock = Data((0..<251).map { UInt8($0) })
while simPayload.count < Int(simTotal) { simPayload.append(simBlock) }
simPayload = simPayload.subdata(in: 0..<Int(simTotal))
let simPlan = SegmentedFileState(
    fileName: "sim.bin", totalBytes: simTotal, sourceRaw: "huggingFace",
    segments: [
        SegmentPlan(index: 0, start: 0, end: 99),
        SegmentPlan(index: 1, start: 100, end: 199),
        SegmentPlan(index: 2, start: 200, end: simTotal - 1),
    ])

func simulateSegments(fixed: Bool, prefer: [Int])
    -> (state: SegmentedFileState, assembled: Bool, parts: [Int: Data]) {
    var state = simPlan
    var live = Set<Int>()
    var inFlight: [Int: (start: Int64, end: Int64)] = [:]
    var parts: [Int: Data] = [:]
    var assembled = false
    func schedulePass() {
        let acts = SegmentPlanner.actions(state: state, liveSegments: live)
        if acts.assemble { assembled = true; return }
        for idx in acts.launchSegments {
            guard let seg = state.segments.first(where: { $0.index == idx }),
                  let chunk = SegmentPlanner.nextChunk(for: seg) else { continue }
            inFlight[idx] = chunk
            live.insert(idx)
        }
    }
    schedulePass() // startSegmented -> launchSegmentChunks
    var steps = 0
    while !assembled, steps < 1000 {
        steps += 1
        let next = prefer.first(where: { inFlight[$0] != nil }) ?? inFlight.keys.sorted().first
        guard let segIdx = next, let chunk = inFlight[segIdx] else { break } // nothing in flight: wedged
        inFlight.removeValue(forKey: segIdx)
        // didFinishDownloadingTo -> segmentAppend: the chunk's
        // bytes land in the part file, the offset advances.
        let slice = simPayload.subdata(in: Int(chunk.start)..<(Int(chunk.end) + 1))
        parts[segIdx, default: Data()].append(slice)
        if let i = state.segments.firstIndex(where: { $0.index == segIdx }) {
            state.segments[i].received += Int64(slice.count)
            state.segments[i].complete = state.segments[i].received >= state.segments[i].length
        }
        // segmentAppend: assemble when complete, else schedule —
        // with the finisher STILL registered in `live`.
        if state.isComplete { assembled = true; break }
        schedulePass()
        // didCompleteWithError: the registration is removed here.
        live.remove(segIdx)
        // Build 4 schedules again from here; Build 3 did not.
        if fixed { schedulePass() }
    }
    return (state, assembled, parts)
}

let simRoot = URL(fileURLWithPath: NSTemporaryDirectory())
    .appendingPathComponent("rs-sim-test-\(UUID().uuidString)")
try? FileManager.default.createDirectory(at: simRoot, withIntermediateDirectories: true)
let simPartOf = { (i: Int) in simRoot.appendingPathComponent("seg-\(i).part") }
func writeSimParts(_ parts: [Int: Data]) {
    for i in 0..<3 { try? parts[i]?.write(to: simPartOf(i)) }
}

// Legacy policy, segments finishing in order 0, 1, 2: the exact
// VAE wedge — the last segment is left alone, its tail chunk is
// never scheduled, no task remains in flight.
let legacy = simulateSegments(fixed: false, prefer: [0, 1, 2])
expect(!legacy.assembled, "wedge repro (legacy): the transfer never reaches assembly")
expect(!legacy.state.isComplete && legacy.state.totalReceived == simTotal - simTail,
       "wedge repro (legacy): exactly one 38,272-byte tail chunk is missing")
writeSimParts(legacy.parts)
do {
    _ = try SegmentAssembler.assemble(state: legacy.state, partURL: simPartOf,
                                      into: simRoot.appendingPathComponent("legacy.bin"))
    expect(false, "wedge repro (legacy): assembly of the wedged parts throws")
} catch let failure as SegmentAssembler.AssemblyFailure {
    expect(failure == .shortPart(segment: 2, expected: simSeg2Length, actual: simSeg2Length - simTail),
           "wedge repro (legacy): the on-disk end state is segment 2 short by exactly the tail chunk")
} catch {
    expect(false, "wedge repro (legacy): assembly of the wedged parts throws .shortPart")
}

// Fixed policy, same finish order: the didComplete pass
// launches the tail chunk and the file assembles byte-identical.
let fixedInOrder = simulateSegments(fixed: true, prefer: [0, 1, 2])
expect(fixedInOrder.assembled && fixedInOrder.state.isComplete,
       "fix: the endgame completes under the Build 4 choreography")
writeSimParts(fixedInOrder.parts)
let fixedAssembledURL = simRoot.appendingPathComponent("fixed.bin")
let fixedCount = try? SegmentAssembler.assemble(state: fixedInOrder.state, partURL: simPartOf,
                                                into: fixedAssembledURL)
expect(fixedCount == simTotal && (try? Data(contentsOf: fixedAssembledURL)) == simPayload,
       "fix: the assembled file is byte-identical to the payload")

// Fixed policy, out-of-order finishes (last segment's chunks
// land first): also completes byte-identical.
let fixedOutOfOrder = simulateSegments(fixed: true, prefer: [2, 1, 0])
expect(fixedOutOfOrder.assembled && fixedOutOfOrder.state.isComplete,
       "fix: out-of-order segment finishes also complete")
writeSimParts(fixedOutOfOrder.parts)
let oooAssembledURL = simRoot.appendingPathComponent("fixed-ooo.bin")
let oooCount = try? SegmentAssembler.assemble(state: fixedOutOfOrder.state, partURL: simPartOf,
                                             into: oooAssembledURL)
expect(oooCount == simTotal && (try? Data(contentsOf: oooAssembledURL)) == simPayload,
       "fix: the out-of-order assembly is byte-identical")
try? FileManager.default.removeItem(at: simRoot)

// MARK: - Build 4: the extra-decimal counters (André's request)

expect(ModelCatalog.humanBytesPrecise(1_409_400_960) == "1.409 GB",
       "precise counter: the VAE total shows three decimals")
expect(ModelCatalog.humanBytesPrecise(3_810_603_360) == "3.811 GB",
       "precise counter: the Wan GGUF total shows three decimals")
expect(ModelCatalog.humanBytesPrecise(1_000_000_000) == "1.000 GB",
       "precise counter: exactly 1 GB keeps its trailing zeros")
expect(ModelCatalog.humanBytesPrecise(500_000_000) == ModelCatalog.humanBytes(500_000_000),
       "precise counter: below 1 GB it matches the standard formatter")
expect(ModelCatalog.humanBytesPrecise(-1) == "unknown size",
       "precise counter: unknown size is unchanged")
expect(SourceRaceResult.formatSpeed(2_800_000) == "2.80 MB/s",
       "speed: two decimals (André's 2.8 MB/s VAE readout, finer grain)")

// MARK: - Build 5: full safetensors validation
//
// Header-only checks (Builds 1–4) let André's bad LUSTIFY
// import show Ready: its header was valid JSON, but the file
// was a DiT-layout model whose tensors the SDXL engine could
// not read ("data offsets out of bounds for tensor
// 'blocks.4.attn.wq.weight'"). The validator now parses the
// whole tensor table: offsets must lie inside the real file,
// and a pinned family's key signature must be present.

func makeSafetensors(_ name: String, header: [String: Any], payloadBytes: Int) -> (url: URL, headerLen: Int64) {
    let json = try! JSONSerialization.data(withJSONObject: header)
    var data = Data()
    let len = UInt64(json.count)
    for i in 0..<8 { data.append(UInt8((len >> (8 * i)) & 0xff)) }
    data.append(json)
    data.append(Data(repeating: 0xAB, count: payloadBytes))
    return (writeTemp(name, data), Int64(json.count))
}

let sdxlHeader: [String: Any] = [
    "__metadata__": ["format": "pt"],
    "model.diffusion_model.input_blocks.0.0.weight": ["dtype": "F16", "shape": [4], "data_offsets": [0, 8]],
    "conditioner.embedders.0.model.logit_scale": ["dtype": "F32", "shape": [1], "data_offsets": [8, 12]],
]
let (validURL, validHeaderLen) = makeSafetensors("valid-sdxl.safetensors", header: sdxlHeader, payloadBytes: 12)
expect(ModelCatalog.validateSafetensors(at: validURL, family: .sdxlCheckpoint) == .ok(tensorCount: 2),
       "validation: a sound SDXL-layout file passes with its tensor count")
expect(ModelCatalog.validateSafetensors(at: validURL, family: nil) == .ok(tensorCount: 2),
       "validation: the same file passes structural-only validation (no family pinned)")

let (shortURL, shortHeaderLen) = makeSafetensors("truncated.safetensors", header: sdxlHeader, payloadBytes: 8)
let shortVerdict = ModelCatalog.validateSafetensors(at: shortURL, family: .sdxlCheckpoint)
expect(shortVerdict == .incomplete(expectedBytes: 8 + shortHeaderLen + 12,
                                   actualBytes: 8 + shortHeaderLen + 8),
       "validation: tensor offsets beyond EOF -> .incomplete with the header-implied and real sizes")
if case .incomplete(let expected, let actual) = shortVerdict {
    let msg = ModelCatalog.validationMessage(shortVerdict, spec: ModelCatalog.lustify.files[0])
    expect(msg.contains("incomplete") && msg.contains(ModelCatalog.humanBytesPrecise(expected))
           && msg.contains(ModelCatalog.humanBytesPrecise(actual)),
           "validation: the incomplete verdict's message names both sizes")
} else {
    expect(false, "validation: the incomplete verdict's message names both sizes")
}

let ditHeader: [String: Any] = [
    "blocks.4.attn.wq.weight": ["dtype": "BF16", "shape": [4], "data_offsets": [0, 8]],
    "blocks.4.attn.wk.weight": ["dtype": "BF16", "shape": [4], "data_offsets": [8, 16]],
]
let (ditURL, _) = makeSafetensors("wrong-family.safetensors", header: ditHeader, payloadBytes: 16)
let ditVerdict = ModelCatalog.validateSafetensors(at: ditURL, family: .sdxlCheckpoint)
if case .wrongFamily(let found) = ditVerdict {
    expect(found.contains("DiT"), "validation: DiT keys against an SDXL entry -> .wrongFamily naming the DiT layout")
    let msg = ModelCatalog.validationMessage(ditVerdict, spec: ModelCatalog.lustify.files[0])
    expect(msg.contains("wrong model file") && msg.contains("Apex V8"),
           "validation: the wrong-family message names the entry it fails")
} else {
    expect(false, "validation: DiT keys against an SDXL entry -> .wrongFamily naming the DiT layout")
    expect(false, "validation: the wrong-family message names the entry it fails")
}
expect(ModelCatalog.validateSafetensors(at: ditURL, family: nil) == .ok(tensorCount: 2),
       "validation: the DiT file is structurally sound — only the family check rejects it")

// André's exact failure shape: a DiT tensor whose offsets run
// past EOF. Structural soundness is judged first, so the
// verdict is the truncation (what the engine tripped on).
let andreHeader: [String: Any] = [
    "blocks.4.attn.wq.weight": ["dtype": "BF16", "shape": [4096, 4096], "data_offsets": [0, 33_554_432]],
]
let (andreURL, andreHeaderLen) = makeSafetensors("andre-shape.safetensors", header: andreHeader, payloadBytes: 1024)
expect(ModelCatalog.validateSafetensors(at: andreURL, family: .sdxlCheckpoint)
       == .incomplete(expectedBytes: 8 + andreHeaderLen + 33_554_432,
                      actualBytes: 8 + andreHeaderLen + 1024),
       "validation: 'blocks.4.attn.wq.weight' offsets out of bounds -> .incomplete (André's 2026-12-05 error)")

let malformedHeader: [String: Any] = [
    "model.diffusion_model.x": ["dtype": "F16", "shape": [4], "data_offsets": [12, 8]],
]
let (malformedURL, _) = makeSafetensors("malformed.safetensors", header: malformedHeader, payloadBytes: 16)
if case .malformedOffsets = ModelCatalog.validateSafetensors(at: malformedURL, family: .sdxlCheckpoint) {
    expect(true, "validation: end < begin -> .malformedOffsets")
} else {
    expect(false, "validation: end < begin -> .malformedOffsets")
}

expect(ModelCatalog.validateSafetensors(at: badLenURL, family: .sdxlCheckpoint).isOK == false,
       "validation: an implausible header length is rejected")
if case .notSafetensors = ModelCatalog.validateSafetensors(at: badLenURL, family: .sdxlCheckpoint) {
    expect(true, "validation: corrupt header length -> .notSafetensors")
} else {
    expect(false, "validation: corrupt header length -> .notSafetensors")
}
if case .notSafetensors = ModelCatalog.validateSafetensors(at: ggufURL, family: nil) {
    expect(true, "validation: a GGUF file is not a safetensors file")
} else {
    expect(false, "validation: a GGUF file is not a safetensors file")
}
expect(ModelCatalog.validateSafetensors(at: tmp.appendingPathComponent("missing2.safetensors"),
                                        family: .sdxlCheckpoint).isOK == false,
       "validation: a missing file is rejected")

// MARK: - Build 6: prompt-assistant catalogue pin (verified
// against the Hugging Face API 2026-12-05: repo metadata size +
// LFS SHA-256, GGUF v3 header from a ranged fetch)

let qwen = ModelCatalog.entry(id: "qwen3-prompt-assistant")
expect(qwen != nil, "qwen: prompt-assistant entry exists")
expect(qwen?.kind == .textModel, "qwen: entry kind is textModel (never a Create checkpoint)")
expect(qwen?.files.count == 1, "qwen: single file")
let qwenSpec = qwen?.files.first
expect(qwenSpec?.fileName == "Huihui-Qwen3-8B-abliterated-v2.Q4_K_M.gguf",
       "qwen: internal file name is the publisher's file name")
expect(qwenSpec?.size == 5_027_780_352, "qwen: size pin 5,027,780,352 B (HF API)")
expect(qwenSpec?.sha256 == "0bdba3b32d450374b3c404d9ad531703db139b33798149efc84e2bce45eedbb5",
       "qwen: SHA-256 pin matches the HF LFS hash")
expect(qwenSpec?.urlString == "https://huggingface.co/mradermacher/Huihui-Qwen3-8B-abliterated-v2-GGUF/resolve/main/Huihui-Qwen3-8B-abliterated-v2.Q4_K_M.gguf",
       "qwen: download URL pin")
expect(qwenSpec?.role == "textModel", "qwen: role is textModel")
expect(qwenSpec?.family == nil, "qwen: no safetensors family pin (GGUF validation is magic + size + hash)")
expect(ModelCatalog.promptAssistantSpec.fileName == qwenSpec?.fileName,
       "qwen: promptAssistantSpec resolves to the same file")

// GGUF header path: the synthetic GGUF from the header-check
// section passes headerProblem (magic), and a 2-byte stub fails.
expect(ModelCatalog.headerProblem(at: ggufURL) == nil,
       "qwen: a GGUF file passes the header check")
let ggufStub = writeTemp("stub.gguf", Data([0x47, 0x47]))
expect(ModelCatalog.headerProblem(at: ggufStub) != nil,
       "qwen: a truncated GGUF stub fails the header check")

// MARK: - Build 6: PROMPT / NEGATIVE parser

expect(PromptOutputParser.parse("PROMPT: a red fox in snow, morning light\nNEGATIVE: blurry, text")
        == ParsedPrompt(prompt: "a red fox in snow, morning light", negative: "blurry, text"),
       "parser: both blocks")
expect(PromptOutputParser.parse("PROMPT: only a prompt")
        == ParsedPrompt(prompt: "only a prompt", negative: ""),
       "parser: missing NEGATIVE -> empty negative")
expect(PromptOutputParser.parse("prompt: lower case\nNegative Prompt: caps and long label")
        == ParsedPrompt(prompt: "lower case", negative: "caps and long label"),
       "parser: messy casing + 'Negative Prompt:' label")
expect(PromptOutputParser.parse("  PROMPT :   spaced out  \n\nNEGATIVE:  x ")
        == ParsedPrompt(prompt: "spaced out", negative: "x"),
       "parser: whitespace around labels and values")
expect(PromptOutputParser.parse("Sure! Here is a prompt for you:\nPROMPT: abc\nNEGATIVE: def")
        == ParsedPrompt(prompt: "abc", negative: "def"),
       "parser: prose before the blocks is dropped")
expect(PromptOutputParser.parse("**PROMPT:** bold header\n**NEGATIVE:** n1, n2")
        == ParsedPrompt(prompt: "bold header", negative: "n1, n2"),
       "parser: markdown-bold headers")
expect(PromptOutputParser.parse("## Prompt:\nheader hash\n## Negative:\nnn")
        == ParsedPrompt(prompt: "header hash", negative: "nn"),
       "parser: markdown-heading headers, values on the next line")
expect(PromptOutputParser.parse("<think>let me think, PROMPT: fake</think>\nPROMPT: the real one\nNEGATIVE: n")
        == ParsedPrompt(prompt: "the real one", negative: "n"),
       "parser: think block stripped (its fake header ignored)")
expect(PromptOutputParser.parse("<think>unterminated reasoning")
        == nil,
       "parser: unterminated think block leaves nothing usable")
expect(PromptOutputParser.parse("PROMPT: ```\nfenced prompt text\n```\nNEGATIVE: n")
        == ParsedPrompt(prompt: "fenced prompt text", negative: "n"),
       "parser: code fences around a block are dropped")
expect(PromptOutputParser.parse("just a plain prompt about cats, soft window light")
        == ParsedPrompt(prompt: "just a plain prompt about cats, soft window light", negative: ""),
       "parser: no headers -> whole text is the prompt")
expect(PromptOutputParser.parse("Prompts are fun: yes they are\nPROMPT: real")
        == ParsedPrompt(prompt: "real", negative: ""),
       "parser: 'Prompts are fun:' is prose, not a header")
expect(PromptOutputParser.parse("") == nil,
       "parser: empty output -> nil")
expect(PromptOutputParser.parse("PROMPT: \nNEGATIVE: x") == nil,
       "parser: empty prompt block -> nil")
expect(PromptOutputParser.parse("PROMPT: line one\nline two continues\nNEGATIVE: n")
        == ParsedPrompt(prompt: "line one\nline two continues", negative: "n"),
       "parser: multi-line prompt block kept whole")

// MARK: - Build 6: assistant message builders

let writeMsgs = PromptAssistantScript.writeMessages(idea: "a lighthouse keeper in a storm")
expect(writeMsgs.count == 2 && writeMsgs[0].role == "system" && writeMsgs[1].role == "user",
       "script: write mode is system + user")
expect(writeMsgs[1].content.contains("a lighthouse keeper in a storm"),
       "script: write mode carries the idea")
expect(writeMsgs[1].content.contains("/no_think"),
       "script: write mode asks for no thinking block")
expect(writeMsgs[0].content.contains("PROMPT:"),
       "script: system prompt states the output contract")
let improveMsgs = PromptAssistantScript.improveMessages(prompt: "a girl at a wheel", negative: "blurry")
expect(improveMsgs[1].content.contains("a girl at a wheel"),
       "script: improve mode carries the user's prompt")
expect(improveMsgs[1].content.contains("blurry"),
       "script: improve mode carries the existing negative")
expect(PromptAssistantScript.improveMessages(prompt: "x", negative: "")[1].content.contains("Current negative") == false,
       "script: improve mode omits an empty negative")

// MARK: - Build 7: diagnostics summary extraction
//
// The lines below are shaped exactly as the wrapper re-emits
// them: "SD <LVL> " prefix, engine text, " --- file:line"
// origin suffix (ggml-origin lines carry a "ggml: " prefix
// instead). The decisive facts for the falsified-FA diagnosis:
// the RESOLVED mode (never the requested one), the probe
// verdict, the runner failure line, the graph measure lines.

let faOnLines = [
    "SD INF ENC FA module=te component=clip mode=auto resolved=off --- dgl/models/model_runtime.cpp:437",
    "SD INF flash attention auto: MTL0 -> on (probe: normal 12.345 ms, flash 9.876 ms) --- core/probe/flash_attn.cpp:102",
    "SD INF ENC FA module=diffusion component=unet mode=auto resolved=on --- dgl/models/model_runtime.cpp:437",
    "SD INF ENC exec desc=unet measure backend=MTL0 bytes=123456789 --- core/execution_engine.cpp:627",
]
let faOn = DiagSummary.summarize(lines: faOnLines)
expect(faOn.diffusionFA == "on",
       "diag: diffusion resolved=on extracted (te line ignored)")
expect(faOn.probeVerdict == "MTL0 -> on (probe: normal 12.345 ms, flash 9.876 ms)",
       "diag: probe verdict extracted, origin suffix stripped")
expect(faOn.contextText.contains("diffusion=on") && faOn.contextText.contains("MTL0 -> on"),
       "diag: context text carries resolved + probe")
expect(faOn.execMeasures.count == 1 && faOn.execMeasures[0].contains("desc=unet"),
       "diag: exec measure line kept")

let faOffLines = [
    "SD WRN flash attention auto: MTL0 -> off (probe failed: command buffer failed) --- core/probe/flash_attn.cpp:108",
    "SD INF ENC FA module=diffusion component=unet mode=auto resolved=off --- dgl/models/model_runtime.cpp:437",
    "SD ERR ENC runner 'unet' compute FAILED phase=engine_execute status=GGML status: error (operation failed)(-1) backend=MTL0 graph_nodes=5241 graph_leafs=-1 device_memory_error='' --- core/ggml_runner.cpp:282",
]
let faOff = DiagSummary.summarize(lines: faOffLines)
expect(faOff.diffusionFA == "off",
       "diag: diffusion resolved=off extracted")
expect(faOff.probeVerdict?.contains("probe failed") == true,
       "diag: failed-probe verdict kept")
expect(faOff.runnerFailure?.contains("phase=engine_execute") == true
       && faOff.runnerFailure?.contains("graph_nodes=5241") == true,
       "diag: runner failure line captured whole")

let faHardOff = DiagSummary.summarize(lines: [
    "SD INF ENC FA module=diffusion component=unet mode=off resolved=off --- dgl/models/model_runtime.cpp:437",
])
expect(faHardOff.diffusionFA == "off" && faHardOff.probeVerdict == nil,
       "diag: switch Off -> resolved=off, no probe line exists")

let faLastWins = DiagSummary.summarize(lines: [
    "SD INF ENC FA module=diffusion component=unet mode=auto resolved=on --- x:1",
    "SD INF ENC FA module=diffusion component=unet mode=auto resolved=off --- x:1",
])
expect(faLastWins.diffusionFA == "off",
       "diag: last ENC FA line wins (per-runner reconfigures)")

let faNone = DiagSummary.summarize(lines: ["SD INF unrelated line"])
expect(faNone.diffusionFA == nil && faNone.contextText.contains("unknown"),
       "diag: no FA lines -> context says unknown, never guesses")

expect(DiagSummary.token(after: "resolved=", in: "mode=auto resolved=on rest") == "on",
       "diag: token extraction stops at whitespace")
expect(DiagSummary.token(after: "resolved=", in: "nothing here") == nil,
       "diag: token extraction misses cleanly")
expect(DiagSummary.isInteresting("SD INF ENC FA module=diffusion resolved=on")
       && DiagSummary.isInteresting("SDW CONFIG backend=metal")
       && !DiagSummary.isInteresting("SD VRB ggml: some per-node debug line"),
       "diag: interesting-line filter keeps signal, drops graph-debug flood")

// MARK: - Build 7: diagnostics recorder round-trip

let diagDir = tmp.appendingPathComponent("diagnostics", isDirectory: true)
let recorder = GenerateDiagnostics(directory: diagDir)
recorder.begin(header: ["=== RenderSpike generate diagnostics ===", "flash_attn_requested=auto"])
recorder.appendLine("SD INF flash attention auto: MTL0 -> off (probe: normal 3.0 ms, flash 2.0 ms) --- core/probe/flash_attn.cpp:102")
recorder.appendLine("SD INF ENC FA module=diffusion component=unet mode=auto resolved=off --- dgl/models/model_runtime.cpp:437")
recorder.appendLine("SD VRB ggml: ggml_metal_graph_compute: node[  123] - FLASH_ATTN_EXT unet.attn")
recorder.waypoint("engine-call", detail: "sdw_generate")
let diagResult = recorder.finish(outcome: "failed",
                                 errorText: "diffusion compute failed <- SD ERR ... ggml_runner.cpp:286\nsecond line of the error")
expect(diagResult.diffusionFA == "off",
       "diag recorder: finish returns the resolved summary")
expect(recorder.lastSummary?.diffusionFA == "off" && recorder.lastOutcome == "failed",
       "diag recorder: last summary/outcome stored for the failure context")
let diagFile = recorder.latestFileURL()
expect(diagFile != nil && FileManager.default.fileExists(atPath: diagFile!.path),
       "diag recorder: record file exists after finish")
let diagText = diagFile.flatMap { try? String(contentsOf: $0, encoding: .utf8) } ?? ""
expect(diagText.contains("flash_attn_requested=auto"),
       "diag recorder: header persisted")
expect(diagText.contains("FLASH_ATTN_EXT"),
       "diag recorder: full engine stream persisted (incl. VRB graph lines)")
expect(diagText.contains("DIAG-WAYPOINT engine-call"),
       "diag recorder: waypoint persisted")
expect(diagText.contains("resolved_flash_attn diffusion=off"),
       "diag recorder: footer carries the RESOLVED mode")
expect(diagText.contains("second line of the error"),
       "diag recorder: full multi-line error text in the footer, untruncated")
expect(diagText.contains("[+0."),
       "diag recorder: lines carry elapsed stamps")

// Pruning: begin() keeps only the newest records (4 old + new).
for _ in 0..<6 {
    recorder.begin(header: ["h"])
    recorder.finish(outcome: "success", errorText: nil)
}
let keptRecords = (try? FileManager.default.contentsOfDirectory(atPath: diagDir.path))?
    .filter { $0.hasPrefix("generate-") } ?? []
expect(keptRecords.count == 5,
       "diag recorder: records pruned to the last 5 (got \(keptRecords.count))")

expect(!MetalSnapshot.line().isEmpty,
       "diag: metal snapshot line formats on any platform")
expect(DiagFormat.elapsed(1.5) == "+1.500s",
       "diag: elapsed stamp format")

// MARK: - Video init-frame conversion (Build 12)
//
// The Video tab decodes the selected still to packed RGB for the
// Wan engine (ImageUtil.loadRGB -> PixelConvert). Build 12's bug:
// loadRGB rendered into a 24-bit bitmap context, which
// CoreGraphics does not support — it returned nil for every
// still. The conversion half is pure and covered here, including
// end-to-end over a fixture in the app's own saved-still format.

func fixturePixel(_ x: Int, _ y: Int) -> (UInt8, UInt8, UInt8) {
    (UInt8((x * 37 + y * 11) % 256), UInt8((x * 3 + y * 53) % 256), UInt8((x * 91 + y * 7) % 256))
}

// Direct conversion checks: alpha dropped verbatim, RGB copied
// byte-for-byte regardless of the alpha value.
do {
    var rgba = Data()
    for y in 0..<2 {
        for x in 0..<3 {
            let (r, g, b) = fixturePixel(x, y)
            rgba.append(contentsOf: [r, g, b, UInt8((x + y * 3) * 40 % 256)])
        }
    }
    let rgb = PixelConvert.rgb(fromRGBA: rgba, width: 3, height: 2)
    expect(rgb?.count == 18, "pixelconvert: RGBA 3x2 -> 18 RGB bytes")
    var expected = Data()
    for y in 0..<2 { for x in 0..<3 { let (r, g, b) = fixturePixel(x, y); expected.append(contentsOf: [r, g, b]) } }
    expect(rgb == expected, "pixelconvert: channels copied verbatim, alpha dropped")
    expect(PixelConvert.rgb(fromRGBA: rgba, width: 3, height: 3) == nil,
           "pixelconvert: size mismatch -> nil")
    expect(PixelConvert.rgb(fromRGBA: Data(), width: 0, height: 2) == nil,
           "pixelconvert: zero width -> nil")
}

// Fixture decode: tools/hosttest/fixtures/still-6x4.png is a
// conforming PNG in the app's saved-still format (8-bit RGB,
// colour type 2 — what GalleryStore.saveImage writes), generated
// by make_fixture.py with stored IDAT blocks + filter-0 rows so
// this minimal reader needs no inflate. It was verified at
// generation time by PIL, an independent decoder.
func readFixturePNG(_ url: URL) -> (rgb: Data, width: Int, height: Int)? {
    guard let data = try? Data(contentsOf: url), data.count > 8 else { return nil }
    let bytes = [UInt8](data)
    guard Array(bytes[0..<8]) == [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A] else { return nil }
    var pos = 8
    var width = 0, height = 0
    var idat = Data()
    while pos + 8 <= bytes.count {
        let len = Int(bytes[pos]) << 24 | Int(bytes[pos + 1]) << 16 | Int(bytes[pos + 2]) << 8 | Int(bytes[pos + 3])
        let type = String(bytes: bytes[(pos + 4)..<(pos + 8)], encoding: .ascii) ?? ""
        let body = Array(bytes[(pos + 8)..<(pos + 8 + len)])
        if type == "IHDR" {
            width = Int(body[0]) << 24 | Int(body[1]) << 16 | Int(body[2]) << 8 | Int(body[3])
            height = Int(body[4]) << 24 | Int(body[5]) << 16 | Int(body[6]) << 8 | Int(body[7])
            guard body[8] == 8, body[9] == 2 else { return nil }  // 8-bit, colour type 2 (RGB)
        } else if type == "IDAT" {
            idat.append(contentsOf: body)
        } else if type == "IEND" {
            break
        }
        pos += 12 + len
    }
    // zlib stream of stored (uncompressed) blocks only.
    let z = [UInt8](idat)
    guard z.count > 2, z[0] == 0x78 else { return nil }
    var zp = 2
    var raw = Data()
    var last = false
    while !last {
        guard zp < z.count else { return nil }
        last = (z[zp] & 1) == 1
        guard (z[zp] >> 1) & 3 == 0 else { return nil }  // stored block
        zp += 1
        guard zp + 4 <= z.count else { return nil }
        let len = Int(z[zp]) | Int(z[zp + 1]) << 8
        zp += 4  // LEN + NLEN
        guard zp + len <= z.count else { return nil }
        raw.append(contentsOf: z[zp..<(zp + len)])
        zp += len
    }
    guard width > 0, height > 0, raw.count == height * (1 + width * 3) else { return nil }
    var rgb = Data()
    for y in 0..<height {
        let rowStart = y * (1 + width * 3)
        guard raw[rowStart] == 0 else { return nil }  // filter: none
        rgb.append(raw[(rowStart + 1)..<(rowStart + 1 + width * 3)])
    }
    return (rgb, width, height)
}

do {
    // #file is the path as passed to swiftc — relative to the
    // app/ dir under the documented run command above (the suite
    // has always been run from app/). The CWD-relative candidate
    // covers the same invocation.
    let fixtureCandidates = [
        URL(fileURLWithPath: #file).deletingLastPathComponent()
            .appendingPathComponent("fixtures/still-6x4.png"),
        URL(fileURLWithPath: "tools/hosttest/fixtures/still-6x4.png"),
    ]
    let fixtureURL = fixtureCandidates.first { FileManager.default.fileExists(atPath: $0.path) } ?? fixtureCandidates[0]
    let decoded = readFixturePNG(fixtureURL)
    expect(decoded != nil, "fixture: saved-still PNG decodes")
    if let decoded {
        expect(decoded.width == 6 && decoded.height == 4,
               "fixture: dims 6x4 (got \(decoded.width)x\(decoded.height))")
        var expected = Data()
        for y in 0..<4 { for x in 0..<6 { let (r, g, b) = fixturePixel(x, y); expected.append(contentsOf: [r, g, b]) } }
        expect(decoded.rgb == expected, "fixture: decoded pixels match the generated pattern")
        // The device path: platform decode yields RGBA (opaque
        // still -> alpha 255), PixelConvert produces the engine's
        // packed RGB. Must round-trip to the fixture's own pixels.
        var rgba = Data()
        for i in stride(from: 0, to: decoded.rgb.count, by: 3) {
            rgba.append(contentsOf: [decoded.rgb[i], decoded.rgb[i + 1], decoded.rgb[i + 2], 255])
        }
        expect(PixelConvert.rgb(fromRGBA: rgba, width: decoded.width, height: decoded.height) == expected,
               "fixture: RGBA round-trip through PixelConvert == saved-still pixels")
    }
}

// MARK: - Build 13: VideoGate (the Video tab's Generate gating)
//
// André's Build 12 report: still selected, Generate stayed
// greyed out — the old gate included the @State motion prompt
// (empty after every relaunch) and explained nothing. The gate
// is now: still selected + Wan set present + every role file
// verified, with a named blocker line per unmet requirement.
do {
    func role(_ role: String, _ file: String, _ status: ModelCatalog.FileStatus) -> VideoGate.RoleState {
        VideoGate.RoleState(role: role, fileName: file, status: status)
    }
    let allReady = [
        role("checkpoint", "Wan2.2-TI2V-5B-Q5_K_M.gguf", .verified),
        role("vae", "wan2.2_vae.safetensors", .verified),
        role("textEncoder", "umt5-xxl-encoder-Q4_K_M.gguf", .verified),
    ]
    expect(VideoGate.canGenerate(stillSelected: true, setPresent: true, roles: allReady),
           "videogate: still + complete verified set enables Generate")
    expect(VideoGate.blockers(stillSelected: true, setPresent: true, roles: allReady).isEmpty,
           "videogate: no blockers when enabled")

    let noStill = VideoGate.blockers(stillSelected: false, setPresent: true, roles: allReady)
    expect(noStill.count == 1 && noStill[0].contains("still"),
           "videogate: no still selected names the still blocker")
    expect(!VideoGate.canGenerate(stillSelected: false, setPresent: true, roles: allReady),
           "videogate: no still disables Generate")

    let vaeMissing = [
        role("checkpoint", "Wan2.2-TI2V-5B-Q5_K_M.gguf", .verified),
        role("vae", "wan2.2_vae.safetensors", .missing),
        role("textEncoder", "umt5-xxl-encoder-Q4_K_M.gguf", .verified),
    ]
    let vaeBlockers = VideoGate.blockers(stillSelected: true, setPresent: true, roles: vaeMissing)
    expect(vaeBlockers.count == 1 && vaeBlockers[0].contains("Wan VAE") && vaeBlockers[0].contains("wan2.2_vae.safetensors") && vaeBlockers[0].contains("not downloaded"),
           "videogate: missing VAE names the role, the file and the state")

    let teUnverified = [
        role("checkpoint", "Wan2.2-TI2V-5B-Q5_K_M.gguf", .verified),
        role("vae", "wan2.2_vae.safetensors", .verified),
        role("textEncoder", "umt5-xxl-encoder-Q4_K_M.gguf", .presentUnverified),
    ]
    let teBlockers = VideoGate.blockers(stillSelected: true, setPresent: true, roles: teUnverified)
    expect(teBlockers.count == 1 && teBlockers[0].contains("Wan text encoder") && teBlockers[0].contains("not verified"),
           "videogate: unverified text encoder names the role and the state")

    let twoOut = VideoGate.blockers(stillSelected: true, setPresent: true, roles: [
        role("checkpoint", "Wan2.2-TI2V-5B-Q5_K_M.gguf", .missing),
        role("vae", "wan2.2_vae.safetensors", .verified),
        role("textEncoder", "umt5-xxl-encoder-Q4_K_M.gguf", .missing),
    ])
    expect(twoOut.count == 2, "videogate: two unready roles produce two named blockers")

    let setGone = VideoGate.blockers(stillSelected: true, setPresent: false, roles: [])
    expect(setGone.count == 1 && setGone[0].contains("missing from the catalogue"),
           "videogate: absent catalogue set is named, never silently enabled")
    expect(!VideoGate.canGenerate(stillSelected: true, setPresent: false, roles: []),
           "videogate: absent set disables Generate")
}

// MARK: - Build 13: DiagSummary statistics extraction
//
// The record footer must carry the run's LATENT STATS / OUTPUT
// STATS lines (cleaned of the level prefix and the origin
// suffix), in stream order — they are the fault-localising
// measurements for the completed-but-noise failure.
do {
    let lines = [
        "SD INF sampling started: method=dpm++2m, steps=5",
        "SD INF LATENT STATS where=sample step=1 shape=[104x152x4x1] ch0 mean=0.0100 std=9.1000 min=-40.0 max=41.0 nan=0 inf=0 --- dgl/ops/preview.cpp:31",
        "SD INF LATENT STATS where=sample step=5 shape=[104x152x4x1] ch0 mean=0.0200 std=1.1000 min=-5.0 max=5.5 nan=0 inf=0 --- dgl/ops/preview.cpp:31",
        "SD INF LATENT STATS where=vae-in shape=[104x152x4x1] ch0 mean=0.1500 std=8.4000 min=-38.0 max=42.0 nan=0 inf=0 --- dgl/ops/vae.cpp:52",
        "SD INF LATENT STATS where=vae-out shape=[832x1216x3x1] ch0 mean=0.5000 std=0.2000 min=0.0 max=1.0 nan=0 inf=0 --- dgl/ops/vae.cpp:80",
        "SDW OUTPUT STATS ch0 mean=127.50 std=40.10 min=0 max=255 at0=0.010 at255=0.020",
        "SD INF computing vae decode graph completed, taking 12.34s",
    ]
    let summary = DiagSummary.summarize(lines: lines)
    expect(summary.statsLines.count == 5,
           "diagstats: all five stats lines extracted (got \(summary.statsLines.count))")
    expect(summary.statsLines.first?.contains("where=sample step=1") == true,
           "diagstats: first line is the step-1 sampler latent")
    expect(summary.statsLines.last?.contains("OUTPUT STATS") == true,
           "diagstats: last line is the wrapper output stats")
    expect(summary.statsLines.allSatisfy { !$0.contains(" --- ") && !$0.hasPrefix("SD INF") },
           "diagstats: lines are cleaned of origin suffix and level prefix")
    expect(DiagSummary.isInteresting("SD INF LATENT STATS where=vae-in ..."),
           "diagstats: stats lines survive the interesting-line filter")
}

print(failures == 0 ? "ALL PASS" : "\(failures) FAILURES")
exit(failures == 0 ? 0 : 1)
