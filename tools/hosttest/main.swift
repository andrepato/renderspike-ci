import Foundation

// Host tests for RenderSpike's pure logic (ModelCatalog +
// DownloadSource + SegmentedDownload): storage preflight
// shortfall maths, catalogue integrity, the safetensors/GGUF
// header check and streamed copy behind Files import, the
// fastest-source race decisions, and (Build 3) the segment
// split maths, assembly byte-identity, the 200-fallback signal,
// handover offset persistence, and the honest probe meter.
// Run with:
//   swiftc Sources/RenderSpikeApp/ModelCatalog.swift Sources/RenderSpikeApp/DownloadSource.swift Sources/RenderSpikeApp/SegmentedDownload.swift tools/hosttest/main.swift -o /tmp/rs-host-test && /tmp/rs-host-test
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

print(failures == 0 ? "ALL PASS" : "\(failures) FAILURES")
exit(failures == 0 ? 0 : 1)
