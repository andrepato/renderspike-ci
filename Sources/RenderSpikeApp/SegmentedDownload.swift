import Foundation

/// Parallel segmented downloading — the pure logic (Build 3).
///
/// Why: André's iPad measured 0.4 MB/s from BOTH download
/// sources on a single connection (Build 2 probe). The hosts
/// cap per-connection throughput, so one file is fetched as
/// several concurrent Range requests ("segments"), each landing
/// in its own part file; the parts are then concatenated and
/// the assembled file goes through the exact same header +
/// SHA-256 verification as a single-stream download.
///
/// Correctness rules (all host-tested):
/// - Segments are explicit byte ranges [start, end] that tile
///   the file exactly — contiguous, non-overlapping, complete.
/// - A segment is fetched as a sequence of bounded CHUNKS
///   (16 MiB). A chunk's bytes join the part file only when its
///   download task finishes, and the segment's persisted
///   `received` offset advances at the same moment — so the
///   persisted offset ALWAYS equals the part file's length, and
///   a relaunch or a foreground/background handover resumes a
///   segment from its persisted offset with a fresh Range
///   request. URLSession resume blobs are never used for
///   ranges (they are opaque and not portable across sessions).
///   The most a handover can lose is the chunk in flight.
/// - All segments of one file are served by ONE source (the
///   file's bound source, stored in the state) — never mixed.
/// - If a server answers a Range request with the whole file
///   (HTTP 200 instead of 206), the transfer falls back to
///   single-stream for that file (the Downloader detects it
///   from the task's expected byte count, see
///   `rangeWasIgnored`).

struct SegmentPlan: Codable, Equatable, Sendable {
    var index: Int
    /// First byte of the segment (inclusive).
    var start: Int64
    /// Last byte of the segment (inclusive).
    var end: Int64
    /// Bytes already landed in this segment's part file.
    var received: Int64 = 0
    var complete: Bool = false

    var length: Int64 { end - start + 1 }
    var remaining: Int64 { length - received }
}

/// The persisted state of one segmented download: everything a
/// relaunch or a session handover needs to resume exactly.
struct SegmentedFileState: Codable, Equatable, Sendable {
    var fileName: String
    var totalBytes: Int64
    /// DownloadSource raw value — the one source serving every
    /// segment of this file.
    var sourceRaw: String
    var segments: [SegmentPlan]

    var totalReceived: Int64 { segments.reduce(0) { $0 + $1.received } }
    var isComplete: Bool { segments.allSatisfy(\.complete) }
}

enum SegmentPlanner {
    /// Files larger than this are segmented; at or below it a
    /// single stream is simpler and just as fast.
    static let segmentedThreshold: Int64 = 256 * 1024 * 1024
    /// Aim for segments of about this size (fewer, larger
    /// segments for smaller files; capped by maxSegments).
    static let targetSegmentBytes: Int64 = 512 * 1024 * 1024
    static let maxSegments = 8
    /// One in-flight chunk per segment is the unit of landed
    /// progress: a chunk's bytes join the part file atomically
    /// (from the transfer's point of view) when its task
    /// finishes, and the persisted offset advances with it.
    static let chunkBytes: Int64 = 16 * 1024 * 1024

    static func segmentCount(forSize size: Int64) -> Int {
        guard size > segmentedThreshold else { return 1 }
        let byTarget = Int((size + targetSegmentBytes - 1) / targetSegmentBytes)
        return min(maxSegments, max(2, byTarget))
    }

    /// Split [0, totalBytes) into contiguous segment ranges.
    static func plan(fileName: String, totalBytes: Int64, source: DownloadSource) -> SegmentedFileState {
        let count = segmentCount(forSize: totalBytes)
        var segments: [SegmentPlan] = []
        var start: Int64 = 0
        for i in 0..<count {
            let remaining = totalBytes - start
            let slotsLeft = Int64(count - i)
            let length = (remaining + slotsLeft - 1) / slotsLeft
            let end = start + length - 1
            segments.append(SegmentPlan(index: i, start: start, end: end))
            start = end + 1
        }
        return SegmentedFileState(fileName: fileName, totalBytes: totalBytes,
                                  sourceRaw: source.rawValue, segments: segments)
    }

    /// The next byte range to fetch for a segment, or nil when
    /// the segment is fully landed. Chunks are chunkBytes long,
    /// clamped to the segment end.
    static func nextChunk(for segment: SegmentPlan) -> (start: Int64, end: Int64)? {
        guard segment.remaining > 0 else { return nil }
        let start = segment.start + segment.received
        let end = min(segment.end, start + chunkBytes - 1)
        return (start, end)
    }

    /// The scheduling decision after any segment-engine event
    /// (a chunk landed, a chunk task completed, a watchdog
    /// sweep): which segments need a chunk task launched, and
    /// whether the file is ready to assemble. Pure, so the
    /// exact decision the Downloader ships is host-testable.
    ///
    /// `liveSegments` must be the set of segments with a task
    /// CURRENTLY registered — the caller is responsible for
    /// calling this with an accurate set. Build 3's wedge was
    /// exactly an inaccurate call: the append path ran its
    /// scheduling pass while the just-finished task was still
    /// registered (so its segment looked "live" and its next
    /// chunk was skipped), and the completion callback that
    /// removed the registration ran no pass at all — in the
    /// endgame (one incomplete segment, its chunk the last in
    /// flight) the segment's final chunk was never requested
    /// and the file sat at 99% forever. Build 4 runs this pass
    /// again from the completion callback, after the
    /// registration is gone.
    struct SegmentActions: Equatable, Sendable {
        /// Indices of segments that need a chunk task launched.
        var launchSegments: [Int] = []
        /// Every segment landed and no chunk task is live:
        /// assemble + verify now.
        var assemble: Bool = false
    }

    static func actions(state: SegmentedFileState, liveSegments: Set<Int>) -> SegmentActions {
        var result = SegmentActions()
        for seg in state.segments where !seg.complete && !liveSegments.contains(seg.index) {
            if nextChunk(for: seg) != nil { result.launchSegments.append(seg.index) }
        }
        result.assemble = state.isComplete && liveSegments.isEmpty
        return result
    }

    /// Reconcile a persisted state with the part files actually
    /// on disk (a crash can leave a part file shorter than the
    /// persisted offset — never longer in practice, but clamp
    /// both ways): `received` becomes the smaller of the two,
    /// and `complete` is recomputed from the clamped value.
    /// The caller truncates any over-long part file to the
    /// reconciled offset before resuming.
    static func reconcile(state: SegmentedFileState, partSizes: [Int: Int64]) -> SegmentedFileState {
        var result = state
        for i in result.segments.indices {
            let onDisk = partSizes[result.segments[i].index] ?? 0
            result.segments[i].received = min(result.segments[i].received, onDisk)
            result.segments[i].complete = result.segments[i].received >= result.segments[i].length
        }
        return result
    }

    /// A server that ignores the Range header answers with the
    /// whole file, so the task expects far more bytes than the
    /// chunk it was created for. That mismatch is the fallback
    /// signal (detected on the first progress callback, not
    /// after a multi-GB mistake completes).
    static func rangeWasIgnored(expectedToReceive: Int64, chunkLength: Int64) -> Bool {
        expectedToReceive > chunkLength
    }

    /// Build 2 resume blobs vs segments: a big file whose
    /// single-stream blob already holds at least half the file
    /// finishes faster by resuming the blob than by restarting
    /// segmented; below half, the blob is discarded and the
    /// segmented transfer starts fresh. Small files always use
    /// the blob path (they are never segmented).
    static func shouldFinishViaResumeBlob(bytesWritten: Int64, totalBytes: Int64) -> Bool {
        guard totalBytes > segmentedThreshold, bytesWritten > 0 else { return false }
        return bytesWritten * 2 >= totalBytes
    }
}

/// Streamed concatenation of segment part files into the
/// assembled file, plus the chunk-append used when a segment
/// chunk lands. Constant memory (1 MiB buffer) regardless of
/// file size — the same discipline as ModelCatalog.streamCopy.
enum SegmentAssembler {
    enum AssemblyFailure: Error, Equatable {
        case missingPart(segment: Int)
        case shortPart(segment: Int, expected: Int64, actual: Int64)
        case ioError(String)
    }

    /// Append the whole contents of `source` to `destination`
    /// (created when missing). Returns the bytes appended.
    @discardableResult
    static func appendContents(of source: URL, to destination: URL) throws -> Int64 {
        guard let input = try? FileHandle(forReadingFrom: source) else {
            throw AssemblyFailure.ioError("could not open \(source.lastPathComponent) to append")
        }
        defer { try? input.close() }
        if !FileManager.default.fileExists(atPath: destination.path) {
            guard FileManager.default.createFile(atPath: destination.path, contents: nil) else {
                throw AssemblyFailure.ioError("could not create \(destination.lastPathComponent)")
            }
        }
        guard let output = try? FileHandle(forWritingTo: destination) else {
            throw AssemblyFailure.ioError("could not open \(destination.lastPathComponent) for appending")
        }
        defer { try? output.close() }
        do {
            _ = try output.seekToEnd()
            var total: Int64 = 0
            while true {
                let chunk = try input.read(upToCount: 1 << 20) ?? Data()
                if chunk.isEmpty { break }
                try output.write(contentsOf: chunk)
                total += Int64(chunk.count)
            }
            return total
        } catch let failure as AssemblyFailure {
            throw failure
        } catch {
            throw AssemblyFailure.ioError(error.localizedDescription)
        }
    }

    /// Concatenate every segment's part file, in segment order,
    /// into `destination` (replaced if present). Every part
    /// must exist at exactly its segment length — anything else
    /// is a named failure, never a silently corrupt assembly.
    /// Returns the assembled byte count.
    @discardableResult
    static func assemble(state: SegmentedFileState, partURL: (Int) -> URL, into destination: URL) throws -> Int64 {
        for segment in state.segments {
            let url = partURL(segment.index)
            let attrs = try? FileManager.default.attributesOfItem(atPath: url.path)
            guard let size = (attrs?[.size] as? NSNumber)?.int64Value else {
                throw AssemblyFailure.missingPart(segment: segment.index)
            }
            guard size == segment.length else {
                throw AssemblyFailure.shortPart(segment: segment.index, expected: segment.length, actual: size)
            }
        }
        try? FileManager.default.removeItem(at: destination)
        guard FileManager.default.createFile(atPath: destination.path, contents: nil) else {
            throw AssemblyFailure.ioError("could not create \(destination.lastPathComponent)")
        }
        var total: Int64 = 0
        for segment in state.segments {
            total += try appendContents(of: partURL(segment.index), to: destination)
        }
        return total
    }
}

/// The honest source-probe measurement (Build 3): the Build 2
/// probe timed an 8 MB sample INCLUDING connection warm-up
/// (DNS/TLS/redirect/CDN ramp), which understates sustained
/// throughput and made both sources read the same. Here the
/// first ~1 MB is discarded as warm-up, and throughput is
/// measured over the window after it — up to ~32 MB or ~6 s,
/// whichever comes first (30 s hard cap for the whole probe).
/// Pure maths over timestamped cumulative-byte samples, so the
/// exact computation the app ships is host-testable.
enum ProbeMeter {
    static let warmupBytes: Int64 = 1 * 1024 * 1024
    static let maxMeasureBytes: Int64 = 32 * 1024 * 1024
    static let maxMeasureSeconds: TimeInterval = 6
    static let hardTimeoutSeconds: TimeInterval = 30
    /// Below this window the sample is too short to trust.
    static let minWindowSeconds: TimeInterval = 0.25

    struct Sample: Equatable, Sendable {
        var bytes: Int64
        var at: Date
    }

    /// The measurement window: from the first sample at or past
    /// the warm-up byte count to the last sample. Nil when the
    /// warm-up was never crossed.
    static func window(samples: [Sample]) -> (bytes: Int64, seconds: TimeInterval)? {
        guard let first = samples.first,
              let anchor = samples.first(where: { $0.bytes >= warmupBytes }),
              let last = samples.last, last.bytes > anchor.bytes else { return nil }
        _ = first
        let seconds = last.at.timeIntervalSince(anchor.at)
        guard seconds > 0 else { return nil }
        return (last.bytes - anchor.bytes, seconds)
    }

    /// Sustained bytes/second after warm-up, or -1 when the
    /// sample never crossed warm-up or the window is too short
    /// to mean anything.
    static func sustainedSpeed(samples: [Sample]) -> Double {
        guard let window = window(samples: samples),
              window.seconds >= minWindowSeconds, window.bytes > 0 else { return -1 }
        return Double(window.bytes) / window.seconds
    }

    /// Whether the probe has measured enough (or taken too
    /// long) and should stop: window byte cap, window time cap,
    /// or the hard cap on the whole probe.
    static func shouldStop(samples: [Sample], now: Date) -> Bool {
        guard let first = samples.first else { return false }
        if now.timeIntervalSince(first.at) >= hardTimeoutSeconds { return true }
        guard let anchor = samples.first(where: { $0.bytes >= warmupBytes }),
              let last = samples.last else { return false }
        if last.bytes - anchor.bytes >= maxMeasureBytes { return true }
        if last.at.timeIntervalSince(anchor.at) >= maxMeasureSeconds { return true }
        return false
    }
}
