import Foundation
#if canImport(Metal)
import Metal
#endif

// Build 7 — verbose generate diagnostics.
//
// Build 6's flash-attn fix was falsified on device with the
// identical UNet engine_execute error, and the old surface could
// not say WHICH attention path the engine's probe resolved to,
// which op inside the 5,241-node graph faulted, or how far
// execution got: the Swift side kept only the last SD ERR/SDW
// line for display and dropped the rest of the engine's log
// stream. This file is the capture layer that ends that:
//
//   * GenerateDiagnostics records EVERY engine/wrapper log line
//     of a generate, timestamped, into a persisted per-run file
//     (Documents/diagnostics/generate-<timestamp>.txt), written
//     incrementally as lines arrive and flushed at every
//     waypoint, so the record survives the app being killed.
//   * Waypoints mark the run's phases (begin, ctx/config,
//     first step, first preview, finish) with elapsed time,
//     memory headroom and a Metal snapshot.
//   * DiagSummary extracts the decisive facts from the stream —
//     above all the RESOLVED flash-attention mode (the engine's
//     own "ENC FA module=diffusion ... resolved=on/off" and
//     "flash attention auto: MTL0 -> ..." probe lines), the
//     runner failure line and the per-runner graph measure
//     lines — for the record footer, the RunLog entry and the
//     on-screen failure context.
//
// The extraction/formatting logic is pure and host-tested; the
// Metal snapshot is the only platform-bound part.

enum DiagSummary {
    struct Resolved: Equatable {
        /// "on"/"off" from the LAST "ENC FA module=diffusion"
        /// line (the diffusion module is the UNet — the runner
        /// that faults). nil when the engine never logged one.
        var diffusionFA: String?
        /// The probe verdict text after "flash attention auto:",
        /// e.g. "MTL0 -> off (probe: normal 12.3 ms, flash 9.8 ms)".
        var probeVerdict: String?
        /// Last "compute FAILED" runner line, verbatim.
        var runnerFailure: String?
        /// Last "ENC exec ... measure" line per runner desc.
        var execMeasures: [String]
        /// Build 13: the latent/output statistics lines of the
        /// run, in stream order ("LATENT STATS where=sample /
        /// vae-in / vae-out ..." from the engine, "SDW OUTPUT
        /// STATS ..." from the wrapper), cleaned for display.
        /// These are the measurements that split a bad-output
        /// fault between sampling and decode.
        var statsLines: [String] = []

        /// One-liner for the failure context / RunLog: the
        /// resolved truth, never the requested mode.
        var contextText: String {
            guard let fa = diffusionFA else { return "unknown (no ENC FA line captured)" }
            var text = "diffusion=\(fa)"
            if let probe = probeVerdict { text += " · probe \(probe)" }
            return text
        }
    }

    /// The token immediately after `key` in `line` (up to the
    /// next whitespace), or nil.
    static func token(after key: String, in line: String) -> String? {
        guard let range = line.range(of: key) else { return nil }
        let rest = line[range.upperBound...]
        let token = rest.prefix { !$0.isWhitespace }
        return token.isEmpty ? nil : String(token)
    }

    /// Strip the wrapper's level prefix and the engine's
    /// " --- file:line" origin suffix for compact display.
    static func clean(_ line: String) -> String {
        var text = line
        if let range = text.range(of: " --- ") {
            text = String(text[..<range.lowerBound])
        }
        for prefix in ["SD ERR ", "SD WRN ", "SD INF ", "SD DBG ", "SD VRB "] {
            if text.hasPrefix(prefix) { text = String(text.dropFirst(prefix.count)); break }
        }
        return text
    }

    static func summarize(lines: [String]) -> Resolved {
        var diffusionFA: String?
        var probeVerdict: String?
        var runnerFailure: String?
        var measures: [String: String] = [:]
        var measureOrder: [String] = []
        var statsLines: [String] = []
        for raw in lines {
            if raw.contains("LATENT STATS") || raw.contains("OUTPUT STATS") {
                statsLines.append(clean(raw))
            }
            if raw.contains("ENC FA module=diffusion") {
                if let resolved = token(after: "resolved=", in: raw) {
                    diffusionFA = resolved
                }
            }
            if let range = raw.range(of: "flash attention auto:") {
                let tail = clean(String(raw[range.upperBound...]))
                probeVerdict = tail.trimmingCharacters(in: .whitespaces)
            }
            if raw.contains("compute FAILED") {
                runnerFailure = clean(raw)
            }
            if raw.contains("ENC exec"), raw.contains("measure backend=") {
                let desc = token(after: "desc=", in: raw) ?? "?"
                if measures[desc] == nil { measureOrder.append(desc) }
                measures[desc] = clean(raw)
            }
        }
        return Resolved(diffusionFA: diffusionFA,
                        probeVerdict: probeVerdict,
                        runnerFailure: runnerFailure,
                        execMeasures: measureOrder.map { measures[$0]! },
                        statsLines: statsLines)
    }

    /// Is this line worth keeping in the (bounded) in-memory
    /// buffer the summary is extracted from? The full stream
    /// always goes to the file; this only bounds RAM.
    static func isInteresting(_ line: String) -> Bool {
        line.contains("ENC ") || line.contains("SDW ") ||
        line.contains("flash attention") || line.contains("sampling") ||
        line.contains("FAILTRAIL") || line.contains("DIAG ") ||
        line.contains("STATS") ||
        line.contains("SD ERR") || line.contains("SD WRN")
    }
}

/// Device/GPU state at a waypoint (Build 7 brief §4): Metal
/// device name, recommended working set, current allocated
/// size, process memory headroom — one line.
enum MetalSnapshot {
    static func line() -> String {
        var parts: [String] = []
        #if canImport(Metal)
        if let device = MTLCreateSystemDefaultDevice() {
            parts.append("mtl_device=\(device.name)")
            parts.append("mtl_recommended_max_working_set=\(DiagFormat.gib(device.recommendedMaxWorkingSetSize))")
            parts.append("mtl_current_allocated=\(DiagFormat.gib(device.currentAllocatedSize))")
        } else {
            parts.append("mtl_device=none")
        }
        #else
        parts.append("mtl_device=n/a")
        #endif
        #if canImport(Darwin)
        parts.append("proc_avail=\(DiagFormat.gib(os_proc_available_memory()))")
        parts.append("phys_ram=\(DiagFormat.gib(ProcessInfo.processInfo.physicalMemory))")
        #endif
        return parts.joined(separator: " ")
    }
}

enum DiagFormat {
    static func gib<T: BinaryInteger>(_ bytes: T) -> String {
        String(format: "%.2f GiB", Double(bytes) / 1_073_741_824)
    }

    static func elapsed(_ seconds: TimeInterval) -> String {
        String(format: "+%.3fs", seconds)
    }
}

/// The per-generate diagnostics recorder. One record per image
/// generate; records are files in Documents/diagnostics named
/// generate-<yyyyMMdd-HHmmss>.txt, newest kept (older pruned to
/// the last 5 at begin). Lines are written as they arrive —
/// a killed app leaves a complete-up-to-the-last-line record.
final class GenerateDiagnostics: @unchecked Sendable {
    static let shared = GenerateDiagnostics(directory: GenerateDiagnostics.defaultDirectory)

    static var defaultDirectory: URL {
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("diagnostics", isDirectory: true)
    }

    private let directory: URL
    private let lock = NSLock()
    private var handle: FileHandle?
    private var startedAt: Date?
    private var interesting: [String] = []
    private var previewNoted = false
    private(set) var currentFileURL: URL?
    private(set) var lastSummary: DiagSummary.Resolved?
    private(set) var lastOutcome: String?

    init(directory: URL) {
        self.directory = directory
    }

    // MARK: lifecycle

    func begin(header: [String]) {
        lock.lock()
        defer { lock.unlock() }
        closeLocked()
        interesting = []
        previewNoted = false
        lastSummary = nil
        lastOutcome = nil
        startedAt = Date()
        try? FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        pruneLocked(keeping: 4)  // + the new file = last 5 records
        var name = "generate-\(Self.fileStamp(Date())).txt"
        var url = directory.appendingPathComponent(name)
        var suffix = 2
        while FileManager.default.fileExists(atPath: url.path) {
            name = "generate-\(Self.fileStamp(Date()))-\(suffix).txt"
            url = directory.appendingPathComponent(name)
            suffix += 1
        }
        _ = FileManager.default.createFile(atPath: url.path, contents: nil)
        currentFileURL = url
        handle = try? FileHandle(forWritingTo: url)
        for line in header { writeLocked(line) }
        writeLocked("DIAG-WAYPOINT begin \(MetalSnapshot.line())")
        try? handle?.synchronize()
    }

    /// Every engine/wrapper log line of the run, in order.
    func appendLine(_ line: String) {
        lock.lock()
        defer { lock.unlock() }
        guard handle != nil else { return }
        writeLocked(line)
        if DiagSummary.isInteresting(line) {
            interesting.append(line)
            if interesting.count > 4000 { interesting.removeFirst(interesting.count - 4000) }
        }
    }

    /// A phase marker with elapsed time + device state; flushed
    /// to disk immediately.
    func waypoint(_ name: String, detail: String = "") {
        lock.lock()
        defer { lock.unlock() }
        guard handle != nil else { return }
        writeLocked("DIAG-WAYPOINT \(name)\(detail.isEmpty ? "" : " \(detail)") \(MetalSnapshot.line())")
        try? handle?.synchronize()
    }

    /// The first VAE-decoded preview proves the decode path is
    /// alive; note it once per record.
    func notePreview() {
        lock.lock()
        let first = !previewNoted
        previewNoted = true
        lock.unlock()
        if first { waypoint("first-preview") }
    }

    /// Close the record with the summary footer: outcome, the
    /// RESOLVED flash-attention truth, the probe verdict, the
    /// runner failure line, per-runner graph measures, the
    /// Metal state at the end, and the full untruncated error
    /// text when the run failed.
    @discardableResult
    func finish(outcome: String, errorText: String?) -> DiagSummary.Resolved {
        lock.lock()
        defer { lock.unlock() }
        let summary = DiagSummary.summarize(lines: interesting)
        lastSummary = summary
        lastOutcome = outcome
        guard handle != nil else { return summary }
        writeLocked("--- DIAGNOSTICS SUMMARY ---")
        writeLocked("outcome=\(outcome) elapsed=\(String(format: "%.1f", elapsedLocked()))s")
        writeLocked("resolved_flash_attn \(summary.contextText)")
        if let failure = summary.runnerFailure {
            writeLocked("runner_failure \(failure)")
        }
        for measure in summary.execMeasures {
            writeLocked("exec_measure \(measure)")
        }
        for stats in summary.statsLines {
            writeLocked("stats \(stats)")
        }
        writeLocked("metal_at_end \(MetalSnapshot.line())")
        if let errorText, !errorText.isEmpty {
            writeLocked("error_full:")
            for line in errorText.split(separator: "\n", omittingEmptySubsequences: false) {
                writeLocked(String(line))
            }
        }
        writeLocked("--- END OF RECORD ---")
        try? handle?.synchronize()
        closeLocked()
        return summary
    }

    /// The newest record on disk (the one Share exports).
    func latestFileURL() -> URL? {
        if let current = currentFileURL, FileManager.default.fileExists(atPath: current.path) {
            return current
        }
        return recordURLs().first
    }

    // MARK: internals

    private func recordURLs() -> [URL] {
        let files = (try? FileManager.default.contentsOfDirectory(
            at: directory, includingPropertiesForKeys: [.creationDateKey])) ?? []
        return files
            .filter { $0.lastPathComponent.hasPrefix("generate-") && $0.pathExtension == "txt" }
            .sorted {
                let a = (try? $0.resourceValues(forKeys: [.creationDateKey]).creationDate) ?? nil
                let b = (try? $1.resourceValues(forKeys: [.creationDateKey]).creationDate) ?? nil
                return (a ?? .distantPast) > (b ?? .distantPast)
            }
    }

    private func pruneLocked(keeping: Int) {
        for url in recordURLs().dropFirst(keeping) {
            try? FileManager.default.removeItem(at: url)
        }
    }

    private func elapsedLocked() -> TimeInterval {
        startedAt.map { Date().timeIntervalSince($0) } ?? 0
    }

    private func writeLocked(_ line: String) {
        guard let handle else { return }
        let stamped = "[\(DiagFormat.elapsed(elapsedLocked()))] \(line)\n"
        try? handle.write(contentsOf: Data(stamped.utf8))
    }

    private func closeLocked() {
        try? handle?.close()
        handle = nil
    }

    private static func fileStamp(_ date: Date) -> String {
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.dateFormat = "yyyyMMdd-HHmmss-SSS"
        return formatter.string(from: date)
    }
}
