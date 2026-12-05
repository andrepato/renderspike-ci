import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif

/// Download sources for the same Hugging Face file, and the racing
/// that picks between them — the SongSpike Build 10 pattern
/// (shipped, VALID), itself ported from PersonaSpike: on André's
/// network huggingface.co can be very slow, while hf-mirror.com
/// mirrors HF paths 1:1. In Auto mode the app races both on this
/// device's current network and downloads from the measurably
/// faster one; the UI shows the winner and the measured speeds,
/// with a manual Auto / HF / Mirror override.
///
/// Build 3 made the probe honest: the Build 2 probe timed an
/// 8 MB sample INCLUDING connection warm-up (DNS/TLS/redirect/
/// CDN ramp), which understates sustained throughput — on
/// André's iPad both sources read an identical 0.4 MB/s. The
/// probe now streams, discards the first ~1 MB as warm-up, and
/// measures sustained throughput over up to ~32 MB or ~6 s per
/// source (see ProbeMeter in SegmentedDownload.swift).
///
/// Integrity is source-independent: whichever source wins, landed
/// files still pass the same header + pinned SHA-256 checks before
/// they count as downloaded. Resume data is bound to the source it
/// was captured from (see SourceRacer.canUseResume).
enum DownloadSource: String, CaseIterable, Sendable {
    case huggingFace
    case hfMirror

    /// Host name, also the short UI label.
    var label: String {
        switch self {
        case .huggingFace: return "huggingface.co"
        case .hfMirror: return "hf-mirror.com"
        }
    }

    var host: String { label }

    /// The catalogue file on this source. The mirror mirrors HF
    /// paths 1:1, so only the host changes; a non-HF URL is
    /// returned unchanged for both sources (nothing to mirror).
    func url(for spec: ModelFileSpec) -> URL? {
        guard let url = spec.url else { return nil }
        guard url.host == "huggingface.co" else { return url }
        var components = URLComponents(url: url, resolvingAgainstBaseURL: false)
        components?.host = host
        return components?.url ?? url
    }

    /// Which source a URL belongs to (nil for anything else). Used
    /// to recognise live tasks after a relaunch regardless of the
    /// source they were created from.
    static func source(for url: URL?) -> DownloadSource? {
        guard let host = url?.host else { return nil }
        return allCases.first { $0.host == host }
    }
}

/// The user's source preference: race automatically (the default),
/// or pin one source. Persisted in UserDefaults; changed from the
/// Models view — no new screens.
enum DownloadSourcePreference: String, CaseIterable, Sendable {
    case auto
    case huggingFace
    case hfMirror

    var label: String {
        switch self {
        case .auto: return "Auto"
        case .huggingFace: return "Hugging Face"
        case .hfMirror: return "Mirror"
        }
    }

    /// The pinned source, or nil in Auto (race decides).
    var forcedSource: DownloadSource? {
        switch self {
        case .auto: return nil
        case .huggingFace: return .huggingFace
        case .hfMirror: return .hfMirror
        }
    }
}

/// Outcome of one source race (or of applying a manual override).
struct SourceRaceResult: Sendable, Equatable {
    var source: DownloadSource
    /// Measured throughput of the winner in bytes/second;
    /// -1 = not measured (override with no prior measurement, or
    /// every probe failed and the default was kept).
    var bytesPerSecond: Double
    /// Per-source measurements (bytes/second, -1 = probe failed).
    /// Empty when an override short-circuited the race.
    var perSource: [DownloadSource: Double]

    static func formatSpeed(_ bytesPerSecond: Double) -> String {
        // Two decimals since Build 4 — the same extra-decimal
        // treatment as the byte counters (humanBytesPrecise), so
        // the speed readout ticks with the same finer grain.
        bytesPerSecond > 0
            ? String(format: "%.2f MB/s", bytesPerSecond / 1_000_000)
            : "—"
    }
}

/// The racer: probe, winner selection, persistence. Winner + speeds
/// live in UserDefaults so the UI can show the last measured winner
/// across relaunches (this app's own defaults domain).
enum SourceRacer {
    static let preferenceKey = "downloadSourcePreference"
    static let winnerKey = "downloadSourceWinner"
    static let winnerSpeedKey = "downloadSourceWinnerSpeed"
    static let probeSpeedHFKey = "downloadProbeSpeedHF"
    static let probeSpeedMirrorKey = "downloadProbeSpeedMirror"

    /// The probe requests this many bytes per source (warm-up +
    /// measured window + slack); the streaming probe cancels as
    /// soon as ProbeMeter says the measurement is complete, so
    /// on a fast link only a fraction of this is transferred.
    static var probeRangeBytes: Int64 {
        ProbeMeter.warmupBytes + ProbeMeter.maxMeasureBytes + 4 * 1024 * 1024
    }
    /// Overall request timeout: the ProbeMeter hard cap plus
    /// slack for the final delegate callbacks.
    static let probeTimeoutSeconds: TimeInterval = ProbeMeter.hardTimeoutSeconds + 15

    // MARK: - Preference + persisted winner

    static func preference() -> DownloadSourcePreference {
        UserDefaults.standard.string(forKey: preferenceKey)
            .flatMap(DownloadSourcePreference.init(rawValue:)) ?? .auto
    }

    static func setPreference(_ preference: DownloadSourcePreference) {
        UserDefaults.standard.set(preference.rawValue, forKey: preferenceKey)
    }

    static func persistedWinner() -> (source: DownloadSource, bytesPerSecond: Double)? {
        guard let raw = UserDefaults.standard.string(forKey: winnerKey),
              let source = DownloadSource(rawValue: raw) else {
            return nil
        }
        return (source, UserDefaults.standard.double(forKey: winnerSpeedKey))
    }

    /// The source new tasks should use: the manual override, else
    /// this process's race winner, else the persisted winner, else
    /// huggingface.co.
    static func activeSource(lastRace: SourceRaceResult?) -> DownloadSource {
        if let forced = preference().forcedSource { return forced }
        if let lastRace { return lastRace.source }
        return persistedWinner()?.source ?? .huggingFace
    }

    /// What the UI shows: the effective source right now, and the
    /// best known measured speed for it (-1 = unmeasured).
    static func displayState(lastRace: SourceRaceResult?) -> (source: DownloadSource, bytesPerSecond: Double) {
        if let forced = preference().forcedSource {
            if let lastRace, lastRace.source == forced {
                return (forced, lastRace.bytesPerSecond)
            }
            if let winner = persistedWinner(), winner.source == forced {
                return (winner.source, winner.bytesPerSecond)
            }
            return (forced, -1)
        }
        if let lastRace {
            return (lastRace.source, lastRace.bytesPerSecond)
        }
        if let winner = persistedWinner() {
            return winner
        }
        return (.huggingFace, -1)
    }

    /// The last race's measured probe speed per source in
    /// bytes/second (-1 = never measured). Honest display only:
    /// these are the probe's numbers, not a bulk-throughput
    /// promise.
    static func probeSpeeds() -> (hf: Double, mirror: Double) {
        let defaults = UserDefaults.standard
        let hf = defaults.object(forKey: probeSpeedHFKey) as? Double ?? -1
        let mirror = defaults.object(forKey: probeSpeedMirrorKey) as? Double ?? -1
        return (hf, mirror)
    }

    // MARK: - Pure decision logic (host-tested)

    /// Winner from measured throughputs: the fastest source wins;
    /// ties and all-failed keep huggingface.co (the first case).
    /// A failed probe measures -1, so an unreachable source is
    /// excluded by measurement, never by assumption.
    static func pickWinner(_ measured: [DownloadSource: Double]) -> DownloadSource {
        var winner: DownloadSource = .huggingFace
        var winnerSpeed = -Double.infinity
        for source in DownloadSource.allCases {
            let speed = measured[source] ?? -1
            if speed > winnerSpeed {
                winner = source
                winnerSpeed = speed
            }
        }
        return winner
    }

    /// Resume data is bound to the URL it was captured from: it may
    /// only resume a task on the SAME source. Nil provenance means
    /// pre-Build 2 data, which only ever came from huggingface.co.
    /// On a source switch the caller discards the stale data and
    /// starts the file fresh from the current source — completed,
    /// hash-verified files are never affected (the hash decides,
    /// not the source).
    static func canUseResume(resumeSourceRaw: String?, current: DownloadSource) -> Bool {
        let origin = resumeSourceRaw.flatMap(DownloadSource.init(rawValue:)) ?? .huggingFace
        return origin == current
    }

    // MARK: - Probing

    /// One source's sustained throughput: stream the start of a
    /// large model file, timestamp cumulative-byte samples, and
    /// let ProbeMeter compute the post-warm-up rate. Returns
    /// bytes/second, or -1 when the source did not deliver a
    /// usable sample (unreachable, error status, warm-up never
    /// crossed). The stream is cancelled the moment the
    /// measurement window is full — the probe never downloads
    /// the whole file.
    static func probe(url: URL) async -> Double {
        var request = URLRequest(url: url)
        request.setValue("bytes=0-\(probeRangeBytes - 1)", forHTTPHeaderField: "Range")
        request.timeoutInterval = probeTimeoutSeconds
        let delegate = ProbeStreamDelegate()
        let session = URLSession(configuration: .default, delegate: delegate, delegateQueue: nil)
        let samples: [ProbeMeter.Sample] = await withCheckedContinuation { continuation in
            delegate.begin(session: session, request: request, continuation: continuation)
        }
        session.invalidateAndCancel()
        guard delegate.statusOK else { return -1 }
        return ProbeMeter.sustainedSpeed(samples: samples)
    }

    /// Race both sources against `sample` (a catalogue file with a
    /// URL) and persist the winner + measured speeds. With a manual
    /// override there is nothing to race: the pinned source wins
    /// and any earlier measurement of it is carried as the
    /// displayed speed.
    static func race(sample: ModelFileSpec) async -> SourceRaceResult {
        if let forced = preference().forcedSource {
            let carried = persistedWinner()?.source == forced
                ? persistedWinner()?.bytesPerSecond ?? -1 : -1
            return SourceRaceResult(source: forced, bytesPerSecond: carried, perSource: [:])
        }
        var measured: [DownloadSource: Double] = [:]
        for source in DownloadSource.allCases {
            if let url = source.url(for: sample) {
                measured[source] = await probe(url: url)
            } else {
                measured[source] = -1
            }
        }
        let winner = pickWinner(measured)
        let result = SourceRaceResult(
            source: winner,
            bytesPerSecond: measured[winner] ?? -1,
            perSource: measured)
        UserDefaults.standard.set(winner.rawValue, forKey: winnerKey)
        UserDefaults.standard.set(result.bytesPerSecond, forKey: winnerSpeedKey)
        // Persist BOTH sources' measured probe speeds so the UI
        // can show them side by side, not just the winner's.
        for (source, speed) in measured where speed > 0 {
            UserDefaults.standard.set(speed, forKey: probeSpeedKey(for: source))
        }
        return result
    }

    static func probeSpeedKey(for source: DownloadSource) -> String {
        source == .huggingFace ? probeSpeedHFKey : probeSpeedMirrorKey
    }
}

/// Streaming probe plumbing: counts bytes with timestamps as
/// they arrive (never buffers the sample in memory), cancels
/// the task as soon as ProbeMeter's window is full, and hands
/// the samples back exactly once.
final class ProbeStreamDelegate: NSObject, URLSessionDataDelegate, @unchecked Sendable {
    private let lock = NSLock()
    private var samples: [ProbeMeter.Sample] = []
    private var received: Int64 = 0
    private var statusOKFlag = false
    private var continuation: CheckedContinuation<[ProbeMeter.Sample], Never>?
    private var resumed = false
    private var task: URLSessionDataTask?

    var statusOK: Bool { lock.withLock { statusOKFlag } }

    func begin(session: URLSession, request: URLRequest,
               continuation: CheckedContinuation<[ProbeMeter.Sample], Never>) {
        let task = session.dataTask(with: request)
        lock.withLock {
            self.continuation = continuation
            self.task = task
        }
        task.resume()
        // Hard stop: if the stream somehow outlives ProbeMeter's
        // own caps, cancel it — didComplete then resumes with
        // whatever samples exist.
        DispatchQueue.global().asyncAfter(deadline: .now() + ProbeMeter.hardTimeoutSeconds + 2) { [weak self] in
            guard let self, !self.isResumed else { return }
            self.lock.withLock { self.task }?.cancel()
        }
    }

    private var isResumed: Bool { lock.withLock { resumed } }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask,
                    didReceive response: URLResponse,
                    completionHandler: @escaping (URLSession.ResponseDisposition) -> Void) {
        if let http = response as? HTTPURLResponse, (200...299).contains(http.statusCode) {
            lock.withLock { statusOKFlag = true }
            completionHandler(.allow)
        } else {
            completionHandler(.cancel)
        }
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
        let snapshot: [ProbeMeter.Sample] = lock.withLock {
            received += Int64(data.count)
            samples.append(ProbeMeter.Sample(bytes: received, at: Date()))
            return samples
        }
        if ProbeMeter.shouldStop(samples: snapshot, now: Date()) {
            dataTask.cancel()
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        let (cont, result): (CheckedContinuation<[ProbeMeter.Sample], Never>?, [ProbeMeter.Sample]) =
            lock.withLock {
                if resumed { return (nil, []) }
                resumed = true
                return (continuation, samples)
            }
        cont?.resume(returning: result)
    }
}
