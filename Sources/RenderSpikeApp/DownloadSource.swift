import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif

/// Download sources for the same Hugging Face file, and the racing
/// that picks between them — the SongSpike Build 10 pattern
/// (shipped, VALID), itself ported from PersonaSpike: on André's
/// network huggingface.co can be very slow, while hf-mirror.com
/// mirrors HF paths 1:1. In Auto mode the app races both with a
/// real ~8 MB sample download on this device's current network and
/// downloads from the measurably faster one; the UI shows the
/// winner and the measured speeds, with a manual Auto / HF /
/// Mirror override.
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
        bytesPerSecond > 0
            ? String(format: "%.1f MB/s", bytesPerSecond / 1_000_000)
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

    /// The probe downloads at most this many bytes per source
    /// (a ranged request for the first 8 MB of a large model
    /// file), time-boxed by the request timeout — short, and it
    /// never delays a run by more than the probes themselves.
    static let probeRangeBytes = 8_388_608
    static let probeTimeoutSeconds: TimeInterval = 20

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

    /// One source's real throughput: a ranged sample download of
    /// the first `probeRangeBytes` of a large model file, timed.
    /// Returns bytes/second, or -1 when the source did not deliver
    /// a usable sample (unreachable, error status, too few bytes).
    static func probe(url: URL) async -> Double {
        var request = URLRequest(url: url)
        request.setValue("bytes=0-\(probeRangeBytes - 1)", forHTTPHeaderField: "Range")
        request.timeoutInterval = probeTimeoutSeconds
        let start = Date()
        let outcome: (data: Data, response: URLResponse)? =
            await withCheckedContinuation { continuation in
                URLSession.shared.dataTask(with: request) { data, response, _ in
                    if let data, let response {
                        continuation.resume(returning: (data, response))
                    } else {
                        continuation.resume(returning: nil)
                    }
                }.resume()
            }
        guard let outcome,
              let http = outcome.response as? HTTPURLResponse,
              (200...299).contains(http.statusCode),
              outcome.data.count > 100_000 else {
            return -1
        }
        let seconds = max(0.05, Date().timeIntervalSince(start))
        return Double(outcome.data.count) / seconds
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
