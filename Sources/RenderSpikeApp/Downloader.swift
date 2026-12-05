import Foundation
import CryptoKit
#if canImport(UIKit)
import UIKit
#endif

/// Background, resumable, hash-verified downloads — the PersonaSpike
/// downloader pattern (Build-12 fixes included), scoped to
/// RenderSpike's single-source per-file catalogue:
///
/// - Background URLSession: transfers continue while the app is
///   closed and are adopted again on relaunch (tasks carry their
///   file name in taskDescription so a cold relaunch can map them).
/// - Foreground fast mode (Build 3): while the app is active,
///   transfers run on a full-priority foreground session (the
///   background session's discretionary throttling measured
///   0.4 MB/s on André's iPad — the Draw Things lesson). Moving
///   between foreground and background hands the active transfer
///   over: single-stream via its resume blob, segmented via its
///   persisted segment offsets.
/// - Parallel segments (Build 3): files over 256 MB are fetched
///   as concurrent Range chunks into per-segment part files and
///   assembled before verification — see SegmentedDownload.swift
///   for the (host-tested) maths and the correctness rules.
/// - The queue is persisted (Models/download-state.json) and
///   re-enqueued on launch; resume blobs are persisted per file and
///   cleared whenever a failure produces none.
/// - A 6-hour resource timeout bounds a single transfer (the only
///   stall guard that works while the app is suspended — the system
///   owns the task then; Build 1's 1 h cap killed healthy 7 GB
///   transfers on slow links), plus a no-progress watchdog while
///   the app is active that reads the task's OWN byte counter
///   (delegate callbacks are coalesced by the system, so callback
///   silence is not stall evidence) and cancels WITH resume data
///   after 300 s of zero byte movement, failing openly.
/// - Fastest-source racing (SongSpike Build 10 pattern): in Auto
///   mode the first download of a process races huggingface.co
///   against hf-mirror.com with a real ~8 MB sample and downloads
///   from the winner; the winner + measured speeds show in the
///   UI, with a manual Auto / HF / Mirror override. Resume data
///   is bound to the source it was captured from.
/// - Completed transfers land as Models/<name>.verifying and are
///   verified from there: header parse (safetensors JSON header /
///   GGUF magic) + streaming SHA-256 through one reusable 1 MiB
///   buffer (constant memory). Only a verified file is moved into
///   place and gets its `.sha256` marker — size alone never counts.
/// - A file that fails validation is deleted (only that file) and
///   the failure message names it, so the UI can offer a repair
///   re-download of exactly that file.
final class Downloader: NSObject, URLSessionDownloadDelegate, @unchecked Sendable {
    static let shared = Downloader()
    static let sessionIdentifier = "com.andrepato.renderspike.downloads"

    /// Which session family currently serves transfers. The
    /// Models tab shows this as "Fast mode — app open" vs
    /// "Background mode" (André's standing visibility rule).
    enum TransferRegime: String, Sendable {
        case foreground, background
    }

    enum Status: Equatable, Sendable {
        case queued, downloading, importing, verifying, paused, complete
        case failed(String)
    }

    struct State: Equatable, Sendable {
        var fileName: String
        var bytesWritten: Int64 = 0
        var totalBytes: Int64 = -1
        var startedAt: Date = Date()
        var status: Status = .queued
        /// Host the active/last transfer is served from
        /// ("huggingface.co" / "hf-mirror.com"), for the UI.
        var sourceLabel: String?
        /// Smoothed live throughput of the active transfer
        /// (bytes/second, 0 = not measured yet), for speed + ETA.
        var bytesPerSecond: Double = 0
        var verifiedBytes: Int64 = 0
        var verifyStartedAt: Date?
        var fraction: Double {
            totalBytes > 0 ? min(1.0, Double(bytesWritten) / Double(totalBytes)) : 0
        }
        var verifyFraction: Double {
            totalBytes > 0 ? min(1.0, Double(verifiedBytes) / Double(totalBytes)) : 0
        }
        var elapsed: TimeInterval { Date().timeIntervalSince(startedAt) }
        var verifyElapsed: TimeInterval { verifyStartedAt.map { Date().timeIntervalSince($0) } ?? 0 }
    }

    var onStateChange: (@Sendable (State) -> Void)?
    var onRegimeChange: (@Sendable (TransferRegime) -> Void)?

    private let lock = NSLock()
    private var states: [String: State] = [:]
    private var taskToFile: [Int: String] = [:]
    private var queue: [ModelFileSpec] = []
    private var activeFile: String?
    private var activeTask: URLSessionDownloadTask?
    /// Build 3: the foreground (fast-mode) session, the current
    /// regime, and which regime's session the active transfer
    /// was created on (a mismatch triggers a handover).
    private var foregroundSession: URLSession!
    private var regime: TransferRegime = .foreground
    private var activeSessionKind: TransferRegime?
    /// Name of a single-stream file mid-handover, so its
    /// cancellation callback is not mistaken for a failure.
    private var singleHandoverName: String?
    /// The active segmented transfer, if the active file is
    /// being fetched in parallel Range chunks.
    private var segmentContext: SegmentContext?
    private let segmentQueue = DispatchQueue(label: "renderspike.segments", qos: .userInitiated)
    /// Watchdog ground truth: the active task's own byte counter
    /// at the last tick, and when it last moved.
    private var lastReceived: [String: Int64] = [:]
    private var lastMovementAt: [String: Date] = [:]
    /// Source each file's live/last task was created from (resume
    /// data provenance) and the fastest-source race state.
    private var fileSource: [String: DownloadSource] = [:]
    private var raceInFlight = false
    private var lastRace: SourceRaceResult?
    /// Live-throughput sampler for the progress callback.
    private var speedSamples: [String: (bytes: Int64, at: Date, speed: Double)] = [:]
    /// Files-import copies run here, never on the caller's thread.
    private let importQueue = DispatchQueue(label: "renderspike.import", qos: .userInitiated)
    private var importJobs: [String: ImportJob] = [:]
    private var persistedQueueNames: [String] = []
    private var backgroundCompletionHandler: (() -> Void)?
    private var session: URLSession!

    private let verifyQueue = DispatchQueue(label: "renderspike.verify", qos: .userInitiated)
    private var verifySessions: [String: VerifySession] = [:]
    private var verifyingFile: String?

    private var lastNotifyAt: [String: Date] = [:]
    private var lastNotifyBytes: [String: Int64] = [:]
    private var lastNotifyStatus: [String: Status] = [:]
    private let persistQueue = DispatchQueue(label: "renderspike.persist")
    private var persistDirty = false
    private var persistScheduled = false
    private var watchdogTimer: DispatchSourceTimer?

    // MARK: - Persistence

    private struct PersistedState: Codable {
        var queueNames: [String]
        var bytesWritten: [String: Int64]
        var totalBytes: [String: Int64]
    }

    private var stateFileURL: URL { ModelCatalog.modelsDir.appendingPathComponent("download-state.json") }
    private func resumeURL(for name: String) -> URL {
        let dir = ModelCatalog.modelsDir.appendingPathComponent("resume", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir.appendingPathComponent(name + ".resume")
    }

    /// Sidecar recording which source a resume blob was captured
    /// from — resume data is only valid for that source.
    private func resumeSourceURL(for name: String) -> URL {
        resumeURL(for: name).appendingPathExtension("source")
    }

    private func storeResume(_ data: Data, for name: String) {
        try? data.write(to: resumeURL(for: name), options: [.atomic])
        let source = lock.withLock { fileSource[name] } ?? .huggingFace
        try? (source.rawValue + "\n").write(to: resumeSourceURL(for: name), atomically: true, encoding: .utf8)
    }

    private func clearResume(for name: String) {
        try? FileManager.default.removeItem(at: resumeURL(for: name))
        try? FileManager.default.removeItem(at: resumeSourceURL(for: name))
    }

    /// The fastest-source race result of this process (UI display).
    func lastRaceSnapshot() -> SourceRaceResult? { lock.withLock { lastRace } }

    private func loadPersisted() {
        guard let data = try? Data(contentsOf: stateFileURL),
              let decoded = try? JSONDecoder().decode(PersistedState.self, from: data) else { return }
        persistedQueueNames = decoded.queueNames
        for name in decoded.queueNames {
            guard let spec = ModelCatalog.file(named: name) else { continue }
            if ModelCatalog.status(of: spec) == .verified { continue }
            var state = State(fileName: name, totalBytes: spec.size)
            state.bytesWritten = decoded.bytesWritten[name] ?? 0
            // A segmented file's truth is its landed segment
            // offsets, not the (possibly in-flight-inflated)
            // persisted byte count.
            if let segState = loadSegmentState(for: name), segState.totalBytes == spec.size {
                state.bytesWritten = segState.totalReceived
            }
            if decoded.totalBytes[name] != nil { state.totalBytes = decoded.totalBytes[name]! }
            state.status = .queued
            states[name] = state
            if !queue.contains(where: { $0.fileName == name }) { queue.append(spec) }
        }
    }

    private func schedulePersist() {
        persistQueue.async { [weak self] in
            guard let self else { return }
            let shouldRun: Bool = self.lock.withLock {
                if self.persistScheduled { self.persistDirty = true; return false }
                self.persistScheduled = true
                return true
            }
            guard shouldRun else { return }
            // Small coalescing delay so progress bursts write once.
            Thread.sleep(forTimeInterval: 0.4)
            self.lock.withLock { self.persistScheduled = false }
            self.writePersisted()
            let again: Bool = self.lock.withLock {
                let dirty = self.persistDirty
                self.persistDirty = false
                return dirty
            }
            if again { self.schedulePersist() }
        }
    }

    private func writePersisted() {
        let snapshot: PersistedState = lock.withLock {
            PersistedState(
                queueNames: persistedQueueNames,
                bytesWritten: states.mapValues(\.bytesWritten),
                totalBytes: states.mapValues(\.totalBytes))
        }
        if let data = try? JSONEncoder().encode(snapshot) {
            try? data.write(to: stateFileURL, options: [.atomic])
        }
    }

    // MARK: - Init / session adoption

    override init() {
        super.init()
        #if os(iOS)
        let config = URLSessionConfiguration.background(withIdentifier: Self.sessionIdentifier)
        #else
        let config = URLSessionConfiguration.default
        #endif
        config.isDiscretionary = false
        config.sessionSendsLaunchEvents = true
        // SiteSpike lesson: the default (false) lets the system park
        // tasks indefinitely on constrained networks.
        config.allowsConstrainedNetworkAccess = true
        // Wait for connectivity instead of erroring a task when the
        // network drops mid-transfer.
        config.waitsForConnectivity = true
        // 8: a segmented file keeps up to 8 chunk tasks in flight
        // against one host (Build 3).
        config.httpMaximumConnectionsPerHost = 8
        // The suspended-app stall guard. Build 1's 1 h cap killed
        // healthy transfers of the 7 GB-class files in this
        // catalogue on slow links (a 7.1 GB file needs >1 h below
        // ~2 MB/s); 6 h bounds a single transfer while the
        // active-app watchdog + user cancel remain the stall
        // guards.
        config.timeoutIntervalForResource = 21600
        session = URLSession(configuration: config, delegate: self, delegateQueue: nil)
        // Foreground fast-mode session (Build 3): a default
        // configuration is NOT discretionary — while the app is
        // active its tasks get full network priority instead of
        // the background daemon's throttled scheduling.
        let fgConfig = URLSessionConfiguration.default
        fgConfig.isDiscretionary = false
        fgConfig.allowsConstrainedNetworkAccess = true
        fgConfig.waitsForConnectivity = true
        fgConfig.httpMaximumConnectionsPerHost = 8
        fgConfig.timeoutIntervalForResource = 21600
        foregroundSession = URLSession(configuration: fgConfig, delegate: self, delegateQueue: nil)
        #if canImport(UIKit)
        // Relaunched by the background daemon to deliver events:
        // the app is in the background, so transfers belong on
        // the background session until the user brings it forward.
        regime = UIApplication.shared.applicationState == .active ? .foreground : .background
        NotificationCenter.default.addObserver(
            self, selector: #selector(appDidBecomeActive),
            name: UIApplication.didBecomeActiveNotification, object: nil)
        NotificationCenter.default.addObserver(
            self, selector: #selector(appDidEnterBackground),
            name: UIApplication.didEnterBackgroundNotification, object: nil)
        #endif
        loadPersisted()
        cleanOrphanedTempFiles()
        // Re-adopt tasks the system kept running while we were gone.
        session.getAllTasks { [weak self] tasks in
            guard let self else { return }
            self.adoptBackgroundTasks(tasks)
            // Adopted tasks live on the background session; if the
            // app actually launched in the foreground, hand the
            // active transfer over to the fast session.
            let mismatch: Bool = self.lock.withLock {
                self.activeFile != nil && self.activeSessionKind != nil
                    && self.activeSessionKind != self.regime
            }
            if mismatch { self.handoverIfNeeded() }
            self.pumpQueue()
        }
        // A staged .verifying file found at launch is verified, not
        // re-downloaded.
        verifyStagedFiles()
    }

    private func cleanOrphanedTempFiles() {
        // URLSession owns its temp files; nothing app-side to clean
        // beyond stale resume blobs for files that are now verified.
        for entry in ModelCatalog.entries {
            for spec in entry.files where ModelCatalog.status(of: spec) == .verified {
                clearResume(for: spec.fileName)
            }
        }
    }

    private func verifyStagedFiles() {
        for entry in ModelCatalog.entries {
            for spec in entry.files {
                let staging = ModelCatalog.stagingURL(forFile: spec.fileName)
                if FileManager.default.fileExists(atPath: staging.path),
                   ModelCatalog.status(of: spec) != .verified {
                    beginVerify(spec: spec)
                }
            }
        }
    }

    /// Re-adopt tasks the background session kept running while
    /// the app was gone. Single-stream tasks reattach as before;
    /// segment chunk tasks (taskDescription "<file>#seg<i>")
    /// rebuild their SegmentContext from the persisted segment
    /// state and reattach to their segments — the chunk in flight
    /// keeps its range, its landed offset is the part file's.
    private func adoptBackgroundTasks(_ tasks: [URLSessionTask]) {
        var adoptedAny = false
        for task in tasks {
            guard let raw = task.taskDescription ?? lock.withLock({ taskToFile[task.taskIdentifier] }) else { continue }
            let name = raw.components(separatedBy: "#seg").first ?? raw
            guard let spec = ModelCatalog.file(named: name) else { continue }
            let downloadTask = task as? URLSessionDownloadTask
            // Segment chunk task?
            if raw.contains("#seg"), let downloadTask,
               let segIndex = Int(raw.components(separatedBy: "#seg").last ?? ""),
               let segState = loadSegmentState(for: name), segState.totalBytes == spec.size,
               segState.segments.indices.contains(segIndex) {
                let bound = DownloadSource(rawValue: segState.sourceRaw)
                    ?? DownloadSource.source(for: downloadTask.currentRequest?.url) ?? .huggingFace
                lock.lock()
                if states[name] == nil { states[name] = State(fileName: name, totalBytes: spec.size) }
                states[name]?.status = .downloading
                states[name]?.sourceLabel = bound.label
                states[name]?.bytesWritten = segState.totalReceived + downloadTask.countOfBytesReceived
                let ctx: SegmentContext
                if let existing = segmentContext, existing.spec.fileName == name {
                    ctx = existing
                } else {
                    ctx = SegmentContext(spec: spec, source: bound, state: segState)
                    segmentContext = ctx
                }
                ctx.sessionKind = .background
                ctx.taskSegments[downloadTask.taskIdentifier] = segIndex
                ctx.taskObjects[downloadTask.taskIdentifier] = downloadTask
                ctx.liveBytes[downloadTask.taskIdentifier] = downloadTask.countOfBytesReceived
                let seg = segState.segments[segIndex]
                let chunkStart = seg.start + seg.received
                let expected = downloadTask.countOfBytesExpectedToReceive
                ctx.chunkRanges[downloadTask.taskIdentifier] =
                    (chunkStart, expected > 0 ? chunkStart + expected - 1 : seg.end)
                taskToFile[downloadTask.taskIdentifier] = name
                activeFile = name
                activeSessionKind = .background
                fileSource[name] = bound
                lastReceived[name] = segState.totalReceived
                lastMovementAt[name] = Date()
                lock.unlock()
                adoptedAny = true
                continue
            }
            // Single-stream task (Build 1/2 behaviour).
            lock.lock()
            taskToFile[task.taskIdentifier] = name
            if states[name] == nil {
                states[name] = State(fileName: name, totalBytes: spec.size)
            }
            states[name]?.status = .downloading
            if let downloadTask {
                activeFile = name
                activeTask = downloadTask
                activeSessionKind = .background
                let source = DownloadSource.source(for: downloadTask.currentRequest?.url) ?? .huggingFace
                fileSource[name] = source
                states[name]?.sourceLabel = source.label
                lastReceived[name] = downloadTask.countOfBytesReceived
                lastMovementAt[name] = Date()
                adoptedAny = true
            }
            lock.unlock()
        }
        if adoptedAny { startWatchdog() }
    }

    // MARK: - Segment state persistence

    private func persistSegmentState(_ state: SegmentedFileState) {
        if let data = try? JSONEncoder().encode(state) {
            try? data.write(to: ModelCatalog.segmentStateURL(forFile: state.fileName), options: [.atomic])
        }
    }

    /// Load + reconcile the persisted segment state against the
    /// part files on disk: offsets clamp to what actually
    /// landed, and an over-long part (crash between append and
    /// persist) is truncated back to the reconciled offset —
    /// the persisted offset is the only truth a resume trusts.
    private func loadSegmentState(for name: String) -> SegmentedFileState? {
        guard let data = try? Data(contentsOf: ModelCatalog.segmentStateURL(forFile: name)),
              let state = try? JSONDecoder().decode(SegmentedFileState.self, from: data) else { return nil }
        var sizes: [Int: Int64] = [:]
        for seg in state.segments {
            let attrs = try? FileManager.default.attributesOfItem(
                atPath: ModelCatalog.partURL(forFile: name, segment: seg.index).path)
            sizes[seg.index] = (attrs?[.size] as? NSNumber)?.int64Value ?? 0
        }
        let reconciled = SegmentPlanner.reconcile(state: state, partSizes: sizes)
        for seg in reconciled.segments where (sizes[seg.index] ?? 0) > seg.received {
            let url = ModelCatalog.partURL(forFile: name, segment: seg.index)
            if let handle = try? FileHandle(forWritingTo: url) {
                try? handle.truncate(atOffset: UInt64(seg.received))
                try? handle.close()
            }
        }
        return reconciled
    }

    private func clearSegmentState(for name: String) {
        try? FileManager.default.removeItem(at: ModelCatalog.segmentStateURL(forFile: name))
        try? FileManager.default.removeItem(at: ModelCatalog.partsDir(forFile: name))
    }

    // MARK: - Regime + handover (Build 3)

    #if canImport(UIKit)
    @objc private func appDidBecomeActive() { setRegime(.foreground) }
    @objc private func appDidEnterBackground() { setRegime(.background) }
    #endif

    private func setRegime(_ newRegime: TransferRegime) {
        let changed: Bool = lock.withLock {
            if regime == newRegime { return false }
            regime = newRegime
            return true
        }
        guard changed else { return }
        onRegimeChange?(newRegime)
        handoverIfNeeded()
    }

    /// Move the active transfer to the session matching the
    /// current regime. Segmented: cancel the chunk tasks and
    /// relaunch them on the other session from the persisted
    /// offsets (landed bytes are never lost; at most the chunk
    /// in flight is re-fetched). Single-stream: cancel WITH
    /// resume data and recreate the task from the blob on the
    /// other session.
    private func handoverIfNeeded() {
        let current = currentRegime
        if let ctx = lock.withLock({ segmentContext }),
           let kind = lock.withLock({ activeSessionKind }), kind != current {
            ctx.handingOver = true
            let tasks = Array(ctx.taskObjects.values)
            tasks.forEach { $0.cancel() }
            lock.withLock {
                ctx.taskSegments.removeAll()
                ctx.taskObjects.removeAll()
                ctx.chunkRanges.removeAll()
                ctx.liveBytes.removeAll()
                ctx.handingOver = false
                activeSessionKind = current
            }
            launchSegmentChunks(ctx)
            return
        }
        let single: (name: String, task: URLSessionDownloadTask)? = lock.withLock {
            guard let name = activeFile, let task = activeTask,
                  let kind = activeSessionKind, kind != current else { return nil }
            singleHandoverName = name
            return (name, task)
        }
        guard let single else { return }
        single.task.cancel(byProducingResumeData: { [weak self] resumeData in
            guard let self else { return }
            if let resumeData { self.storeResume(resumeData, for: single.name) }
            self.lock.withLock { if self.singleHandoverName == single.name { self.singleHandoverName = nil } }
            guard let spec = ModelCatalog.file(named: single.name) else { return }
            let stillActive: Bool = self.lock.withLock {
                self.activeFile == single.name && self.segmentContext == nil
                    && self.states[single.name]?.status == .downloading
            }
            guard stillActive else { return }
            let source = self.lock.withLock { self.fileSource[single.name] } ?? .huggingFace
            let blob = resumeData ?? (try? Data(contentsOf: self.resumeURL(for: single.name)))
            let task: URLSessionDownloadTask
            if let blob {
                task = self.currentTransferSession().downloadTask(withResumeData: blob)
            } else if let url = source.url(for: spec) {
                task = self.currentTransferSession().downloadTask(with: url)
            } else { return }
            task.taskDescription = single.name
            task.countOfBytesClientExpectsToReceive = spec.size > 0 ? spec.size : 2_000_000_000
            self.lock.withLock {
                self.activeTask = task
                self.activeSessionKind = self.regime
                self.taskToFile[task.taskIdentifier] = single.name
                self.lastReceived[single.name] = task.countOfBytesReceived
                self.lastMovementAt[single.name] = Date()
            }
            task.resume()
        })
    }

    // MARK: - Public API

    /// The current transfer regime (UI indicator).
    var currentRegime: TransferRegime { lock.withLock { regime } }

    /// The session new tasks are created on in the current
    /// regime: full-priority foreground session while the app is
    /// active, the background session otherwise.
    private func currentTransferSession() -> URLSession {
        lock.withLock { regime } == .foreground ? foregroundSession : session
    }

    func state(for name: String) -> State? { lock.withLock { states[name] } }
    func allStates() -> [State] { lock.withLock { states.values.sorted { $0.fileName < $1.fileName } } }

    /// Queue every not-yet-verified file of an entry for download.
    /// Files without a URL are skipped (Files-import only) — the UI
    /// checks that before calling.
    func enqueue(entry: ModelEntry) {
        lock.lock()
        for spec in entry.files {
            guard spec.url != nil else { continue }
            if ModelCatalog.status(of: spec) == .verified { continue }
            if states[spec.fileName]?.status == .downloading || states[spec.fileName]?.status == .verifying { continue }
            if FileManager.default.fileExists(atPath: ModelCatalog.stagingURL(forFile: spec.fileName).path) {
                lock.unlock()
                beginVerify(spec: spec)
                lock.lock()
                continue
            }
            if states[spec.fileName] == nil {
                states[spec.fileName] = State(fileName: spec.fileName, totalBytes: spec.size)
            }
            states[spec.fileName]?.status = .queued
            if !queue.contains(where: { $0.fileName == spec.fileName }) { queue.append(spec) }
            if !persistedQueueNames.contains(spec.fileName) { persistedQueueNames.append(spec.fileName) }
        }
        lock.unlock()
        schedulePersist()
        pumpQueue()
    }

    /// Cancel the active download of one file (keeps resume data),
    /// or an in-flight Files import of it.
    func cancel(fileName: String) {
        if let job = lock.withLock({ importJobs[fileName] }) {
            job.cancel()
            return
        }
        // Segmented transfer: cancel the chunk tasks; the part
        // files + persisted offsets stay, so a retry resumes
        // every segment exactly where it landed.
        if let ctx = lock.withLock({ segmentContext }), ctx.spec.fileName == fileName {
            ctx.userCancelled = true
            let tasks = Array(ctx.taskObjects.values)
            tasks.forEach { $0.cancel() }
            lock.withLock {
                if segmentContext === ctx { segmentContext = nil }
                states[fileName]?.status = .paused
                states[fileName]?.bytesWritten = ctx.state.totalReceived
                if activeFile == fileName { activeFile = nil; activeTask = nil; activeSessionKind = nil }
            }
            schedulePersist()
            notify(fileName, force: true)
            pumpQueue()
            return
        }
        let task: URLSessionDownloadTask? = lock.withLock {
            activeFile == fileName ? activeTask : nil
        }
        guard let task else {
            lock.withLock {
                queue.removeAll { $0.fileName == fileName }
                persistedQueueNames.removeAll { $0 == fileName }
                if states[fileName]?.status == .queued { states[fileName]?.status = .paused }
            }
            schedulePersist()
            notify(fileName, force: true)
            return
        }
        task.cancel(byProducingResumeData: { [weak self] resumeData in
            guard let self else { return }
            if let resumeData {
                self.storeResume(resumeData, for: fileName)
            }
            self.lock.withLock {
                self.states[fileName]?.status = .paused
                self.activeFile = nil
                self.activeTask = nil
            }
            self.schedulePersist()
            self.notify(fileName, force: true)
            self.pumpQueue()
        })
    }

    /// Verify a file the user imported through the document picker:
    /// copy it to the staging name and run the same header + hash
    /// pipeline as a download, so an import can never smuggle in a
    /// corrupt file.
    ///
    /// Build 2 fix — Build 1 ran the whole copy SYNCHRONOUSLY on
    /// the caller's (main) thread via FileManager.copyItem: a
    /// ~6.94 GB LUSTIFY import froze the UI for the entire copy
    /// with no progress and no way out, so the import never
    /// completed. The copy now runs on the import queue as a
    /// chunked stream with progress, holds the security-scoped
    /// access for its whole duration, is preceded by a storage
    /// preflight with an exact shortfall, and every failure names
    /// the step that failed.
    func verifyAndInstall(imported url: URL, spec: ModelFileSpec) {
        let name = spec.fileName
        let job = ImportJob()
        lock.withLock {
            importJobs[name] = job
            states[name] = State(fileName: name, totalBytes: spec.size, status: .importing)
        }
        notify(name, force: true)
        importQueue.async { [weak self] in
            self?.runImport(url: url, spec: spec, job: job)
        }
    }

    private func runImport(url: URL, spec: ModelFileSpec, job: ImportJob) {
        let name = spec.fileName
        let staging = ModelCatalog.stagingURL(forFile: name)
        defer { lock.withLock { importJobs.removeValue(forKey: name) } }
        let pickedName = url.lastPathComponent
        // Security-scoped access is held for the WHOLE import —
        // it must span the async copy, not just this call.
        let accessible = url.startAccessingSecurityScopedResource()
        defer { if accessible { url.stopAccessingSecurityScopedResource() } }
        // Size first: it proves the picked file can be stat'ed
        // under the scope before a long copy starts, and it feeds
        // the storage preflight + the progress total.
        let size = (try? url.resourceValues(forKeys: [.fileSizeKey]))?.fileSize.map(Int64.init) ?? -1
        if size > 0 {
            lock.withLock { states[name]?.totalBytes = size }
            notify(name)
            let free = ModelCatalog.freeDiskBytes()
            if let deficit = ModelCatalog.shortfall(needed: size, free: free) {
                failImport(name, "Not enough storage to import \(pickedName): the file is \(ModelCatalog.humanBytes(size)) and the app keeps a \(ModelCatalog.humanBytes(ModelCatalog.workingMarginBytes)) safety margin, but only \(ModelCatalog.humanBytes(free)) is free — free up at least \(ModelCatalog.humanBytes(deficit)) more, then import again.")
                return
            }
        }
        do {
            _ = try ModelCatalog.streamCopy(from: url, to: staging) { [weak self] bytes in
                if job.isCancelled { return false }
                guard let self else { return false }
                self.lock.withLock { self.states[name]?.bytesWritten = bytes }
                self.notify(name)
                return true
            }
        } catch let failure as StreamCopyFailure {
            try? FileManager.default.removeItem(at: staging)
            failImport(name, Self.plainImportError(pickedName: pickedName, failure: failure))
            return
        } catch {
            try? FileManager.default.removeItem(at: staging)
            failImport(name, "Import of \(pickedName) failed: \(error.localizedDescription)")
            return
        }
        if job.isCancelled {
            try? FileManager.default.removeItem(at: staging)
            failImport(name, "Import of \(pickedName) was cancelled — nothing was installed.")
            return
        }
        beginVerify(spec: spec)
    }

    /// Plain-language import failure naming the step that failed.
    static func plainImportError(pickedName: String, failure: StreamCopyFailure) -> String {
        switch failure.step {
        case .cancelled:
            return "Import of \(pickedName) was cancelled — nothing was installed."
        case .openSource:
            return "Could not open \(pickedName) in Files. If it is an iCloud Drive file, download it onto this iPad first, then import again."
        case .createDestination:
            return "Could not create a staging file for \(pickedName) in the app's storage."
        case .read:
            return "Reading \(pickedName) failed after \(ModelCatalog.humanBytes(failure.bytesWritten)) — the source file may be damaged, or it was moved or deleted during the import."
        case .write:
            return "Writing \(pickedName) into the app's storage failed after \(ModelCatalog.humanBytes(failure.bytesWritten)) — check the free storage, then import again."
        }
    }

    private func failImport(_ name: String, _ message: String) {
        lock.withLock { states[name]?.status = .failed(message) }
        schedulePersist()
        notify(name, force: true)
        RunLog.shared.append(kind: "model-import-failed", summary: message)
    }

    /// Install an imported LoRA (header check only — LoRAs have no
    /// catalogue hash) into Models/loras. Asynchronous like the
    /// checkpoint import (Build 1 copied synchronously on the
    /// caller's thread); the completion is delivered on the main
    /// queue for the UI.
    func installLoRA(imported url: URL, completion: @escaping @Sendable (Result<String, NSError>) -> Void) {
        let job = ImportJob()
        importQueue.async {
            let pickedName = url.lastPathComponent
            let dest = ModelCatalog.lorasDir.appendingPathComponent(pickedName)
            let temp = ModelCatalog.lorasDir.appendingPathComponent(pickedName + ".importing")
            let accessible = url.startAccessingSecurityScopedResource()
            defer { if accessible { url.stopAccessingSecurityScopedResource() } }
            func finish(_ result: Result<String, NSError>) {
                DispatchQueue.main.async { completion(result) }
            }
            do {
                _ = try ModelCatalog.streamCopy(from: url, to: temp) { _ in !job.isCancelled }
            } catch let failure as StreamCopyFailure {
                try? FileManager.default.removeItem(at: temp)
                finish(.failure(NSError(domain: "Downloader", code: 3,
                                        userInfo: [NSLocalizedDescriptionKey: Self.plainImportError(pickedName: pickedName, failure: failure)])))
                return
            } catch {
                try? FileManager.default.removeItem(at: temp)
                finish(.failure(error as NSError))
                return
            }
            if let problem = ModelCatalog.headerProblem(at: temp) {
                try? FileManager.default.removeItem(at: temp)
                finish(.failure(NSError(domain: "Downloader", code: 2,
                                        userInfo: [NSLocalizedDescriptionKey: "\(pickedName) is not a valid LoRA file (\(problem))."])))
                return
            }
            do {
                try? FileManager.default.removeItem(at: dest)
                try FileManager.default.moveItem(at: temp, to: dest)
            } catch {
                try? FileManager.default.removeItem(at: temp)
                finish(.failure(error as NSError))
                return
            }
            finish(.success(dest.lastPathComponent))
        }
    }

    func setBackgroundCompletionHandler(_ handler: @escaping () -> Void) {
        lock.withLock { backgroundCompletionHandler = handler }
    }

    /// Re-verify a file that is on disk in its final place but has
    /// no valid marker (e.g. copied in by hand): move it to the
    /// staging name and run the normal verify pipeline.
    func verifyInstalledFile(spec: ModelFileSpec) {
        let final = ModelCatalog.url(forFile: spec.fileName)
        let staging = ModelCatalog.stagingURL(forFile: spec.fileName)
        guard FileManager.default.fileExists(atPath: final.path) else { return }
        try? FileManager.default.removeItem(at: staging)
        do {
            try FileManager.default.moveItem(at: final, to: staging)
        } catch {
            return
        }
        beginVerify(spec: spec)
    }

    /// Delete a model file and all of its bookkeeping (final,
    /// staging, marker, resume blob, state).
    func removeFile(spec: ModelFileSpec) {
        if let job = lock.withLock({ importJobs[spec.fileName] }) { job.cancel() }
        if lock.withLock({ activeFile }) == spec.fileName { cancel(fileName: spec.fileName) }
        let fm = FileManager.default
        try? fm.removeItem(at: ModelCatalog.url(forFile: spec.fileName))
        try? fm.removeItem(at: ModelCatalog.stagingURL(forFile: spec.fileName))
        try? fm.removeItem(at: ModelCatalog.markerURL(forFile: spec.fileName))
        clearResume(for: spec.fileName)
        clearSegmentState(for: spec.fileName)
        lock.withLock {
            states.removeValue(forKey: spec.fileName)
            queue.removeAll { $0.fileName == spec.fileName }
            persistedQueueNames.removeAll { $0 == spec.fileName }
        }
        schedulePersist()
    }

    // MARK: - Queue pump + watchdog

    private func pumpQueue() {
        // Fastest-source race (SongSpike Build 10 pattern): in
        // Auto mode, the first download of a process races both
        // sources with a real ~8 MB sample of the largest queued
        // file before any task starts; tasks then use the winner.
        // A pinned preference skips the race entirely.
        let sample: ModelFileSpec? = lock.withLock {
            if activeFile != nil || raceInFlight { return nil }
            if SourceRacer.preference().forcedSource != nil { return nil }
            if lastRace != nil { return nil }
            return queue.filter { $0.url != nil }.max { $0.size < $1.size }
        }
        if let sample {
            lock.withLock { raceInFlight = true }
            Task { [weak self] in
                let result = await SourceRacer.race(sample: sample)
                guard let self else { return }
                self.lock.withLock {
                    self.lastRace = result
                    self.raceInFlight = false
                }
                self.pumpQueue()
            }
            return
        }
        // A race is already running (started by an earlier pump):
        // wait for it — it re-pumps when the winner is known.
        if lock.withLock({ raceInFlight }) { return }
        let source = SourceRacer.activeSource(lastRace: lock.withLock { lastRace })
        let spec: ModelFileSpec? = lock.withLock {
            if activeFile != nil { return nil }
            guard let next = queue.first else { return nil }
            queue.removeFirst()
            activeFile = next.fileName
            return next
        }
        guard let spec else { return }
        beginTransfer(spec: spec, source: source)
    }

    /// Shared bookkeeping for a transfer that just became the
    /// active file (either engine).
    private func markActive(spec: ModelFileSpec, source: DownloadSource) {
        lock.withLock {
            states[spec.fileName]?.status = .downloading
            states[spec.fileName]?.startedAt = Date()
            states[spec.fileName]?.sourceLabel = source.label
            states[spec.fileName]?.bytesPerSecond = 0
            lastReceived[spec.fileName] = 0
            lastMovementAt[spec.fileName] = Date()
            speedSamples.removeValue(forKey: spec.fileName)
            fileSource[spec.fileName] = source
        }
    }

    /// Start the dequeued file on the current regime's session,
    /// choosing the engine: a segmented transfer in progress
    /// resumes as segmented (on the source bound in its state);
    /// a big file with a ≥half-complete source-bound resume blob
    /// finishes single-stream via the blob; any other big file
    /// goes segmented; small files keep the Build 2 single-stream
    /// path (blob when source-bound, fresh otherwise).
    private func beginTransfer(spec: ModelFileSpec, source: DownloadSource) {
        // An existing segment state resumes as segmented on its
        // bound source — INCLUDING an already-complete one
        // (Build 4): a crash between the final chunk's persist
        // and assembly leaves every byte on disk, and
        // startSegmented's scheduling pass sees no chunks to
        // launch and kicks assembly directly. Build 3 skipped
        // complete states here and fell through to a fresh
        // plan — a full re-download of a file that was already
        // fully landed.
        if let existing = loadSegmentState(for: spec.fileName),
           existing.totalBytes == spec.size {
            let bound = DownloadSource(rawValue: existing.sourceRaw) ?? source
            startSegmented(spec: spec, source: bound, state: existing)
            return
        }
        if spec.size > SegmentPlanner.segmentedThreshold {
            let written = lock.withLock { states[spec.fileName]?.bytesWritten } ?? 0
            if let blob = try? Data(contentsOf: resumeURL(for: spec.fileName)) {
                let origin = (try? String(contentsOf: resumeSourceURL(for: spec.fileName), encoding: .utf8))?
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                if SourceRacer.canUseResume(resumeSourceRaw: origin, current: source),
                   SegmentPlanner.shouldFinishViaResumeBlob(bytesWritten: written, totalBytes: spec.size) {
                    startSingle(spec: spec, source: source, resume: blob)
                    return
                }
            }
            // Below half (or no usable blob): the blob is
            // discarded and the segmented transfer starts fresh.
            clearResume(for: spec.fileName)
            let plan = SegmentPlanner.plan(fileName: spec.fileName, totalBytes: spec.size, source: source)
            persistSegmentState(plan)
            startSegmented(spec: spec, source: source, state: plan)
            return
        }
        // Resume data is bound to the source it was captured
        // from: on a source switch the blob is discarded and
        // the file starts fresh from the current source.
        // (Verified files are never re-fetched — enqueue skips
        // them before this point.)
        var resume: Data? = nil
        if let blob = try? Data(contentsOf: resumeURL(for: spec.fileName)) {
            let origin = (try? String(contentsOf: resumeSourceURL(for: spec.fileName), encoding: .utf8))?
                .trimmingCharacters(in: .whitespacesAndNewlines)
            if SourceRacer.canUseResume(resumeSourceRaw: origin, current: source) {
                resume = blob
            } else {
                clearResume(for: spec.fileName)
            }
        }
        startSingle(spec: spec, source: source, resume: resume)
    }

    private func startSingle(spec: ModelFileSpec, source: DownloadSource, resume: Data?) {
        guard let url = source.url(for: spec) else {
            // Import-only specs are filtered by enqueue; if one
            // ever lands here, fail openly instead of wedging the
            // queue behind a permanently "active" file.
            fail(spec.fileName, "\(spec.fileName) has no download source — it can only be imported from Files.")
            pumpQueue()
            return
        }
        markActive(spec: spec, source: source)
        let task: URLSessionDownloadTask
        if let resume {
            task = currentTransferSession().downloadTask(withResumeData: resume)
        } else {
            task = currentTransferSession().downloadTask(with: url)
        }
        task.taskDescription = spec.fileName
        task.countOfBytesClientExpectsToReceive = spec.size > 0 ? spec.size : 2_000_000_000
        lock.withLock {
            activeTask = task
            activeSessionKind = regime
            taskToFile[task.taskIdentifier] = spec.fileName
        }
        notify(spec.fileName, force: true)
        task.resume()
        startWatchdog()
    }

    // MARK: - Segmented transfer engine (Build 3)

    private func startSegmented(spec: ModelFileSpec, source: DownloadSource, state: SegmentedFileState) {
        markActive(spec: spec, source: source)
        let ctx = SegmentContext(spec: spec, source: source, state: state)
        lock.withLock {
            segmentContext = ctx
            activeSessionKind = regime
            states[spec.fileName]?.bytesWritten = state.totalReceived
            if state.totalBytes > 0 { states[spec.fileName]?.totalBytes = state.totalBytes }
        }
        notify(spec.fileName, force: true)
        launchSegmentChunks(ctx)
        startWatchdog()
    }

    /// Create a chunk task for every segment that still has
    /// bytes to fetch and no live task, on the current regime's
    /// session. Each task is an explicit Range request for the
    /// segment's next chunk, starting at its persisted offset.
    private func launchSegmentChunks(_ ctx: SegmentContext) {
        let name = ctx.spec.fileName
        guard let base = ctx.source.url(for: ctx.spec) else {
            fail(name, "\(name) has no download source — it can only be imported from Files.")
            pumpQueue()
            return
        }
        let sess = currentTransferSession()
        let kind = currentRegime
        let toLaunch: [(segment: SegmentPlan, chunk: (start: Int64, end: Int64))] = lock.withLock {
            guard segmentContext === ctx, !ctx.userCancelled, !ctx.tornDown else { return [] }
            ctx.sessionKind = kind
            let acts = SegmentPlanner.actions(state: ctx.state,
                                              liveSegments: Set(ctx.taskSegments.values))
            return acts.launchSegments.compactMap { idx in
                guard let seg = ctx.state.segments.first(where: { $0.index == idx }),
                      let chunk = SegmentPlanner.nextChunk(for: seg) else { return nil }
                return (seg, chunk)
            }
        }
        for (seg, chunk) in toLaunch {
            var request = URLRequest(url: base)
            request.setValue("bytes=\(chunk.start)-\(chunk.end)", forHTTPHeaderField: "Range")
            let task = sess.downloadTask(with: request)
            task.taskDescription = "\(name)#seg\(seg.index)"
            task.countOfBytesClientExpectsToReceive = chunk.end - chunk.start + 1
            let registered: Bool = lock.withLock {
                guard segmentContext === ctx, !ctx.userCancelled, !ctx.tornDown else { return false }
                ctx.taskSegments[task.taskIdentifier] = seg.index
                ctx.taskObjects[task.taskIdentifier] = task
                ctx.chunkRanges[task.taskIdentifier] = chunk
                ctx.liveBytes[task.taskIdentifier] = 0
                taskToFile[task.taskIdentifier] = name
                return true
            }
            if registered { task.resume() } else { task.cancel() }
        }
        // A state loaded already complete (all chunks landed
        // before a crash) goes straight to assembly.
        let assemble: Bool = lock.withLock {
            segmentContext === ctx
                && SegmentPlanner.actions(state: ctx.state,
                                          liveSegments: Set(ctx.taskSegments.values)).assemble
        }
        if assemble { finishSegmentedAssembly(ctx) }
    }

    /// All segments landed: assemble the parts into the staging
    /// file (streamed, constant memory), drop the segment
    /// bookkeeping, and hand over to the existing verify path —
    /// a segmented file earns "downloaded" exactly like a
    /// single-stream one: header + SHA-256 on the assembled
    /// bytes.
    private func finishSegmentedAssembly(_ ctx: SegmentContext) {
        let name = ctx.spec.fileName
        // Idempotence (Build 4): assembly may now be kicked
        // from several paths (final append, the completion
        // callback's scheduling pass, the watchdog sweep). Only
        // the call that finds its context still current owns
        // the assembly; a later duplicate is a no-op.
        let isCurrent: Bool = lock.withLock { segmentContext === ctx }
        guard isCurrent else { return }
        lock.withLock {
            if segmentContext === ctx { segmentContext = nil }
            if activeFile == name { activeFile = nil; activeTask = nil; activeSessionKind = nil }
        }
        segmentQueue.async { [weak self] in
            guard let self else { return }
            let staging = ModelCatalog.stagingURL(forFile: name)
            do {
                let total = try SegmentAssembler.assemble(
                    state: ctx.state,
                    partURL: { ModelCatalog.partURL(forFile: name, segment: $0) },
                    into: staging)
                if ctx.spec.size > 0, total != ctx.spec.size {
                    throw SegmentAssembler.AssemblyFailure.ioError(
                        "assembled \(total) bytes, expected \(ctx.spec.size)")
                }
            } catch {
                try? FileManager.default.removeItem(at: staging)
                self.clearSegmentState(for: name)
                self.fail(name, "Assembling \(name) from its downloaded segments failed (\(Self.describeAssembly(error))) — the parts were removed; download it again.")
                self.pumpQueue()
                return
            }
            self.clearSegmentState(for: name)
            self.lock.withLock {
                if let total = self.states[name]?.totalBytes, total > 0 {
                    self.states[name]?.bytesWritten = total
                }
            }
            self.notify(name, force: true)
            self.beginVerify(spec: ctx.spec)
            self.pumpQueue()
        }
    }

    static func describeAssembly(_ error: Error) -> String {
        switch error {
        case let failure as SegmentAssembler.AssemblyFailure:
            switch failure {
            case .missingPart(let segment):
                return "segment \(segment + 1)'s part file is missing"
            case .shortPart(let segment, let expected, let actual):
                return "segment \(segment + 1) holds \(actual) of \(expected) bytes"
            case .ioError(let message):
                return message
            }
        default:
            return error.localizedDescription
        }
    }

    /// The server ignored a Range request (answered 200 with
    /// the whole file): abandon segments for this file and let
    /// the surviving task finish it as a plain single-stream
    /// download — its body IS the whole file. Logged, never
    /// silent (the parts are deleted; the single stream starts
    /// from byte 0 of the surviving task's own transfer).
    private func convertToSingleStream(ctx: SegmentContext, survivingTask: URLSessionDownloadTask) {
        let name = ctx.spec.fileName
        let others: [URLSessionDownloadTask] = lock.withLock {
            ctx.taskObjects.values.filter { $0 !== survivingTask }
        }
        others.forEach { $0.cancel() }
        clearSegmentState(for: name)
        RunLog.shared.append(kind: "download-range-fallback",
                             summary: "\(name): the server ignored Range requests (answered 200) — continuing as a single-stream download.")
        lock.withLock {
            if segmentContext === ctx { segmentContext = nil }
            activeTask = survivingTask
            activeSessionKind = ctx.sessionKind
            states[name]?.bytesWritten = survivingTask.countOfBytesReceived
            speedSamples.removeValue(forKey: name)
            lastReceived[name] = survivingTask.countOfBytesReceived
            lastMovementAt[name] = Date()
        }
        notify(name, force: true)
    }

    private func startWatchdog() {
        let already: Bool = lock.withLock { watchdogTimer != nil }
        guard !already else { return }
        let timer = DispatchSource.makeTimerSource(queue: DispatchQueue(label: "renderspike.watchdog"))
        timer.schedule(deadline: .now() + 15, repeating: 15)
        timer.setEventHandler { [weak self] in self?.watchdogTick() }
        lock.withLock { watchdogTimer = timer }
        timer.resume()
    }

    private func stopWatchdogIfIdle() {
        let timer: DispatchSourceTimer? = lock.withLock {
            if activeFile != nil { return nil }
            let t = watchdogTimer
            watchdogTimer = nil
            return t
        }
        timer?.cancel()
    }

    /// Stall detection grounded in the transfer's OWN byte
    /// counter. Build 1 measured from the last delegate progress
    /// callback — but background-session callbacks are
    /// coalesced/throttled by the system and the clock went stale
    /// across suspension, so healthy-but-slow transfers could be
    /// cancelled as "stalled". Here the aggregate counter
    /// (single-stream: the task's countOfBytesReceived;
    /// segmented: landed segment bytes + the live chunk tasks'
    /// counters) must not move for 300 s while the app is active
    /// before we act — single-stream cancels WITH resume data,
    /// segmented cancels its chunk tasks (persisted offsets keep
    /// every landed byte) — and either way the failure is open.
    /// The 6 h resource timeout remains the guard while the app
    /// is suspended.
    ///
    /// Build 4: before any stall verdict, a segmented file gets
    /// a self-heal sweep (SegmentPlanner.actions): if every
    /// byte has landed, assembly is kicked; if an incomplete
    /// segment has NO chunk task in flight, its chunk is
    /// relaunched and the movement clock restarts — bytes that
    /// stopped because a chunk was never scheduled (the Build 3
    /// endgame wedge) are a scheduling gap, not a network
    /// stall, and the file must never sit at "Downloading"
    /// indefinitely: within one tick of this sweep it either
    /// advances, assembles, or — only when every incomplete
    /// segment genuinely has a task in flight and nothing has
    /// moved for 300 s — fails openly as Stalled.
    private func watchdogTick() {
        enum Outcome {
            case idle
            case healAssemble(SegmentContext)
            case healRelaunch(SegmentContext)
            case stalledSegmented(String)
            case stalledSingle(String, URLSessionDownloadTask)
        }
        let outcome: Outcome = lock.withLock {
            guard let name = activeFile else { return .idle }
            if let ctx = segmentContext, ctx.spec.fileName == name {
                let acts = SegmentPlanner.actions(
                    state: ctx.state, liveSegments: Set(ctx.taskSegments.values))
                if acts.assemble { return .healAssemble(ctx) }
                if !acts.launchSegments.isEmpty {
                    // A chunk was never scheduled (or its task
                    // vanished without an error): relaunch from
                    // the persisted offsets and restart the
                    // movement clock. After this pass the
                    // segments have live tasks, so a later tick
                    // can still reach the genuine stall verdict
                    // below if no bytes move.
                    lastReceived[name] = ctx.aggregateReceived
                    lastMovementAt[name] = Date()
                    return .healRelaunch(ctx)
                }
                let aggregate = ctx.aggregateReceived
                if aggregate != (lastReceived[name] ?? 0) {
                    lastReceived[name] = aggregate
                    lastMovementAt[name] = Date()
                    return .idle
                }
                guard let last = lastMovementAt[name],
                      Date().timeIntervalSince(last) > 300 else { return .idle }
                return .stalledSegmented(name)
            }
            if let task = activeTask {
                let aggregate = task.countOfBytesReceived
                if aggregate != (lastReceived[name] ?? 0) {
                    lastReceived[name] = aggregate
                    lastMovementAt[name] = Date()
                    return .idle
                }
                guard let last = lastMovementAt[name],
                      Date().timeIntervalSince(last) > 300 else { return .idle }
                return .stalledSingle(name, task)
            }
            return .idle
        }
        switch outcome {
        case .idle:
            stopWatchdogIfIdle()
            return
        case .healAssemble(let ctx):
            finishSegmentedAssembly(ctx)
            return
        case .healRelaunch(let ctx):
            launchSegmentChunks(ctx)
            return
        case .stalledSegmented(let stalledName):
            // Segmented stall: cancel the chunk tasks and fail
            // openly; the persisted segment offsets keep every
            // landed byte for the retry.
            if let ctx = lock.withLock({ segmentContext }), ctx.spec.fileName == stalledName {
                ctx.tornDown = true
                let tasks = Array(ctx.taskObjects.values)
                tasks.forEach { $0.cancel() }
            }
            lock.withLock {
                if segmentContext?.spec.fileName == stalledName { segmentContext = nil }
                states[stalledName]?.status = .failed("Stalled — no data received for 5 minutes. Check the connection, then retry; the download resumes where it stopped.")
                if activeFile == stalledName { activeFile = nil; activeTask = nil; activeSessionKind = nil }
            }
            schedulePersist()
            notify(stalledName, force: true)
            pumpQueue()
            return
        case .stalledSingle(let stalledName, let singleTask):
            let stalled = (name: stalledName, task: singleTask)
            singleTask.cancel(byProducingResumeData: { [weak self] resumeData in
                guard let self else { return }
                if let resumeData {
                    self.storeResume(resumeData, for: stalled.name)
                } else {
                    // A failure that produces no resume data clears any
                    // stale blob (Build-12 fix) — a later retry must not
                    // resurrect a dead transfer.
                    self.clearResume(for: stalled.name)
                }
                self.lock.withLock {
                    self.states[stalled.name]?.status = .failed("Stalled — no data received for 5 minutes. Check the connection, then retry; the download resumes where it stopped.")
                    self.activeFile = nil
                    self.activeTask = nil
                    self.activeSessionKind = nil
                }
                self.schedulePersist()
                self.notify(stalled.name, force: true)
                self.pumpQueue()
            })
        }
    }

    // MARK: - Notify (throttled)

    private func notify(_ name: String, force: Bool = false) {
        guard let callback = onStateChange else { return }
        let snapshot: State? = lock.withLock {
            guard let state = states[name] else { return nil }
            let now = Date()
            if !force {
                if lastNotifyStatus[name] == state.status,
                   let lastAt = lastNotifyAt[name], now.timeIntervalSince(lastAt) < 0.25,
                   abs(state.bytesWritten - (lastNotifyBytes[name] ?? 0)) < 1_000_000 {
                    return nil
                }
            }
            lastNotifyAt[name] = now
            lastNotifyBytes[name] = state.bytesWritten
            lastNotifyStatus[name] = state.status
            return state
        }
        if let snapshot { callback(snapshot) }
    }

    // MARK: - URLSessionDownloadDelegate

    func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask,
                    didWriteData bytesWritten: Int64, totalBytesWritten: Int64,
                    totalBytesExpectedToWrite: Int64) {
        guard let name = lock.withLock({ taskToFile[downloadTask.taskIdentifier] }) else { return }
        // Segment chunk task? Route to the segment engine (the
        // handler re-validates the registration under the lock).
        let segmentCtx: SegmentContext? = lock.withLock {
            guard let ctx = segmentContext, ctx.spec.fileName == name,
                  ctx.taskSegments[downloadTask.taskIdentifier] != nil else { return nil }
            return ctx
        }
        if let segmentCtx {
            segmentDidWriteData(ctx: segmentCtx, task: downloadTask,
                                totalBytesWritten: totalBytesWritten,
                                totalBytesExpectedToWrite: totalBytesExpectedToWrite)
            return
        }
        lock.withLock {
            states[name]?.bytesWritten = totalBytesWritten
            if totalBytesExpectedToWrite > 0 { states[name]?.totalBytes = totalBytesExpectedToWrite }
            // Smoothed live throughput for the UI's speed + ETA.
            let now = Date()
            if let prev = speedSamples[name] {
                let dt = now.timeIntervalSince(prev.at)
                if dt >= 0.5 {
                    let instant = Double(totalBytesWritten - prev.bytes) / dt
                    let smoothed = prev.speed > 0 ? 0.75 * prev.speed + 0.25 * instant : instant
                    speedSamples[name] = (totalBytesWritten, now, smoothed)
                    states[name]?.bytesPerSecond = smoothed
                }
            } else {
                speedSamples[name] = (totalBytesWritten, now, 0)
            }
        }
        schedulePersist()
        notify(name)
    }

    func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask,
                    didFinishDownloadingTo location: URL) {
        guard let name = lock.withLock({ taskToFile[downloadTask.taskIdentifier] }),
              let spec = ModelCatalog.file(named: name) else { return }
        // Segment chunk task? The segment engine does its own
        // response handling (206 normal; 200 = Range ignored).
        let segmentCtx: SegmentContext? = lock.withLock {
            guard let ctx = segmentContext, ctx.spec.fileName == name,
                  ctx.taskSegments[downloadTask.taskIdentifier] != nil else { return nil }
            return ctx
        }
        if let segmentCtx {
            segmentDidFinish(ctx: segmentCtx, task: downloadTask, location: location)
            return
        }
        let staging = ModelCatalog.stagingURL(forFile: name)
        try? FileManager.default.removeItem(at: staging)
        do {
            try FileManager.default.moveItem(at: location, to: staging)
        } catch {
            // The temp file is deleted when this delegate call
            // returns; a failed move loses the transfer.
            fail(name, "Could not stage the downloaded file: \(error.localizedDescription)")
            return
        }
        lock.withLock {
            if let total = states[name]?.totalBytes, total > 0 { states[name]?.bytesWritten = total }
            activeFile = nil
            activeTask = nil
            activeSessionKind = nil
        }
        notify(name, force: true)
        beginVerify(spec: spec)
        pumpQueue()
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        guard let rawName = lock.withLock({ taskToFile[task.taskIdentifier] }) else { return }
        let name = rawName.components(separatedBy: "#seg").first ?? rawName
        // Segment chunk task? The segment engine owns its
        // completion bookkeeping (including cancellation noise).
        let segmentCtx: SegmentContext? = lock.withLock {
            guard let ctx = segmentContext, ctx.spec.fileName == name,
                  ctx.taskSegments[task.taskIdentifier] != nil else { return nil }
            return ctx
        }
        if let segmentCtx {
            if let downloadTask = task as? URLSessionDownloadTask {
                segmentDidComplete(ctx: segmentCtx, task: downloadTask, error: error)
            }
            return
        }
        lock.withLock { taskToFile.removeValue(forKey: task.taskIdentifier) }
        guard let error else { return }
        let nsError = error as NSError
        // Resume data rides in the error's userInfo when iOS kept it.
        if let resume = nsError.userInfo[NSURLSessionDownloadTaskResumeData] as? Data {
            storeResume(resume, for: name)
        }
        // A plain cancellation is never a failure: the user, the
        // watchdog, or a regime handover owns the outcome and has
        // already set the state (the watchdog stores its own
        // resume data; the handover recreates the task itself).
        if nsError.code == NSURLErrorCancelled { return }
        // If didFinishDownloadingTo already staged the file, verify
        // owns the outcome; a trailing error here is spurious.
        if FileManager.default.fileExists(atPath: ModelCatalog.stagingURL(forFile: name).path) { return }
        let wasActive: Bool = lock.withLock {
            if activeFile == name { activeFile = nil; activeTask = nil; activeSessionKind = nil; return true }
            return false
        }
        if wasActive {
            fail(name, "Download failed: \(error.localizedDescription)")
            pumpQueue()
        }
    }

    // MARK: - Segment delegate handlers (Build 3)

    /// Progress for one chunk task: fold its live counter into
    /// the file's aggregate (landed segment bytes + live chunk
    /// bytes) and run the same EMA speed sampling the
    /// single-stream path uses, so the row shows aggregate
    /// speed/ETA.
    private func segmentDidWriteData(ctx: SegmentContext, task: URLSessionDownloadTask,
                                     totalBytesWritten: Int64, totalBytesExpectedToWrite: Int64) {
        let name = ctx.spec.fileName
        // Range ignored? The response is the whole file: stop
        // segmenting and let this task finish single-stream.
        // (Response is available from the first data callback;
        // the didFinish path re-checks as a backstop.)
        if let response = task.response as? HTTPURLResponse, response.statusCode == 200,
           let range = lock.withLock({ ctx.chunkRanges[task.taskIdentifier] }) {
            let chunkLength = range.end - range.start + 1
            if SegmentPlanner.rangeWasIgnored(expectedToReceive: totalBytesExpectedToWrite,
                                              chunkLength: chunkLength) {
                convertToSingleStream(ctx: ctx, survivingTask: task)
                return
            }
        }
        let aggregate: Int64? = lock.withLock {
            guard segmentContext === ctx, ctx.taskSegments[task.taskIdentifier] != nil else { return nil }
            ctx.liveBytes[task.taskIdentifier] = totalBytesWritten
            let total = ctx.aggregateReceived
            states[name]?.bytesWritten = total
            // The single-stream path's exact EMA sampling, run
            // on the aggregate counter.
            let now = Date()
            if let prev = speedSamples[name] {
                let dt = now.timeIntervalSince(prev.at)
                if dt >= 0.5 {
                    let instant = Double(total - prev.bytes) / dt
                    let smoothed = prev.speed > 0 ? 0.75 * prev.speed + 0.25 * instant : instant
                    speedSamples[name] = (total, now, smoothed)
                    states[name]?.bytesPerSecond = smoothed
                }
            } else {
                speedSamples[name] = (total, now, 0)
            }
            return total
        }
        if aggregate != nil {
            schedulePersist()
            notify(name)
        }
    }

    /// A chunk task's body is complete. Normal case (206): the
    /// temp file holds exactly the chunk's bytes — append them
    /// to the segment's part file, advance the persisted offset,
    /// then launch the segment's next chunk (or assemble when
    /// every segment is done). A 200 response means the server
    /// sent the WHOLE file: if it is the expected size it is
    /// staged directly and verified; anything else fails openly
    /// (never assemble a wrong body into the file).
    private func segmentDidFinish(ctx: SegmentContext, task: URLSessionDownloadTask, location: URL) {
        let name = ctx.spec.fileName
        let status = (task.response as? HTTPURLResponse)?.statusCode ?? -1
        if status == 200 {
            let attrs = try? FileManager.default.attributesOfItem(atPath: location.path)
            let landed = (attrs?[.size] as? NSNumber)?.int64Value ?? -1
            if ctx.spec.size > 0, landed == ctx.spec.size {
                // The whole file arrived in one response — but
                // only if this context is still the live one.
                let live: Bool = lock.withLock { segmentContext === ctx && !ctx.tornDown && !ctx.userCancelled }
                guard live else { return }
                let others: [URLSessionDownloadTask] = lock.withLock {
                    ctx.taskObjects.values.filter { $0 !== task }
                }
                others.forEach { $0.cancel() }
                clearSegmentState(for: name)
                RunLog.shared.append(kind: "download-range-fallback",
                                     summary: "\(name): the server answered a Range request with the whole file (200) — treating it as a single-stream download.")
                lock.withLock {
                    if segmentContext === ctx { segmentContext = nil }
                    if activeFile == name { activeFile = nil; activeTask = nil; activeSessionKind = nil }
                }
                let staging = ModelCatalog.stagingURL(forFile: name)
                try? FileManager.default.removeItem(at: staging)
                do {
                    try FileManager.default.moveItem(at: location, to: staging)
                } catch {
                    fail(name, "Could not stage the downloaded file: \(error.localizedDescription)")
                    pumpQueue()
                    return
                }
                lock.withLock {
                    if let total = states[name]?.totalBytes, total > 0 { states[name]?.bytesWritten = total }
                }
                notify(name, force: true)
                beginVerify(spec: ctx.spec)
                pumpQueue()
            } else {
                fail(name, "\(name): the server ignored a Range request and sent an unexpected body (\(landed) bytes, expected \(ctx.spec.size)) — download failed rather than assemble a wrong file. Tap retry.")
                pumpQueue()
            }
            return
        }
        guard (200...299).contains(status) || status == -1 else {
            fail(name, "A segment of \(name) was answered with HTTP \(status). Tap retry — landed segments are kept.")
            pumpQueue()
            return
        }
        // Synchronous on purpose: the temp file is deleted when
        // didFinishDownloadingTo returns, so the chunk's bytes
        // must land in the part file before we give it back.
        segmentAppend(ctx: ctx, task: task, location: location)
    }

    private func segmentAppend(ctx: SegmentContext, task: URLSessionDownloadTask, location: URL) {
        let name = ctx.spec.fileName
        let prepared: (segmentIndex: Int, partURL: URL)? = lock.withLock {
            guard segmentContext === ctx,
                  let segIndex = ctx.taskSegments[task.taskIdentifier] else { return nil }
            return (segIndex, ModelCatalog.partURL(forFile: name, segment: segIndex))
        }
        guard let prepared else { return }
        do {
            try FileManager.default.createDirectory(
                at: ModelCatalog.partsDir(forFile: name), withIntermediateDirectories: true)
            let appended = try SegmentAssembler.appendContents(of: location, to: prepared.partURL)
            enum AppendOutcome { case advanced(SegmentedFileState, Bool), overrun, staleContext }
            let outcome: AppendOutcome = lock.withLock {
                guard segmentContext === ctx else { return .staleContext }
                guard let idx = ctx.state.segments.firstIndex(where: { $0.index == prepared.segmentIndex })
                else { return .staleContext }
                var seg = ctx.state.segments[idx]
                seg.received += appended
                if seg.received > seg.length { return .overrun }
                seg.complete = seg.received >= seg.length
                ctx.state.segments[idx] = seg
                ctx.liveBytes[task.taskIdentifier] = 0
                states[name]?.bytesWritten = ctx.state.totalReceived
                return .advanced(ctx.state, ctx.state.isComplete)
            }
            switch outcome {
            case .staleContext:
                return
            case .overrun:
                // The part can no longer be trusted — wipe the
                // segment state and fail openly rather than
                // verify a corrupt file.
                clearSegmentState(for: name)
                fail(name, "A segment of \(name) landed more bytes than its range allows — the parts were removed to avoid a corrupt file. Tap retry to download it again.")
                pumpQueue()
                return
            case .advanced(let newState, let complete):
                persistSegmentState(newState)
                notify(name, force: true)
                if complete {
                    finishSegmentedAssembly(ctx)
                } else {
                    launchSegmentChunks(ctx)
                }
            }
        } catch {
            fail(name, "Writing a segment of \(name) failed: \(error.localizedDescription). Landed segments are kept — tap retry.")
            pumpQueue()
        }
    }

    /// Completion for a chunk task. Success (error == nil) was
    /// already handled by didFinishDownloadingTo — but the
    /// scheduling pass there ran while THIS task was still
    /// registered, so the finished segment's next chunk was
    /// skipped (Build 3's 99% wedge); the success path below
    /// re-runs the pass now that the registration is gone.
    /// Cancellation is bookkeeping noise owned by whoever
    /// cancelled (user, watchdog, handover). A real error
    /// relaunches the segment's chunk from its persisted
    /// offset; three failures of the same segment fail the
    /// file openly, parts kept.
    private func segmentDidComplete(ctx: SegmentContext, task: URLSessionDownloadTask, error: Error?) {
        let name = ctx.spec.fileName
        let segIndex: Int? = lock.withLock {
            let idx = ctx.taskSegments.removeValue(forKey: task.taskIdentifier)
            ctx.taskObjects.removeValue(forKey: task.taskIdentifier)
            ctx.chunkRanges.removeValue(forKey: task.taskIdentifier)
            ctx.liveBytes.removeValue(forKey: task.taskIdentifier)
            taskToFile.removeValue(forKey: task.taskIdentifier)
            return idx
        }
        guard let error else {
            // Build 4 root fix: schedule from HERE, with the
            // finished task's registration removed. In Build 3
            // this path returned without scheduling, so a
            // segment's next chunk was launched only by a
            // different segment's append, an error, or a
            // handover — and in the endgame (one incomplete
            // segment, its chunk the last in flight) nothing
            // ever launched the final chunk: the file sat at
            // "Downloading" with every byte but a few KB landed
            // and no task in flight (André's VAE, 2026-12-05:
            // 99%, the missing piece was one 38,272-byte tail
            // chunk). launchSegmentChunks re-derives the live
            // set under the lock, so this pass is exact — and
            // its trailing check also kicks assembly if the
            // state is complete with no tasks left.
            let act: Bool = lock.withLock {
                segmentContext === ctx && !ctx.tornDown && !ctx.userCancelled && !ctx.handingOver
            }
            if act { launchSegmentChunks(ctx) }
            return
        }
        if (error as NSError).code == NSURLErrorCancelled { return }
        let act: Bool = lock.withLock {
            guard segmentContext === ctx, !ctx.tornDown, !ctx.userCancelled, !ctx.handingOver,
                  let segIndex else { return false }
            ctx.chunkFailures[segIndex, default: 0] += 1
            return true
        }
        guard act else { return }
        let failures = lock.withLock { segIndex.flatMap { ctx.chunkFailures[$0] } } ?? 0
        if failures >= 3 {
            fail(name, "A segment of \(name) failed repeatedly (\(error.localizedDescription)). Landed segments are kept — tap retry.")
            pumpQueue()
            return
        }
        launchSegmentChunks(ctx)
        // Self-heal: if every chunk task died without landing
        // (e.g. a session invalidation), relaunch from offsets.
        let liveCount: Int = lock.withLock { ctx.taskObjects.count }
        let incomplete: Bool = lock.withLock { !ctx.state.isComplete }
        if liveCount == 0 && incomplete { launchSegmentChunks(ctx) }
    }

    func urlSessionDidFinishEvents(forBackgroundURLSession session: URLSession) {
        let handler: (() -> Void)? = lock.withLock {
            let h = backgroundCompletionHandler
            backgroundCompletionHandler = nil
            return h
        }
        if let handler { DispatchQueue.main.async(execute: handler) }
    }

    private func fail(_ name: String, _ message: String) {
        // Tear down a live segmented transfer for this file, if
        // any (callers that wipe the on-disk segment state do so
        // before calling; a plain failure keeps the parts so a
        // retry resumes from the persisted offsets).
        if let ctx = lock.withLock({ segmentContext }), ctx.spec.fileName == name {
            ctx.tornDown = true
            let tasks = Array(ctx.taskObjects.values)
            tasks.forEach { $0.cancel() }
            lock.withLock { if segmentContext === ctx { segmentContext = nil } }
        }
        lock.withLock {
            states[name]?.status = .failed(message)
            if activeFile == name { activeFile = nil; activeTask = nil; activeSessionKind = nil }
        }
        schedulePersist()
        notify(name, force: true)
    }

    // MARK: - Verification

    private func beginVerify(spec: ModelFileSpec) {
        let name = spec.fileName
        let busy: Bool = lock.withLock {
            if verifyingFile != nil { return true }
            verifyingFile = name
            states[name]?.status = .verifying
            states[name]?.verifiedBytes = 0
            states[name]?.verifyStartedAt = Date()
            return false
        }
        notify(name, force: true)
        if busy {
            // Serialise: retry shortly until the slot frees.
            verifyQueue.asyncAfter(deadline: .now() + 1.0) { [weak self] in self?.beginVerify(spec: spec) }
            return
        }
        let session = VerifySession()
        lock.withLock { verifySessions[name] = session }
        verifyQueue.async { [weak self] in self?.runVerify(spec: spec, session: session) }
    }

    private func runVerify(spec: ModelFileSpec, session: VerifySession) {
        let name = spec.fileName
        let staging = ModelCatalog.stagingURL(forFile: name)
        defer {
            lock.withLock {
                verifySessions.removeValue(forKey: name)
                if verifyingFile == name { verifyingFile = nil }
            }
        }
        // Header first — a truncated or wrong file fails fast.
        if let problem = ModelCatalog.headerProblem(at: staging) {
            try? FileManager.default.removeItem(at: staging)
            clearResume(for: name)
            finishVerifyFailure(spec: spec, message: "\(name) is not a valid model file (\(problem)). It was deleted — download it again.")
            return
        }
        // Full structural validation (Build 5): the header parse
        // above only proves the header is JSON. A truncated file
        // (tensor data_offsets beyond EOF) or a
        // wrong-architecture file (DiT keys instead of SDXL)
        // passes it and only fails inside the engine at
        // generation time — André's imported LUSTIFY showed
        // Ready, then sd.cpp refused it with "data offsets out
        // of bounds for tensor 'blocks.4.attn.wq.weight'".
        // Validate the whole tensor table + family signature
        // here, where the failure can still name itself plainly.
        // This runs for downloads, Files imports and the
        // on-demand "Verify now" of an already-imported file
        // alike — all three funnel through runVerify.
        if name.hasSuffix(".safetensors") {
            let verdict = ModelCatalog.validateSafetensors(at: staging, family: spec.family)
            if !verdict.isOK {
                try? FileManager.default.removeItem(at: staging)
                clearResume(for: name)
                finishVerifyFailure(spec: spec, message: ModelCatalog.validationMessage(verdict, spec: spec))
                return
            }
        }
        // Unknown catalogue size (import-only files): adopt the
        // staged file's real size so verify progress is a real
        // fraction instead of a permanent 0%.
        if spec.size <= 0 {
            let attrs = try? FileManager.default.attributesOfItem(atPath: staging.path)
            if let onDisk = (attrs?[.size] as? NSNumber)?.int64Value, onDisk > 0 {
                lock.withLock { states[name]?.totalBytes = onDisk }
            }
        }
        // Streaming SHA-256, constant memory.
        guard let hash = Self.streamingSHA256(of: staging, session: session, progress: { [weak self] bytes in
            guard let self else { return }
            self.lock.withLock { self.states[name]?.verifiedBytes = bytes }
            self.notify(name)
        }) else {
            if session.isCancelled {
                finishVerifyFailure(spec: spec, message: "Verification of \(name) was cancelled.")
            } else {
                finishVerifyFailure(spec: spec, message: "Could not read \(name) for verification. It was kept on disk — reopen the app to retry verification.")
            }
            return
        }
        if let expected = spec.sha256, hash.lowercased() != expected.lowercased() {
            try? FileManager.default.removeItem(at: staging)
            clearResume(for: name)
            finishVerifyFailure(spec: spec, message: "\(name) failed its integrity check (SHA-256 mismatch) and was deleted. Download it again — only that file needs to come down.")
            return
        }
        if spec.size > 0 {
            let attrs = try? FileManager.default.attributesOfItem(atPath: staging.path)
            let onDisk = (attrs?[.size] as? NSNumber)?.int64Value ?? -1
            if onDisk != spec.size {
                try? FileManager.default.removeItem(at: staging)
                finishVerifyFailure(spec: spec, message: "\(name) has the wrong size (\(onDisk) bytes, expected \(spec.size)) and was deleted. Download it again.")
                return
            }
        }
        // Install: move into place + write the marker with the
        // hash we actually computed.
        let dest = ModelCatalog.url(forFile: name)
        do {
            try? FileManager.default.removeItem(at: dest)
            try FileManager.default.moveItem(at: staging, to: dest)
            try (hash + "\n").write(to: ModelCatalog.markerURL(forFile: name), atomically: true, encoding: .utf8)
        } catch {
            finishVerifyFailure(spec: spec, message: "Could not install \(name): \(error.localizedDescription)")
            return
        }
        clearResume(for: name)
        lock.withLock {
            states[name]?.status = .complete
            persistedQueueNames.removeAll { $0 == name }
        }
        schedulePersist()
        notify(name, force: true)
        RunLog.shared.append(kind: "model-verified", summary: "\(name) verified (SHA-256 \(hash.prefix(12))…)")
    }

    private func finishVerifyFailure(spec: ModelFileSpec, message: String) {
        lock.withLock {
            states[spec.fileName]?.status = .failed(message)
            persistedQueueNames.removeAll { $0 == spec.fileName }
        }
        schedulePersist()
        notify(spec.fileName, force: true)
        RunLog.shared.append(kind: "model-verify-failed", summary: message)
    }

    // Header validation lives in ModelCatalog.headerProblem
    // (moved in Build 2 so the host tests cover the exact code
    // the import + verify paths run).

    /// SHA-256 over a POSIX fd with one reusable 1 MiB buffer —
    /// constant memory regardless of file size (the PersonaSpike
    /// build-2 verifier OOM lesson). Returns nil on read error or
    /// cancellation.
    static func streamingSHA256(of url: URL, session: VerifySession,
                                progress: @escaping @Sendable (Int64) -> Void) -> String? {
        let fd = open(url.path, O_RDONLY)
        guard fd >= 0 else { return nil }
        defer { close(fd) }
        var hasher = SHA256()
        var buffer = [UInt8](repeating: 0, count: 1 << 20)
        var total: Int64 = 0
        while true {
            if session.isCancelled { return nil }
            let n = buffer.withUnsafeMutableBytes { read(fd, $0.baseAddress, $0.count) }
            if n < 0 { return nil }
            if n == 0 { break }
            hasher.update(data: Data(bytes: buffer, count: n))
            total += Int64(n)
            session.progress(total)
            progress(total)
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }
}

/// Live bookkeeping for one segmented transfer (Build 3).
/// All fields are guarded by Downloader's lock. The persisted
/// truth is `state` (segments.json + part files); this object
/// only tracks the tasks currently in flight.
final class SegmentContext: @unchecked Sendable {
    let spec: ModelFileSpec
    let source: DownloadSource
    /// Landed offsets — mutated only when a chunk's bytes have
    /// been appended to its part file, then persisted.
    var state: SegmentedFileState
    /// Which regime's session the live chunk tasks were created
    /// on (handover compares it against the current regime).
    var sessionKind: Downloader.TransferRegime = .foreground
    /// taskIdentifier → segment index / task / requested chunk
    /// range / live bytes of the in-flight chunk.
    var taskSegments: [Int: Int] = [:]
    var taskObjects: [Int: URLSessionDownloadTask] = [:]
    var chunkRanges: [Int: (start: Int64, end: Int64)] = [:]
    var liveBytes: [Int: Int64] = [:]
    /// Consecutive failures per segment (3 strikes → the file
    /// fails openly, parts kept).
    var chunkFailures: [Int: Int] = [:]
    var handingOver = false
    var userCancelled = false
    var tornDown = false

    init(spec: ModelFileSpec, source: DownloadSource, state: SegmentedFileState) {
        self.spec = spec
        self.source = source
        self.state = state
    }

    /// Landed bytes + the live counters of in-flight chunks —
    /// the aggregate the watchdog and the progress row read.
    var aggregateReceived: Int64 {
        state.totalReceived + liveBytes.values.reduce(0, +)
    }
}

/// Cancellation flag for an in-flight Files-import copy.
final class ImportJob: @unchecked Sendable {
    private let lock = NSLock()
    private var cancelledFlag = false
    var isCancelled: Bool { lock.withLock { cancelledFlag } }
    func cancel() { lock.withLock { cancelledFlag = true } }
}

/// Lock-protected verification tracker (watchdog + progress),
/// shared with the verify queue.
final class VerifySession: @unchecked Sendable {
    private let lock = NSLock()
    private var cancelledFlag = false
    private(set) var bytesVerified: Int64 = 0
    private(set) var lastProgressAt = Date()

    var isCancelled: Bool { lock.withLock { cancelledFlag } }
    func cancel() { lock.withLock { cancelledFlag = true } }
    func progress(_ bytes: Int64) {
        lock.withLock { bytesVerified = bytes; lastProgressAt = Date() }
    }
    var idleSeconds: TimeInterval { lock.withLock { Date().timeIntervalSince(lastProgressAt) } }
}
