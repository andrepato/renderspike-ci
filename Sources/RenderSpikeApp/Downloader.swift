import Foundation
import CryptoKit

/// Background, resumable, hash-verified downloads — the PersonaSpike
/// downloader pattern (Build-12 fixes included), scoped to
/// RenderSpike's single-source per-file catalogue:
///
/// - Background URLSession: transfers continue while the app is
///   closed and are adopted again on relaunch (tasks carry their
///   file name in taskDescription so a cold relaunch can map them).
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

    private let lock = NSLock()
    private var states: [String: State] = [:]
    private var taskToFile: [Int: String] = [:]
    private var queue: [ModelFileSpec] = []
    private var activeFile: String?
    private var activeTask: URLSessionDownloadTask?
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
        config.httpMaximumConnectionsPerHost = 4
        // The suspended-app stall guard. Build 1's 1 h cap killed
        // healthy transfers of the 7 GB-class files in this
        // catalogue on slow links (a 7.1 GB file needs >1 h below
        // ~2 MB/s); 6 h bounds a single transfer while the
        // active-app watchdog + user cancel remain the stall
        // guards.
        config.timeoutIntervalForResource = 21600
        session = URLSession(configuration: config, delegate: self, delegateQueue: nil)
        loadPersisted()
        cleanOrphanedTempFiles()
        // Re-adopt tasks the system kept running while we were gone.
        session.getAllTasks { [weak self] tasks in
            guard let self else { return }
            var adoptedName: String?
            self.lock.lock()
            for task in tasks {
                guard let name = task.taskDescription ?? self.taskToFile[task.taskIdentifier] else { continue }
                self.taskToFile[task.taskIdentifier] = name
                if self.states[name] == nil, let spec = ModelCatalog.file(named: name) {
                    self.states[name] = State(fileName: name, totalBytes: spec.size)
                }
                self.states[name]?.status = .downloading
                if let downloadTask = task as? URLSessionDownloadTask {
                    self.activeFile = name
                    self.activeTask = downloadTask
                    let source = DownloadSource.source(for: downloadTask.currentRequest?.url) ?? .huggingFace
                    self.fileSource[name] = source
                    self.states[name]?.sourceLabel = source.label
                    self.lastReceived[name] = downloadTask.countOfBytesReceived
                    self.lastMovementAt[name] = Date()
                    adoptedName = name
                }
            }
            self.lock.unlock()
            if adoptedName != nil { self.startWatchdog() }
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

    // MARK: - Public API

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
        let next: (spec: ModelFileSpec, resume: Data?)? = lock.withLock {
            if activeFile != nil { return nil }
            guard let spec = queue.first else { return nil }
            queue.removeFirst()
            activeFile = spec.fileName
            states[spec.fileName]?.status = .downloading
            states[spec.fileName]?.startedAt = Date()
            states[spec.fileName]?.sourceLabel = source.label
            states[spec.fileName]?.bytesPerSecond = 0
            lastReceived[spec.fileName] = 0
            lastMovementAt[spec.fileName] = Date()
            speedSamples.removeValue(forKey: spec.fileName)
            fileSource[spec.fileName] = source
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
            return (spec, resume)
        }
        guard let next else { return }
        guard let url = source.url(for: next.spec) else {
            // Import-only specs are filtered by enqueue; if one
            // ever lands here, fail openly instead of wedging the
            // queue behind a permanently "active" file.
            fail(next.spec.fileName, "\(next.spec.fileName) has no download source — it can only be imported from Files.")
            pumpQueue()
            return
        }
        let task: URLSessionDownloadTask
        if let resume = next.resume {
            task = session.downloadTask(withResumeData: resume)
        } else {
            task = session.downloadTask(with: url)
        }
        task.taskDescription = next.spec.fileName
        task.countOfBytesClientExpectsToReceive = next.spec.size > 0 ? next.spec.size : 2_000_000_000
        lock.withLock {
            activeTask = task
            taskToFile[task.taskIdentifier] = next.spec.fileName
        }
        notify(next.spec.fileName, force: true)
        task.resume()
        startWatchdog()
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

    /// Stall detection grounded in the task's OWN byte counter.
    /// Build 1 measured from the last delegate progress callback —
    /// but background-session callbacks are coalesced/throttled by
    /// the system and the clock went stale across suspension, so
    /// healthy-but-slow transfers could be cancelled as "stalled".
    /// Here, only when countOfBytesReceived itself has not moved
    /// for 300 s while the app is active do we cancel WITH resume
    /// data and fail openly. The 6 h resource timeout remains the
    /// guard while the app is suspended.
    private func watchdogTick() {
        let stalled: (name: String, task: URLSessionDownloadTask)? = lock.withLock {
            guard let name = activeFile, let task = activeTask else { return nil }
            let received = task.countOfBytesReceived
            if received != (lastReceived[name] ?? 0) {
                lastReceived[name] = received
                lastMovementAt[name] = Date()
                return nil
            }
            guard let last = lastMovementAt[name],
                  Date().timeIntervalSince(last) > 300 else { return nil }
            return (name, task)
        }
        guard let stalled else { stopWatchdogIfIdle(); return }
        stalled.task.cancel(byProducingResumeData: { [weak self] resumeData in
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
            }
            self.schedulePersist()
            self.notify(stalled.name, force: true)
            self.pumpQueue()
        })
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
        }
        notify(name, force: true)
        beginVerify(spec: spec)
        pumpQueue()
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        guard let name = lock.withLock({ taskToFile[task.taskIdentifier] }) else { return }
        lock.withLock { taskToFile.removeValue(forKey: task.taskIdentifier) }
        guard let error else { return }
        let nsError = error as NSError
        // Resume data rides in the error's userInfo when iOS kept it.
        if let resume = nsError.userInfo[NSURLSessionDownloadTaskResumeData] as? Data {
            storeResume(resume, for: name)
        }
        // If didFinishDownloadingTo already staged the file, verify
        // owns the outcome; a trailing error here is spurious.
        if FileManager.default.fileExists(atPath: ModelCatalog.stagingURL(forFile: name).path) { return }
        let wasActive: Bool = lock.withLock {
            if activeFile == name { activeFile = nil; activeTask = nil; return true }
            return false
        }
        if wasActive {
            fail(name, "Download failed: \(error.localizedDescription)")
            pumpQueue()
        }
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
        lock.withLock {
            states[name]?.status = .failed(message)
            if activeFile == name { activeFile = nil; activeTask = nil }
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
