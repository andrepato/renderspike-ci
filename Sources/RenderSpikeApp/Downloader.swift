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
/// - A 1-hour resource timeout bounds a single transfer (the only
///   stall guard that works while the app is suspended — the system
///   owns the task then), plus a 120 s no-progress watchdog while
///   the app is active that cancels WITH resume data and fails
///   openly with the last known stage.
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
        case queued, downloading, verifying, paused, complete
        case failed(String)
    }

    struct State: Equatable, Sendable {
        var fileName: String
        var bytesWritten: Int64 = 0
        var totalBytes: Int64 = -1
        var startedAt: Date = Date()
        var status: Status = .queued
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
    private var lastProgressAt: [String: Date] = [:]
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
        // The suspended-app stall guard: bounds one transfer at 1 h.
        config.timeoutIntervalForResource = 3600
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
                    self.lastProgressAt[name] = Date()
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
                try? FileManager.default.removeItem(at: resumeURL(for: spec.fileName))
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

    /// Cancel the active download of one file (keeps resume data).
    func cancel(fileName: String) {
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
                try? resumeData.write(to: self.resumeURL(for: fileName), options: [.atomic])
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
    func verifyAndInstall(imported url: URL, spec: ModelFileSpec) {
        let staging = ModelCatalog.stagingURL(forFile: spec.fileName)
        let accessible = url.startAccessingSecurityScopedResource()
        defer { if accessible { url.stopAccessingSecurityScopedResource() } }
        do {
            try? FileManager.default.removeItem(at: staging)
            try FileManager.default.copyItem(at: url, to: staging)
        } catch {
            lock.withLock {
                states[spec.fileName] = State(fileName: spec.fileName, totalBytes: spec.size,
                                              status: .failed("Import failed: \(error.localizedDescription)"))
            }
            notify(spec.fileName, force: true)
            return
        }
        beginVerify(spec: spec)
    }

    /// Install an imported LoRA (header check only — LoRAs have no
    /// catalogue hash) into Models/loras.
    func installLoRA(imported url: URL) -> Result<String, NSError> {
        let dest = ModelCatalog.lorasDir.appendingPathComponent(url.lastPathComponent)
        let accessible = url.startAccessingSecurityScopedResource()
        defer { if accessible { url.stopAccessingSecurityScopedResource() } }
        do {
            try? FileManager.default.removeItem(at: dest)
            try FileManager.default.copyItem(at: url, to: dest)
        } catch {
            return .failure(error as NSError)
        }
        if let problem = Self.headerProblem(at: dest) {
            try? FileManager.default.removeItem(at: dest)
            return .failure(NSError(domain: "Downloader", code: 2,
                                    userInfo: [NSLocalizedDescriptionKey: problem]))
        }
        return .success(dest.lastPathComponent)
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
        if lock.withLock({ activeFile }) == spec.fileName { cancel(fileName: spec.fileName) }
        let fm = FileManager.default
        try? fm.removeItem(at: ModelCatalog.url(forFile: spec.fileName))
        try? fm.removeItem(at: ModelCatalog.stagingURL(forFile: spec.fileName))
        try? fm.removeItem(at: ModelCatalog.markerURL(forFile: spec.fileName))
        try? fm.removeItem(at: resumeURL(for: spec.fileName))
        lock.withLock {
            states.removeValue(forKey: spec.fileName)
            queue.removeAll { $0.fileName == spec.fileName }
            persistedQueueNames.removeAll { $0 == spec.fileName }
        }
        schedulePersist()
    }

    // MARK: - Queue pump + watchdog

    private func pumpQueue() {
        let next: (spec: ModelFileSpec, resume: Data?)? = lock.withLock {
            if activeFile != nil { return nil }
            guard let spec = queue.first else { return nil }
            queue.removeFirst()
            activeFile = spec.fileName
            states[spec.fileName]?.status = .downloading
            states[spec.fileName]?.startedAt = Date()
            lastProgressAt[spec.fileName] = Date()
            let resume = try? Data(contentsOf: resumeURL(for: spec.fileName))
            return (spec, resume)
        }
        guard let next, let url = next.spec.url else { return }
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

    /// 120 s without a single progress byte while the app is active:
    /// cancel WITH resume data and fail openly (PersonaSpike audit
    /// item 5). The 1 h resource timeout remains the guard while
    /// the app is suspended.
    private func watchdogTick() {
        let stalled: (name: String, task: URLSessionDownloadTask)? = lock.withLock {
            guard let name = activeFile, let task = activeTask,
                  let last = lastProgressAt[name],
                  Date().timeIntervalSince(last) > 120 else { return nil }
            return (name, task)
        }
        guard let stalled else { stopWatchdogIfIdle(); return }
        stalled.task.cancel(byProducingResumeData: { [weak self] resumeData in
            guard let self else { return }
            if let resumeData {
                try? resumeData.write(to: self.resumeURL(for: stalled.name), options: [.atomic])
            } else {
                // A failure that produces no resume data clears any
                // stale blob (Build-12 fix) — a later retry must not
                // resurrect a dead transfer.
                try? FileManager.default.removeItem(at: self.resumeURL(for: stalled.name))
            }
            self.lock.withLock {
                self.states[stalled.name]?.status = .failed("Stalled — no data for 2 minutes. Check the connection, then retry; the download resumes where it stopped.")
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
            lastProgressAt[name] = Date()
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
            try? resume.write(to: resumeURL(for: name), options: [.atomic])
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
        if let problem = Self.headerProblem(at: staging) {
            try? FileManager.default.removeItem(at: staging)
            try? FileManager.default.removeItem(at: resumeURL(for: name))
            finishVerifyFailure(spec: spec, message: "\(name) is not a valid model file (\(problem)). It was deleted — download it again.")
            return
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
            try? FileManager.default.removeItem(at: resumeURL(for: name))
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
        try? FileManager.default.removeItem(at: resumeURL(for: name))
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

    /// Header validation: safetensors files start with an 8-byte
    /// little-endian JSON header length followed by a JSON object;
    /// GGUF files start with the "GGUF" magic. Anything else is not
    /// a model file we can use.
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
