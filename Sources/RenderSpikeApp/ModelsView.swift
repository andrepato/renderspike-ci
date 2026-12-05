import SwiftUI
import UniformTypeIdentifiers

struct ModelsView: View {
    @EnvironmentObject private var model: AppModel
    @State private var storageAlert: String?
    @State private var importSpec: ModelFileSpec?
    /// The spec the picker was opened for, captured at tap time.
    /// Build 1's result handler read `importSpec` — the same state
    /// the presentation Binding clears when the sheet dismisses —
    /// so a dismissal that won the race made the import a silent
    /// no-op. The handler reads THIS copy instead, and says so if
    /// it is somehow missing.
    @State private var pendingImportSpec: ModelFileSpec?
    @State private var showLoRAImporter = false
    @State private var importError: String?
    @State private var sourcePreference: DownloadSourcePreference = SourceRacer.preference()

    var body: some View {
        NavigationStack {
            List {
                Section {
                    WarningsBanner()
                    HStack {
                        Label("Free storage", systemImage: "internaldrive")
                        Spacer()
                        Text(ModelCatalog.humanBytes(ModelCatalog.freeDiskBytes()))
                            .foregroundStyle(.secondary)
                    }
                    HStack {
                        Text("Engine")
                        Spacer()
                        Text(SDEngine.shared.engineVersion)
                            .foregroundStyle(.secondary)
                            .font(.footnote)
                    }
                }
                Section {
                    Picker("Source", selection: $sourcePreference) {
                        ForEach(DownloadSourcePreference.allCases, id: \.self) { pref in
                            Text(pref.label).tag(pref)
                        }
                    }
                    .pickerStyle(.segmented)
                    .onChange(of: sourcePreference) { _, newValue in
                        SourceRacer.setPreference(newValue)
                    }
                    if let sourceRaceLine {
                        Text(sourceRaceLine)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    // Build 3: the active transfer regime.
                    HStack {
                        Image(systemName: model.transferRegime == .foreground ? "bolt.fill" : "moon.zzz")
                            .foregroundStyle(model.transferRegime == .foreground ? .orange : .secondary)
                        Text(model.transferRegime == .foreground ? "Fast mode — app open" : "Background mode")
                            .font(.caption)
                        Spacer()
                        Text(model.transferRegime == .foreground
                             ? "full speed while you watch"
                             : "continues, system-throttled")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                } header: {
                    Text("Download source")
                } footer: {
                    Text("Auto races huggingface.co against its mirror hf-mirror.com with a sustained sample (first ~1 MB discarded as warm-up, then up to ~32 MB or ~6 s) when a download starts, and uses the faster one on this network. A pinned source applies from the next file; a download already running keeps its source. Files over ~256 MB download in parallel segments from the one chosen source. While the app is open, downloads run at full priority (Fast mode); in the background they hand over to the system background session and keep going, slower.")
                }
                ForEach(ModelCatalog.entries) { entry in
                    Section {
                        if entry.kind == .loraSlot {
                            loraRows
                        } else {
                            ForEach(entry.files, id: \.fileName) { spec in
                                FileRow(spec: spec,
                                        onImport: { importSpec = spec; pendingImportSpec = spec })
                            }
                            entryActions(entry)
                        }
                    } header: {
                        Text(entry.name)
                    } footer: {
                        Text(entry.blurb)
                    }
                }
            }
            .navigationTitle("Models")
            .alert("Not enough storage", isPresented: Binding(
                get: { storageAlert != nil },
                set: { if !$0 { storageAlert = nil } }
            )) {
                Button("OK", role: .cancel) {}
            } message: {
                Text(storageAlert ?? "")
            }
            .alert("Import problem", isPresented: Binding(
                get: { importError != nil },
                set: { if !$0 { importError = nil } }
            )) {
                Button("OK", role: .cancel) {}
            } message: {
                Text(importError ?? "")
            }
            .fileImporter(isPresented: Binding(
                get: { importSpec != nil },
                set: { if !$0 { importSpec = nil } }
            ), allowedContentTypes: [.data]) { result in
                // Read the tap-time copy, NOT importSpec: the
                // presentation Binding above clears importSpec on
                // dismissal, and reading it here made imports
                // silently do nothing (Build 1 bug).
                let spec = pendingImportSpec
                pendingImportSpec = nil
                guard let spec else {
                    importError = "That import lost track of which model the file belongs to — tap “Import from Files” for the model again."
                    return
                }
                handleImport(result, spec: spec)
            }
            .fileImporter(isPresented: $showLoRAImporter, allowedContentTypes: [.data]) { result in
                handleLoRAImport(result)
            }
        }
    }

    // MARK: - Rows

    @ViewBuilder
    private var loraRows: some View {
        Button {
            showLoRAImporter = true
        } label: {
            Label("Import LoRA from Files", systemImage: "square.and.arrow.down")
        }
        if model.importedLoRAs.isEmpty {
            Text("No LoRAs imported yet.")
                .foregroundStyle(.secondary)
        } else {
            ForEach(model.importedLoRAs, id: \.path) { url in
                HStack {
                    Text(url.lastPathComponent)
                    Spacer()
                    Button(role: .destructive) {
                        try? FileManager.default.removeItem(at: url)
                        model.refreshLoRAs()
                    } label: {
                        Image(systemName: "trash")
                    }
                    .buttonStyle(.borderless)
                }
            }
        }
    }

    @ViewBuilder
    private func entryActions(_ entry: ModelEntry) -> some View {
        let ready = ModelCatalog.isReady(entry)
        let downloadable = entry.files.contains { $0.url != nil && ModelCatalog.status(of: $0) != .verified }
        let anyActive = entry.files.contains {
            let s = model.downloadStates[$0.fileName]?.status
            return s == .downloading || s == .verifying || s == .queued || s == .importing
        }
        if ready {
            Label("Ready", systemImage: "checkmark.circle.fill")
                .foregroundStyle(.green)
        }
        if downloadable && !anyActive {
            Button {
                requestDownload(entry)
            } label: {
                Label("Download (\(ModelCatalog.humanBytes(ModelCatalog.bytesStillNeeded(for: entry))))",
                      systemImage: "arrow.down.circle")
            }
        }
        if anyActive {
            Button(role: .destructive) {
                for spec in entry.files { Downloader.shared.cancel(fileName: spec.fileName) }
            } label: {
                Label("Cancel download", systemImage: "xmark.circle")
            }
        }
        if !ready {
            Button(role: .destructive) {
                for spec in entry.files { Downloader.shared.removeFile(spec: spec) }
            } label: {
                Label("Remove files", systemImage: "trash")
            }
        }
    }

    // MARK: - Actions

    /// "Fastest measured: hf-mirror.com · 8.4 MB/s · HF 2.1 MB/s ·
    /// Mirror 8.4 MB/s" — the race winner and BOTH probe speeds,
    /// shown only when a measurement actually exists.
    private var sourceRaceLine: String? {
        let lastRace = Downloader.shared.lastRaceSnapshot()
        let display = SourceRacer.displayState(lastRace: lastRace)
        let probes = SourceRacer.probeSpeeds()
        var parts: [String] = []
        if lastRace != nil || SourceRacer.persistedWinner() != nil {
            parts.append("Fastest measured: \(display.source.label)")
            if display.bytesPerSecond > 0 {
                parts.append(SourceRaceResult.formatSpeed(display.bytesPerSecond))
            }
        }
        if probes.hf > 0 || probes.mirror > 0 {
            parts.append("HF \(SourceRaceResult.formatSpeed(probes.hf)) · Mirror \(SourceRaceResult.formatSpeed(probes.mirror))")
        }
        return parts.isEmpty ? nil : parts.joined(separator: " · ")
    }

    private func requestDownload(_ entry: ModelEntry) {
        let needed = ModelCatalog.bytesStillNeeded(for: entry)
        let free = ModelCatalog.freeDiskBytes()
        if let deficit = ModelCatalog.shortfall(needed: needed, free: free) {
            storageAlert = "This download still needs \(ModelCatalog.humanBytes(needed)), and the app keeps a \(ModelCatalog.humanBytes(ModelCatalog.workingMarginBytes)) safety margin. Only \(ModelCatalog.humanBytes(free)) is free — free up at least \(ModelCatalog.humanBytes(deficit)) more, then try again."
            return
        }
        Downloader.shared.enqueue(entry: entry)
    }

    private func handleImport(_ result: Result<URL, Error>, spec: ModelFileSpec) {
        switch result {
        case .success(let url):
            Downloader.shared.verifyAndInstall(imported: url, spec: spec)
        case .failure(let error):
            importError = error.localizedDescription
        }
    }

    private func handleLoRAImport(_ result: Result<URL, Error>) {
        switch result {
        case .success(let url):
            Downloader.shared.installLoRA(imported: url) { result in
                switch result {
                case .success:
                    model.refreshLoRAs()
                case .failure(let error):
                    importError = error.localizedDescription
                }
            }
        case .failure(let error):
            importError = error.localizedDescription
        }
    }
}

/// One model file: name, size, and its live status — verified,
/// downloading (bytes + % + elapsed), verifying, failed (named
/// repair), present-but-unverified, or missing with an import path.
private struct FileRow: View {
    @EnvironmentObject private var model: AppModel
    let spec: ModelFileSpec
    let onImport: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(spec.fileName).font(.footnote.monospaced())
                Spacer()
                statusBadge
            }
            detail
        }
        .padding(.vertical, 2)
    }

    @ViewBuilder
    private var statusBadge: some View {
        let fileStatus = ModelCatalog.status(of: spec)
        let live = model.downloadStates[spec.fileName]
        if let live, live.status == .downloading || live.status == .verifying || live.status == .importing {
            Text(live.status == .downloading ? "Downloading" : live.status == .verifying ? "Verifying" : "Importing")
                .font(.caption).foregroundStyle(.blue)
        } else if fileStatus == .verified {
            Label("Ready", systemImage: "checkmark.circle.fill")
                .font(.caption).foregroundStyle(.green)
        } else if let live, case .failed = live.status {
            Text("Failed").font(.caption).foregroundStyle(.red)
        } else if fileStatus == .presentUnverified {
            Text("Unverified").font(.caption).foregroundStyle(.orange)
        } else {
            Text(spec.url != nil ? "Not downloaded" : "Import only")
                .font(.caption).foregroundStyle(.secondary)
        }
    }

    @ViewBuilder
    private var detail: some View {
        let live = model.downloadStates[spec.fileName]
        if let live {
            switch live.status {
            case .downloading:
                ProgressView(value: live.fraction)
                Text(downloadDetail(live))
                    .font(.caption).foregroundStyle(.secondary)
            case .importing:
                if live.totalBytes > 0 {
                    ProgressView(value: min(1.0, Double(live.bytesWritten) / Double(live.totalBytes)))
                } else {
                    ProgressView()
                }
                Text("Copying from Files — \(ModelCatalog.humanBytesPrecise(live.bytesWritten)) of \(ModelCatalog.humanBytesPrecise(live.totalBytes))")
                    .font(.caption).foregroundStyle(.secondary)
            case .verifying:
                ProgressView(value: live.verifyFraction)
                Text("Checking integrity — \(ModelCatalog.humanBytesPrecise(live.verifiedBytes)) of \(ModelCatalog.humanBytesPrecise(live.totalBytes)) · \(Int(live.verifyElapsed))s")
                    .font(.caption).foregroundStyle(.secondary)
            case .failed(let message):
                Text(message).font(.caption).foregroundStyle(.red)
                HStack {
                    if spec.url != nil {
                        Button("Retry download") {
                            if let entry = ModelCatalog.entry(containingFile: spec.fileName) {
                                Downloader.shared.enqueue(entry: entry)
                            }
                        }.font(.caption)
                    }
                    Button("Import from Files") { onImport() }.font(.caption)
                }
            case .queued:
                Text("Queued").font(.caption).foregroundStyle(.secondary)
            case .paused:
                Text("Paused — \(ModelCatalog.humanBytesPrecise(live.bytesWritten)) downloaded. Retry resumes where it stopped.")
                    .font(.caption).foregroundStyle(.secondary)
            case .complete:
                EmptyView()
            }
        }
        if ModelCatalog.status(of: spec) == .presentUnverified,
           live?.status != .verifying {
            HStack {
                Text(ModelCatalog.humanBytes(spec.size))
                    .font(.caption).foregroundStyle(.secondary)
                Button("Verify now") { Downloader.shared.verifyInstalledFile(spec: spec) }
                    .font(.caption)
                Button("Import from Files") { onImport() }.font(.caption)
            }
        } else if ModelCatalog.status(of: spec) == .missing, live == nil || live?.status == .complete {
            HStack {
                Text(spec.size > 0 ? ModelCatalog.humanBytes(spec.size) : "Size unknown")
                    .font(.caption).foregroundStyle(.secondary)
                // Import stays an alternative for checkpoints
                // even when the entry is downloadable (Build 5:
                // LUSTIFY gained a download; André's own copy
                // from Files must remain a first-class path).
                if spec.url == nil || spec.role == "checkpoint" {
                    Button("Import from Files") { onImport() }.font(.caption)
                }
            }
        }
    }

    /// "3.205 GB of 7.105 GB · 45% · 8.40 MB/s · ~8 min left · via
    /// hf-mirror.com · 120s elapsed" — speed, ETA and source only
    /// appear once they are actually measured. Byte counters use
    /// humanBytesPrecise (Build 4): one extra decimal so the
    /// downloaded amount visibly ticks as bytes land.
    private func downloadDetail(_ live: Downloader.State) -> String {
        var parts = [
            "\(ModelCatalog.humanBytesPrecise(live.bytesWritten)) of \(ModelCatalog.humanBytesPrecise(live.totalBytes))",
            "\(Int(live.fraction * 100))%",
        ]
        if live.bytesPerSecond > 0 {
            parts.append(SourceRaceResult.formatSpeed(live.bytesPerSecond))
            if live.totalBytes > live.bytesWritten {
                let eta = Double(live.totalBytes - live.bytesWritten) / live.bytesPerSecond
                parts.append("~\(formatETA(eta)) left")
            }
        }
        if let source = live.sourceLabel {
            parts.append("via \(source)")
        }
        parts.append("\(Int(live.elapsed))s elapsed")
        return parts.joined(separator: " · ")
    }

    private func formatETA(_ seconds: Double) -> String {
        if seconds < 90 { return "\(Int(seconds.rounded()))s" }
        if seconds < 5400 { return "\(Int((seconds / 60).rounded())) min" }
        return String(format: "%.1f h", seconds / 3600)
    }
}
