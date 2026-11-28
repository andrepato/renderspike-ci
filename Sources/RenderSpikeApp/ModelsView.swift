import SwiftUI
import UniformTypeIdentifiers

struct ModelsView: View {
    @EnvironmentObject private var model: AppModel
    @State private var storageAlert: String?
    @State private var importSpec: ModelFileSpec?
    @State private var showLoRAImporter = false
    @State private var importError: String?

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
                ForEach(ModelCatalog.entries) { entry in
                    Section {
                        if entry.kind == .loraSlot {
                            loraRows
                        } else {
                            ForEach(entry.files, id: \.fileName) { spec in
                                FileRow(spec: spec,
                                        onImport: { importSpec = spec })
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
                guard let spec = importSpec else { return }
                importSpec = nil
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
            return s == .downloading || s == .verifying || s == .queued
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
            switch Downloader.shared.installLoRA(imported: url) {
            case .success:
                model.refreshLoRAs()
            case .failure(let error):
                importError = error.localizedDescription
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
        if let live, live.status == .downloading || live.status == .verifying {
            Text(live.status == .downloading ? "Downloading" : "Verifying")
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
                Text("\(ModelCatalog.humanBytes(live.bytesWritten)) of \(ModelCatalog.humanBytes(live.totalBytes)) · \(Int(live.fraction * 100))% · \(Int(live.elapsed))s")
                    .font(.caption).foregroundStyle(.secondary)
            case .verifying:
                ProgressView(value: live.verifyFraction)
                Text("Checking integrity — \(ModelCatalog.humanBytes(live.verifiedBytes)) of \(ModelCatalog.humanBytes(live.totalBytes)) · \(Int(live.verifyElapsed))s")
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
                Text("Paused — \(ModelCatalog.humanBytes(live.bytesWritten)) downloaded. Retry resumes where it stopped.")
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
                if spec.url == nil {
                    Button("Import from Files") { onImport() }.font(.caption)
                }
            }
        }
    }
}
