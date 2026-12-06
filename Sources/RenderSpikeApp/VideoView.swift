import SwiftUI
import UIKit

@MainActor
final class VideoJob: ObservableObject {
    @Published var running = false
    @Published var step = 0
    @Published var steps = 0
    @Published var startedAt: Date?
    @Published var lastLogLine = ""
    @Published var error: String?
    @Published var finished = false

    func start(request: VideoRequest, sourceName: String, appModel: AppModel) {
        // Build 6: the prompt assistant's LLM is never resident
        // alongside the diffusion engine — unload it first.
        PromptAssistantRuntime.shared.unload()
        running = true
        step = 0
        steps = request.steps
        startedAt = Date()
        error = nil
        finished = false
        let started = Date()
        Task.detached(priority: .userInitiated) { [weak self] in
            let result = VideoEngine.shared.generate(
                request,
                onProgress: { [weak self] step, steps in
                    Task { @MainActor [weak self] in
                        self?.step = step
                        self?.steps = steps
                    }
                },
                onLogLine: { [weak self] line in
                    if line.hasPrefix("SD ERR") || line.hasPrefix("SDW") {
                        Task { @MainActor [weak self] in self?.lastLogLine = line }
                    }
                })
            let genWall = Date().timeIntervalSince(started)
            // Encode here in the detached task (the encoder is
            // async); the job stays "running" until the MP4 is
            // actually in the Gallery.
            var encodeError: String?
            var savedRecord: GenerationRecord?
            if case .success(let output) = result {
                let frameBytes = output.width * output.height * 3
                let frames = (0..<output.frameCount).map { i in
                    output.framesRGB.subdata(in: (i * frameBytes)..<((i + 1) * frameBytes))
                }
                let fileName = GalleryStore.makeFileName(kind: "video")
                let url = ModelCatalog.galleryDir.appendingPathComponent(fileName)
                do {
                    try await VideoEncoder.encode(frames: frames, width: output.width,
                                                  height: output.height, fps: Int32(request.fps),
                                                  to: url)
                    let record = GenerationRecord(
                        id: UUID().uuidString,
                        createdAt: Date(),
                        kind: "video",
                        fileName: fileName,
                        modelName: "Wan 2.2 TI2V-5B (Q5_K_M)",
                        loraName: nil,
                        prompt: request.prompt,
                        negativePrompt: request.negativePrompt,
                        seed: Int(request.seed),
                        steps: request.steps,
                        cfg: Double(request.cfgScale),
                        sampler: "euler",
                        width: output.width,
                        height: output.height,
                        wallSeconds: genWall,
                        note: "i2v from \(sourceName); \(output.frameCount) frames @ \(request.fps) fps")
                    // The encoder already wrote the MP4 itself;
                    // persist only the provenance sidecar.
                    GalleryStore.shared.saveSidecarOnly(record)
                    RunLog.shared.append(kind: "video", summary: "\(fileName) model=Wan2.2-TI2V-5B seed=\(request.seed) steps=\(request.steps) cfg=\(request.cfgScale) \(output.width)x\(output.height) frames=\(output.frameCount) wall=\(String(format: "%.1f", genWall))s")
                    savedRecord = record
                } catch {
                    encodeError = error.localizedDescription
                    RunLog.shared.append(kind: "video-failed", summary: "encode: \(error.localizedDescription)")
                }
            }
            await MainActor.run { [weak self] in
                guard let self else { return }
                switch result {
                case .success:
                    if savedRecord != nil {
                        self.finished = true
                        appModel.refreshGallery()
                    } else {
                        self.error = "Frames were generated but the MP4 could not be written: \(encodeError ?? "unknown error")"
                    }
                case .failure(let err):
                    self.error = err.localizedDescription
                    RunLog.shared.append(kind: "video-failed", summary: err.localizedDescription)
                }
                self.running = false
            }
        }
    }

    func cancel() {
        VideoEngine.shared.cancel()
    }
}

struct VideoView: View {
    @EnvironmentObject private var appModel: AppModel
    @StateObject private var job = VideoJob()

    @State private var selectedStillID: String?
    @State private var motionPrompt = ""
    @State private var steps: Double = 30
    @State private var cfg: Double = 5.0
    @State private var seed: Int64 = 42

    private var wanEntry: ModelEntry? { ModelCatalog.entry(id: "wan22-ti2v-5b") }
    private var wanReady: Bool { wanEntry.map(ModelCatalog.isReady) ?? false }
    /// Build 13: the Generate gate as pure logic (VideoGate) —
    /// a selected still + every Wan role file verified. The
    /// motion prompt no longer gates (it silently disabled the
    /// button after every relaunch in Builds 1-12), and every
    /// unmet requirement renders as a named line under the
    /// button instead of a silent grey.
    private var wanRoles: [VideoGate.RoleState] {
        (wanEntry?.files ?? []).map {
            VideoGate.RoleState(role: $0.role, fileName: $0.fileName, status: ModelCatalog.status(of: $0))
        }
    }
    private var videoBlockers: [String] {
        VideoGate.blockers(stillSelected: selectedStill != nil,
                           setPresent: wanEntry != nil,
                           roles: wanRoles)
    }
    private var stills: [GenerationRecord] { appModel.gallery.filter { $0.kind == "image" } }
    private var selectedStill: GenerationRecord? {
        stills.first { $0.id == selectedStillID } ?? stills.first
    }

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    Text("Experimental: image-to-video runs entirely on this iPad (Wan 2.2 TI2V-5B). A 5-second clip at full still resolution can take a long time and uses several GB of memory — keep the iPad plugged in and this app in the foreground.")
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                }
                if !wanReady {
                    Section("Video models") {
                        Text("The Wan 2.2 model set (about 8.9 GB across three files) is not fully downloaded and verified yet. Get it from the Models tab first.")
                            .font(.callout)
                        if let wanEntry {
                            ForEach(wanEntry.files, id: \.fileName) { file in
                                HStack {
                                    Text(file.fileName).font(.footnote).lineLimit(1)
                                    Spacer()
                                    Text(ModelCatalog.status(of: file) == .verified ? "Ready" : (ModelCatalog.status(of: file) == .missing ? "Missing" : "Not verified"))
                                        .font(.footnote.weight(.semibold))
                                        .foregroundStyle(ModelCatalog.status(of: file) == .verified ? .green : .orange)
                                }
                            }
                        }
                    }
                }
                Section("Starting still") {
                    if stills.isEmpty {
                        Text("No stills yet — create one in the Create tab first.")
                            .foregroundStyle(.secondary)
                    } else {
                        ScrollView(.horizontal, showsIndicators: false) {
                            HStack(spacing: 10) {
                                ForEach(stills) { record in
                                    StillThumbnail(record: record,
                                                   selected: selectedStill?.id == record.id)
                                        .onTapGesture { selectedStillID = record.id }
                                }
                            }
                            .padding(.vertical, 4)
                        }
                    }
                }
                Section("Motion") {
                    TextField("Describe the motion", text: $motionPrompt, axis: .vertical)
                        .lineLimit(2...4)
                    Stepper(value: $steps, in: 10...50, step: 5) {
                        Text("Steps: \(Int(steps))")
                    }
                    HStack {
                        Text("Guidance")
                        Slider(value: $cfg, in: 1...10, step: 0.5)
                        Text(String(format: "%.1f", cfg)).monospacedDigit()
                    }
                    HStack {
                        Text("Seed")
                        Spacer()
                        TextField("42", value: $seed, format: .number)
                            .keyboardType(.numberPad)
                            .multilineTextAlignment(.trailing)
                            .frame(width: 90)
                        Button("Random") { seed = Int64.random(in: 0...999_999_999) }
                    }
                    Text("Output: 81 frames at 16 fps (5 s), at the still's resolution.")
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                }
                Section {
                    if job.running {
                        VStack(alignment: .leading, spacing: 8) {
                            ProgressView(value: job.steps > 0 ? Double(job.step) / Double(job.steps) : 0)
                            HStack {
                                Text(job.steps > 0 ? "Step \(job.step) of \(job.steps)" : "Working…")
                                    .font(.footnote)
                                Spacer()
                                if let startedAt = job.startedAt {
                                    ElapsedLabel(startedAt: startedAt)
                                }
                            }
                            if !job.lastLogLine.isEmpty {
                                Text(job.lastLogLine)
                                    .font(.caption2)
                                    .foregroundStyle(.secondary)
                                    .lineLimit(2)
                            }
                            Button("Cancel", role: .destructive) { job.cancel() }
                        }
                    } else {
                        Button("Generate video") { startJob() }
                            .disabled(!videoBlockers.isEmpty)
                        if !videoBlockers.isEmpty {
                            ForEach(videoBlockers, id: \.self) { blocker in
                                Label(blocker, systemImage: "exclamationmark.circle")
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                            }
                        }
                    }
                    if job.finished {
                        Label("Saved to Gallery", systemImage: "checkmark.circle.fill")
                            .foregroundStyle(.green)
                    }
                    if let error = job.error {
                        Text(error)
                            .font(.callout)
                            .foregroundStyle(.red)
                    }
                }
            }
            .navigationTitle("Video")
        }
    }

    private func startJob() {
        guard let entry = wanEntry, let still = selectedStill else { return }
        guard let loaded = ImageUtil.loadRGB(fromFile: still.fileURL) else {
            job.error = "The selected still could not be decoded."
            RunLog.shared.append(kind: "video-failed",
                                 summary: "still decode failed: \(still.fileName)")
            return
        }
        func path(_ role: String) -> String? {
            guard let spec = entry.files.first(where: { $0.role == role }) else { return nil }
            return ModelCatalog.url(forFile: spec.fileName).path
        }
        guard let diffusionPath = path("checkpoint"),
              let vaePath = path("vae"),
              let llmPath = path("textEncoder") else {
            job.error = "The video model set is incomplete."
            RunLog.shared.append(kind: "video-failed",
                                 summary: "wan set missing a role file (checkpoint/vae/textEncoder)")
            return
        }
        let request = VideoRequest(
            diffusionPath: diffusionPath,
            vaePath: vaePath,
            llmPath: llmPath,
            prompt: motionPrompt,
            negativePrompt: "",
            initRGB: loaded.rgb,
            width: loaded.width,
            height: loaded.height,
            frames: 81,
            fps: 16,
            steps: Int(steps),
            cfgScale: Float(cfg),
            seed: seed)
        job.start(request: request, sourceName: still.fileName, appModel: appModel)
    }
}

private struct StillThumbnail: View {
    let record: GenerationRecord
    let selected: Bool

    var body: some View {
        Group {
            if let data = try? Data(contentsOf: record.fileURL),
               let image = UIImage(data: data) {
                Image(uiImage: image)
                    .resizable()
                    .scaledToFill()
            } else {
                Rectangle().fill(.gray.opacity(0.3))
            }
        }
        .frame(width: 64, height: 64)
        .clipShape(RoundedRectangle(cornerRadius: 8))
        .overlay(
            RoundedRectangle(cornerRadius: 8)
                .stroke(selected ? Color.accentColor : .clear, lineWidth: 3)
        )
    }
}
