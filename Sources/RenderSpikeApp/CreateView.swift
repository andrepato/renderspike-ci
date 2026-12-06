import SwiftUI
import UIKit

@MainActor
final class CreateJob: ObservableObject {
    @Published var running = false
    @Published var step = 0
    @Published var steps = 0
    @Published var startedAt: Date?
    @Published var preview: UIImage?
    @Published var lastLogLine = ""
    @Published var error: String?
    @Published var finished = false

    func start(request: SDRequest, modelName: String, loraName: String?,
               appModel: AppModel) {
        // Build 6: the prompt assistant's LLM is never resident
        // alongside the diffusion engine — unload it first.
        PromptAssistantRuntime.shared.unload()
        running = true
        step = 0
        steps = request.steps
        startedAt = Date()
        preview = nil
        error = nil
        finished = false
        let started = Date()
        Task.detached(priority: .userInitiated) { [weak self] in
            let result = SDEngine.shared.generate(
                request,
                onProgress: { [weak self] step, steps in
                    Task { @MainActor [weak self] in
                        self?.step = step
                        self?.steps = steps
                    }
                },
                onPreview: { [weak self] rgb, w, h, _ in
                    let image = ImageUtil.cgImage(rgb: rgb, width: w, height: h).map(UIImage.init(cgImage:))
                    Task { @MainActor [weak self] in self?.preview = image }
                },
                onLogLine: { [weak self] line in
                    if line.hasPrefix("SD ERR") || line.hasPrefix("SDW") {
                        Task { @MainActor [weak self] in self?.lastLogLine = line }
                    }
                })
            let wall = Date().timeIntervalSince(started)
            await MainActor.run { [weak self] in
                guard let self else { return }
                self.running = false
                switch result {
                case .success(let output):
                    let record = GenerationRecord(
                        id: UUID().uuidString,
                        createdAt: Date(),
                        kind: "image",
                        fileName: GalleryStore.makeFileName(kind: "image"),
                        modelName: modelName,
                        loraName: loraName,
                        prompt: request.prompt,
                        negativePrompt: request.negativePrompt,
                        seed: request.seed,
                        steps: request.steps,
                        cfg: Double(request.cfgScale),
                        sampler: request.sampler,
                        width: output.width,
                        height: output.height,
                        wallSeconds: wall,
                        note: "backend=\(request.backend)")
                    if GalleryStore.shared.saveImage(rgb: output.rgb, width: output.width,
                                                     height: output.height, record: record) != nil {
                        RunLog.shared.append(kind: "image", summary: "\(record.fileName) model=\(modelName) lora=\(loraName ?? "-") seed=\(request.seed) steps=\(request.steps) cfg=\(request.cfgScale) sampler=\(request.sampler) \(output.width)x\(output.height) wall=\(String(format: "%.1f", wall))s")
                        if let summary = GenerateDiagnostics.shared.lastSummary {
                            RunLog.shared.append(kind: "image-diag", summary: "outcome=success resolved_flash_attn \(summary.contextText) file=\(GenerateDiagnostics.shared.latestFileURL()?.lastPathComponent ?? "?")")
                        }
                        self.finished = true
                        appModel.refreshGallery()
                    } else {
                        self.error = "The image was generated but could not be saved."
                    }
                case .failure(let err):
                    // Build 6: the surfaced failure carries the
                    // run's full context (size, steps, sampler,
                    // CFG, flash-attn mode, backend, memory) so a
                    // screenshot of the error alone is diagnosable
                    // — Build 5's bare engine string was not.
                    // Build 7: the flash-attn in that context is
                    // the RESOLVED mode from the diagnostics
                    // record (the engine's own ENC FA / probe
                    // lines), not the requested one.
                    let summary = GenerateDiagnostics.shared.lastSummary
                    let detailed = "\(err.localizedDescription)\n\(request.failureContext(resolvedFA: summary?.contextText)) · model \(modelName)"
                    self.error = detailed
                    RunLog.shared.append(kind: "image-failed", summary: detailed)
                    if let summary {
                        RunLog.shared.append(kind: "image-diag", summary: "outcome=failed resolved_flash_attn \(summary.contextText) file=\(GenerateDiagnostics.shared.latestFileURL()?.lastPathComponent ?? "?")")
                    }
                }
            }
        }
    }

    func cancel() {
        SDEngine.shared.cancel()
    }
}

struct CreateView: View {
    @EnvironmentObject private var appModel: AppModel
    @StateObject private var job = CreateJob()

    @State private var checkpointID: String?
    @State private var loraPath: String?
    @State private var loraWeight: Double = 0.8
    @State private var prompt = ""
    @State private var negativePrompt = ""
    @State private var sizeLabel = "832 × 1216"
    @State private var steps: Double = 30
    @State private var cfg: Double = 5.0
    @State private var sampler = "DPM++ 2M Karras"
    @State private var randomSeed = true
    @State private var seedText = "12345"
    /// Build 7 diagnostic switch: "auto" lets the engine probe
    /// the GPU and choose its attention path; "off" hard-disables
    /// flash attention (decomposed path guaranteed, no probing)
    /// — the decisive A/B for the UNet engine_execute failure.
    @AppStorage("diagFlashAttnMode") private var flashAttnMode = "auto"
    @AppStorage("diagGraphDebug") private var graphDebug = false
    /// Build 13: the short diagnostic run — 5 steps, fixed seed,
    /// per-step latent statistics — for localising the Build 12
    /// completed-but-noise output fault in ~3 minutes.
    @AppStorage("diagShortRun") private var shortDiagRun = false
    /// Build 13: forced segmented compute (default on, the
    /// behaviour of every build so far). Turning it off runs the
    /// monolithic UNet graph — a diagnostic comparison only, and
    /// only viable at 512 × 512 (the watchdog kills the
    /// monolithic graph at full size).
    @AppStorage("diagSegmentedCompute") private var segmentedCompute = true
    @State private var latestDiagURL: URL?

    private let sizes: [(label: String, w: Int, h: Int)] = [
        ("832 × 1216", 832, 1216),
        ("1216 × 832", 1216, 832),
        ("1024 × 1024", 1024, 1024),
        // Build 13: small canvas for the monolithic-graph
        // diagnostic comparison (the unsegmented UNet graph is
        // watchdog-killed at the sizes above; at 512 × 512 one
        // step fits, and one step's eps correlation is the
        // measurement that comparison exists for).
        ("512 × 512", 512, 512),
    ]
    private let samplers = ["DPM++ 2M Karras", "DPM++ SDE Karras", "Euler a"]

    private var checkpoints: [ModelEntry] { ModelCatalog.readyCheckpoints() }
    private var selectedCheckpoint: ModelEntry? {
        checkpoints.first { $0.id == checkpointID } ?? checkpoints.first
    }

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    WarningsBanner()
                }
                Section("Model") {
                    if checkpoints.isEmpty {
                        Text("No checkpoint is ready yet. Download or import one in the Models tab.")
                            .foregroundStyle(.secondary)
                    } else {
                        Picker("Checkpoint", selection: Binding(
                            get: { selectedCheckpoint?.id ?? "" },
                            set: { checkpointID = $0 }
                        )) {
                            ForEach(checkpoints) { entry in
                                Text(entry.name).tag(entry.id)
                            }
                        }
                        Picker("LoRA", selection: $loraPath) {
                            Text("None").tag(String?.none)
                            ForEach(appModel.importedLoRAs, id: \.path) { url in
                                Text(url.lastPathComponent).tag(String?.some(url.path))
                            }
                        }
                        if loraPath != nil {
                            HStack {
                                Text("LoRA weight")
                                Slider(value: $loraWeight, in: 0...1.5, step: 0.05)
                                Text(String(format: "%.2f", loraWeight))
                                    .font(.footnote.monospacedDigit())
                                    .frame(width: 40)
                            }
                        }
                    }
                }
                Section("Prompt") {
                    TextField("Prompt", text: $prompt, axis: .vertical)
                        .lineLimit(3...6)
                    TextField("Negative prompt", text: $negativePrompt, axis: .vertical)
                        .lineLimit(2...4)
                }
                PromptAssistantSection(prompt: $prompt, negativePrompt: $negativePrompt)
                Section("Settings") {
                    Picker("Size", selection: $sizeLabel) {
                        ForEach(sizes, id: \.label) { Text($0.label).tag($0.label) }
                    }
                    HStack {
                        Text("Steps")
                        Slider(value: $steps, in: 10...60, step: 1)
                        Text("\(Int(steps))").font(.footnote.monospacedDigit()).frame(width: 30)
                    }
                    HStack {
                        Text("CFG")
                        Slider(value: $cfg, in: 1...12, step: 0.5)
                        Text(String(format: "%.1f", cfg)).font(.footnote.monospacedDigit()).frame(width: 30)
                    }
                    Picker("Sampler", selection: $sampler) {
                        ForEach(samplers, id: \.self) { Text($0) }
                    }
                    VStack(alignment: .leading, spacing: 4) {
                        Picker("Flash attention", selection: $flashAttnMode) {
                            Text("Auto").tag("auto")
                            Text("Off").tag("off")
                        }
                        .pickerStyle(.segmented)
                        Text("Diagnostic switch. Auto: the engine probes the GPU and picks its attention path. Off: flash attention hard-disabled — the decomposed path, no probing. The resolved path is recorded in Diagnostics.")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                    VStack(alignment: .leading, spacing: 4) {
                        Toggle("Graph debug logging", isOn: $graphDebug)
                        Text("Diagnostic switch. Logs every GPU graph node into the Diagnostics record — needed to see exactly what a faulting command buffer contained, but it slows generation down heavily. Leave off for normal runs.")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                    VStack(alignment: .leading, spacing: 4) {
                        Toggle("Short diagnostic run", isOn: $shortDiagRun)
                        Text("Diagnostic switch. Generates with 5 steps and fixed seed 42 at the size, sampler and CFG above, and logs per-step latent statistics into the Diagnostics record (about 3 minutes at 832 × 1216 instead of 11). The picture from 5 steps is unfinished by design — the record's LATENT STATS lines are the product. Leave off for normal runs.")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                    VStack(alignment: .leading, spacing: 4) {
                        Toggle("Segmented compute", isOn: $segmentedCompute)
                        Text("Normally on: the model graph runs in segments so no single GPU job trips the system watchdog. Turn off ONLY for a diagnostic comparison at 512 × 512 with the short diagnostic run on — the unsegmented graph at full size is killed by the watchdog before it finishes a step.")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                    Toggle("Random seed", isOn: $randomSeed)
                    if !randomSeed {
                        HStack {
                            Text("Seed")
                            TextField("Seed", text: $seedText)
                                .keyboardType(.numberPad)
                                .multilineTextAlignment(.trailing)
                        }
                    }
                }
                Section {
                    if job.running {
                        VStack(alignment: .leading, spacing: 8) {
                            ProgressView(value: job.steps > 0 ? Double(job.step) / Double(job.steps) : 0)
                            HStack {
                                Text("Step \(job.step) of \(job.steps)")
                                    .font(.footnote)
                                Spacer()
                                if let startedAt = job.startedAt { ElapsedLabel(startedAt: startedAt) }
                            }
                            if let preview = job.preview {
                                Image(uiImage: preview)
                                    .resizable().scaledToFit()
                                    .frame(maxHeight: 260)
                            }
                            if !job.lastLogLine.isEmpty {
                                Text(job.lastLogLine)
                                    .font(.caption2).foregroundStyle(.secondary)
                                    .lineLimit(2)
                            }
                            Button("Cancel", role: .destructive) { job.cancel() }
                        }
                    } else {
                        Button {
                            generate()
                        } label: {
                            Label("Generate", systemImage: "play.fill")
                                .frame(maxWidth: .infinity)
                        }
                        .disabled(selectedCheckpoint == nil || prompt.trimmingCharacters(in: .whitespaces).isEmpty)
                        if job.finished {
                            Label("Saved to Gallery", systemImage: "checkmark.circle.fill")
                                .foregroundStyle(.green).font(.footnote)
                        }
                        if let error = job.error {
                            Text(error).font(.footnote).foregroundStyle(.red)
                        }
                    }
                }
                Section("Diagnostics") {
                    if let url = latestDiagURL {
                        ShareLink(item: url) {
                            Label("Share diagnostics", systemImage: "square.and.arrow.up")
                        }
                        Text("Latest generate record (\(url.lastPathComponent)): the full engine log with waypoints, the resolved flash-attention path, per-runner graph stats and Metal state. After a failed run, share this file back for diagnosis.")
                            .font(.caption).foregroundStyle(.secondary)
                    } else {
                        Text("No generate has run yet — the diagnostics record for a run appears here after the first Generate.")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                }
            }
            .navigationTitle("Create")
            .onAppear { latestDiagURL = GenerateDiagnostics.shared.latestFileURL() }
            .onChange(of: job.running) { _, running in
                if !running { latestDiagURL = GenerateDiagnostics.shared.latestFileURL() }
            }
        }
    }

    private func generate() {
        guard let entry = selectedCheckpoint, let file = entry.files.first else { return }
        let size = sizes.first { $0.label == sizeLabel } ?? sizes[0]
        let seed = randomSeed ? Int.random(in: 0...Int(Int32.max)) : (Int(seedText) ?? 0)
        // Build 13: the short diagnostic run overrides steps and
        // seed and densifies the preview (hence latent-stats)
        // interval to every step; size, sampler, CFG, prompt and
        // flash-attention mode stay exactly as set above, so the
        // UNet path exercised is the production one.
        let request = SDRequest(
            modelPath: ModelCatalog.url(forFile: file.fileName).path,
            prompt: prompt,
            negativePrompt: negativePrompt,
            width: size.w, height: size.h,
            steps: shortDiagRun ? 5 : Int(steps),
            seed: shortDiagRun ? 42 : seed,
            cfgScale: Float(cfg),
            sampler: sampler,
            flashAttn: flashAttnMode == "auto",
            graphDebug: graphDebug,
            previewInterval: shortDiagRun ? 1 : 5,
            diagnosticRun: shortDiagRun,
            segmentedCompute: segmentedCompute,
            loraPath: loraPath,
            loraStrength: Float(loraWeight))
        job.start(request: request, modelName: entry.name,
                  loraName: loraPath.map { URL(fileURLWithPath: $0).lastPathComponent },
                  appModel: appModel)
    }
}
